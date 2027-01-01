/*
 * Copyright (c) 2026 by FlashInfer team.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
// fused_ep.cuh: Unified SM120 Single-Pipeline Fused-EP v10
//   ONE symmetric ncclWindow_t + ONE persistent kernel template <bool kHasGin, ActDtype kAct>:
//     - kHasGin = false: 4-GPU / single-socket pure LSA (0 Comm CTAs, 110 Compute CTAs,
//     double-buffered
//       s_ret[2] async bulk_s2g_1d 256B direct PCIe BAR1 returns, coalesced uint4 scale flush, <2us
//       LSA barrier)
//     - kHasGin = true:  8-GPU dual-socket / hybrid PXB-LSA + 400G ConnectX-8 GDAKI GIN RDMA
//       (adaptive c_gin/c_lsa Comm CTAs, 2 parallel exclusive GDAKI return QPs, ncclGinBarrier)
//     - kAct = kMXFP4:   W4A4 (mxf4nvf4.m16n8k64), 3-stage SW64 TMA W + cp.async X + async s_sfb
//     - kAct = kFP8:     Strict W4A8 (mxf8f6f4.m16n8k32), 3-stage SW64 TMA W + SW128 cp.async FP8 X
//     - Shared (~90%):   routing count/prefix, GinMap adaptive-cs (<2% pad, 0 act_pack), SwiGLU
//     epilogue,
//       3-Way Owner-Side BF16 local_fold Pre-Reduction (-35%..-44.5% return bytes), Flat-v
//       Progressive Combine.
#pragma once

#ifndef _CCCL_ATOMIC_UNSAFE_AUTOMATIC_STORAGE
#define _CCCL_ATOMIC_UNSAFE_AUTOMATIC_STORAGE
#endif
#if defined(__CUDA_ARCH__)
#ifndef NCCL_GIN_PROXY_ENABLE
#define NCCL_GIN_PROXY_ENABLE 0
#endif
#ifndef NCCL_GIN_GPI_ENABLE
#define NCCL_GIN_GPI_ENABLE 0
#endif
#endif

#include <cooperative_groups.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <nccl_device.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace fused_ep {

namespace cg = cooperative_groups;

enum class ActDtype : int {
  kMXFP4 = 0,
  kFP8 = 1,
};

enum class ReturnCodec : int32_t {
  kLosslessAuto = -1,
  kLosslessBf16 = 0,
  kLosslessInt8 = 1,
  kLossyFp6E2M3 = 2,
};

constexpr int kMaxWorld = 8;
constexpr int kMaxEl = 128;
constexpr int kMaxWE = 512;
constexpr int kMaxTopk = 8;
constexpr int kMaxSub = 16;
constexpr int kP1MaxP = 8;
constexpr int kTmaMathWarps = 8;
constexpr int kTmaProdWarp = 8;
constexpr int kTmaEpiWarps = 3;
constexpr int kTmaTotalWarps = 12;
constexpr int kTmaThreads = kTmaTotalWarps * 32;
constexpr int kMathWarps = 8;  // M_W=256 (8 warps x 2 blocks x 16 rows)
constexpr int kProdWarp = 8;
constexpr int kTotalWarps = 9;
constexpr int kThreads = kTotalWarps * 32;  // 288 threads/CTA (1 CTA/SM, 110 CTAs)
constexpr int kPackCtas = 8;      // 8 CTAs pack Subsets 1..K_SUB-1 while others compute Sub0
constexpr int kMaxCommLsa = 8;    // up to 8 LSA dispatch CTAs on kLarge256
constexpr int kSmallMaxComm = 8;  // up to 8 LSA dispatch CTAs on kSmall128
constexpr uint64_t kSpinNs = 60000000000ull;
constexpr uint64_t kTmaEvictNormal = 0x1000000000000000ULL;
constexpr uint64_t kTmaEvictFirst = 0x12F0000000000000ULL;

constexpr int kErrDispWait = 1;
constexpr int kErrL1Wait = 2;
constexpr int kErrRetWait = 3;
constexpr int kErrRingWait = 4;
constexpr int kErrExitWait = 5;
constexpr int kErrProto = 6;

__host__ __device__ constexpr size_t align256(size_t x) { return (x + 255) & ~size_t(255); }
__host__ __device__ constexpr size_t align128(size_t x) { return (x + 127) & ~size_t(127); }
__host__ __device__ constexpr size_t align16(size_t x) { return (x + 15) & ~size_t(15); }

__host__ __device__ constexpr size_t disp_row_bytes_fp4(int H) {
  return align128(size_t(H) / 2 + size_t(H) / 32);
}
__host__ __device__ constexpr size_t disp_row_bytes_fp8(int H) {
  return align128(size_t(H) + size_t(H) / 32);
}
__host__ __device__ constexpr size_t ret_scale_bytes(int H) { return align16(size_t(H / 64) * 2); }
__host__ __device__ constexpr size_t ret_row_bytes(int H) { return size_t(H) + ret_scale_bytes(H); }
__host__ __device__ constexpr int inter_s_words(int I) { return ((I / 128) + 3) & ~3; }
__host__ __device__ constexpr int meta_ints(int EL) { return ((EL + 2 * kMaxSub + 6) + 3) & ~3; }
__host__ __device__ constexpr int meta_ints_lsa(int EL) {
  const int a = meta_ints(EL);
  const int b = ((5 + EL * (1 + kMaxCommLsa)) + 3) & ~3;
  return (a > b) ? a : b;
}

__device__ __forceinline__ ncclGinSignal_t sig_disp(int src, int sub, int W) {
  return static_cast<ncclGinSignal_t>(sub * W + src);
}
__device__ __forceinline__ ncclGinSignal_t sig_ret(int own, int W) {
  return static_cast<ncclGinSignal_t>(kMaxSub * W + own);
}
__device__ __forceinline__ ncclGinSignal_t sig_meta(int src, int W) {
  return static_cast<ncclGinSignal_t>((kMaxSub + 1) * W + src);
}
__device__ __forceinline__ ncclGinSignal_t sig_disp_u(int src, int W) {
  return static_cast<ncclGinSignal_t>((kMaxSub + 2) * W + src);
}

// ---------------- PTX helpers ----------------
__device__ __forceinline__ uint64_t gtime() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ int ld_acq_gpu_i32(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void st_rel_gpu_i32(int* p, int v) {
  asm volatile("st.release.gpu.global.b32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ uint64_t ld_acq_gpu_u64(const uint64_t* p) {
  uint64_t v;
  asm volatile("ld.acquire.gpu.global.b64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void st_rel_gpu_u64(uint64_t* p, uint64_t v) {
  asm volatile("st.release.gpu.global.b64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}
__device__ __forceinline__ uint64_t ld_acq_sys_u64(const uint64_t* p) {
  uint64_t v;
  asm volatile("ld.acquire.sys.global.b64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void st_rel_sys_u64(uint64_t* p, uint64_t v) {
  asm volatile("st.release.sys.global.b64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}
__device__ __forceinline__ uint64_t prog_val64(uint32_t epoch, uint32_t units) {
  return (uint64_t(epoch) << 32) | uint64_t(units);
}
__device__ __forceinline__ bool wait_prog_u64_scope(const uint64_t* p, uint32_t epoch,
                                                    uint32_t need_units, bool sys) {
  const uint64_t v0 = sys ? ld_acq_sys_u64(p) : ld_acq_gpu_u64(p);
  if (uint32_t(v0 >> 32) == epoch && uint32_t(v0) >= need_units) return true;
  const uint64_t t0 = gtime();
  while (true) {
    const uint64_t v = sys ? ld_acq_sys_u64(p) : ld_acq_gpu_u64(p);
    if (uint32_t(v >> 32) == epoch && uint32_t(v) >= need_units) return true;
    if (gtime() - t0 > kSpinNs) return false;
    asm volatile("nanosleep.u32 32;");
  }
}
__device__ __forceinline__ bool wait_prog_u64(const uint64_t* p, uint32_t epoch,
                                              uint32_t need_units) {
  return wait_prog_u64_scope(p, epoch, need_units, true);
}
__host__ __device__ constexpr int proto_sig_v10(int tile_id, int nc, int act_dtype, int h_blocks,
                                                int topk, int el) {
  return int(0x563A0000u ^ (uint32_t(tile_id & 7) << 13) ^ (uint32_t(nc & 15) << 9) ^
             (uint32_t(act_dtype & 3) << 7) ^ (uint32_t(h_blocks & 63) << 2) ^
             (uint32_t(topk & 15) << 4) ^ uint32_t(el & 255));
}
__device__ __forceinline__ int ld_acq_sys_i32(const int* p) {
  int v;
  asm volatile("ld.acquire.sys.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void st_rel_sys_i32(int* p, int v) {
  asm volatile("st.release.sys.global.b32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void fence_acq_rel_gpu() {
  asm volatile("fence.acq_rel.gpu;" ::: "memory");
}
__device__ __forceinline__ void fence_acq_rel_sys() {
  asm volatile("fence.acq_rel.sys;" ::: "memory");
}
__device__ __forceinline__ int atom_add_acq_rel_gpu(int* p, int v) {
  int old;
  asm volatile("atom.add.acq_rel.gpu.global.s32 %0, [%1], %2;"
               : "=r"(old)
               : "l"(p), "r"(v)
               : "memory");
  return old;
}
__device__ __forceinline__ void st_cg_u32(uint32_t* p, uint32_t v) {
  asm volatile("st.global.cg.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void st_cs_u32(uint32_t* p, uint32_t v) {
  asm volatile("st.global.cs.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void st_cg_u4(uint4* p, uint4 v) {
  asm volatile("st.global.cg.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z),
               "r"(v.w)
               : "memory");
}
__device__ __forceinline__ void st_cs_u4(uint4* p, uint4 v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z),
               "r"(v.w)
               : "memory");
}
__device__ __forceinline__ void red_add_bf16x8(uint4* p, uint4 v) {
  asm volatile("red.relaxed.gpu.global.add.noftz.v4.bf16x2 [%0], {%1,%2,%3,%4};" ::"l"(p), "r"(v.x),
               "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}
__device__ __forceinline__ bool wait_ge_i32(const int* p, int target, bool sys) {
  const int v0 = sys ? ld_acq_sys_i32(p) : ld_acq_gpu_i32(p);
  if (static_cast<int>(static_cast<unsigned>(v0) - static_cast<unsigned>(target)) >= 0) return true;
  const uint64_t t0 = gtime();
  while (true) {
    const int v = sys ? ld_acq_sys_i32(p) : ld_acq_gpu_i32(p);
    if (static_cast<int>(static_cast<unsigned>(v) - static_cast<unsigned>(target)) >= 0)
      return true;
    if (gtime() - t0 > kSpinNs) return false;
    asm volatile("nanosleep.u32 32;");
  }
}
__device__ __forceinline__ void mbar_init(uint32_t bar, int n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx_arrive(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes)
               : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void cpasync_mbar_arrive_noinc(uint32_t bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait_sleep(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n"
      " .reg .pred p;\n"
      " W_%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, 0x989680;\n"
      " @!p bra W_%=;\n"
      "}\n" ::"r"(bar),
      "r"(parity)
      : "memory");
}
__device__ __forceinline__ void prefetch_tmap(const CUtensorMap* map) {
  asm volatile("prefetch.tensormap [%0];" ::"l"(map) : "memory");
}
__device__ __forceinline__ void tma_load_2d(uint32_t dst, const CUtensorMap* map, int x, int y,
                                            uint32_t bar, uint64_t hint = kTmaEvictFirst) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1, {%2, %3}], [%4], %5;" ::"r"(dst),
      "l"(map), "r"(x), "r"(y), "r"(bar), "l"(hint)
      : "memory");
}
__device__ __forceinline__ void tma_prefetch_2d(const CUtensorMap* map, int x, int y) {
  asm volatile("cp.async.bulk.prefetch.tensor.2d.L2.global.tile [%0, {%1, %2}];" ::"l"(map), "r"(x),
               "r"(y)
               : "memory");
}
__device__ __forceinline__ void bulk_s2g_1d(void* dst_g, uint32_t src_s, uint32_t bytes) {
  asm volatile(
      "cp.async.bulk.global.shared::cta.bulk_group.L2::cache_hint [%0], [%1], %2, %3;" ::"l"(dst_g),
      "r"(src_s), "r"(bytes), "l"(kTmaEvictNormal)
      : "memory");
}
__device__ __forceinline__ void tma_red_add_bf16_1d(void* dst_g, uint32_t src_s, uint32_t bytes) {
  asm volatile(
      "cp.reduce.async.bulk.global.shared::cta.bulk_group.add.noftz.bf16 [%0], [%1], %2;" ::"l"(
          dst_g),
      "r"(src_s), "r"(bytes)
      : "memory");
}
__device__ __forceinline__ void ldsm_b16x4(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr)
               : "memory");
}
__device__ __forceinline__ void ldsm_b16x2(uint32_t& r0, uint32_t& r1, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
               : "=r"(r0), "=r"(r1)
               : "r"(addr)
               : "memory");
}
__device__ __forceinline__ void ld_fp4_quad_raw_s64(uint32_t (&raw)[4], uint32_t addr) {
  asm volatile(
      "{\n"
      " .reg .b16 h0, h1, h2, h3;\n"
      " ld.shared.u16 h0, [%4+0];\n"
      " ld.shared.u16 h1, [%4+512];\n"
      " ld.shared.u16 h2, [%4+8];\n"
      " ld.shared.u16 h3, [%4+520];\n"
      " cvt.u32.u16 %0, h0;\n"
      " cvt.u32.u16 %1, h1;\n"
      " cvt.u32.u16 %2, h2;\n"
      " cvt.u32.u16 %3, h3;\n"
      "}\n"
      : "=r"(raw[0]), "=r"(raw[1]), "=r"(raw[2]), "=r"(raw[3])
      : "r"(addr)
      : "memory");
}
__device__ __forceinline__ uint32_t unpack_fp4_word_u8(uint32_t packed) {
  const uint32_t lo = packed << 2;
  const uint32_t hi = packed >> 2;
  return __byte_perm(lo, hi, 0x5140u) & 0x3c3c3c3cu;
}
__device__ __forceinline__ void unpack_fp4_quad_u8(uint32_t (&af)[4], const uint32_t (&raw)[4]) {
  af[0] = unpack_fp4_word_u8(raw[0]);
  af[1] = unpack_fp4_word_u8(raw[1]);
  af[2] = unpack_fp4_word_u8(raw[2]);
  af[3] = unpack_fp4_word_u8(raw[3]);
}
__device__ __forceinline__ void ldsm_b4x16_p64(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.shared::cta.m8n16.x4.b8x16.b4x16_p64 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr)
               : "memory");
}
__device__ __forceinline__ void mma_w4a4(float (&d)[4], const uint32_t (&a)[4], uint32_t b0,
                                         uint32_t b1, uint32_t sfa, uint16_t sid_a, uint32_t sfb,
                                         uint16_t sid_b) {
  asm volatile(
      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1."
      "f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%11,0}, %12, {%13,0};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "h"(sid_a),
        "r"(sfb), "h"(sid_b));
}
__device__ __forceinline__ void mma_w4a8(float (&d)[4], const uint32_t (&a)[4], uint32_t b0,
                                         uint32_t b1, uint32_t sfa, uint16_t sid_a, uint32_t sfb,
                                         uint16_t sid_b) {
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3."
      "f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,0}, {%12}, {%13,0};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "h"(sid_a),
        "r"(sfb), "h"(sid_b));
}
__device__ __forceinline__ uint32_t ld_shared_u32(uint32_t addr) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(addr) : "memory");
  return v;
}
__device__ __forceinline__ uint64_t ld_shared_u64(uint32_t addr) {
  uint64_t v;
  asm volatile("ld.shared.u64 %0, [%1];" : "=l"(v) : "r"(addr) : "memory");
  return v;
}
__device__ __forceinline__ float ld_shared_f32(uint32_t addr) {
  float v;
  asm volatile("ld.shared.f32 %0, [%1];" : "=f"(v) : "r"(addr) : "memory");
  return v;
}
__device__ __forceinline__ uint4 ld_shared_u32x4(uint32_t addr) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "r"(addr)
               : "memory");
  return v;
}
__device__ __forceinline__ void st_shared_u32x4(uint32_t addr, uint4 v) {
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(addr), "r"(v.x), "r"(v.y), "r"(v.z),
               "r"(v.w)
               : "memory");
}
__device__ __forceinline__ void pack_f4_e2m3(float4 v, float inv, uint32_t& lo4_16,
                                             uint32_t& hi2_8) {
  uint16_t p0, p1;
  const float x0 = v.x * inv, x1 = v.y * inv, x2 = v.z * inv, x3 = v.w * inv;
  asm("cvt.rn.satfinite.e2m3x2.f32 %0, %2, %1;" : "=h"(p0) : "f"(x0), "f"(x1));
  asm("cvt.rn.satfinite.e2m3x2.f32 %0, %2, %1;" : "=h"(p1) : "f"(x2), "f"(x3));
  const uint32_t u0 = uint32_t(p0);
  const uint32_t u1 = uint32_t(p1);
  const uint32_t b0 = (u0 & 0xFu) | ((u0 >> 4) & 0xF0u);
  const uint32_t b1 = (u1 & 0xFu) | ((u1 >> 4) & 0xF0u);
  lo4_16 = b0 | (b1 << 8);
  hi2_8 = ((u0 >> 4) & 0x3u) | ((u0 >> 10) & 0xCu) | (u1 & 0x30u) | ((u1 >> 6) & 0xC0u);
}
__device__ __forceinline__ void dequant_fp6_e2m3_8(uint32_t lo32, uint16_t hi16, float sc_f,
                                                   float (&s)[8]) {
  const uint32_t hi32 = uint32_t(hi16);
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const uint32_t lo_b = (lo32 >> (r * 8)) & 0xFFu;
    const uint32_t hi_n = (hi32 >> (r * 4)) & 0xFu;
    const uint16_t p16 = uint16_t((lo_b & 0xFu) | ((hi_n & 0x3u) << 4) | ((lo_b & 0xF0u) << 4) |
                                  ((hi_n & 0xCu) << 10));
    uint32_t h2_bits;
    asm("cvt.rn.f16x2.e2m3x2 %0, %1;" : "=r"(h2_bits) : "h"(p16));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2_bits));
    s[2 * r] = fmaf(sc_f, f2.x, s[2 * r]);
    s[2 * r + 1] = fmaf(sc_f, f2.y, s[2 * r + 1]);
  }
}
__device__ __forceinline__ void st_shared_u64(uint32_t addr, uint64_t v) {
  asm volatile("st.shared.u64 [%0], %1;" ::"r"(addr), "l"(v) : "memory");
}
__device__ __forceinline__ void st_shared_f32(uint32_t addr, float v) {
  asm volatile("st.shared.f32 [%0], %1;" ::"r"(addr), "f"(v) : "memory");
}
__device__ __forceinline__ float mul_rn_ieee(float a, float b) {
  float r;
  asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

__device__ __forceinline__ uint8_t quant32_mxfp4(const float (&v)[32], float amax, bool has_nan,
                                                 uint32_t (&q4)[4]) {
  constexpr float kRcp6 = 0.1666666716337204f;
  const int bits = __float_as_int(mul_rn_ieee(amax, kRcp6));
  int e = ((bits >> 23) & 255) + (((bits & 0x7FFFFF) != 0) ? 1 : 0);
  e = has_nan ? 254 : max(1, min(254, e));
  const float inv = __int_as_float((254 - e) << 23);
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    asm volatile(
        "{\n"
        " .reg .b8 t0, t1, t2, t3;\n"
        " cvt.rn.satfinite.e2m1x2.f32 t0, %2, %1;\n"
        " cvt.rn.satfinite.e2m1x2.f32 t1, %4, %3;\n"
        " cvt.rn.satfinite.e2m1x2.f32 t2, %6, %5;\n"
        " cvt.rn.satfinite.e2m1x2.f32 t3, %8, %7;\n"
        " mov.b32 %0, {t0, t1, t2, t3};\n"
        "}\n"
        : "=r"(q4[w])
        : "f"(mul_rn_ieee(v[w * 8 + 0], inv)), "f"(mul_rn_ieee(v[w * 8 + 1], inv)),
          "f"(mul_rn_ieee(v[w * 8 + 2], inv)), "f"(mul_rn_ieee(v[w * 8 + 3], inv)),
          "f"(mul_rn_ieee(v[w * 8 + 4], inv)), "f"(mul_rn_ieee(v[w * 8 + 5], inv)),
          "f"(mul_rn_ieee(v[w * 8 + 6], inv)), "f"(mul_rn_ieee(v[w * 8 + 7], inv)));
  }
  return uint8_t(e);
}

__device__ __forceinline__ uint8_t quant32_mxfp8(const float (&v)[32], float amax, bool has_nan,
                                                 uint32_t (&q8)[8]) {
  constexpr float kRcp448 = 0.0022321429569274187f;  // float32(1/448)
  int e = 0;
  if (has_nan) {
    e = 254;
  } else if (amax > 0.f) {
    const int bits = __float_as_int(mul_rn_ieee(amax, kRcp448));
    e = ((bits >> 23) & 255) + (((bits & 0x7FFFFF) != 0) ? 1 : 0);
    e = max(0, min(254, e));
  }
  const float inv = __int_as_float((254 - e) << 23);
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    asm volatile(
        "{\n"
        " .reg .b16 h0, h1;\n"
        " cvt.rn.satfinite.e4m3x2.f32 h0, %2, %1;\n"
        " cvt.rn.satfinite.e4m3x2.f32 h1, %4, %3;\n"
        " mov.b32 %0, {h0, h1};\n"
        "}\n"
        : "=r"(q8[w])
        : "f"(mul_rn_ieee(v[w * 4 + 0], inv)), "f"(mul_rn_ieee(v[w * 4 + 1], inv)),
          "f"(mul_rn_ieee(v[w * 4 + 2], inv)), "f"(mul_rn_ieee(v[w * 4 + 3], inv)));
  }
  return uint8_t(e);
}

__device__ __forceinline__ uint8_t quant32_mxfp4_smem(uint32_t row_s, uint4* dst_q4) {
  float amax = 0.f;
  bool has_nan = false;
#pragma unroll 4
  for (int q32 = 0; q32 < 32; ++q32) {
    const float fv = ld_shared_f32(row_s + uint32_t(q32 * 4));
    if (fv != fv) has_nan = true;
    amax = fmaxf(amax, fabsf(fv));
  }
  constexpr float kRcp6 = 0.1666666716337204f;
  const int bits = __float_as_int(mul_rn_ieee(amax, kRcp6));
  int e = ((bits >> 23) & 255) + (((bits & 0x7FFFFF) != 0) ? 1 : 0);
  e = has_nan ? 254 : max(1, min(254, e));
  const float inv = __int_as_float((254 - e) << 23);
  uint32_t q4[4];
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    const float v0 = mul_rn_ieee(ld_shared_f32(row_s + uint32_t((w * 8 + 0) * 4)), inv);
    const float v1 = mul_rn_ieee(ld_shared_f32(row_s + uint32_t((w * 8 + 1) * 4)), inv);
    const float v2 = mul_rn_ieee(ld_shared_f32(row_s + uint32_t((w * 8 + 2) * 4)), inv);
    const float v3 = mul_rn_ieee(ld_shared_f32(row_s + uint32_t((w * 8 + 3) * 4)), inv);
    const float v4 = mul_rn_ieee(ld_shared_f32(row_s + uint32_t((w * 8 + 4) * 4)), inv);
    const float v5 = mul_rn_ieee(ld_shared_f32(row_s + uint32_t((w * 8 + 5) * 4)), inv);
    const float v6 = mul_rn_ieee(ld_shared_f32(row_s + uint32_t((w * 8 + 6) * 4)), inv);
    const float v7 = mul_rn_ieee(ld_shared_f32(row_s + uint32_t((w * 8 + 7) * 4)), inv);
    asm volatile(
        "{\n"
        " .reg .b8 t0, t1, t2, t3;\n"
        " cvt.rn.satfinite.e2m1x2.f32 t0, %2, %1;\n"
        " cvt.rn.satfinite.e2m1x2.f32 t1, %4, %3;\n"
        " cvt.rn.satfinite.e2m1x2.f32 t2, %6, %5;\n"
        " cvt.rn.satfinite.e2m1x2.f32 t3, %8, %7;\n"
        " mov.b32 %0, {t0, t1, t2, t3};\n"
        "}\n"
        : "=r"(q4[w])
        : "f"(v0), "f"(v1), "f"(v2), "f"(v3), "f"(v4), "f"(v5), "f"(v6), "f"(v7));
  }
  *dst_q4 = make_uint4(q4[0], q4[1], q4[2], q4[3]);
  return uint8_t(e);
}

__device__ __forceinline__ uint8_t quant32_mxfp8_smem(uint32_t row_s, uint4* dst_i) {
  float amax = 0.f;
  bool has_nan = false;
#pragma unroll 1
  for (int q32 = 0; q32 < 32; ++q32) {
    const float fv = ld_shared_f32(row_s + uint32_t(q32 * 4));
    if (fv != fv) has_nan = true;
    amax = fmaxf(amax, fabsf(fv));
  }
  constexpr float kRcp448 = 0.0022321429569274187f;
  int e = 0;
  if (has_nan) {
    e = 254;
  } else if (amax > 0.f) {
    const int bits = __float_as_int(mul_rn_ieee(amax, kRcp448));
    e = ((bits >> 23) & 255) + (((bits & 0x7FFFFF) != 0) ? 1 : 0);
    e = max(0, min(254, e));
  }
  const float inv = __int_as_float((254 - e) << 23);
#pragma unroll 1
  for (int h = 0; h < 2; ++h) {
    uint32_t q4[4];
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const int idx = (h * 4 + w) * 4;
      const float v0 = mul_rn_ieee(ld_shared_f32(row_s + uint32_t((idx + 0) * 4)), inv);
      const float v1 = mul_rn_ieee(ld_shared_f32(row_s + uint32_t((idx + 1) * 4)), inv);
      const float v2 = mul_rn_ieee(ld_shared_f32(row_s + uint32_t((idx + 2) * 4)), inv);
      const float v3 = mul_rn_ieee(ld_shared_f32(row_s + uint32_t((idx + 3) * 4)), inv);
      asm volatile(
          "{\n"
          " .reg .b16 h0, h1;\n"
          " cvt.rn.satfinite.e4m3x2.f32 h0, %2, %1;\n"
          " cvt.rn.satfinite.e4m3x2.f32 h1, %4, %3;\n"
          " mov.b32 %0, {h0, h1};\n"
          "}\n"
          : "=r"(q4[w])
          : "f"(v0), "f"(v1), "f"(v2), "f"(v3));
    }
    dst_i[h] = make_uint4(q4[0], q4[1], q4[2], q4[3]);
  }
  return uint8_t(e);
}

__device__ __forceinline__ void quant32_bf16_to_mxfp4(const uint4* src4, uint4* dst_q4,
                                                      uint8_t* dst_sf) {
  float v[32];
  float amax = 0.f;
  bool has_nan = false;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint4 u = src4[i];
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __bfloat1622float2(b2[j]);
      const int idx = i * 8 + j * 2;
      v[idx] = f.x;
      v[idx + 1] = f.y;
      if (((__float_as_int(f.x) & 0x7FFFFFFF) > 0x7F800000) ||
          ((__float_as_int(f.y) & 0x7FFFFFFF) > 0x7F800000))
        has_nan = true;
      amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
  }
  if (has_nan || ((__float_as_int(amax) & 0x7F800000) == 0x7F800000)) {
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      if ((__float_as_int(v[i]) & 0x7F800000) == 0x7F800000) {
        float z;
        asm("mul.rn.f32 %0, %1, 0f00000000;" : "=f"(z) : "f"(v[i]));
        v[i] = __int_as_float(__float_as_int(z) & 0x80000000);
      }
    }
  }
  uint32_t q4[4];
  const uint8_t sc = quant32_mxfp4(v, amax, has_nan, q4);
  *dst_q4 = make_uint4(q4[0], q4[1], q4[2], q4[3]);
  *dst_sf = sc;
}

__device__ __forceinline__ void quant32_bf16_to_mxfp8(const uint4* src4, uint4* dst_q8,
                                                      uint8_t* dst_sf) {
  float amax = 0.f;
  bool has_nan = false;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint4 ui = src4[i];
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&ui);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __bfloat1622float2(b2[j]);
      if (((__float_as_int(f.x) & 0x7FFFFFFF) > 0x7F800000) ||
          ((__float_as_int(f.y) & 0x7FFFFFFF) > 0x7F800000))
        has_nan = true;
      amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
  }
  constexpr float kRcp448 = 0.0022321429569274187f;
  int e = 0;
  if (has_nan) {
    e = 254;
  } else if (amax > 0.f) {
    const int bits = __float_as_int(mul_rn_ieee(amax, kRcp448));
    e = ((bits >> 23) & 255) + (((bits & 0x7FFFFF) != 0) ? 1 : 0);
    e = max(0, min(254, e));
  }
  const float inv = __int_as_float((254 - e) << 23);
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    uint32_t q4[4];
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const uint4 ui = src4[hh * 2 + k];
      const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&ui);
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const float2 f0 = __bfloat1622float2(b2[p * 2]);
        const float2 f1 = __bfloat1622float2(b2[p * 2 + 1]);
        asm volatile(
            "{\n"
            " .reg .b16 h0, h1;\n"
            " cvt.rn.satfinite.e4m3x2.f32 h0, %2, %1;\n"
            " cvt.rn.satfinite.e4m3x2.f32 h1, %4, %3;\n"
            " mov.b32 %0, {h0, h1};\n"
            "}\n"
            : "=r"(q4[k * 2 + p])
            : "f"(mul_rn_ieee(f0.x, inv)), "f"(mul_rn_ieee(f0.y, inv)), "f"(mul_rn_ieee(f1.x, inv)),
              "f"(mul_rn_ieee(f1.y, inv)));
      }
    }
    dst_q8[hh] = make_uint4(q4[0], q4[1], q4[2], q4[3]);
  }
  *dst_sf = uint8_t(e);
}

template <ActDtype kAct>
__global__ void quant_stage_kernel(const __nv_bfloat16* __restrict__ x_bf16,
                                   uint8_t* __restrict__ x_act, uint8_t* __restrict__ x_sf,
                                   const int64_t* __restrict__ topk_ids_in,
                                   const float* __restrict__ topk_w_in,
                                   int64_t* __restrict__ topk_ids_out,
                                   float* __restrict__ topk_w_out, int T, int H, int topk,
                                   int copy_routing) {
  const int nblk = H >> 5;
  const int total_blks = T * nblk;
  const int tid = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
  if (tid < total_blks) {
    const int row = tid / nblk;
    const int blk = tid - row * nblk;
    const uint4* src = reinterpret_cast<const uint4*>(x_bf16 + size_t(row) * H + blk * 32);
    if constexpr (kAct == ActDtype::kFP8) {
      quant32_bf16_to_mxfp8(src, reinterpret_cast<uint4*>(x_act + size_t(row) * H + blk * 32),
                            x_sf + size_t(row) * nblk + blk);
    } else {
      quant32_bf16_to_mxfp4(src,
                            reinterpret_cast<uint4*>(x_act + size_t(row) * (H >> 1) + blk * 16),
                            x_sf + size_t(row) * nblk + blk);
    }
  }
  if (copy_routing && tid < T * topk) {
    topk_ids_out[tid] = topk_ids_in[tid];
    topk_w_out[tid] = topk_w_in[tid];
  }
}

#if !defined(FUSED_EP_ONLY_LARGE256) && !defined(FUSED_EP_ONLY_TMA128) && \
    !defined(FUSED_EP_ONLY_TMA160) && !defined(FUSED_EP_ONLY_TMA256)
__global__ void resolve_lsa_ptrs_kernel(ncclDevComm* dev_comm, ncclWindow_t win, int W,
                                        uint64_t* out_ptrs, int* out_lsa_mask) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    const ncclTeam lsa_team = ncclTeamLsa(*dev_comm);
    const ncclTeam world_team = ncclTeamWorld(*dev_comm);
    int mask = 0;
    for (int d = 0; d < W; ++d) {
      if (ncclTeamRankIsMember(lsa_team, world_team, d)) {
        out_ptrs[d] = reinterpret_cast<uint64_t>(ncclGetPeerPointer(win, 0, d));
        mask |= (1 << d);
      } else {
        out_ptrs[d] = 0ull;
      }
    }
    *out_lsa_mask = mask;
  }
}

__global__ void probe_bar1_write_kernel(uint4* dst, size_t n_vec4, uint32_t* sink) {
  const size_t tid = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = size_t(gridDim.x) * blockDim.x;
  const uint32_t z = 0u;
  for (size_t i = tid; i < n_vec4; i += stride) {
    uint4* p = dst + i;
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};" ::"l"(p), "r"(z), "r"(z), "r"(z),
                 "r"(z)
                 : "memory");
  }
  __threadfence_system();
  if (tid == 0 && n_vec4 > 0 && sink != nullptr) {
    uint32_t v = 0u;
    const uint32_t* tail = reinterpret_cast<const uint32_t*>(dst + (n_vec4 - 1));
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(tail) : "memory");
    *sink = v;
  }
}
#endif

__device__ __forceinline__ const uint32_t* ws_lane_ptr(const uint32_t* ws_el, int nb, int N,
                                                       int nst128, int lane, int scale_layout,
                                                       int& step_out) {
  const int g = lane >> 2;
  if (scale_layout == 1) {
    const int tile_n = nb >> 3;
    const int subtile = ((nb & 7) << 1) | (lane & 1);
    const int nt = subtile ^ ((g >> 1) * 4);
    step_out = N;
    return ws_el + size_t(tile_n) * 128 + g * 16 + nt;
  } else {
    step_out = 16;
    return ws_el + (size_t(nb) * nst128) * 16 + g + (lane & 1) * 8;
  }
}

// ---------------- Control & Map structs ----------------
struct GinMap {
  int cnt[kMaxWorld][kMaxEl];
  int el_r_base[kMaxWorld][kMaxEl];
  int pos_base[kMaxWorld][kMaxEl];
  int need[kMaxWE][kMaxCommLsa];
  int sub_u_off[kMaxWorld][kMaxSub + 1];
  int sub_r_off[kMaxWorld][kMaxSub + 1];
  int ne[kMaxEl];
  int w_off[kMaxEl][kMaxWorld + 1];
  int grp_prefix[kMaxEl + 1];
  int row_prefix[kMaxEl + 1];
  int ch_prefix[kMaxEl + 1];
  short nch[kMaxEl];
  short ng_nch[kMaxEl];
  int ng_rows[kMaxEl];
  unsigned char cs[kMaxEl];
  unsigned char cpi_p[kMaxEl];
  unsigned char ord[kMaxEl];
  unsigned char w_ord[kMaxWorld];
  int eff_lag;
  int ret_batch_eff;
  int uniform_1g;
  int is_skewed;
  int act_el;
  int expect_ret[kMaxWorld];
  int expect_r[kMaxWorld];
  int use_grp_sched;
  static constexpr int kMaxSchedGrp = 4096;
  uint16_t grp_sched[kMaxSchedGrp];
};

struct GinCtrl {
  int epoch;
  uint64_t gin_ep[kMaxWorld];
  uint64_t gin_ep_r1[kMaxWorld];
  uint64_t gin_ep_prog[kMaxWorld];
  uint64_t gin_ep_ksub[kMaxWorld];
  uint64_t gin_disp_u_base[kMaxWorld];
  int err_code;
  int err_count;
  int queue;
  int scat_q;
  int scat_q1;
  alignas(128) int fc1_q;
  alignas(128) int fc2_q;
  alignas(128) int fc2_rdy_alloc;
  alignas(128) int fc2_rdy_head;
  alignas(128) int l2_done;
  int exit_bar;
  int p1d_bar[kMaxSub];
  int p1d_ready;
  int p1d_sub_ready[kMaxSub];
  int gmap_ready;
  int gmap_err;
  int disp_ready[kMaxSub];
  int ret_peer_ready[kMaxWorld];
  int local_disp_flag[kMaxSub];
  int local_disp_prog[kPackCtas];
  int route_ready[kMaxWorld];
  int local_meta_flag;
  int g_peer_u_tot[kMaxWorld];
  int g_peer_r_tot[kMaxWorld];
  int disp_pack_prog[kMaxWorld];
  uint64_t disp_u_ready[kMaxWorld];
  int el_ready[kMaxEl];
  int l1_done[kMaxEl];
  int g_el_cnt[kMaxWE];
  int g_el_cur[kMaxWE];
  int g_sub_u_cnt[kMaxWorld * kMaxSub];
  int g_sub_u_cur[kMaxWorld * kMaxSub];
  int g_sub_u_off[kMaxWorld * (kMaxSub + 1)];
  int g_sub_r_off[kMaxWorld * (kMaxSub + 1)];
  int g_ret_head[kMaxWorld];
  int g_ret_tail[kMaxWorld];
  int lsa_ret_done[kMaxWorld];
  int p1_bar0[kMaxWorld];
  int p1_bar1[kMaxWorld];
  int p1_bar2[kMaxWorld];
  int p1_step1[kMaxWorld];
  int p1_step2[kMaxWorld];
  int p1_ord_rk[kMaxWorld][kMaxEl];
  int p2p_active_peers;
  int p2p_wave_done;
  int p2p_peer_grant[kMaxWorld];
  uint64_t ts[16];
  uint64_t prof[20];
};

// 6000D 8G BAR1 P2P 7-Peer Cliff Guard (<=7 active peers avoids 0.216 TB/s 8-peer DRAM cliff)
constexpr int kMaxActiveP2pPeers = 7;
constexpr int kMaxRankP2pPeers8G = 3;

__device__ __forceinline__ bool p2p_peer_gate_acquire(GinCtrl* ctrl, int peer, int sub_p, int epoch,
                                                      int max_active, bool wave_stagger,
                                                      int n_intra_peers, bool is_cross_sock) {
  const uint64_t t0 = gtime();
  if (wave_stagger && is_cross_sock && n_intra_peers > 0) {
    while (ld_acq_gpu_i32(&ctrl->p2p_wave_done) < n_intra_peers) {
      if (gtime() - t0 > kSpinNs) {
        atomicCAS(&ctrl->err_code, 0, kErrDispWait);
        atomicAdd(&ctrl->err_count, 1);
        return false;
      }
      asm volatile("nanosleep.u32 32;");
    }
  }
  if (sub_p == 0) {
    const int cap = max(1, min(kMaxActiveP2pPeers - 1, max_active));
    while (true) {
      int cur = ld_acq_gpu_i32(&ctrl->p2p_active_peers);
      if (cur < cap) {
        if (atomicCAS(&ctrl->p2p_active_peers, cur, cur + 1) == cur) break;
      } else {
        if (gtime() - t0 > kSpinNs) {
          atomicCAS(&ctrl->err_code, 0, kErrDispWait);
          atomicAdd(&ctrl->err_count, 1);
          return false;
        }
        asm volatile("nanosleep.u32 32;");
      }
    }
    st_rel_gpu_i32(&ctrl->p2p_peer_grant[peer], epoch);
    return true;
  }
  return wait_ge_i32(&ctrl->p2p_peer_grant[peer], epoch, false);
}

__device__ __forceinline__ void p2p_peer_gate_release(GinCtrl* ctrl, bool is_intra_sock) {
  atomicSub(&ctrl->p2p_active_peers, 1);
  if (is_intra_sock) {
    atom_add_acq_rel_gpu(&ctrl->p2p_wave_done, 1);
  }
}

struct SymOffsets {
  size_t meta_out;
  size_t meta_in;
  size_t stab2_out;
  size_t stab2_in;
  size_t stab2_in_stride;
  size_t disp_out;
  size_t disp_in;
  size_t disp_in_stride;
  size_t ret_pack_out;
  size_t ret_in;
  size_t ret_in_stride;
  size_t ret_idx_out;
  size_t ret_idx_in;
  size_t ret_idx_in_stride;
  size_t small_comb;
  size_t lsa_meta_flag;
  size_t lsa_disp_flag;
  size_t lsa_disp_prog;
  size_t lsa_disp_prog_stride;
  size_t lsa_ret_flag;
  size_t lsa_exit_flag;
  size_t total_bytes;
};

struct FusedEpArgs {
  const uint8_t* x_act;
  const uint8_t* x_sf;
  const __nv_bfloat16* x_bf16;
  const int64_t* topk_ids;
  const float* topk_w;
  __nv_bfloat16* out;

  const uint8_t* w1_ptr;
  const uint8_t* w2_ptr;
  const uint32_t* w1_sfb;
  const uint32_t* w2_sfb;
  size_t w1s_stride_u32;
  size_t w2s_stride_u32;
  int scale_layout;
  CUtensorMap w1_tmap;
  CUtensorMap w2_tmap;
  CUtensorMap x_tmap;
  CUtensorMap inter_tmap;

  ncclDevComm* dev_comm;
  ncclWindow_t win;
  uint8_t* sym_local;
  uint8_t* peer_lsa[kMaxWorld];
  SymOffsets off;

  uint8_t* inter;             // [max_rows, I/2 (fp4) or I (fp8)]
  uint32_t* inter_s;          // [max_rows, inter_s_words(I)]
  __nv_bfloat16* local_fold;  // [W, TCAP, H] BF16 pre-reduce accumulator
  uint8_t* ret_stage;         // [W, TCAP, R_RET] (GIN return staging, or local_sc when !kHasGin)
  uint16_t* ret_slot_of;      // [W, TCAP] GIN return slot lookup
  int* fcnt;                  // [W, TCAP, H/64] (M=256 uses H/256, M=64 uses H/64)
  int* fcnt_sc;               // [W, TCAP]
  uint64_t* g_ret_ring;       // [W, TCAP]
  int* grp_l1_done;           // [max_groups] per-group FC1 completion counter
  uint64_t* fc2_rdy_ring;     // [max_groups] epoch-tagged ready FC2 group ring (kTma160)
  uint64_t* grp_x_done;  // [max_groups] per-group progressive x_pool scatter counter (kTmaX128)
  uint8_t* x_pool;       // [max_rows, H/2 or H] contiguous per-expert pool (kTmaX128)
  uint32_t* x_sf_pool;   // [max_rows, inter_s_words(H)] contiguous scales (kTmaX128)
  uint2* row_meta;       // [max_rows] precomputed (wt, wk) for kTma160 FC2 epilogue
  int* ulist;            // [kPackCtas, TCAP * (W + TOPK)] single-pass LSA dispatch sort
  int* pos_table;        // [TCAP * TOPK] contiguous return slot table for kMid64 !kFold
  uint16_t* u_tok_map;   // [W, TCAP] progressive GIN/hybrid u_idx -> token t mapping
  int* p1_scratch;       // [3, kMaxWorld, kP1MaxP, kMaxEl] parallel Phase 1 scratch
  GinMap* gmap;
  GinCtrl* ctrl;

  int T, H, I, EL, W, TOPK, TCAP, ret_cap, rank;
  int el_logical;
  int K_SUB;
  int lag;
  int skew_cpi;
  int n_gin_ctx;
  uint32_t gin_mask;
  int comm_per_gin;
  int comm_per_lsa;
  int n_comm_lsa;
  int pf0_bytes;
  int ret_batch;
  float swiglu_limit;
  float routed_scale;
  int record_ts;
  int zero_barrier;
  const int32_t* expert_remap;
  int remap_len;
  uint32_t fp8_pace_sched;
  uint32_t fp8_pace_sched_skew;
  int p2p_gate;
  uint32_t tune_flags;
};

__device__ __forceinline__ int tune_word_mode(const FusedEpArgs& a) {
  return int(a.tune_flags & 0xFu);
}
__device__ __forceinline__ int tune_scat_mode(const FusedEpArgs& a) {
  return int((a.tune_flags >> 4) & 0xFu);
}
__device__ __forceinline__ int tune_lag_mode(const FusedEpArgs& a) {
  return int((a.tune_flags >> 8) & 0xFu);
}
__device__ __forceinline__ int tune_cpi_mode(const FusedEpArgs& a) {
  return int((a.tune_flags >> 12) & 0xFu);
}
__device__ __forceinline__ int tune_ret_pace(const FusedEpArgs& a) {
  return int((a.tune_flags >> 16) & 0xFu);
}
__device__ __forceinline__ int tune_disp_pace(const FusedEpArgs& a) {
  return int((a.tune_flags >> 20) & 0xFu);
}
__device__ __forceinline__ int tune_queue_mode(const FusedEpArgs& a) {
  return int((a.tune_flags >> 24) & 0xFu);
}
__device__ __forceinline__ int tune_ord_mode(const FusedEpArgs& a) {
  return int((a.tune_flags >> 28) & 0xFu);
}

__device__ __forceinline__ int eff_disp_pace(const FusedEpArgs& a, bool has_gin,
                                             bool is_fp8 = false) {
  const int dp = tune_disp_pace(a);
  if (dp != 0) return dp;
  return (has_gin && (a.T >= 2048 || (is_fp8 && a.T >= 1024))) ? 2 : 0;
}

__device__ __forceinline__ int eff_ret_pace(const FusedEpArgs& a, bool has_gin,
                                            bool is_fp8 = false) {
  const int rp = tune_ret_pace(a);
  if (rp != 0) return rp;
  return (has_gin && (a.T >= 2048 || (is_fp8 && a.T >= 1024))) ? 10 : 0;
}

__device__ __forceinline__ int calc_ret_shift(int expect_ret, int ret_pace, bool is_skewed) {
  if (ret_pace == 12) return 0;
  if (ret_pace == 13) return 1;
  if (ret_pace == 14) return 2;
  if (ret_pace == 9 || ret_pace == 15)
    return (expect_ret <= 128) ? 1 : ((expect_ret <= 512) ? 2 : 3);
  if (ret_pace == 10 || ret_pace == 11) return (expect_ret <= 256) ? 3 : 4;
  if (ret_pace == 3 && is_skewed) return 3;
  if (ret_pace == 8) return (expect_ret <= 96) ? 3 : ((expect_ret <= 512) ? 4 : 5);
  if (ret_pace == 4 || ret_pace == 5 || ret_pace == 6 || ret_pace == 7 ||
      (ret_pace == 1 && is_skewed))
    return (expect_ret <= 256) ? 2 : ((expect_ret <= 512) ? 3 : 4);
  return (expect_ret <= 256) ? 2 : ((expect_ret <= 512) ? 3 : 4);
}

__device__ __forceinline__ bool chunk_has_gin_row(const GinMap* gm, uint32_t gin_mask, int el,
                                                  int r0, int r1, int W) {
  for (int k = 0; k < W; ++k) {
    const int w = int(gm->w_ord[k]);
    if (((gin_mask >> w) & 1u) == 0u) continue;
    const int a0 = gm->w_off[el][k];
    const int a1 = gm->w_off[el][k + 1];
    if (a0 < r1 && a1 > r0) return true;
  }
  return false;
}

__device__ __forceinline__ int map_eid(const FusedEpArgs& a, int64_t raw_id, int64_t we64) {
  if (raw_id < 0) return -1;
  if (a.expert_remap != nullptr) {
    if (raw_id >= int64_t(a.remap_len)) return -1;
    const int mapped = __ldg(a.expert_remap + int(raw_id));
    return (mapped >= 0 && int64_t(mapped) < we64) ? mapped : -1;
  }
  return (raw_id < we64) ? int(raw_id) : -1;
}

template <bool kHasGin, ActDtype kAct, bool kHwUnpack = false>
struct FusedEpGeo {
  static constexpr bool kIsFp8 = (kAct == ActDtype::kFP8);
  static constexpr bool kHwUnpackFp8 = (kIsFp8 && kHwUnpack);
  static constexpr int kM = 256;
  static constexpr int kTileNH = 8;
  static constexpr int kR = 64;
  static constexpr int kStages = kHwUnpackFp8 ? 2 : 3;
  static constexpr int kWRowBytes = kHwUnpackFp8 ? 128 : 64;  // 16U4 SW128 (8G FP8) vs UINT8 SW64
  static constexpr int kWTxBytes = kM * 64;                   // 16384 B DRAM tx for all!
  static constexpr int kXRowBytes = kIsFp8 ? 128 : 64;
  static constexpr int kWBytes = kM * kWRowBytes;
  static constexpr int kXBytes = kR * kXRowBytes;
  static constexpr int kStageBytes = kWBytes + kXBytes;
  static constexpr int kRingsBytes = kStages * kStageBytes;

  // K-loop live region [0, kKloopWorkBytes): s_rings + s_sfb + s_meta + s_sfa.
  // Disjoint from Epilogue live region [0, kEpiWorkBytes): s_i8f32 + s_pre_meta (separated by
  // __syncthreads).
  static constexpr int kSfbOff = kRingsBytes;            // 256B-aligned (61440 / 73728 / 81920)
  static constexpr int kSfbBytes = 2 * kR * 16;          // 2048 B
  static constexpr int kMetaOff = kSfbOff + kSfbBytes;   // 256B-aligned (63488 / 75776 / 83968)
  static constexpr int kMetaBytes = kR * 16;             // 1024 B
  static constexpr int kSfaOff = kMetaOff + kMetaBytes;  // 256B-aligned (64512 / 76800 / 84992)
  static constexpr int kSfaBytes = kStages * 1024;       // 3072 B (FP4/FP8-SW) or 2048 B (FP8-HW)
  static constexpr int kKloopWorkBytes = ((kSfaOff + kSfaBytes) + 255) & ~255;

  static constexpr int kHalvesM = 4;
  static constexpr int kI8F32Bytes = kR * kHalvesM * 64 * 4;  // 65536 B
  static constexpr int kPreMetaOff = kI8F32Bytes;
  static constexpr int kEpiWorkBytes = ((kI8F32Bytes + 6 * kR * 4) + 255) & ~255;  // 67072 B
  static constexpr int kWorkBytes =
      (kKloopWorkBytes > kEpiWorkBytes) ? kKloopWorkBytes : kEpiWorkBytes;

  // Persistent region outside aliased work: barriers + scalars + decoupled async s_ret[kRetBufs].
  static constexpr int kBarOff = kWorkBytes;                      // 64 B
  static constexpr int kScalOff = kBarOff + 64;                   // 192 B (48 ints)
  static constexpr int kTailAligned = ((64 + 192) + 255) & ~255;  // 256 B

  static constexpr bool kDirectFp8 = (!kHasGin && kIsFp8);
  static constexpr int kRetOff = kWorkBytes + kTailAligned;
  static constexpr int kRetBufs = kDirectFp8 ? 0 : (kIsFp8 ? 1 : 2);
  static constexpr int kRetCap = kDirectFp8 ? 64 : (kHwUnpackFp8 ? 55 : 64);
  static constexpr int kRetSlotBytes = kRetCap * kM;
  static constexpr int kRetBytes = kRetBufs * kRetSlotBytes;
  static constexpr int kSmemBytes = kRetOff + kRetBytes;
  static_assert(kSmemBytes <= 101376, "FusedEpGeo SMEM exceeds SM120 99KB opt-in budget");
};

__device__ __forceinline__ void token_src(const GinMap* gm, int el, int r_idx, int W, int& w_out,
                                          int& i_out) {
  int k = 0;
  while (k < W - 1 && r_idx >= gm->w_off[el][k + 1]) ++k;
  w_out = int(gm->w_ord[k]);
  i_out = r_idx - gm->w_off[el][k];
}

struct TmaTask {
  int el;
  int rb;
  int r0;
  int nrow;
  int rbase;
  int is_l1;
  int my_gid;
  int is_last_ch;
};
static_assert(sizeof(TmaTask) == 32, "TmaTask must be 32 bytes");

__device__ __forceinline__ void st_shared_u32_tma(uint32_t addr, uint32_t v) {
  asm volatile("st.shared.u32 [%0], %1;" ::"r"(addr), "r"(v) : "memory");
}

}  // namespace fused_ep

#if defined(FUSED_EP_ONLY_TMA128) || defined(FUSED_EP_ONLY_TMA160) || defined(FUSED_EP_ONLY_TMA256)
namespace fused_ep {
__device__ __forceinline__ void atomic_add_smem_agg(int* base, int idx) {
  const unsigned m = __match_any_sync(__activemask(), idx);
  const int leader = __ffs(m) - 1;
  if ((int(threadIdx.x) & 31) == leader) atomicAdd(base + idx, __popc(m));
}
__device__ __forceinline__ int atomic_inc_smem_agg(int* base, int idx) {
  const unsigned mask = __activemask();
  const unsigned same = __match_any_sync(mask, idx);
  const int lane = int(threadIdx.x) & 31;
  const int leader = __ffs(same) - 1;
  int base_slot = 0;
  if (lane == leader) base_slot = atomicAdd(base + idx, __popc(same));
  base_slot = __shfl_sync(mask, base_slot, leader);
  return base_slot + __popc(same & ((1u << lane) - 1u));
}
}  // namespace fused_ep
#endif
#if !defined(FUSED_EP_ONLY_TMA128) && !defined(FUSED_EP_ONLY_TMA160) && \
    !defined(FUSED_EP_ONLY_TMA256)
// clang-format off
#include "fused_ep_small.cuh"
#include "fused_ep_mid64.cuh"
#include "fused_ep_mid128.cuh"
// clang-format on
#if !defined(FUSED_EP_SKIP_TMA128)
#include "fused_ep_tma128.cuh"
#endif
#include "fused_ep_fast160.cuh"
#endif
#ifdef FUSED_EP_ONLY_TMA128
#include "fused_ep_tma128.cuh"
#endif
#if !defined(FUSED_EP_SKIP_TMA160) && !defined(FUSED_EP_ONLY_LARGE256) && \
    !defined(FUSED_EP_ONLY_TMA128) && !defined(FUSED_EP_ONLY_TMA256)
#include "fused_ep_tma160.cuh"
#endif
#ifdef FUSED_EP_ONLY_TMA256
#include "fused_ep_tma256.cuh"
#endif

#if !defined(FUSED_EP_SKIP_LARGE256) && !defined(FUSED_EP_ONLY_TMA128) && \
    !defined(FUSED_EP_ONLY_TMA160) && !defined(FUSED_EP_ONLY_TMA256)
namespace fused_ep {

template <ActDtype kAct, bool kProg>
__device__ __forceinline__ void gin_comm_cta_run(const FusedEpArgs& a, uint8_t* dyn, int bid,
                                                 int warp, int lane, int epoch, int c_gin,
                                                 int gin_mhalf) {
  constexpr bool kIsFp8 = (kAct == ActDtype::kFP8);
  const int W = a.W, EL = a.EL, H = a.H, T = a.T, TOPK = a.TOPK, TCAP = a.TCAP;
  const int K_SUB = a.K_SUB;
  const int MS = meta_ints(EL);
  const int RX = int(kIsFp8 ? disp_row_bytes_fp8(H) : disp_row_bytes_fp4(H));
  const int R_RET = int(ret_row_bytes(H));
  const int MAX_R_DST = TCAP * TOPK;
  const uint32_t gin_mask = a.gin_mask;
  const size_t db_slot = (a.zero_barrier != 0) ? size_t(epoch & 1) : 0u;
  const size_t off_stab2_in = a.off.stab2_in + db_slot * a.off.stab2_in_stride;
  const size_t off_disp_in = a.off.disp_in + db_slot * a.off.disp_in_stride;
  const size_t off_ret_in = a.off.ret_in + db_slot * a.off.ret_in_stride;
  const size_t off_ret_idx_in = a.off.ret_idx_in + db_slot * a.off.ret_idx_in_stride;
  uint16_t* const ret_idx_in = reinterpret_cast<uint16_t*>(a.sym_local + off_ret_idx_in);
  int* const lsa_meta_flag = reinterpret_cast<int*>(a.sym_local + a.off.lsa_meta_flag);
  int* const lsa_disp_flag = reinterpret_cast<int*>(a.sym_local + a.off.lsa_disp_flag);

  const bool per_peer_comm = (a.comm_per_gin == 0);
  const int sub_c = per_peer_comm ? 0 : bid;
  int comm_peer_d = -1;
  if (per_peer_comm) {
    int n_gp = 0;
    for (int dd = 0; dd < W; ++dd) {
      if (dd != a.rank && ((gin_mask >> dd) & 1u) != 0u) {
        if (bid == n_gp) comm_peer_d = dd;
        ++n_gp;
      }
    }
  }
  const bool is_sender_w = per_peer_comm ? (comm_peer_d >= 0 && warp == 0) : (warp < W);
  const int sender_d = per_peer_comm ? comm_peer_d : warp;
  const bool is_waiter_w = per_peer_comm ? (comm_peer_d < 0 && warp == 0) : (bid == 0 && warp == 8);
  if (is_sender_w) {
    const int d = sender_d;
    const ncclTeam wt = ncclTeamWorld(*a.dev_comm);
    bool ok = true;
    auto put_disp_prog = [&](auto& gin_d, const ncclTeam& wt2, int peer, int u0, int u1,
                             ncclGinSignal_t sig, uint64_t add_u, bool attach_sig) {
      constexpr size_t kMaxChunk = 128u * 1024u;
      const size_t total = size_t(u1 - u0) * RX;
      const size_t dst_base = off_disp_in + (size_t(a.rank) * TCAP + u0) * RX;
      const size_t src_base = a.off.disp_out + (size_t(peer) * TCAP + u0) * RX;
      for (size_t off = 0; off < total; off += kMaxChunk) {
        const size_t len = min(kMaxChunk, total - off);
        if (!attach_sig || off + len < total) {
          gin_d.put(wt2, peer, a.win, dst_base + off, a.win, src_base + off, len, ncclGin_None{},
                    ncclGin_None{}, ncclCoopThread(), ncclGin_None{}, cuda::thread_scope_thread,
                    cuda::thread_scope_device);
        } else {
          gin_d.put(wt2, peer, a.win, dst_base + off, a.win, src_base + off, len,
                    ncclGin_StrongSignalAdd{sig, add_u}, ncclGin_None{}, ncclCoopThread(),
                    ncclGin_None{}, cuda::thread_scope_thread, cuda::thread_scope_device);
        }
      }
    };
    if (d != a.rank && ((gin_mask >> d) & 1u) != 0u && lane == 0) {
      const int ret_ctx =
          (c_gin >= 2 && a.n_gin_ctx > 1 + sub_c) ? (1 + sub_c) : ((a.n_gin_ctx > 1) ? 1 : 0);
      ncclGinRequest_t req_f{};
      ncclGinRequest_t req_d_f{};
      ncclGinRequest_t req_pace{};
      bool disp_flush_issued = false;
      if constexpr (kProg) {
        if (sub_c == 0) {
          ok = wait_ge_i32(&a.ctrl->route_ready[d], epoch, false);
          if (ok) {
            fence_acq_rel_sys();
            ncclGin_BackendOne<NCCL_NET_DEVICE_GIN_GDAKI> gin_d{*a.dev_comm, 0,
                                                                NCCL_GIN_RESOURCE_SHARING_THREAD};
            const int r_tot = a.ctrl->g_peer_r_tot[d];
            if (r_tot > 0) {
              gin_d.put(wt, d, a.win,
                        a.off.meta_in + (size_t(gin_mhalf) + size_t(a.rank) * MS) * sizeof(int),
                        a.win, a.off.meta_out + size_t(d) * MS * sizeof(int),
                        size_t(MS) * sizeof(int), ncclGin_None{}, ncclGin_None{}, ncclCoopThread(),
                        ncclGin_None{}, cuda::thread_scope_thread, cuda::thread_scope_device,
                        ncclGinOptFlagsAggregateRequests);
              constexpr size_t kMaxStabChunk = 128u * 1024u;
              const size_t st_total = size_t(r_tot) * sizeof(uint2);
              const size_t st_dst = off_stab2_in + size_t(a.rank) * MAX_R_DST * sizeof(uint2);
              const size_t st_src = a.off.stab2_out + size_t(d) * MAX_R_DST * sizeof(uint2);
              for (size_t off = 0; off < st_total; off += kMaxStabChunk) {
                const size_t len = min(kMaxStabChunk, st_total - off);
                if (off + len < st_total) {
                  gin_d.put(wt, d, a.win, st_dst + off, a.win, st_src + off, len, ncclGin_None{},
                            ncclGin_None{}, ncclCoopThread(), ncclGin_None{},
                            cuda::thread_scope_thread, cuda::thread_scope_device);
                } else {
                  gin_d.put(wt, d, a.win, st_dst + off, a.win, st_src + off, len,
                            ncclGin_StrongSignalAdd{sig_meta(a.rank, W), 1ull}, ncclGin_None{},
                            ncclCoopThread(), ncclGin_None{}, cuda::thread_scope_thread,
                            cuda::thread_scope_device);
                }
              }
            } else {
              gin_d.put(wt, d, a.win,
                        a.off.meta_in + (size_t(gin_mhalf) + size_t(a.rank) * MS) * sizeof(int),
                        a.win, a.off.meta_out + size_t(d) * MS * sizeof(int),
                        size_t(MS) * sizeof(int),
                        ncclGin_StrongSignalAdd{sig_meta(a.rank, W), 1ull}, ncclGin_None{},
                        ncclCoopThread(), ncclGin_None{}, cuda::thread_scope_thread,
                        cuda::thread_scope_device);
            }
            const int u_tot = a.ctrl->g_peer_u_tot[d];
            const bool pace_disp = (T >= 1024) && (r_tot * W * 2 > T * TOPK * 3);
            const int u_step_raw = max(64, ((u_tot + 7) / 8 + 63) & ~63);
            const int u_step_cap = (T >= 2048) ? (kIsFp8 ? 64 : 128) : (kIsFp8 ? 128 : 256);
            const int u_step = pace_disp ? min(u_step_cap, u_step_raw) : u_step_raw;
            int u_sent = 0;
            bool has_disp_pace = false;
            const uint64_t t0_d = gtime();
            while (u_sent < u_tot && ok) {
              const int u_rdy = ld_acq_gpu_i32(&a.ctrl->disp_pack_prog[d]);
              if (u_rdy > u_sent) {
                const int cap = (u_sent == 0) ? 64 : u_step;
                const int u_next = min(u_rdy, min(u_tot, u_sent + cap));
                fence_acq_rel_sys();
                put_disp_prog(gin_d, wt, d, u_sent, u_next, sig_disp_u(a.rank, W),
                              uint64_t(u_next - u_sent), true);
                u_sent = u_next;
                if (pace_disp && u_sent < u_tot) {
                  if (has_disp_pace) {
                    gin_d.wait(req_pace, ncclCoopThread(), ncclGin_None{},
                               cuda::memory_order_acquire);
                  }
                  gin_d.flushAsync(wt, uint32_t(d), &req_pace, ncclCoopThread());
                  has_disp_pace = true;
                }
              } else {
                if (gtime() - t0_d > kSpinNs) {
                  ok = false;
                  atomicCAS(&a.ctrl->err_code, 0, kErrDispWait);
                  atomicAdd(&a.ctrl->err_count, 1);
                } else {
                  asm volatile("nanosleep.u32 32;");
                }
              }
            }
            if (has_disp_pace) {
              gin_d.wait(req_pace, ncclCoopThread(), ncclGin_None{}, cuda::memory_order_acquire);
            }
            if (ok && ret_ctx != 0) {
              gin_d.flushAsync(wt, uint32_t(d), &req_d_f, ncclCoopThread());
              disp_flush_issued = true;
            }
          }
        }
      } else {
        auto put_disp_chunked = [&](auto& gin_d, const ncclTeam& wt2, int peer, int u0, int u1,
                                    ncclGinSignal_t sig) {
          if (u1 > u0) {
            put_disp_prog(gin_d, wt2, peer, u0, u1, sig, 1ull, true);
          } else {
            gin_d.signal(wt2, peer, ncclGin_StrongSignalAdd{sig, 1ull}, ncclCoopThread(),
                         ncclGin_None{}, cuda::thread_scope_system, cuda::thread_scope_system);
          }
        };
        if (sub_c == 0) {
          fence_acq_rel_sys();
          ncclGin_BackendOne<NCCL_NET_DEVICE_GIN_GDAKI> gin_d{*a.dev_comm, 0,
                                                              NCCL_GIN_RESOURCE_SHARING_THREAD};
          gin_d.put(wt, d, a.win,
                    a.off.meta_in + (size_t(gin_mhalf) + size_t(a.rank) * MS) * sizeof(int), a.win,
                    a.off.meta_out + size_t(d) * MS * sizeof(int), size_t(MS) * sizeof(int),
                    ncclGin_None{}, ncclGin_None{}, ncclCoopThread(), ncclGin_None{},
                    cuda::thread_scope_system, cuda::thread_scope_system,
                    ncclGinOptFlagsAggregateRequests);
          const int r0 = a.ctrl->g_sub_r_off[d * (kMaxSub + 1) + 0];
          const int r1 = a.ctrl->g_sub_r_off[d * (kMaxSub + 1) + 1];
          if (r1 > r0) {
            gin_d.put(wt, d, a.win,
                      off_stab2_in + (size_t(a.rank) * MAX_R_DST + r0) * sizeof(uint2), a.win,
                      a.off.stab2_out + (size_t(d) * MAX_R_DST + r0) * sizeof(uint2),
                      size_t(r1 - r0) * sizeof(uint2), ncclGin_None{}, ncclGin_None{},
                      ncclCoopThread(), ncclGin_None{}, cuda::thread_scope_system,
                      cuda::thread_scope_system, ncclGinOptFlagsAggregateRequests);
          }
          const int u0 = a.ctrl->g_sub_u_off[d * (kMaxSub + 1) + 0];
          const int u1 = a.ctrl->g_sub_u_off[d * (kMaxSub + 1) + 1];
          put_disp_chunked(gin_d, wt, d, u0, u1, sig_disp(a.rank, 0, W));
        }
        if (sub_c == 0 && K_SUB > 1) {
          ok = wait_ge_i32(&a.ctrl->p1d_ready, epoch, false);
          if (ok) {
            fence_acq_rel_sys();
            ncclGin_BackendOne<NCCL_NET_DEVICE_GIN_GDAKI> gin_d{*a.dev_comm, 0,
                                                                NCCL_GIN_RESOURCE_SHARING_THREAD};
            for (int s = 1; s < K_SUB; ++s) {
              const int r0 = a.ctrl->g_sub_r_off[d * (kMaxSub + 1) + s];
              const int r1 = a.ctrl->g_sub_r_off[d * (kMaxSub + 1) + s + 1];
              if (r1 > r0) {
                gin_d.put(wt, d, a.win,
                          off_stab2_in + (size_t(a.rank) * MAX_R_DST + r0) * sizeof(uint2), a.win,
                          a.off.stab2_out + (size_t(d) * MAX_R_DST + r0) * sizeof(uint2),
                          size_t(r1 - r0) * sizeof(uint2), ncclGin_None{}, ncclGin_None{},
                          ncclCoopThread(), ncclGin_None{}, cuda::thread_scope_system,
                          cuda::thread_scope_system, ncclGinOptFlagsAggregateRequests);
              }
              const int u0 = a.ctrl->g_sub_u_off[d * (kMaxSub + 1) + s];
              const int u1 = a.ctrl->g_sub_u_off[d * (kMaxSub + 1) + s + 1];
              put_disp_chunked(gin_d, wt, d, u0, u1, sig_disp(a.rank, s, W));
            }
          }
        }
        if (sub_c == 0 && ok && ret_ctx != 0) {
          ncclGin_BackendOne<NCCL_NET_DEVICE_GIN_GDAKI> gin_d{*a.dev_comm, 0,
                                                              NCCL_GIN_RESOURCE_SHARING_THREAD};
          gin_d.flushAsync(wt, uint32_t(d), &req_d_f, ncclCoopThread());
          disp_flush_issued = true;
        }
      }
      if (ok) {
        ok = wait_ge_i32(&a.ctrl->gmap_ready, epoch, false);
        if (ok && a.ctrl->gmap_err == epoch) ok = false;
      }
      ncclGin_BackendOne<NCCL_NET_DEVICE_GIN_GDAKI> gin_r{*a.dev_comm, ret_ctx,
                                                          NCCL_GIN_RESOURCE_SHARING_THREAD};
      if (ok) {
        constexpr int kMaxPackBatch = 128;
        const int expect_ret = a.gmap->expect_ret[d];
        const int batch_lim = max(1, min(kMaxPackBatch, a.gmap->ret_batch_eff));
        const uint64_t* const ring = a.g_ret_ring + size_t(d) * TCAP;
        const uint64_t t0 = gtime();
        int ret_inflight = 0;
        bool has_ret_pace = false;

        while (ok) {
          const int s0 = atomicAdd(&a.ctrl->g_ret_tail[d], batch_lim);
          if (s0 >= expect_ret) break;
          const int nb = min(batch_lim, expect_ret - s0);
          for (int bi = 0; bi < nb; ++bi) {
            while (true) {
              const uint64_t entry = ld_acq_gpu_u64(ring + s0 + bi);
              if (uint32_t(entry >> 32) == uint32_t(epoch)) break;
              if (gtime() - t0 > kSpinNs) {
                ok = false;
                atomicCAS(&a.ctrl->err_code, 0, kErrRingWait);
                atomicAdd(&a.ctrl->err_count, 1);
                break;
              }
              asm volatile("nanosleep.u32 32;");
            }
            if (!ok) break;
          }
          if (!ok) break;
          fence_acq_rel_sys();
          gin_r.put(wt, d, a.win, off_ret_idx_in + (size_t(a.rank) * TCAP + s0) * sizeof(uint16_t),
                    a.win, a.off.ret_idx_out + (size_t(d) * TCAP + s0) * sizeof(uint16_t),
                    size_t(nb) * sizeof(uint16_t), ncclGin_None{}, ncclGin_None{}, ncclCoopThread(),
                    ncclGin_None{}, cuda::thread_scope_thread, cuda::thread_scope_device,
                    ncclGinOptFlagsAggregateRequests);
          const size_t dst_off = off_ret_in + (size_t(a.rank) * TCAP + s0) * R_RET;
          const size_t src_off = a.off.ret_pack_out + (size_t(d) * TCAP + s0) * R_RET;
          gin_r.put(wt, d, a.win, dst_off, a.win, src_off, size_t(nb) * R_RET, ncclGin_None{},
                    ncclGin_None{}, ncclCoopThread(), ncclGin_None{}, cuda::thread_scope_thread,
                    cuda::thread_scope_device);
          if (T >= 1024 && a.gmap->is_skewed) {
            ++ret_inflight;
            const int ret_pace_win = (T >= 2048 || batch_lim >= 48) ? 2 : 3;
            if (ret_inflight >= ret_pace_win) {
              if (has_ret_pace) {
                gin_r.wait(req_pace, ncclCoopThread(), ncclGin_None{}, cuda::memory_order_acquire);
              }
              gin_r.flushAsync(wt, uint32_t(d), &req_pace, ncclCoopThread());
              has_ret_pace = true;
              ret_inflight = 0;
            }
          }
        }
        if (has_ret_pace) {
          gin_r.wait(req_pace, ncclCoopThread(), ncclGin_None{}, cuda::memory_order_acquire);
        }
      }

      if (ok) {
        gin_r.signal(wt, d, ncclGin_StrongSignalAdd{sig_ret(a.rank, W), 1ull}, ncclCoopThread(),
                     ncclGin_None{}, cuda::thread_scope_thread, cuda::thread_scope_device);
      }
      gin_r.flushAsync(wt, uint32_t(d), &req_f, ncclCoopThread());
      gin_r.wait(req_f, ncclCoopThread(), ncclGin_None{}, cuda::memory_order_acquire);
      if (sub_c == 0) {
        ncclGin_BackendOne<NCCL_NET_DEVICE_GIN_GDAKI> gin_d{*a.dev_comm, 0,
                                                            NCCL_GIN_RESOURCE_SHARING_THREAD};
        if (!disp_flush_issued) {
          gin_d.flushAsync(wt, uint32_t(d), &req_d_f, ncclCoopThread());
        }
        gin_d.wait(req_d_f, ncclCoopThread(), ncclGin_None{}, cuda::memory_order_acquire);
      }
    }
  } else if (is_waiter_w) {
    ncclGin_BackendOne<NCCL_NET_DEVICE_GIN_GDAKI> gin_d{*a.dev_comm, 0,
                                                        NCCL_GIN_RESOURCE_SHARING_THREAD};
    const int ret_ctx0 = (a.n_gin_ctx > 1) ? 1 : 0;
    const int ret_ctx1 = (a.n_gin_ctx > 2) ? 2 : ret_ctx0;
    ncclGin_BackendOne<NCCL_NET_DEVICE_GIN_GDAKI> gin_r0{*a.dev_comm, ret_ctx0,
                                                         NCCL_GIN_RESOURCE_SHARING_THREAD};
    ncclGin_BackendOne<NCCL_NET_DEVICE_GIN_GDAKI> gin_r1{*a.dev_comm, ret_ctx1,
                                                         NCCL_GIN_RESOURCE_SHARING_THREAD};
    const uint64_t t0 = gtime();
    int ok_i = 1;
    if constexpr (kProg) {
      // Parallel W-lane meta wait: each lane w in 0..W-1 polls its own peer simultaneously!
      int ok_l = 1;
      if (lane < W) {
        if (lane == a.rank) {
          if (!wait_ge_i32(&a.ctrl->local_meta_flag, epoch, false)) ok_l = 0;
        } else if ((gin_mask >> lane) & 1u) {
          const ncclGinSignal_t sg = sig_meta(lane, W);
          const uint64_t target_sig = a.ctrl->gin_ep_prog[lane] + 1ull;
          while (gin_d.readSignal(sg, 64, cuda::memory_order_acquire) < target_sig) {
            if (gtime() - t0 > kSpinNs) {
              ok_l = 0;
              break;
            }
            asm volatile("nanosleep.u32 32;");
          }
        } else {
          if (!wait_ge_i32(lsa_meta_flag + lane, epoch, true)) ok_l = 0;
        }
      }
      ok_i = __all_sync(0xffffffffu, ok_l != 0) ? 1 : 0;
      if (lane == 0) {
        if (ok_i) {
          if (a.record_ts) a.ctrl->ts[3] = gtime();
          st_rel_gpu_i32(&a.ctrl->disp_ready[0], epoch);
        } else {
          atomicCAS(&a.ctrl->err_code, 0, kErrDispWait);
          atomicAdd(&a.ctrl->err_count, 1);
          a.ctrl->gmap_err = epoch;
          st_rel_gpu_i32(&a.ctrl->disp_ready[0], epoch);
        }
      }
      ok_i = __shfl_sync(0xffffffffu, ok_i, 0);
      if (ok_i) {
        if (lane == 0) {
          if (!wait_ge_i32(&a.ctrl->gmap_ready, epoch, false) || a.ctrl->gmap_err == epoch)
            ok_i = 0;
        }
        ok_i = __shfl_sync(0xffffffffu, ok_i, 0);
      }
      uint32_t disp_pending = 0u;
      uint32_t ret_pending = ok_i ? gin_mask : 0u;
      int* const expect_u = reinterpret_cast<int*>(dyn);
      uint32_t* const last_u = reinterpret_cast<uint32_t*>(dyn + 32);
      if (ok_i && lane == 0) {
        for (int w = 0; w < W; ++w) {
          expect_u[w] = a.gmap->expect_ret[w];
          last_u[w] = 0u;
          if ((gin_mask >> w) & 1u) {
            st_rel_gpu_u64(&a.ctrl->disp_u_ready[w], prog_val64(uint32_t(epoch), 0u));
            if (expect_u[w] > 0) disp_pending |= (1u << w);
          }
        }
      }
      disp_pending = __shfl_sync(0xffffffffu, disp_pending, 0);
      while ((disp_pending | ret_pending) && ok_i) {
        int ready_w = -1;
        int progressed = 0;
        if (lane == 0) {
          for (int w = 0; w < W; ++w) {
            if (!((disp_pending >> w) & 1u)) continue;
            const uint64_t cur64 =
                gin_d.readSignal(sig_disp_u(w, W), 64, cuda::memory_order_acquire) -
                a.ctrl->gin_disp_u_base[w];
            const uint32_t u_rdy = uint32_t(min(cur64, uint64_t(expect_u[w])));
            if (u_rdy > last_u[w]) {
              last_u[w] = u_rdy;
              st_rel_gpu_u64(&a.ctrl->disp_u_ready[w], prog_val64(uint32_t(epoch), u_rdy));
              progressed = 1;
              if (int(u_rdy) >= expect_u[w]) {
                disp_pending &= ~(1u << w);
                if (disp_pending == 0u && a.record_ts) a.ctrl->ts[4] = gtime();
              }
            }
          }
          for (int w = 0; w < W; ++w) {
            if (!((ret_pending >> w) & 1u)) continue;
            const uint64_t target_sig = a.ctrl->gin_ep[w] + 1ull;
            bool done_w =
                (gin_r0.readSignal(sig_ret(w, W), 64, cuda::memory_order_acquire) >= target_sig);
            if (c_gin >= 2) {
              const uint64_t target_sig_r1 = a.ctrl->gin_ep_r1[w] + 1ull;
              done_w = done_w && (gin_r1.readSignal(sig_ret(w, W), 64,
                                                    cuda::memory_order_acquire) >= target_sig_r1);
            }
            if (done_w) {
              ready_w = w;
              progressed = 1;
              break;
            }
          }
          if (!progressed) {
            if (gtime() - t0 > kSpinNs) {
              ok_i = 0;
              atomicCAS(&a.ctrl->err_code, 0, disp_pending ? kErrDispWait : kErrRetWait);
              atomicAdd(&a.ctrl->err_count, 1);
            } else {
              asm volatile("nanosleep.u32 32;");
            }
          }
        }
        ready_w = __shfl_sync(0xffffffffu, ready_w, 0);
        ok_i = __shfl_sync(0xffffffffu, ok_i, 0);
        disp_pending = __shfl_sync(0xffffffffu, disp_pending, 0);
        if (ready_w >= 0) {
          const int n_u = ld_acq_gpu_i32(&a.ctrl->g_peer_u_tot[ready_w]);
          const uint16_t* const ridx = ret_idx_in + size_t(ready_w) * TCAP;
          uint16_t* const slot_tbl = a.ret_slot_of + size_t(ready_w) * TCAP;
          for (int i = lane; i < n_u; i += 32) {
            const uint16_t tok = __ldcg(ridx + i);
            slot_tbl[tok] = uint16_t(i);
          }
          fence_acq_rel_gpu();
          __syncwarp();
          if (lane == 0) st_rel_gpu_i32(&a.ctrl->ret_peer_ready[ready_w], epoch);
          ret_pending &= ~(1u << ready_w);
        }
      }
    } else {
      for (int s = 0; s < K_SUB && ok_i; ++s) {
        if (lane == 0) {
          if (!wait_ge_i32(&a.ctrl->local_disp_flag[s], epoch, false)) ok_i = 0;
          for (int w = 0; w < W && ok_i; ++w) {
            if (w == a.rank) continue;
            if ((gin_mask >> w) & 1u) {
              const ncclGinSignal_t sg = sig_disp(w, s, W);
              const uint64_t target_sig = a.ctrl->gin_ep_ksub[w] + 1ull;
              while (gin_d.readSignal(sg, 64, cuda::memory_order_acquire) < target_sig) {
                if (gtime() - t0 > kSpinNs) {
                  ok_i = 0;
                  break;
                }
                asm volatile("nanosleep.u32 32;");
              }
            } else {
              if (!wait_ge_i32(lsa_disp_flag + w * kMaxSub + s, epoch, true)) ok_i = 0;
            }
          }
          if (ok_i) {
            if (s == 0 && a.record_ts) a.ctrl->ts[3] = gtime();
            if (s == K_SUB - 1 && a.record_ts) a.ctrl->ts[4] = gtime();
            st_rel_gpu_i32(&a.ctrl->disp_ready[s], epoch);
          } else {
            atomicCAS(&a.ctrl->err_code, 0, kErrDispWait);
            atomicAdd(&a.ctrl->err_count, 1);
            a.ctrl->gmap_err = epoch;
            st_rel_gpu_i32(&a.ctrl->disp_ready[0], epoch);
          }
        }
        ok_i = __shfl_sync(0xffffffffu, ok_i, 0);
      }
      uint32_t pending = gin_mask;
      while (pending && ok_i) {
        int ready_w = -1;
        if (lane == 0) {
          for (int w = 0; w < W; ++w) {
            if (!((pending >> w) & 1u)) continue;
            const uint64_t target_sig = a.ctrl->gin_ep[w] + 1ull;
            bool done_w =
                (gin_r0.readSignal(sig_ret(w, W), 64, cuda::memory_order_acquire) >= target_sig);
            if (c_gin >= 2) {
              const uint64_t target_sig_r1 = a.ctrl->gin_ep_r1[w] + 1ull;
              done_w = done_w && (gin_r1.readSignal(sig_ret(w, W), 64,
                                                    cuda::memory_order_acquire) >= target_sig_r1);
            }
            if (done_w) {
              ready_w = w;
              break;
            }
          }
          if (ready_w < 0) {
            if (gtime() - t0 > kSpinNs) {
              ok_i = 0;
              atomicCAS(&a.ctrl->err_code, 0, kErrRetWait);
              atomicAdd(&a.ctrl->err_count, 1);
            } else {
              asm volatile("nanosleep.u32 32;");
            }
          }
        }
        ready_w = __shfl_sync(0xffffffffu, ready_w, 0);
        ok_i = __shfl_sync(0xffffffffu, ok_i, 0);
        if (ready_w >= 0) {
          const int n_u = a.ctrl->g_sub_u_off[ready_w * (kMaxSub + 1) + K_SUB];
          const uint16_t* const ridx = ret_idx_in + size_t(ready_w) * TCAP;
          uint16_t* const slot_tbl = a.ret_slot_of + size_t(ready_w) * TCAP;
          for (int i = lane; i < n_u; i += 32) {
            const uint16_t tok = __ldcg(ridx + i);
            slot_tbl[tok] = uint16_t(i);
          }
          fence_acq_rel_gpu();
          __syncwarp();
          if (lane == 0) st_rel_gpu_i32(&a.ctrl->ret_peer_ready[ready_w], epoch);
          pending &= ~(1u << ready_w);
        }
      }
    }
    if (ok_i && lane == 0 && a.record_ts) a.ctrl->ts[6] = gtime();
  }
  __syncthreads();
}

// =================================================================================================
// UNIFIED SINGLE-PIPELINE PERSISTENT KERNEL: <kHasGin, kAct>
// =================================================================================================
template <bool kHasGin, ActDtype kAct, bool kProg = false, bool kHwUnpack = false>
__global__ void __launch_bounds__(kThreads, 1)
    fused_ep_kernel(const __grid_constant__ FusedEpArgs a) {
  using G = FusedEpGeo<kHasGin, kAct, kHwUnpack>;
  constexpr bool kIsFp8 = (kAct == ActDtype::kFP8);
  extern __shared__ __align__(1024) uint8_t dyn[];
  const uint32_t sbase = smem_u32(dyn);
  const uint32_t wfull = sbase + G::kBarOff;
  const uint32_t wempty = wfull + 32;
  int* const s_scal = reinterpret_cast<int*>(dyn + G::kScalOff);
  int& s_item = s_scal[0];
  int& s_ok = s_scal[1];
  int& s_el = s_scal[2];
  int& s_rb = s_scal[3];
  int& s_l1 = s_scal[4];
  int& s_c0 = s_scal[5];
  int& s_c1 = s_scal[6];
  int& s_cs = s_scal[7];
  int& s_ne = s_scal[8];
  int& s_rbase = s_scal[9];
  int& s_yrow = s_scal[10];
  int& s_n_last = s_scal[11];
  int& s_n_send = s_scal[12];
  int& s_ch = s_scal[13];
  int& s_rem_rdy = s_scal[14];
  int& s_rem_ok = s_scal[15];
  int& s_need_rdy = s_scal[16];
  int& s_total_g = s_scal[17];
  int& s_n_sc_flush = s_scal[18];
  int& s_cur_step = s_scal[19];
  unsigned* const s_rdy = reinterpret_cast<unsigned*>(s_scal + 20);
  int& s_cur_item_off = s_scal[24];
  int& s_local_fc2 = s_scal[25];
  int& s_lag =
      s_scal[26];  // dual-use: err_count_entry at entry -> s_lag in Phase 4 (disjoint lifetimes)
  int& s_total_items = s_scal[27];
  int& s_my_gid = s_scal[28];
  int& s_ret_fl = s_scal[29];
  int& s_ret_slot = s_scal[30];
  int& s_n_gin_pack = s_scal[31];
  int* const s_need_u = s_scal + 32;  // [kMaxWorld] per-chunk progressive disp wait targets
  int& s_cstep = s_scal[40];

  const int tid = int(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bid = int(blockIdx.x);
  const int ncta = int(gridDim.x);
  const int W = a.W, EL = a.EL, H = a.H, I = a.I, T = a.T, TOPK = a.TOPK, TCAP = a.TCAP;
  const int K_SUB = a.K_SUB;
  const int MS = meta_ints(EL);
  const int MS_LSA = meta_ints_lsa(EL);
  const int NC = (!kHasGin && !kProg) ? a.n_comm_lsa : 0;
  const int act_stride = kIsFp8 ? H : (H >> 1);
  const int inter_stride = kIsFp8 ? I : (I >> 1);
  const int RX = int(kIsFp8 ? disp_row_bytes_fp8(H) : disp_row_bytes_fp4(H));
  const int R_RET = int(ret_row_bytes(H));
  const int SC_BYTES = int(ret_scale_bytes(H));
  const int MAX_R_DST = TCAP * TOPK;
  const uint32_t gin_mask = kHasGin ? a.gin_mask : 0u;
  const uint32_t all_rem_mask = ((1u << W) - 1u) & ~(1u << a.rank);
  const bool has_lsa_peer = kHasGin && ((all_rem_mask & ~gin_mask) != 0u);

  if (tid == 0) {
    prefetch_tmap(&a.w1_tmap);
    prefetch_tmap(&a.w2_tmap);
#pragma unroll
    for (int st = 0; st < G::kStages; ++st) {
      mbar_init(wfull + st * 8, 1 + 32);
      mbar_init(wempty + st * 8, kMathWarps);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    s_scal[0] = a.ctrl->epoch + 1;
    s_scal[41] = ld_acq_gpu_i32(&a.ctrl->err_count);
    s_scal[44] = (a.zero_barrier != 0) ? (s_scal[0] & 1) : 0;
    if constexpr (kHasGin) {
      int cg = 1, nc = 0;
      if (W > 1) {
        if (a.comm_per_gin == 0) {
          cg = 1;
          nc = __popc(gin_mask) + 1;
        } else {
          cg = (a.n_gin_ctx >= 3 && a.comm_per_gin >= 2) ? 2 : 1;
          nc = cg;
        }
      }
      s_scal[42] = cg;
      s_scal[43] = nc;
    }
    if (bid == 0 && a.record_ts) a.ctrl->ts[0] = gtime();
  }
  if (tid < kMaxEl / 32) s_rdy[tid] = 0u;
  __syncthreads();
  const int c_gin = kHasGin ? s_scal[42] : 1;
  const int n_comm_ctas = kHasGin ? s_scal[43] : 0;
  const int epoch = s_scal[0];
  int* const meta_out = reinterpret_cast<int*>(a.sym_local + a.off.meta_out);
  auto db_slot_fn = [&]() -> size_t { return size_t(s_scal[44]); };
  auto off_stab2_in_fn = [&]() -> size_t {
    return a.off.stab2_in + db_slot_fn() * a.off.stab2_in_stride;
  };
  auto off_disp_in_fn = [&]() -> size_t {
    return a.off.disp_in + db_slot_fn() * a.off.disp_in_stride;
  };
  auto off_ret_in_fn = [&]() -> size_t {
    return a.off.ret_in + db_slot_fn() * a.off.ret_in_stride;
  };
  auto off_lsa_disp_prog_fn = [&]() -> size_t {
    return a.off.lsa_disp_prog + db_slot_fn() * a.off.lsa_disp_prog_stride;
  };
  const size_t db_slot = db_slot_fn();
  const size_t off_stab2_in = a.off.stab2_in + db_slot * a.off.stab2_in_stride;
  const size_t off_disp_in = a.off.disp_in + db_slot * a.off.disp_in_stride;
  const size_t off_lsa_disp_prog = a.off.lsa_disp_prog + db_slot * a.off.lsa_disp_prog_stride;
  int* const meta_in = reinterpret_cast<int*>(a.sym_local + a.off.meta_in);
  uint2* const stab2_out = reinterpret_cast<uint2*>(a.sym_local + a.off.stab2_out);
  uint8_t* const disp_out = a.sym_local + a.off.disp_out;
  uint8_t* const ret_pack_out = a.sym_local + a.off.ret_pack_out;
  int* const lsa_meta_flag = reinterpret_cast<int*>(a.sym_local + a.off.lsa_meta_flag);
  int* const lsa_ret_flag = reinterpret_cast<int*>(a.sym_local + a.off.lsa_ret_flag);
  const int my_proto = proto_sig_v10(0, NC, int(kAct), H >> 8, TOPK, EL);
  const int gin_mhalf = (epoch & 1) * W * MS_LSA;
  const int64_t we64 = int64_t(W) * EL;
  const int total_warps = ncta * kTotalWarps;
  const int gwarp = bid * kTotalWarps + warp;

  // ===============================================================================================
  // PHASE 1A / 1B / 1C:
  //   - kHasGin=true:  ZERO grid.sync! W tail CTAs build meta + stab2 + u_tok_map in 64-token
  //   tiles!
  //   - kHasGin=false: ZERO grid.sync! W tail CTAs exchange route meta || NC CTAs 1-pass ulist
  //   bulk_s2g
  // ===============================================================================================
  if constexpr (kProg) {
    const int d = ncta - 1 - bid;
    if (d >= 0 && d < W) {
      int* const s_el_cnt = reinterpret_cast<int*>(dyn);
      int* const s_u_cnt = s_el_cnt + kMaxEl;
      int* const s_el_cur = s_u_cnt + kMaxEl;
      int* const s_u_cur = s_el_cur + kMaxEl;
      int16_t* const s_ids = reinterpret_cast<int16_t*>(dyn + 2048);
      for (int u = tid; u < EL; u += kThreads) s_el_cnt[u] = s_u_cnt[u] = 0;
      __syncthreads();
      constexpr int kTileT0 = 256;
      for (int tbase = 0; tbase < T; tbase += kTileT0) {
        const int ntk = min(kTileT0, T - tbase);
        const int ntot = ntk * TOPK;
        const int64_t* const g_ids = a.topk_ids + size_t(tbase) * TOPK;
        for (int u = tid; u < ntot; u += kThreads) {
          const int64_t id = g_ids[u];
          s_ids[u] = static_cast<int16_t>(map_eid(a, id, we64));
        }
        __syncthreads();
        for (int lt = tid; lt < ntk; lt += kThreads) {
          const int16_t* const tid_p = s_ids + lt * TOPK;
          int er[kMaxTopk];
#pragma unroll
          for (int k = 0; k < kMaxTopk; ++k) {
            int e = (k < TOPK) ? int(tid_p[k]) : -1;
            if (e >= 0) {
#pragma unroll
              for (int j = 0; j < k; ++j)
                if (er[j] == e) e = -1;
            }
            er[k] = e;
          }
          int fs = EL;
#pragma unroll
          for (int k = 0; k < kMaxTopk; ++k) {
            const int e = er[k];
            if (e < 0) continue;
            const int own = e / EL;
            if (own == d) {
              const int loc = e - d * EL;
              atomic_add_smem_agg(s_el_cnt, loc);
              fs = min(fs, loc);
            }
          }
          if (fs < EL) atomic_add_smem_agg(s_u_cnt, fs);
        }
        __syncthreads();
      }
      const bool d_is_gin = kHasGin && (d != a.rank) && (((gin_mask >> d) & 1u) != 0u);
      int* const mo = (d == a.rank)
                          ? (meta_in + gin_mhalf + size_t(a.rank) * MS)
                          : (d_is_gin ? (meta_out + size_t(d) * MS)
                                      : (reinterpret_cast<int*>(a.peer_lsa[d] + a.off.meta_in) +
                                         gin_mhalf + size_t(a.rank) * MS));
      if (warp == 0) {
        int r_run = 0, u_run = 0;
        for (int base = 0; base < EL; base += 32) {
          const int el = base + lane;
          const int c = (el < EL) ? s_el_cnt[el] : 0;
          const int u = (el < EL) ? s_u_cnt[el] : 0;
          int ic = c, iu = u;
#pragma unroll
          for (int o = 1; o < 32; o <<= 1) {
            const int yc = __shfl_up_sync(0xffffffffu, ic, o);
            const int yu = __shfl_up_sync(0xffffffffu, iu, o);
            if (lane >= o) {
              ic += yc;
              iu += yu;
            }
          }
          if (el < EL) {
            mo[el] = c;
            s_el_cur[el] = r_run + ic - c;
            s_u_cur[el] = u_run + iu - u;
          }
          r_run += __shfl_sync(0xffffffffu, ic, 31);
          u_run += __shfl_sync(0xffffffffu, iu, 31);
        }
        if (lane == 0) {
          mo[EL] = u_run;
          mo[EL + 1] = r_run;
          mo[EL + 2] = T;
          mo[EL + 3] = my_proto;
          a.ctrl->g_peer_u_tot[d] = u_run;
          a.ctrl->g_peer_r_tot[d] = r_run;
        }
      }
      __syncthreads();
      uint2* const st_dst =
          (d == a.rank) ? ((reinterpret_cast<uint2*>(a.sym_local + off_stab2_in_fn())) +
                           size_t(a.rank) * MAX_R_DST)
                        : (d_is_gin ? (stab2_out + size_t(d) * MAX_R_DST)
                                    : (reinterpret_cast<uint2*>(a.peer_lsa[d] + off_stab2_in) +
                                       size_t(a.rank) * MAX_R_DST));
      constexpr int kTileT1 = 256;
      uint32_t* const s_w = reinterpret_cast<uint32_t*>(dyn + 6144);
      for (int tbase = 0; tbase < T; tbase += kTileT1) {
        const int ntk = min(kTileT1, T - tbase);
        const int ntot = ntk * TOPK;
        const int64_t* const g_ids = a.topk_ids + size_t(tbase) * TOPK;
        const uint32_t* const g_w =
            reinterpret_cast<const uint32_t*>(a.topk_w + size_t(tbase) * TOPK);
        for (int u = tid; u < ntot; u += kThreads) {
          const int64_t id = g_ids[u];
          s_ids[u] = static_cast<int16_t>(map_eid(a, id, we64));
          s_w[u] = g_w[u];
        }
        __syncthreads();
        if (tid < ntk) {
          const int t = tbase + tid;
          const int16_t* const tid_p = s_ids + tid * TOPK;
          const uint32_t* const tw_p = s_w + tid * TOPK;
          int er[kMaxTopk];
#pragma unroll
          for (int k = 0; k < kMaxTopk; ++k) {
            int e = (k < TOPK) ? int(tid_p[k]) : -1;
            if (e >= 0) {
#pragma unroll
              for (int j = 0; j < k; ++j)
                if (er[j] == e) e = -1;
            }
            er[k] = e;
          }
          int fs = EL;
          int hit_cnt = 0;
#pragma unroll
          for (int k = 0; k < kMaxTopk; ++k) {
            const int e = er[k];
            if (e >= 0 && e / EL == d) {
              const int loc = e - d * EL;
              fs = min(fs, loc);
              ++hit_cnt;
            }
          }
          if (hit_cnt > 0) {
            const int u_idx = atomic_inc_smem_agg(s_u_cur, fs);
            if (d != a.rank) a.u_tok_map[size_t(d) * TCAP + u_idx] = uint16_t(t);
            const uint32_t u_field = (d == a.rank) ? uint32_t(t) : uint32_t(u_idx);
            const uint32_t meta = (uint32_t(t) << 19) | (u_field << 6) | uint32_t(hit_cnt);
#pragma unroll
            for (int k = 0; k < kMaxTopk; ++k) {
              const int e = er[k];
              if (e >= 0 && e / EL == d) {
                const int loc = e - d * EL;
                const int rpos = atomic_inc_smem_agg(s_el_cur, loc);
                st_dst[rpos] = make_uint2(meta, tw_p[k]);
              }
            }
          }
        }
        __syncthreads();
      }
      if (d == a.rank) {
        fence_acq_rel_gpu();
        __syncthreads();
        if (tid == 0) {
          st_rel_gpu_i32(&a.ctrl->local_meta_flag, epoch);
          if (a.record_ts) a.ctrl->ts[1] = gtime();
        }
      } else {
        fence_acq_rel_sys();
        __syncthreads();
        if (tid == 0) {
          if (!d_is_gin) {
            int* pf = reinterpret_cast<int*>(a.peer_lsa[d] + a.off.lsa_meta_flag);
            st_rel_sys_i32(pf + a.rank, epoch);
          }
          st_rel_gpu_i32(&a.ctrl->route_ready[d], epoch);
        }
      }
      __syncthreads();
    }
  } else if constexpr (kHasGin && !kProg) {
    auto grid = cg::this_grid();
    for (int t = gwarp; t < T; t += total_warps) {
      const int64_t id_l = (lane < TOPK) ? a.topk_ids[size_t(t) * TOPK + lane] : -1;
      int e = map_eid(a, id_l, we64);
      const unsigned dup_m = __match_any_sync(0xffffffffu, e);
      if (e >= 0 && (__ffs(dup_m) - 1) != lane) e = -1;
      if (e >= 0) atomicAdd(&a.ctrl->g_el_cnt[e], 1);
      const int own = (e >= 0) ? (e / EL) : -1;
      const int el_sub = EL / K_SUB;
      const int sub = (e >= 0) ? ((e - own * EL) / el_sub) : kMaxSub;
      for (int d = 0; d < W; ++d) {
        const unsigned hm = __ballot_sync(0xffffffffu, own == d);
        if (hm) {
          int fs = (own == d) ? sub : kMaxSub;
          fs = min(fs, __shfl_xor_sync(0xffffffffu, fs, 1));
          fs = min(fs, __shfl_xor_sync(0xffffffffu, fs, 2));
          fs = min(fs, __shfl_xor_sync(0xffffffffu, fs, 4));
          fs = min(fs, __shfl_xor_sync(0xffffffffu, fs, 8));
          fs = min(fs, __shfl_xor_sync(0xffffffffu, fs, 16));
          fs = __shfl_sync(0xffffffffu, fs, 0);
          if (lane == 0) atomicAdd(&a.ctrl->g_sub_u_cnt[d * K_SUB + fs], 1);
        }
      }
    }
    grid.sync();

    if (bid == 0 && warp == 0) {
      for (int d = lane; d < W; d += 32) {
        int* mo = meta_out + size_t(d) * MS;
        int r_run = 0;
        for (int s = 0; s < K_SUB; ++s) {
          a.ctrl->g_sub_r_off[d * (kMaxSub + 1) + s] = r_run;
          mo[EL + kMaxSub + 1 + s] = r_run;
          const int el_sub = EL / K_SUB;
          for (int el = s * el_sub; el < (s + 1) * el_sub; ++el) {
            const int c = a.ctrl->g_el_cnt[d * EL + el];
            mo[el] = c;
            a.ctrl->g_el_cur[d * EL + el] = r_run;
            r_run += c;
          }
        }
        a.ctrl->g_sub_r_off[d * (kMaxSub + 1) + K_SUB] = r_run;

        int u_run = 0;
        for (int s = 0; s < K_SUB; ++s) {
          a.ctrl->g_sub_u_off[d * (kMaxSub + 1) + s] = u_run;
          a.ctrl->g_sub_u_cur[d * K_SUB + s] = u_run;
          u_run += a.ctrl->g_sub_u_cnt[d * K_SUB + s];
        }
        a.ctrl->g_sub_u_off[d * (kMaxSub + 1) + K_SUB] = u_run;
        mo[EL] = u_run;
        mo[EL + 1] = r_run;
        mo[EL + 2] = T;
        mo[EL + 3] = my_proto;

        if (d == a.rank) {
          int* mi = meta_in + gin_mhalf + size_t(a.rank) * MS;
          for (int i = 0; i < MS; ++i) mi[i] = mo[i];
        } else if (((gin_mask >> d) & 1u) == 0u) {
          int* peer_mi = reinterpret_cast<int*>(a.peer_lsa[d] + a.off.meta_in) + gin_mhalf +
                         size_t(a.rank) * MS;
          for (int i = 0; i < MS; ++i) peer_mi[i] = mo[i];
        }
      }
    }
    grid.sync();
  } else {
    // Zero-grid.sync Phase 1: W tail CTAs exchange compact per-expert counts & comm-CTA diffs
    const int d = ncta - 1 - bid;
    if (d >= 0 && d < W) {
      const int rhalf = (epoch & 1) * W * MS_LSA;
      int* const dst =
          reinterpret_cast<int*>(a.peer_lsa[d] + a.off.meta_in) + rhalf + a.rank * MS_LSA;
      int* const red = reinterpret_cast<int*>(dyn);
      const int NR = EL * (1 + NC);
      for (int u = tid; u < NR; u += kThreads) red[u] = 0;
      __syncthreads();
      for (int t = tid; t < T; t += kThreads) {
        int er[kMaxTopk];
        const int64_t* ids = a.topk_ids + size_t(t) * TOPK;
#pragma unroll
        for (int k = 0; k < kMaxTopk; ++k) {
          int e = (k < TOPK) ? map_eid(a, ids[k], we64) : -1;
          if (e >= 0) {
#pragma unroll
            for (int j = 0; j < k; ++j)
              if (er[j] == e) e = -1;
          }
          er[k] = e;
        }
        int f0 = EL, f1 = EL, f2 = EL, f3 = EL, f4 = EL, f5 = EL, f6 = EL, f7 = EL;
#pragma unroll
        for (int k = 0; k < kMaxTopk; ++k) {
          const int e = er[k];
          if (e < 0) continue;
          const int own = e / EL, loc = e - own * EL;
          if (own == d) atomic_add_smem_agg(red, loc);
          if (own == 0)
            f0 = min(f0, loc);
          else if (own == 1)
            f1 = min(f1, loc);
          else if (own == 2)
            f2 = min(f2, loc);
          else if (own == 3)
            f3 = min(f3, loc);
          else if (own == 4)
            f4 = min(f4, loc);
          else if (own == 5)
            f5 = min(f5, loc);
          else if (own == 6)
            f6 = min(f6, loc);
          else if (own == 7)
            f7 = min(f7, loc);
        }
        const int t_mod = t % NC;
        auto add_diff = [&](int d2, int fv) {
          if (d2 < W && fv < EL) {
            const int el0 = fv + (d2 > d ? 1 : 0);
            if (el0 < EL) atomic_add_smem_agg(red, EL + el0 * NC + t_mod);
          }
        };
        add_diff(0, f0);
        add_diff(1, f1);
        add_diff(2, f2);
        add_diff(3, f3);
        add_diff(4, f4);
        add_diff(5, f5);
        add_diff(6, f6);
        add_diff(7, f7);
      }
      __syncthreads();
      if (tid == 0) *reinterpret_cast<int4*>(dst) = make_int4(T, my_proto, 0x56390010, NC);
      int* const rdst = dst + 4;
      for (int v = tid; v < (NR + 3) / 4; v += kThreads) {
        int q[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) q[j] = (4 * v + j < NR) ? red[4 * v + j] : 0;
        *reinterpret_cast<int4*>(rdst + 4 * v) = make_int4(q[0], q[1], q[2], q[3]);
      }
      fence_acq_rel_sys();
      __syncthreads();
      if (tid == 0) {
        int* pf = reinterpret_cast<int*>(a.peer_lsa[d] + a.off.lsa_meta_flag);
        st_rel_sys_i32(pf + a.rank, epoch);
        if (d == a.rank && a.record_ts) a.ctrl->ts[1] = gtime();
      }
      __syncthreads();
    }
  }

  const int n4_act = kIsFp8 ? (H / 16) : (H / 32);
  const int n2_sf = H / 256;
  auto pack_tokens_range = [&](int target_sub, int my_widx, int stride_w) {
    const bool db_pack = (size_t(kTotalWarps) * 2 * RX <= size_t(G::kWorkBytes));
    const size_t w_base_off = size_t(warp) * (db_pack ? (2 * RX) : RX);
    int b_slot = 0;
    int b_fl = 0;
    for (int t = my_widx; t < T; t += stride_w) {
      const int64_t id_l = (lane < TOPK) ? a.topk_ids[size_t(t) * TOPK + lane] : -1;
      int e = map_eid(a, id_l, we64);
      const unsigned dup_m = __match_any_sync(0xffffffffu, e);
      if (e >= 0 && (__ffs(dup_m) - 1) != lane) e = -1;
      const int own = (e >= 0) ? (e / EL) : -1;
      const int el_sub = EL / K_SUB;
      const int sub = (e >= 0) ? ((e - own * EL) / el_sub) : kMaxSub;
      int my_u_lsa = 0;
      uint32_t lsa_send_mask = 0u;
      for (int d = 0; d < W; ++d) {
        const unsigned hm = __ballot_sync(0xffffffffu, own == d);
        if (!hm) continue;
        int fs = (own == d) ? sub : kMaxSub;
        fs = min(fs, __shfl_xor_sync(0xffffffffu, fs, 1));
        fs = min(fs, __shfl_xor_sync(0xffffffffu, fs, 2));
        fs = min(fs, __shfl_xor_sync(0xffffffffu, fs, 4));
        fs = min(fs, __shfl_xor_sync(0xffffffffu, fs, 8));
        fs = min(fs, __shfl_xor_sync(0xffffffffu, fs, 16));
        fs = __shfl_sync(0xffffffffu, fs, 0);
        if (target_sub >= 0) {
          if (fs != target_sub) continue;
        } else {
          if (fs == 0) continue;
        }
        const int hit_cnt = __popc(hm);
        int u_idx = 0;
        if (lane == 0) u_idx = atomicAdd(&a.ctrl->g_sub_u_cur[d * K_SUB + fs], 1);
        u_idx = __shfl_sync(0xffffffffu, u_idx, 0);
        const bool d_is_gin = kHasGin && (((gin_mask >> d) & 1u) != 0u);
        if (own == d) {
          const int rpos = atomicAdd(&a.ctrl->g_el_cur[e], 1);
          const uint32_t u_field = (d == a.rank) ? uint32_t(t) : uint32_t(u_idx);
          const uint32_t meta = (uint32_t(t) << 19) | (u_field << 6) | uint32_t(hit_cnt);
          const uint32_t wk_bits = __float_as_uint(a.topk_w[size_t(t) * TOPK + lane]);
          uint2* st_dst;
          if (d == a.rank) {
            st_dst = (reinterpret_cast<uint2*>(a.sym_local + off_stab2_in_fn())) +
                     size_t(a.rank) * MAX_R_DST;
          } else if (d_is_gin) {
            st_dst = stab2_out + size_t(d) * MAX_R_DST;
          } else {
            st_dst =
                reinterpret_cast<uint2*>(a.peer_lsa[d] + off_stab2_in) + size_t(a.rank) * MAX_R_DST;
          }
          st_dst[rpos] = make_uint2(meta, wk_bits);
        }
        if (d != a.rank) {
          if (d_is_gin) {
            uint8_t* dst_row = disp_out + (size_t(d) * TCAP + u_idx) * RX;
            const uint4* src_act = reinterpret_cast<const uint4*>(a.x_act + size_t(t) * act_stride);
            uint4* dst_act = reinterpret_cast<uint4*>(dst_row);
            for (int j = lane; j < n4_act; j += 32) dst_act[j] = __ldg(src_act + j);
            const uint2* src_sf = reinterpret_cast<const uint2*>(a.x_sf + size_t(t) * (H >> 5));
            uint2* dst_sf = reinterpret_cast<uint2*>(dst_row + act_stride);
            if (lane < n2_sf) dst_sf[lane] = __ldg(src_sf + lane);
          } else {
            if (lane == d) my_u_lsa = u_idx;
            lsa_send_mask |= (1u << d);
          }
        }
      }
      if (lsa_send_mask) {
        if (db_pack) {
          if (b_fl >= 2) {
            if (lane == 0) {
              asm volatile("cp.async.bulk.wait_group.read 1;" ::: "memory");
              asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            }
            __syncwarp();
            b_fl = 1;
          }
        } else if (b_fl >= 1) {
          if (lane == 0) {
            asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
          }
          __syncwarp();
          b_fl = 0;
        }
        const size_t cur_off = w_base_off + (db_pack ? (size_t(b_slot) * RX) : 0u);
        uint8_t* const ws_ptr = dyn + cur_off;
        const uint32_t ws_u32 = sbase + uint32_t(cur_off);
        const uint4* src_act = reinterpret_cast<const uint4*>(a.x_act + size_t(t) * act_stride);
        uint4* dst_act = reinterpret_cast<uint4*>(ws_ptr);
        for (int j = lane; j < n4_act; j += 32) dst_act[j] = __ldg(src_act + j);
        const uint2* src_sf = reinterpret_cast<const uint2*>(a.x_sf + size_t(t) * (H >> 5));
        uint2* dst_sf = reinterpret_cast<uint2*>(ws_ptr + act_stride);
        if (lane < n2_sf) dst_sf[lane] = __ldg(src_sf + lane);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        for (int d = 0; d < W; ++d) {
          if (!((lsa_send_mask >> d) & 1u)) continue;
          const int ud = __shfl_sync(0xffffffffu, my_u_lsa, d);
          if (lane == 0) {
            uint8_t* dst_row = a.peer_lsa[d] + off_disp_in + (size_t(a.rank) * TCAP + ud) * RX;
            bulk_s2g_1d(dst_row, ws_u32, uint32_t(RX));
          }
        }
        if (lane == 0) asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        b_fl = db_pack ? min(b_fl + 1, 2) : 1;
        if (db_pack) b_slot ^= 1;
      }
    }
    if (b_fl > 0) {
      if (lane == 0) {
        asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
        asm volatile("fence.proxy.async.global;" ::: "memory");
      }
      __syncwarp();
    }
  };

  if constexpr (kHasGin && !kProg) {
    auto grid = cg::this_grid();
    pack_tokens_range(/*target_sub=*/0, gwarp, total_warps);
    if (has_lsa_peer) fence_acq_rel_sys();
    grid.sync();
    if (bid == n_comm_ctas && tid == 0) {
      if (has_lsa_peer) {
        fence_acq_rel_sys();
        for (int d = 0; d < W; ++d) {
          if (d == a.rank || ((gin_mask >> d) & 1u) != 0u) continue;
          int* pf = reinterpret_cast<int*>(a.peer_lsa[d] + a.off.lsa_disp_flag);
          st_rel_sys_i32(pf + a.rank * kMaxSub + 0, epoch);
        }
      }
      fence_acq_rel_gpu();
      st_rel_gpu_i32(&a.ctrl->local_disp_flag[0], epoch);
      if (a.record_ts) a.ctrl->ts[1] = gtime();
    }
  }

  // ===============================================================================================
  // PHASE 3 & 4: Compute-Cooperative Contiguous-Pack 1-2 CTA GIN Engine || M=256x64 Unified Compute
  //   - Progressive per-64-token RDMA dispatch (sig_meta + monotonic sig_disp_u)
  //   - Compute CTAs pack completed tokens (ret_stage -> ret_pack_out) across ALL 108-154 SMs
  // ===============================================================================================
  if (kHasGin && bid < n_comm_ctas) {
    if constexpr (kHasGin) {
      gin_comm_cta_run<kAct, kProg>(a, dyn, bid, warp, lane, epoch, c_gin, gin_mhalf);
    }
  } else {
    // ---------------- COMPUTE CTAs: 110 CTAs when !kHasGin, (110 - n_comm_ctas) when kHasGin
    // ----------------
    if constexpr (!kHasGin && !kProg) {
      if (bid < NC) {
        // Zero-grid.sync 1-pass expert-sorted ulist dispatch (8 warps, double-buffered
        // bulk_s2g_1d!)
        int* const hist = reinterpret_cast<int*>(dyn);
        int* const sbase_s = hist + kMaxWE;
        const int c = bid;
        const int WE = W * EL;
        int* const ulist = a.ulist + size_t(c) * TCAP * (W + TOPK);
        int* const uslot = ulist + size_t(TCAP) * W;

        if (a.x_bf16 != nullptr && T > c) {
          const int nblk = H >> 5;
          const int my_nt = (T - 1 - c) / NC + 1;
          const int total_q = my_nt * nblk;
          uint8_t* const my_inbox = (a.sym_local + off_disp_in_fn()) + size_t(a.rank) * TCAP * RX;
          for (int idx = tid; idx < total_q; idx += kThreads) {
            const int ti = idx / nblk;
            const int blk = idx - ti * nblk;
            const int t = c + ti * NC;
            uint8_t* const row_dst = my_inbox + size_t(t) * RX;
            const uint4* src = reinterpret_cast<const uint4*>(a.x_bf16 + size_t(t) * H + blk * 32);
            if constexpr (!kIsFp8) {
              quant32_bf16_to_mxfp4(src, reinterpret_cast<uint4*>(row_dst + blk * 16),
                                    row_dst + act_stride + blk);
            } else {
              quant32_bf16_to_mxfp8(src, reinterpret_cast<uint4*>(row_dst + blk * 32),
                                    row_dst + act_stride + blk);
            }
          }
        }

        for (int u = tid; u < WE; u += kThreads) hist[u] = sbase_s[u] = 0;
        __syncthreads();
        int16_t* const s_ids = reinterpret_cast<int16_t*>(dyn + 8192);
        constexpr int kTileT = 256;
        for (int pass = 0; pass < 2; ++pass) {
          for (int tbase = 0; tbase < T; tbase += kTileT) {
            const int ntk = min(kTileT, T - tbase);
            const int ntot = ntk * TOPK;
            const int64_t* const g_ids = a.topk_ids + size_t(tbase) * TOPK;
            for (int u = tid; u < ntot; u += kThreads) {
              const int64_t id = g_ids[u];
              s_ids[u] = static_cast<int16_t>(map_eid(a, id, we64));
            }
            __syncthreads();
            const int off_c = (c - (tbase % NC) + NC) % NC;
            const int lt_start = (pass == 1) ? (off_c + tid * NC) : tid;
            const int lt_step = (pass == 1) ? (kThreads * NC) : kThreads;
            for (int lt = lt_start; lt < ntk; lt += lt_step) {
              const int t = tbase + lt;
              const int rem = (pass == 1) ? c : (t % NC);
              if (pass == 0 && rem > c) continue;
              const bool mine = (rem == c);
              const int16_t* const tid_p = s_ids + lt * TOPK;
              int er[kMaxTopk];
#pragma unroll
              for (int k = 0; k < kMaxTopk; ++k) {
                int e = (k < TOPK) ? int(tid_p[k]) : -1;
                if (e >= 0) {
#pragma unroll
                  for (int j = 0; j < k; ++j)
                    if (er[j] == e) e = -1;
                }
                er[k] = e;
              }
              int f0 = EL, f1 = EL, f2 = EL, f3 = EL, f4 = EL, f5 = EL, f6 = EL, f7 = EL;
#pragma unroll
              for (int k = 0; k < kMaxTopk; ++k) {
                const int e = er[k];
                if (e < 0) continue;
                if (pass == 0 && rem < c) atomicAdd(&sbase_s[e], 1);
                if (!mine) continue;
                if (pass == 1) uslot[size_t(t) * TOPK + k] = atomicAdd(&sbase_s[e], 1);
                const int own = e / EL, loc = e - own * EL;
                if (own == 0)
                  f0 = min(f0, loc);
                else if (own == 1)
                  f1 = min(f1, loc);
                else if (own == 2)
                  f2 = min(f2, loc);
                else if (own == 3)
                  f3 = min(f3, loc);
                else if (own == 4)
                  f4 = min(f4, loc);
                else if (own == 5)
                  f5 = min(f5, loc);
                else if (own == 6)
                  f6 = min(f6, loc);
                else if (own == 7)
                  f7 = min(f7, loc);
              }
              if (!mine) continue;
              auto emit_u = [&](int d, int fv) {
                if (d < W && fv < EL) {
                  const int key = fv * W + d;
                  if (pass == 0)
                    atomicAdd(&hist[key], 1);
                  else
                    ulist[atomicAdd(&hist[key], 1)] = (t << 3) | d;
                }
              };
              emit_u(0, f0);
              emit_u(1, f1);
              emit_u(2, f2);
              emit_u(3, f3);
              emit_u(4, f4);
              emit_u(5, f5);
              emit_u(6, f6);
              emit_u(7, f7);
            }
            __syncthreads();
          }
          if (pass == 0) {
            if (warp == 0) {
              int run = 0;
              for (int base = 0; base < WE; base += 32) {
                const int i = base + lane;
                const int v = (i < WE) ? hist[i] : 0;
                int incl = v;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                  const int y = __shfl_up_sync(0xffffffffu, incl, o);
                  if (lane >= o) incl += y;
                }
                if (i < WE) hist[i] = run + incl - v;
                run += __shfl_sync(0xffffffffu, incl, 31);
              }
            }
            __syncthreads();
          }
        }
        fence_acq_rel_gpu();
        const int nunits = hist[WE - 1];
        __syncthreads();

        constexpr int kDispWarps = 8;
        static_assert(kDispWarps == 8,
                      "(reinterpret_cast<uint64_t*>(a.sym_local + off_lsa_disp_prog_fn())) fixed "
                      "stride 8 requires kDispWarps == 8");
        const bool use_bulk_disp = (T >= 256);
        const bool db_disp = (size_t(kDispWarps) * 2 * RX <= size_t(G::kWorkBytes));
        const uint32_t tx_bytes = uint32_t((act_stride + size_t(H >> 5) + 15) & ~size_t(15));
        int done = 0, disp_buf = 0, disp_fl = 0;
        if (warp < kDispWarps) {
          for (int q = warp; q < nunits; q += kDispWarps) {
            const int u = ulist[q], t = u >> 3, d = u & 7;
            const int64_t id_l = (lane < TOPK) ? a.topk_ids[size_t(t) * TOPK + lane] : -1;
            int e = map_eid(a, id_l, we64);
            const unsigned dup_m = __match_any_sync(0xffffffffu, e);
            if (e >= 0 && (__ffs(dup_m) - 1) != lane) e = -1;
            const bool hit_d = (e >= 0 && e / EL == d);
            const unsigned hit_mask = __ballot_sync(0xffffffffu, hit_d);
            const int hit_cnt = __popc(hit_mask);
            if (hit_d) {
              const uint32_t meta = (uint32_t(t) << 19) | (uint32_t(t) << 6) | uint32_t(hit_cnt);
              const uint32_t wk_bits = __float_as_uint(a.topk_w[size_t(t) * TOPK + lane]);
              uint2* st_dst = reinterpret_cast<uint2*>(a.peer_lsa[d] + off_stab2_in);
              st_dst[(size_t(e % EL) * W + a.rank) * TCAP + uslot[size_t(t) * TOPK + lane]] =
                  make_uint2(meta, wk_bits);
            }
            if (d != a.rank) {
              const uint8_t* const my_row =
                  (a.x_bf16 != nullptr)
                      ? ((a.sym_local + off_disp_in_fn()) + (size_t(a.rank) * TCAP + t) * RX)
                      : nullptr;
              const uint4* const src4 = reinterpret_cast<const uint4*>(
                  my_row ? my_row : (a.x_act + size_t(t) * act_stride));
              const uint2* const sf_src = reinterpret_cast<const uint2*>(
                  my_row ? (my_row + act_stride) : (a.x_sf + size_t(t) * (H >> 5)));
              uint8_t* const dst_row =
                  a.peer_lsa[d] + off_disp_in + (size_t(a.rank) * TCAP + t) * RX;
              if (use_bulk_disp) {
                if (db_disp) {
                  if (disp_fl >= 2) {
                    if (lane == 0) {
                      asm volatile("cp.async.bulk.wait_group.read 1;" ::: "memory");
                      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    }
                    __syncwarp();
                    disp_fl = 1;
                  }
                } else if (disp_fl >= 1) {
                  if (lane == 0) {
                    asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                  }
                  __syncwarp();
                  disp_fl = 0;
                }
                const uint32_t slot_off =
                    uint32_t((size_t(warp) * (db_disp ? 2 : 1) + (db_disp ? disp_buf : 0)) * RX);
                uint4* const s_dst4 = reinterpret_cast<uint4*>(dyn + slot_off);
                for (int b = lane; b < n4_act; b += 32)
                  s_dst4[b] = my_row ? __ldca(src4 + b) : __ldg(src4 + b);
                if (lane < n2_sf)
                  reinterpret_cast<uint2*>(dyn + slot_off + act_stride)[lane] =
                      my_row ? __ldca(sf_src + lane) : __ldg(sf_src + lane);
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                __syncwarp();
                if (lane == 0) {
                  bulk_s2g_1d(dst_row, sbase + slot_off, tx_bytes);
                  asm volatile("cp.async.bulk.commit_group;" ::: "memory");
                }
                if (db_disp) disp_buf ^= 1;
                disp_fl = db_disp ? min(disp_fl + 1, 2) : 1;
              } else {
                uint4* const dst4 = reinterpret_cast<uint4*>(dst_row);
#pragma unroll 1
                for (int b = 0; b < n4_act; b += 4 * 32) {
                  uint4 v[4];
#pragma unroll
                  for (int jj = 0; jj < 4; ++jj)
                    if (b + jj * 32 + lane < n4_act)
                      v[jj] = my_row ? __ldca(src4 + b + jj * 32 + lane)
                                     : __ldg(src4 + b + jj * 32 + lane);
#pragma unroll
                  for (int jj = 0; jj < 4; ++jj)
                    if (b + jj * 32 + lane < n4_act) dst4[b + jj * 32 + lane] = v[jj];
                }
                if (lane < n2_sf)
                  reinterpret_cast<uint2*>(dst_row + act_stride)[lane] =
                      my_row ? __ldca(sf_src + lane) : __ldg(sf_src + lane);
              }
            }
            ++done;
            const bool use_fp8_c8 = (kIsFp8 && W >= 8 && T == 256 && I <= 1536);
            const bool fire_prog =
                (q + kDispWarps >= nunits) ||
                (kIsFp8 ? (use_fp8_c8 ? ((done & 7) == 0)
                                      : ((done <= 8) ? ((done & 1) == 0)
                                                     : ((done <= 24) ? ((done & 3) == 0)
                                                                     : ((done & 15) == 0))))
                        : ((done <= 8) ? ((done & 1) == 0) : (((done - 8) & 3) == 0)));
            if (fire_prog) {
              if (disp_fl > 0) {
                if (lane == 0) {
                  asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
                  asm volatile("fence.proxy.async.global;" ::: "memory");
                }
                __syncwarp();
                disp_fl = 0;
              }
              fence_acq_rel_sys();
              __syncwarp();
              if (lane < W) {
                uint64_t* pp = reinterpret_cast<uint64_t*>(a.peer_lsa[lane] + off_lsa_disp_prog);
                st_rel_sys_u64(pp + (a.rank * kMaxCommLsa + c) * kDispWarps + warp,
                               prog_val64(uint32_t(epoch), uint32_t(done)));
              }
            }
          }
          if (disp_fl > 0 && lane == 0) {
            asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
            asm volatile("fence.proxy.async.global;" ::: "memory");
          }
        }
        __syncthreads();
        if (tid == 0 && c == 0 && a.record_ts) a.ctrl->ts[2] = gtime();
      }
    } else if constexpr (kProg) {
      const int p_per_want =
          (!kHasGin) ? ((T >= 512 || (EL <= 16 && T >= 256)) ? 2 : 1) : ((T >= 1024) ? 2 : 1);
      const int p_per_max = (W > 1) ? max(1, (ncta - n_comm_ctas - 1) / (W - 1)) : 1;
      const int p_per = min(p_per_want, p_per_max);
      int pack_d = -1, sub_p = 0;
      if (W > 1) {
        int cur_p = n_comm_ctas + 1;
        for (int step = 1; step < W; ++step) {
          const int dd = (a.rank + step) % W;
          if (bid >= cur_p && bid < cur_p + p_per) {
            pack_d = dd;
            sub_p = bid - cur_p;
            break;
          }
          cur_p += p_per;
        }
      }
      if (pack_d >= 0) {
        const int d = pack_d;
        const bool d_is_gin = kHasGin && (((gin_mask >> d) & 1u) != 0u);
        if (tid == 0) s_ok = wait_ge_i32(&a.ctrl->route_ready[d], epoch, false) ? 1 : 0;
        __syncthreads();
        if (s_ok) {
          const int u_tot = a.ctrl->g_peer_u_tot[d];
          constexpr int kUBlk = (!kHasGin) ? 32 : 64;
          const int pack_warps =
              d_is_gin
                  ? kTotalWarps
                  : ((2 * size_t(RX) <= size_t(G::kWorkBytes))
                         ? max(1, min(kTotalWarps, int(size_t(G::kWorkBytes) / (2 * size_t(RX)))))
                         : max(1, min(kTotalWarps, int(size_t(G::kWorkBytes) / size_t(RX)))));
          const bool db_pack =
              (!d_is_gin) && (size_t(pack_warps) * 2 * size_t(RX) <= size_t(G::kWorkBytes));
          const size_t w_base_off = size_t(warp) * (db_pack ? (2 * size_t(RX)) : size_t(RX));
          const uint32_t tx_bytes = uint32_t((act_stride + size_t(H >> 5) + 15) & ~size_t(15));
          if (!d_is_gin && u_tot == 0 && sub_p == 0 && tid == 0) {
            uint64_t* pp = reinterpret_cast<uint64_t*>(a.peer_lsa[d] + off_lsa_disp_prog);
            st_rel_sys_u64(pp + a.rank, prog_val64(uint32_t(epoch), 0u));
          }
          for (int blk = sub_p; blk * kUBlk < u_tot; blk += p_per) {
            const int u0 = blk * kUBlk;
            const int u1 = min(u_tot, u0 + kUBlk);
            int b_slot = 0, b_fl = 0;
            if (warp < pack_warps) {
              for (int u = u0 + warp; u < u1; u += pack_warps) {
                const int t = int(a.u_tok_map[size_t(d) * TCAP + u]);
                const uint4* const src_act =
                    reinterpret_cast<const uint4*>(a.x_act + size_t(t) * act_stride);
                const uint2* const src_sf =
                    reinterpret_cast<const uint2*>(a.x_sf + size_t(t) * (H >> 5));
                if (d_is_gin) {
                  uint8_t* const dst_row = disp_out + (size_t(d) * TCAP + u) * RX;
                  uint4* const dst_act = reinterpret_cast<uint4*>(dst_row);
                  for (int j = lane; j < n4_act; j += 32) dst_act[j] = __ldg(src_act + j);
                  uint2* const dst_sf = reinterpret_cast<uint2*>(dst_row + act_stride);
                  if (lane < n2_sf) dst_sf[lane] = __ldg(src_sf + lane);
                } else {
                  if (db_pack) {
                    if (b_fl >= 2) {
                      if (lane == 0) {
                        asm volatile("cp.async.bulk.wait_group.read 1;" ::: "memory");
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                      }
                      __syncwarp();
                      b_fl = 1;
                    }
                  } else if (b_fl >= 1) {
                    if (lane == 0) {
                      asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
                      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    }
                    __syncwarp();
                    b_fl = 0;
                  }
                  const size_t cur_off = w_base_off + (db_pack ? (size_t(b_slot) * RX) : 0u);
                  uint4* const s_act = reinterpret_cast<uint4*>(dyn + cur_off);
                  for (int j = lane; j < n4_act; j += 32) s_act[j] = __ldg(src_act + j);
                  if (lane < n2_sf)
                    reinterpret_cast<uint2*>(dyn + cur_off + act_stride)[lane] =
                        __ldg(src_sf + lane);
                  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                  __syncwarp();
                  if (lane == 0) {
                    uint8_t* const dst_row =
                        a.peer_lsa[d] + off_disp_in + (size_t(a.rank) * TCAP + u) * RX;
                    bulk_s2g_1d(dst_row, sbase + uint32_t(cur_off), tx_bytes);
                    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
                  }
                  b_fl = db_pack ? min(b_fl + 1, 2) : 1;
                  if (db_pack) b_slot ^= 1;
                }
              }
              if (!d_is_gin && b_fl > 0) {
                if (lane == 0) {
                  asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
                  asm volatile("fence.proxy.async.global;" ::: "memory");
                }
                __syncwarp();
              }
            }
            fence_acq_rel_sys();
            __syncthreads();
            if (tid == 0) {
              bool p_ok = true;
              if (p_per > 1 && blk > 0) p_ok = wait_ge_i32(&a.ctrl->disp_pack_prog[d], u0, false);
              if (p_ok) {
                if (!d_is_gin) {
                  uint64_t* pp = reinterpret_cast<uint64_t*>(a.peer_lsa[d] + off_lsa_disp_prog);
                  st_rel_sys_u64(pp + a.rank, prog_val64(uint32_t(epoch), uint32_t(u1)));
                  fence_acq_rel_sys();
                }
                st_rel_gpu_i32(&a.ctrl->disp_pack_prog[d], u1);
                if (u1 >= u_tot && d == (a.rank + 1) % W && a.record_ts) a.ctrl->ts[2] = gtime();
              }
            }
            __syncthreads();
          }
        }
      }
    } else {
      const int pack_idx = bid - (n_comm_ctas + 1);
      const int pack_lim = (has_lsa_peer && T >= 1024) ? (2 * kPackCtas) : kPackCtas;
      const int n_pack = min(pack_lim, max(1, ncta - n_comm_ctas - 1));
      if (K_SUB > 1 && pack_idx >= 0 && pack_idx < n_pack) {
        pack_tokens_range(/*target_sub=*/-1, pack_idx * kTotalWarps + warp, n_pack * kTotalWarps);
        if (has_lsa_peer)
          fence_acq_rel_sys();
        else
          fence_acq_rel_gpu();
        __syncthreads();
        if (tid == 0) {
          if (atom_add_acq_rel_gpu(&a.ctrl->p1d_bar[0], 1) == n_pack - 1) {
            a.ctrl->p1d_bar[0] = 0;
            if (has_lsa_peer) {
              fence_acq_rel_sys();
              for (int d = 0; d < W; ++d) {
                if (d == a.rank || ((gin_mask >> d) & 1u) != 0u) continue;
                int* pf = reinterpret_cast<int*>(a.peer_lsa[d] + a.off.lsa_disp_flag);
                for (int s = 1; s < K_SUB; ++s) st_rel_sys_i32(pf + a.rank * kMaxSub + s, epoch);
              }
            }
            for (int s = 1; s < K_SUB; ++s) st_rel_gpu_i32(&a.ctrl->local_disp_flag[s], epoch);
            st_rel_gpu_i32(&a.ctrl->p1d_ready, epoch);
            if (a.record_ts) a.ctrl->ts[2] = gtime();
          }
        }
        __syncthreads();
      }
    }

    const bool is_map_builder = (!kHasGin && !kProg) ? (bid == NC) : (bid == n_comm_ctas);
    GinMap* const gmap = a.gmap;
    if (is_map_builder) {
      const int rhalf = (epoch & 1) * W * MS_LSA;
      if (tid == 0) {
        bool ok = true;
        if constexpr (!kHasGin && !kProg) {
          for (int w = 0; w < W && ok; ++w) {
            if (!wait_ge_i32(lsa_meta_flag + w, epoch, w != a.rank)) ok = false;
          }
          if (!ok) {
            atomicCAS(&a.ctrl->err_code, 0, kErrDispWait);
            atomicAdd(&a.ctrl->err_count, 1);
          } else {
            const int* const rb_chk = meta_in + rhalf;
            for (int w = 0; w < W; ++w) {
              if (__ldcg(rb_chk + w * MS_LSA + 2) != 0x56390010 ||
                  __ldcg(rb_chk + w * MS_LSA + 1) != my_proto ||
                  __ldcg(rb_chk + w * MS_LSA + 3) != NC) {
                ok = false;
                atomicCAS(&a.ctrl->err_code, 0, kErrProto);
                atomicAdd(&a.ctrl->err_count, 1);
              }
            }
          }
        } else if constexpr (!kHasGin && kProg) {
          for (int w = 0; w < W && ok; ++w) {
            if (w == a.rank) {
              if (!wait_ge_i32(&a.ctrl->local_meta_flag, epoch, false)) ok = false;
            } else {
              if (!wait_ge_i32(lsa_meta_flag + w, epoch, true)) ok = false;
            }
          }
          if (!ok) {
            atomicCAS(&a.ctrl->err_code, 0, kErrDispWait);
            atomicAdd(&a.ctrl->err_count, 1);
          } else {
            if (a.record_ts) a.ctrl->ts[3] = gtime();
            for (int w = 0; w < W; ++w) {
              if (__ldcg(meta_in + gin_mhalf + size_t(w) * MS + EL + 3) != my_proto) {
                ok = false;
                atomicCAS(&a.ctrl->err_code, 0, kErrProto);
                atomicAdd(&a.ctrl->err_count, 1);
              }
            }
          }
        } else {
          if (W > 1) {
            ok = wait_ge_i32(&a.ctrl->disp_ready[0], epoch, false);
            if (ok && a.ctrl->gmap_err == epoch) ok = false;
          } else {
            ok = wait_ge_i32(kProg ? &a.ctrl->local_meta_flag : &a.ctrl->local_disp_flag[0], epoch,
                             false);
            if (ok) st_rel_gpu_i32(&a.ctrl->disp_ready[0], epoch);
          }
          if (ok) {
            for (int w = 0; w < W; ++w) {
              if (__ldcg(meta_in + gin_mhalf + size_t(w) * MS + EL + 3) != my_proto) {
                ok = false;
                atomicCAS(&a.ctrl->err_code, 0, kErrProto);
                atomicAdd(&a.ctrl->err_count, 1);
              }
            }
          }
        }
        s_ok = ok ? 1 : 0;
        if (!ok) {
          a.ctrl->gmap_err = epoch;
          fence_acq_rel_gpu();
          st_rel_gpu_i32(&a.ctrl->gmap_ready, epoch);
        }
      }
      __syncthreads();
      if (s_ok) {
        if constexpr (!kHasGin && !kProg) {
          const int* const rb = meta_in + rhalf;
          int* const diff = reinterpret_cast<int*>(dyn);
          for (int u = tid; u < W * EL; u += kThreads) {
            const int w = u / EL, el = u - w * EL;
            gmap->cnt[w][el] = __ldcg(rb + w * MS_LSA + 4 + el);
          }
          for (int u = tid; u < W * EL * NC; u += kThreads) {
            const int w = u / (EL * NC), r = u - w * (EL * NC);
            diff[u] = __ldcg(rb + w * MS_LSA + 4 + EL + r);
          }
          __syncthreads();
          for (int u = warp; u < W * NC; u += kTotalWarps) {
            const int w = u / NC, cc = u - w * NC;
            int run = 0;
            for (int base = 0; base < EL; base += 32) {
              const int el = base + lane;
              int incl = (el < EL) ? diff[(w * EL + el) * NC + cc] : 0;
#pragma unroll
              for (int o = 1; o < 32; o <<= 1) {
                const int y = __shfl_up_sync(0xffffffffu, incl, o);
                if (lane >= o) incl += y;
              }
              if (el < EL) gmap->need[w * EL + el][cc] = gmap->cnt[w][el] ? (run + incl) : 0;
              run += __shfl_sync(0xffffffffu, incl, 31);
            }
          }
          __syncthreads();
        } else {
          // Warp-per-peer coalesced Phase-3 Map Builder (32-lane __ldcg + warp prefix sum!)
          if (warp < W) {
            const int w = warp;
            const int* const mi = meta_in + gin_mhalf + size_t(w) * MS;
            if (lane == 0) gmap->expect_ret[w] = __ldcg(mi + EL);
            int rb = 0;
            for (int base = 0; base < EL; base += 32) {
              const int el = base + lane;
              const int c = (el < EL) ? __ldcg(mi + el) : 0;
              int incl = c;
#pragma unroll
              for (int o = 1; o < 32; o <<= 1) {
                const int y = __shfl_up_sync(0xffffffffu, incl, o);
                if (lane >= o) incl += y;
              }
              if (el < EL) {
                gmap->cnt[w][el] = c;
                gmap->el_r_base[w][el] = rb + incl - c;
              }
              rb += __shfl_sync(0xffffffffu, incl, 31);
            }
          }
          __syncthreads();
        }
        if (tid == 0) {
          int k = 0;
          if constexpr (kHasGin) {
            for (int step = 1; step < W; ++step) {
              const int w = (a.rank + step) % W;
              if (((gin_mask >> w) & 1u) != 0u) gmap->w_ord[k++] = static_cast<unsigned char>(w);
            }
            for (int step = 1; step < W; ++step) {
              const int w = (a.rank + step) % W;
              if (((gin_mask >> w) & 1u) == 0u) gmap->w_ord[k++] = static_cast<unsigned char>(w);
            }
            gmap->w_ord[k++] = static_cast<unsigned char>(a.rank);
          } else {
            for (int step = 1; step < W; ++step) {
              gmap->w_ord[k++] = static_cast<unsigned char>((a.rank + step) % W);
            }
            gmap->w_ord[k++] = static_cast<unsigned char>(a.rank);
          }
        }
        __syncthreads();
        int* const s_ne = reinterpret_cast<int*>(dyn);
        for (int el = tid; el < EL; el += kThreads) {
          int sum = 0;
          for (int k = 0; k < W; ++k) {
            gmap->w_off[el][k] = sum;
            sum += gmap->cnt[int(gmap->w_ord[k])][el];
          }
          gmap->w_off[el][W] = sum;
          gmap->ne[el] = sum;
          s_ne[el] = sum;
        }
        __syncthreads();
        if (warp == 0) {
          int tot_ne = 0, max_ne = 0, act_el = 0, tot_nch = 0, max_nch = 0;
          for (int base = 0; base < EL; base += 32) {
            const int el = base + lane;
            const int ne = (el < EL) ? s_ne[el] : 0;
            const int nch_e = (ne > 0) ? ((ne + 63) / 64) : 0;
            tot_ne += ne;
            act_el += (ne > 0) ? 1 : 0;
            tot_nch += nch_e;
            max_ne = max(max_ne, ne);
            max_nch = max(max_nch, nch_e);
          }
#pragma unroll
          for (int o = 16; o >= 1; o >>= 1) {
            tot_ne += __shfl_xor_sync(0xffffffffu, tot_ne, o);
            act_el += __shfl_xor_sync(0xffffffffu, act_el, o);
            tot_nch += __shfl_xor_sync(0xffffffffu, tot_nch, o);
            max_ne = max(max_ne, __shfl_xor_sync(0xffffffffu, max_ne, o));
            max_nch = max(max_nch, __shfl_xor_sync(0xffffffffu, max_nch, o));
          }
          const int mean_ne = act_el > 0 ? (tot_ne / act_el) : 0;
          const int eff_el = (a.el_logical > 0 && a.el_logical < EL) ? a.el_logical : EL;
          const bool is_skewed = (act_el * 4 < eff_el * 3) || (max_nch * act_el > tot_nch * 2) ||
                                 (max_ne > 3 * max(1, mean_ne));
          const int n_comp = (!kHasGin) ? ncta : max(1, ncta - n_comm_ctas);
          const int nblk1_m = (2 * I) / 256;
          const bool high_par = (!is_skewed) && (act_el * nblk1_m >= n_comp);
          if (lane == 0) {
            int out_p = 0;
            for (int e = 0; e < EL; ++e) {
              if (s_ne[e] > 0) {
                gmap->ord[out_p++] = static_cast<unsigned char>(e);
              } else {
                gmap->nch[e] = 0;
                gmap->cs[e] = 8;
                gmap->cpi_p[e] = 1;
              }
            }
          }
          __syncwarp();
          int gsum = 0, rsum = 0, max_ng = 0;
          int wave1_lag = act_el;
          for (int base = 0; base < act_el; base += 32) {
            const int pos = base + lane;
            int ng = 0, nr = 0;
            if (pos < act_el) {
              const int el = int(gmap->ord[pos]);
              const int ne = s_ne[el];
              {
                const int nch = (ne + 63) / 64;
                const int cs = (nch > 1) ? 64 : ((ne + 7) & ~7);
                int cpi_p = 1;
                const bool skip_gin_fp8_cpi =
                    (kHasGin && kIsFp8 && n_comp > 128 && (!is_skewed || nch < 16 || T <= 512));
                const bool skip_lsa_fp8_cpi = (!kHasGin && kIsFp8 && n_comp > 128 && !is_skewed &&
                                               act_el <= 32 && I <= 1536 && ne >= 96);
                if (!kIsFp8 && !is_skewed && nch > 1 && nch <= 8 && high_par && !skip_gin_fp8_cpi) {
                  cpi_p = nch;  // 1 group/expert -> 1x cold-DRAM weight load for uniform mid-B
                                // (ne=65..512)!
                } else if (a.skew_cpi > 0 && ne > a.skew_cpi && nch > 1 && !skip_gin_fp8_cpi &&
                           !skip_lsa_fp8_cpi) {
                  const bool allow_full_cpi =
                      (!kHasGin && high_par && !(n_comp > 128 && act_el <= 32 && nch >= 6)) ||
                      (kHasGin && n_comp <= 128 && !is_skewed && act_el * nblk1_m >= 3 * n_comp);
                  if (allow_full_cpi && nch <= 10) {
                    cpi_p = nch;
                  } else if (allow_full_cpi && nch <= 14) {
                    cpi_p = (nch + 1) / 2;
                  } else {
                    const int max_cpi = min(nch, (is_skewed && T >= 1024 && nch >= 32) ? 8 : 4);
                    const int ng_t = (nch + max_cpi - 1) / max_cpi;
                    cpi_p = (nch + ng_t - 1) / ng_t;
                  }
                }
                ng = (nch + cpi_p - 1) / cpi_p;
                nr = (ne + 7) & ~7;
                gmap->nch[el] = short(nch);
                gmap->cs[el] = static_cast<unsigned char>(cs);
                gmap->cpi_p[el] = static_cast<unsigned char>(cpi_p);
              }
            }
            max_ng = max(max_ng, ng);
            int ig = ng, ir = nr;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
              const int v1 = __shfl_up_sync(0xffffffffu, ig, o);
              const int v2 = __shfl_up_sync(0xffffffffu, ir, o);
              if (lane >= o) {
                ig += v1;
                ir += v2;
              }
            }
            const int gp_end = gsum + ig;
            if (pos < act_el) {
              gmap->grp_prefix[pos + 1] = gp_end;
              gmap->row_prefix[pos + 1] = rsum + ir;
            }
            const unsigned hit =
                __ballot_sync(0xffffffffu, (pos < act_el) && (gp_end * nblk1_m >= n_comp));
            if (wave1_lag == act_el && hit != 0u) wave1_lag = base + __ffs(hit);
            gsum += __shfl_sync(0xffffffffu, ig, 31);
            rsum += __shfl_sync(0xffffffffu, ir, 31);
          }
#pragma unroll
          for (int o = 16; o >= 1; o >>= 1)
            max_ng = max(max_ng, __shfl_xor_sync(0xffffffffu, max_ng, o));
          __syncwarp();
          if (lane == 0) {
            gmap->grp_prefix[0] = 0;
            gmap->row_prefix[0] = 0;
            gmap->act_el = act_el;
            gmap->uniform_1g = (!is_skewed && max_ng == 1 && act_el > 0) ? 1 : 0;
            gmap->is_skewed = is_skewed ? 1 : 0;
            const int wave_g = max(1, (n_comp + nblk1_m - 1) / nblk1_m);
            int eff_lag;
            if (a.lag > 0) {
              eff_lag = a.lag;
            } else if constexpr (kHasGin) {
              bool any_hot_peer = false;
              if constexpr (kProg) {
                if (kIsFp8 && T >= 1024) {
                  for (int d2 = 0; d2 < W; ++d2) {
                    if (d2 != a.rank && a.ctrl->g_peer_r_tot[d2] * W * 2 > T * TOPK * 3) {
                      any_hot_peer = true;
                    }
                  }
                }
              }
              if (any_hot_peer) gmap->is_skewed = 1;
              if (any_hot_peer && max_nch < 48) {
                eff_lag = max(32, min(gsum, (gsum * (5 + (a.rank & 3))) >> 3));
              } else if (is_skewed) {
                eff_lag = kIsFp8
                              ? ((max_nch >= 48) ? max(32, min(96, max(wave_g * 2, gsum >> 1)))
                                                 : ((max_nch >= 20) ? max(12, min(20, wave_g * 2))
                                                                    : min(16, max(8, wave_g))))
                              : max(12, min(20, wave_g * 2));
              } else if (kIsFp8 && n_comp > 128) {
                if (I >= 2048 && (T >= 2048 || (T >= 1024 && H >= 5120))) {
                  eff_lag = (T >= 2048 && H >= 6144) ? min(gsum, 96)
                                                     : ((H <= 4096) ? min(gsum, 48) : gsum);
                } else if (I <= 1536 && T >= 512 && T <= 1024) {
                  eff_lag = 8;
                } else {
                  eff_lag = min(16, max(8, wave_g));
                }
              } else {
                eff_lag = (n_comp <= 128 && nblk1_m <= 12 && max_nch >= 2) ? 8 : 4;
              }
            } else {
              if (is_skewed) {
                eff_lag = kIsFp8 ? ((W <= 4 && T >= 1024) ? gsum : max(16, min(96, gsum >> 2)))
                                 : max(8, min(16, wave_g));
              } else if (!kIsFp8 && tot_nch >= 2 * act_el) {
                eff_lag = max(4, min(16, (n_comp * 2) / (3 * nblk1_m)));
              } else if (kIsFp8 && W <= 4 && T >= 256) {
                if (T == 256) {
                  eff_lag = min(gsum, 24);
                } else if (T == 512) {
                  eff_lag = (H >= 6144) ? gsum : ((I <= 1536) ? min(gsum, 64) : min(gsum, 32));
                } else if (T == 1024 && act_el <= 32) {
                  eff_lag = gsum;
                } else if (T >= 2048) {
                  eff_lag = gsum;
                } else if (I >= 2048) {
                  eff_lag = min(gsum, 64);
                } else {
                  eff_lag = gsum;
                }
              } else if (kIsFp8 && W >= 8) {
                if (T == 64) {
                  eff_lag = gsum;
                } else if (T == 256 && (I <= 1536 || H >= 6144)) {
                  eff_lag = 8;
                } else if (T == 512) {
                  eff_lag = 12;
                } else {
                  eff_lag = max(4, min(16, wave_g));
                }
              } else {
                eff_lag = max(4, min(16, wave_g));
              }
            }
            gmap->eff_lag = eff_lag;
            gmap->ret_batch_eff =
                (a.ret_batch > 0)
                    ? a.ret_batch
                    : ((T <= 64)
                           ? 8
                           : ((T <= 128)
                                  ? 16
                                  : (is_skewed ? ((c_gin >= 2 || kIsFp8 || gsum < 120) ? 32 : 64)
                                               : (kIsFp8 ? 32 : 16))));
            if (a.record_ts) a.ctrl->ts[9] = gtime();
            fence_acq_rel_gpu();
            st_rel_gpu_i32(&a.ctrl->gmap_ready, epoch);
          }
        }
      }
      __syncthreads();
    } else {
      if (tid == 0) {
        s_ok = wait_ge_i32(&a.ctrl->gmap_ready, epoch, false) ? 1 : 0;
        if (s_ok && a.ctrl->gmap_err == epoch) s_ok = 0;
      }
      __syncthreads();
    }

    if (s_ok) {
      const int nblk1 = (2 * I) / 256;
      const int nblk2 = H / 256;
      const int nblk12 = nblk1 + nblk2;
      const int isw = inter_s_words(I);
      if (tid == 0) {
        const int act_el_q = gmap->act_el;
        const int tg = (act_el_q > 0) ? gmap->grp_prefix[act_el_q] : 0;
        s_total_g = tg;
        s_lag = (tg > 0) ? max(1, min(gmap->eff_lag, tg)) : 1;
        s_total_items = tg * nblk12;
        s_cur_step = 0;
        s_cur_item_off = 0;
        s_local_fc2 = 0;
        s_my_gid = 0;
        s_ret_fl = 0;
        s_ret_slot = 0;
      }
      __syncthreads();

      const int g_l = lane >> 2;
      const int c_l = lane & 3;
      const int mi_l = lane >> 3;
      const int mrow = warp * 32 + g_l;
      const int a_row = warp * 32 + (lane & 7) + ((lane >> 3) & 1) * 8;
      const int b_row = (lane & 7) + 8 * (mi_l >> 1);
      const uint32_t w_off0 =
          G::kHwUnpackFp8
              ? (uint32_t(a_row * 128) + uint32_t(((lane >> 4) << 4) ^ ((a_row & 7) << 4)))
              : (kIsFp8
                     ? (uint32_t(mrow * 64) + (uint32_t((mrow >> 1) & 3) << 4) + uint32_t(c_l * 2))
                     : (uint32_t(a_row * 64) +
                        uint32_t(((lane >> 4) << 4) ^ (((a_row >> 1) & 3) << 4))));
      const uint32_t x_off0 =
          kIsFp8 ? (uint32_t(b_row * 128) + uint32_t(((mi_l & 1) ^ (lane & 7)) << 4))
                 : (uint32_t(b_row * 64) + uint32_t(((mi_l & 1) << 4) ^ (((b_row >> 1) & 3) << 4)));
      constexpr uint32_t kWBlkStride = 16u * G::kWRowBytes;   // 1024 B (SW64 for both FP4 & FP8)
      constexpr uint32_t kXPairStride = 16u * G::kXRowBytes;  // 1024 B (FP4) or 2048 B (FP8)

      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      uint32_t pstate = 0u;  // bits [1:0]=ws, bit 2=wph, bit 3=wwrap

      while (true) {
        if (tid == 0) s_item = atomicAdd(&a.ctrl->queue, 1);
        __syncthreads();
        const int item = s_item;
        if (item >= s_total_items) break;

        if (tid == 0) {
          const int total_g = s_total_g;
          const int lag = s_lag;
          const bool uniform_1g = (gmap->uniform_1g != 0);
          int cur_step = s_cur_step;
          int cur_item_off = s_cur_item_off;
          bool is_l1 = true;
          int g = 0, rb = 0;
          while (cur_step < total_g + lag) {
            const int n1 = (cur_step < total_g) ? nblk1 : 0;
            const int p2 = cur_step - lag;
            const int n2 = (p2 >= 0 && p2 < total_g) ? nblk2 : 0;
            const int step_tot = n1 + n2;
            if (item < cur_item_off + step_tot) {
              const int rem = item - cur_item_off;
              is_l1 = (rem < n1);
              g = is_l1 ? cur_step : p2;
              rb = is_l1 ? rem : (rem - n1);
              break;
            }
            cur_item_off += step_tot;
            ++cur_step;
          }
          s_cur_step = cur_step;
          s_cur_item_off = cur_item_off;
          s_my_gid = g;
          int el, pos, c0, c1, cstep = 1;
          if (uniform_1g) {
            pos = g;
            el = int(gmap->ord[g]);
            c0 = 0;
            c1 = int(gmap->nch[el]);
          } else {
            int lo = 0, hi = gmap->act_el - 1;
            while (lo < hi) {
              const int mid = (lo + hi + 1) >> 1;
              if (gmap->grp_prefix[mid] <= g)
                lo = mid;
              else
                hi = mid - 1;
            }
            pos = lo;
            el = int(gmap->ord[pos]);
            const int gi = g - gmap->grp_prefix[pos];
            const int nch_e = int(gmap->nch[el]);
            const int cpi_p = int(gmap->cpi_p[el]);
            const int ng_e = (nch_e + cpi_p - 1) / cpi_p;
            if constexpr (kHasGin) {
              if (gmap->is_skewed && ng_e >= 4) {
                c0 = gi;
                c1 = nch_e;
                cstep = ng_e;
              } else {
                c0 = gi * cpi_p;
                c1 = min(nch_e, c0 + cpi_p);
              }
            } else {
              c0 = gi * cpi_p;
              c1 = min(nch_e, c0 + cpi_p);
            }
          }
          s_l1 = is_l1 ? 1 : 0;
          s_el = el;
          s_rb = rb;
          s_c0 = c0;
          s_c1 = c1;
          s_cstep = cstep;
          s_cs = int(gmap->cs[el]);
          s_ne = gmap->ne[el];
          s_rbase = gmap->row_prefix[pos];
          s_yrow = (is_l1 ? (el * (2 * I)) : (el * H)) + rb * 256;
          s_ok = 1;
          s_need_rdy = 0;
          if (s_l1) {
            if constexpr (!kHasGin && !kProg) {
              if (!((s_rdy[s_el >> 5] >> (s_el & 31)) & 1u)) {
                if (ld_acq_gpu_i32(&a.ctrl->el_ready[s_el]) == epoch) {
                  s_rdy[s_el >> 5] |= (1u << (s_el & 31));
                } else {
                  s_need_rdy = 1;
                }
              }
            } else if constexpr (!kProg) {
              const int sub = el / (EL / K_SUB);
              if (!wait_ge_i32(&a.ctrl->disp_ready[sub], epoch, false)) {
                s_ok = 0;
                atomicCAS(&a.ctrl->err_code, 0, kErrDispWait);
                atomicAdd(&a.ctrl->err_count, 1);
              }
            }
          } else {
            const int* l1p = uniform_1g ? &a.ctrl->l1_done[el] : &a.grp_l1_done[g];
            if (!wait_ge_i32(l1p, nblk1, false)) {
              s_ok = 0;
              atomicCAS(&a.ctrl->err_code, 0, kErrL1Wait);
              atomicAdd(&a.ctrl->err_count, 1);
            }
          }
        }
        __syncthreads();
        if constexpr (!kHasGin && !kProg) {
          if (s_need_rdy) {
            if (warp == 0) {
              constexpr int kDispWarps = 8;
              const int el_w = s_el;
              bool ok_e = true;
              for (int u = lane; u < W * NC * kDispWarps; u += 32) {
                const int w = u / (NC * kDispWarps);
                const int cc = (u / kDispWarps) % NC;
                const int dw = u & 7;
                const int nd = gmap->need[w * EL + el_w][cc];
                if (nd > dw) {
                  const uint32_t need_dw = uint32_t((nd - 1 - dw) / kDispWarps + 1);
                  if (!wait_prog_u64(
                          (reinterpret_cast<uint64_t*>(a.sym_local + off_lsa_disp_prog_fn())) +
                              (w * kMaxCommLsa + cc) * kDispWarps + dw,
                          uint32_t(epoch), need_dw))
                    ok_e = false;
                }
              }
              ok_e = __all_sync(0xffffffffu, ok_e);
              __syncwarp();
              if (lane == 0) {
                if (ok_e) {
                  st_rel_gpu_i32(&a.ctrl->el_ready[el_w], epoch);
                  s_rdy[el_w >> 5] |= (1u << (el_w & 31));
                  if (el_w == 0 && bid == NC && a.record_ts) a.ctrl->ts[3] = gtime();
                } else {
                  s_ok = 0;
                  atomicCAS(&a.ctrl->err_code, 0, kErrDispWait);
                  atomicAdd(&a.ctrl->err_count, 1);
                }
              }
            }
            __syncthreads();
          }
        }
        if (!s_ok) break;

        const bool l1_c = (s_l1 != 0);
        const int el = s_el;
        const int rb = s_rb;
        const size_t rbase = kIsFp8 ? 0 : size_t(s_rbase);
        const int K_dim = l1_c ? H : I;
        const int nst = K_dim >> 7;  // K / 128
        const uint32_t s_meta_u32 = sbase + G::kMetaOff;
        int sp_step_o = 16;
        const uint32_t* sp0_o = nullptr;
        const uint32_t* sp1_o = nullptr;
        if constexpr (!kIsFp8) {
          const int N_dim_o = l1_c ? (2 * I) : H;
          const uint32_t* const ws_el_o = l1_c ? (a.w1_sfb + size_t(el) * a.w1s_stride_u32)
                                               : (a.w2_sfb + size_t(el) * a.w2s_stride_u32);
          const int nb0_o = rb * 16 + warp * 2;
          sp0_o = ws_lane_ptr(ws_el_o, nb0_o + 0, N_dim_o, nst, lane, a.scale_layout, sp_step_o);
          sp1_o = ws_lane_ptr(ws_el_o, nb0_o + 1, N_dim_o, nst, lane, a.scale_layout, sp_step_o);
        }

        for (int ch = s_c0; ch < s_c1; ch = (kIsFp8 ? s_ch : ch) + s_cstep) {
          if (tid == 0) s_ch = ch;
          if constexpr (kProg) {
            if (l1_c && tid < W) s_need_u[tid] = 0;
          }
          __syncthreads();
          const int r0 = ch * s_cs;
          const int nrow = min(s_cs, s_ne - r0);

          if (tid < G::kR) {
            const int jr = (tid < nrow) ? tid : 0;
            const uint8_t* xp;
            const uint8_t* xsp;
            if (l1_c) {
              int w, i;
              token_src(gmap, el, r0 + jr, W, w, i);
              const uint2 st2 =
                  (kHasGin || kProg)
                      ? __ldcg((reinterpret_cast<uint2*>(a.sym_local + off_stab2_in_fn())) +
                               size_t(w) * MAX_R_DST + gmap->el_r_base[w][el] + i)
                      : __ldcg((reinterpret_cast<uint2*>(a.sym_local + off_stab2_in_fn())) +
                               (size_t(el) * W + w) * TCAP + i);
              const int u_idx = int((st2.x >> 6) & 0x1FFFu);
              if constexpr (kProg) {
                if (tid < nrow && w != a.rank) atomicMax(&s_need_u[w], u_idx + 1);
              }
              if (w == a.rank && (kHasGin || kProg || a.x_bf16 == nullptr)) {
                xp = a.x_act + size_t(u_idx) * act_stride;
                xsp = a.x_sf + size_t(u_idx) * (H >> 5);
              } else {
                const uint8_t* row =
                    (a.sym_local + off_disp_in_fn()) + (size_t(w) * TCAP + u_idx) * RX;
                xp = row;
                xsp = row + act_stride;
              }
            } else {
              const size_t r = (kIsFp8 ? size_t(s_rbase) : rbase) + r0 + jr;
              xp = a.inter + r * inter_stride;
              xsp = reinterpret_cast<const uint8_t*>(a.inter_s + r * isw);
            }
            st_shared_u64(s_meta_u32 + uint32_t(tid * 8), reinterpret_cast<uint64_t>(xp));
            st_shared_u64(s_meta_u32 + uint32_t((G::kR + tid) * 8),
                          reinterpret_cast<uint64_t>(xsp));
          }
          __syncthreads();
          if constexpr (kProg) {
            if (l1_c) {
              if (tid < W) {
                const int need = s_need_u[tid];
                if (need > 0) {
                  const bool w_is_gin = kHasGin && (((gin_mask >> tid) & 1u) != 0u);
                  const uint64_t* const pp =
                      w_is_gin
                          ? &a.ctrl->disp_u_ready[tid]
                          : ((reinterpret_cast<uint64_t*>(a.sym_local + off_lsa_disp_prog_fn())) +
                             tid);
                  if (!wait_prog_u64_scope(pp, uint32_t(epoch), uint32_t(need), !w_is_gin)) {
                    s_ok = 0;
                    atomicCAS(&a.ctrl->err_code, 0, kErrDispWait);
                    atomicAdd(&a.ctrl->err_count, 1);
                  }
                }
              }
              __syncthreads();
              if (!s_ok) break;
            }
          }

          // ---------------- K=128 3-stage TMA W + cp.async X (W4A4 & W4A8!) ----------------
          float acc[2][8][4];
          if (warp == kProdWarp) {
            const CUtensorMap* const wmap = l1_c ? &a.w1_tmap : &a.w2_tmap;
            const int y_row = s_yrow;
            constexpr int kXIterMax = kIsFp8 ? 16 : 8;
            const int xch = kIsFp8 ? (lane & 7) : (lane & 3);
            const int r_in = kIsFp8 ? (lane >> 3) : (lane >> 2);
            const int active_xiters = kIsFp8 ? ((nrow + 3) >> 2) : ((nrow + 7) >> 3);
            constexpr bool kSmemXptr = (G::kHwUnpackFp8 && !kProg);
            const uint8_t* xptrs[kSmemXptr ? 1 : kXIterMax];
            if constexpr (!kSmemXptr) {
#pragma unroll
              for (int it = 0; it < kXIterMax; ++it) {
                if (it >= active_xiters) break;
                const int row = it * (kIsFp8 ? 4 : 8) + r_in;
                xptrs[it] = (row < nrow) ? (reinterpret_cast<const uint8_t*>(
                                                ld_shared_u64(s_meta_u32 + uint32_t(row * 8))) +
                                            xch * 16)
                                         : nullptr;
              }
            }
            const uint64_t tma_hint = (ch + s_cstep < s_c1 || s_c1 < int(gmap->nch[el]))
                                          ? kTmaEvictNormal
                                          : kTmaEvictFirst;
            const int N_dim_p = l1_c ? (2 * I) : H;
            const uint32_t* const ws_el_p = l1_c ? (a.w1_sfb + size_t(el) * a.w1s_stride_u32)
                                                 : (a.w2_sfb + size_t(el) * a.w2s_stride_u32);
            const uint32_t* const sfa_base0 = ws_el_p + size_t(rb * 2) * 128 + size_t(lane * 4);

#pragma unroll 1
            for (int st = 0; st < nst; ++st) {
              const uint32_t ws = pstate & 3u;
              const uint32_t wph = (pstate >> 2) & 1u;
              if (pstate & 8u) mbar_wait_sleep(wempty + ws * 8, wph ^ 1u);
              const uint32_t sb = sbase + ws * G::kStageBytes;
              const uint32_t fb = wfull + ws * 8;
              if (lane == 0) {
                mbar_expect_tx_arrive(fb, G::kWTxBytes);
                tma_load_2d(sb, wmap, st * G::kWRowBytes, y_row, fb, tma_hint);
              }
              if (a.scale_layout == 1) {
                const uint32_t sfa_s = sbase + uint32_t(G::kSfaOff + ws * 1024);
                const uint32_t* const sfa_st = sfa_base0 + size_t(st) * N_dim_p;
                asm volatile(
                    "cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(sfa_s + uint32_t(lane * 16)),
                    "l"(sfa_st));
                asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(sfa_s + 512u +
                                                                               uint32_t(lane * 16)),
                             "l"(sfa_st + 128));
              }
              if ((st & 3) == 0) {
                const uint32_t sfb_slot =
                    sbase + uint32_t(G::kSfbOff + (((st >> 2) & 1) * (G::kR * 16)));
                const size_t sfoff = size_t(st) * 4;
                const uint8_t* const xsptr0 = reinterpret_cast<const uint8_t*>(
                    ld_shared_u64(s_meta_u32 + uint32_t((G::kR + lane) * 8)));
                const uint8_t* const xsptr1 = reinterpret_cast<const uint8_t*>(
                    ld_shared_u64(s_meta_u32 + uint32_t((G::kR + lane + 32) * 8)));
                asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(sfb_slot +
                                                                               uint32_t(lane * 16)),
                             "l"(xsptr0 + sfoff));
                asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(
                                 sfb_slot + uint32_t((lane + 32) * 16)),
                             "l"(xsptr1 + sfoff));
              }
              const size_t koff = size_t(st) * G::kXRowBytes;
              const uint32_t xdst_base = sb + G::kWBytes;
              if constexpr (kSmemXptr) {
                const size_t xoff = koff + size_t(xch * 16);
                if (nrow == G::kR) {
#pragma unroll
                  for (int it = 0; it < kXIterMax; ++it) {
                    const int row = it * 4 + r_in;
                    const int sw = xch ^ (row & 7);
                    const uint32_t dst = xdst_base + uint32_t(row * G::kXRowBytes + sw * 16);
                    const uint8_t* xp = reinterpret_cast<const uint8_t*>(
                        ld_shared_u64(s_meta_u32 + uint32_t(row * 8)));
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(dst),
                                 "l"(xp + xoff));
                  }
                } else {
#pragma unroll
                  for (int it = 0; it < kXIterMax; ++it) {
                    if (it >= active_xiters) break;
                    const int row = it * 4 + r_in;
                    if (row < nrow) {
                      const int sw = xch ^ (row & 7);
                      const uint32_t dst = xdst_base + uint32_t(row * G::kXRowBytes + sw * 16);
                      const uint8_t* xp = reinterpret_cast<const uint8_t*>(
                          ld_shared_u64(s_meta_u32 + uint32_t(row * 8)));
                      asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(dst),
                                   "l"(xp + xoff));
                    }
                  }
                }
              } else if (nrow == G::kR) {
#pragma unroll
                for (int it = 0; it < kXIterMax; ++it) {
                  const int row = it * (kIsFp8 ? 4 : 8) + r_in;
                  const int sw = kIsFp8 ? (xch ^ (row & 7)) : (xch ^ ((row >> 1) & 3));
                  const uint32_t dst = xdst_base + uint32_t(row * G::kXRowBytes + sw * 16);
                  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(dst),
                               "l"(xptrs[it] + koff));
                }
              } else {
#pragma unroll
                for (int it = 0; it < kXIterMax; ++it) {
                  if (it >= active_xiters) break;
                  const int row = it * (kIsFp8 ? 4 : 8) + r_in;
                  if (row < nrow) {
                    const int sw = kIsFp8 ? (xch ^ (row & 7)) : (xch ^ ((row >> 1) & 3));
                    const uint32_t dst = xdst_base + uint32_t(row * G::kXRowBytes + sw * 16);
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(dst),
                                 "l"(xptrs[it] + koff));
                  }
                }
              }
              cpasync_mbar_arrive_noinc(fb);
              const uint32_t nws = ws + 1u;
              pstate = (nws == uint32_t(G::kStages)) ? (((pstate & ~3u) ^ 4u) | 8u)
                                                     : ((pstate & ~3u) | nws);
            }
          } else {
#pragma unroll
            for (int mb = 0; mb < 2; ++mb)
#pragma unroll
              for (int h = 0; h < 8; ++h)
                acc[mb][h][0] = acc[mb][h][1] = acc[mb][h][2] = acc[mb][h][3] = 0.f;

            auto run_kloop = [&](auto act_pairs_tag) {
              constexpr int kActP = decltype(act_pairs_tag)::value;
              constexpr int kActH = kActP * 2;
#pragma unroll 1
              for (int st = 0; st < nst; ++st) {
                const uint32_t ws = pstate & 3u;
                const uint32_t wph = (pstate >> 2) & 1u;
                mbar_wait_sleep(wfull + ws * 8, wph);
                uint32_t sfa0, sfa1;
                if constexpr (G::kHwUnpackFp8) {
                  const int sub0_sf = ((warp & 3) << 2) | (lane & 1);
                  const uint32_t sfa_off0 =
                      uint32_t((warp >> 2) * 512 + (g_l * 16 + (sub0_sf ^ ((g_l >> 1) * 4))) * 4);
                  const uint32_t sfa_b = sbase + uint32_t(G::kSfaOff + ws * 1024);
                  sfa0 = ld_shared_u32(sfa_b + sfa_off0);
                  sfa1 = ld_shared_u32(sfa_b + (sfa_off0 ^ 8u));
                } else if (__builtin_expect(a.scale_layout == 1, 1)) {
                  const int sub0_sf = ((warp & 3) << 2) | (lane & 1);
                  const uint32_t sfa_off0 =
                      uint32_t((warp >> 2) * 512 + (g_l * 16 + (sub0_sf ^ ((g_l >> 1) * 4))) * 4);
                  const uint32_t sfa_b = sbase + uint32_t(G::kSfaOff + ws * 1024);
                  sfa0 = ld_shared_u32(sfa_b + sfa_off0);
                  sfa1 = ld_shared_u32(sfa_b + (sfa_off0 ^ 8u));
                } else if constexpr (!kIsFp8) {
                  sfa0 = __ldg(sp0_o + st * sp_step_o);
                  sfa1 = __ldg(sp1_o + st * sp_step_o);
                } else {
                  const int N_dim = (s_l1 != 0) ? (2 * I) : H;
                  const uint32_t* const ws_el = (s_l1 != 0)
                                                    ? (a.w1_sfb + size_t(s_el) * a.w1s_stride_u32)
                                                    : (a.w2_sfb + size_t(s_el) * a.w2s_stride_u32);
                  const int nb0 = s_rb * 16 + warp * 2;
                  int sp_step = 16;
                  const uint32_t* const sp0 =
                      ws_lane_ptr(ws_el, nb0 + 0, N_dim, nst, lane, a.scale_layout, sp_step);
                  const uint32_t* const sp1 =
                      ws_lane_ptr(ws_el, nb0 + 1, N_dim, nst, lane, a.scale_layout, sp_step);
                  sfa0 = __ldg(sp0 + st * sp_step);
                  sfa1 = __ldg(sp1 + st * sp_step);
                }
                const uint32_t sb = sbase + ws * G::kStageBytes;
                const uint32_t wb0 = sb + w_off0;
                const uint32_t xb0 = sb + G::kWBytes + x_off0;
                const uint32_t sfb_b =
                    sbase + uint32_t(G::kSfbOff + (((st >> 2) & 1) * (G::kR * 16)) +
                                     ((st & 3) << 2) + g_l * 16);

                uint32_t br[2][4];
                ldsm_b16x4(br[0], xb0);
                if constexpr (!kIsFp8) {
                  uint32_t sfb[kActH];
#pragma unroll
                  for (int h = 0; h < kActH; ++h) sfb[h] = ld_shared_u32(sfb_b + uint32_t(h * 128));
                  uint32_t af0[4], af1[4];
                  ldsm_b16x4(af0, wb0);
#pragma unroll
                  for (int u = 0; u < 2; ++u) {
                    const uint16_t sel = uint16_t(u * 2);
                    ldsm_b16x4(af1, (wb0 + kWBlkStride) ^ uint32_t(u << 5));
                    const uint32_t xbu = xb0 ^ uint32_t(u << 5);
#pragma unroll
                    for (int pp = 0; pp < kActP; ++pp) {
                      const int h = pp * 2;
                      const int bp = (u * kActP + pp) & 1;
                      const int bn = bp ^ 1;
                      if (pp + 1 < kActP) {
                        ldsm_b16x4(br[bn], xbu + uint32_t((pp + 1) * kXPairStride));
                      } else if (u + 1 < 2) {
                        ldsm_b16x4(br[bn], xb0 ^ uint32_t((u + 1) << 5));
                      }
                      mma_w4a4(acc[0][h], af0, br[bp][0], br[bp][1], sfa0, sel, sfb[h], sel);
                      mma_w4a4(acc[0][h + 1], af0, br[bp][2], br[bp][3], sfa0, sel, sfb[h + 1],
                               sel);
                      if (pp + 1 == kActP) {
                        if (u + 1 < 2) {
                          ldsm_b16x4(af0, wb0 ^ uint32_t((u + 1) << 5));
                        } else {
                          __syncwarp();
                          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                          if (lane == 0) mbar_arrive(wempty + ws * 8);
                        }
                      }
                      mma_w4a4(acc[1][h], af1, br[bp][0], br[bp][1], sfa1, sel, sfb[h], sel);
                      mma_w4a4(acc[1][h + 1], af1, br[bp][2], br[bp][3], sfa1, sel, sfb[h + 1],
                               sel);
                    }
                  }
                } else if constexpr (G::kHwUnpackFp8) {
                  uint32_t af0[4], af1[4];
#pragma unroll
                  for (int u = 0; u < 4; ++u) {
                    const uint16_t sel = uint16_t(u);
                    if (u > 0) asm volatile("" ::: "memory");
                    ldsm_b4x16_p64(af0, wb0 ^ uint32_t(u << 5));
                    ldsm_b4x16_p64(af1, (wb0 + kWBlkStride) ^ uint32_t(u << 5));
                    af0[0] <<= 2;
                    af0[1] <<= 2;
                    af0[2] <<= 2;
                    af0[3] <<= 2;
                    af1[0] <<= 2;
                    af1[1] <<= 2;
                    af1[2] <<= 2;
                    af1[3] <<= 2;
                    const uint32_t xbu = xb0 ^ uint32_t(u << 5);
#pragma unroll
                    for (int pp = 0; pp < kActP; ++pp) {
                      const int h = pp * 2;
                      const int bp = (u * kActP + pp) & 1;
                      const int bn = bp ^ 1;
                      if (pp + 1 < kActP) {
                        ldsm_b16x4(br[bn], xbu + uint32_t((pp + 1) * kXPairStride));
                      } else if (u + 1 < 4) {
                        ldsm_b16x4(br[bn], xb0 ^ uint32_t((u + 1) << 5));
                      } else {
                        __syncwarp();
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        if (lane == 0) mbar_arrive(wempty + ws * 8);
                      }
                      const uint32_t sfb0 = ld_shared_u32(sfb_b + uint32_t(h * 128));
                      const uint32_t sfb1 = ld_shared_u32(sfb_b + uint32_t((h + 1) * 128));
                      mma_w4a8(acc[0][h], af0, br[bp][0], br[bp][1], sfa0, sel, sfb0, sel);
                      mma_w4a8(acc[0][h + 1], af0, br[bp][2], br[bp][3], sfa0, sel, sfb1, sel);
                      mma_w4a8(acc[1][h], af1, br[bp][0], br[bp][1], sfa1, sel, sfb0, sel);
                      mma_w4a8(acc[1][h + 1], af1, br[bp][2], br[bp][3], sfa1, sel, sfb1, sel);
                    }
                  }
                } else {
                  uint32_t af0[4], af1[4], araw0[4], araw1[4];
                  ld_fp4_quad_raw_s64(araw0, wb0);
                  ld_fp4_quad_raw_s64(araw1, wb0 + kWBlkStride);
                  unpack_fp4_quad_u8(af0, araw0);
                  unpack_fp4_quad_u8(af1, araw1);
#pragma unroll
                  for (int u = 0; u < 4; ++u) {
                    const uint16_t sel = uint16_t(u);
                    if (u + 1 < 4) {
                      ld_fp4_quad_raw_s64(araw0, wb0 ^ uint32_t((u + 1) << 4));
                      ld_fp4_quad_raw_s64(araw1, (wb0 + kWBlkStride) ^ uint32_t((u + 1) << 4));
                    }
                    const uint32_t xbu = xb0 ^ uint32_t(u << 5);
#pragma unroll
                    for (int pp = 0; pp < kActP; ++pp) {
                      const int h = pp * 2;
                      const int bp = (u * kActP + pp) & 1;
                      const int bn = bp ^ 1;
                      if (pp + 1 < kActP) {
                        ldsm_b16x4(br[bn], xbu + uint32_t((pp + 1) * kXPairStride));
                      } else if (u + 1 < 4) {
                        ldsm_b16x4(br[bn], xb0 ^ uint32_t((u + 1) << 5));
                      } else {
                        __syncwarp();
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        if (lane == 0) mbar_arrive(wempty + ws * 8);
                      }
                      const uint32_t sfb0 = ld_shared_u32(sfb_b + uint32_t(h * 128));
                      const uint32_t sfb1 = ld_shared_u32(sfb_b + uint32_t((h + 1) * 128));
                      mma_w4a8(acc[0][h], af0, br[bp][0], br[bp][1], sfa0, sel, sfb0, sel);
                      mma_w4a8(acc[0][h + 1], af0, br[bp][2], br[bp][3], sfa0, sel, sfb1, sel);
                      mma_w4a8(acc[1][h], af1, br[bp][0], br[bp][1], sfa1, sel, sfb0, sel);
                      mma_w4a8(acc[1][h + 1], af1, br[bp][2], br[bp][3], sfa1, sel, sfb1, sel);
                    }
                    if (u + 1 < 4) {
                      unpack_fp4_quad_u8(af0, araw0);
                      unpack_fp4_quad_u8(af1, araw1);
                    }
                  }
                }
                const uint32_t nws = ws + 1u;
                pstate =
                    (nws == uint32_t(G::kStages)) ? ((pstate & ~3u) ^ 4u) : ((pstate & ~3u) | nws);
              }
            };
            if (nrow <= 16)
              run_kloop(std::integral_constant<int, 1>{});
            else if (nrow <= 32)
              run_kloop(std::integral_constant<int, 2>{});
            else if (nrow <= 48)
              run_kloop(std::integral_constant<int, 3>{});
            else
              run_kloop(std::integral_constant<int, 4>{});
          }
          __syncthreads();

          const int r0_e = s_ch * s_cs;
          const int nrow_e = min(s_cs, s_ne - r0_e);

          if ((s_l1 != 0)) {
            constexpr int kEpiPitch = kIsFp8 ? 132 : 129;
            if (warp < kMathWarps) {
#pragma unroll
              for (int mb = 0; mb < 2; ++mb) {
                const int col = (warp * 2 + mb) * 8 + g_l;
#pragma unroll
                for (int th = 0; th < 8; ++th) {
#pragma unroll
                  for (int h = 0; h < 2; ++h) {
                    const float gate_raw = acc[mb][th][h];
                    const float up_raw = acc[mb][th][2 + h];
                    const float gate =
                        (a.swiglu_limit > 0.f) ? fminf(gate_raw, a.swiglu_limit) : gate_raw;
                    const float up = (a.swiglu_limit > 0.f)
                                         ? fminf(fmaxf(up_raw, -a.swiglu_limit), a.swiglu_limit)
                                         : up_raw;
                    const int tk = th * 8 + 2 * c_l + h;
                    st_shared_f32(sbase + uint32_t((tk * kEpiPitch + col) * 4),
                                  gate / (1.f + __expf(-gate)) * up);
                  }
                }
              }
            }
            __syncthreads();
            if (tid < nrow_e * 4) {
              const int tk = tid >> 2;
              const int gi = tid & 3;
              const uint32_t row_s = sbase + uint32_t((tk * kEpiPitch + gi * 32) * 4);
              const size_t r = (kIsFp8 ? size_t(s_rbase) : rbase) + r0_e + tk;
              const int grp = s_rb * 4 + gi;
              if constexpr (!kIsFp8) {
                float v[32];
                float amax = 0.f;
                bool has_nan = false;
#pragma unroll
                for (int q32 = 0; q32 < 32; ++q32) {
                  const float fv = ld_shared_f32(row_s + uint32_t(q32 * 4));
                  v[q32] = fv;
                  if (fv != fv) has_nan = true;
                  amax = fmaxf(amax, fabsf(fv));
                }
                uint32_t q4[4];
                const uint8_t sc = quant32_mxfp4(v, amax, has_nan, q4);
                *reinterpret_cast<uint4*>(a.inter + r * inter_stride + grp * 16) =
                    make_uint4(q4[0], q4[1], q4[2], q4[3]);
                reinterpret_cast<uint8_t*>(a.inter_s + r * isw)[grp] = sc;
              } else {
                float amax = 0.f;
                bool has_nan = false;
                const int gi_sw = gi << 1;
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                  const uint4 u4 = ld_shared_u32x4(row_s + uint32_t((q ^ gi_sw) << 4));
                  const float4 fv = *reinterpret_cast<const float4*>(&u4);
                  if (fv.x != fv.x || fv.y != fv.y || fv.z != fv.z || fv.w != fv.w) has_nan = true;
                  amax = fmaxf(amax, fmaxf(fmaxf(fabsf(fv.x), fabsf(fv.y)),
                                           fmaxf(fabsf(fv.z), fabsf(fv.w))));
                }
                constexpr float kRcp448 = 0.0022321429569274187f;
                int e = 0;
                if (has_nan) {
                  e = 254;
                } else if (amax > 0.f) {
                  const int bits = __float_as_int(mul_rn_ieee(amax, kRcp448));
                  e = ((bits >> 23) & 255) + (((bits & 0x7FFFFF) != 0) ? 1 : 0);
                  e = max(0, min(254, e));
                }
                const float inv = __int_as_float((254 - e) << 23);
                uint32_t pq[8];
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                  const uint4 u4 = ld_shared_u32x4(row_s + uint32_t((q ^ gi_sw) << 4));
                  const float4 fv = *reinterpret_cast<const float4*>(&u4);
                  const float f0 = mul_rn_ieee(fv.x, inv);
                  const float f1 = mul_rn_ieee(fv.y, inv);
                  const float f2 = mul_rn_ieee(fv.z, inv);
                  const float f3 = mul_rn_ieee(fv.w, inv);
                  asm volatile(
                      "{\n"
                      " .reg .b16 h0, h1;\n"
                      " cvt.rn.satfinite.e4m3x2.f32 h0, %2, %1;\n"
                      " cvt.rn.satfinite.e4m3x2.f32 h1, %4, %3;\n"
                      " mov.b32 %0, {h0, h1};\n"
                      "}\n"
                      : "=r"(pq[q])
                      : "f"(f0), "f"(f1), "f"(f2), "f"(f3));
                }
                if (gi & 1) {
                  uint32_t t;
                  t = pq[0];
                  pq[0] = pq[2];
                  pq[2] = t;
                  t = pq[1];
                  pq[1] = pq[3];
                  pq[3] = t;
                  t = pq[4];
                  pq[4] = pq[6];
                  pq[6] = t;
                  t = pq[5];
                  pq[5] = pq[7];
                  pq[7] = t;
                }
                if (gi & 2) {
                  uint32_t t;
                  t = pq[0];
                  pq[0] = pq[4];
                  pq[4] = t;
                  t = pq[1];
                  pq[1] = pq[5];
                  pq[5] = t;
                  t = pq[2];
                  pq[2] = pq[6];
                  pq[6] = t;
                  t = pq[3];
                  pq[3] = pq[7];
                  pq[7] = t;
                }
                uint4* const dst_i =
                    reinterpret_cast<uint4*>(a.inter + r * inter_stride + grp * 32);
                dst_i[0] = make_uint4(pq[0], pq[1], pq[2], pq[3]);
                dst_i[1] = make_uint4(pq[4], pq[5], pq[6], pq[7]);
                reinterpret_cast<uint8_t*>(a.inter_s + r * isw)[grp] = uint8_t(e);
              }
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncthreads();
          } else {
            if (warp < kMathWarps) {
              if constexpr (kIsFp8) {
                const int sw_c = c_l << 3;
#pragma unroll
                for (int mb = 0; mb < 2; ++mb) {
                  const int mg = warp * 2 + mb;
                  const int mh = mg >> 2;
                  const int col0 = (mg & 3) * 16 + g_l;
                  const uint32_t col0_b = uint32_t((col0 ^ sw_c) * 4);
                  const uint32_t col8_b = uint32_t(((col0 + 8) ^ sw_c) * 4);
#pragma unroll
                  for (int th = 0; th < 8; ++th) {
                    const int r_even = th * 8 + 2 * c_l;
                    const uint32_t row0 = sbase + uint32_t((r_even * 4 + mh) * 64 * 4);
                    const uint32_t row1 = sbase + uint32_t(((r_even + 1) * 4 + mh) * 64 * 4);
                    st_shared_f32(row0 + col0_b, acc[mb][th][0]);
                    st_shared_f32(row1 + col0_b, acc[mb][th][1]);
                    st_shared_f32(row0 + col8_b, acc[mb][th][2]);
                    st_shared_f32(row1 + col8_b, acc[mb][th][3]);
                  }
                }
              } else {
#pragma unroll
                for (int mb = 0; mb < 2; ++mb) {
                  const int mg = warp * 2 + mb;
                  const int mh = mg >> 2;
                  const int col0 = (mg & 3) * 16 + g_l;
#pragma unroll
                  for (int th = 0; th < 8; ++th) {
                    const int r_even = th * 8 + 2 * c_l;
                    const uint32_t b0 = uint32_t(((r_even * 4 + mh) * 64 + col0) * 4);
                    const uint32_t b1 = uint32_t((((r_even + 1) * 4 + mh) * 64 + col0) * 4);
                    st_shared_f32(sbase + b0, acc[mb][th][0]);
                    st_shared_f32(sbase + b1, acc[mb][th][1]);
                    st_shared_f32(sbase + b0 + 32u, acc[mb][th][2]);
                    st_shared_f32(sbase + b1 + 32u, acc[mb][th][3]);
                  }
                }
              }
            } else {
              uint32_t* const s_row_wt_p = reinterpret_cast<uint32_t*>(dyn + G::kPreMetaOff);
              float* const s_row_wk_p = reinterpret_cast<float*>(dyn + G::kPreMetaOff + G::kR * 4);
              if (lane == 0) {
                s_n_last = 0;
                s_n_send = 0;
                s_n_sc_flush = 0;
              }
              for (int tk = lane; tk < nrow_e; tk += 32) {
                int w, i;
                token_src(gmap, s_el, r0_e + tk, W, w, i);
                const uint2 st2 =
                    (kHasGin || kProg)
                        ? __ldcg((reinterpret_cast<uint2*>(a.sym_local + off_stab2_in_fn())) +
                                 size_t(w) * MAX_R_DST + gmap->el_r_base[w][s_el] + i)
                        : __ldcg((reinterpret_cast<uint2*>(a.sym_local + off_stab2_in_fn())) +
                                 (size_t(s_el) * W + w) * TCAP + i);
                const uint32_t t = (st2.x >> 19) & 0x1FFFu;
                const uint32_t hc = st2.x & 0xFu;
                s_row_wt_p[tk] = (t << 7) | (hc << 3) | uint32_t(w);
                s_row_wk_p[tk] = __uint_as_float(st2.y) * a.routed_scale;
              }
            }
            __syncthreads();
            uint32_t* const s_row_wt = reinterpret_cast<uint32_t*>(dyn + G::kPreMetaOff);
            float* const s_row_wk = reinterpret_cast<float*>(dyn + G::kPreMetaOff + G::kR * 4);
            uint32_t* const s_send_wt =
                reinterpret_cast<uint32_t*>(dyn + G::kPreMetaOff + G::kR * 8);
            uint32_t* const s_sc_flush =
                reinterpret_cast<uint32_t*>(dyn + G::kPreMetaOff + G::kR * 12);
            uint32_t* const s_last_list =
                reinterpret_cast<uint32_t*>(dyn + G::kPreMetaOff + G::kR * 16);
            uint32_t* const s_send_list =
                reinterpret_cast<uint32_t*>(dyn + G::kPreMetaOff + G::kR * 20);

            const int q_row = tid & 15;
            const int mh = q_row >> 2;
            const int q4 = q_row & 3;
            const int r_tid = tid >> 4;
            const unsigned half_mask = 0xFu << (lane & ~3);
            const unsigned grp_mask = 0xFFFFu << (lane & ~15);

            auto load_s_f32_weighted = [&](int tk, float wk, float4& v0, float4& v1, float4& v2,
                                           float4& v3) {
              const int rot_q = (q4 >> 1) & 1;
              const int rot_m = mh & 1;
              const int sw = (rot_m << 1) | rot_q;
              uint4 o0, o1, o2, o3;
              if constexpr (kIsFp8) {
                const uint32_t row_f = sbase + uint32_t((tk * 4 + mh) * 64 * 4);
                const uint32_t sw_tk = uint32_t(((tk >> 1) & 3) << 3);
                o0 = ld_shared_u32x4(row_f + ((uint32_t(q4 * 16 + ((0 ^ sw) << 2)) ^ sw_tk) << 2));
                o1 = ld_shared_u32x4(row_f + ((uint32_t(q4 * 16 + ((1 ^ sw) << 2)) ^ sw_tk) << 2));
                o2 = ld_shared_u32x4(row_f + ((uint32_t(q4 * 16 + ((2 ^ sw) << 2)) ^ sw_tk) << 2));
                o3 = ld_shared_u32x4(row_f + ((uint32_t(q4 * 16 + ((3 ^ sw) << 2)) ^ sw_tk) << 2));
              } else {
                const uint32_t blk_f = sbase + uint32_t(((tk * 4 + mh) * 64 + q4 * 16) * 4);
                o0 = ld_shared_u32x4(blk_f + uint32_t((0 ^ sw) << 4));
                o1 = ld_shared_u32x4(blk_f + uint32_t((1 ^ sw) << 4));
                o2 = ld_shared_u32x4(blk_f + uint32_t((2 ^ sw) << 4));
                o3 = ld_shared_u32x4(blk_f + uint32_t((3 ^ sw) << 4));
              }
              if (rot_q) {
                uint4 t0 = o0;
                o0 = o1;
                o1 = t0;
                uint4 t2 = o2;
                o2 = o3;
                o3 = t2;
              }
              if (rot_m) {
                uint4 t0 = o0;
                o0 = o2;
                o2 = t0;
                uint4 t1 = o1;
                o1 = o3;
                o3 = t1;
              }
              const float4* const p0 = reinterpret_cast<const float4*>(&o0);
              const float4* const p1 = reinterpret_cast<const float4*>(&o1);
              const float4* const p2 = reinterpret_cast<const float4*>(&o2);
              const float4* const p3 = reinterpret_cast<const float4*>(&o3);
              v0 = make_float4(p0->x * wk, p0->y * wk, p0->z * wk, p0->w * wk);
              v1 = make_float4(p1->x * wk, p1->y * wk, p1->z * wk, p1->w * wk);
              v2 = make_float4(p2->x * wk, p2->y * wk, p2->z * wk, p2->w * wk);
              v3 = make_float4(p3->x * wk, p3->y * wk, p3->z * wk, p3->w * wk);
            };
            auto pack_bf16x8 = [](float4 a0, float4 a1) -> uint4 {
              const __nv_bfloat162 p0 = __floats2bfloat162_rn(a0.x, a0.y);
              const __nv_bfloat162 p1 = __floats2bfloat162_rn(a0.z, a0.w);
              const __nv_bfloat162 p2 = __floats2bfloat162_rn(a1.x, a1.y);
              const __nv_bfloat162 p3 = __floats2bfloat162_rn(a1.z, a1.w);
              return make_uint4(
                  *reinterpret_cast<const uint32_t*>(&p0), *reinterpret_cast<const uint32_t*>(&p1),
                  *reinterpret_cast<const uint32_t*>(&p2), *reinterpret_cast<const uint32_t*>(&p3));
            };
            auto unpack_bf16x8 = [](uint4 u, float4& a0, float4& a1) {
              const __nv_bfloat162* const b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
              const float2 f0 = __bfloat1622float2(b2[0]);
              const float2 f1 = __bfloat1622float2(b2[1]);
              const float2 f2 = __bfloat1622float2(b2[2]);
              const float2 f3 = __bfloat1622float2(b2[3]);
              a0 = make_float4(f0.x, f0.y, f1.x, f1.y);
              a1 = make_float4(f2.x, f2.y, f3.x, f3.y);
            };
            auto f4_amax = [](float4 f, float cur) {
              cur = fmaxf(cur, fmaxf(fabsf(f.x), fabsf(f.y)));
              return fmaxf(cur, fmaxf(fabsf(f.z), fabsf(f.w)));
            };
            auto pack_f4 = [](float4 f, float inv) -> uint32_t {
              const float v[4] = {f.x, f.y, f.z, f.w};
              uint32_t wd = 0u;
#pragma unroll
              for (int b = 0; b < 4; ++b) {
                int qi = __float2int_rn(v[b] * inv);
                qi = max(-127, min(127, qi));
                wd |= uint32_t(static_cast<uint8_t>(static_cast<int8_t>(qi))) << (8 * b);
              }
              return wd;
            };

            if (warp < kMathWarps) {
              for (int base = 0; base < nrow_e; base += 16) {
                const int tk = base + r_tid;
                if (tk < nrow_e) {
                  const uint32_t wt = s_row_wt[tk];
                  const int w = int(wt & 7u);
                  const int hit_cnt = int((wt >> 3) & 15u);
                  const int t = int(wt >> 7);
                  if (w == a.rank || hit_cnt >= 2) {
                    float4 v0, v1, v2, v3;
                    load_s_f32_weighted(tk, s_row_wk[tk], v0, v1, v2, v3);
                    const uint4 b0 = pack_bf16x8(v0, v1);
                    const uint4 b1 = pack_bf16x8(v2, v3);
                    if (w == a.rank) {
                      uint4* const lf = reinterpret_cast<uint4*>(
                          a.local_fold + (size_t(w) * TCAP + t) * H + s_rb * 256 + q_row * 16);
                      if (hit_cnt == 1) {
                        st_cg_u4(lf, b0);
                        st_cg_u4(lf + 1, b1);
                      } else {
                        red_add_bf16x8(lf, b0);
                        red_add_bf16x8(lf + 1, b1);
                      }
                    } else {
                      uint4* const lf0 =
                          reinterpret_cast<uint4*>(a.local_fold + (size_t(w) * TCAP + t) * H +
                                                   s_rb * 256) +
                          q_row;
                      red_add_bf16x8(lf0, b0);
                      red_add_bf16x8(lf0 + 16, b1);
                    }
                  }
                }
              }
              fence_acq_rel_gpu();
            } else if (!G::kDirectFp8 && (!kHasGin || has_lsa_peer)) {
              if (lane == 0) {
                if constexpr (G::kRetBufs >= 2) {
                  if (s_ret_fl >= 2) {
                    asm volatile("cp.async.bulk.wait_group.read 1;" ::: "memory");
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    s_ret_fl = 1;
                  }
                } else if (s_ret_fl >= 1) {
                  asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
                  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                  s_ret_fl = 0;
                }
              }
            }
            __syncthreads();

            if (tid < nrow_e) {
              const int tk = tid;
              const uint32_t wt = s_row_wt[tk];
              const int w = int(wt & 7u);
              const int hit_cnt = int((wt >> 3) & 15u);
              const int t = int(wt >> 7);
              if (w != a.rank) {
                if (hit_cnt == 1) {
                  s_send_list[atomicAdd(&s_n_send, 1)] = uint32_t(tk);
                  s_send_wt[tk] = (uint32_t(t) << 3) | uint32_t(w);
                } else {
                  int* const fptr = a.fcnt + (size_t(w) * TCAP + t) * nblk2 + s_rb;
                  if (atom_add_acq_rel_gpu(fptr, 1) == hit_cnt - 1) {
                    st_cg_u32(reinterpret_cast<uint32_t*>(fptr), 0u);
                    s_last_list[atomicAdd(&s_n_last, 1)] = uint32_t(tk);
                    s_send_list[atomicAdd(&s_n_send, 1)] = 0x10000u | uint32_t(tk);
                    s_send_wt[tk] = (uint32_t(t) << 3) | uint32_t(w);
                  } else {
                    s_send_wt[tk] = 0xFFFFFFFFu;
                  }
                }
              } else {
                s_send_wt[tk] = 0xFFFFFFFFu;
              }
            }
            __syncthreads();

            const int n_send = s_n_send;
            if (n_send > 0) {
              constexpr bool kSingleBatch = (!G::kDirectFp8 && G::kRetCap >= G::kR);
              if constexpr (!kHasGin) {
                // ---- !kHasGin LEAF: kDirectFp8 direct st_cs_u4 || s_ret[kRetBufs] bulk_s2g_1d
                // ----
                for (int s0 = 0; s0 < (kSingleBatch ? 1 : n_send); s0 += G::kRetCap) {
                  const int nb = kSingleBatch ? n_send : min(G::kRetCap, n_send - s0);
                  const bool is_last_batch = kSingleBatch ? true : (s0 + G::kRetCap >= n_send);
                  if constexpr (!kSingleBatch && !G::kDirectFp8) {
                    if (s0 > 0) {
                      if (warp == kProdWarp && lane == 0) {
                        if constexpr (G::kRetBufs >= 2) {
                          if (s_ret_fl >= 2) {
                            asm volatile("cp.async.bulk.wait_group.read 1;" ::: "memory");
                            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                            s_ret_fl = 1;
                          }
                        } else if (s_ret_fl >= 1) {
                          asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
                          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                          s_ret_fl = 0;
                        }
                      }
                      __syncthreads();
                    }
                  }
                  const uint32_t cur_ret_off = uint32_t(
                      G::kRetOff + ((G::kRetBufs >= 2) ? (s_ret_slot * G::kRetSlotBytes) : 0));
                  if (warp < kMathWarps) {
                    for (int base = 0; base < nb; base += 16) {
                      const int si_loc = base + r_tid;
                      if (si_loc < nb) {
                        const uint32_t ent = s_send_list[s0 + si_loc];
                        const int tk = int(ent & 0xFFFFu);
                        const uint32_t wt = s_send_wt[tk];
                        const int w = int(wt & 7u);
                        const int t = int(wt >> 3);
                        float4 v0, v1, v2, v3;
                        if ((ent & 0x10000u) == 0u) {
                          load_s_f32_weighted(tk, s_row_wk[tk], v0, v1, v2, v3);
                        } else {
                          const uint4* const lf0 =
                              reinterpret_cast<const uint4*>(
                                  a.local_fold + (size_t(w) * TCAP + t) * H + s_rb * 256) +
                              q_row;
                          const uint4 r0 = __ldcg(lf0);
                          const uint4 r1 = __ldcg(lf0 + 16);
                          unpack_bf16x8(r0, v0, v1);
                          unpack_bf16x8(r1, v2, v3);
                        }
                        float amax = 0.f;
                        amax = f4_amax(v0, amax);
                        amax = f4_amax(v1, amax);
                        amax = f4_amax(v2, amax);
                        amax = f4_amax(v3, amax);
                        amax = fmaxf(amax, __shfl_xor_sync(half_mask, amax, 1));
                        amax = fmaxf(amax, __shfl_xor_sync(half_mask, amax, 2));
                        __nv_bfloat16 sc_b = __float2bfloat16_rn(amax * (1.f / 127.f));
                        if (isfinite(amax) && __bfloat162float(sc_b) * 127.f < amax) {
                          sc_b = __ushort_as_bfloat16(uint16_t(__bfloat16_as_ushort(sc_b) + 1u));
                        }
                        const float sc_f = __bfloat162float(sc_b);
                        const float inv = (sc_f > 0.f) ? (1.f / sc_f) : 0.f;
                        const uint4 q_u4 = make_uint4(pack_f4(v0, inv), pack_f4(v1, inv),
                                                      pack_f4(v2, inv), pack_f4(v3, inv));
                        if constexpr (G::kDirectFp8) {
                          uint4* const dst_u4 = reinterpret_cast<uint4*>(
                              a.peer_lsa[w] + off_ret_in_fn() + (size_t(a.rank) * TCAP + t) * H +
                              s_rb * 256 + q_row * 16);
                          st_cs_u4(dst_u4, q_u4);
                        } else {
                          *reinterpret_cast<uint4*>(dyn + cur_ret_off + si_loc * 256 + q_row * 16) =
                              q_u4;
                        }
                        const uint16_t sc_u16 = __bfloat16_as_ushort(sc_b);
                        const uint16_t sc1 =
                            uint16_t(__shfl_xor_sync(grp_mask, uint32_t(sc_u16), 4));
                        const uint16_t sc2 =
                            uint16_t(__shfl_xor_sync(grp_mask, uint32_t(sc_u16), 8));
                        const uint16_t sc3 =
                            uint16_t(__shfl_xor_sync(grp_mask, uint32_t(sc_u16), 12));
                        if (q_row == 0) {
                          uint32_t* const lsc32 = reinterpret_cast<uint32_t*>(a.ret_stage);
                          const size_t base_sc =
                              (size_t(w) * TCAP + t) * (SC_BYTES >> 2) + s_rb * 2;
                          st_cg_u32(lsc32 + base_sc + 0, uint32_t(sc_u16) | (uint32_t(sc1) << 16));
                          st_cg_u32(lsc32 + base_sc + 1, uint32_t(sc2) | (uint32_t(sc3) << 16));
                          int* const fsc = a.fcnt_sc + size_t(w) * TCAP + t;
                          if (atom_add_acq_rel_gpu(fsc, 1) == nblk2 - 1) {
                            st_cg_u32(reinterpret_cast<uint32_t*>(fsc), 0u);
                            s_sc_flush[atomicAdd(&s_n_sc_flush, 1)] = wt;
                          }
                        }
                      }
                    }
                  }
                  if constexpr (!G::kDirectFp8) {
                    if (warp < kMathWarps) {
                      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    }
                  }
                  __syncthreads();

                  if (warp == kProdWarp && lane == 0) {
                    if constexpr (!G::kDirectFp8) {
                      for (int si_loc = 0; si_loc < nb; ++si_loc) {
                        const int tk = int(s_send_list[s0 + si_loc] & 0xFFFFu);
                        const uint32_t wt = s_send_wt[tk];
                        const int dst_w = int(wt & 7u);
                        const int t = int(wt >> 3);
                        uint8_t* const dst_g = a.peer_lsa[dst_w] + off_ret_in_fn() +
                                               (size_t(a.rank) * TCAP + t) * H + s_rb * 256;
                        bulk_s2g_1d(dst_g, sbase + cur_ret_off + uint32_t(si_loc * 256), 256u);
                      }
                      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
                    }
                  } else if (is_last_batch && warp < kMathWarps) {
                    const int n_last = s_n_last;
                    if (n_last > 0) {
                      const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
                      for (int base = 0; base < n_last; base += 16) {
                        const int li = base + r_tid;
                        if (li < n_last) {
                          const int tk = int(s_last_list[li]);
                          const uint32_t wt = s_send_wt[tk];
                          const int w = int(wt & 7u);
                          const int t = int(wt >> 3);
                          uint4* const lf0 =
                              reinterpret_cast<uint4*>(a.local_fold + (size_t(w) * TCAP + t) * H +
                                                       s_rb * 256) +
                              q_row;
                          st_cs_u4(lf0, z4);
                          st_cs_u4(lf0 + 16, z4);
                        }
                      }
                    }
                    const int n_fl = s_n_sc_flush;
                    if (n_fl > 0) {
                      const int sc_u4 = int(SC_BYTES >> 4);
                      for (int fi = warp; fi < n_fl; fi += kMathWarps) {
                        const uint32_t wt = s_sc_flush[fi];
                        const int w = int(wt & 7u);
                        const int t = int(wt >> 3);
                        if (lane < sc_u4) {
                          const uint4* const src_sc = reinterpret_cast<const uint4*>(
                              a.ret_stage + (size_t(w) * TCAP + t) * SC_BYTES);
                          uint4* const dst_sc = reinterpret_cast<uint4*>(
                              a.peer_lsa[w] + off_ret_in_fn() + size_t(W) * TCAP * H +
                              (size_t(a.rank) * TCAP + t) * SC_BYTES);
                          st_cs_u4(dst_sc + lane, __ldcg(src_sc + lane));
                        }
                      }
                    }
                  }
                  if constexpr (!G::kDirectFp8) {
                    if (warp == kProdWarp && lane == 0) {
                      s_ret_fl = (G::kRetBufs >= 2) ? min(s_ret_fl + 1, 2) : 1;
                      if constexpr (G::kRetBufs >= 2) s_ret_slot ^= 1;
                    }
                    if constexpr (!kSingleBatch) {
                      if (!is_last_batch) {
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        __syncthreads();
                      }
                    }
                  }
                }
              } else {
                // ---- kHasGin LEAF: Async s_ret bulk_s2g_1d for LSA peers || ret_stage +
                // g_ret_ring for GIN peers ----
                const int batch_step = (kSingleBatch || !has_lsa_peer) ? n_send : G::kRetCap;
                for (int s0 = 0; s0 < (kSingleBatch ? 1 : n_send); s0 += batch_step) {
                  const int nb = kSingleBatch ? n_send : min(batch_step, n_send - s0);
                  const bool is_last_batch = kSingleBatch ? true : (s0 + batch_step >= n_send);
                  if constexpr (!kSingleBatch) {
                    if (has_lsa_peer && s0 > 0) {
                      if (warp == kProdWarp && lane == 0) {
                        if constexpr (G::kRetBufs >= 2) {
                          if (s_ret_fl >= 2) {
                            asm volatile("cp.async.bulk.wait_group.read 1;" ::: "memory");
                            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                            s_ret_fl = 1;
                          }
                        } else if (s_ret_fl >= 1) {
                          asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
                          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                          s_ret_fl = 0;
                        }
                      }
                      __syncthreads();
                    }
                  }
                  const uint32_t cur_ret_off = uint32_t(
                      G::kRetOff + ((G::kRetBufs >= 2) ? (s_ret_slot * G::kRetSlotBytes) : 0));
                  if (warp < kMathWarps) {
                    for (int base = 0; base < nb; base += 16) {
                      const int si_loc = base + r_tid;
                      if (si_loc < nb) {
                        const uint32_t ent = s_send_list[s0 + si_loc];
                        const int tk = int(ent & 0xFFFFu);
                        const uint32_t wt = s_send_wt[tk];
                        const int w = int(wt & 7u);
                        const int t = int(wt >> 3);
                        float4 v0, v1, v2, v3;
                        if ((ent & 0x10000u) == 0u) {
                          load_s_f32_weighted(tk, s_row_wk[tk], v0, v1, v2, v3);
                        } else {
                          const uint4* const lf0 =
                              reinterpret_cast<const uint4*>(
                                  a.local_fold + (size_t(w) * TCAP + t) * H + s_rb * 256) +
                              q_row;
                          const uint4 r0 = __ldcg(lf0);
                          const uint4 r1 = __ldcg(lf0 + 16);
                          unpack_bf16x8(r0, v0, v1);
                          unpack_bf16x8(r1, v2, v3);
                        }
                        float amax = 0.f;
                        amax = f4_amax(v0, amax);
                        amax = f4_amax(v1, amax);
                        amax = f4_amax(v2, amax);
                        amax = f4_amax(v3, amax);
                        amax = fmaxf(amax, __shfl_xor_sync(half_mask, amax, 1));
                        amax = fmaxf(amax, __shfl_xor_sync(half_mask, amax, 2));
                        __nv_bfloat16 sc_b = __float2bfloat16_rn(amax * (1.f / 127.f));
                        if (isfinite(amax) && __bfloat162float(sc_b) * 127.f < amax) {
                          sc_b = __ushort_as_bfloat16(uint16_t(__bfloat16_as_ushort(sc_b) + 1u));
                        }
                        const float sc_f = __bfloat162float(sc_b);
                        const float inv = (sc_f > 0.f) ? (1.f / sc_f) : 0.f;
                        const uint4 packed_q = make_uint4(pack_f4(v0, inv), pack_f4(v1, inv),
                                                          pack_f4(v2, inv), pack_f4(v3, inv));
                        const uint16_t sc_u16 = __bfloat16_as_ushort(sc_b);
                        const uint16_t sc1 =
                            uint16_t(__shfl_xor_sync(grp_mask, uint32_t(sc_u16), 4));
                        const uint16_t sc2 =
                            uint16_t(__shfl_xor_sync(grp_mask, uint32_t(sc_u16), 8));
                        const uint16_t sc3 =
                            uint16_t(__shfl_xor_sync(grp_mask, uint32_t(sc_u16), 12));

                        const bool w_is_gin = (((gin_mask >> w) & 1u) != 0u);
                        uint8_t* const rrow = a.ret_stage + (size_t(w) * TCAP + t) * R_RET;
                        if (w_is_gin) {
                          st_cg_u4(reinterpret_cast<uint4*>(rrow + s_rb * 256 + q_row * 16),
                                   packed_q);
                          if (q_row == 0) {
                            uint32_t* const rsc = reinterpret_cast<uint32_t*>(rrow + H) + s_rb * 2;
                            st_cg_u32(rsc + 0, uint32_t(sc_u16) | (uint32_t(sc1) << 16));
                            st_cg_u32(rsc + 1, uint32_t(sc2) | (uint32_t(sc3) << 16));
                          }
                        } else {
                          *reinterpret_cast<uint4*>(dyn + cur_ret_off + si_loc * 256 + q_row * 16) =
                              packed_q;
                          if (q_row == 0) {
                            uint32_t* const rsc = reinterpret_cast<uint32_t*>(rrow + H) + s_rb * 2;
                            st_cg_u32(rsc + 0, uint32_t(sc_u16) | (uint32_t(sc1) << 16));
                            st_cg_u32(rsc + 1, uint32_t(sc2) | (uint32_t(sc3) << 16));
                            int* const fsc = a.fcnt_sc + size_t(w) * TCAP + t;
                            if (atom_add_acq_rel_gpu(fsc, 1) == nblk2 - 1) {
                              st_cg_u32(reinterpret_cast<uint32_t*>(fsc), 0u);
                              s_sc_flush[atomicAdd(&s_n_sc_flush, 1)] = wt;
                            }
                          }
                        }
                      }
                    }
                    fence_acq_rel_gpu();
                    if (has_lsa_peer) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                  }
                  __syncthreads();

                  constexpr int kGinPackOff = kIsFp8 ? G::kEpiWorkBytes : 0;
                  uint32_t* const s_gin_wt = reinterpret_cast<uint32_t*>(dyn + kGinPackOff);
                  uint16_t* const s_gin_slot =
                      reinterpret_cast<uint16_t*>(dyn + kGinPackOff + G::kR * 4);
                  if (warp == kProdWarp) {
                    if (lane == 0) s_n_gin_pack = 0;
                    __syncwarp();
                    if (has_lsa_peer) {
                      if (lane == 0) {
                        for (int si_loc = 0; si_loc < nb; ++si_loc) {
                          const int tk = int(s_send_list[s0 + si_loc] & 0xFFFFu);
                          const uint32_t wt = s_send_wt[tk];
                          const int dst_w = int(wt & 7u);
                          if (((gin_mask >> dst_w) & 1u) != 0u) continue;
                          const int t = int(wt >> 3);
                          uint8_t* const dst_g = a.peer_lsa[dst_w] + off_ret_in_fn() +
                                                 (size_t(a.rank) * TCAP + t) * R_RET + s_rb * 256;
                          bulk_s2g_1d(dst_g, sbase + cur_ret_off + uint32_t(si_loc * 256), 256u);
                        }
                        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
                        s_ret_fl = (G::kRetBufs >= 2) ? min(s_ret_fl + 1, 2) : 1;
                        if constexpr (G::kRetBufs >= 2) s_ret_slot ^= 1;
                      }
                      __syncwarp();
                    }
                    for (int si = lane; si < nb; si += 32) {
                      const int tk = int(s_send_list[s0 + si] & 0xFFFFu);
                      const uint32_t wt = s_send_wt[tk];
                      const int w = int(wt & 7u);
                      if (((gin_mask >> w) & 1u) == 0u) continue;
                      const int t = int(wt >> 3);
                      int* const fsc = a.fcnt_sc + size_t(w) * TCAP + t;
                      if (atom_add_acq_rel_gpu(fsc, 1) == nblk2 - 1) {
                        st_cg_u32(reinterpret_cast<uint32_t*>(fsc), 0u);
                        const int slot = atomicAdd(&a.ctrl->g_ret_head[w], 1);
                        const int gp = atomicAdd(&s_n_gin_pack, 1);
                        s_gin_wt[gp] = wt;
                        s_gin_slot[gp] = uint16_t(slot);
                      }
                    }
                  } else if (is_last_batch) {
                    const int n_last = s_n_last;
                    if (n_last > 0) {
                      const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
                      for (int base = 0; base < n_last; base += 16) {
                        const int li = base + r_tid;
                        if (li < n_last) {
                          const int tk = int(s_last_list[li]);
                          const uint32_t wt = s_send_wt[tk];
                          const int w = int(wt & 7u);
                          const int t = int(wt >> 3);
                          uint4* const lf0 =
                              reinterpret_cast<uint4*>(a.local_fold + (size_t(w) * TCAP + t) * H +
                                                       s_rb * 256) +
                              q_row;
                          st_cs_u4(lf0, z4);
                          st_cs_u4(lf0 + 16, z4);
                        }
                      }
                    }
                    const int n_fl = s_n_sc_flush;
                    if (n_fl > 0) {
                      const int sc_u4 = int(SC_BYTES >> 4);
                      for (int fi = warp; fi < n_fl; fi += kMathWarps) {
                        const uint32_t wt = s_sc_flush[fi];
                        const int w = int(wt & 7u);
                        const int t = int(wt >> 3);
                        if (lane < sc_u4) {
                          const uint4* const src_sc = reinterpret_cast<const uint4*>(
                              a.ret_stage + (size_t(w) * TCAP + t) * R_RET + H);
                          uint4* const dst_sc =
                              reinterpret_cast<uint4*>(a.peer_lsa[w] + off_ret_in_fn() +
                                                       (size_t(a.rank) * TCAP + t) * R_RET + H);
                          st_cs_u4(dst_sc + lane, __ldcg(src_sc + lane));
                        }
                      }
                    }
                  }
                  __syncthreads();
                  const int n_gp = s_n_gin_pack;
                  if (n_gp > 0) {
                    if (warp < kMathWarps) {
                      const int n_u4_ret = int(R_RET >> 4);
                      for (int gi = warp; gi < n_gp; gi += kMathWarps) {
                        const uint32_t wt = s_gin_wt[gi];
                        const int w = int(wt & 7u);
                        const int t = int(wt >> 3);
                        const int slot = int(s_gin_slot[gi]);
                        if (lane == 0)
                          reinterpret_cast<uint16_t*>(a.sym_local +
                                                      a.off.ret_idx_out)[size_t(w) * TCAP + slot] =
                              uint16_t(t);
                        const uint4* const src4 = reinterpret_cast<const uint4*>(
                            a.ret_stage + (size_t(w) * TCAP + t) * R_RET);
                        uint4* const dst4 = reinterpret_cast<uint4*>(
                            ret_pack_out + (size_t(w) * TCAP + slot) * R_RET);
                        int j = lane;
                        for (; j + 32 < n_u4_ret; j += 2 * 32) {
                          const uint4 v0 = __ldcg(src4 + j);
                          const uint4 v1 = __ldcg(src4 + j + 32);
                          st_cs_u4(dst4 + j, v0);
                          st_cs_u4(dst4 + j + 32, v1);
                        }
                        if (j < n_u4_ret) st_cs_u4(dst4 + j, __ldcg(src4 + j));
                      }
                      fence_acq_rel_sys();
                    }
                    __syncthreads();
                    if (warp == kProdWarp) {
                      for (int gi = lane; gi < n_gp; gi += 32) {
                        const uint32_t wt = s_gin_wt[gi];
                        const int w = int(wt & 7u);
                        const int slot = int(s_gin_slot[gi]);
                        st_rel_gpu_u64(&a.g_ret_ring[size_t(w) * TCAP + slot],
                                       (uint64_t(uint32_t(epoch)) << 32) | 1ull);
                      }
                    }
                  }
                  if (has_lsa_peer) {
                    if constexpr (!kSingleBatch) {
                      if (!is_last_batch) {
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        __syncthreads();
                      }
                    }
                  }
                }
              }
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncthreads();
          }
        }  // for ch
        if (!s_ok) break;

        if (tid == 0) {
          if ((s_l1 != 0)) {
            fence_acq_rel_gpu();
            atomicAdd((gmap->uniform_1g != 0) ? &a.ctrl->l1_done[s_el] : &a.grp_l1_done[s_my_gid],
                      1);
            if (a.record_ts) a.ctrl->ts[10] = gtime();
          } else {
            s_local_fc2 += 1;
          }
        }
        __syncthreads();
      }  // while work queue

      if (!G::kDirectFp8 && (!kHasGin || has_lsa_peer)) {
        if (warp == kProdWarp && lane == 0 && s_ret_fl > 0) {
          asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
          asm volatile("fence.proxy.async.global;" ::: "memory");
          s_ret_fl = 0;
        }
        __syncthreads();
      }

      if (tid == 0) {
        if (!kHasGin || has_lsa_peer)
          fence_acq_rel_sys();
        else
          fence_acq_rel_gpu();
        const int n_fc2_total = s_total_g * nblk2;
        const int local_fc2_done = s_local_fc2;
        bool is_last_fc2 = false;
        if (n_fc2_total == 0) {
          is_last_fc2 = ((!kHasGin && !kProg) ? (bid == NC) : (bid == n_comm_ctas));
        } else if (local_fc2_done > 0) {
          is_last_fc2 = (atom_add_acq_rel_gpu(&a.ctrl->l2_done, local_fc2_done) + local_fc2_done ==
                         n_fc2_total);
        }
        if (is_last_fc2) {
          if (a.record_ts) a.ctrl->ts[5] = gtime();
          if (!kHasGin || has_lsa_peer) {
            fence_acq_rel_sys();
            for (int w = 0; w < W; ++w) {
              if (w == a.rank) continue;
              if constexpr (kHasGin) {
                if (((gin_mask >> w) & 1u) != 0u) continue;
              }
              int* pf = reinterpret_cast<int*>(a.peer_lsa[w] + a.off.lsa_ret_flag);
              st_rel_sys_i32(pf + a.rank, epoch);
            }
          }
          st_rel_gpu_i32(lsa_ret_flag + a.rank, epoch);
        }
      }
    }
  }

  // ===============================================================================================
  // PHASE 5: All 110 CTAs Progressive Flat-v Combine (100% shared!)
  // ===============================================================================================
  __syncwarp(0xffffffffu);
  __syncthreads();
  if (tid == 0) {
    s_ok = wait_ge_i32(lsa_ret_flag + a.rank, epoch, false) ? 1 : 0;
    s_rem_ok = 1;
    unsigned rdy_mask = s_ok ? (1u << a.rank) : 0u;
    if (s_ok) {
      for (int w = 0; w < W; ++w) {
        if (w == a.rank) continue;
        const int v = (kHasGin && ((gin_mask >> w) & 1u))
                          ? ld_acq_gpu_i32(&a.ctrl->ret_peer_ready[w])
                          : ld_acq_sys_i32(lsa_ret_flag + w);
        if (static_cast<int>(static_cast<unsigned>(v) - static_cast<unsigned>(epoch)) >= 0)
          rdy_mask |= (1u << w);
      }
    }
    s_rem_rdy = int(rdy_mask);
  }
  __syncthreads();

  const bool local_ok = (s_ok != 0);
  const unsigned full_mask = (1u << W) - 1u;
  const unsigned early_mask = static_cast<unsigned>(s_rem_rdy);
  const bool need_rem_wait = local_ok && (early_mask != full_mask);
  const bool did_early = need_rem_wait && (T > 0) && !(!kHasGin && kIsFp8 && T >= 512);
  const int nvt = H / 8;
  const int NV = T * nvt;
  const int comb_base = kHasGin ? n_comm_ctas : 0;
  const int n_comb = max(1, ncta - comb_base);
  const int vpc = (NV + n_comb - 1) / n_comb;
  const int v0 = (bid >= comb_base) ? ((bid - comb_base) * vpc) : 0;
  const int v1 = (bid >= comb_base) ? min(NV, v0 + vpc) : 0;

  auto run_combine_pass = [&](unsigned peer_mask, bool read_prev_out, bool zero_local,
                              bool keep_out_l2) {
    const int tt0 = v0 / nvt;
    const int tt1 = (v1 - 1) / nvt + 1;
    constexpr int kCombMaxTok = 128;
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    for (int tbase = tt0; tbase < tt1; tbase += kCombMaxTok) {
      const int ntk = min(kCombMaxTok, tt1 - tbase);
      unsigned* const s_owners = reinterpret_cast<unsigned*>(dyn);
      for (int j = tid; j < ntk; j += kThreads) {
        const int t = tbase + j;
        const int64_t* const ids = a.topk_ids + size_t(t) * TOPK;
        unsigned om = 0u;
        for (int k = 0; k < TOPK; ++k) {
          const int64_t id = ids[k];
          const int me = map_eid(a, id, we64);
          if (me >= 0) om |= 1u << (me / EL);
        }
        s_owners[j] = om;
      }
      __syncthreads();
      const int cv0 = max(v0, tbase * nvt);
      const int cv1 = min(v1, (tbase + ntk) * nvt);
      int v = cv0 + tid;
      if (v < cv1) {
        int t = v / nvt;
        int hv = v - t * nvt;
        for (; v < cv1; v += kThreads) {
          const unsigned active = s_owners[t - tbase] & peer_mask;
          if (!(read_prev_out && active == 0u)) {
            const int h8 = hv << 3;
            __nv_bfloat16* const out_p = a.out + size_t(t) * H + h8;
            const __nv_bfloat16* const lf_p = a.local_fold + (size_t(a.rank) * TCAP + t) * H + h8;
            const bool has_local = !read_prev_out && (((active >> a.rank) & 1u) != 0u);
            const unsigned rem_act = active & ~(1u << a.rank);
            uint4 out4;
            if (!read_prev_out && rem_act == 0u) {
              out4 = has_local ? __ldcg(reinterpret_cast<const uint4*>(lf_p)) : z4;
            } else {
              float s[8] = {};
              if (read_prev_out || has_local) {
                const uint4 u = read_prev_out ? *reinterpret_cast<const uint4*>(out_p)
                                              : __ldcg(reinterpret_cast<const uint4*>(lf_p));
                const __nv_bfloat162* const b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                  const float2 f = __bfloat1622float2(b2[r]);
                  s[2 * r] = f.x;
                  s[2 * r + 1] = f.y;
                }
              }
              const int sc_col = hv >> 3;
              for (int w = 0; w < W; ++w) {
                if (!((rem_act >> w) & 1u)) continue;
                uint16_t sc_u16;
                uint2 q8;
                if constexpr (!kHasGin) {
                  sc_u16 = __ldcg(reinterpret_cast<const uint16_t*>(
                                      (a.sym_local + off_ret_in_fn()) + size_t(W) * TCAP * H +
                                      (size_t(w) * TCAP + t) * SC_BYTES) +
                                  sc_col);
                  q8 = __ldcg(reinterpret_cast<const uint2*>((a.sym_local + off_ret_in_fn()) +
                                                             (size_t(w) * TCAP + t) * H + h8));
                } else {
                  const int rslot = ((gin_mask >> w) & 1u)
                                        ? int(__ldcg(a.ret_slot_of + size_t(w) * TCAP + t))
                                        : t;
                  const uint8_t* const rrow =
                      (a.sym_local + off_ret_in_fn()) + (size_t(w) * TCAP + rslot) * R_RET;
                  sc_u16 = __ldcg(reinterpret_cast<const uint16_t*>(rrow + H) + sc_col);
                  q8 = __ldcg(reinterpret_cast<const uint2*>(rrow + h8));
                }
                const float sc_f = __bfloat162float(__ushort_as_bfloat16(sc_u16));
                const int8_t* const qb = reinterpret_cast<const int8_t*>(&q8);
#pragma unroll
                for (int r = 0; r < 8; ++r) s[r] += sc_f * float(qb[r]);
              }
              uint32_t pk[4];
#pragma unroll
              for (int r = 0; r < 4; ++r) {
                const __nv_bfloat162 b2 = __floats2bfloat162_rn(s[2 * r], s[2 * r + 1]);
                pk[r] = *reinterpret_cast<const uint32_t*>(&b2);
              }
              out4 = make_uint4(pk[0], pk[1], pk[2], pk[3]);
            }
            if (keep_out_l2)
              *reinterpret_cast<uint4*>(out_p) = out4;
            else
              st_cs_u4(reinterpret_cast<uint4*>(out_p), out4);
          }
          hv += kThreads;
          while (hv >= nvt) {
            hv -= nvt;
            ++t;
          }
        }
      }
      __syncthreads();
      if (zero_local) {
        int vz = cv0 + tid;
        if (vz < cv1) {
          int t = vz / nvt;
          int hv = vz - t * nvt;
          for (; vz < cv1; vz += kThreads) {
            if ((s_owners[t - tbase] >> a.rank) & 1u) {
              st_cs_u4(reinterpret_cast<uint4*>(a.local_fold + (size_t(a.rank) * TCAP + t) * H +
                                                (hv << 3)),
                       z4);
            }
            hv += kThreads;
            while (hv >= nvt) {
              hv -= nvt;
              ++t;
            }
          }
        }
        __syncthreads();
      }
    }
  };

  if (did_early && v0 < v1) {
    run_combine_pass(early_mask, /*read_prev_out=*/false, /*zero_local=*/true,
                     /*keep_out_l2=*/true);
  }
  if (need_rem_wait) {
    if (tid == 0) {
      for (int w = 0; w < W; ++w) {
        if ((early_mask >> w) & 1u) continue;
        const bool ok_w = (kHasGin && ((gin_mask >> w) & 1u))
                              ? wait_ge_i32(&a.ctrl->ret_peer_ready[w], epoch, false)
                              : wait_ge_i32(lsa_ret_flag + w, epoch, true);
        if (!ok_w) s_rem_ok = 0;
      }
    }
    __syncthreads();
  }
  const bool all_ok = local_ok && (s_rem_ok != 0);
  if (!all_ok && tid == 0) {
    atomicCAS(&a.ctrl->err_code, 0, kErrRetWait);
    atomicAdd(&a.ctrl->err_count, 1);
  }
  __syncthreads();
  if (all_ok && v0 < v1) {
    if (did_early) {
      run_combine_pass(full_mask & ~early_mask, /*read_prev_out=*/true, /*zero_local=*/false,
                       /*keep_out_l2=*/false);
    } else {
      run_combine_pass(full_mask, /*read_prev_out=*/false, /*zero_local=*/true,
                       /*keep_out_l2=*/false);
    }
  }
  __syncthreads();

  // ===============================================================================================
  // PHASE 6: Last CTA resets per-epoch counters + Exit Barrier (LSA <2us or World GIN Barrier)
  // ===============================================================================================
  if (tid == 0) {
    fence_acq_rel_gpu();
    s_ok = (atomicAdd(&a.ctrl->exit_bar, 1) == ncta - 1) ? 1 : 0;
  }
  __syncthreads();
  if (s_ok) {
    const bool gmap_ok = (a.ctrl->gmap_ready == epoch && a.ctrl->gmap_err != epoch);
    const int act_reset = gmap_ok ? a.gmap->act_el : 0;
    const int tg_reset = (gmap_ok && act_reset > 0) ? a.gmap->grp_prefix[act_reset] : 0;
    const bool u1g_reset = gmap_ok && (a.gmap->uniform_1g != 0);
    for (int i = tid; i < W * EL; i += kThreads) a.ctrl->g_el_cnt[i] = 0;
    if (u1g_reset) {
      for (int p = tid; p < act_reset; p += kThreads) a.ctrl->l1_done[int(a.gmap->ord[p])] = 0;
    } else {
      for (int i = tid; i < tg_reset; i += kThreads) a.grp_l1_done[i] = 0;
    }
    for (int i = tid; i < W * K_SUB; i += kThreads) a.ctrl->g_sub_u_cnt[i] = 0;
    if (tid < W) {
      a.ctrl->g_ret_head[tid] = 0;
      a.ctrl->g_ret_tail[tid] = 0;
      a.ctrl->lsa_ret_done[tid] = 0;
      a.ctrl->disp_pack_prog[tid] = 0;
    }
    if (tid == 0) {
      a.ctrl->queue = 0;
      a.ctrl->l2_done = 0;
      a.ctrl->exit_bar = 0;
      if (a.record_ts) a.ctrl->ts[7] = gtime();
    }
    __syncthreads();
    // R5: fail-closed exit. ncclGinBarrier has no timeout, so a rank that already latched an error
    // (e.g. a peer never launched -> kSpinNs waits expired) must not enter it, or it hangs forever.
    // The session is then fault-latched: reset() refuses after a GIN fault (destroy + recreate).
    // (Reuses s_ok: every thread already took the `if (s_ok)` branch before the __syncthreads
    // above.)
    if (tid == 0) s_ok = (ld_acq_gpu_i32(&a.ctrl->err_count) != s_scal[41]) ? 2 : 1;
    __syncthreads();
    if (W > 1 && s_ok == 1 && a.zero_barrier == 0) {
      if constexpr (kHasGin) {
        ncclGinBarrier(ncclCoopCta(), ncclGinAllContexts(*a.dev_comm), ncclTeamTagWorld(), 0,
                       cuda::memory_order_acq_rel, ncclGinFenceLevel::None);
      } else {
        if (tid == 0) {
          fence_acq_rel_sys();
          for (int w = 0; w < W; ++w) {
            if (w != a.rank) {
              st_rel_sys_i32(reinterpret_cast<int*>(a.peer_lsa[w] + a.off.lsa_exit_flag) + a.rank,
                             epoch);
            }
          }
          int* const my_ef = reinterpret_cast<int*>(a.sym_local + a.off.lsa_exit_flag);
          for (int w = 0; w < W; ++w) {
            if (w != a.rank && !wait_ge_i32(my_ef + w, epoch, true)) {
              atomicCAS(&a.ctrl->err_code, 0, kErrExitWait);
              atomicAdd(&a.ctrl->err_count, 1);
            }
          }
        }
        __syncthreads();
      }
    }
    if (tid == 0) {
      if (a.record_ts) a.ctrl->ts[8] = gtime();
      if constexpr (kHasGin) {
        for (int w = 0; w < W; ++w) {
          if ((gin_mask >> w) & 1u) {
            a.ctrl->gin_ep[w] += 1ull;
            if (c_gin >= 2) a.ctrl->gin_ep_r1[w] += 1ull;
            if constexpr (kProg) {
              a.ctrl->gin_ep_prog[w] += 1ull;
              if (gmap_ok) a.ctrl->gin_disp_u_base[w] += uint64_t(a.gmap->expect_ret[w]);
            } else {
              a.ctrl->gin_ep_ksub[w] += 1ull;
            }
          }
        }
      }
      a.ctrl->epoch = epoch;
      fence_acq_rel_gpu();
    }
  }
}

}  // namespace fused_ep
#endif  // FUSED_EP_SKIP_LARGE256
