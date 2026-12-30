/*
 * SM8x (cc 8.0 - 8.9) DSA indexer logits, paged (decode) form.
 *
 *   s[b*next_n + j, pos] = k_scale[pos] * sum_h w[b*next_n + j, h] * relu(q[b, j, h] . k[pos])
 *   valid pos in [0, context_lens[b][j]),  H = 8, D = 128
 *
 * Same structure as the ragged kernel (see dsa_indexer_sm80_common.cuh): e4m3 bytes are converted
 * into normal fp16 values (q and k: value * 2^-4, NaN preserved), mma.sync m16n8k16 fp16 with
 * fp32 accumulation, keys = MMA M, the 8 heads of one token = MMA N.  The accumulator holds
 * (q . k) * 2^-8, the head weights are loaded as w * 2^4 and the key scale is applied as
 * k_scale * 2^4 (unlike the ragged kernel, which loads w * 2^8 and applies k_scale directly), so
 * the 2^8 is restored by two exact power-of-two factors.  The module is compiled with
 * use_fast_math=False (no FTZ).
 * Range (see dsa_indexer_logits_paged): |w|, |k_scale| <= FLT_MAX / 16.
 *
 * Paged layout: cache is uint8 [num_blocks, block_size, 1, 132]; per block the first block_size *
 * 128 bytes are the fp8 values, the following block_size * 4 bytes the fp32 scales.
 *
 * Mapping: grid = (B, key splits).  A CTA owns one request and a contiguous key range; every key of
 * the range is read once and scored against all next_n tokens of the request.  The next_n tokens
 * of the request are fixed at compile time (NT = 1, 2, 4); a warp step scores TG = 4 / NT tiles of
 * 16 keys, so that (tile, token) always forms the four items of the ragged kernel's quad
 * reduce-scatter (lane t of a quad ends with the complete head sum of item t = tile t / NT, token
 * t % NT).  Q (B fragments) and the head weights live in registers, there is no shared memory.
 */
#include <climits>

#include "dsa_indexer_sm80_common.cuh"
#include "tvm_ffi_utils.h"

#ifndef DSA_PAGED_PIPE
#define DSA_PAGED_PIPE 1  // 1: prefetch the next key step of a warp before scoring the current one
#endif

namespace dsa_sm80 {

constexpr int kPWarps = 4;
constexpr int kPThreads = kPWarps * 32;
constexpr int kPKT = 16;  // keys per MMA tile
// min resident CTAs the register budget is sized for: the NT = 1 step keeps 4 tiles of raw key data
// per stage (64 registers x 2 stages), a cap of 170 registers makes it spill
#ifndef DSA_PAGED_MINBLOCKS
#define DSA_PAGED_MINBLOCKS 3
#endif
template <int NT>
constexpr int paged_min_blocks() {
  return NT == 1 ? 2 : DSA_PAGED_MINBLOCKS;
}

struct PagedParams {
  const uint8_t* q;      // [B * NT, 8, 128]
  const uint8_t* cache;  // paged cache
  const float* w;        // [B * NT, 8]
  const int32_t* ctx;    // [B, NT], row pitch ctx_ld
  const int32_t* bt;     // [B, max_blocks], row pitch bt_ld
  float* out;            // [B * NT, W], row pitch ldo
  int64_t cache_stride;  // bytes between pages
  int64_t ctx_ld, bt_ld, ldo;
  int W;
  int bs_shift;  // log2(block_size)
  int bt_cols;
  int num_pages;
};

__device__ __forceinline__ uint32_t pick4(const uint4& u, int cc) {
  return cc == 0 ? u.x : cc == 1 ? u.y : cc == 2 ? u.z : u.w;
}

// raw key data of one warp step (TG tiles of 16 keys): lane (g, t) holds the uint4 t and 4 + t of
// the key rows g and g + 8 of every tile, plus the scales of the two keys of its own item
template <int NT>
struct PStage {
  static constexpr int TG = 4 / NT;
  uint4 raw[TG][2][2];
  float ksc[2];
};

template <int NT>
__global__ void __launch_bounds__(kPThreads, paged_min_blocks<NT>())
    dsa_indexer_logits_paged_kernel(const PagedParams p, int num_splits) {
  constexpr int TG = 4 / NT;     // tiles per warp step
  constexpr int SK = kPKT * TG;  // keys per warp step (16, 32 or 64: divides every page size >= 64)
  const int b = blockIdx.x;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  const int my_tok = t % NT,
            my_s = t / NT;  // the item this lane finishes: (tile my_s, token my_tok)

  // --- key range of this CTA: all tokens of the request share it ---
  int64_t raw_kmax = 0;
#pragma unroll
  for (int j = 0; j < NT; ++j) raw_kmax = max(raw_kmax, (int64_t)__ldg(p.ctx + b * p.ctx_ld + j));
  const int64_t max_pos = min((int64_t)p.bt_cols << p.bs_shift, (int64_t)p.W);
  const int64_t kmax = min(raw_kmax, max_pos);
  if (kmax <= 0) return;
  const int64_t chunk = (((kmax + num_splits - 1) / num_splits + 63) & ~63LL);
  const int64_t base = (int64_t)blockIdx.y * chunk;
  const int64_t end = min(kmax, base + chunk);
  if (base >= end) return;

  // --- Q B fragments (token j: 8 k16 blocks x 2 regs) and head weights, in registers ---
  uint32_t qb[NT][8][2];
  float2 wr[NT];
#pragma unroll
  for (int j = 0; j < NT; ++j) {
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      uint4 x = __ldg(reinterpret_cast<const uint4*>(p.q + ((int64_t)(b * NT + j) * kH + g) * kD +
                                                     64 * hh + 16 * t));
      uint32_t xs[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
      for (int cc = 0; cc < 4; ++cc) cvt_word(xs[cc], qb[j][4 * hh + cc][0], qb[j][4 * hh + cc][1]);
    }
    // 2^4 * w (exact) undoes half of the 2^-8 on q . k, the other half is k_scale * 2^4 in the
    // epilogue; contract: |w| <= FLT_MAX / 16
    wr[j].x = __ldg(p.w + (int64_t)(b * NT + j) * kH + 2 * t) * 16.f;
    wr[j].y = __ldg(p.w + (int64_t)(b * NT + j) * kH + 2 * t + 1) * 16.f;
  }
  const int my_ctx = __ldg(p.ctx + b * p.ctx_ld + my_tok);
  float* const orow = p.out + (int64_t)(b * NT + my_tok) * p.ldo;
  const int32_t* const btrow = p.bt + (int64_t)b * p.bt_ld;
  const int bs_mask = (1 << p.bs_shift) - 1;
  // Steps never straddle `end` except in the CTA that owns the request's last keys (end == kmax);
  // there the tiles past `end` re-read the last tile instead of branching.  Their positions are >=
  // end >= my_ctx, so the store guard drops them and their values (and scales) are never used.
  const int64_t last_tile = (end - 1) & ~((int64_t)kPKT - 1);
  const int64_t lim = min(max((int64_t)my_ctx, (int64_t)0), kmax);
  const int64_t scale_off = (int64_t)128 << p.bs_shift;  // block_size * 128 bytes of values

  // --- global loads of one warp step (keys sk .. sk + SK - 1) ---
  auto load_stage = [&](int64_t sk, PStage<NT>& st) {
#pragma unroll
    for (int s = 0; s < TG; ++s) {
      const int64_t tb = min(sk + kPKT * s, last_tile);
      const int64_t blk = tb >> p.bs_shift;
      const int page = (blk >= 0 && blk < p.bt_cols) ? __ldg(btrow + blk) : -1;
      const bool ok_page = (uint32_t)page < (uint32_t)p.num_pages;
      if (ok_page) {
        const uint8_t* pbase = p.cache + (int64_t)page * p.cache_stride;
        const int off = (int)(tb & bs_mask);
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
          const uint4* src =
              reinterpret_cast<const uint4*>(pbase + (int64_t)(off + g + 8 * rr) * kD);
          st.raw[s][rr][0] = __ldg(src + t);
          st.raw[s][rr][1] = __ldg(src + 4 + t);
        }
      } else {
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
          st.raw[s][rr][0] = make_uint4(0, 0, 0, 0);
          st.raw[s][rr][1] = make_uint4(0, 0, 0, 0);
        }
      }
    }
    // scales of this lane's keys; keys past my_ctx are read but never stored
    const int64_t tb = min(sk + kPKT * my_s, last_tile);
    const int64_t blk = tb >> p.bs_shift;
    const int page = (blk >= 0 && blk < p.bt_cols) ? __ldg(btrow + blk) : -1;
    if ((uint32_t)page < (uint32_t)p.num_pages) {
      const float* sc =
          reinterpret_cast<const float*>(p.cache + (int64_t)page * p.cache_stride + scale_off) +
          (tb & bs_mask) + g;
      st.ksc[0] = __ldg(sc);
      st.ksc[1] = __ldg(sc + 8);
    } else {
      st.ksc[0] = 0.f;
      st.ksc[1] = 0.f;
    }
  };

  // --- score one warp step and write the valid positions ---
  auto compute = [&](int64_t sk, const PStage<NT>& st) {
    float v[4][2];  // item (s * NT + j): head-pair partial for keys g and g + 8
#pragma unroll
    for (int s = 0; s < TG; ++s) {
      float acc[NT][4];
#pragma unroll
      for (int j = 0; j < NT; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        const int hh = c >> 2, cc = c & 3;
        uint32_t lo0, hi0, lo1, hi1;
        cvt_word(pick4(st.raw[s][0][hh], cc), lo0, hi0);  // key row g
        cvt_word(pick4(st.raw[s][1][hh], cc), lo1, hi1);  // key row g + 8
        const uint32_t A[4] = {lo0, lo1, hi0, hi1};
#pragma unroll
        for (int j = 0; j < NT; ++j) mma16816(acc[j], A, qb[j][c][0], qb[j][c][1]);
      }
#pragma unroll
      for (int j = 0; j < NT; ++j) {
        v[s * NT + j][0] = relu_nan(acc[j][0]) * wr[j].x + relu_nan(acc[j][1]) * wr[j].y;
        v[s * NT + j][1] = relu_nan(acc[j][2]) * wr[j].x + relu_nan(acc[j][3]) * wr[j].y;
      }
    }
    // quad reduce-scatter: lane t ends with the complete head sum of item t
    const bool b1 = (t >> 1) & 1, b0 = t & 1;
    float kept[2][2];
#pragma unroll
    for (int kk = 0; kk < 2; ++kk)
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        float keep = b1 ? v[2 + kk][r] : v[kk][r];
        float send = b1 ? v[kk][r] : v[2 + kk][r];
        kept[kk][r] = keep + __shfl_xor_sync(0xffffffffu, send, 2);
      }
    float res[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      float keep = b0 ? kept[1][r] : kept[0][r];
      float send = b0 ? kept[0][r] : kept[1][r];
      res[r] = keep + __shfl_xor_sync(0xffffffffu, send, 1);
    }
    const int64_t pos0 = sk + kPKT * my_s + g, pos1 = pos0 + 8;
    // the second 2^4 (exact power-of-two factors only): contract |k_scale| <= FLT_MAX / 16
    if (pos0 < lim) orow[pos0] = res[0] * (st.ksc[0] * 16.f);
    if (pos1 < lim) orow[pos1] = res[1] * (st.ksc[1] * 16.f);
  };

#if DSA_PAGED_PIPE
  int64_t sk = base + (int64_t)warp * SK;
  if (sk < end) {
    PStage<NT> cur;
    load_stage(sk, cur);
#pragma unroll 1
    for (;;) {
      const int64_t nsk = sk + (int64_t)kPWarps * SK;
      PStage<NT> nxt;
      if (nsk < end)
        load_stage(nsk, nxt);  // warp-uniform: next step in flight while scoring this one
      compute(sk, cur);
      if (nsk >= end) break;
      cur = nxt;
      sk = nsk;
    }
  }
#else
#pragma unroll 1
  for (int64_t sk = base + (int64_t)warp * SK; sk < end; sk += (int64_t)kPWarps * SK) {
    PStage<NT> st;
    load_stage(sk, st);
    compute(sk, st);
  }
#endif
}

}  // namespace dsa_sm80

void dsa_indexer_logits_sm80_paged(TensorView q, TensorView cache, TensorView w,
                                   TensorView context_lens, TensorView block_table, TensorView out,
                                   int64_t num_splits) {
  using namespace dsa_sm80;
  TVM_FFI_ICHECK_EQ(q.ndim(), 4) << "q must be [B, next_n, 8, 128]";
  TVM_FFI_ICHECK_EQ(q.size(2), kH);
  TVM_FFI_ICHECK_EQ(q.size(3), kD);
  TVM_FFI_ICHECK_EQ(q.dtype().bits, 8);
  const int B = q.size(0), NT = q.size(1);
  TVM_FFI_ICHECK(NT == 1 || NT == 2 || NT == 4) << "next_n must be 1, 2 or 4";
  TVM_FFI_ICHECK_EQ(q.stride(3), 1);
  TVM_FFI_ICHECK_EQ(q.stride(2), kD);
  TVM_FFI_ICHECK(NT <= 1 || q.stride(1) == kH * kD);
  TVM_FFI_ICHECK(B <= 1 || q.stride(0) == (int64_t)NT * kH * kD);
  TVM_FFI_ICHECK_EQ(w.ndim(), 2);
  TVM_FFI_ICHECK_EQ(w.size(0), B * NT);
  TVM_FFI_ICHECK_EQ(w.size(1), kH);
  TVM_FFI_ICHECK(B * NT <= 1 || w.stride(0) == kH);
  TVM_FFI_ICHECK_EQ(w.stride(1), 1);

  TVM_FFI_ICHECK_EQ(cache.ndim(), 4) << "cache must be [num_blocks, block_size, 1, 132]";
  TVM_FFI_ICHECK_EQ(cache.dtype().bits, 8);
  TVM_FFI_ICHECK_EQ(cache.size(2), 1);
  TVM_FFI_ICHECK_EQ(cache.size(3), kD + 4);
  const int bs = cache.size(1);
  TVM_FFI_ICHECK(bs >= kPKT && (bs & (bs - 1)) == 0) << "block_size must be a power of two >= 16";
  TVM_FFI_ICHECK_EQ(cache.stride(1), kD + 4);
  TVM_FFI_ICHECK_EQ(cache.stride(3), 1);
  TVM_FFI_ICHECK(cache.stride(0) >= (int64_t)bs * (kD + 4) && cache.stride(0) % 16 == 0)
      << "cache page stride must hold a whole block and be a multiple of 16 bytes";
  TVM_FFI_ICHECK(reinterpret_cast<uintptr_t>(cache.data_ptr()) % 16 == 0)
      << "cache must be 16-byte aligned";
  TVM_FFI_ICHECK(reinterpret_cast<uintptr_t>(q.data_ptr()) % 16 == 0)
      << "q must be 16-byte aligned";

  TVM_FFI_ICHECK_EQ(context_lens.ndim(), 2);
  TVM_FFI_ICHECK_EQ(context_lens.size(0), B);
  TVM_FFI_ICHECK_EQ(context_lens.size(1), NT);
  TVM_FFI_ICHECK(NT <= 1 || context_lens.stride(1) == 1);
  TVM_FFI_ICHECK_EQ(context_lens.dtype().bits, 32);
  TVM_FFI_ICHECK_EQ(block_table.ndim(), 2);
  TVM_FFI_ICHECK_EQ(block_table.size(0), B);
  TVM_FFI_ICHECK(block_table.size(1) <= 1 || block_table.stride(1) == 1);
  TVM_FFI_ICHECK_EQ(block_table.dtype().bits, 32);
  TVM_FFI_ICHECK_EQ(out.ndim(), 2);
  TVM_FFI_ICHECK_EQ(out.size(0), B * NT);
  TVM_FFI_ICHECK_EQ(out.stride(1), 1) << "out needs a unit column stride";
  TVM_FFI_ICHECK(out.size(0) <= 1 || out.stride(0) >= out.size(1)) << "out rows must not overlap";
  TVM_FFI_ICHECK(num_splits >= 1 && num_splits <= 65535);

  ffi::CUDADeviceGuard device_guard(q.device().device_id);
  cudaStream_t stream = get_stream(q.device());
  if (B == 0 || out.size(1) == 0) return;

  PagedParams p;
  p.q = static_cast<const uint8_t*>(q.data_ptr());
  p.cache = static_cast<const uint8_t*>(cache.data_ptr());
  p.w = static_cast<const float*>(w.data_ptr());
  p.ctx = static_cast<const int32_t*>(context_lens.data_ptr());
  p.bt = static_cast<const int32_t*>(block_table.data_ptr());
  p.out = static_cast<float*>(out.data_ptr());
  p.cache_stride = cache.stride(0);
  p.ctx_ld = context_lens.stride(0);
  p.bt_ld = block_table.stride(0);
  p.ldo = out.stride(0);
  p.W = out.size(1);
  int bs_shift = 0;
  while ((1 << bs_shift) < bs) ++bs_shift;
  p.bs_shift = bs_shift;
  p.bt_cols = block_table.size(1);
  p.num_pages = cache.size(0);

  dim3 grid(B, (unsigned)num_splits);
  switch (NT) {
    case 1:
      dsa_indexer_logits_paged_kernel<1><<<grid, kPThreads, 0, stream>>>(p, (int)num_splits);
      break;
    case 2:
      dsa_indexer_logits_paged_kernel<2><<<grid, kPThreads, 0, stream>>>(p, (int)num_splits);
      break;
    default:
      dsa_indexer_logits_paged_kernel<4><<<grid, kPThreads, 0, stream>>>(p, (int)num_splits);
      break;
  }
  cudaError_t e = cudaGetLastError();
  TVM_FFI_ICHECK(e == cudaSuccess)
      << "dsa_indexer_logits_sm80_paged launch: " << cudaGetErrorString(e);
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(dsa_indexer_logits_sm80_paged, dsa_indexer_logits_sm80_paged);
