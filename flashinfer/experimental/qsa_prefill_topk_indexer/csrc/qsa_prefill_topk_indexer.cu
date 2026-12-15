// Copyright (c) 2026 by FlashInfer team.
// SPDX-License-Identifier: Apache-2.0
//
// QSA stage-1 prefill top-k block indexer for SM107 over a flat BF16 key
// tensor with per-row key ranges: fused BF16 tensor-core scoring and exact
// top-512 block selection per query row, expanded to token ids with the
// causal tail (int32 [rows, 2051], -1 padded).
//
// The [rows, max_row_keys] score matrix is never materialised. Each row's key
// range is cut into splits; a strided sample of a split gives a score
// threshold, and one scoring pass appends every block at or above it to a
// candidate list. The result is exact, not approximate: a split that ends
// with fewer than min(512, blocks in split) candidates is re-run with
// threshold 0, and a list that approaches its capacity is compacted to its
// top entries with an exact radix select, so the union of a row's lists
// always contains its top 512. The final kernel selects the top 512 of the
// union. Ties on the float32 score break toward the lower block index, so
// the output is bitwise repeatable. See the PyTorch reference and the
// tie-aware check in tests/experimental/test_qsa_prefill_topk_indexer.py.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <mutex>
#include <unordered_set>

#include "tvm_ffi_utils.h"

namespace ffi = tvm::ffi;
using ffi::TensorView;

#define CRX 4
#define TOPK 512
#define OWIDTH 2051
#define BMROWS 32
#define BNKEYS 64
#define DDIM 128
#define NTHR 256
#define KLOADS (BNKEYS * 16 / NTHR)
#define CAPC 4096
#define NSAMPT 8
#define SS (NSAMPT * BNKEYS)
#define SSTR (SS + 8)
#define ZSAFE 4.8f
#define CHK 8
// Upper bound of the per-split candidate target, in units of TOPK. A split
// that collects fewer than TOPK candidates is scored a second time, so the
// bound must leave the sampled threshold enough margin on the longest splits.
#ifndef CTGT_CAP
#define CTGT_CAP 5.0f
#endif

__device__ __forceinline__ unsigned smaddr(const void* p) {
  return (unsigned)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ float relu(float x) { return fmaxf(x, 0.0f); }

struct Sh {
  __nv_bfloat16* kb;
  uint64_t* cbuf;
  uint16_t* samp;
  int* hist;
  int* scan;
  int* cnt;
  int* nrw;
  int* rst;
  unsigned* tau;
  unsigned* tix;
  unsigned* flag;
};

__device__ __forceinline__ void init_sh(Sh& s, char* p) {
  s.kb = (__nv_bfloat16*)p;
  p += 2 * BNKEYS * DDIM * 2;
  s.cbuf = (uint64_t*)p;
  s.samp = (uint16_t*)p;
  const int u = CAPC * 8, v = BMROWS * SSTR * 2;
  p += (u > v ? u : v);
  s.hist = (int*)p;
  p += 256 * 4;
  s.scan = (int*)p;
  p += 8 * 4;
  s.cnt = (int*)p;
  p += BMROWS * 4;
  s.nrw = (int*)p;
  p += BMROWS * 4;
  s.rst = (int*)p;
  p += BMROWS * 4;
  s.tau = (unsigned*)p;
  p += BMROWS * 4;
  s.tix = (unsigned*)p;
  p += BMROWS * 4;
  s.flag = (unsigned*)p;
}
static const int SHBYTES = 2 * BNKEYS * DDIM * 2 +
                           ((CAPC * 8 > BMROWS * SSTR * 2) ? CAPC * 8 : BMROWS * SSTR * 2) +
                           256 * 4 + 8 * 4 + 5 * BMROWS * 4 + 16;

// Parallel suffix-scan over a 256-bin histogram: find the largest digit b such
// that count(digit > b) < need <= count(digit >= b).  out[0]=b out[1]=count(>b)
// out[2]=hist[b].  Executed by the 32 threads whose `lane` is 0..31.
__device__ __forceinline__ void bin_scan256(const int* hist, int need, int lane, int* out) {
  int h[8];
  const int gb = 8 * (31 - lane);
#pragma unroll
  for (int z = 0; z < 8; ++z) h[z] = hist[gb + z];
  int part = 0;
#pragma unroll
  for (int z = 0; z < 8; ++z) part += h[z];
  int sc = part;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    int v = __shfl_up_sync(0xffffffffu, sc, off);
    if (lane >= off) sc += v;
  }
  unsigned m = __ballot_sync(0xffffffffu, sc >= need);
  int L = (m == 0u) ? 31 : (__ffs((int)m) - 1);
  if (lane == L) {
    int cum = sc - part, b = gb, hb = h[0];
#pragma unroll
    for (int z = 7; z >= 0; --z) {
      if (cum + h[z] >= need) {
        b = gb + z;
        hb = h[z];
        break;
      }
      cum += h[z];
    }
    out[0] = b;
    out[1] = cum;
    out[2] = hb;
  }
}

__device__ __forceinline__ int append_pair_batched(uint64_t* obuf, int lane, bool producer,
                                                   int base, int added, int kx, int nq, unsigned b0,
                                                   unsigned b1, unsigned taub, unsigned taux) {
  bool p0 = producer && kx < nq && b0 >= taub && (b0 > taub || (unsigned)kx <= taux);
  bool p1 = producer && kx + 1 < nq && b1 >= taub && (b1 > taub || (unsigned)(kx + 1) <= taux);
  unsigned m0 = __ballot_sync(0xffffffffu, p0);
  unsigned m1 = __ballot_sync(0xffffffffu, p1);
  int leader = lane & ~3;
  unsigned g0 = (m0 >> leader) & 15u;
  unsigned g1 = (m1 >> leader) & 15u;
  unsigned prev = (1u << (lane & 3)) - 1u;
  int rank0 = __popc(g0 & prev) + __popc(g1 & prev);
  int rank1 = rank0 + (int)p0;
  int pos = base + added;
  if (p0 && pos + rank0 < CAPC) obuf[pos + rank0] = ((uint64_t)b0 << 32) | (uint32_t)(~kx);
  if (p1 && pos + rank1 < CAPC) obuf[pos + rank1] = ((uint64_t)b1 << 32) | (uint32_t)(~(kx + 1));
  return added + __popc(g0) + __popc(g1);
}

template <int NT>
__device__ uint64_t cta_select(Sh* sm, int c, int need, int maxkeep, int tid) {
  uint64_t prefix = 0, pmask = 0;
  int above = 0;
  for (int d = 7; d >= 0; --d) {
    const int sh = d * 8;
    for (int i = tid; i < 256; i += NT) sm->hist[i] = 0;
    __syncthreads();
    for (int i = tid; i < c; i += NT) {
      uint64_t k = sm->cbuf[i];
      if ((k & pmask) == prefix) atomicAdd(&sm->hist[(int)((k >> sh) & 255)], 1);
    }
    __syncthreads();
    if (tid < 32) bin_scan256(sm->hist, need, tid, sm->scan);
    __syncthreads();
    int b = sm->scan[0], cum = sm->scan[1], hb = sm->scan[2];
    above += cum;
    need -= cum;
    prefix |= ((uint64_t)(unsigned)b) << sh;
    pmask |= ((uint64_t)0xFFull) << sh;
    if (above + hb <= maxkeep) break;
    __syncthreads();
  }
  return prefix;
}

// compact row r's candidate list down, raise tau
template <int NT>
__device__ void cta_compact(Sh* sm, int r, uint64_t* obuf, int tid, int maxkeep) {
  int c = sm->cnt[r];
  for (int i = tid; i < c; i += NT) sm->cbuf[i] = obuf[i];
  __syncthreads();
  uint64_t prefix = cta_select<NT>(sm, c, TOPK, maxkeep, tid);
  const int warp = tid >> 5, lane = tid & 31;
  if (tid == 0) *sm->flag = 0;
  __syncthreads();
  for (int base = 0; base < c; base += NT) {
    int i = base + tid;
    uint64_t k = (i < c) ? sm->cbuf[i] : 0;
    bool keep = i < c && k >= prefix;
    unsigned mask = __ballot_sync(0xffffffffu, keep);
    if (lane == 0) sm->scan[warp] = __popc(mask);
    __syncthreads();
    if (tid == 0) {
      int p = (int)*sm->flag;
#pragma unroll
      for (int w = 0; w < NT / 32; ++w) {
        int n = sm->scan[w];
        sm->scan[w] = p;
        p += n;
      }
      *sm->flag = (unsigned)p;
    }
    __syncthreads();
    int p = sm->scan[warp] + __popc(mask & ((1u << lane) - 1u));
    if (keep) obuf[p] = k;
    __syncthreads();
  }
  if (tid == 0) {
    sm->cnt[r] = (int)*sm->flag;
    sm->tau[r] = (uint32_t)(prefix >> 32);
    sm->tix[r] = ~(uint32_t)prefix;
  }
  __syncthreads();
}

template <int NT>
__device__ __forceinline__ void load_ktile(Sh* sm, int slot, const __nv_bfloat16* keys, int gk0,
                                           int klimit, int nkeys, int tid) {
  unsigned base = smaddr(&sm->kb[slot * (BNKEYS * DDIM)]);
#pragma unroll
  for (int i = 0; i < BNKEYS * 16 / NT; ++i) {
    int cid = tid + i * NT;
    int n = cid >> 4, cc = cid & 15;
    unsigned dst = base + n * 256 + (cc ^ (n & 7)) * 16;
    int kg = gk0 + n;
    int vb = (kg < klimit) ? 16 : 0;
    const char* src = (const char*)(keys + (size_t)min(kg, nkeys - 1) * DDIM) + cc * 16;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(vb));
  }
}

// 8 head-pair accumulators -> 2 scores per lane per j
template <int NA>
__device__ __forceinline__ void tile_mma(Sh* sm, int slot, const uint32_t ra[NA][8][4], int lane,
                                         float acc[NA][8][4]) {
#pragma unroll
  for (int i = 0; i < NA; ++i)
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
      for (int z = 0; z < 4; ++z) acc[i][j][z] = 0.0f;
  const unsigned kbase = smaddr(&sm->kb[slot * (BNKEYS * DDIM)]);
  const int grp = lane >> 3, rw = lane & 7;
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    uint32_t bf[8][2];
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) {
      int ntl = 2 * jj + (grp >> 1);
      int kh = grp & 1;
      int n = ntl * 8 + rw;
      int cc = 2 * s + kh;
      unsigned ad = kbase + n * 256 + (cc ^ (n & 7)) * 16;
      uint32_t r0, r1, r2, r3;
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                   : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                   : "r"(ad));
      bf[2 * jj][0] = r0;
      bf[2 * jj][1] = r1;
      bf[2 * jj + 1][0] = r2;
      bf[2 * jj + 1][1] = r3;
    }
#pragma unroll
    for (int i = 0; i < NA; ++i)
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+f"(acc[i][j][0]), "+f"(acc[i][j][1]), "+f"(acc[i][j][2]), "+f"(acc[i][j][3])
            : "r"(ra[i][s][0]), "r"(ra[i][s][1]), "r"(ra[i][s][2]), "r"(ra[i][s][3]), "r"(bf[j][0]),
              "r"(bf[j][1]));
      }
  }
}

template <int NT>
__global__ __launch_bounds__(NT, 3) void qsa_score(const __nv_bfloat16* __restrict__ q,
                                                   const __nv_bfloat16* __restrict__ keys,
                                                   const int* __restrict__ row_starts,
                                                   const int* __restrict__ row_ends,
                                                   uint64_t* __restrict__ cand,
                                                   int* __restrict__ cnts, int rows, int nkeys,
                                                   int rowTiles, int nsplit, float sample_z) {
  // NT == 256: one warp owns 4 query rows, lanes 0-15 / 16-31 split the head
  //            pairs and are reduced with one shuffle.
  // NT == 128: one warp owns 8 query rows and all 4 heads, so every lane is a
  //            producer and each key fragment feeds two MMA chains (half the
  //            ldmatrix traffic, no cross-lane head reduction).
  constexpr int NA = (NT == 256) ? 1 : 2;
  extern __shared__ char smem_raw[];
  Sh smv;
  init_sh(smv, smem_raw);
  Sh* sm = &smv;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int NW = NT / 32;

  const int rt = blockIdx.x % rowTiles;
  const int ch = blockIdx.x / rowTiles;
  const int row0 = rt * BMROWS;
  const int nr = min(BMROWS, rows - row0);
  if (nr <= 0) return;

  if (tid < BMROWS) {
    int i = tid;
    int rr = min(row0 + i, rows - 1);
    int st = row_starts[rr];
    sm->rst[i] = st;
    sm->nrw[i] = (i < nr) ? (row_ends[rr] - st) : 0;
    sm->cnt[i] = 0;
    sm->tau[i] = 0xFFFFFFFFu;
    sm->tix[i] = 0u;
  }
  __syncthreads();

  // ---- A fragments (q) resident in registers --------------------------------
  const int qloc = (NT == 256) ? ((warp << 2) + ((lane >> 2) & 3)) : ((warp << 3) + (lane >> 2));
  const int hp = (NT == 256) ? (lane >> 4) : 0;
  const int grow = min(row0 + qloc, rows - 1);
  const bool prodlane = (NT == 256) ? (lane < 16) : true;
  uint32_t ra[2][8][4];
  {
    const int k0 = 2 * (lane & 3);
    const __nv_bfloat16* qb = q + (size_t)grow * 4 * DDIM;
#pragma unroll
    for (int i = 0; i < NA; ++i) {
      const int hh = (NT == 256) ? hp : i;
      const __nv_bfloat16* h0 = qb + (2 * hh) * DDIM;
      const __nv_bfloat16* h1 = qb + (2 * hh + 1) * DDIM;
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        int kk = 16 * s + k0;
        ra[i][s][0] = *(const uint32_t*)(h0 + kk);
        ra[i][s][1] = *(const uint32_t*)(h1 + kk);
        ra[i][s][2] = *(const uint32_t*)(h0 + kk + 8);
        ra[i][s][3] = *(const uint32_t*)(h1 + kk + 8);
      }
    }
  }

  // ---- subgroup loop (rows sharing row_starts) ------------------------------
  int lo = 0;
  while (lo < nr) {
    const int st = sm->rst[lo];
    int hi = lo + 1;
    while (hi < nr && sm->rst[hi] == st) ++hi;
    int nmax = 0;
    for (int i = lo; i < hi; ++i)
      if (sm->nrw[i] > TOPK) nmax = max(nmax, sm->nrw[i]);

    if (nmax > 0) {
      int L = (nmax + nsplit - 1) / nsplit;
      L = (L + BNKEYS - 1) / BNKEYS * BNKEYS;
      int c0 = ch * L;
      int c1 = min(nmax, c0 + L);
      if (c0 < c1) {
        const int nsp = c1 - c0;
        const int ntiles = (nsp + BNKEYS - 1) / BNKEYS;
        const int nst = (ntiles >= 16) ? min(NSAMPT, max(2, ntiles >> 2)) : 0;
        const int klimit = st + c1;
        const bool act = (qloc >= lo && qloc < hi && sm->nrw[qloc] > TOPK);
        const int nq = act ? sm->nrw[qloc] : 0;
        const long slot = (long)min(row0 + qloc, rows - 1) * nsplit + ch;
        uint64_t* obuf = cand + slot * CAPC;
        const bool prod = (nq > 0) && prodlane;

        // ============ phase A: strided sample -> per-row threshold ==========
        if (ntiles >= 16) {
          load_ktile<NT>(sm, 0, keys, st + c0 + (ntiles / (2 * nst)) * BNKEYS, klimit, nkeys, tid);
          asm volatile("cp.async.commit_group;\n" ::);
          for (int sp = 0; sp < nst; ++sp) {
            const int cur = sp & 1;
            if (sp + 1 < nst) {
              int tt = ((sp + 1) * 2 + 1) * ntiles / (2 * nst);
              load_ktile<NT>(sm, cur ^ 1, keys, st + c0 + tt * BNKEYS, klimit, nkeys, tid);
            }
            asm volatile("cp.async.commit_group;\n" ::);
            asm volatile("cp.async.wait_group 1;\n" ::);
            __syncthreads();
            float acc[2][8][4];
            tile_mma<NA>(sm, cur, ra, lane, acc);
            {
              const int tt = (sp * 2 + 1) * ntiles / (2 * nst);
              const int kb0 = c0 + tt * BNKEYS + 2 * (lane & 3);
              uint16_t* dst = sm->samp + qloc * SSTR + sp * BNKEYS + 2 * (lane & 3);
#pragma unroll
              for (int j = 0; j < 8; ++j) {
                float s0 = relu(acc[0][j][0]) + relu(acc[0][j][2]);
                float s1 = relu(acc[0][j][1]) + relu(acc[0][j][3]);
                if (NA == 2) {
                  s0 += relu(acc[1][j][0]) + relu(acc[1][j][2]);
                  s1 += relu(acc[1][j][1]) + relu(acc[1][j][3]);
                } else {
                  s0 += __shfl_xor_sync(0xffffffffu, s0, 16);
                  s1 += __shfl_xor_sync(0xffffffffu, s1, 16);
                }
                int kx = kb0 + 8 * j;
                unsigned v0 = (kx < nq) ? (__float_as_uint(s0) >> 16) : 0u;
                unsigned v1 = (kx + 1 < nq) ? (__float_as_uint(s1) >> 16) : 0u;
                if (prod) *(uint32_t*)(dst + 8 * j) = v0 | (v1 << 16);
              }
            }
            __syncthreads();
          }
          // The binary search below is deliberately fully unrolled over all
          // configured sample slots.  Zero the unused tail so smaller samples do
          // not read stale shared memory while retaining that fast code shape.
          if (nst < NSAMPT && prod) {
            for (int sp = nst; sp < NSAMPT; ++sp) {
              uint16_t* dst = sm->samp + qloc * SSTR + sp * BNKEYS + 2 * (lane & 3);
#pragma unroll
              for (int j = 0; j < 8; ++j) *(uint32_t*)(dst + 8 * j) = 0u;
            }
          }
          asm volatile("cp.async.wait_group 0;\n" ::);
          __syncthreads();

          const int SSV = SS;
          for (int r = warp + lo; r < hi; r += NW) {
            const int nrr = sm->nrw[r];
            if (nrr <= TOPK) continue;
            const int nspr = min(nrr, c1) - c0;
            if (nspr <= 0) continue;
            int Sv = 0;
            for (int sp = 0; sp < nst; ++sp) {
              int b = c0 + ((sp * 2 + 1) * ntiles / (2 * nst)) * BNKEYS;
              int v = nrr - b;
              Sv += min(max(v, 0), BNKEYS);
            }
            if (Sv <= 0) continue;
            float g = (float)nspr / (float)Sv;
            float zsafe = (nsplit > 1 && ntiles <= 64) ? 3.2f : sample_z;
            float aa = zsafe * sqrtf(g);
            float sc = 0.5f * (aa + sqrtf(aa * aa + 4.0f * (float)TOPK));
            // Limit candidate traffic; deficient splits are verified and rerun.
            float ctgt = fminf(sc * sc, CTGT_CAP * (float)TOPK);
            int m = (int)(ctgt / g);
            m = max(1, min(m, Sv));
            unsigned pref = 0;
            const uint16_t* spv = sm->samp + r * SSTR;
#pragma unroll 1
            for (int b = 15; b >= 0; --b) {
              unsigned cv = pref | (1u << b);
              int lc = 0;
#pragma unroll
              for (int i = 0; i < SSV / 32; ++i)
                if ((unsigned)spv[i * 32 + lane] >= cv) ++lc;
              if (__reduce_add_sync(0xffffffffu, lc) >= m) pref = cv;
            }
            if (lane == 0) {
              sm->tau[r] = pref << 16;
              sm->tix[r] = 0xFFFFFFFFu;
            }
          }
          __syncthreads();

        } else {
          if (tid >= lo && tid < hi) {
            sm->tau[tid] = 0u;
            sm->tix[tid] = 0xFFFFFFFFu;
          }
          __syncthreads();
        }

        // ============ phase B (+ one corrective pass) =======================
        for (int pass = 0; pass < 2; ++pass) {
          if (pass == 1) {
            if (tid == 0) *sm->flag = 0u;
            __syncthreads();
            if (tid >= lo && tid < hi) {
              int nrr = sm->nrw[tid];
              int nspr = min(nrr, c1) - c0;
              int need = min(TOPK, nspr);
              if (nrr > TOPK && nspr > 0 && sm->cnt[tid] < need) atomicOr(sm->flag, 1u << tid);
            }
            __syncthreads();
            unsigned bad = *sm->flag;
            if (bad == 0u) break;
            if (tid >= lo && tid < hi) {
              if ((bad >> tid) & 1u) {
                sm->cnt[tid] = 0;
                sm->tau[tid] = 0u;
                sm->tix[tid] = 0xFFFFFFFFu;
              } else {
                sm->tau[tid] = 0xFFFFFFFFu;
                sm->tix[tid] = 0u;
              }
            }
            __syncthreads();
          }

          load_ktile<NT>(sm, 0, keys, st + c0, klimit, nkeys, tid);
          asm volatile("cp.async.commit_group;\n" ::);
          for (int t = 0; t < ntiles; ++t) {
            const int cur = t & 1;
            if (t + 1 < ntiles)
              load_ktile<NT>(sm, cur ^ 1, keys, st + c0 + (t + 1) * BNKEYS, klimit, nkeys, tid);
            asm volatile("cp.async.commit_group;\n" ::);
            asm volatile("cp.async.wait_group 1;\n" ::);
            __syncthreads();

            float acc[2][8][4];
            tile_mma<NA>(sm, cur, ra, lane, acc);
            {
              const unsigned taub = sm->tau[qloc];
              const unsigned taux = sm->tix[qloc];
              const int kb0 = c0 + t * BNKEYS + 2 * (lane & 3);
              const int leader = lane & ~3;
              int append_base = 0;
              if ((lane & 3) == 0 && prod) append_base = sm->cnt[qloc];
              append_base = __shfl_sync(0xffffffffu, append_base, leader);
              int appended = 0;
#pragma unroll
              for (int j = 0; j < 8; ++j) {
                float s0 = relu(acc[0][j][0]) + relu(acc[0][j][2]);
                float s1 = relu(acc[0][j][1]) + relu(acc[0][j][3]);
                if (NA == 2) {
                  s0 += relu(acc[1][j][0]) + relu(acc[1][j][2]);
                  s1 += relu(acc[1][j][1]) + relu(acc[1][j][3]);
                } else {
                  s0 += __shfl_xor_sync(0xffffffffu, s0, 16);
                  s1 += __shfl_xor_sync(0xffffffffu, s1, 16);
                }
                int kx = kb0 + 8 * j;
                appended =
                    append_pair_batched(obuf, lane, prod, append_base, appended, kx, nq,
                                        __float_as_uint(s0), __float_as_uint(s1), taub, taux);
              }
              if ((lane & 3) == 0 && prod) sm->cnt[qloc] = append_base + appended;
            }
            __syncthreads();

            // a tile adds at most BNKEYS candidates per row, so the overflow
            // test only has to run every CHK tiles
            if (((t & (CHK - 1)) == CHK - 1) || t + 1 == ntiles) {
              if (tid == 0) *sm->flag = 0u;
              __syncthreads();
              if (tid >= lo && tid < hi && sm->cnt[tid] > CAPC - BNKEYS * CHK &&
                  sm->tau[tid] != 0xFFFFFFFFu)
                atomicOr(sm->flag, 1u << tid);
              __syncthreads();
              unsigned f = *sm->flag;
              while (f) {
                int r = __ffs((int)f) - 1;
                f &= f - 1;
                cta_compact<NT>(sm, r, cand + ((long)(row0 + r) * nsplit + ch) * CAPC, tid,
                                TOPK + 128);
              }
            }
          }
          asm volatile("cp.async.wait_group 0;\n" ::);
          __syncthreads();
        }
      }
    }
    lo = hi;
  }

  if (tid < nr) cnts[(long)(row0 + tid) * nsplit + ch] = sm->cnt[tid];
}

// ---------------------------------------------------------------- kernel 2
__global__ __launch_bounds__(128, 4) void qsa_final(
    const int* __restrict__ row_starts, const int* __restrict__ row_ends,
    const int64_t* __restrict__ qpos, const uint64_t* __restrict__ cand,
    const int* __restrict__ cnts, int32_t* __restrict__ out, int rows, int nsplit) {
  __shared__ uint32_t sSel[4][TOPK];
  __shared__ int sH[4][256];
  __shared__ int sS[4][8];

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = blockIdx.x * 4 + warp;
  if (r >= rows) return;

  const int n = row_ends[r] - row_starts[r];
  const int kb = min(n, TOPK);
  const long pos = qpos[r];
  const int tstart = (int)((pos + 1) / 4 * 4);
  const int tcnt = (int)(pos + 1 - tstart);
  int32_t* o = out + (size_t)r * OWIDTH;
  const int nb = 4 * kb;

  if (n > TOPK) {
    int* hist = sH[warp];
    int* sc = sS[warp];
    uint64_t prefix = 0, pmask = 0;
    int need = TOPK, above = 0;
    for (int d = 7; d >= 0; --d) {
      const int sh = d * 8;
      for (int i = lane; i < 256; i += 32) hist[i] = 0;
      __syncwarp();
      for (int c = 0; c < nsplit; ++c) {
        long sl = (long)r * nsplit + c;
        int cc = cnts[sl];
        const uint64_t* a = cand + sl * CAPC;
        for (int i = lane; i < cc; i += 32) {
          uint64_t k = a[i];
          if ((k & pmask) == prefix) atomicAdd(&hist[(int)((k >> sh) & 255)], 1);
        }
      }
      __syncwarp();
      bin_scan256(hist, need, lane, sc);
      __syncwarp();
      int bb = sc[0], cum = sc[1], hb = sc[2];
      above += cum;
      need -= cum;
      prefix |= ((uint64_t)(unsigned)bb) << sh;
      pmask |= ((uint64_t)0xFFull) << sh;
      if (above + hb <= TOPK) break;
      __syncwarp();
    }
    if (lane == 0) sc[3] = 0;
    uint32_t* sel = sSel[warp];
    for (int i = lane; i < TOPK; i += 32) sel[i] = 0xffffffffu;
    __syncwarp();
    for (int c = 0; c < nsplit; ++c) {
      long sl = (long)r * nsplit + c;
      int cc = cnts[sl];
      const uint64_t* a = cand + sl * CAPC;
      for (int base = 0; base < cc; base += 32) {
        int i = base + lane;
        uint64_t k = (i < cc) ? a[i] : 0;
        bool keep = i < cc && k >= prefix;
        unsigned mask = __ballot_sync(0xffffffffu, keep);
        int p = 0;
        if (lane == 0) {
          p = sc[3];
          sc[3] = p + __popc(mask);
        }
        p = __shfl_sync(0xffffffffu, p, 0);
        p += __popc(mask & ((1u << lane) - 1u));
        if (keep && p < TOPK) sel[p] = ~(uint32_t)k;
      }
    }
    __syncwarp();
    if ((r & 3) == 0) {
      for (int i = lane; i < TOPK; i += 32) {
        int token = 4 * (int)sel[i];
        int4 v = make_int4(token, token + 1, token + 2, token + 3);
        reinterpret_cast<int4*>(o + 4 * i)[0] = v;
      }
    } else if ((r & 1) == 0) {
      for (int i = lane; i < TOPK; i += 32) {
        int token = 4 * (int)sel[i];
        reinterpret_cast<int2*>(o + 4 * i)[0] = make_int2(token, token + 1);
        reinterpret_cast<int2*>(o + 4 * i + 2)[0] = make_int2(token + 2, token + 3);
      }
    } else {
      for (int c = lane; c < 4 * TOPK; c += 32) {
        o[c] = 4 * (int)sel[c >> 2] + (c & 3);
      }
    }
    if (lane < 3) {
      o[4 * TOPK + lane] = lane < tcnt ? tstart + lane : -1;
    }
  } else {
    for (int c = lane; c < OWIDTH; c += 32) {
      int v;
      if (c < nb)
        v = c;
      else if (c < nb + tcnt)
        v = tstart + (c - nb);
      else
        v = -1;
      o[c] = v;
    }
  }
}

// ---------------------------------------------------------------- kernel 2b
// one CTA per row: used when the row count is too small to fill the GPU with
// the warp-per-row variant (few rows x many key splits).
template <int NT>
__global__ __launch_bounds__(NT, 1024 / NT) void qsa_final_cta(
    const int* __restrict__ row_starts, const int* __restrict__ row_ends,
    const int64_t* __restrict__ qpos, const uint64_t* __restrict__ cand,
    const int* __restrict__ cnts, int32_t* __restrict__ out, int rows, int nsplit) {
  __shared__ uint32_t sSel[TOPK];
  __shared__ int sH[256];
  __shared__ int sS[8];
  __shared__ int sW[8][8];
  __shared__ int sTotal;
  constexpr int NWAVE = (NT == 128) ? 8 : 4;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int r = blockIdx.x;
  if (r >= rows) return;

  const int n = row_ends[r] - row_starts[r];
  const int kb = min(n, TOPK);
  const long pos = qpos[r];
  const int tstart = (int)((pos + 1) / 4 * 4);
  const int tcnt = (int)(pos + 1 - tstart);
  int32_t* o = out + (size_t)r * OWIDTH;
  const int nb = 4 * kb;

  if (n <= TOPK) {
    for (int c = tid; c < OWIDTH; c += NT) {
      int v;
      if (c < nb)
        v = c;
      else if (c < nb + tcnt)
        v = tstart + (c - nb);
      else
        v = -1;
      o[c] = v;
    }
    return;
  }

  uint64_t prefix = 0, pmask = 0;
  int need = TOPK, above = 0;
  for (int d = 7; d >= 0; --d) {
    const int sh = d * 8;
    for (int i = tid; i < 256; i += NT) sH[i] = 0;
    __syncthreads();
    for (int c = 0; c < nsplit; ++c) {
      long sl = (long)r * nsplit + c;
      int cc = cnts[sl];
      const uint64_t* a = cand + sl * CAPC;
      for (int i = tid; i < cc; i += NT) {
        uint64_t k = a[i];
        if ((k & pmask) == prefix) atomicAdd(&sH[(int)((k >> sh) & 255)], 1);
      }
    }
    __syncthreads();
    if (tid < 32) bin_scan256(sH, need, tid, sS);
    __syncthreads();
    int bb = sS[0], cum = sS[1], hb = sS[2];
    above += cum;
    need -= cum;
    prefix |= ((uint64_t)(unsigned)bb) << sh;
    pmask |= ((uint64_t)0xFFull) << sh;
    if (above + hb <= TOPK) break;
    __syncthreads();
  }
  if (tid == 0) sTotal = 0;
  for (int i = tid; i < TOPK; i += NT) sSel[i] = 0xffffffffu;
  __syncthreads();
  for (int c = 0; c < nsplit; ++c) {
    long sl = (long)r * nsplit + c;
    int cc = cnts[sl];
    const uint64_t* a = cand + sl * CAPC;
    for (int base = 0; base < cc; base += NWAVE * NT) {
      uint64_t key[NWAVE];
      unsigned mask[NWAVE];
#pragma unroll
      for (int wv = 0; wv < NWAVE; ++wv) {
        int i = base + wv * NT + tid;
        key[wv] = (i < cc) ? a[i] : 0;
        bool keep = i < cc && key[wv] >= prefix;
        mask[wv] = __ballot_sync(0xffffffffu, keep);
        if (lane == 0) sW[wv][warp] = __popc(mask[wv]);
      }
      __syncthreads();
      if (tid == 0) {
        int p = sTotal;
#pragma unroll
        for (int wv = 0; wv < NWAVE; ++wv) {
#pragma unroll
          for (int w = 0; w < NT / 32; ++w) {
            int nn = sW[wv][w];
            sW[wv][w] = p;
            p += nn;
          }
        }
        sTotal = p;
      }
      __syncthreads();
#pragma unroll
      for (int wv = 0; wv < NWAVE; ++wv) {
        int p = sW[wv][warp] + __popc(mask[wv] & ((1u << lane) - 1u));
        if (((mask[wv] >> lane) & 1u) && p < TOPK) sSel[p] = ~(uint32_t)key[wv];
      }
      __syncthreads();
    }
  }
  if ((r & 3) == 0) {
    for (int i = tid; i < TOPK; i += NT) {
      int token = 4 * (int)sSel[i];
      reinterpret_cast<int4*>(o + 4 * i)[0] = make_int4(token, token + 1, token + 2, token + 3);
    }
  } else if ((r & 1) == 0) {
    for (int i = tid; i < TOPK; i += NT) {
      int token = 4 * (int)sSel[i];
      reinterpret_cast<int2*>(o + 4 * i)[0] = make_int2(token, token + 1);
      reinterpret_cast<int2*>(o + 4 * i + 2)[0] = make_int2(token + 2, token + 3);
    }
  } else {
    for (int c = tid; c < 4 * TOPK; c += NT) o[c] = 4 * (int)sSel[c >> 2] + (c & 3);
  }
  if (tid < 3) o[4 * TOPK + tid] = tid < tcnt ? tstart + tid : -1;
}

// ---------------------------------------------------------------- host
namespace {

struct LaunchPlan {
  int rowTiles;
  int nsplit;
  size_t candBytes;     // rows * nsplit candidate lists of CAPC uint64 keys
  size_t scratchBytes;  // candidate lists + one int32 count per list
};

// Split count and scratch size depend on tensor shapes and max_row_keys only.
LaunchPlan MakePlan(int64_t rows64, int64_t max_row_keys) {
  const int rows = static_cast<int>(rows64);
  const int rowTiles = (rows + BMROWS - 1) / BMROWS;
  const int mrk = static_cast<int>(max_row_keys);
  int nsplit = 1;
  if (mrk > TOPK) {
    const int low_target = rowTiles < 25 ? 192 : 224;
    int want = rowTiles < 64 ? (low_target / rowTiles) : ((256 + rowTiles - 1) / rowTiles);
    int bychunk = (mrk + 768 - 1) / 768;
    if (bychunk < 1) bychunk = 1;
    nsplit = want < bychunk ? want : bychunk;
    if (nsplit < 1) nsplit = 1;
    if (nsplit > 16) nsplit = 16;
  }
  LaunchPlan p{rowTiles, nsplit, 0, 0};
  if (mrk > TOPK) {
    const size_t slots = static_cast<size_t>(rows) * nsplit;
    p.candBytes = slots * static_cast<size_t>(CAPC) * 8;
    p.scratchBytes = p.candBytes + slots * 4;
  }
  return p;
}

std::mutex g_attr_mu;
std::unordered_set<int> g_attr_devices;

// Raises on a failed CUDA runtime call or kernel launch, so the Python entry
// point neither counts the call as dispatched nor returns the output.
void CheckCuda(cudaError_t status, const char* what) {
  TVM_FFI_ICHECK(status == cudaSuccess)
      << "qsa_prefill_topk_indexer: " << what << " failed: " << cudaGetErrorString(status);
}

}  // namespace

// Bytes of caller-provided scratch a call with these shapes needs (0 when no
// row can exceed the selection budget).
int64_t ScratchBytes(int64_t rows, int64_t max_row_keys) {
  if (rows <= 0) return 0;
  return static_cast<int64_t>(MakePlan(rows, max_row_keys).scratchBytes);
}

void Run(TensorView q, TensorView compressed_keys, TensorView row_starts, TensorView row_ends,
         TensorView query_positions, TensorView sequence_lengths_for_rows, int64_t max_row_keys,
         TensorView scratch, TensorView selected) {
  const int rows = static_cast<int>(q.shape()[0]);
  const int nkeys = static_cast<int>(compressed_keys.shape()[0]);
  if (rows <= 0) return;
  const int mrk = static_cast<int>(max_row_keys);
  const LaunchPlan plan = MakePlan(rows, max_row_keys);
  const int rowTiles = plan.rowTiles;
  const int nsplit = plan.nsplit;
  TVM_FFI_ICHECK(static_cast<size_t>(scratch.numel()) * 8 >= plan.scratchBytes)
      << "qsa_prefill_topk_indexer: scratch is smaller than ScratchBytes(rows, max_row_keys)";

  ffi::CUDADeviceGuard device_guard(selected.device().device_id);
  cudaStream_t stream =
      static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, selected.device().device_id));
  {
    // A device is recorded only after the opt-in succeeds, so a failed setup
    // is retried by the next call instead of being skipped.
    std::lock_guard<std::mutex> lock(g_attr_mu);
    const int device_id = selected.device().device_id;
    if (g_attr_devices.count(device_id) == 0) {
      CheckCuda(cudaFuncSetAttribute(qsa_score<128>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     SHBYTES),
                "cudaFuncSetAttribute(qsa_score<128>)");
      CheckCuda(cudaFuncSetAttribute(qsa_score<256>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     SHBYTES),
                "cudaFuncSetAttribute(qsa_score<256>)");
      g_attr_devices.insert(device_id);
    }
  }

  uint64_t* cand = static_cast<uint64_t*>(scratch.data_ptr());
  int* cnts = reinterpret_cast<int*>(static_cast<char*>(scratch.data_ptr()) + plan.candBytes);

  if (mrk > TOPK) {
    const bool conservative_z = (rows >= 16000 && mrk <= 12288) || (rows < 2000 && mrk > 40000);
    const float sample_z = conservative_z ? 4.8f : ((rows < 2400 && mrk > 40000) ? 4.0f : 3.5f);
    qsa_score<128><<<rowTiles * nsplit, 128, SHBYTES, stream>>>(
        (const __nv_bfloat16*)q.data_ptr(), (const __nv_bfloat16*)compressed_keys.data_ptr(),
        (const int*)row_starts.data_ptr(), (const int*)row_ends.data_ptr(), cand, cnts, rows, nkeys,
        rowTiles, nsplit, sample_z);
    // A rejected launch leaves the candidate counts unwritten: stop before the
    // final kernel reads them.
    CheckCuda(cudaGetLastError(), "qsa_score launch");
  }
  if ((rows < 800 || (rows < 900 && nsplit >= 8)) && mrk > TOPK)
    qsa_final_cta<256><<<rows, 256, 0, stream>>>((const int*)row_starts.data_ptr(),
                                                 (const int*)row_ends.data_ptr(),
                                                 (const int64_t*)query_positions.data_ptr(), cand,
                                                 cnts, (int32_t*)selected.data_ptr(), rows, nsplit);
  else if (rows < 4096 && mrk > TOPK)
    qsa_final_cta<128><<<rows, 128, 0, stream>>>((const int*)row_starts.data_ptr(),
                                                 (const int*)row_ends.data_ptr(),
                                                 (const int64_t*)query_positions.data_ptr(), cand,
                                                 cnts, (int32_t*)selected.data_ptr(), rows, nsplit);
  else
    qsa_final<<<(rows + 3) / 4, 128, 0, stream>>>(
        (const int*)row_starts.data_ptr(), (const int*)row_ends.data_ptr(),
        (const int64_t*)query_positions.data_ptr(), cand, cnts, (int32_t*)selected.data_ptr(), rows,
        nsplit);
  CheckCuda(cudaGetLastError(), "final selection launch");
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(run, Run);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(scratch_bytes, ScratchBytes);
