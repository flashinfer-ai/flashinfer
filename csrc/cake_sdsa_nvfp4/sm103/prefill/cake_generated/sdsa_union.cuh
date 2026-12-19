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
typedef signed char        int8_t;
typedef unsigned char      uint8_t;
typedef unsigned short     uint16_t;
typedef unsigned int       uint32_t;
#if defined(__CUDACC_RTC__)
typedef unsigned long long uint64_t;
#else
typedef unsigned long      uint64_t;
#endif
static_assert(sizeof(uint64_t) == 8, "Cake requires an LP64 CUDA host ABI");
typedef signed int         int32_t;
typedef short int          int16_t;
struct __align__(64) CakeTensorMap64 { uint64_t opaque[16]; };
static_assert(sizeof(CakeTensorMap64) == 128, "64-aligned tensor-map ABI size");
static_assert(alignof(CakeTensorMap64) == 64, "64-aligned tensor-map ABI alignment");

#if defined(__CUDACC_RTC__)
typedef struct __align__(128) { uint64_t opaque[16]; } CUtensorMap;
#else
#include <cuda.h>
#endif

static_assert(sizeof(CUtensorMap) == 128, "CUtensorMap CUDA ABI must be 128 bytes");
#include <cuda_bf16.h>
#include <cuda_fp8.h>

__device__ __forceinline__ int make_warp_uniform(int x) {
    int result;
    asm volatile("shfl.sync.idx.b32 %0, %1, 0, 0x1F, 0xFFFFFFFF;"
                 : "=r"(result) : "r"(x));
    return result;
}

#define CAKE_INF CUDART_INF_F
#define SMEM_TAB_OFF 0
#define SMEM_TAB_STAGE_BYTES 32768
#define SMEM_TAB_STRIDE 32768
#define SMEM_OM_OFF 32768
#define SMEM_OM_STAGE_BYTES 32768
#define SMEM_OM_STRIDE 32768
#define SMEM_U_MASK_OFF 65536
#define SMEM_U_MASK_STAGE_BYTES 8192
#define SMEM_U_MASK_STRIDE 8192
#define SMEM_MISC_OFF 73728
#define SMEM_MISC_STAGE_BYTES 256
#define SMEM_MISC_STRIDE 256
#define SMEM_TOTAL 73984
#define THREADS 512
#define LAUNCH_MIN_BLOCKS 2

#include <math_constants.h>

extern "C" {

__global__ __launch_bounds__(512, LAUNCH_MIN_BLOCKS) void
kernel_kf_prefill_cake_sdsa_union(int* __restrict__ positions, int* __restrict__ block_table, __nv_bfloat16* __restrict__ out, int rows, int table_width, int groups_per_request)
{
    const int tid = threadIdx.x;
    const int warp = make_warp_uniform(tid / 32);
    const int lane = tid % 32;

    extern __shared__ __align__(1024) char smem_raw[];
    int smem;
#if __CUDA_ARCH__ == 1000
    asm volatile("{ .reg .u64 smem_ptr; cvta.to.shared.u64 smem_ptr, %1; cvt.u32.u64 %0, smem_ptr; }" : "=r"(smem) : "l"(smem_raw));
    smem = make_warp_uniform(smem);
#else
    smem = (int)(unsigned long long)__cvta_generic_to_shared(smem_raw);
#endif

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;

    const int cta_rank = 0;

    // Kernel setup ops
    unsigned int* tab = reinterpret_cast<unsigned int*>(smem_raw + 0);
    const int tab_addr = smem + 0;
    unsigned int* om = reinterpret_cast<unsigned int*>(smem_raw + 32768);
    const int om_addr = smem + 32768;
    uint8_t* u_mask = reinterpret_cast<uint8_t*>(smem_raw + 65536);
    const int u_mask_addr = smem + 65536;
    int* misc = reinterpret_cast<int*>(smem_raw + 73728);
    const int misc_addr = smem + 73728;
    int group = blockIdx.x;
    int req = group / groups_per_request;
    int g_in = group - req * groups_per_request;
    int row0 = req * rows + g_in * 4;
    int nvalid = rows - g_in * 4;
    if (nvalid > 4) {
        nvalid = 4;
    }
    int* scr = reinterpret_cast<int*>(out) + ((long long)row0 * 4096);

    // === Task calls (declaration order) ===
    int c = tid;
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(tab_addr + (unsigned int)((c + 512 * i) * 16)), "r"(0), "r"(0), "r"(0), "r"(0) : "memory");
    }
    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(u_mask_addr + (unsigned int)(c * 16)), "r"(0), "r"(0), "r"(0), "r"(0) : "memory");
    int keys[16];
    #pragma unroll
    for (int i_1 = 0; i_1 < 16; i_1++) {
        int e = c + 512 * i_1;
        int er = ((e >> 11 < nvalid) ? e >> 11 : nvalid - 1);
        keys[i_1] = positions[(long long)(row0 + er) * 2048 + (long long)(e & 2047)];
    }
    #pragma unroll
    for (int i_2 = 0; i_2 < 16; i_2++) {
        if (c + 512 * i_2 >> 11 >= nvalid) {
            keys[i_2] = -1;
        }
    }
    asm volatile("barrier.sync 1, 512;" ::: "memory");
    int state[16];
    #pragma unroll
    for (int i_3 = 0; i_3 < 16; i_3++) {
        state[i_3] = ((keys[i_3] >= 0) ? -1 : -2);
    }
    #pragma unroll
    for (int i_0 = 0; i_0 < 16; i_0++) {
        if (state[i_0] == -1) {
            unsigned int h_0 = (unsigned int)keys[i_0] * 2654435761u >> 19;
            if (om[h_0] == 0) {
                atomicMax(&tab[(int)h_0], (unsigned int)(keys[i_0] + 1));
                state[i_0] = -3;
            }
        }
    }
    asm volatile("barrier.sync 1, 512;" ::: "memory");
    #pragma unroll
    for (int i_1_1 = 0; i_1_1 < 16; i_1_1++) {
        unsigned int h2_0 = (unsigned int)keys[i_1_1] * 2654435761u >> 19;
        bool bidp_0 = state[i_1_1] == -3;
        bool won_0 = bidp_0 && tab[h2_0] == (unsigned int)(keys[i_1_1] + 1);
        unsigned int row_bit_0 = 1 << (unsigned int)((c + 512 * i_1_1 >> 11) * 8);
        unsigned int old_0 = 0;
        asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.u32 p, %3, 0;\n\t@p atom.shared.add.u32 %0, [%1], %2;\n}"
            : "+r"(old_0) : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(om + (int)h2_0))), "r"(static_cast<unsigned int>(row_bit_0)), "r"(static_cast<uint32_t>(won_0)) : "memory");
        if (bidp_0) {
            state[i_1_1] = ((won_0) ? ((old_0 == 0) ? (int)h2_0 : -2) : -1);
        }
    }
    asm volatile("barrier.sync 1, 512;" ::: "memory");
    #pragma unroll
    for (int i_2_1 = 0; i_2_1 < 16; i_2_1++) {
        if (state[i_2_1] == -1) {
            unsigned int h_1 = (unsigned int)keys[i_2_1] * 2246822507u >> 19;
            if (om[h_1] == 0) {
                atomicMax(&tab[(int)h_1], (unsigned int)(keys[i_2_1] + 1));
                state[i_2_1] = -3;
            }
        }
    }
    asm volatile("barrier.sync 1, 512;" ::: "memory");
    #pragma unroll
    for (int i_3_1 = 0; i_3_1 < 16; i_3_1++) {
        unsigned int h2_1 = (unsigned int)keys[i_3_1] * 2246822507u >> 19;
        bool bidp_1 = state[i_3_1] == -3;
        bool won_1 = bidp_1 && tab[h2_1] == (unsigned int)(keys[i_3_1] + 1);
        unsigned int row_bit_1 = 1 << (unsigned int)((c + 512 * i_3_1 >> 11) * 8);
        unsigned int old_1 = 0;
        asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.u32 p, %3, 0;\n\t@p atom.shared.add.u32 %0, [%1], %2;\n}"
            : "+r"(old_1) : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(om + (int)h2_1))), "r"(static_cast<unsigned int>(row_bit_1)), "r"(static_cast<uint32_t>(won_1)) : "memory");
        if (bidp_1) {
            state[i_3_1] = ((won_1) ? ((old_1 == 0) ? (int)h2_1 : -2) : -1);
        }
    }
    asm volatile("barrier.sync 1, 512;" ::: "memory");
    #pragma unroll
    for (int i_4 = 0; i_4 < 16; i_4++) {
        if (state[i_4] == -1) {
            unsigned int h_2 = (unsigned int)keys[i_4] * 3266489909u >> 19;
            if (om[h_2] == 0) {
                atomicMax(&tab[(int)h_2], (unsigned int)(keys[i_4] + 1));
                state[i_4] = -3;
            }
        }
    }
    asm volatile("barrier.sync 1, 512;" ::: "memory");
    #pragma unroll
    for (int i_5 = 0; i_5 < 16; i_5++) {
        unsigned int h2_2 = (unsigned int)keys[i_5] * 3266489909u >> 19;
        bool bidp_2 = state[i_5] == -3;
        bool won_2 = bidp_2 && tab[h2_2] == (unsigned int)(keys[i_5] + 1);
        unsigned int row_bit_2 = 1 << (unsigned int)((c + 512 * i_5 >> 11) * 8);
        unsigned int old_2 = 0;
        asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.u32 p, %3, 0;\n\t@p atom.shared.add.u32 %0, [%1], %2;\n}"
            : "+r"(old_2) : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(om + (int)h2_2))), "r"(static_cast<unsigned int>(row_bit_2)), "r"(static_cast<uint32_t>(won_2)) : "memory");
        if (bidp_2) {
            state[i_5] = ((won_2) ? ((old_2 == 0) ? (int)h2_2 : -2) : -1);
        }
    }
    asm volatile("barrier.sync 1, 512;" ::: "memory");
    int cn0 = 0;
    int cn1 = 0;
    int cn2 = 0;
    int cn3 = 0;
    int cn4 = 0;
    #pragma unroll
    for (int i_6 = 0; i_6 < 16; i_6++) {
        unsigned int msk = 0;
        if (state[i_6] == -1) {
            msk = 1 << (unsigned int)(c + 512 * i_6 >> 11);
        } else if (state[i_6] >= 0) {
            unsigned int ob = om[state[i_6]];
            msk = ob & 1 | ob >> 7 & 2 | ob >> 14 & 4 | ob >> 21 & 8;
        }
        if (msk != 0) {
            if ((msk & msk - 1) != 0) {
                cn0 = cn0 + 1;
            } else if (msk == 1) {
                cn1 = cn1 + 1;
            } else {
                if (msk == 2) {
                    cn2 = cn2 + 1;
                } else if (msk == 4) {
                    cn3 = cn3 + 1;
                } else {
                    cn4 = cn4 + 1;
                }
            }
        }
        state[i_6] = (int)msk;
    }
    int incl = cn0 | cn1 << 16;
    int up_0 = __shfl_up_sync(0xFFFFFFFF, incl, 1, 32);
    if (lane >= 1) {
        incl = incl + up_0;
    }
    int up_1 = __shfl_up_sync(0xFFFFFFFF, incl, 2, 32);
    if (lane >= 2) {
        incl = incl + up_1;
    }
    int up_2 = __shfl_up_sync(0xFFFFFFFF, incl, 4, 32);
    if (lane >= 4) {
        incl = incl + up_2;
    }
    int up_3 = __shfl_up_sync(0xFFFFFFFF, incl, 8, 32);
    if (lane >= 8) {
        incl = incl + up_3;
    }
    int up_4 = __shfl_up_sync(0xFFFFFFFF, incl, 16, 32);
    if (lane >= 16) {
        incl = incl + up_4;
    }
    if (lane == 31) {
        misc[8 + (c >> 5)] = incl;
    }
    asm volatile("barrier.sync 1, 512;" ::: "memory");
    int before = 0;
    int total = 0;
    #pragma unroll
    for (int q = 0; q < 16; q++) {
        int wsum = misc[8 + q];
        if (q < c >> 5) {
            before = before + wsum;
        }
        total = total + wsum;
    }
    asm volatile("barrier.sync 1, 512;" ::: "memory");
    int incl_0 = cn2 | cn3 << 16;
    int up_5 = __shfl_up_sync(0xFFFFFFFF, incl_0, 1, 32);
    if (lane >= 1) {
        incl_0 = incl_0 + up_5;
    }
    int up_6 = __shfl_up_sync(0xFFFFFFFF, incl_0, 2, 32);
    if (lane >= 2) {
        incl_0 = incl_0 + up_6;
    }
    int up_7 = __shfl_up_sync(0xFFFFFFFF, incl_0, 4, 32);
    if (lane >= 4) {
        incl_0 = incl_0 + up_7;
    }
    int up_8 = __shfl_up_sync(0xFFFFFFFF, incl_0, 8, 32);
    if (lane >= 8) {
        incl_0 = incl_0 + up_8;
    }
    int up_9 = __shfl_up_sync(0xFFFFFFFF, incl_0, 16, 32);
    if (lane >= 16) {
        incl_0 = incl_0 + up_9;
    }
    if (lane == 31) {
        misc[8 + (c >> 5)] = incl_0;
    }
    asm volatile("barrier.sync 1, 512;" ::: "memory");
    int before_0 = 0;
    int total_0 = 0;
    #pragma unroll
    for (int q_1 = 0; q_1 < 16; q_1++) {
        int wsum_1 = misc[8 + q_1];
        if (q_1 < c >> 5) {
            before_0 = before_0 + wsum_1;
        }
        total_0 = total_0 + wsum_1;
    }
    asm volatile("barrier.sync 1, 512;" ::: "memory");
    int incl_1 = cn4;
    int up_10 = __shfl_up_sync(0xFFFFFFFF, incl_1, 1, 32);
    if (lane >= 1) {
        incl_1 = incl_1 + up_10;
    }
    int up_11 = __shfl_up_sync(0xFFFFFFFF, incl_1, 2, 32);
    if (lane >= 2) {
        incl_1 = incl_1 + up_11;
    }
    int up_12 = __shfl_up_sync(0xFFFFFFFF, incl_1, 4, 32);
    if (lane >= 4) {
        incl_1 = incl_1 + up_12;
    }
    int up_13 = __shfl_up_sync(0xFFFFFFFF, incl_1, 8, 32);
    if (lane >= 8) {
        incl_1 = incl_1 + up_13;
    }
    int up_14 = __shfl_up_sync(0xFFFFFFFF, incl_1, 16, 32);
    if (lane >= 16) {
        incl_1 = incl_1 + up_14;
    }
    if (lane == 31) {
        misc[8 + (c >> 5)] = incl_1;
    }
    asm volatile("barrier.sync 1, 512;" ::: "memory");
    int before_1 = 0;
    int total_1 = 0;
    #pragma unroll
    for (int q_2 = 0; q_2 < 16; q_2++) {
        int wsum_2 = misc[8 + q_2];
        if (q_2 < c >> 5) {
            before_1 = before_1 + wsum_2;
        }
        total_1 = total_1 + wsum_2;
    }
    asm volatile("barrier.sync 1, 512;" ::: "memory");
    int pa = before + incl - (cn0 | cn1 << 16);
    int ta = total;
    int pb = before_0 + incl_0 - (cn2 | cn3 << 16);
    int tb = total_0;
    int pc = before_1 + incl_1 - cn4;
    int tc = total_1;
    int t0 = ta & 65535;
    int t1 = ta >> 16;
    int t2 = tb & 65535;
    int t3 = tb >> 16;
    int n_union = t0 + t1 + t2 + t3 + tc;
    int o0 = pa & 65535;
    int l1 = pa >> 16;
    int l2 = pb & 65535;
    int l3 = pb >> 16;
    int l4 = pc;
    int base_i = t0 + 127 & -128;
    int maxr = t1;
    if (t2 > maxr) {
        maxr = t2;
    }
    if (t3 > maxr) {
        maxr = t3;
    }
    if (tc > maxr) {
        maxr = tc;
    }
    int inter_len = base_i + (maxr + 31 >> 5) * 128;
    bool use_inter = inter_len <= nvalid * 2048 && inter_len + 127 >> 7 <= (n_union + 127 >> 7) + 1;
    int ulen = ((use_inter) ? inter_len : n_union);
    #pragma unroll
    for (int i_7 = 0; i_7 < 16; i_7++) {
        unsigned int m8 = (unsigned int)state[i_7];
        if (m8 != 0) {
            int dpos = 0;
            if ((m8 & m8 - 1) != 0) {
                dpos = o0;
                o0 = o0 + 1;
            } else {
                int rr = 0;
                int nn = 0;
                if (m8 == 1) {
                    nn = l1;
                    l1 = l1 + 1;
                } else if (m8 == 2) {
                    rr = 1;
                    nn = l2;
                    l2 = l2 + 1;
                } else {
                    if (m8 == 4) {
                        rr = 2;
                        nn = l3;
                        l3 = l3 + 1;
                    } else {
                        rr = 3;
                        nn = l4;
                        l4 = l4 + 1;
                    }
                }
                int cbase = t0 + ((rr > 0) ? t1 : 0) + ((rr > 1) ? t2 : 0) + ((rr > 2) ? t3 : 0);
                dpos = ((use_inter) ? base_i + (nn >> 5) * 128 + rr * 32 + (nn & 31) : cbase + nn);
            }
            tab[dpos] = (unsigned int)keys[i_7];
            u_mask[dpos] = (uint8_t)m8;
            // Any live key of this request (benign race: every writer stores a valid one).
            misc[0] = keys[i_7];
        }
    }
    int ntiles = ulen + 127 >> 7;
    asm volatile("barrier.sync 1, 512;" ::: "memory");
    int* page_row = block_table + ((long long)req * (long long)table_width);
    // Padding entries load a live key of the request (masked), never cache slot 0, whose
    // contents the caller need not initialize: a NaN V scale there would give 0 x NaN = NaN.
    int pad_kp = ((ulen > 0) ? misc[0] : 0);
    #pragma unroll
    for (int i_8 = 0; i_8 < 16; i_8++) {
        int ui = c + 512 * i_8;
        bool live = ui < ulen && u_mask[ui] != 0;
        int kp = ((live) ? (int)tab[ui] : pad_kp);
        int pg = page_row[kp >> 6];
        if (ui < ntiles * 128) {
            scr[ui] = pg * 64 + (kp & 63);
        }
    }
    if (c < ntiles * 4) {
        unsigned int mb[8];
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&mb[0])), "=r"(*reinterpret_cast<uint32_t*>(&mb[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&mb[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&mb[(0) + 3]))
            : "r"(u_mask_addr + (unsigned int)(c * 32)));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&mb[4])), "=r"(*reinterpret_cast<uint32_t*>(&mb[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&mb[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&mb[(4) + 3]))
            : "r"(u_mask_addr + (unsigned int)(c * 32 + 16)));
        #pragma unroll
        for (int r = 0; r < 4; r++) {
            unsigned int word = 0;
            #pragma unroll
            for (int k = 0; k < 32; k++) {
                word = word | (mb[k >> 2] >> (unsigned int)((k & 3) * 8 + r) & 1) << (unsigned int)k;
            }
            scr[nvalid * 2048 + (c >> 2) * 16 + r * 4 + (c & 3)] = (int)word;
        }
    }
    if (c == 0) {
        scr[nvalid * 2304] = ntiles;
    }
}

} // extern "C"

