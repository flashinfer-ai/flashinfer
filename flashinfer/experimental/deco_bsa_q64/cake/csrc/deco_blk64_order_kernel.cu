// SPDX-License-Identifier: Apache-2.0
typedef signed char        int8_t;
typedef unsigned char      uint8_t;
typedef unsigned short     uint16_t;
typedef unsigned int       uint32_t;
#if defined(__CUDACC_RTC__) || defined(_MSC_VER)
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

#include <math_constants.h>

extern "C" {

__global__ __launch_bounds__(128) void
kernel_deco_blk64_order(int* __restrict__ counts, int* __restrict__ order, int units, int bucket_shift)
{
    const int tid = threadIdx.x;
    const int warp = make_warp_uniform(tid / 32);
    const int lane = tid % 32;

    extern __shared__ __align__(1024) char smem_raw[];
    int smem;
    smem = (int)(unsigned long long)__cvta_generic_to_shared(smem_raw);

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;

    const int cta_rank = 0;

    // Prologue
    int* hist = reinterpret_cast<int*>(smem_raw + 0);
    const int hist_addr = smem + 0;

    // === Task calls (declaration order) ===
    int tid_1 = tid;
    if (tid_1 < 32) {
        hist[tid_1] = 0;
    }
    __syncthreads();
    #pragma unroll 1
    for (int slot = tid_1; slot < units; slot += 128) {
        int count = counts[slot];
        int bucket = 31 - (count >> bucket_shift);
        uint32_t _atomic_fetch_add_0;
        asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_atomic_fetch_add_0) : "r"(static_cast<uint32_t>((hist_addr + 4 * (bucket)))), "r"(static_cast<uint32_t>(1)) : "memory");
        int ticket = _atomic_fetch_add_0;
    }
    __syncthreads();
    if (tid_1 < 32) {
        int own = hist[tid_1];
        int _warp_scan_sum_1 = own;
        {
            uint32_t _warp_scan_sum_1_scan = (uint32_t)_warp_scan_sum_1;
            { uint32_t peer = __shfl_up_sync(0xFFFFFFFF, _warp_scan_sum_1_scan, 1, 32); if (lane >= 1) { _warp_scan_sum_1_scan += peer; } }
            { uint32_t peer = __shfl_up_sync(0xFFFFFFFF, _warp_scan_sum_1_scan, 2, 32); if (lane >= 2) { _warp_scan_sum_1_scan += peer; } }
            { uint32_t peer = __shfl_up_sync(0xFFFFFFFF, _warp_scan_sum_1_scan, 4, 32); if (lane >= 4) { _warp_scan_sum_1_scan += peer; } }
            { uint32_t peer = __shfl_up_sync(0xFFFFFFFF, _warp_scan_sum_1_scan, 8, 32); if (lane >= 8) { _warp_scan_sum_1_scan += peer; } }
            { uint32_t peer = __shfl_up_sync(0xFFFFFFFF, _warp_scan_sum_1_scan, 16, 32); if (lane >= 16) { _warp_scan_sum_1_scan += peer; } }
            _warp_scan_sum_1_scan -= (uint32_t)_warp_scan_sum_1;
            _warp_scan_sum_1 = (int)_warp_scan_sum_1_scan;
        }
        hist[tid_1] = _warp_scan_sum_1;
    }
    __syncthreads();
    #pragma unroll 1
    for (int slot_1 = tid_1; slot_1 < units; slot_1 += 128) {
        int count_1 = counts[slot_1];
        int bucket_1 = 31 - (count_1 >> bucket_shift);
        uint32_t _atomic_fetch_add_2;
        asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_atomic_fetch_add_2) : "r"(static_cast<uint32_t>((hist_addr + 4 * (bucket_1)))), "r"(static_cast<uint32_t>(1)) : "memory");
        int position = _atomic_fetch_add_2;
        order[position] = slot_1;
    }
}

} // extern "C"
