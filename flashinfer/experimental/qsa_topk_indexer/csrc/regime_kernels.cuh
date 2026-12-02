// Copyright (c) 2026 by FlashInfer team.
// SPDX-License-Identifier: Apache-2.0
// Regime kernels composed by the QSA indexer dispatcher (qsa_topk_indexer.cu).
//
// Each implementation header is included inside its own namespace.  The
// headers define their tuning macros at file scope, so every block below
// undefines them again before the next include.
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "tvm_ffi_utils.h"

namespace ffi = tvm::ffi;

namespace cross_best_impl {
#define DEVICE_ONLY
#include "kernel_cross_best34.cuh"
#undef DEVICE_ONLY
}  // namespace cross_best_impl

#undef CR
#undef BLOCK_TOPK
#undef PWIDTH
#undef CPAGE
#undef IDX_D
#undef SLOW_CNT
#undef FK_THR
#undef RW
#undef MMA
#undef SROW
#undef NTILE
#undef GMAX
#undef NTHR
#undef NWARP

namespace mid_impl {
#include "kernel_mid_acdd.cuh"
}  // namespace mid_impl

namespace split_impl {
#define DEVICE_ONLY
#include "fused_fp8_pack_split_impl.cuh"
#include "fused_fp8_pack_w7fast_impl.cuh"
#undef DEVICE_ONLY
}  // namespace split_impl

#undef CR
#undef KTOP
#undef PWIDTH
#undef ROW_V4
#undef CPAGE
#undef IDXH
#undef IDXD
#undef FASTPOS
#undef NTS
#undef NTK
#undef TM
#undef TN
#undef QPAD
#undef SCSTR
#undef VCAP

// int4 vectors per packed row (2052 / 4).
constexpr int kPackV4 = 513;
