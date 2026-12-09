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
#pragma once
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <math_constants.h>
#pragma push_macro("CAKE_INF")
#undef CAKE_INF
#pragma push_macro("LAUNCH_MIN_BLOCKS")
#undef LAUNCH_MIN_BLOCKS
#pragma push_macro("SMEM_MISC_OFF")
#undef SMEM_MISC_OFF
#pragma push_macro("SMEM_MISC_STAGE_BYTES")
#undef SMEM_MISC_STAGE_BYTES
#pragma push_macro("SMEM_MISC_STRIDE")
#undef SMEM_MISC_STRIDE
#pragma push_macro("SMEM_OM_OFF")
#undef SMEM_OM_OFF
#pragma push_macro("SMEM_OM_STAGE_BYTES")
#undef SMEM_OM_STAGE_BYTES
#pragma push_macro("SMEM_OM_STRIDE")
#undef SMEM_OM_STRIDE
#pragma push_macro("SMEM_TAB_OFF")
#undef SMEM_TAB_OFF
#pragma push_macro("SMEM_TAB_STAGE_BYTES")
#undef SMEM_TAB_STAGE_BYTES
#pragma push_macro("SMEM_TAB_STRIDE")
#undef SMEM_TAB_STRIDE
#pragma push_macro("SMEM_TOTAL")
#undef SMEM_TOTAL
#pragma push_macro("SMEM_U_MASK_OFF")
#undef SMEM_U_MASK_OFF
#pragma push_macro("SMEM_U_MASK_STAGE_BYTES")
#undef SMEM_U_MASK_STAGE_BYTES
#pragma push_macro("SMEM_U_MASK_STRIDE")
#undef SMEM_U_MASK_STRIDE
#pragma push_macro("THREADS")
#undef THREADS
namespace cake_prefill_sdsa_union { namespace device {
#include "sdsa_union.cuh"
} }
#pragma pop_macro("THREADS")
#pragma pop_macro("SMEM_U_MASK_STRIDE")
#pragma pop_macro("SMEM_U_MASK_STAGE_BYTES")
#pragma pop_macro("SMEM_U_MASK_OFF")
#pragma pop_macro("SMEM_TOTAL")
#pragma pop_macro("SMEM_TAB_STRIDE")
#pragma pop_macro("SMEM_TAB_STAGE_BYTES")
#pragma pop_macro("SMEM_TAB_OFF")
#pragma pop_macro("SMEM_OM_STRIDE")
#pragma pop_macro("SMEM_OM_STAGE_BYTES")
#pragma pop_macro("SMEM_OM_OFF")
#pragma pop_macro("SMEM_MISC_STRIDE")
#pragma pop_macro("SMEM_MISC_STAGE_BYTES")
#pragma pop_macro("SMEM_MISC_OFF")
#pragma pop_macro("LAUNCH_MIN_BLOCKS")
#pragma pop_macro("CAKE_INF")
