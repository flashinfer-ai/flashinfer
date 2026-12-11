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
#pragma push_macro("SMEM_K_S_OFF")
#undef SMEM_K_S_OFF
#pragma push_macro("SMEM_K_S_STAGE_BYTES")
#undef SMEM_K_S_STAGE_BYTES
#pragma push_macro("SMEM_K_S_STRIDE")
#undef SMEM_K_S_STRIDE
#pragma push_macro("SMEM_LUT_OFF")
#undef SMEM_LUT_OFF
#pragma push_macro("SMEM_LUT_STAGE_BYTES")
#undef SMEM_LUT_STAGE_BYTES
#pragma push_macro("SMEM_LUT_STRIDE")
#undef SMEM_LUT_STRIDE
#pragma push_macro("SMEM_MISC_OFF")
#undef SMEM_MISC_OFF
#pragma push_macro("SMEM_MISC_STAGE_BYTES")
#undef SMEM_MISC_STAGE_BYTES
#pragma push_macro("SMEM_MISC_STRIDE")
#undef SMEM_MISC_STRIDE
#pragma push_macro("SMEM_Q_S_OFF")
#undef SMEM_Q_S_OFF
#pragma push_macro("SMEM_Q_S_STAGE_BYTES")
#undef SMEM_Q_S_STAGE_BYTES
#pragma push_macro("SMEM_Q_S_STRIDE")
#undef SMEM_Q_S_STRIDE
#pragma push_macro("SMEM_SLOTS_OFF")
#undef SMEM_SLOTS_OFF
#pragma push_macro("SMEM_SLOTS_STAGE_BYTES")
#undef SMEM_SLOTS_STAGE_BYTES
#pragma push_macro("SMEM_SLOTS_STRIDE")
#undef SMEM_SLOTS_STRIDE
#pragma push_macro("SMEM_TMASK_OFF")
#undef SMEM_TMASK_OFF
#pragma push_macro("SMEM_TMASK_STAGE_BYTES")
#undef SMEM_TMASK_STAGE_BYTES
#pragma push_macro("SMEM_TMASK_STRIDE")
#undef SMEM_TMASK_STRIDE
#pragma push_macro("SMEM_TOTAL")
#undef SMEM_TOTAL
#pragma push_macro("SMEM_V_S_OFF")
#undef SMEM_V_S_OFF
#pragma push_macro("SMEM_V_S_STAGE_BYTES")
#undef SMEM_V_S_STAGE_BYTES
#pragma push_macro("SMEM_V_S_STRIDE")
#undef SMEM_V_S_STRIDE
#pragma push_macro("THREADS")
#undef THREADS
#pragma push_macro("TMEM_NCOLS")
#undef TMEM_NCOLS
#pragma push_macro("TMEM_O_OFFSET")
#undef TMEM_O_OFFSET
#pragma push_macro("TMEM_P0_OFFSET")
#undef TMEM_P0_OFFSET
#pragma push_macro("TMEM_P1_OFFSET")
#undef TMEM_P1_OFFSET
#pragma push_macro("TMEM_S_OFFSET")
#undef TMEM_S_OFFSET
#pragma push_macro("k_empty_addr")
#undef k_empty_addr
#pragma push_macro("k_full_addr")
#undef k_full_addr
#pragma push_macro("p_full_addr")
#undef p_full_addr
#pragma push_macro("q_full_addr")
#undef q_full_addr
#pragma push_macro("s_full_addr")
#undef s_full_addr
#pragma push_macro("union_full_addr")
#undef union_full_addr
#pragma push_macro("v_empty_addr")
#undef v_empty_addr
#pragma push_macro("v_full_addr")
#undef v_full_addr
namespace cake_prefill_sdsa { namespace device {
#include "sdsa.cuh"
} }
#pragma pop_macro("v_full_addr")
#pragma pop_macro("v_empty_addr")
#pragma pop_macro("union_full_addr")
#pragma pop_macro("s_full_addr")
#pragma pop_macro("q_full_addr")
#pragma pop_macro("p_full_addr")
#pragma pop_macro("k_full_addr")
#pragma pop_macro("k_empty_addr")
#pragma pop_macro("TMEM_S_OFFSET")
#pragma pop_macro("TMEM_P1_OFFSET")
#pragma pop_macro("TMEM_P0_OFFSET")
#pragma pop_macro("TMEM_O_OFFSET")
#pragma pop_macro("TMEM_NCOLS")
#pragma pop_macro("THREADS")
#pragma pop_macro("SMEM_V_S_STRIDE")
#pragma pop_macro("SMEM_V_S_STAGE_BYTES")
#pragma pop_macro("SMEM_V_S_OFF")
#pragma pop_macro("SMEM_TOTAL")
#pragma pop_macro("SMEM_TMASK_STRIDE")
#pragma pop_macro("SMEM_TMASK_STAGE_BYTES")
#pragma pop_macro("SMEM_TMASK_OFF")
#pragma pop_macro("SMEM_SLOTS_STRIDE")
#pragma pop_macro("SMEM_SLOTS_STAGE_BYTES")
#pragma pop_macro("SMEM_SLOTS_OFF")
#pragma pop_macro("SMEM_Q_S_STRIDE")
#pragma pop_macro("SMEM_Q_S_STAGE_BYTES")
#pragma pop_macro("SMEM_Q_S_OFF")
#pragma pop_macro("SMEM_MISC_STRIDE")
#pragma pop_macro("SMEM_MISC_STAGE_BYTES")
#pragma pop_macro("SMEM_MISC_OFF")
#pragma pop_macro("SMEM_LUT_STRIDE")
#pragma pop_macro("SMEM_LUT_STAGE_BYTES")
#pragma pop_macro("SMEM_LUT_OFF")
#pragma pop_macro("SMEM_K_S_STRIDE")
#pragma pop_macro("SMEM_K_S_STAGE_BYTES")
#pragma pop_macro("SMEM_K_S_OFF")
#pragma pop_macro("LAUNCH_MIN_BLOCKS")
#pragma pop_macro("CAKE_INF")
