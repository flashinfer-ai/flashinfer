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
#pragma push_macro("SMEM_BC_OFF")
#undef SMEM_BC_OFF
#pragma push_macro("SMEM_BC_STAGE_BYTES")
#undef SMEM_BC_STAGE_BYTES
#pragma push_macro("SMEM_BC_STRIDE")
#undef SMEM_BC_STRIDE
#pragma push_macro("SMEM_FLAGS_OFF")
#undef SMEM_FLAGS_OFF
#pragma push_macro("SMEM_FLAGS_STAGE_BYTES")
#undef SMEM_FLAGS_STAGE_BYTES
#pragma push_macro("SMEM_FLAGS_STRIDE")
#undef SMEM_FLAGS_STRIDE
#pragma push_macro("SMEM_K_S_OFF")
#undef SMEM_K_S_OFF
#pragma push_macro("SMEM_K_S_STAGE_BYTES")
#undef SMEM_K_S_STAGE_BYTES
#pragma push_macro("SMEM_K_S_STRIDE")
#undef SMEM_K_S_STRIDE
#pragma push_macro("SMEM_P_S_OFF")
#undef SMEM_P_S_OFF
#pragma push_macro("SMEM_P_S_STAGE_BYTES")
#undef SMEM_P_S_STAGE_BYTES
#pragma push_macro("SMEM_P_S_STRIDE")
#undef SMEM_P_S_STRIDE
#pragma push_macro("SMEM_Q_S_OFF")
#undef SMEM_Q_S_OFF
#pragma push_macro("SMEM_Q_S_STAGE_BYTES")
#undef SMEM_Q_S_STAGE_BYTES
#pragma push_macro("SMEM_Q_S_STRIDE")
#undef SMEM_Q_S_STRIDE
#pragma push_macro("SMEM_RED_OFF")
#undef SMEM_RED_OFF
#pragma push_macro("SMEM_RED_STAGE_BYTES")
#undef SMEM_RED_STAGE_BYTES
#pragma push_macro("SMEM_RED_STRIDE")
#undef SMEM_RED_STRIDE
#pragma push_macro("SMEM_RML_OFF")
#undef SMEM_RML_OFF
#pragma push_macro("SMEM_RML_STAGE_BYTES")
#undef SMEM_RML_STAGE_BYTES
#pragma push_macro("SMEM_RML_STRIDE")
#undef SMEM_RML_STRIDE
#pragma push_macro("SMEM_SLOT_TAB_OFF")
#undef SMEM_SLOT_TAB_OFF
#pragma push_macro("SMEM_SLOT_TAB_STAGE_BYTES")
#undef SMEM_SLOT_TAB_STAGE_BYTES
#pragma push_macro("SMEM_SLOT_TAB_STRIDE")
#undef SMEM_SLOT_TAB_STRIDE
#pragma push_macro("SMEM_TOTAL")
#undef SMEM_TOTAL
#pragma push_macro("SMEM_V_S_OFF")
#undef SMEM_V_S_OFF
#pragma push_macro("SMEM_V_S_STAGE_BYTES")
#undef SMEM_V_S_STAGE_BYTES
#pragma push_macro("SMEM_V_S_STRIDE")
#undef SMEM_V_S_STRIDE
#pragma push_macro("SMEM_WTS_OFF")
#undef SMEM_WTS_OFF
#pragma push_macro("SMEM_WTS_STAGE_BYTES")
#undef SMEM_WTS_STAGE_BYTES
#pragma push_macro("SMEM_WTS_STRIDE")
#undef SMEM_WTS_STRIDE
#pragma push_macro("THREADS")
#undef THREADS
#pragma push_macro("TMEM_NCOLS")
#undef TMEM_NCOLS
#pragma push_macro("TMEM_O_OFFSET")
#undef TMEM_O_OFFSET
#pragma push_macro("TMEM_S_OFFSET")
#undef TMEM_S_OFFSET
#pragma push_macro("k_empty_addr")
#undef k_empty_addr
#pragma push_macro("k_full_addr")
#undef k_full_addr
#pragma push_macro("o_done_addr")
#undef o_done_addr
#pragma push_macro("p_full_addr")
#undef p_full_addr
#pragma push_macro("q_full_addr")
#undef q_full_addr
#pragma push_macro("s_empty_addr")
#undef s_empty_addr
#pragma push_macro("s_full_addr")
#undef s_full_addr
#pragma push_macro("v_empty_addr")
#undef v_empty_addr
#pragma push_macro("v_full_addr")
#undef v_full_addr
namespace cake_mtp0_sdsa1 { namespace device {
#include "sdsa1.cuh"
} }
#pragma pop_macro("v_full_addr")
#pragma pop_macro("v_empty_addr")
#pragma pop_macro("s_full_addr")
#pragma pop_macro("s_empty_addr")
#pragma pop_macro("q_full_addr")
#pragma pop_macro("p_full_addr")
#pragma pop_macro("o_done_addr")
#pragma pop_macro("k_full_addr")
#pragma pop_macro("k_empty_addr")
#pragma pop_macro("TMEM_S_OFFSET")
#pragma pop_macro("TMEM_O_OFFSET")
#pragma pop_macro("TMEM_NCOLS")
#pragma pop_macro("THREADS")
#pragma pop_macro("SMEM_WTS_STRIDE")
#pragma pop_macro("SMEM_WTS_STAGE_BYTES")
#pragma pop_macro("SMEM_WTS_OFF")
#pragma pop_macro("SMEM_V_S_STRIDE")
#pragma pop_macro("SMEM_V_S_STAGE_BYTES")
#pragma pop_macro("SMEM_V_S_OFF")
#pragma pop_macro("SMEM_TOTAL")
#pragma pop_macro("SMEM_SLOT_TAB_STRIDE")
#pragma pop_macro("SMEM_SLOT_TAB_STAGE_BYTES")
#pragma pop_macro("SMEM_SLOT_TAB_OFF")
#pragma pop_macro("SMEM_RML_STRIDE")
#pragma pop_macro("SMEM_RML_STAGE_BYTES")
#pragma pop_macro("SMEM_RML_OFF")
#pragma pop_macro("SMEM_RED_STRIDE")
#pragma pop_macro("SMEM_RED_STAGE_BYTES")
#pragma pop_macro("SMEM_RED_OFF")
#pragma pop_macro("SMEM_Q_S_STRIDE")
#pragma pop_macro("SMEM_Q_S_STAGE_BYTES")
#pragma pop_macro("SMEM_Q_S_OFF")
#pragma pop_macro("SMEM_P_S_STRIDE")
#pragma pop_macro("SMEM_P_S_STAGE_BYTES")
#pragma pop_macro("SMEM_P_S_OFF")
#pragma pop_macro("SMEM_K_S_STRIDE")
#pragma pop_macro("SMEM_K_S_STAGE_BYTES")
#pragma pop_macro("SMEM_K_S_OFF")
#pragma pop_macro("SMEM_FLAGS_STRIDE")
#pragma pop_macro("SMEM_FLAGS_STAGE_BYTES")
#pragma pop_macro("SMEM_FLAGS_OFF")
#pragma pop_macro("SMEM_BC_STRIDE")
#pragma pop_macro("SMEM_BC_STAGE_BYTES")
#pragma pop_macro("SMEM_BC_OFF")
#pragma pop_macro("LAUNCH_MIN_BLOCKS")
#pragma pop_macro("CAKE_INF")
