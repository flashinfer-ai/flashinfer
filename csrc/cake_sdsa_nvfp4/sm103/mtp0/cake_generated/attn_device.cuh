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
#pragma push_macro("SMEM_SMEM_FLAG_OFF")
#undef SMEM_SMEM_FLAG_OFF
#pragma push_macro("SMEM_SMEM_FLAG_STAGE_BYTES")
#undef SMEM_SMEM_FLAG_STAGE_BYTES
#pragma push_macro("SMEM_SMEM_FLAG_STRIDE")
#undef SMEM_SMEM_FLAG_STRIDE
#pragma push_macro("SMEM_SMEM_LSUM_OFF")
#undef SMEM_SMEM_LSUM_OFF
#pragma push_macro("SMEM_SMEM_LSUM_STAGE_BYTES")
#undef SMEM_SMEM_LSUM_STAGE_BYTES
#pragma push_macro("SMEM_SMEM_LSUM_STRIDE")
#undef SMEM_SMEM_LSUM_STRIDE
#pragma push_macro("SMEM_SMEM_MLT_OFF")
#undef SMEM_SMEM_MLT_OFF
#pragma push_macro("SMEM_SMEM_MLT_STAGE_BYTES")
#undef SMEM_SMEM_MLT_STAGE_BYTES
#pragma push_macro("SMEM_SMEM_MLT_STRIDE")
#undef SMEM_SMEM_MLT_STRIDE
#pragma push_macro("SMEM_SMEM_P_OFF")
#undef SMEM_SMEM_P_OFF
#pragma push_macro("SMEM_SMEM_P_STAGE_BYTES")
#undef SMEM_SMEM_P_STAGE_BYTES
#pragma push_macro("SMEM_SMEM_P_STRIDE")
#undef SMEM_SMEM_P_STRIDE
#pragma push_macro("SMEM_SMEM_Q_OFF")
#undef SMEM_SMEM_Q_OFF
#pragma push_macro("SMEM_SMEM_Q_STAGE_BYTES")
#undef SMEM_SMEM_Q_STAGE_BYTES
#pragma push_macro("SMEM_SMEM_Q_STRIDE")
#undef SMEM_SMEM_Q_STRIDE
#pragma push_macro("SMEM_SMEM_RAW_OFF")
#undef SMEM_SMEM_RAW_OFF
#pragma push_macro("SMEM_SMEM_RAW_STAGE_BYTES")
#undef SMEM_SMEM_RAW_STAGE_BYTES
#pragma push_macro("SMEM_SMEM_RAW_STRIDE")
#undef SMEM_SMEM_RAW_STRIDE
#pragma push_macro("SMEM_SMEM_RECV_OFF")
#undef SMEM_SMEM_RECV_OFF
#pragma push_macro("SMEM_SMEM_RECV_STAGE_BYTES")
#undef SMEM_SMEM_RECV_STAGE_BYTES
#pragma push_macro("SMEM_SMEM_RECV_STRIDE")
#undef SMEM_SMEM_RECV_STRIDE
#pragma push_macro("SMEM_SMEM_RED_OFF")
#undef SMEM_SMEM_RED_OFF
#pragma push_macro("SMEM_SMEM_RED_STAGE_BYTES")
#undef SMEM_SMEM_RED_STAGE_BYTES
#pragma push_macro("SMEM_SMEM_RED_STRIDE")
#undef SMEM_SMEM_RED_STRIDE
#pragma push_macro("SMEM_SMEM_SLOT_OFF")
#undef SMEM_SMEM_SLOT_OFF
#pragma push_macro("SMEM_SMEM_SLOT_STAGE_BYTES")
#undef SMEM_SMEM_SLOT_STAGE_BYTES
#pragma push_macro("SMEM_SMEM_SLOT_STRIDE")
#undef SMEM_SMEM_SLOT_STRIDE
#pragma push_macro("SMEM_SMEM_STAT_OFF")
#undef SMEM_SMEM_STAT_OFF
#pragma push_macro("SMEM_SMEM_STAT_STAGE_BYTES")
#undef SMEM_SMEM_STAT_STAGE_BYTES
#pragma push_macro("SMEM_SMEM_STAT_STRIDE")
#undef SMEM_SMEM_STAT_STRIDE
#pragma push_macro("SMEM_SMEM_V_OFF")
#undef SMEM_SMEM_V_OFF
#pragma push_macro("SMEM_SMEM_V_STAGE_BYTES")
#undef SMEM_SMEM_V_STAGE_BYTES
#pragma push_macro("SMEM_SMEM_V_STRIDE")
#undef SMEM_SMEM_V_STRIDE
#pragma push_macro("SMEM_SMEM_WGT_OFF")
#undef SMEM_SMEM_WGT_OFF
#pragma push_macro("SMEM_SMEM_WGT_STAGE_BYTES")
#undef SMEM_SMEM_WGT_STAGE_BYTES
#pragma push_macro("SMEM_SMEM_WGT_STRIDE")
#undef SMEM_SMEM_WGT_STRIDE
#pragma push_macro("SMEM_TOTAL")
#undef SMEM_TOTAL
#pragma push_macro("THREADS")
#undef THREADS
#pragma push_macro("TMEM_K_OFFSET")
#undef TMEM_K_OFFSET
#pragma push_macro("TMEM_NCOLS")
#undef TMEM_NCOLS
#pragma push_macro("TMEM_O0_OFFSET")
#undef TMEM_O0_OFFSET
#pragma push_macro("TMEM_O1_OFFSET")
#undef TMEM_O1_OFFSET
#pragma push_macro("TMEM_S_OFFSET")
#undef TMEM_S_OFFSET
#pragma push_macro("bar_o_addr")
#undef bar_o_addr
#pragma push_macro("bar_s_addr")
#undef bar_s_addr
namespace cake_mtp0_attn { namespace device {
#include "attn.cuh"
} }
#pragma pop_macro("bar_s_addr")
#pragma pop_macro("bar_o_addr")
#pragma pop_macro("TMEM_S_OFFSET")
#pragma pop_macro("TMEM_O1_OFFSET")
#pragma pop_macro("TMEM_O0_OFFSET")
#pragma pop_macro("TMEM_NCOLS")
#pragma pop_macro("TMEM_K_OFFSET")
#pragma pop_macro("THREADS")
#pragma pop_macro("SMEM_TOTAL")
#pragma pop_macro("SMEM_SMEM_WGT_STRIDE")
#pragma pop_macro("SMEM_SMEM_WGT_STAGE_BYTES")
#pragma pop_macro("SMEM_SMEM_WGT_OFF")
#pragma pop_macro("SMEM_SMEM_V_STRIDE")
#pragma pop_macro("SMEM_SMEM_V_STAGE_BYTES")
#pragma pop_macro("SMEM_SMEM_V_OFF")
#pragma pop_macro("SMEM_SMEM_STAT_STRIDE")
#pragma pop_macro("SMEM_SMEM_STAT_STAGE_BYTES")
#pragma pop_macro("SMEM_SMEM_STAT_OFF")
#pragma pop_macro("SMEM_SMEM_SLOT_STRIDE")
#pragma pop_macro("SMEM_SMEM_SLOT_STAGE_BYTES")
#pragma pop_macro("SMEM_SMEM_SLOT_OFF")
#pragma pop_macro("SMEM_SMEM_RED_STRIDE")
#pragma pop_macro("SMEM_SMEM_RED_STAGE_BYTES")
#pragma pop_macro("SMEM_SMEM_RED_OFF")
#pragma pop_macro("SMEM_SMEM_RECV_STRIDE")
#pragma pop_macro("SMEM_SMEM_RECV_STAGE_BYTES")
#pragma pop_macro("SMEM_SMEM_RECV_OFF")
#pragma pop_macro("SMEM_SMEM_RAW_STRIDE")
#pragma pop_macro("SMEM_SMEM_RAW_STAGE_BYTES")
#pragma pop_macro("SMEM_SMEM_RAW_OFF")
#pragma pop_macro("SMEM_SMEM_Q_STRIDE")
#pragma pop_macro("SMEM_SMEM_Q_STAGE_BYTES")
#pragma pop_macro("SMEM_SMEM_Q_OFF")
#pragma pop_macro("SMEM_SMEM_P_STRIDE")
#pragma pop_macro("SMEM_SMEM_P_STAGE_BYTES")
#pragma pop_macro("SMEM_SMEM_P_OFF")
#pragma pop_macro("SMEM_SMEM_MLT_STRIDE")
#pragma pop_macro("SMEM_SMEM_MLT_STAGE_BYTES")
#pragma pop_macro("SMEM_SMEM_MLT_OFF")
#pragma pop_macro("SMEM_SMEM_LSUM_STRIDE")
#pragma pop_macro("SMEM_SMEM_LSUM_STAGE_BYTES")
#pragma pop_macro("SMEM_SMEM_LSUM_OFF")
#pragma pop_macro("SMEM_SMEM_FLAG_STRIDE")
#pragma pop_macro("SMEM_SMEM_FLAG_STAGE_BYTES")
#pragma pop_macro("SMEM_SMEM_FLAG_OFF")
#pragma pop_macro("LAUNCH_MIN_BLOCKS")
#pragma pop_macro("CAKE_INF")
