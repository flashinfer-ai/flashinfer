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
#pragma push_macro("NUM_K_PIPE_STAGES")
#undef NUM_K_PIPE_STAGES
#pragma push_macro("NUM_P_PIPE_STAGES")
#undef NUM_P_PIPE_STAGES
#pragma push_macro("NUM_RAW_PIPE_STAGES")
#undef NUM_RAW_PIPE_STAGES
#pragma push_macro("NUM_S_PIPE_STAGES")
#undef NUM_S_PIPE_STAGES
#pragma push_macro("NUM_V_PIPE_STAGES")
#undef NUM_V_PIPE_STAGES
#pragma push_macro("SMEM_KMASK_OFF")
#undef SMEM_KMASK_OFF
#pragma push_macro("SMEM_KMASK_STAGE_BYTES")
#undef SMEM_KMASK_STAGE_BYTES
#pragma push_macro("SMEM_KMASK_STRIDE")
#undef SMEM_KMASK_STRIDE
#pragma push_macro("SMEM_K_SMEM_OFF")
#undef SMEM_K_SMEM_OFF
#pragma push_macro("SMEM_K_SMEM_STAGE_BYTES")
#undef SMEM_K_SMEM_STAGE_BYTES
#pragma push_macro("SMEM_K_SMEM_STRIDE")
#undef SMEM_K_SMEM_STRIDE
#pragma push_macro("SMEM_P_SMEM_OFF")
#undef SMEM_P_SMEM_OFF
#pragma push_macro("SMEM_P_SMEM_STAGE_BYTES")
#undef SMEM_P_SMEM_STAGE_BYTES
#pragma push_macro("SMEM_P_SMEM_STRIDE")
#undef SMEM_P_SMEM_STRIDE
#pragma push_macro("SMEM_Q_SMEM_OFF")
#undef SMEM_Q_SMEM_OFF
#pragma push_macro("SMEM_Q_SMEM_STAGE_BYTES")
#undef SMEM_Q_SMEM_STAGE_BYTES
#pragma push_macro("SMEM_Q_SMEM_STRIDE")
#undef SMEM_Q_SMEM_STRIDE
#pragma push_macro("SMEM_RAW_OFF")
#undef SMEM_RAW_OFF
#pragma push_macro("SMEM_RAW_STAGE_BYTES")
#undef SMEM_RAW_STAGE_BYTES
#pragma push_macro("SMEM_RAW_STRIDE")
#undef SMEM_RAW_STRIDE
#pragma push_macro("SMEM_TOTAL")
#undef SMEM_TOTAL
#pragma push_macro("SMEM_V_SMEM_OFF")
#undef SMEM_V_SMEM_OFF
#pragma push_macro("SMEM_V_SMEM_STAGE_BYTES")
#undef SMEM_V_SMEM_STAGE_BYTES
#pragma push_macro("SMEM_V_SMEM_STRIDE")
#undef SMEM_V_SMEM_STRIDE
#pragma push_macro("THREADS")
#undef THREADS
#pragma push_macro("TMEM_NCOLS")
#undef TMEM_NCOLS
#pragma push_macro("TMEM_O_OFFSET")
#undef TMEM_O_OFFSET
#pragma push_macro("TMEM_P_OFFSET")
#undef TMEM_P_OFFSET
#pragma push_macro("TMEM_Q_OFFSET")
#undef TMEM_Q_OFFSET
#pragma push_macro("TMEM_S_OFFSET")
#undef TMEM_S_OFFSET
#pragma push_macro("k_empty_addr")
#undef k_empty_addr
#pragma push_macro("k_full_addr")
#undef k_full_addr
#pragma push_macro("p_empty_addr")
#undef p_empty_addr
#pragma push_macro("p_full_addr")
#undef p_full_addr
#pragma push_macro("q_full_addr")
#undef q_full_addr
#pragma push_macro("raw_empty_addr")
#undef raw_empty_addr
#pragma push_macro("raw_full_addr")
#undef raw_full_addr
#pragma push_macro("s_empty_addr")
#undef s_empty_addr
#pragma push_macro("s_full_addr")
#undef s_full_addr
#pragma push_macro("v_empty_addr")
#undef v_empty_addr
#pragma push_macro("v_full_addr")
#undef v_full_addr
namespace cake_large_attn { namespace device {
#include "attn.cuh"
} }
#pragma pop_macro("v_full_addr")
#pragma pop_macro("v_empty_addr")
#pragma pop_macro("s_full_addr")
#pragma pop_macro("s_empty_addr")
#pragma pop_macro("raw_full_addr")
#pragma pop_macro("raw_empty_addr")
#pragma pop_macro("q_full_addr")
#pragma pop_macro("p_full_addr")
#pragma pop_macro("p_empty_addr")
#pragma pop_macro("k_full_addr")
#pragma pop_macro("k_empty_addr")
#pragma pop_macro("TMEM_S_OFFSET")
#pragma pop_macro("TMEM_Q_OFFSET")
#pragma pop_macro("TMEM_P_OFFSET")
#pragma pop_macro("TMEM_O_OFFSET")
#pragma pop_macro("TMEM_NCOLS")
#pragma pop_macro("THREADS")
#pragma pop_macro("SMEM_V_SMEM_STRIDE")
#pragma pop_macro("SMEM_V_SMEM_STAGE_BYTES")
#pragma pop_macro("SMEM_V_SMEM_OFF")
#pragma pop_macro("SMEM_TOTAL")
#pragma pop_macro("SMEM_RAW_STRIDE")
#pragma pop_macro("SMEM_RAW_STAGE_BYTES")
#pragma pop_macro("SMEM_RAW_OFF")
#pragma pop_macro("SMEM_Q_SMEM_STRIDE")
#pragma pop_macro("SMEM_Q_SMEM_STAGE_BYTES")
#pragma pop_macro("SMEM_Q_SMEM_OFF")
#pragma pop_macro("SMEM_P_SMEM_STRIDE")
#pragma pop_macro("SMEM_P_SMEM_STAGE_BYTES")
#pragma pop_macro("SMEM_P_SMEM_OFF")
#pragma pop_macro("SMEM_K_SMEM_STRIDE")
#pragma pop_macro("SMEM_K_SMEM_STAGE_BYTES")
#pragma pop_macro("SMEM_K_SMEM_OFF")
#pragma pop_macro("SMEM_KMASK_STRIDE")
#pragma pop_macro("SMEM_KMASK_STAGE_BYTES")
#pragma pop_macro("SMEM_KMASK_OFF")
#pragma pop_macro("NUM_V_PIPE_STAGES")
#pragma pop_macro("NUM_S_PIPE_STAGES")
#pragma pop_macro("NUM_RAW_PIPE_STAGES")
#pragma pop_macro("NUM_P_PIPE_STAGES")
#pragma pop_macro("NUM_K_PIPE_STAGES")
#pragma pop_macro("LAUNCH_MIN_BLOCKS")
#pragma pop_macro("CAKE_INF")
