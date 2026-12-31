/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "RoutingKernel.h"

namespace moe::dev::routing {
namespace routingMiniMax2SingleCta {

static constexpr int32_t kNumExperts = 128;
static constexpr int32_t kTopK = 4;
static constexpr int32_t kMinNumTokens = 9;
static constexpr int32_t kMaxNumTokens = 32;

// Single-CTA MiniMax2 routing on SM100 / SM103 for 9-32 tokens, 128 local experts and top-4,
// with fp32 logits and bias, bf16 weights, no fused shared experts, nGroup <= 1 and a
// power-of-two tile above 1. Uses the routingCustom SigmoidBias + ScaledSumNormalize policy.
// Dynamic active-token counts, final per-expert counts and custom expanded-index padding
// keep the routingCustom path.
//
// Writes the weights, CTA metadata and requested permutation maps and replay IDs. Rows within
// each expert follow token order; unused tile rows in both inverse maps are set to -1.
// Uses data.mUsePdl. Returns false without writing outputs when the call is unsupported.
bool run(routingCustom::Data const& data, int32_t numFusedSharedExpert, int32_t nGroup,
         cudaStream_t stream);

}  // namespace routingMiniMax2SingleCta
}  // namespace moe::dev::routing
