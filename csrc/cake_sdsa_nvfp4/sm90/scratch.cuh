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
// Scratch layout of the sm_90a module (the workspace after its zeroed head): first the counters of
// the large kernel's split-K merge, which must stay zero between calls (the kernel's last CTA of a
// row re-arms them, and the workspace is zero-filled before its first use); then each kernel's own
// scratch.
#include "../common.cuh"

namespace flashinfer {
namespace sdsa_nvfp4 {
namespace sm90 {

constexpr int64_t kCounters = 65536;  // u32: [arrivals | departures] per query row
constexpr int64_t kCounterBytes = AlignUp(kCounters * 4);

}  // namespace sm90
}  // namespace sdsa_nvfp4
}  // namespace flashinfer
