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
#ifndef FLASHINFER_TOP_P_RENORM_SPECIALIZED_SM90_CUH_
#define FLASHINFER_TOP_P_RENORM_SPECIALIZED_SM90_CUH_

#include <flashinfer/top_p_renorm_specialized.cuh>

namespace flashinfer {
namespace sampling {
namespace top_p_renorm_specialized {

// H20 rejects 16-CTA clusters with cudaErrorClusterMisconfiguration. Keep the
// SM103 launch table unchanged and use eight CTAs per row on SM90, with the
// same remaining launch parameters.
inline constexpr LaunchConfig kLaunchConfigsSM90[] = {
    {8, 256, 6, 8}, {8, 1024, 1, 4}, {8, 1024, 1, 3},
    {8, 512, 3, 8}, {8, 512, 3, 5},  {8, 256, 4, 10},
    {8, 512, 3, 8}, {8, 512, 2, 16}, {8, 512, 4, 8},
};
inline constexpr int kNumLaunchConfigsSM90 =
    sizeof(kLaunchConfigsSM90) / sizeof(kLaunchConfigsSM90[0]);

template <bool VEC, int I>
inline cudaError_t launch_config_sm90(const float *probs, const float *top_p,
                                      float *out, int B, int V,
                                      cudaStream_t stream) {
  constexpr LaunchConfig k = kLaunchConfigsSM90[I];
  const int chunk = (((V + k.cluster_size - 1) / k.cluster_size) + 3) & ~3;
  return launch_t<k.cluster_size, VEC, k.num_threads, k.min_blocks, k.unroll>(
      probs, top_p, out, B, V, chunk, stream);
}

template <bool VEC>
inline cudaError_t dispatch_sm90(int config, const float *probs,
                                 const float *top_p, float *out, int B, int V,
                                 cudaStream_t stream) {
  static_assert(kNumLaunchConfigsSM90 == 9,
                "SM90 dispatch must cover every launch configuration");
  switch (config) {
  case 0:
    return launch_config_sm90<VEC, 0>(probs, top_p, out, B, V, stream);
  case 1:
    return launch_config_sm90<VEC, 1>(probs, top_p, out, B, V, stream);
  case 2:
    return launch_config_sm90<VEC, 2>(probs, top_p, out, B, V, stream);
  case 3:
    return launch_config_sm90<VEC, 3>(probs, top_p, out, B, V, stream);
  case 4:
    return launch_config_sm90<VEC, 4>(probs, top_p, out, B, V, stream);
  case 5:
    return launch_config_sm90<VEC, 5>(probs, top_p, out, B, V, stream);
  case 6:
    return launch_config_sm90<VEC, 6>(probs, top_p, out, B, V, stream);
  case 7:
    return launch_config_sm90<VEC, 7>(probs, top_p, out, B, V, stream);
  default:
    return launch_config_sm90<VEC, 8>(probs, top_p, out, B, V, stream);
  }
}

// probs, out: [B, V] float32, contiguous; top_p: [B] float32. `out` need not be
// initialised.
inline cudaError_t topp_renorm_launch_sm90(const float *probs,
                                           const float *top_p, float *out,
                                           int B, int V, cudaStream_t stream) {
  if (B <= 0 || V <= 0)
    return cudaSuccess;
  const int config = plan_launch(B, V);
  const bool aligned =
      ((reinterpret_cast<uintptr_t>(probs) | reinterpret_cast<uintptr_t>(out)) &
       uintptr_t(15)) == 0;
  if ((V & 3) == 0 && aligned)
    return dispatch_sm90<true>(config, probs, top_p, out, B, V, stream);
  return dispatch_sm90<false>(config, probs, top_p, out, B, V, stream);
}

} // namespace top_p_renorm_specialized
} // namespace sampling
} // namespace flashinfer

#endif // FLASHINFER_TOP_P_RENORM_SPECIALIZED_SM90_CUH_
