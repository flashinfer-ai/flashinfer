// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
#include <flashinfer/attention/sparse_mla_sm120/execution/prefill_launch.cuh>
#include <flashinfer/attention/sparse_mla_sm120/kernels/cute_prefill/prefill_fp8.cuh>

#include "attention_dispatch.h"

namespace flashinfer::sparse_mla_sm120 {

PrefillLaunchResult dispatch_prefill(const execution::AttentionParams& p,
                                     const execution::ExecutionPlan& plan, cudaStream_t stream) {
  const auto& m = plan.metadata;
  const auto mt = static_cast<ModelType>(m.model);
  if (plan.implementation == execution::Implementation::FullBF16) {
    auto launch = [&](auto model) {
      constexpr ModelType M = decltype(model)::value;
      return execution::visit_decode_heads<ModelType::DSV4_1>(m.heads, [&](auto head) {
        constexpr int H = decltype(head)::value;
        return m.extra_fp4 ? launch_dsv41_bf16_prefill<H, true, M>(p, stream)
                           : launch_dsv41_bf16_prefill<H, false, M>(p, stream);
      });
    };
    if (mt == ModelType::DSV4_1_INLINE)
      return launch(std::integral_constant<ModelType, ModelType::DSV4_1_INLINE>{});
    return launch(std::integral_constant<ModelType, ModelType::DSV4_1>{});
  }
  // CuTe supports DSV4_1 footer pages, DSV4_1_INLINE flat inline rows, and
  // GLM53_NOPE SG/MG inline rows with FP8 QK arithmetic.
  const bool dsv41_cute =
      is_dsv41(mt) && !m.extra_fp4 &&
      (m.heads % 32 == 0 || plan.implementation == execution::Implementation::Dsv4Fp8Decode) &&
      plan.numeric == execution::NumericRoute::FP8 &&
      (mt == ModelType::DSV4_1 ||
       (m.page_stride_bytes % m.row_stride_bytes == 0 &&
        (!m.extra_topk || m.extra_page_stride_bytes % m.extra_row_stride_bytes == 0))) &&
      m.indices_stride == size_t(m.topk) &&
      (!m.extra_topk || m.extra_indices_stride == size_t(m.extra_topk));
  const bool glm53_cute = mt == ModelType::GLM53_NOPE &&
                          (plan.implementation == execution::Implementation::SG ||
                           plan.implementation == execution::Implementation::MG) &&
                          plan.numeric == execution::NumericRoute::FP8 &&
                          m.page_stride_bytes == size_t(m.page_size) * m.row_stride_bytes &&
                          m.indices_stride == size_t(m.topk);
  if (dsv41_cute || glm53_cute) {
    using namespace cute_prefill::integrated;
    Params a{};
    a.q = p.q;
    a.kv = p.kv;
    a.extra_kv = p.extra_kv;
    a.indices = p.indices;
    a.extra_indices = p.extra_indices;
    a.lengths = p.topk_length;
    a.extra_lengths = p.extra_topk_length;
    a.positions = p.mega.positions;
    a.cos_sin = p.mega.cos_sin;
    a.sink = p.attn_sink;
    a.output = p.mega.output;
    a.scales = p.mega.scales;
    a.bf16_output = p.output;
    a.lse = p.out_lse;
    a.tokens = m.tokens;
    a.heads = m.heads;
    a.topk = m.topk;
    a.extra_topk = m.extra_topk;
    a.kv_stride = m.row_stride_bytes;
    a.extra_stride = m.extra_row_stride_bytes;
    a.page_stride = m.page_stride_bytes;
    a.extra_page_stride = m.extra_page_stride_bytes;
    a.page_size = m.page_size;
    a.extra_page_size = m.extra_page_size;
    a.page_div = flashinfer::uint_fastdiv(uint32_t(m.page_size));
    a.extra_page_div = flashinfer::uint_fastdiv(uint32_t(m.extra_topk ? m.extra_page_size : 1));
    a.page_gap = mt == ModelType::GLM53_NOPE
                     ? m.page_stride_bytes - size_t(m.page_size) * m.row_stride_bytes
                     : 0;
    a.sm_scale = p.sm_scale;
    a.lse_stride = m.lse_stride;
    a.lse_scale = p.lse_scale;
    auto launch = [&](auto fused, auto inline_scale, auto full_head_tiles,
                      auto scale_mode) -> PrefillLaunchResult {
      constexpr bool Mega = decltype(fused)::value;
      constexpr bool Inline = decltype(inline_scale)::value;
      constexpr bool FullHeadTiles = decltype(full_head_tiles)::value;
      constexpr cute_prefill::ScaleMode Scale = decltype(scale_mode)::value;
      // Per-thread like decode: H=8/16 SG launches share this instantiation and
      // may first-launch concurrently from different host threads.
      static thread_local bool configured[kMaxCachedCudaDevices] = {};
      auto kernel = prefill<Mega, 32, FullHeadTiles, Inline, Scale>;
      auto status = configure_dynamic_smem_per_device(kernel, sizeof(Shared), configured);
      if (status != cudaSuccess) return {status, "configure_dynamic_smem_per_device"};
      kernel<<<m.tokens*((m.heads + 31) / 32), 384, sizeof(Shared), stream>>>(a);
      return {cudaGetLastError(), "CuTe sparse prefill"};
    };
    // Decode and GLM53_NOPE SG also support H=8/16; retain head bounds for their partial tiles.
    auto launch_heads = [&](auto fused, auto inline_scale, auto scale_mode) {
      return m.heads % 32 == 0 ? launch(fused, inline_scale, std::true_type{}, scale_mode)
                               : launch(fused, inline_scale, std::false_type{}, scale_mode);
    };
    if (glm53_cute) {
      return launch_heads(std::false_type{}, std::true_type{},
                          std::integral_constant<cute_prefill::ScaleMode,
                                                 cute_prefill::ScaleMode::ArbitraryFp32G128>{});
    }
    constexpr auto ue8m0 =
        std::integral_constant<cute_prefill::ScaleMode, cute_prefill::ScaleMode::Ue8m0G32>{};
    if (mt == ModelType::DSV4_1_INLINE)
      return p.mega.output ? launch_heads(std::true_type{}, std::true_type{}, ue8m0)
                           : launch_heads(std::false_type{}, std::true_type{}, ue8m0);
    return p.mega.output ? launch_heads(std::true_type{}, std::false_type{}, ue8m0)
                         : launch_heads(std::false_type{}, std::false_type{}, ue8m0);
  }
  PrefillColdParams cold{p.sm_scale,
                         m.tokens,
                         m.page_stride_bytes,
                         m.extra_page_stride_bytes,
                         m.lse_stride,
                         m.topk,
                         m.extra_topk,
                         p.attn_sink,
                         p.topk_length,
                         p.extra_topk_length,
                         p.extra_kv,
                         p.extra_indices,
                         m.extra_page_size,
                         m.page_size,
                         {},
                         {}};
  cold.lse_scale = p.lse_scale;
  cold.mega = p.mega;
  if (cache_format_info(mt).inline_scale) {
    cold.kv_stride_bytes = m.row_stride_bytes;
    // Inline-scale extra sections address flat rows at their row pitch.
    if (m.extra_topk > 0) cold.extra_page_stride_bytes = m.extra_row_stride_bytes;
  }
  if (mt == ModelType::DSV4 || mt == ModelType::DOTS3_SWA) {
    cold.main_div = flashinfer::uint_fastdiv(uint32_t(m.page_size));
    if (m.extra_topk > 0) cold.extra_div = flashinfer::uint_fastdiv(uint32_t(m.extra_page_size));
  }
#define SINGLE_ARGS m.heads, p.q, p.kv, p.indices, p.attn_sink, p.output, p.out_lse, stream
#define V32_NO_GLM53(FN)                                \
  switch (mt) {                                         \
    case ModelType::DSV3_2:                             \
      return FN<ModelType::DSV3_2>(SINGLE_ARGS, cold);  \
    case ModelType::GLM_NSA:                            \
      return FN<ModelType::GLM_NSA>(SINGLE_ARGS, cold); \
    default:                                            \
      return false;                                     \
  }
#define V32_SWAPAB(FN)                                     \
  switch (mt) {                                            \
    case ModelType::DSV3_2:                                \
      return FN<ModelType::DSV3_2>(SINGLE_ARGS, cold);     \
    case ModelType::GLM_NSA:                               \
      return FN<ModelType::GLM_NSA>(SINGLE_ARGS, cold);    \
    case ModelType::GLM53_NOPE:                            \
      return FN<ModelType::GLM53_NOPE>(SINGLE_ARGS, cold); \
    default:                                               \
      return false;                                        \
  }
  switch (plan.implementation) {
    case execution::Implementation::SwapAB: {
      V32_SWAPAB(dispatch_v32_swapab);
    }
    case execution::Implementation::SG:
    case execution::Implementation::MixedCache: {
      if (is_dsv41(mt)) {
        const bool mixed = plan.implementation == execution::Implementation::MixedCache;
        if (mt == ModelType::DSV4_1_INLINE)
          return mixed
                     ? dispatch_dsv41_sg<ModelType::DSV4_1_INLINE, Dsv41MixedCachePrefillSchedule>(
                           SINGLE_ARGS, cold)
                     : dispatch_dsv41_sg<ModelType::DSV4_1_INLINE, Dsv41PrefillGatherSchedule>(
                           SINGLE_ARGS, cold);
        return mixed ? dispatch_dsv41_sg<ModelType::DSV4_1, Dsv41MixedCachePrefillSchedule>(
                           SINGLE_ARGS, cold)
                     : dispatch_dsv41_sg<ModelType::DSV4_1, Dsv41PrefillGatherSchedule>(SINGLE_ARGS,
                                                                                        cold);
      }
      if (mt == ModelType::DOTS3_SWA) return dispatch_dots3_swa_sg(SINGLE_ARGS, cold);
      V32_NO_GLM53(dispatch_v32_sg);
    }
    case execution::Implementation::MG:
    case execution::Implementation::FullTile: {
      if (m.extra_topk > 0)
        return dispatch_dsv4_dual(plan, m.heads, p.q, p.kv, p.indices, p.extra_kv, p.extra_indices,
                                  p.attn_sink, p.output, p.out_lse, stream, cold);
      if (mt == ModelType::DSV4) return dispatch_dsv4_single(plan, SINGLE_ARGS, cold);
      V32_NO_GLM53(dispatch_v32_mg);
    }
    default:
      return false;
  }
#undef V32_SWAPAB
#undef V32_NO_GLM53
#undef SINGLE_ARGS
}

namespace execution {
void set_fp8_prefill_resources(ExecutionPlan& p) {
  p.block_threads = 384;
  p.shared_bytes = sizeof(cute_prefill::integrated::Shared);
}
}  // namespace execution

}  // namespace flashinfer::sparse_mla_sm120
