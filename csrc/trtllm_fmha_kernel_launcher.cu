/*
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <flashinfer/allocator.h>
#include <flashinfer/exception.h>
#include <flashinfer/trtllm/common.h>
#include <flashinfer/trtllm/fmha/decoder_impl_common.h>
#include <flashinfer/trtllm/fmha/fmhaRunnerParams.h>
#include <tvm/ffi/container/array.h>
#include <tvm/ffi/container/variant.h>
#include <tvm/ffi/string.h>

#include <algorithm>
#include <cstdint>
#include <flashinfer/math.cuh>
#include <flashinfer/trtllm/fmha/fmhaRunner.cuh>
#include <flashinfer/utils.cuh>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <unordered_map>

#include "tvm/ffi/error.h"
#include "tvm_ffi_utils.h"

using tvm::ffi::Optional;
using tvm::ffi::Variant;

namespace flashinfer {

namespace {

constexpr int32_t kDsv4SparseMlaSlidingWindowTopK = 128;

__global__ void RemapDsv4SparseMlaIndicesKernel(int32_t const* input, int32_t* output,
                                                int64_t num_indices, int32_t sparse_mla_top_k,
                                                int32_t primary_page_size,
                                                int64_t primary_page_coordinate_stride,
                                                int32_t sliding_page_size,
                                                int64_t sliding_page_coordinate_stride) {
  for (int64_t offset = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       offset < num_indices; offset += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    int32_t const index = input[offset];
    if (index < 0) {
      output[offset] = index;
      continue;
    }

    bool const use_sliding_pool = offset % sparse_mla_top_k < kDsv4SparseMlaSlidingWindowTopK;
    int32_t const page_size = use_sliding_pool ? sliding_page_size : primary_page_size;
    int64_t const page_coordinate_stride =
        use_sliding_pool ? sliding_page_coordinate_stride : primary_page_coordinate_stride;
    int64_t const page = index / page_size;
    int64_t const token = index % page_size;
    output[offset] = static_cast<int32_t>(page * page_coordinate_stride + token);
  }
}

struct Dsv4SparseMlaPoolLayout {
  int32_t page_size;
  int64_t page_coordinate_stride;
  bool needs_index_remap;
};

Dsv4SparseMlaPoolLayout GetDsv4SparseMlaPoolLayout(char const* pool_name, int64_t num_pages,
                                                   int64_t page_size, int64_t page_stride,
                                                   int64_t token_stride, int64_t head_dim) {
  TVM_FFI_ICHECK(num_pages > 0) << pool_name << " must contain at least one page";
  TVM_FFI_ICHECK(page_size > 0 && page_size <= INT_MAX)
      << pool_name << " page size must be in [1, INT_MAX]";
  TVM_FFI_ICHECK(page_stride > 0) << pool_name << " page stride must be positive";
  TVM_FFI_ICHECK_EQ(token_stride, head_dim)
      << pool_name << " token stride must equal the head dimension";
  TVM_FFI_ICHECK((page_stride % token_stride) == 0)
      << pool_name << " page stride must be divisible by the token stride";

  int64_t const page_coordinate_stride = page_stride / token_stride;
  int64_t const max_coordinate = INT_MAX - 1;
  if (num_pages > 1) {
    TVM_FFI_ICHECK(page_coordinate_stride <= (max_coordinate - page_size + 1) / (num_pages - 1))
        << pool_name << " encoded page coordinate exceeds int32 range";
  }

  return {static_cast<int32_t>(page_size), page_coordinate_stride,
          page_coordinate_stride != page_size};
}

}  // namespace

enum class TllmPagedAttentionMode {
  Context,
  ForGen,
};

// Trailing pad we add to every softmax-stats workspace allocation. Two purposes:
//   1. Defense in depth: any kernel that drifts past the documented
//      [batchSize, mMaxNumCtasQ, numHeadsQ] write region writes into this pad
//      instead of stomping the next allocation in the workspace arena.
//   2. Test hook: tests/attention/test_trtllm_gen_*.py pre-zero this pad and
//      assert it stays zero after the launch, which surfaces OOB writes
//      without corrupting downstream allocations. Keep this in sync with
//      ``TRTLLM_GEN_WORKSPACE_CHECK_BYTES`` in those tests.
// 1 MB is negligible vs the typical 128-256 MB workspace and not worth
// gating behind a debug flag.
constexpr size_t kTrtllmGenSoftmaxStatsGuardBytes = 1 * 1024 * 1024;

inline size_t getTrtllmGenMultiCtasKvCounterBytes(int64_t batch_size, int64_t num_qo_heads,
                                                  int64_t sm_count) {
  size_t const request_counter_slots =
      static_cast<size_t>(batch_size) * static_cast<size_t>(num_qo_heads);
  size_t const sm_counter_slots = static_cast<size_t>(sm_count);
  size_t const num_semaphores =
      round_up(std::max(request_counter_slots, sm_counter_slots), static_cast<size_t>(8));
  return num_semaphores * sizeof(uint32_t);
}

inline void validateTrtllmGenWindowConfig(bool is_causal, int64_t window_left, int64_t window_right,
                                          bool has_variable_window) {
  TVM_FFI_CHECK(window_left >= -1 && window_right >= -1,
                "window_left and window_right must be at least -1");
  if (has_variable_window) {
    TVM_FFI_CHECK(window_left == -1 && window_right == -1,
                  "VariableWindow cannot be combined with fixed window bounds");
    return;
  }
  if (is_causal) {
    TVM_FFI_CHECK(window_right == -1 || window_right == 0,
                  "causal attention requires window_right to be -1 or 0");
  } else {
    TVM_FFI_CHECK((window_left == -1) == (window_right == -1),
                  "non-causal attention requires window_left and window_right to both be -1 or "
                  "both be >= 0");
  }
}

inline bool fixedWindowBinds(bool is_causal, int64_t max_kv_len, int64_t window_left,
                             int64_t window_right) {
  bool const left_binds = window_left >= 0 && max_kv_len > window_left + 1;
  bool const right_binds = !is_causal && window_right >= 0 && max_kv_len > window_right + 1;
  return left_binds || right_binds;
}

class TllmGenFmhaRunnerCache {
 public:
  using Key = std::tuple<int, Data_type, Data_type, Data_type, Data_type, int, int, int, int>;

  static std::shared_ptr<TllmGenFmhaRunner> get(Data_type q_data_type, Data_type k_data_type,
                                                Data_type v_data_type, Data_type o_data_type,
                                                int num_elts_sage_q = 0, int num_elts_sage_k = 0,
                                                int num_elts_sage_p = 0, int num_elts_sage_v = 0) {
    static std::unordered_map<Key, std::shared_ptr<TllmGenFmhaRunner>, KeyHash> cache;
    static std::mutex cache_mutex;
    int device_id = 0;
    FLASHINFER_CUDA_CHECK(cudaGetDevice(&device_id));
    Key key = std::make_tuple(device_id, q_data_type, k_data_type, v_data_type, o_data_type,
                              num_elts_sage_q, num_elts_sage_k, num_elts_sage_p, num_elts_sage_v);

    std::lock_guard<std::mutex> lock(cache_mutex);
    auto it = cache.find(key);
    if (it != cache.end()) {
      return it->second;
    } else {
      auto runner = std::make_shared<TllmGenFmhaRunner>(
          q_data_type, k_data_type, v_data_type, o_data_type, num_elts_sage_q, num_elts_sage_k,
          num_elts_sage_p, num_elts_sage_v);
      cache.emplace(key, runner);
      return runner;
    }
  }

 private:
  struct KeyHash {
    std::size_t operator()(const Key& k) const {
      return std::hash<int>()(std::get<0>(k)) ^
             (std::hash<int>()(static_cast<int>(std::get<1>(k))) << 1) ^
             (std::hash<int>()(static_cast<int>(std::get<2>(k))) << 2) ^
             (std::hash<int>()(static_cast<int>(std::get<3>(k))) << 3) ^
             (std::hash<int>()(static_cast<int>(std::get<4>(k))) << 4) ^
             (std::hash<int>()(std::get<5>(k)) << 5) ^ (std::hash<int>()(std::get<6>(k)) << 6) ^
             (std::hash<int>()(std::get<7>(k)) << 7) ^ (std::hash<int>()(std::get<8>(k)) << 8);
    }
  };
};

struct SparseKvPoolRows {
  int64_t k = 0;
  int64_t v = 0;
  int64_t sliding_window = 0;
};

void trtllm_paged_attention_launcher(
    void* out, void* out_scale_factor, void* query, void* key_cache, void* value_cache,
    void* workspace_buffer, void* multi_ctas_kv_counter_buffer, int64_t multi_ctas_kv_counter_size,
    int* block_tables, const void* k_block_scales_ptr, const void* v_block_scales_ptr,
    int* seq_lens, int* cum_seq_lens_q, int* cum_seq_lens_kv, float* attention_sinks, float* lse,
    Data_type q_data_type, Data_type kv_data_type, Data_type o_data_type,
    TllmPagedAttentionMode mode, int64_t batch_size, int64_t max_q_len, int64_t max_kv_len,
    int64_t num_pages_in_mem_pool, int64_t num_qo_heads, int64_t num_kv_heads, int64_t head_dim_qk,
    int64_t head_dim_vo, int64_t page_size, int64_t q_stride_tokens, int64_t q_stride_heads,
    int64_t kv_stride_keys_values, int64_t kv_stride_heads, int64_t kv_stride_batch,
    int64_t max_num_blocks_per_seq, double bmm1_scale, double bmm2_scale,
    const float* bmm1_scale_log2_ptr, const float* bmm2_scale_ptr, double o_sf_scale,
    int64_t o_sf_vec_size, int64_t o_sf_start_index, int64_t window_left, int64_t window_right,
    int64_t sum_seq_q, int* variable_window_token_starts, int* variable_window_token_ends,
    int64_t sparse_mla_top_k, void* sliding_window_kv_pool, int* sparse_mla_top_k_lens,
    bool has_sliding_window_kv_pool, SparseKvPoolRows sparse_kv_pool_rows,
    float skip_softmax_threshold_scale_factor, bool skips_softmax, bool uses_shared_paged_kv_idx,
    bool enable_block_sparse_attention, int64_t sm_count, bool enable_pdl, int64_t workspace_size,
    int64_t k_sf_stride_heads, int64_t k_sf_stride_batch, int64_t v_sf_stride_heads,
    int64_t v_sf_stride_batch, bool is_causal, int64_t lse_stride_tokens, int64_t lse_stride_heads,
    double lse_scale, int64_t bf16q_fp8kv_transform_mode, bool use_fp16_softmax,
    bool uses_spcompress, float const* dsv4_inv_rope_cos_sin_cache, float* dsv4_output_scale,
    int64_t dsv4_scale_buf_m, cudaStream_t stream) {
  TVM_FFI_CHECK(
      (variable_window_token_starts == nullptr) == (variable_window_token_ends == nullptr),
      "variable window starts and ends must be provided together");
  validateTrtllmGenWindowConfig(is_causal, window_left, window_right,
                                variable_window_token_starts != nullptr);
  // Keep the public FFI's backward-compatible causal convention at the launcher boundary. A
  // sliding-window cubin requires a complete pair even though callers may omit the causal right
  // bound.
  if (is_causal && window_left >= 0 && window_right == -1) {
    window_right = 0;
  }
  if (num_qo_heads % num_kv_heads != 0) {
    std::ostringstream err_msg;
    err_msg << "num_qo_heads must be a multiple of num_kv_heads, got num_kv_heads: " << num_kv_heads
            << " and num_qo_heads: " << num_qo_heads;
    FLASHINFER_ERROR(err_msg.str());
  }

  // For paged attention, K and V have the same dtype (kv_data_type).
  auto fmha_runner =
      TllmGenFmhaRunnerCache::get(q_data_type, kv_data_type, kv_data_type, o_data_type);
  TllmGenFmhaRunnerParams runner_params{};
  TVM_FFI_ICHECK(bf16q_fp8kv_transform_mode >= 0 && bf16q_fp8kv_transform_mode <= 2)
      << "bf16q_fp8kv_transform_mode must be 0, 1, or 2";
  auto const transform_mode = static_cast<Bf16QFp8KvTransformMode>(bf16q_fp8kv_transform_mode);
  if (transform_mode != Bf16QFp8KvTransformMode::Full) {
    TVM_FFI_ICHECK(
        mode == TllmPagedAttentionMode::ForGen && q_data_type == Data_type::DATA_TYPE_BF16 &&
        kv_data_type == Data_type::DATA_TYPE_E4M3 && o_data_type == Data_type::DATA_TYPE_BF16)
        << "bf16q_fp8kv_transform_mode is only supported for BF16 query, FP8 E4M3 KV, "
           "BF16 output decode";
  }
  runner_params.mBf16QFp8KvTransformMode = transform_mode;

  // Common params
  runner_params.qPtr = query;
  runner_params.kPtr = key_cache;
  runner_params.vPtr = value_cache;
  runner_params.slidingWindowKvPoolPtr = sliding_window_kv_pool;
  runner_params.kvPageIdxPtr = block_tables;
  runner_params.kSfBasePtr = k_block_scales_ptr;
  runner_params.vSfBasePtr = v_block_scales_ptr;
  runner_params.seqLensKvPtr = seq_lens;
  runner_params.oPtr = out;
  runner_params.mHeadDimQk = head_dim_qk;
  runner_params.mHeadDimV = head_dim_vo;
  runner_params.mNumHeadsQ = num_qo_heads;
  runner_params.mNumHeadsKv = num_kv_heads;
  runner_params.mNumHeadsQPerKv = num_qo_heads / num_kv_heads;
  runner_params.mBatchSize = batch_size;
  runner_params.mMaxSeqLenKv = max_kv_len;
  runner_params.mMaxNumPagesPerSeqKv = max_num_blocks_per_seq;
  runner_params.mNumTokensPerPage = page_size;
  runner_params.mQkvLayout = QkvLayout::PagedKv;
  runner_params.mMultiProcessorCount = sm_count;
  runner_params.qStrideTokens = q_stride_tokens;
  runner_params.qStrideHeads = q_stride_heads;
  runner_params.kStrideKeysValues = kv_stride_keys_values;
  runner_params.kStrideHeads = kv_stride_heads;
  runner_params.kStrideBatch = kv_stride_batch;
  runner_params.vStrideKeysValues = kv_stride_keys_values;
  runner_params.vStrideHeads = kv_stride_heads;
  runner_params.vStrideBatch = kv_stride_batch;
  runner_params.kSfStrideHeads = k_sf_stride_heads;
  runner_params.kSfStrideBatch = k_sf_stride_batch;
  runner_params.vSfStrideHeads = v_sf_stride_heads;
  runner_params.vSfStrideBatch = v_sf_stride_batch;
  runner_params.mNumPagesInMemPool = num_pages_in_mem_pool;
  runner_params.mSparseKvNumRowsK = sparse_kv_pool_rows.k;
  runner_params.mSparseKvNumRowsV = sparse_kv_pool_rows.v;
  runner_params.mSlidingWindowKvPoolNumRows = sparse_kv_pool_rows.sliding_window;
  runner_params.stream = stream;
  // the scaleSoftmaxLog2Ptr and outputScalePtr have higher priority than the scaleSoftmaxLog2 and
  // outputScale. if they are not nullptr, then scaleSoftmaxLog2 and outputScale will be ignored
  runner_params.outputScale = bmm2_scale;
  runner_params.outputScalePtr = bmm2_scale_ptr;
  runner_params.mScaleSfKv = 1.0f;  // which should be fused into bmm1_scale(k)/bmm2_scale(v/o)
  runner_params.kvSfScalePtr = nullptr;
  runner_params.scaleSoftmaxLog2 = bmm1_scale * flashinfer::math::log2e_d;
  runner_params.scaleSoftmaxLog2Ptr = bmm1_scale_log2_ptr;
  runner_params.oSfPtr = out_scale_factor;
  runner_params.dsv4InvRopeCosSinCachePtr = dsv4_inv_rope_cos_sin_cache;
  runner_params.dsv4OScalePtr = dsv4_output_scale;
  runner_params.mDsv4ScaleBufM = dsv4_scale_buf_m;
  runner_params.mFusesDsv4InvRopeFp8Quant = dsv4_inv_rope_cos_sin_cache != nullptr;
  runner_params.mSfStartTokenIdx = o_sf_start_index;
  runner_params.mScaleSfO = o_sf_scale;
  TVM_FFI_ICHECK(o_sf_vec_size == 16 || o_sf_vec_size == -1)
      << "Only support o_sf_vec_size == 16 or -1(not used)";
  // FlashInfer does not expose chunked attention; zero disables it. The downstream chunked paths
  // remain for parity with upstream TRT-LLM.
  runner_params.mChunkedAttentionSize = 0;
  runner_params.mLeftSlidingWindow = window_left;
  runner_params.mRightSlidingWindow = window_right;
  runner_params.variableWindowTokenStartsPtr = variable_window_token_starts;
  runner_params.variableWindowTokenEndsPtr = variable_window_token_ends;
  runner_params.mMaxSeqLenQ = max_q_len;
  runner_params.mSumOfSeqLensQ = sum_seq_q;
  runner_params.mUsesSharedPagedKvIdx = uses_shared_paged_kv_idx;
  runner_params.ptrAttentionSinks = attention_sinks;
  runner_params.enable_pdl = enable_pdl;

  // Block-sparse attention: per-KV-head page tables ([numHeadsKv, batchSize, maxNumPagesPerSeq])
  // and sequence lengths ([numHeadsKv, batchSize]). Runtime flag of the generation-phase
  // paged-KV kernels; the sparse pages must be packed densely at the front of each row.
  runner_params.mUseBlockSparseAttention = enable_block_sparse_attention;
  if (enable_block_sparse_attention) {
    TVM_FFI_CHECK(mode == TllmPagedAttentionMode::ForGen,
                  "block-sparse attention only supports the generation (decode) phase");
    TVM_FFI_CHECK(window_left == -1, "block-sparse attention does not support sliding window");
    TVM_FFI_CHECK(sparse_mla_top_k <= 0,
                  "block-sparse attention cannot be combined with sparse MLA");
    TVM_FFI_CHECK(!skips_softmax,
                  "block-sparse attention does not support skipping softmax when possible");
    // TODO: the kernels also support the non-shared (TRT-LLM) paged-KV index layout with shape
    // [numHeadsKv, batchSize, 2, maxNumPagesPerSeq]; expose it when needed.
    TVM_FFI_CHECK(uses_shared_paged_kv_idx,
                  "block-sparse attention currently requires the shared paged-KV index layout");
  }

  // The sparse MLA parameters.
  runner_params.mSparseMlaType =
      sparse_mla_top_k <= 0
          ? TrtllmGenSparseMlaType::None
          : (sparse_mla_top_k_lens != nullptr ? TrtllmGenSparseMlaType::DynamicTokenSparse
                                              : TrtllmGenSparseMlaType::StaticTokenSparse);
  runner_params.mSparseMlaTopK = sparse_mla_top_k;
  bool const is_mla_decode = runner_params.isMla();
  runner_params.sparseMlaTopKLensPtr = sparse_mla_top_k_lens;
  runner_params.mHasSlidingWindowKvPool = has_sliding_window_kv_pool;
  // Static token-sparse MQA: one-token pages and one CTA per query token holding all its heads.
  // Only the decode entry point passes a top-k, so token-sparse always runs the generation kernels
  // (one query token per request); prefill tokens can use it as one-token requests.
  // The sparse kernels address K/V without a head stride, so they take one KV head.
  bool const is_sparse_mqa = runner_params.isSparseMqa() && sparse_mla_top_k_lens == nullptr &&
                             page_size == 1 && num_kv_heads == 1 && num_qo_heads <= 128;
  TVM_FFI_ICHECK(is_mla_decode || is_sparse_mqa || sparse_mla_top_k <= 0)
      << "Token-sparse attention supports MLA decode, or MQA decode with one KV head, page "
         "size 1, no top-k lengths and at most 128 query heads";

  AlignedAllocator float_allocator(workspace_buffer, workspace_size);
  if (mode == TllmPagedAttentionMode::Context) {
    if (variable_window_token_starts != nullptr) {
      runner_params.mMaskType = TrtllmGenAttentionMaskType::VariableWindow;
    } else if (fixedWindowBinds(is_causal, max_kv_len, window_left, window_right)) {
      runner_params.mMaskType = TrtllmGenAttentionMaskType::SlidingOrChunkedCausal;
    } else {
      runner_params.mMaskType =
          is_causal ? TrtllmGenAttentionMaskType::Causal : TrtllmGenAttentionMaskType::Dense;
    }
    runner_params.mKernelType = FmhaKernelType::Context;
    // On SM103 the persistent paged-context kernels can deadlock when one CTA processes more than
    // one tile (grid > #SMs): compute-sanitizer synccheck reports "Missing wait" on the softmax
    // warpgroup barriers at tile transitions, and serving workloads hang in this kernel. The
    // static scheduler (one tile per CTA) selects the matching *StaticContext kernel, gives
    // bit-identical outputs and has no measurable cost on real prefill batches. See #9700.
    runner_params.mTileScheduler =
        fmha_runner->smVersion() == kSM_103 ? TileScheduler::Static : TileScheduler::Persistent;
    runner_params.mMultiCtasKvMode = false;

    runner_params.cumSeqLensQPtr = cum_seq_lens_q;
    runner_params.cumSeqLensKvPtr = cum_seq_lens_kv;

    // With a few query tokens and small KV, context schedules one CTA per query head.
    // Grouping query tokens and heads in the generation kernel avoids those mostly
    // empty tiles. Retain the context workspace contract (no split-KV scratch or
    // counters are needed) and keep all query rows together in the initial tile.
    bool const use_tiny_gqa_generation =
        fmha_runner->smVersion() == kSM_103 && q_data_type == kv_data_type &&
        (q_data_type == DATA_TYPE_BF16 || q_data_type == DATA_TYPE_E4M3) &&
        o_data_type == DATA_TYPE_BF16 && batch_size >= 4 && batch_size <= 256 && max_q_len >= 1 &&
        max_q_len <= 3 && sum_seq_q == max_q_len * batch_size && max_kv_len >= 1 &&
        max_kv_len <= 32 && num_qo_heads == 16 && num_kv_heads == 1 && head_dim_qk == 128 &&
        head_dim_vo == 128 && page_size == 128 && q_stride_tokens == 16 * 128 &&
        q_stride_heads == 128 && kv_stride_keys_values == 128 && kv_stride_heads == 128 * 128 &&
        kv_stride_batch == 2 * 128 * 128 && max_num_blocks_per_seq == 1 &&
        uses_shared_paged_kv_idx && is_causal && window_left == -1 &&
        (window_right == -1 || window_right == 0) && variable_window_token_starts == nullptr &&
        attention_sinks == nullptr && lse == nullptr && k_block_scales_ptr == nullptr &&
        v_block_scales_ptr == nullptr && out_scale_factor == nullptr && !skips_softmax &&
        !use_fp16_softmax && !uses_spcompress;
    if (use_tiny_gqa_generation) {
      runner_params.mKernelType = FmhaKernelType::Generation;
      // Keep the persistent scheduling this path was tuned with (#8736); the SM103 Static
      // override above only targets the paged context kernels (#9700).
      runner_params.mTileScheduler = TileScheduler::Persistent;
      // Keep all query rows in one CTA, including fully masked leading rows.
      runner_params.mKeepGqaGenerationQueryTile = true;
      runner_params.cumSeqLensKvPtr = nullptr;
    }
  } else {
    // Generation.
    // Note that kernel names are still labeled as using a dense mask even when maskType is
    // specified as causal, this is expected for better performance as each CTA will only process
    // one tokenQ in those cases, so dense mask works the same as causal mask.
    runner_params.mMaskType =
        is_mla_decode || is_sparse_mqa
            ? TrtllmGenAttentionMaskType::Dense
            : (fixedWindowBinds(/*is_causal=*/true, max_kv_len, window_left, /*window_right=*/0)
                   ? TrtllmGenAttentionMaskType::SlidingOrChunkedCausal
                   : TrtllmGenAttentionMaskType::Causal);
    runner_params.mKernelType = FmhaKernelType::Generation;
    bool use_multi_block = true;
    runner_params.mTileScheduler =
        use_multi_block ? TileScheduler::Static : TileScheduler::Persistent;
    runner_params.mMultiCtasKvMode = use_multi_block;

    runner_params.cumSeqLensQPtr = cum_seq_lens_q;
    runner_params.cumSeqLensKvPtr = nullptr;

    size_t const counter_bytes =
        getTrtllmGenMultiCtasKvCounterBytes(batch_size, num_qo_heads, sm_count);
    TVM_FFI_CHECK(multi_ctas_kv_counter_buffer != nullptr,
                  "trtllm-gen multi-CTA KV counter buffer must not be null");
    TVM_FFI_CHECK(reinterpret_cast<std::uintptr_t>(multi_ctas_kv_counter_buffer) % 16 == 0,
                  "trtllm-gen multi-CTA KV counter buffer must be 16-byte aligned");
    TVM_FFI_CHECK(static_cast<size_t>(multi_ctas_kv_counter_size) >= counter_bytes,
                  "trtllm-gen multi-CTA KV counter buffer is too small: got " +
                      std::to_string(multi_ctas_kv_counter_size) + " bytes, need " +
                      std::to_string(counter_bytes) + " bytes");
    runner_params.multiCtasKvCounterPtr = reinterpret_cast<int32_t*>(multi_ctas_kv_counter_buffer);
  }

  // Only allocate the softmax stats buffer when LSE is requested. The kernel's write layout is
  // [batchSize, mMaxNumCtasQ, numHeadsQ] float2 elements (see fmhaReduction.cu), where
  // mMaxNumCtasQ = ceil_div(max_q_len, mStepQ) is bounded above by max_q_len for all currently
  // selectable kernels. We use round_up(max_q_len, 256) as a static upper bound on mMaxNumCtasQ:
  //   * For generation kernels with mStepQ == 1 (decode, spec-decoding), this is tight up to a
  //     padding of at most 255 slots per batch/head.
  //   * For context kernels (mStepQ == 64/128), this over-allocates by roughly mStepQ. A tighter
  //     bound would require deferring the allocation until after kernel selection so mStepQ is
  //     known here.
  // TODO: revisit once kernel selection exposes mStepQ ahead of the workspace carve-out.
  if (lse != nullptr) {
    size_t const softmax_slots = static_cast<size_t>(num_qo_heads) *
                                 static_cast<size_t>(batch_size) *
                                 static_cast<size_t>(round_up(max_q_len, int64_t{256}));
    runner_params.softmaxStatsPtr = float_allocator.aligned_alloc<float2>(
        sizeof(float2) * softmax_slots + kTrtllmGenSoftmaxStatsGuardBytes, 16,
        "trtllm_gen_softmax_workspace");
    runner_params.lsePtr = lse;
    runner_params.lseScale = lse_scale;
    runner_params.lseStrideTokens = lse_stride_tokens;
    runner_params.lseStrideHeads = lse_stride_heads;
  }

  if (mode == TllmPagedAttentionMode::ForGen) {
    // scratch takes the rest of the workspace buffer
    runner_params.multiCtasKvScratchPtr =
        float_allocator.aligned_alloc<void>(0, 16, "trtllm_gen_scratch_workspace");
    runner_params.mMultiCtasKvScratchBytes = float_allocator.remaining_space;
  }

  // Params for skipping softmax.
  runner_params.mSkipsSoftmaxWhenPossible = skips_softmax;
  runner_params.mSkipSoftmaxThresholdScaleFactor = skip_softmax_threshold_scale_factor;

  // Cubin-variant selectors (FP16 softmax accumulator, sparse compression).
  runner_params.mUseFp16Softmax = use_fp16_softmax;
  runner_params.mUsesSpcompress = uses_spcompress;

  auto [foundKernels, kinfo] = fmha_runner->isSupportedWithInfo(runner_params);
  if (!foundKernels) {
    std::ostringstream err_msg;
    err_msg << "Missing TRTLLM-GEN kernel ("
            << (mode == TllmPagedAttentionMode::Context ? "context" : "decode") << "): " << kinfo;
    FLASHINFER_ERROR(err_msg.str());
  }

  fmha_runner->run(runner_params);
}

inline Data_type dl_dtype_to_tllm_data_type(const DLDataType dtype) {
  if (dtype == dl_float32) {
    return Data_type::DATA_TYPE_FP32;
  } else if (dtype == dl_float16) {
    return Data_type::DATA_TYPE_FP16;
  } else if (dtype == dl_bfloat16) {
    return Data_type::DATA_TYPE_BF16;
  } else if (dtype == dl_float8_e4m3fn) {
    return Data_type::DATA_TYPE_E4M3;
  } else if (dtype == dl_float8_e5m2) {
    return Data_type::DATA_TYPE_E5M2;
  } else if (dtype == dl_int8) {
    return Data_type::DATA_TYPE_INT8;
  } else if (dtype == dl_uint8) {
    // fp4 tensor is not supported in torch and use uint8_t as container.
    return Data_type::DATA_TYPE_E2M1;
  }
  return Data_type::DATA_TYPE_UNKNOWN;
}

inline bool is_4bit(Data_type data_type) { return data_type == Data_type::DATA_TYPE_E2M1; }

inline Data_type parse_tllm_data_type(std::string const& dtype_str) {
  if (dtype_str == "fp32") {
    return Data_type::DATA_TYPE_FP32;
  } else if (dtype_str == "fp16") {
    return Data_type::DATA_TYPE_FP16;
  } else if (dtype_str == "bf16") {
    return Data_type::DATA_TYPE_BF16;
  } else if (dtype_str == "e4m3") {
    return Data_type::DATA_TYPE_E4M3;
  } else if (dtype_str == "e5m2") {
    return Data_type::DATA_TYPE_E5M2;
  } else if (dtype_str == "int8") {
    return Data_type::DATA_TYPE_INT8;
  } else if (dtype_str == "e2m1") {
    return Data_type::DATA_TYPE_E2M1;
  }
  return Data_type::DATA_TYPE_UNKNOWN;
}

// Metadata-only availability probe mirroring trtllm_paged_attention_launcher and
// trtllm_ragged_attention_launcher. Never allocates GPU tensors, downloads cubins, or launches
// kernels; returns [supported (bool), info (str)].
ffi::Array<ffi::Any> trtllm_fmha_is_supported(
    int64_t device_id, int64_t phase, ffi::String q_dtype_str, ffi::String k_dtype_str,
    ffi::String v_dtype_str, ffi::String o_dtype_str, int64_t head_dim_qk, int64_t head_dim_v,
    int64_t qkv_layout, int64_t page_size, int64_t num_qo_heads, int64_t num_kv_heads,
    int64_t mask_type, int64_t max_q_len, int64_t max_kv_len, int64_t batch_size, int64_t sm_count,
    int64_t sparse_mla_type, int64_t sparse_mla_top_k, bool skips_softmax,
    int64_t bf16q_fp8kv_transform_mode, bool use_fp16_softmax, bool uses_spcompress,
    bool uses_shared_paged_kv_idx, int64_t window_left, int64_t window_right) {
  auto unsupported = [](std::string const& reason) {
    return ffi::Array<ffi::Any>{false, ffi::String(reason)};
  };

  if (device_id < 0 || device_id > INT_MAX) {
    return unsupported("device_id must be a non-negative int32 value");
  }
  if (phase != 0 && phase != 1) {
    return unsupported("phase must be 0 (context) or 1 (decode)");
  }
  if (qkv_layout != static_cast<int64_t>(QkvLayout::SeparateQkv) &&
      qkv_layout != static_cast<int64_t>(QkvLayout::PagedKv)) {
    return unsupported("qkv_layout must be SeparateQkv (0) or PagedKv (2)");
  }
  if (phase == 1 && qkv_layout != static_cast<int64_t>(QkvLayout::PagedKv)) {
    return unsupported("trtllm-gen decode requires PagedKv layout");
  }
  if (mask_type != static_cast<int64_t>(TrtllmGenAttentionMaskType::Dense) &&
      mask_type != static_cast<int64_t>(TrtllmGenAttentionMaskType::Causal) &&
      mask_type != static_cast<int64_t>(TrtllmGenAttentionMaskType::SlidingOrChunkedCausal) &&
      mask_type != static_cast<int64_t>(TrtllmGenAttentionMaskType::VariableWindow)) {
    return unsupported("Unsupported attention mask type");
  }
  if (mask_type == static_cast<int64_t>(TrtllmGenAttentionMaskType::SlidingOrChunkedCausal) &&
      (window_left < 0 || window_right < 0)) {
    return unsupported(
        "SlidingOrChunkedCausal mask requires non-negative window_left and window_right");
  }
  if (page_size < 0 || page_size > INT_MAX || sparse_mla_top_k < 0 || sparse_mla_top_k > INT_MAX ||
      window_left < -1 || window_left > INT_MAX || window_right < -1 || window_right > INT_MAX) {
    return unsupported("Query parameters out of int32 range");
  }
  if (bf16q_fp8kv_transform_mode < 0 || bf16q_fp8kv_transform_mode > 2) {
    return unsupported("bf16q_fp8kv_transform_mode must be 0, 1, or 2");
  }
  if (sparse_mla_type < 0 || sparse_mla_type > 2) {
    return unsupported("sparse_mla_type must be 0, 1, or 2");
  }
  for (auto value : {head_dim_qk, head_dim_v, num_qo_heads, num_kv_heads, max_q_len, max_kv_len,
                     batch_size, sm_count}) {
    if (value <= 0 || value > INT_MAX) {
      return unsupported("Attention dimensions and sizes must be positive int32 values");
    }
  }
  if (num_qo_heads % num_kv_heads != 0) {
    return unsupported("num_qo_heads must be a multiple of num_kv_heads");
  }

  Data_type const q_data_type = parse_tllm_data_type(std::string(q_dtype_str));
  Data_type const k_data_type = parse_tllm_data_type(std::string(k_dtype_str));
  Data_type const v_data_type = parse_tllm_data_type(std::string(v_dtype_str));
  Data_type const o_data_type = parse_tllm_data_type(std::string(o_dtype_str));

  if (q_data_type != Data_type::DATA_TYPE_E4M3 && q_data_type != Data_type::DATA_TYPE_FP16 &&
      q_data_type != Data_type::DATA_TYPE_BF16 && q_data_type != Data_type::DATA_TYPE_INT8) {
    return unsupported("Unsupported Q data type: " + std::string(q_dtype_str));
  }
  if (k_data_type != Data_type::DATA_TYPE_E4M3 && k_data_type != Data_type::DATA_TYPE_E2M1 &&
      k_data_type != Data_type::DATA_TYPE_FP16 && k_data_type != Data_type::DATA_TYPE_BF16 &&
      k_data_type != Data_type::DATA_TYPE_INT8) {
    return unsupported("Unsupported K data type: " + std::string(k_dtype_str));
  }
  if (v_data_type != Data_type::DATA_TYPE_E4M3 && v_data_type != Data_type::DATA_TYPE_E2M1 &&
      v_data_type != Data_type::DATA_TYPE_FP16 && v_data_type != Data_type::DATA_TYPE_BF16) {
    return unsupported("Unsupported V data type: " + std::string(v_dtype_str));
  }
  if (o_data_type != Data_type::DATA_TYPE_E4M3 && o_data_type != Data_type::DATA_TYPE_FP16 &&
      o_data_type != Data_type::DATA_TYPE_BF16 && o_data_type != Data_type::DATA_TYPE_E2M1) {
    return unsupported("Unsupported Output data type: " + std::string(o_dtype_str));
  }
  if (qkv_layout == static_cast<int64_t>(QkvLayout::PagedKv) && k_data_type != v_data_type) {
    return unsupported("Paged KV attention requires matching K and V data types");
  }

  auto const transform_mode = static_cast<Bf16QFp8KvTransformMode>(bf16q_fp8kv_transform_mode);
  if (transform_mode != Bf16QFp8KvTransformMode::Full) {
    if (!(phase == 1 && q_data_type == Data_type::DATA_TYPE_BF16 &&
          k_data_type == Data_type::DATA_TYPE_E4M3 && v_data_type == Data_type::DATA_TYPE_E4M3 &&
          o_data_type == Data_type::DATA_TYPE_BF16)) {
      return unsupported(
          "bf16q_fp8kv_transform_mode is only supported for BF16 query, FP8 E4M3 KV, "
          "BF16 output decode");
    }
  }

  ffi::CUDADeviceGuard device_guard(static_cast<int>(device_id));
  int const sm = getSMVersion();
  if (sm != kSM_100 && sm != kSM_103 && sm != kSM_107) {
    return unsupported("trtllm-gen FMHA requires SM100, SM103, or SM107");
  }
  if ((use_fp16_softmax || uses_spcompress) && sm != kSM_107) {
    return unsupported("use_fp16_softmax and uses_spcompress are only supported on SM107");
  }

  auto fmha_runner =
      TllmGenFmhaRunnerCache::get(q_data_type, k_data_type, v_data_type, o_data_type);

  TllmGenFmhaRunnerParams runner_params{};
  runner_params.mHeadDimQk = static_cast<int>(head_dim_qk);
  runner_params.mHeadDimV = static_cast<int>(head_dim_v);
  runner_params.mNumHeadsQ = static_cast<int>(num_qo_heads);
  runner_params.mNumHeadsKv = static_cast<int>(num_kv_heads);
  runner_params.mNumHeadsQPerKv = static_cast<int>(num_qo_heads / num_kv_heads);
  runner_params.mBatchSize = static_cast<int>(batch_size);
  runner_params.mMaxSeqLenQ = static_cast<int>(max_q_len);
  runner_params.mMaxSeqLenKv = static_cast<int>(max_kv_len);
  runner_params.mQkvLayout = static_cast<QkvLayout>(qkv_layout);
  runner_params.mNumTokensPerPage =
      qkv_layout == static_cast<int64_t>(QkvLayout::PagedKv) ? static_cast<int>(page_size) : 0;
  runner_params.mMultiProcessorCount = static_cast<int>(sm_count);
  runner_params.mChunkedAttentionSize = 0;
  runner_params.mLeftSlidingWindow = static_cast<int>(window_left);
  runner_params.mRightSlidingWindow = static_cast<int>(window_right);
  runner_params.mUsesSharedPagedKvIdx = uses_shared_paged_kv_idx;
  runner_params.mSparseMlaType = static_cast<TrtllmGenSparseMlaType>(sparse_mla_type);
  runner_params.mSparseMlaTopK = static_cast<int>(sparse_mla_top_k);
  runner_params.mSkipsSoftmaxWhenPossible = skips_softmax;
  runner_params.mBf16QFp8KvTransformMode = transform_mode;
  runner_params.mUseFp16Softmax = use_fp16_softmax;
  runner_params.mUsesSpcompress = uses_spcompress;

  bool const is_mla = runner_params.isMla();
  bool const is_sparse_mqa =
      runner_params.isSparseMqa() &&
      runner_params.mSparseMlaType == TrtllmGenSparseMlaType::StaticTokenSparse && page_size == 1 &&
      num_kv_heads == 1 && num_qo_heads <= 128 && batch_size <= 65535;
  if (sparse_mla_top_k > 0 && !is_mla && !is_sparse_mqa) {
    return unsupported(
        "Token-sparse attention supports MLA decode, or MQA decode with one KV head, "
        "page size 1, at most 128 query heads, and batch_size <= 65535");
  }

  if (phase == 0) {
    runner_params.mKernelType = FmhaKernelType::Context;
    runner_params.mTileScheduler =
        fmha_runner->smVersion() == kSM_103 ? TileScheduler::Static : TileScheduler::Persistent;
    runner_params.mMultiCtasKvMode = false;
    runner_params.mMaskType = static_cast<TrtllmGenAttentionMaskType>(mask_type);
  } else {
    runner_params.mKernelType = FmhaKernelType::Generation;
    runner_params.mTileScheduler = TileScheduler::Static;
    runner_params.mMultiCtasKvMode = true;
    runner_params.mMaskType = (is_mla || is_sparse_mqa)
                                  ? TrtllmGenAttentionMaskType::Dense
                                  : static_cast<TrtllmGenAttentionMaskType>(mask_type);
  }

  auto [foundKernels, kinfo] = fmha_runner->isSupportedWithInfo(runner_params);
  return ffi::Array<ffi::Any>{foundKernels, ffi::String(kinfo)};
}

// Private planned-MLA query. These are the selection inputs of the dense MLA decode launcher;
// no tensor data, workspace allocation, cubin loading, or kernel launch is needed.
int64_t mla_plan_head_divisor(TensorView workspace, bool is_fp8, int64_t batch_size,
                              int64_t max_q_len, int64_t max_kv_len, int64_t num_heads,
                              int64_t head_dim_qk, int64_t head_dim_vo, int64_t page_size,
                              int64_t sm_count) {
  CHECK_CUDA(workspace);
  for (auto value : {batch_size, max_q_len, max_kv_len, num_heads, sm_count}) {
    TVM_FFI_ICHECK(value > 0 && value <= INT_MAX)
        << "MLA planning dimensions must be positive int32 values";
  }
  TVM_FFI_ICHECK((head_dim_qk == 576 && head_dim_vo == 512) ||
                 (head_dim_qk == 320 && head_dim_vo == 256))
      << "The head-divisibility query requires MLA head dimensions";
  TVM_FFI_ICHECK(page_size == 32 || page_size == 64);
  ffi::CUDADeviceGuard device_guard(workspace.device().device_id);
  auto const dtype = is_fp8 ? Data_type::DATA_TYPE_E4M3 : Data_type::DATA_TYPE_BF16;
  auto runner = TllmGenFmhaRunnerCache::get(dtype, dtype, dtype, Data_type::DATA_TYPE_BF16);
  TllmGenFmhaRunnerParams params{};
  params.mHeadDimQk = head_dim_qk;
  params.mHeadDimV = head_dim_vo;
  params.mNumHeadsQ = num_heads;
  params.mNumHeadsKv = 1;
  params.mNumHeadsQPerKv = num_heads;
  params.mBatchSize = batch_size;
  params.mMaxSeqLenQ = max_q_len;
  params.mMaxSeqLenKv = max_kv_len;
  params.mNumTokensPerPage = page_size;
  params.mQkvLayout = QkvLayout::PagedKv;
  params.mMultiProcessorCount = sm_count;
  params.mLeftSlidingWindow = -1;
  params.mRightSlidingWindow = -1;
  params.mChunkedAttentionSize = 0;
  params.mUsesSharedPagedKvIdx = true;
  params.mMaskType = TrtllmGenAttentionMaskType::Dense;
  params.mKernelType = FmhaKernelType::Generation;
  params.mTileScheduler = TileScheduler::Static;
  params.mMultiCtasKvMode = true;
  // Other cubin selectors are zero, matching the planned adapter: no sparse MLA,
  // BF16/FP8 transform, skip-softmax, FP16 softmax, sparse compression, or fused DSv4 output.
  return runner->getMlaInitialHeadDivisor(params);
}

void trtllm_paged_attention_decode(
    TensorView out, Optional<TensorView> out_scale_factor, TensorView query, TensorView key_cache,
    TensorView value_cache, TensorView workspace_buffer, TensorView multi_ctas_kv_counter_buffer,
    TensorView block_tables, TensorView seq_lens, int64_t max_q_len, int64_t max_kv_len,
    Variant<double, ffi::Tensor> bmm1_scale, Variant<double, ffi::Tensor> bmm2_scale,
    double o_sf_scale, int64_t o_sf_vec_size, int64_t o_sf_start_index, int64_t batch_size,
    int64_t window_left, int64_t sparse_mla_top_k, int64_t sm_count, bool enable_pdl,
    int64_t workspace_size, Optional<TensorView> attention_sinks,
    Optional<TensorView> cum_seq_lens_q, Optional<TensorView> key_block_scales,
    Optional<TensorView> value_block_scales, Optional<float> skip_softmax_threshold_scale_factor,
    Optional<bool> uses_shared_paged_kv_idx, Optional<TensorView> lse, double lse_scale,
    int64_t lse_stride_tokens, int64_t lse_stride_heads, bool enable_block_sparse_attention,
    Optional<TensorView> sparse_mla_top_k_lens, int64_t bf16q_fp8kv_transform_mode,
    Optional<bool> use_fp16_softmax) {
  auto q_data_type = dl_dtype_to_tllm_data_type(query.dtype());
  auto kv_data_type = dl_dtype_to_tllm_data_type(key_cache.dtype());
  TVM_FFI_ICHECK_EQ(key_cache.ndim(), value_cache.ndim());
  for (int i = 0; i < key_cache.ndim(); i++) {
    TVM_FFI_ICHECK_EQ(key_cache.size(i), value_cache.size(i));
  }
  auto o_data_type = dl_dtype_to_tllm_data_type(out.dtype());
  int sum_seq_q = query.size(0);
  int num_qo_heads = query.size(1);
  // the cum_seq_lens_q is optional, and can be nullptr when all sequences have the same query
  // length
  int* cum_seq_lens_q_ptr =
      cum_seq_lens_q.has_value() ? static_cast<int*>(cum_seq_lens_q.value().data_ptr()) : nullptr;
  // Multiply by two for FP4 tensor as it is stored as UINT8 dtype. Assume the dim is even.
  int head_dim_k = is_4bit(kv_data_type) ? key_cache.size(-1) * 2 : key_cache.size(-1);
  int head_dim_q = is_4bit(q_data_type) ? query.size(-1) * 2 : query.size(-1);
  int head_dim_v = is_4bit(kv_data_type) ? value_cache.size(-1) * 2 : value_cache.size(-1);
  int head_dim_o = is_4bit(o_data_type) ? out.size(-1) * 2 : out.size(-1);
  TVM_FFI_ICHECK_EQ(head_dim_k, head_dim_q)
      << "head_dim_k and head_dim_q must be the same, got " << std::to_string(head_dim_k) << " and "
      << std::to_string(head_dim_q);
  TVM_FFI_ICHECK((head_dim_v == 576 && head_dim_o == 512) ||
                 (head_dim_v == 320 && head_dim_o == 256) || head_dim_v == head_dim_o)
      << "head_dim_v and head_dim_o must be the same for non-MLA attention, or equal to (576, 512) "
         "or (320, 256) for MLA attention, got "
      << std::to_string(head_dim_v) << " and " << std::to_string(head_dim_o);
  int max_num_blocks_per_seq = block_tables.size(-1);
  bool is_shared_kv = key_cache.data_ptr() == value_cache.data_ptr();
  int num_pages_in_mem_pool = is_shared_kv ? key_cache.size(0) : key_cache.size(0) * 2;
  bool is_fp4_kv = is_4bit(kv_data_type);
  int stride_idx_factor = is_fp4_kv ? 2 : 1;

  // FlashInfer/vLLM layout -> true; TRT-LLM layout -> false.
  // Default to flashinfer/vLLM layout.
  bool const uses_shared_paged_kv_idx_value = uses_shared_paged_kv_idx.value_or(true);

  // Assume HND layout after Python-side transpose: [..., H, N, D]
  int page_size = key_cache.size(-2);
  int num_kv_heads = key_cache.size(-3);
  int kv_stride_keys_values = key_cache.stride(-2) * stride_idx_factor;  // key/values
  int kv_stride_heads = key_cache.stride(-3) * stride_idx_factor;        // head
  int kv_stride_batch = key_cache.stride(0) * stride_idx_factor;         // batch

  // Query stride: [num_tokens, num_heads, head_dim]
  int q_stride_tokens = query.stride(0);  // stride between tokens
  int q_stride_heads = query.stride(1);   // stride between heads

  // kv block scales
  if (is_fp4_kv) {
    TVM_FFI_ICHECK(key_block_scales.has_value())
        << "key_block_scales must be provided for FP4 kv cache";
    TVM_FFI_ICHECK(value_block_scales.has_value())
        << "value_block_scales must be provided for FP4 kv cache";
  }
  const void* k_block_scales_ptr =
      key_block_scales.has_value() ? key_block_scales.value().data_ptr() : nullptr;
  const void* v_block_scales_ptr =
      value_block_scales.has_value() ? value_block_scales.value().data_ptr() : nullptr;

  // Read actual scale factor strides from the scale tensors (HND layout: [pages, heads, N, D/16]).
  // These are passed separately to the kernel instead of being derived from KV data strides.
  int k_sf_stride_heads = 0, k_sf_stride_batch = 0;
  int v_sf_stride_heads = 0, v_sf_stride_batch = 0;
  if (key_block_scales.has_value()) {
    k_sf_stride_heads = key_block_scales.value().stride(-3);
    k_sf_stride_batch = key_block_scales.value().stride(0);
  }
  if (value_block_scales.has_value()) {
    v_sf_stride_heads = value_block_scales.value().stride(-3);
    v_sf_stride_batch = value_block_scales.value().stride(0);
  }

  const auto stream = get_stream(query.device());
  void* output_sf_ptr =
      out_scale_factor.has_value() ? out_scale_factor.value().data_ptr() : nullptr;

  float* attention_sinks_ptr = nullptr;
  if (attention_sinks.has_value()) {
    TVM_FFI_ICHECK_EQ(attention_sinks.value().dtype(), dl_float32)
        << "attention_sinks must be a float tensor";
    attention_sinks_ptr = static_cast<float*>(attention_sinks.value().data_ptr());
  }
  float* lse_ptr = nullptr;
  if (lse.has_value()) {
    TVM_FFI_ICHECK_EQ(lse.value().dtype(), dl_float32) << "lse must be a float32 tensor";
    TVM_FFI_ICHECK_EQ(lse.value().ndim(), 2) << "lse must be a 2D tensor";
    lse_ptr = static_cast<float*>(lse.value().data_ptr());
  }
  int* sparse_mla_top_k_lens_ptr = nullptr;
  if (sparse_mla_top_k_lens.has_value()) {
    auto const& top_k_lens = sparse_mla_top_k_lens.value();
    TVM_FFI_ICHECK_EQ(top_k_lens.dtype(), dl_int32) << "sparse_mla_top_k_lens must be int32";
    TVM_FFI_ICHECK_EQ(top_k_lens.ndim(), 1)
        << "sparse_mla_top_k_lens must have flattened shape [sumQ]";
    TVM_FFI_ICHECK_EQ(top_k_lens.size(0), sum_seq_q)
        << "sparse_mla_top_k_lens must contain one value per query token";
    TVM_FFI_ICHECK_EQ(top_k_lens.device().device_type, query.device().device_type)
        << "sparse_mla_top_k_lens must be on the same device as query";
    TVM_FFI_ICHECK_EQ(top_k_lens.device().device_id, query.device().device_id)
        << "sparse_mla_top_k_lens must be on the same device as query";
    TVM_FFI_ICHECK(top_k_lens.IsContiguous()) << "sparse_mla_top_k_lens must be contiguous";
    sparse_mla_top_k_lens_ptr = static_cast<int*>(top_k_lens.data_ptr());
  }
  auto maybe_bmm1_scale_value = bmm1_scale.as<double>();
  auto maybe_bmm2_scale_value = bmm2_scale.as<double>();
  auto maybe_bmm1_scale_log2_tensor = bmm1_scale.as<ffi::Tensor>();
  auto maybe_bmm2_scale_tensor = bmm2_scale.as<ffi::Tensor>();
  TVM_FFI_CHECK(maybe_bmm1_scale_value.has_value() || maybe_bmm1_scale_log2_tensor.has_value(),
                "bmm1_scale must be either a double or a tensor");
  TVM_FFI_CHECK(maybe_bmm2_scale_value.has_value() || maybe_bmm2_scale_tensor.has_value(),
                "bmm2_scale must be either a double or a tensor");
  double bmm1_scale_value =
      maybe_bmm1_scale_value.has_value() ? maybe_bmm1_scale_value.value() : 1.0;
  double bmm2_scale_value =
      maybe_bmm2_scale_value.has_value() ? maybe_bmm2_scale_value.value() : 1.0;
  float* bmm1_scale_log2_ptr =
      maybe_bmm1_scale_log2_tensor.has_value()
          ? static_cast<float*>(maybe_bmm1_scale_log2_tensor.value().data_ptr())
          : nullptr;
  float* bmm2_scale_ptr = maybe_bmm2_scale_tensor.has_value()
                              ? static_cast<float*>(maybe_bmm2_scale_tensor.value().data_ptr())
                              : nullptr;

  // If threshold is zero we can fall back to standard attention to reduce overheads.
  float const skip_softmax_threshold_scale_factor_value =
      skip_softmax_threshold_scale_factor.value_or(0.0f);
  bool const skips_softmax = skip_softmax_threshold_scale_factor_value != 0.0f;
  bool const is_single_pool_dynamic_sparse_mla = sparse_mla_top_k_lens_ptr != nullptr &&
                                                 sparse_mla_top_k > 0 && head_dim_q == 512 &&
                                                 head_dim_o == 512;
  if (is_single_pool_dynamic_sparse_mla) {
    TVM_FFI_ICHECK(is_shared_kv) << "Single-pool dynamic sparse MLA requires key_cache and "
                                    "value_cache to have the same data pointer";
  }
  SparseKvPoolRows sparse_kv_pool_rows{};
  if (sparse_mla_top_k > 0) {
    TVM_FFI_ICHECK_EQ(value_cache.stride(0), key_cache.stride(0))
        << "Token-sparse attention requires key_cache and value_cache to have the same page stride";
    int64_t const num_pages_k = key_cache.size(0);
    int64_t const raw_page_size = key_cache.size(-2);
    TVM_FFI_ICHECK(num_pages_k > 0 && raw_page_size > 0)
        << "Token-sparse attention requires non-empty key_cache and positive page size";
    constexpr int64_t kMaxTmaRows = int64_t{1} << 32;
    bool const is_mla_sparse = (head_dim_q == 576 && head_dim_o == 512) ||
                               (head_dim_q == 320 && head_dim_o == 256) ||
                               (head_dim_q == 512 && head_dim_o == 512);
    int64_t num_rows = 0;
    if (is_mla_sparse) {
      int64_t const row_stride_elts = head_dim_q;
      int64_t page_span = 0;
      if (num_pages_k > 1) {
        TVM_FFI_ICHECK(key_cache.stride(0) > 0 &&
                       key_cache.stride(0) <=
                           std::numeric_limits<int64_t>::max() / stride_idx_factor)
            << "Sparse MLA key_cache page stride must be positive and within int64 range";
        int64_t const page_stride_elts = key_cache.stride(0) * stride_idx_factor;
        TVM_FFI_ICHECK((page_stride_elts % row_stride_elts) == 0)
            << "Sparse MLA key_cache page stride must be divisible by the head dimension";
        int64_t const page_coord_stride = page_stride_elts / row_stride_elts;
        TVM_FFI_ICHECK(page_coord_stride <= (kMaxTmaRows - 1) / (num_pages_k - 1))
            << "Sparse MLA KV pool row count exceeds TMA limit 2^32";
        page_span = (num_pages_k - 1) * page_coord_stride;
      }
      int64_t token_span = 0;
      if (raw_page_size > 1) {
        TVM_FFI_ICHECK(key_cache.stride(-2) > 0 &&
                       key_cache.stride(-2) <=
                           std::numeric_limits<int64_t>::max() / stride_idx_factor)
            << "Sparse MLA key_cache token stride must be positive and within int64 range";
        int64_t const token_stride_elts = key_cache.stride(-2) * stride_idx_factor;
        TVM_FFI_ICHECK((token_stride_elts % row_stride_elts) == 0)
            << "Sparse MLA key_cache token stride must be divisible by the head dimension";
        int64_t const token_coord_stride = token_stride_elts / row_stride_elts;
        TVM_FFI_ICHECK(token_coord_stride <= (kMaxTmaRows - 1 - page_span) / (raw_page_size - 1))
            << "Sparse MLA KV pool row count exceeds TMA limit 2^32";
        token_span = (raw_page_size - 1) * token_coord_stride;
      }
      num_rows = page_span + token_span + 1;
    } else {
      TVM_FFI_ICHECK(num_pages_k <= kMaxTmaRows)
          << "Token-sparse attention KV pool row count exceeds TMA limit 2^32";
      num_rows = num_pages_k;
    }
    sparse_kv_pool_rows.k = num_rows;
    sparse_kv_pool_rows.v = num_rows;
    if (is_single_pool_dynamic_sparse_mla) {
      sparse_kv_pool_rows.sliding_window = num_rows;
    }
  }
  bool const use_fp16_softmax_value = use_fp16_softmax.value_or(false);
  // Spcompress is a context-phase cubin variant; decode never selects it.
  bool const uses_spcompress_value = false;

  if (enable_block_sparse_attention) {
    // Block-sparse attention uses per-KV-head page tables and sequence lengths. The kernel
    // indexes both with head-major flat offsets, so the tensors must be contiguous.
    TVM_FFI_ICHECK_EQ(seq_lens.ndim(), 2)
        << "block-sparse attention expects seq_lens of shape [num_kv_heads, batch_size]";
    TVM_FFI_ICHECK_EQ(seq_lens.size(0), num_kv_heads)
        << "block-sparse seq_lens dim 0 must be num_kv_heads";
    TVM_FFI_ICHECK_EQ(seq_lens.size(1), batch_size)
        << "block-sparse seq_lens dim 1 must be batch_size";
    TVM_FFI_ICHECK_EQ(block_tables.ndim(), 3)
        << "block-sparse attention expects block_tables of shape [num_kv_heads, batch_size, "
           "max_num_pages_per_seq]";
    TVM_FFI_ICHECK_EQ(block_tables.size(0), num_kv_heads)
        << "block-sparse block_tables dim 0 must be num_kv_heads";
    TVM_FFI_ICHECK_EQ(block_tables.size(1), batch_size)
        << "block-sparse block_tables dim 1 must be batch_size";
    TVM_FFI_ICHECK(seq_lens.IsContiguous()) << "block-sparse seq_lens must be contiguous";
    TVM_FFI_ICHECK(block_tables.IsContiguous()) << "block-sparse block_tables must be contiguous";
  }

  trtllm_paged_attention_launcher(
      out.data_ptr(), output_sf_ptr, query.data_ptr(), key_cache.data_ptr(), value_cache.data_ptr(),
      workspace_buffer.data_ptr(), multi_ctas_kv_counter_buffer.data_ptr(),
      multi_ctas_kv_counter_buffer.numel() * get_element_size(multi_ctas_kv_counter_buffer),
      static_cast<int*>(block_tables.data_ptr()), k_block_scales_ptr, v_block_scales_ptr,
      static_cast<int*>(seq_lens.data_ptr()), cum_seq_lens_q_ptr,
      /*cum_seq_lens_kv*/ nullptr, attention_sinks_ptr, lse_ptr, q_data_type, kv_data_type,
      o_data_type, TllmPagedAttentionMode::ForGen, batch_size, max_q_len, max_kv_len,
      num_pages_in_mem_pool, num_qo_heads, num_kv_heads, head_dim_q, head_dim_o, page_size,
      q_stride_tokens, q_stride_heads, kv_stride_keys_values, kv_stride_heads, kv_stride_batch,
      max_num_blocks_per_seq, bmm1_scale_value, bmm2_scale_value, bmm1_scale_log2_ptr,
      bmm2_scale_ptr, o_sf_scale, o_sf_vec_size, o_sf_start_index, window_left,
      /*window_right=*/window_left >= 0 ? 0 : -1, sum_seq_q,
      /*variable_window_token_starts=*/nullptr, /*variable_window_token_ends=*/nullptr,
      sparse_mla_top_k,
      /*sliding_window_kv_pool=*/
      is_single_pool_dynamic_sparse_mla ? key_cache.data_ptr() : nullptr, sparse_mla_top_k_lens_ptr,
      /*has_sliding_window_kv_pool=*/is_single_pool_dynamic_sparse_mla, sparse_kv_pool_rows,
      skip_softmax_threshold_scale_factor_value, skips_softmax, uses_shared_paged_kv_idx_value,
      enable_block_sparse_attention, sm_count, enable_pdl, workspace_size, k_sf_stride_heads,
      k_sf_stride_batch, v_sf_stride_heads, v_sf_stride_batch, /*is_causal=*/true,
      lse_stride_tokens, lse_stride_heads, lse_scale, bf16q_fp8kv_transform_mode,
      use_fp16_softmax_value, uses_spcompress_value, /*dsv4_inv_rope_cos_sin_cache=*/nullptr,
      /*dsv4_output_scale=*/nullptr, /*dsv4_scale_buf_m=*/0, stream);
}

void trtllm_paged_attention_context(
    TensorView out, Optional<TensorView> out_scale_factor, TensorView query, TensorView key_cache,
    TensorView value_cache, TensorView workspace_buffer, TensorView multi_ctas_kv_counter_buffer,
    TensorView block_tables, TensorView seq_lens, int64_t max_q_len, int64_t max_kv_len,
    Variant<double, ffi::Tensor> bmm1_scale, Variant<double, ffi::Tensor> bmm2_scale,
    double o_sf_scale, int64_t o_sf_vec_size, int64_t o_sf_start_index, int64_t batch_size,
    int64_t window_left, int64_t window_right, TensorView cum_seq_lens_q,
    TensorView cum_seq_lens_kv, Optional<TensorView> variable_window_token_starts,
    Optional<TensorView> variable_window_token_ends, int64_t sm_count, bool enable_pdl,
    int64_t workspace_size, Optional<TensorView> attention_sinks,
    Optional<TensorView> key_block_scales, Optional<TensorView> value_block_scales,
    Optional<float> skip_softmax_threshold_scale_factor, Optional<bool> uses_shared_paged_kv_idx,
    Optional<bool> use_fp16_softmax, Optional<bool> uses_spcompress, bool is_causal,
    Optional<TensorView> lse, double lse_scale, int64_t lse_stride_tokens,
    int64_t lse_stride_heads) {
  auto q_data_type = dl_dtype_to_tllm_data_type(query.dtype());
  auto kv_data_type = dl_dtype_to_tllm_data_type(key_cache.dtype());
  auto o_data_type = dl_dtype_to_tllm_data_type(out.dtype());
  int num_qo_heads = query.size(1);
  int sum_seq_q = query.size(0);
  // Multiply by two for FP4 tensor as it is stored as UINT8 dtype. Assume the dim is even.
  int head_dim_k = is_4bit(kv_data_type) ? key_cache.size(-1) * 2 : key_cache.size(-1);
  int head_dim_q = is_4bit(q_data_type) ? query.size(-1) * 2 : query.size(-1);
  int head_dim_v = is_4bit(kv_data_type) ? value_cache.size(-1) * 2 : value_cache.size(-1);
  int head_dim_o = is_4bit(o_data_type) ? out.size(-1) * 2 : out.size(-1);
  TVM_FFI_ICHECK_EQ(head_dim_k, head_dim_q)
      << "head_dim_k and head_dim_q must be the same, got " << std::to_string(head_dim_k) << " and "
      << std::to_string(head_dim_q);
  TVM_FFI_ICHECK_EQ(head_dim_v, head_dim_o)
      << "head_dim_v and head_dim_o must be the same, got " << std::to_string(head_dim_v) << " and "
      << std::to_string(head_dim_o);
  int max_num_blocks_per_seq = block_tables.size(-1);
  bool is_shared_kv = key_cache.data_ptr() == value_cache.data_ptr();
  int num_pages_in_mem_pool = is_shared_kv ? key_cache.size(0) : key_cache.size(0) * 2;
  bool is_fp4_kv = is_4bit(kv_data_type);
  int stride_idx_factor = is_fp4_kv ? 2 : 1;

  // FlashInfer/vLLM layout -> true; TRT-LLM layout -> false.
  // Default to flashinfer/vLLM layout.
  bool const uses_shared_paged_kv_idx_value = uses_shared_paged_kv_idx.value_or(true);

  // Assume HND layout after Python-side transpose: [..., H, N, D]
  int page_size = key_cache.size(-2);
  int num_kv_heads = key_cache.size(-3);
  int kv_stride_keys_values = key_cache.stride(-2) * stride_idx_factor;  // key/values
  int kv_stride_heads = key_cache.stride(-3) * stride_idx_factor;        // head
  int kv_stride_batch = key_cache.stride(0) * stride_idx_factor;         // batch

  // Query stride: [num_tokens, num_heads, head_dim]
  int q_stride_tokens = query.stride(0);  // stride between tokens
  int q_stride_heads = query.stride(1);   // stride between heads

  // kv block scales
  if (is_fp4_kv) {
    TVM_FFI_ICHECK(key_block_scales.has_value())
        << "key_block_scales must be provided for FP4 kv cache";
    TVM_FFI_ICHECK(value_block_scales.has_value())
        << "value_block_scales must be provided for FP4 kv cache";
  }
  const void* k_block_scales_ptr =
      key_block_scales.has_value() ? key_block_scales.value().data_ptr() : nullptr;
  const void* v_block_scales_ptr =
      value_block_scales.has_value() ? value_block_scales.value().data_ptr() : nullptr;

  // Read actual scale factor strides from the scale tensors (HND layout: [pages, heads, N, D/16]).
  int k_sf_stride_heads = 0, k_sf_stride_batch = 0;
  int v_sf_stride_heads = 0, v_sf_stride_batch = 0;
  if (key_block_scales.has_value()) {
    k_sf_stride_heads = key_block_scales.value().stride(-3);
    k_sf_stride_batch = key_block_scales.value().stride(0);
  }
  if (value_block_scales.has_value()) {
    v_sf_stride_heads = value_block_scales.value().stride(-3);
    v_sf_stride_batch = value_block_scales.value().stride(0);
  }

  const auto stream = get_stream(query.device());
  void* output_sf_ptr =
      out_scale_factor.has_value() ? out_scale_factor.value().data_ptr() : nullptr;

  float* attention_sinks_ptr = nullptr;
  if (attention_sinks.has_value()) {
    TVM_FFI_ICHECK_EQ(attention_sinks.value().dtype(), dl_float32)
        << "attention_sinks must be a float tensor";
    attention_sinks_ptr = static_cast<float*>(attention_sinks.value().data_ptr());
  }
  float* lse_ptr = nullptr;
  if (lse.has_value()) {
    TVM_FFI_ICHECK_EQ(lse.value().dtype(), dl_float32) << "lse must be a float32 tensor";
    TVM_FFI_ICHECK_EQ(lse.value().ndim(), 2) << "lse must be a 2D tensor";
    lse_ptr = static_cast<float*>(lse.value().data_ptr());
  }

  auto maybe_bmm1_scale_value = bmm1_scale.as<double>();
  auto maybe_bmm2_scale_value = bmm2_scale.as<double>();
  auto maybe_bmm1_scale_log2_tensor = bmm1_scale.as<ffi::Tensor>();
  auto maybe_bmm2_scale_tensor = bmm2_scale.as<ffi::Tensor>();
  TVM_FFI_CHECK(maybe_bmm1_scale_value.has_value() || maybe_bmm1_scale_log2_tensor.has_value(),
                "bmm1_scale must be either a double or a tensor");
  TVM_FFI_CHECK(maybe_bmm2_scale_value.has_value() || maybe_bmm2_scale_tensor.has_value(),
                "bmm2_scale must be either a double or a tensor");
  double bmm1_scale_value =
      maybe_bmm1_scale_value.has_value() ? maybe_bmm1_scale_value.value() : 1.0;
  double bmm2_scale_value =
      maybe_bmm2_scale_value.has_value() ? maybe_bmm2_scale_value.value() : 1.0;
  float* bmm1_scale_log2_ptr =
      maybe_bmm1_scale_log2_tensor.has_value()
          ? static_cast<float*>(maybe_bmm1_scale_log2_tensor.value().data_ptr())
          : nullptr;
  float* bmm2_scale_ptr = maybe_bmm2_scale_tensor.has_value()
                              ? static_cast<float*>(maybe_bmm2_scale_tensor.value().data_ptr())
                              : nullptr;

  // If threshold is zero we can fall back to standard attention to reduce overheads.
  float const skip_softmax_threshold_scale_factor_value =
      skip_softmax_threshold_scale_factor.value_or(0.0f);
  bool const skips_softmax = skip_softmax_threshold_scale_factor_value != 0.0f;
  bool const use_fp16_softmax_value = use_fp16_softmax.value_or(false);
  bool const uses_spcompress_value = uses_spcompress.value_or(false);

  TVM_FFI_CHECK(variable_window_token_starts.has_value() == variable_window_token_ends.has_value(),
                "variable_window_token_starts and variable_window_token_ends must be provided "
                "together");
  int* variable_window_token_starts_ptr = nullptr;
  int* variable_window_token_ends_ptr = nullptr;
  if (variable_window_token_starts.has_value()) {
    TVM_FFI_CHECK(window_left == -1 && window_right == -1,
                  "VariableWindow cannot be combined with fixed window bounds");
    auto const& starts = variable_window_token_starts.value();
    auto const& ends = variable_window_token_ends.value();
    TVM_FFI_ICHECK_EQ(starts.dtype(), dl_int32)
        << "variable_window_token_starts must have dtype int32";
    TVM_FFI_ICHECK_EQ(ends.dtype(), dl_int32) << "variable_window_token_ends must have dtype int32";
    TVM_FFI_ICHECK_EQ(starts.ndim(), 1) << "variable_window_token_starts must be 1D";
    TVM_FFI_ICHECK_EQ(ends.ndim(), 1) << "variable_window_token_ends must be 1D";
    TVM_FFI_ICHECK_EQ(starts.size(0), sum_seq_q)
        << "variable_window_token_starts must contain one entry per query token";
    TVM_FFI_ICHECK_EQ(ends.size(0), sum_seq_q)
        << "variable_window_token_ends must contain one entry per query token";
    TVM_FFI_ICHECK(starts.IsContiguous()) << "variable_window_token_starts must be contiguous";
    TVM_FFI_ICHECK(ends.IsContiguous()) << "variable_window_token_ends must be contiguous";
    TVM_FFI_ICHECK_EQ(starts.device().device_type, query.device().device_type);
    TVM_FFI_ICHECK_EQ(starts.device().device_id, query.device().device_id);
    TVM_FFI_ICHECK_EQ(ends.device().device_type, query.device().device_type);
    TVM_FFI_ICHECK_EQ(ends.device().device_id, query.device().device_id);
    variable_window_token_starts_ptr = static_cast<int*>(starts.data_ptr());
    variable_window_token_ends_ptr = static_cast<int*>(ends.data_ptr());
  }
  trtllm_paged_attention_launcher(
      out.data_ptr(), output_sf_ptr, query.data_ptr(), key_cache.data_ptr(), value_cache.data_ptr(),
      workspace_buffer.data_ptr(), multi_ctas_kv_counter_buffer.data_ptr(),
      multi_ctas_kv_counter_buffer.numel() * get_element_size(multi_ctas_kv_counter_buffer),
      static_cast<int*>(block_tables.data_ptr()), k_block_scales_ptr, v_block_scales_ptr,
      static_cast<int*>(seq_lens.data_ptr()),
      /*cum_seq_lens_q=*/static_cast<int*>(cum_seq_lens_q.data_ptr()),
      /*cum_seq_lens_kv=*/static_cast<int*>(cum_seq_lens_kv.data_ptr()), attention_sinks_ptr,
      lse_ptr, q_data_type, kv_data_type, o_data_type, TllmPagedAttentionMode::Context, batch_size,
      max_q_len, max_kv_len, num_pages_in_mem_pool, num_qo_heads, num_kv_heads, head_dim_q,
      head_dim_o, page_size, q_stride_tokens, q_stride_heads, kv_stride_keys_values,
      kv_stride_heads, kv_stride_batch, max_num_blocks_per_seq, bmm1_scale_value, bmm2_scale_value,
      bmm1_scale_log2_ptr, bmm2_scale_ptr, o_sf_scale, o_sf_vec_size, o_sf_start_index, window_left,
      window_right, sum_seq_q, variable_window_token_starts_ptr, variable_window_token_ends_ptr,
      /*sparse_mla_top_k=*/0, /*sliding_window_kv_pool=*/nullptr,
      /*sparse_mla_top_k_lens=*/nullptr, /*has_sliding_window_kv_pool=*/false, SparseKvPoolRows{},
      skip_softmax_threshold_scale_factor_value, skips_softmax, uses_shared_paged_kv_idx_value,
      /*enable_block_sparse_attention=*/false, sm_count, enable_pdl, workspace_size,
      k_sf_stride_heads, k_sf_stride_batch, v_sf_stride_heads, v_sf_stride_batch, is_causal,
      lse_stride_tokens, lse_stride_heads, lse_scale, /*bf16q_fp8kv_transform_mode=*/0,
      use_fp16_softmax_value, uses_spcompress_value, /*dsv4_inv_rope_cos_sin_cache=*/nullptr,
      /*dsv4_output_scale=*/nullptr, /*dsv4_scale_buf_m=*/0, stream);
}

void trtllm_ragged_attention_launcher(
    void* out, void* query, void* key, void* value, void* workspace_buffer, int* seq_lens,
    int* cum_seq_lens_q, int* cum_seq_lens_kv, float* attention_sinks, float* lse,
    Data_type q_data_type, Data_type k_data_type, Data_type v_data_type, Data_type o_data_type,
    int64_t max_q_len, int64_t max_kv_len, int64_t num_qo_heads, int64_t num_kv_heads,
    int64_t head_dim_qk, int64_t head_dim_v, int64_t sum_seq_q, int64_t sum_seq_kv,
    double bmm1_scale, double bmm2_scale, const float* bmm1_scale_log2_ptr,
    const float* bmm2_scale_ptr, double o_sf_scale, int64_t batch_size, int64_t window_left,
    int64_t sm_count, bool enable_pdl, bool is_causal, int64_t k_stride_keys_values,
    int64_t k_stride_heads, int64_t k_stride_batch, int64_t v_stride_keys_values,
    int64_t v_stride_heads, int64_t v_stride_batch, float skip_softmax_threshold_scale_factor,
    bool skips_softmax, bool use_fp16_softmax, bool uses_spcompress, int64_t workspace_size,
    const float* sage_attn_sfs_q, const float* sage_attn_sfs_k, const float* sage_attn_sfs_p,
    const float* sage_attn_sfs_v, int num_elts_sage_q, int num_elts_sage_k, int num_elts_sage_p,
    int num_elts_sage_v, int64_t lse_stride_tokens, int64_t lse_stride_heads, cudaStream_t stream) {
  int64_t const window_right = is_causal && window_left >= 0 ? 0 : -1;
  validateTrtllmGenWindowConfig(is_causal, window_left, window_right,
                                /*has_variable_window=*/false);
  if (num_qo_heads % num_kv_heads != 0) {
    std::ostringstream err_msg;
    err_msg << "num_qo_heads must be a multiple of num_kv_heads, got num_kv_heads: " << num_kv_heads
            << " and num_qo_heads: " << num_qo_heads;
    FLASHINFER_ERROR(err_msg.str());
  }
  auto fmha_runner = TllmGenFmhaRunnerCache::get(q_data_type, k_data_type, v_data_type, o_data_type,
                                                 num_elts_sage_q, num_elts_sage_k, num_elts_sage_p,
                                                 num_elts_sage_v);
  TllmGenFmhaRunnerParams runner_params{};

  runner_params.qPtr = query;
  runner_params.kPtr = key;
  runner_params.vPtr = value;
  runner_params.kvPageIdxPtr = nullptr;
  runner_params.seqLensKvPtr = seq_lens;
  runner_params.oPtr = out;
  runner_params.mHeadDimQk = head_dim_qk;
  runner_params.mHeadDimV = head_dim_v;
  runner_params.mNumHeadsQ = num_qo_heads;
  runner_params.mNumHeadsKv = num_kv_heads;
  runner_params.mNumHeadsQPerKv = num_qo_heads / num_kv_heads;
  runner_params.mBatchSize = batch_size;
  runner_params.mMaxSeqLenKv = max_kv_len;
  runner_params.mQkvLayout = QkvLayout::SeparateQkv;
  runner_params.mMultiProcessorCount = sm_count;
  runner_params.stream = stream;
  // the scaleSoftmaxLog2Ptr and outputScalePtr have higher priority than the scaleSoftmaxLog2 and
  // outputScale. if they are not nullptr, then scaleSoftmaxLog2 and outputScale will be ignored
  runner_params.outputScale = bmm2_scale;
  runner_params.outputScalePtr = bmm2_scale_ptr;
  runner_params.scaleSoftmaxLog2 = bmm1_scale * flashinfer::math::log2e_d;
  runner_params.scaleSoftmaxLog2Ptr = bmm1_scale_log2_ptr;
  runner_params.mScaleSfO = o_sf_scale;
  // FlashInfer does not expose chunked attention; zero disables it. The downstream chunked paths
  // remain for parity with upstream TRT-LLM.
  runner_params.mChunkedAttentionSize = 0;
  runner_params.mLeftSlidingWindow = window_left;
  runner_params.mRightSlidingWindow = window_right;
  runner_params.mMaxSeqLenQ = max_q_len;
  runner_params.mSumOfSeqLensQ = sum_seq_q;
  runner_params.mSumOfSeqLensKv = sum_seq_kv;
  runner_params.cumSeqLensKvPtr = cum_seq_lens_kv;
  runner_params.cumSeqLensQPtr = cum_seq_lens_q;
  runner_params.ptrAttentionSinks = attention_sinks;
  runner_params.enable_pdl = enable_pdl;

  runner_params.kStrideKeysValues = k_stride_keys_values;
  runner_params.kStrideHeads = k_stride_heads;
  runner_params.kStrideBatch = k_stride_batch;
  runner_params.vStrideKeysValues = v_stride_keys_values;
  runner_params.vStrideHeads = v_stride_heads;
  runner_params.vStrideBatch = v_stride_batch;

  runner_params.mKernelType = FmhaKernelType::Context;
  // Same SM103 persistent-context defect as the paged launcher (#9700): synccheck reports
  // "Missing wait" in the ragged *PersistentContext kernels when one CTA processes more than one
  // tile (#9728). Every SM103 ragged persistent kernel has a matching *StaticContext kernel.
  runner_params.mTileScheduler =
      fmha_runner->smVersion() == kSM_103 ? TileScheduler::Static : TileScheduler::Persistent;
  runner_params.mMultiCtasKvMode = false;
  runner_params.mMaskType =
      fixedWindowBinds(is_causal, max_kv_len, window_left, window_right)
          ? TrtllmGenAttentionMaskType::SlidingOrChunkedCausal
          : (is_causal ? TrtllmGenAttentionMaskType::Causal : TrtllmGenAttentionMaskType::Dense);

  AlignedAllocator float_allocator(workspace_buffer, workspace_size);
  // Only allocate the softmax stats slab when LSE is requested; size with the same
  // tile-aligned upper bound used by the paged launcher to prevent OOB writes on
  // variable-q workloads.
  if (lse != nullptr) {
    size_t const softmax_slots = static_cast<size_t>(num_qo_heads) *
                                 static_cast<size_t>(batch_size) *
                                 static_cast<size_t>(round_up(max_q_len, int64_t{256}));
    runner_params.softmaxStatsPtr = float_allocator.aligned_alloc<float2>(
        sizeof(float2) * softmax_slots + kTrtllmGenSoftmaxStatsGuardBytes, 16,
        "trtllm_gen_softmax_workspace");
    runner_params.lsePtr = lse;
    runner_params.lseScale = 1.0f;
    runner_params.lseStrideTokens = lse_stride_tokens;
    runner_params.lseStrideHeads = lse_stride_heads;
  }
  // scratch takes the rest of the workspace buffer
  runner_params.multiCtasKvScratchPtr =
      float_allocator.aligned_alloc<void>(0, 16, "trtllm_gen_scratch_workspace");

  runner_params.mSkipsSoftmaxWhenPossible = skips_softmax;
  runner_params.mSkipSoftmaxThresholdScaleFactor = skip_softmax_threshold_scale_factor;

  runner_params.mUseFp16Softmax = use_fp16_softmax;
  runner_params.mUsesSpcompress = uses_spcompress;
  // SageAttention scaling factors.
  runner_params.ptrSageAttnSfsQ = sage_attn_sfs_q;
  runner_params.ptrSageAttnSfsK = sage_attn_sfs_k;
  runner_params.ptrSageAttnSfsP = sage_attn_sfs_p;
  runner_params.ptrSageAttnSfsV = sage_attn_sfs_v;

  auto [foundKernels, kinfo] = fmha_runner->isSupportedWithInfo(runner_params);
  if (!foundKernels) {
    std::ostringstream err_msg;
    err_msg << "Missing TRTLLM-GEN kernel ragged attention: " << kinfo;
    FLASHINFER_ERROR(err_msg.str());
  }

  fmha_runner->run(runner_params);
}

void trtllm_ragged_attention(
    TensorView out, TensorView query, TensorView key, TensorView value, TensorView workspace_buffer,
    TensorView seq_lens, int64_t max_q_len, int64_t max_kv_len,
    Variant<double, ffi::Tensor> bmm1_scale, Variant<double, ffi::Tensor> bmm2_scale,
    double o_sf_scale, int64_t batch_size, int64_t window_left, TensorView cum_seq_lens_q,
    TensorView cum_seq_lens_kv, int64_t sm_count, bool enable_pdl, bool is_causal,
    int64_t workspace_size, Optional<TensorView> attention_sinks,
    Optional<float> skip_softmax_threshold_scale_factor, Optional<TensorView> lse,
    Optional<bool> use_fp16_softmax, Optional<bool> uses_spcompress,
    Optional<TensorView> sage_attn_sfs_q, Optional<TensorView> sage_attn_sfs_k,
    Optional<TensorView> sage_attn_sfs_p, Optional<TensorView> sage_attn_sfs_v,
    int64_t num_elts_per_sage_attn_blk_q, int64_t num_elts_per_sage_attn_blk_k,
    int64_t num_elts_per_sage_attn_blk_p, int64_t num_elts_per_sage_attn_blk_v) {
  float* attention_sinks_ptr = nullptr;
  if (attention_sinks.has_value()) {
    TVM_FFI_ICHECK_EQ(attention_sinks.value().dtype(), dl_float32)
        << "attention_sinks must be a float tensor";
    attention_sinks_ptr = static_cast<float*>(attention_sinks.value().data_ptr());
  }
  float* lse_ptr = nullptr;
  int64_t lse_stride_tokens = 0;
  int64_t lse_stride_heads = 0;
  if (lse.has_value()) {
    TVM_FFI_ICHECK_EQ(lse.value().dtype(), dl_float32) << "lse must be a float32 tensor";
    TVM_FFI_ICHECK_EQ(lse.value().ndim(), 2) << "lse must be a 2D tensor";
    lse_ptr = static_cast<float*>(lse.value().data_ptr());
    lse_stride_tokens = lse.value().stride(0);
    lse_stride_heads = lse.value().stride(1);
  }
  TVM_FFI_ICHECK_EQ(out.ndim(), 3) << "out must be a 3D tensor";
  TVM_FFI_ICHECK_EQ(query.ndim(), 3) << "query must be a 3D tensor";
  TVM_FFI_ICHECK_EQ(key.ndim(), 3) << "key must be a 3D tensor";
  TVM_FFI_ICHECK_EQ(value.ndim(), 3) << "value must be a 3D tensor";

  auto q_data_type = dl_dtype_to_tllm_data_type(query.dtype());
  auto k_data_type = dl_dtype_to_tllm_data_type(key.dtype());
  auto v_data_type = dl_dtype_to_tllm_data_type(value.dtype());
  auto o_data_type = dl_dtype_to_tllm_data_type(out.dtype());
  const auto stream = get_stream(query.device());
  int num_qo_heads = query.size(1);
  int num_kv_heads = key.size(1);
  int sum_seq_q = query.size(0);
  int sum_seq_kv = key.size(0);
  int head_dim_qk = query.size(2);
  int head_dim_v = value.size(2);
  int k_stride_keys_values = key.stride(0);
  int k_stride_heads = key.stride(1);
  // Ragged SeparateQkv K/V is packed along one token axis. The generated TMA
  // shape uses a singleton batch dimension, so the launcher must pass zero
  // batch stride instead of a synthetic numel-derived stride.
  int k_stride_batch = 0;
  int v_stride_keys_values = value.stride(0);
  int v_stride_heads = value.stride(1);
  int v_stride_batch = 0;

  // SageAttention scaling factor pointers.
  const float* sage_attn_sfs_q_ptr =
      sage_attn_sfs_q.has_value() ? static_cast<const float*>(sage_attn_sfs_q.value().data_ptr())
                                  : nullptr;
  const float* sage_attn_sfs_k_ptr =
      sage_attn_sfs_k.has_value() ? static_cast<const float*>(sage_attn_sfs_k.value().data_ptr())
                                  : nullptr;
  const float* sage_attn_sfs_p_ptr =
      sage_attn_sfs_p.has_value() ? static_cast<const float*>(sage_attn_sfs_p.value().data_ptr())
                                  : nullptr;
  const float* sage_attn_sfs_v_ptr =
      sage_attn_sfs_v.has_value() ? static_cast<const float*>(sage_attn_sfs_v.value().data_ptr())
                                  : nullptr;

  auto maybe_bmm1_scale_value = bmm1_scale.as<double>();
  auto maybe_bmm2_scale_value = bmm2_scale.as<double>();
  auto maybe_bmm1_scale_log2_tensor = bmm1_scale.as<ffi::Tensor>();
  auto maybe_bmm2_scale_tensor = bmm2_scale.as<ffi::Tensor>();
  TVM_FFI_CHECK(maybe_bmm1_scale_value.has_value() || maybe_bmm1_scale_log2_tensor.has_value(),
                "bmm1_scale must be either a double or a tensor");
  TVM_FFI_CHECK(maybe_bmm2_scale_value.has_value() || maybe_bmm2_scale_tensor.has_value(),
                "bmm2_scale must be either a double or a tensor");
  double bmm1_scale_value =
      maybe_bmm1_scale_value.has_value() ? maybe_bmm1_scale_value.value() : 1.0;
  double bmm2_scale_value =
      maybe_bmm2_scale_value.has_value() ? maybe_bmm2_scale_value.value() : 1.0;
  float* bmm1_scale_log2_ptr =
      maybe_bmm1_scale_log2_tensor.has_value()
          ? static_cast<float*>(maybe_bmm1_scale_log2_tensor.value().data_ptr())
          : nullptr;
  float* bmm2_scale_ptr = maybe_bmm2_scale_tensor.has_value()
                              ? static_cast<float*>(maybe_bmm2_scale_tensor.value().data_ptr())
                              : nullptr;

  // If threshold is zero we can fall back to standard attention to reduce overheads.
  float const skip_softmax_threshold_scale_factor_value =
      skip_softmax_threshold_scale_factor.value_or(0.0f);
  bool const skips_softmax = skip_softmax_threshold_scale_factor_value != 0.0f;
  bool const use_fp16_softmax_value = use_fp16_softmax.value_or(false);
  bool const uses_spcompress_value = uses_spcompress.value_or(false);

  trtllm_ragged_attention_launcher(
      out.data_ptr(), query.data_ptr(), key.data_ptr(), value.data_ptr(),
      workspace_buffer.data_ptr(), static_cast<int*>(seq_lens.data_ptr()),
      static_cast<int*>(cum_seq_lens_q.data_ptr()), static_cast<int*>(cum_seq_lens_kv.data_ptr()),
      attention_sinks_ptr, lse_ptr, q_data_type, k_data_type, v_data_type, o_data_type, max_q_len,
      max_kv_len, num_qo_heads, num_kv_heads, head_dim_qk, head_dim_v, sum_seq_q, sum_seq_kv,
      bmm1_scale_value, bmm2_scale_value, bmm1_scale_log2_ptr, bmm2_scale_ptr, o_sf_scale,
      batch_size, window_left, sm_count, enable_pdl, is_causal, k_stride_keys_values,
      k_stride_heads, k_stride_batch, v_stride_keys_values, v_stride_heads, v_stride_batch,
      skip_softmax_threshold_scale_factor_value, skips_softmax, use_fp16_softmax_value,
      uses_spcompress_value, workspace_size, sage_attn_sfs_q_ptr, sage_attn_sfs_k_ptr,
      sage_attn_sfs_p_ptr, sage_attn_sfs_v_ptr, static_cast<int>(num_elts_per_sage_attn_blk_q),
      static_cast<int>(num_elts_per_sage_attn_blk_k),
      static_cast<int>(num_elts_per_sage_attn_blk_p),
      static_cast<int>(num_elts_per_sage_attn_blk_v), lse_stride_tokens, lse_stride_heads, stream);
}

void trtllm_paged_attention_decode_sparse_mla_dsv4(
    TensorView out, TensorView query, TensorView primary_kv_cache,
    TensorView sliding_window_kv_cache, TensorView workspace_buffer,
    TensorView multi_ctas_kv_counter_buffer, TensorView sparse_indices,
    TensorView remapped_sparse_indices, bool sparse_indices_are_storage_offsets,
    TensorView seq_lens, TensorView sparse_mla_top_k_lens, Variant<double, ffi::Tensor> bmm1_scale,
    Variant<double, ffi::Tensor> bmm2_scale, int64_t batch_size, int64_t max_q_len,
    int64_t sm_count, bool enable_pdl, int64_t workspace_size, Optional<TensorView> attention_sinks,
    Optional<TensorView> cum_seq_lens_q, Optional<TensorView> dsv4_inv_rope_cos_sin_cache,
    Optional<TensorView> dsv4_output_scale) {
  auto q_data_type = dl_dtype_to_tllm_data_type(query.dtype());
  auto kv_data_type = dl_dtype_to_tllm_data_type(primary_kv_cache.dtype());
  auto o_data_type = dl_dtype_to_tllm_data_type(out.dtype());
  bool const fuses_dsv4_inv_rope_fp8_quant = dsv4_inv_rope_cos_sin_cache.has_value();
  TVM_FFI_ICHECK_EQ(fuses_dsv4_inv_rope_fp8_quant, dsv4_output_scale.has_value())
      << "dsv4_inv_rope_cos_sin_cache and dsv4_output_scale must be provided together";

  TVM_FFI_ICHECK(query.ndim() == 3) << "query must have shape [B*Q, H, D]";
  TVM_FFI_ICHECK(primary_kv_cache.ndim() == 4)
      << "primary_kv_cache must have HND shape [pages, heads, page_size, D]";
  TVM_FFI_ICHECK(sliding_window_kv_cache.ndim() == 4)
      << "sliding_window_kv_cache must have HND shape [pages, heads, page_size, D]";
  TVM_FFI_ICHECK_EQ(sparse_indices.ndim(), 2)
      << "sparse_indices must have flattened shape [sumQ, topK]";
  TVM_FFI_ICHECK_EQ(remapped_sparse_indices.ndim(), 2)
      << "remapped_sparse_indices must have flattened shape [sumQ, topK]";
  TVM_FFI_ICHECK_EQ(seq_lens.ndim(), 1);
  TVM_FFI_ICHECK_EQ(sparse_mla_top_k_lens.ndim(), 1)
      << "sparse_mla_top_k_lens must have flattened shape [sumQ]";
  TVM_FFI_ICHECK(q_data_type == Data_type::DATA_TYPE_BF16 ||
                 q_data_type == Data_type::DATA_TYPE_E4M3)
      << "DeepSeek V4 sparse MLA only supports BF16 or FP8 E4M3 query";
  TVM_FFI_ICHECK_EQ(kv_data_type, q_data_type) << "primary_kv_cache dtype must match query dtype";
  TVM_FFI_ICHECK_EQ(dl_dtype_to_tllm_data_type(sliding_window_kv_cache.dtype()), q_data_type)
      << "sliding_window_kv_cache dtype must match query dtype";
  if (fuses_dsv4_inv_rope_fp8_quant) {
    TVM_FFI_ICHECK_EQ(q_data_type, Data_type::DATA_TYPE_E4M3)
        << "DeepSeek V4 RopeQuant requires FP8 E4M3 query and KV inputs";
    TVM_FFI_ICHECK_EQ(o_data_type, Data_type::DATA_TYPE_E4M3)
        << "DeepSeek V4 RopeQuant output must be FP8 E4M3";
  } else {
    TVM_FFI_ICHECK_EQ(o_data_type, Data_type::DATA_TYPE_BF16)
        << "DeepSeek V4 sparse MLA output must be BF16";
  }

  int const sum_seq_q = query.size(0);
  int const num_qo_heads = query.size(1);
  int const num_kv_heads = primary_kv_cache.size(-3);
  bool const is_varlen_q = cum_seq_lens_q.has_value();
  int* cum_seq_lens_q_ptr =
      is_varlen_q ? static_cast<int*>(cum_seq_lens_q.value().data_ptr()) : nullptr;
  TVM_FFI_ICHECK_EQ(num_kv_heads, 1) << "DeepSeek V4 sparse MLA expects one KV head";
  if (fuses_dsv4_inv_rope_fp8_quant) {
    TVM_FFI_ICHECK_EQ(num_qo_heads, 128) << "DeepSeek V4 RopeQuant requires 128 query heads";
  }
  TVM_FFI_ICHECK_EQ(sliding_window_kv_cache.size(-3), 1)
      << "sliding_window_kv_cache must have one KV head";
  TVM_FFI_ICHECK_EQ(seq_lens.size(0), batch_size);
  TVM_FFI_ICHECK_EQ(sparse_indices.size(0), sum_seq_q);
  TVM_FFI_ICHECK_EQ(remapped_sparse_indices.size(0), sum_seq_q);
  TVM_FFI_ICHECK_EQ(remapped_sparse_indices.size(1), sparse_indices.size(1));
  TVM_FFI_ICHECK_EQ(sparse_mla_top_k_lens.size(0), sum_seq_q);
  if (is_varlen_q) {
    TVM_FFI_ICHECK_EQ(cum_seq_lens_q.value().ndim(), 1);
    TVM_FFI_ICHECK_EQ(cum_seq_lens_q.value().dtype(), dl_int32);
    TVM_FFI_ICHECK_EQ(cum_seq_lens_q.value().device().device_type, query.device().device_type)
        << "cum_seq_lens_q must be on the same device as query";
    TVM_FFI_ICHECK_EQ(cum_seq_lens_q.value().device().device_id, query.device().device_id)
        << "cum_seq_lens_q must be on the same device as query";
    TVM_FFI_ICHECK_EQ(cum_seq_lens_q.value().size(0), batch_size + 1);
  } else {
    TVM_FFI_ICHECK_EQ(sum_seq_q, batch_size * max_q_len);
  }

  int const head_dim_q = is_4bit(q_data_type) ? query.size(-1) * 2 : query.size(-1);
  int const head_dim_k =
      is_4bit(kv_data_type) ? primary_kv_cache.size(-1) * 2 : primary_kv_cache.size(-1);
  int const head_dim_sw = is_4bit(kv_data_type) ? sliding_window_kv_cache.size(-1) * 2
                                                : sliding_window_kv_cache.size(-1);
  int const head_dim_o = fuses_dsv4_inv_rope_fp8_quant
                             ? 512
                             : (is_4bit(o_data_type) ? out.size(-1) * 2 : out.size(-1));
  TVM_FFI_ICHECK_EQ(head_dim_q, 512);
  TVM_FFI_ICHECK_EQ(head_dim_k, 512);
  TVM_FFI_ICHECK_EQ(head_dim_sw, 512);
  TVM_FFI_ICHECK_EQ(head_dim_o, 512);

  float const* dsv4_inv_rope_cos_sin_cache_ptr = nullptr;
  float* dsv4_output_scale_ptr = nullptr;
  int64_t dsv4_scale_buf_m = 0;
  if (fuses_dsv4_inv_rope_fp8_quant) {
    auto const& cos_sin_cache = dsv4_inv_rope_cos_sin_cache.value();
    auto const& output_scale = dsv4_output_scale.value();
    int64_t constexpr heads_per_group = 8;
    int64_t const num_groups = num_qo_heads / heads_per_group;
    int64_t const group_width = heads_per_group * head_dim_o;

    TVM_FFI_ICHECK_EQ(out.ndim(), 3)
        << "RopeQuant out must have shape [sum_q, num_head_groups, group_width]";
    TVM_FFI_ICHECK_EQ(out.size(0), sum_seq_q);
    TVM_FFI_ICHECK_EQ(out.size(1), num_groups);
    TVM_FFI_ICHECK_EQ(out.size(2), group_width);
    TVM_FFI_ICHECK_EQ(out.stride(0), group_width);
    TVM_FFI_ICHECK_EQ(out.stride(1), sum_seq_q * group_width);
    TVM_FFI_ICHECK_EQ(out.stride(2), 1);

    TVM_FFI_ICHECK_EQ(cos_sin_cache.dtype(), dl_float32)
        << "dsv4_inv_rope_cos_sin_cache must be float32";
    TVM_FFI_ICHECK(cos_sin_cache.ndim() == 2 && cos_sin_cache.size(1) == 64 &&
                   cos_sin_cache.IsContiguous())
        << "dsv4_inv_rope_cos_sin_cache must be contiguous [max_position, 64]";

    TVM_FFI_ICHECK_EQ(output_scale.dtype(), dl_int32)
        << "dsv4_output_scale must contain packed UE8M0 values in int32 storage";
    TVM_FFI_ICHECK_EQ(output_scale.ndim(), 3)
        << "dsv4_output_scale must have shape [sum_q, num_head_groups, 8]";
    TVM_FFI_ICHECK_EQ(output_scale.size(0), sum_seq_q);
    TVM_FFI_ICHECK_EQ(output_scale.size(1), num_groups);
    TVM_FFI_ICHECK_EQ(output_scale.size(2), heads_per_group);
    TVM_FFI_ICHECK_EQ(output_scale.stride(0), 1);
    dsv4_scale_buf_m = output_scale.stride(2);
    TVM_FFI_ICHECK(dsv4_scale_buf_m >= sum_seq_q && dsv4_scale_buf_m <= INT_MAX &&
                   dsv4_scale_buf_m % 4 == 0)
        << "dsv4_output_scale token stride must be a multiple of 4 and cover sum_q";
    TVM_FFI_ICHECK_EQ(output_scale.stride(1), heads_per_group * dsv4_scale_buf_m);

    for (auto const& tensor : {out, output_scale, cos_sin_cache}) {
      TVM_FFI_ICHECK(tensor.device().device_type == query.device().device_type &&
                     tensor.device().device_id == query.device().device_id)
          << "RopeQuant outputs and cos/sin cache must be on the same device as query";
    }

    dsv4_inv_rope_cos_sin_cache_ptr = static_cast<float const*>(cos_sin_cache.data_ptr());
    dsv4_output_scale_ptr = static_cast<float*>(output_scale.data_ptr());
  }

  int const sparse_mla_top_k = sparse_indices.size(-1);
  TVM_FFI_ICHECK(sparse_mla_top_k >= kDsv4SparseMlaSlidingWindowTopK)
      << "sparse topK must include 128 sliding-window entries";
  TVM_FFI_ICHECK((sparse_mla_top_k % 4) == 0) << "sparse topK must be a multiple of 4";
  TVM_FFI_ICHECK_EQ(sparse_indices.dtype(), dl_int32) << "sparse_indices must be int32";
  TVM_FFI_ICHECK(sparse_indices.IsContiguous()) << "sparse_indices must be contiguous";
  TVM_FFI_ICHECK_EQ(remapped_sparse_indices.dtype(), dl_int32)
      << "remapped_sparse_indices must be int32";
  TVM_FFI_ICHECK(remapped_sparse_indices.IsContiguous())
      << "remapped_sparse_indices must be contiguous";
  TVM_FFI_ICHECK_EQ(remapped_sparse_indices.device().device_type, query.device().device_type)
      << "remapped_sparse_indices must be on the same device as query";
  TVM_FFI_ICHECK_EQ(remapped_sparse_indices.device().device_id, query.device().device_id)
      << "remapped_sparse_indices must be on the same device as query";
  TVM_FFI_ICHECK_EQ(primary_kv_cache.stride(-1), 1)
      << "primary_kv_cache head dimension must be contiguous";
  TVM_FFI_ICHECK_EQ(sliding_window_kv_cache.stride(-1), 1)
      << "sliding_window_kv_cache head dimension must be contiguous";
  TVM_FFI_ICHECK(reinterpret_cast<std::uintptr_t>(primary_kv_cache.data_ptr()) % 16 == 0)
      << "primary_kv_cache must be 16-byte aligned for TMA";
  TVM_FFI_ICHECK(reinterpret_cast<std::uintptr_t>(sliding_window_kv_cache.data_ptr()) % 16 == 0)
      << "sliding_window_kv_cache must be 16-byte aligned for TMA";

  int const sparse_page_size = 1;
  int const stride_idx_factor = is_4bit(kv_data_type) ? 2 : 1;
  TVM_FFI_ICHECK(primary_kv_cache.stride(0) <=
                 std::numeric_limits<int64_t>::max() / stride_idx_factor);
  TVM_FFI_ICHECK(primary_kv_cache.stride(-2) <=
                 std::numeric_limits<int64_t>::max() / stride_idx_factor);
  TVM_FFI_ICHECK(sliding_window_kv_cache.stride(0) <=
                 std::numeric_limits<int64_t>::max() / stride_idx_factor);
  TVM_FFI_ICHECK(sliding_window_kv_cache.stride(-2) <=
                 std::numeric_limits<int64_t>::max() / stride_idx_factor);
  auto const primary_layout = GetDsv4SparseMlaPoolLayout(
      "primary_kv_cache", primary_kv_cache.size(0), primary_kv_cache.size(-2),
      primary_kv_cache.stride(0) * stride_idx_factor,
      primary_kv_cache.stride(-2) * stride_idx_factor, head_dim_k);
  auto const sliding_layout = GetDsv4SparseMlaPoolLayout(
      "sliding_window_kv_cache", sliding_window_kv_cache.size(0), sliding_window_kv_cache.size(-2),
      sliding_window_kv_cache.stride(0) * stride_idx_factor,
      sliding_window_kv_cache.stride(-2) * stride_idx_factor, head_dim_sw);

  int const kv_stride_keys_values = primary_kv_cache.stride(-2) * stride_idx_factor;
  int const kv_stride_heads = primary_kv_cache.stride(-3) * stride_idx_factor;
  int const sparse_kv_stride_batch = kv_stride_keys_values;
  int const q_stride_tokens = query.stride(0);
  int const q_stride_heads = query.stride(1);
  int64_t const primary_num_rows =
      (primary_kv_cache.size(0) - 1) * primary_layout.page_coordinate_stride +
      primary_layout.page_size;
  int64_t const sliding_num_rows =
      (sliding_window_kv_cache.size(0) - 1) * sliding_layout.page_coordinate_stride +
      sliding_layout.page_size;
  int const sparse_num_pages_in_mem_pool = static_cast<int>(primary_num_rows);

  int* sparse_indices_ptr = static_cast<int*>(sparse_indices.data_ptr());
  bool const needs_index_remap =
      !sparse_indices_are_storage_offsets &&
      (primary_layout.needs_index_remap || sliding_layout.needs_index_remap);
  auto const stream = get_stream(query.device());
  if (needs_index_remap && sparse_indices.numel() > 0) {
    int64_t const num_sparse_indices = sparse_indices.numel();
    sparse_indices_ptr = static_cast<int*>(remapped_sparse_indices.data_ptr());

    constexpr int32_t threads = 256;
    int32_t const blocks = static_cast<int32_t>(
        std::min<int64_t>(ceil_div(num_sparse_indices, static_cast<int64_t>(threads)), 65535));
    RemapDsv4SparseMlaIndicesKernel<<<blocks, threads, 0, stream>>>(
        static_cast<int32_t const*>(sparse_indices.data_ptr()), sparse_indices_ptr,
        num_sparse_indices, sparse_mla_top_k, primary_layout.page_size,
        primary_layout.page_coordinate_stride, sliding_layout.page_size,
        sliding_layout.page_coordinate_stride);
    FLASHINFER_CUDA_CHECK(cudaGetLastError());
  }

  float* attention_sinks_ptr = nullptr;
  if (attention_sinks.has_value()) {
    TVM_FFI_ICHECK_EQ(attention_sinks.value().dtype(), dl_float32)
        << "attention_sinks must be a float tensor";
    attention_sinks_ptr = static_cast<float*>(attention_sinks.value().data_ptr());
  }

  auto maybe_bmm1_scale_value = bmm1_scale.as<double>();
  auto maybe_bmm2_scale_value = bmm2_scale.as<double>();
  auto maybe_bmm1_scale_log2_tensor = bmm1_scale.as<ffi::Tensor>();
  auto maybe_bmm2_scale_tensor = bmm2_scale.as<ffi::Tensor>();
  TVM_FFI_CHECK(maybe_bmm1_scale_value.has_value() || maybe_bmm1_scale_log2_tensor.has_value(),
                "bmm1_scale must be either a double or a tensor");
  TVM_FFI_CHECK(maybe_bmm2_scale_value.has_value() || maybe_bmm2_scale_tensor.has_value(),
                "bmm2_scale must be either a double or a tensor");
  double bmm1_scale_value =
      maybe_bmm1_scale_value.has_value() ? maybe_bmm1_scale_value.value() : 1.0;
  double bmm2_scale_value =
      maybe_bmm2_scale_value.has_value() ? maybe_bmm2_scale_value.value() : 1.0;
  float* bmm1_scale_log2_ptr =
      maybe_bmm1_scale_log2_tensor.has_value()
          ? static_cast<float*>(maybe_bmm1_scale_log2_tensor.value().data_ptr())
          : nullptr;
  float* bmm2_scale_ptr = maybe_bmm2_scale_tensor.has_value()
                              ? static_cast<float*>(maybe_bmm2_scale_tensor.value().data_ptr())
                              : nullptr;

  trtllm_paged_attention_launcher(
      out.data_ptr(), /*out_scale_factor=*/nullptr, query.data_ptr(), primary_kv_cache.data_ptr(),
      primary_kv_cache.data_ptr(), workspace_buffer.data_ptr(),
      multi_ctas_kv_counter_buffer.data_ptr(),
      multi_ctas_kv_counter_buffer.numel() * get_element_size(multi_ctas_kv_counter_buffer),
      sparse_indices_ptr, /*k_block_scales_ptr=*/nullptr,
      /*v_block_scales_ptr=*/nullptr, static_cast<int*>(seq_lens.data_ptr()), cum_seq_lens_q_ptr,
      /*cum_seq_lens_kv=*/nullptr, attention_sinks_ptr, /*lse=*/nullptr, q_data_type, kv_data_type,
      o_data_type, TllmPagedAttentionMode::ForGen, batch_size, max_q_len,
      /*max_kv_len=*/sparse_mla_top_k, sparse_num_pages_in_mem_pool, num_qo_heads, num_kv_heads,
      head_dim_q, head_dim_o, sparse_page_size, q_stride_tokens, q_stride_heads,
      kv_stride_keys_values, kv_stride_heads, sparse_kv_stride_batch,
      /*max_num_blocks_per_seq=*/sparse_mla_top_k, bmm1_scale_value, bmm2_scale_value,
      bmm1_scale_log2_ptr, bmm2_scale_ptr,
      /*o_sf_scale=*/-1.0, /*o_sf_vec_size=*/-1, /*o_sf_start_index=*/0,
      /*window_left=*/127, /*window_right=*/0, sum_seq_q,
      /*variable_window_token_starts=*/nullptr, /*variable_window_token_ends=*/nullptr,
      sparse_mla_top_k, sliding_window_kv_cache.data_ptr(),
      static_cast<int*>(sparse_mla_top_k_lens.data_ptr()), /*has_sliding_window_kv_pool=*/true,
      SparseKvPoolRows{/*k=*/primary_num_rows, /*v=*/0, /*sliding_window=*/sliding_num_rows},
      /*skip_softmax_threshold_scale_factor=*/0.0f, /*skips_softmax=*/false,
      /*uses_shared_paged_kv_idx=*/true, /*enable_block_sparse_attention=*/false, sm_count,
      enable_pdl, workspace_size,
      /*k_sf_stride_heads=*/0, /*k_sf_stride_batch=*/0, /*v_sf_stride_heads=*/0,
      /*v_sf_stride_batch=*/0, /*is_causal=*/true, /*lse_stride_tokens=*/0,
      /*lse_stride_heads=*/0, /*lse_scale=*/1.0f, /*bf16q_fp8kv_transform_mode=*/0,
      /*use_fp16_softmax=*/false, /*uses_spcompress=*/false, dsv4_inv_rope_cos_sin_cache_ptr,
      dsv4_output_scale_ptr, dsv4_scale_buf_m, stream);
}

namespace trtllm_cubin_loader {
#include <flashinfer/cubin_loader.h>
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(trtllm_paged_attention_decode, trtllm_paged_attention_decode);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(_mla_plan_head_divisor, mla_plan_head_divisor);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(trtllm_paged_attention_context, trtllm_paged_attention_context);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(trtllm_paged_attention_decode_sparse_mla_dsv4,
                              trtllm_paged_attention_decode_sparse_mla_dsv4);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(trtllm_ragged_attention, trtllm_ragged_attention);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(trtllm_fmha_is_supported, trtllm_fmha_is_supported);

}  // namespace flashinfer
