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
// binding_unified.cu: Host binding for Unified SM120 Single-Pipeline Fused-EP v10
//   ONE symmetric ncclWindow_t allocator (0 cudaIpc) + 4 template instantiations:
//     <kHasGin=false/true, kAct=kMXFP4/kFP8>
#ifndef _CCCL_ATOMIC_UNSAFE_AUTOMATIC_STORAGE
#define _CCCL_ATOMIC_UNSAFE_AUTOMATIC_STORAGE
#endif
#if defined(__CUDA_ARCH__)
#define NCCL_GIN_PROXY_ENABLE 0
#define NCCL_GIN_GPI_ENABLE 0
#endif

#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_runtime.h>
#include <nccl.h>
#include <nccl_device.h>
#include <tvm/ffi/container/array.h>
#include <tvm/ffi/container/map.h>
#include <tvm/ffi/optional.h>
#include <tvm/ffi/string.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "tvm_ffi_utils.h"

#define FUSED_EP_SKIP_LARGE256
#define FUSED_EP_SKIP_TMA128
#define FUSED_EP_SKIP_TMA160
#include <flashinfer/megamoe/sm120_fused_ep/fused_ep.cuh>

namespace fused_ep_tma128 {
cudaError_t configure_all_smem();
cudaError_t launch(bool has_gin, int act_dtype, bool use_fp6, bool use_hw_unpack, int sm_count,
                   void** params, cudaStream_t stream);
}  // namespace fused_ep_tma128

namespace fused_ep_large256 {
cudaError_t configure_all_smem();
cudaError_t launch(bool has_gin, int act_dtype, bool use_prog, bool use_hw_unpack, int sm_count,
                   void** params, cudaStream_t stream);
}  // namespace fused_ep_large256

namespace fused_ep_tma160 {
cudaError_t configure_all_smem();
cudaError_t launch(bool has_gin, int act_dtype, bool use_fp6, bool use_hw_unpack, int sm_count,
                   void** params, cudaStream_t stream);
}  // namespace fused_ep_tma160

namespace fused_ep_tma256 {
cudaError_t configure_all_smem();
cudaError_t launch(bool has_gin, int act_dtype, bool use_fp6, bool use_hw_unpack, int sm_count,
                   void** params, cudaStream_t stream);
}  // namespace fused_ep_tma256

namespace {
namespace fe = fused_ep;

template <typename... Args>
inline std::string fused_ep_fmt_msg(Args&&... args) {
  std::ostringstream oss;
  (oss << ... << std::forward<Args>(args));
  return oss.str();
}

inline std::string fused_ep_fmt_msg() { return {}; }

#define FUSED_EP_CHECK(cond, ...)                              \
  do {                                                         \
    if (!(cond)) {                                             \
      std::string _msg = fused_ep_fmt_msg(__VA_ARGS__);        \
      if (_msg.empty()) {                                      \
        TVM_FFI_THROW(RuntimeError) << "Check failed: " #cond; \
      } else {                                                 \
        TVM_FFI_THROW(RuntimeError) << _msg;                   \
      }                                                        \
    }                                                          \
  } while (0)

#define FUSED_EP_CUDA_CHECK(expr)                                                   \
  do {                                                                              \
    cudaError_t _err = (expr);                                                      \
    if (_err != cudaSuccess) {                                                      \
      TVM_FFI_THROW(RuntimeError) << #expr " failed: " << cudaGetErrorString(_err); \
    }                                                                               \
  } while (0)

inline bool tv_is_cuda(const TensorView& t) { return t.device().device_type == kDLCUDA; }
inline int tv_device_id(const TensorView& t) { return t.device().device_id; }
inline bool tv_is_contiguous(const TensorView& t) { return t.IsContiguous(); }
inline int64_t tv_elem_bytes(const TensorView& t) {
  return (int64_t(t.dtype().bits) * int64_t(t.dtype().lanes) + 7) / 8;
}
inline int64_t tv_nbytes(const TensorView& t) { return int64_t(t.numel()) * tv_elem_bytes(t); }
inline bool tv_is_bf16(const TensorView& t) {
  return encode_dlpack_dtype(t.dtype()) == bfloat16_code;
}
inline bool tv_is_fp32(const TensorView& t) {
  return encode_dlpack_dtype(t.dtype()) == float32_code;
}
inline bool tv_is_int32(const TensorView& t) {
  return encode_dlpack_dtype(t.dtype()) == int32_code;
}
inline bool tv_is_int64(const TensorView& t) {
  return encode_dlpack_dtype(t.dtype()) == int64_code;
}

#define CU_OK(expr)                                                                                \
  do {                                                                                             \
    CUresult _r = (expr);                                                                          \
    if (_r != CUDA_SUCCESS) {                                                                      \
      const char* _n = nullptr;                                                                    \
      const char* _m = nullptr;                                                                    \
      cuGetErrorName(_r, &_n);                                                                     \
      cuGetErrorString(_r, &_m);                                                                   \
      FUSED_EP_CHECK(false, #expr " failed: ", (_n ? _n : ""), " ", (_m ? _m : ""), " (", int(_r), \
                     ")");                                                                         \
    }                                                                                              \
  } while (0)

#define NCCL_OK(expr)                                                             \
  do {                                                                            \
    ncclResult_t _r = (expr);                                                     \
    FUSED_EP_CHECK(_r == ncclSuccess, #expr " failed: ", ncclGetErrorString(_r)); \
  } while (0)

static PFN_cuTensorMapEncodeTiled_v12000 get_encode_tiled() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = [] {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q;
    FUSED_EP_CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000,
                                                         cudaEnableDefault, &q));
    FUSED_EP_CHECK(p != nullptr, "cuTensorMapEncodeTiled v12000 unavailable");
    return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
  }();
  return fn;
}

struct TmaKey {
  const void* ptr;
  uint64_t rows;
  uint64_t k_bytes;
  uint32_t box_m;
  uint32_t mode;
  bool operator==(const TmaKey& o) const {
    return ptr == o.ptr && rows == o.rows && k_bytes == o.k_bytes && box_m == o.box_m &&
           mode == o.mode;
  }
};
struct TmaKeyHash {
  size_t operator()(const TmaKey& k) const noexcept {
    size_t h = std::hash<const void*>{}(k.ptr);
    h ^= std::hash<uint64_t>{}(k.rows) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= std::hash<uint64_t>{}(k.k_bytes) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= std::hash<uint32_t>{}(k.box_m) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= std::hash<uint32_t>{}(k.mode) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return h;
  }
};

// mode: 0 = UINT8 SW64 box_k=64, 1 = 16U4_ALIGN16B SW128 box_k=128, 2 = UINT8 SW128 box_k=128
static CUtensorMap get_weight_tmap(const void* ptr, uint64_t rows, uint64_t k_bytes, uint32_t box_m,
                                   uint32_t mode) {
  thread_local std::unordered_map<TmaKey, CUtensorMap, TmaKeyHash> cache;
  const TmaKey key{ptr, rows, k_bytes, box_m, mode};
  if (auto it = cache.find(key); it != cache.end()) return it->second;
  CUtensorMap m{};
  const bool hw_fp4 = (mode == 1u);
  const bool sw128 = (mode != 0u);
  cuuint64_t dims[2] = {hw_fp4 ? (2u * k_bytes) : k_bytes, rows};
  cuuint64_t strides[1] = {k_bytes};
  cuuint32_t box[2] = {sw128 ? 128u : 64u, box_m};
  cuuint32_t es[2] = {1u, 1u};
  const CUtensorMapDataType dtype =
      hw_fp4 ? CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B : CU_TENSOR_MAP_DATA_TYPE_UINT8;
  const CUtensorMapSwizzle swz = sw128 ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B;
  if (hw_fp4) {
    FUSED_EP_CHECK(reinterpret_cast<uintptr_t>(ptr) % 32 == 0,
                   "16U4_ALIGN16B weight pointer must be 32-byte aligned");
    FUSED_EP_CHECK(k_bytes % 64 == 0,
                   "16U4_ALIGN16B weight row stride must be a multiple of 64 bytes");
  }
  CU_OK(get_encode_tiled()(&m, dtype, 2, const_cast<void*>(ptr), dims, strides, box, es,
                           CU_TENSOR_MAP_INTERLEAVE_NONE, swz, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                           CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  cache.emplace(key, m);
  return m;
}

struct UnifiedSession {
  int device = 0;
  int rank = 0;
  int world = 0;
  int E = 0, logical_E = 0, EL = 0, H = 0, I = 0, TOPK = 0, TCAP = 0;
  int gin_k_sub = 0;
  int support_w4a8 = 1;
  int n_gin_ctx = 0;
  int lsa_mask = 0;
  int lsa_domain_size = 1;
  bool has_gin = false;
  double cross_socket_bar1_gbps = 0.0;
  bool fast_8g_bar1 = false;
  std::string selected_transport = "unsupported";
  int default_gin_mask = 0;
  int default_p2p_gate = -1;
  fe::ReturnCodec last_return_codec = fe::ReturnCodec::kLosslessInt8;
  int last_tile_mode = -1;
  bool last_fp8_hw_unpack = false;
  int last_staged_T = 0;
  int last_staged_act_dtype = -1;
  bool launched = false;
  int sm_count = 0;
  int mid64_occ_fp4 = 1;
  int mid64_occ_fp8 = 1;
  int mid64_occ_fp8_hw = 1;
  int mid64_nf_occ_fp4 = 1;
  int mid64_nf_occ_fp8 = 1;
  int mid64_nf_occ_fp8_hw = 1;
  int mid128_occ_fp4 = 1;
  int mid128_nf_occ_fp4 = 1;

  ncclComm_t comm = nullptr;
  ncclDevComm host_dev_comm{};
  ncclDevComm* device_dev_comm = nullptr;
  uint64_t* probe_d_ptrs = nullptr;
  int* probe_d_mask = nullptr;
  bool dev_comm_ok = false;

  void* sym_ptr = nullptr;
  ncclWindow_t win = nullptr;
  fe::SymOffsets off{};
  uint8_t* peer_lsa[fe::kMaxWorld] = {};

  uint8_t* x_stage = nullptr;
  uint8_t* x_sf_stage = nullptr;
  int64_t* topk_ids_stage = nullptr;
  float* topk_w_stage = nullptr;
  uint8_t* inter = nullptr;
  uint32_t* inter_s = nullptr;
  __nv_bfloat16* local_fold = nullptr;
  uint8_t* ret_stage = nullptr;
  uint16_t* ret_slot_of = nullptr;
  int* fcnt = nullptr;
  int* fcnt_sc = nullptr;
  uint64_t* g_ret_ring = nullptr;
  int* grp_l1_done = nullptr;
  uint64_t* fc2_rdy_ring = nullptr;
  uint64_t* grp_x_done = nullptr;
  uint8_t* x_pool = nullptr;
  uint32_t* x_sf_pool = nullptr;
  uint2* row_meta = nullptr;
  size_t max_rows = 0;
  size_t max_groups = 0;
  int* ulist = nullptr;
  int* pos_table = nullptr;
  uint16_t* u_tok_map = nullptr;
  int* p1_scratch = nullptr;
  fe::GinMap* gmap = nullptr;
  fe::GinCtrl* ctrl = nullptr;

  bool closed = false;
};

std::unordered_map<int64_t, UnifiedSession*> g_sessions;
int64_t g_next_sess = 1;

static fe::SymOffsets compute_offsets(int W, int EL, int H, int TOPK, int TCAP, int support_w4a8) {
  fe::SymOffsets o{};
  size_t cur = 0;
  auto take = [&](size_t bytes) -> size_t {
    size_t r = cur;
    cur = fe::align256(cur + std::max<size_t>(256, bytes));
    return r;
  };
  const size_t disp_row = support_w4a8 ? fe::disp_row_bytes_fp8(H) : fe::disp_row_bytes_fp4(H);
  const size_t meta_out_bytes = size_t(W) * fe::meta_ints(EL) * sizeof(int);
  const size_t meta_in_bytes = 2 * size_t(W) * fe::meta_ints_lsa(EL) * sizeof(int);
  const size_t stab_out_bytes = size_t(W) * size_t(TCAP) * TOPK * sizeof(uint2);
  const size_t stab_in_bytes =
      std::max(size_t(W) * size_t(TCAP) * TOPK, size_t(W) * size_t(EL) * size_t(TCAP)) *
      sizeof(uint2);
  const size_t disp_bytes = size_t(W) * size_t(TCAP) * disp_row;
  const int ret_cap = (TCAP <= 1024) ? (TCAP * TOPK) : (TCAP * 3);
  const size_t ret_bytes = size_t(std::max(W, TOPK)) * size_t(ret_cap) * fe::ret_row_bytes(H);
  const size_t ridx_bytes = size_t(W) * size_t(TCAP) * sizeof(uint16_t);
  const size_t small_comb_bytes =
      size_t(std::min(TCAP, fe::kSmallMaxT)) * TOPK * H * sizeof(__nv_bfloat16);
  const size_t stab_in_stride = fe::align256(std::max<size_t>(256, stab_in_bytes));
  const size_t disp_in_stride = fe::align256(std::max<size_t>(256, disp_bytes));
  const size_t ret_in_stride = fe::align256(std::max<size_t>(256, ret_bytes));
  const size_t ridx_in_stride = fe::align256(std::max<size_t>(256, ridx_bytes));
  const size_t lsa_disp_prog_stride =
      fe::align256(std::max<size_t>(256, size_t(W) * fe::kMaxCommLsa * 8 * sizeof(uint64_t)));
  o.meta_out = take(meta_out_bytes);
  o.meta_in = take(meta_in_bytes);
  o.stab2_out = take(stab_out_bytes);
  o.stab2_in = take(2 * stab_in_stride);
  o.stab2_in_stride = stab_in_stride;
  o.disp_out = take(disp_bytes);
  o.disp_in = take(2 * disp_in_stride);
  o.disp_in_stride = disp_in_stride;
  o.ret_pack_out = take(ret_bytes);
  o.ret_in = take(2 * ret_in_stride);
  o.ret_in_stride = ret_in_stride;
  o.ret_idx_out = take(ridx_bytes);
  o.ret_idx_in = take(2 * ridx_in_stride);
  o.ret_idx_in_stride = ridx_in_stride;
  o.small_comb = take(small_comb_bytes);
  o.lsa_meta_flag = take(size_t(W) * sizeof(int));
  o.lsa_disp_flag = take(size_t(W) * fe::kMaxSub * sizeof(int));
  o.lsa_disp_prog = take(2 * lsa_disp_prog_stride);
  o.lsa_disp_prog_stride = lsa_disp_prog_stride;
  o.lsa_ret_flag = take(size_t(W) * sizeof(int));
  o.lsa_exit_flag = take(size_t(W) * sizeof(int));
  o.total_bytes = cur;
  return o;
}

template <fe::ActDtype kAct, bool kFold = true, bool kHwUnpack = false>
static void configure_mid64_smem() {
  FUSED_EP_CUDA_CHECK(cudaFuncSetAttribute(fe::fused_ep_mid64_kernel<kAct, kFold, kHwUnpack>,
                                           cudaFuncAttributeMaxDynamicSharedMemorySize,
                                           fe::FusedEpMid64Geo<kAct, kHwUnpack>::kSmemBytes));
}

template <bool kFold = true>
static void configure_mid128_smem() {
  FUSED_EP_CUDA_CHECK(cudaFuncSetAttribute(fe::fused_ep_mid128_kernel<kFold>,
                                           cudaFuncAttributeMaxDynamicSharedMemorySize,
                                           fe::FusedEpMid128Geo::kSmemBytes));
}

// tma128 SMEM configured in fused_ep_tma128::configure_all_smem()

template <fe::ActDtype kAct>
static void configure_fast160_smem() {
  FUSED_EP_CUDA_CHECK(cudaFuncSetAttribute(fe::fused_ep_fast160_kernel<kAct>,
                                           cudaFuncAttributeMaxDynamicSharedMemorySize,
                                           fe::FusedEpFast160Geo<kAct>::kSmemBytes));
}

static constexpr double kDefaultFastBar1ThresholdGbps = 15.0;

static double get_fast_bar1_threshold_gbps() {
  const char* env = std::getenv("FLASHINFER_SM120_FUSED_EP_FAST_BAR1_GBPS");
  if (env && env[0]) {
    const double val = std::atof(env);
    if (std::isfinite(val) && val > 0.0) return val;
  }
  return kDefaultFastBar1ThresholdGbps;
}

struct TopologyClassification {
  int world = 1;
  int rank = 0;
  int lsa_mask = 1;
  int lsa_domain_size = 1;
  bool has_gin = false;
  int n_gin_ctx = 0;
  double cross_socket_bar1_gbps = 0.0;
  bool fast_8g_bar1 = false;
  std::string selected_transport = "unsupported";
  int default_gin_mask = 0;
  int default_p2p_gate = -1;
};

static TopologyClassification classify_topology_impl(int world, int rank, int lsa_mask,
                                                     int n_gin_ctx, double cross_socket_bar1_gbps,
                                                     double fast_bar1_thresh_gbps) {
  TopologyClassification topo{};
  topo.world = world;
  topo.rank = rank;
  const uint32_t valid_bits = (world >= 32) ? 0xFFFFFFFFu : ((1u << world) - 1u);
  const uint32_t self_bit = (1u << rank);
  const uint32_t lsa_u = (static_cast<uint32_t>(lsa_mask) & valid_bits) | self_bit;
  const uint32_t all_rem = valid_bits & ~self_bit;
  topo.lsa_mask = int(lsa_u);
  topo.lsa_domain_size = __builtin_popcount(lsa_u);
  topo.n_gin_ctx = std::max(0, n_gin_ctx);
  topo.has_gin = (topo.n_gin_ctx > 0);
  topo.cross_socket_bar1_gbps =
      (std::isfinite(cross_socket_bar1_gbps) && cross_socket_bar1_gbps > 0.0)
          ? cross_socket_bar1_gbps
          : 0.0;

  const bool all_lsa = ((lsa_u & all_rem) == all_rem);
  topo.fast_8g_bar1 =
      (world >= 8) && all_lsa && (topo.cross_socket_bar1_gbps >= fast_bar1_thresh_gbps);

  if (world <= 1) {
    topo.selected_transport = "all_lsa_bar1";
    topo.default_gin_mask = 0;
    topo.default_p2p_gate = -1;
  } else if (world < 8 && all_lsa) {
    topo.selected_transport = "all_lsa_bar1";
    topo.default_gin_mask = 0;
    topo.default_p2p_gate = -1;
  } else if (world >= 8 && topo.fast_8g_bar1) {
    topo.selected_transport = "all_lsa_bar1";
    topo.default_gin_mask = 0;
    topo.default_p2p_gate = 9;
  } else if (topo.has_gin) {
    uint32_t eff_lsa = lsa_u;
    if (world == 8 && all_lsa && !topo.fast_8g_bar1) {
      const uint32_t sock_mask = (rank < 4) ? 0x0Fu : 0xF0u;
      eff_lsa &= sock_mask;
    }
    const uint32_t remote_lsa = all_rem & eff_lsa;
    if (remote_lsa != 0u) {
      topo.selected_transport = "hybrid_lsa_gin";
      topo.default_gin_mask = int(all_rem & ~eff_lsa);
      topo.default_p2p_gate = -1;
    } else {
      topo.selected_transport = "all_gin";
      topo.default_gin_mask = int(all_rem);
      topo.default_p2p_gate = -1;
    }
  } else {
    topo.selected_transport = "unsupported";
    topo.default_gin_mask = 0;
    topo.default_p2p_gate = -1;
  }
  return topo;
}

static std::string build_unsupported_topology_message(const TopologyClassification& topo,
                                                      double fast_bar1_thresh_gbps) {
  std::ostringstream oss;
  oss << "Unsupported v10_ep topology on rank=" << topo.rank << " (world=" << topo.world
      << ", lsa_domain_size=" << topo.lsa_domain_size << ", lsa_mask=0x" << std::hex
      << topo.lsa_mask << std::dec << ", has_gin=" << (topo.has_gin ? "true" : "false")
      << ", n_gin_ctx=" << topo.n_gin_ctx << ", cross_socket_bar1_gbps=" << std::fixed
      << std::setprecision(2) << topo.cross_socket_bar1_gbps
      << " GB/s, fast_8g_threshold=" << fast_bar1_thresh_gbps << " GB/s): ";
  if (topo.world > topo.lsa_domain_size) {
    oss << "world (" << topo.world << ") exceeds LSA P2P domain size (" << topo.lsa_domain_size
        << ") and GDAKI GIN is unavailable (NCCL_GIN_TYPE_NONE). ";
  } else {
    oss << "cross-socket BAR1 P2P bandwidth (" << std::fixed << std::setprecision(2)
        << topo.cross_socket_bar1_gbps << " GB/s) is below the fast 8G PEX threshold ("
        << fast_bar1_thresh_gbps << " GB/s) and GDAKI GIN is unavailable. ";
  }
  oss << "This node lacks both fast 8G PCIe BAR1 P2P and GDAKI GIN. "
      << "Actionable fix: limit EP to a single P2P domain (e.g., world<="
      << std::max(1, topo.lsa_domain_size)
      << ", such as 4G single-socket) or enable host-proxy / standard NCCL all-to-all fallback.";
  return oss.str();
}

static fe::ReturnCodec resolve_return_codec_impl(int64_t tile_mode, int64_t world, int64_t rank,
                                                 uint32_t gmask, int64_t return_codec,
                                                 bool allow_lossy_return, bool* out_use_fp6) {
  FUSED_EP_CHECK(
      return_codec >= int64_t(fe::ReturnCodec::kLosslessAuto) &&
          return_codec <= int64_t(fe::ReturnCodec::kLossyFp6E2M3),
      "Invalid return_codec=", return_codec,
      "; expected kLosslessAuto(-1), kLosslessBf16(0), kLosslessInt8(1), or kLossyFp6E2M3(2)");
  const fe::ReturnCodec req = static_cast<fe::ReturnCodec>(return_codec);
  const bool want_fp6 = (req == fe::ReturnCodec::kLossyFp6E2M3);
  if (want_fp6) {
    FUSED_EP_CHECK(allow_lossy_return,
                   "ReturnCodec::kLossyFp6E2M3 requires explicit allow_lossy_return=True opt-in");
    const uint32_t all_rem = ((1u << world) - 1u) & ~(1u << rank);
    const bool is_all_gin = (gmask != 0u) && (gmask == all_rem);
    if (tile_mode == 9) {
      FUSED_EP_CHECK(
          is_all_gin,
          "ReturnCodec::kLossyFp6E2M3 on tile_mode=tma160 (9) requires all_gin transport "
          "(got gin_mask=0x",
          std::hex, gmask, ", all_rem=0x", all_rem, std::dec, ")");
    } else if (tile_mode != 5 && tile_mode != 10) {
      FUSED_EP_CHECK(
          false,
          "ReturnCodec::kLossyFp6E2M3 is only supported on tma128(5), tma160(9, all_gin), "
          "and tma256(10); got tile_mode=",
          tile_mode);
    }
    if (out_use_fp6) *out_use_fp6 = true;
    return fe::ReturnCodec::kLossyFp6E2M3;
  }
  if (out_use_fp6) *out_use_fp6 = false;
  const bool tile_uses_bf16 = (tile_mode == 1 || tile_mode == 2 || world <= 1);
  const fe::ReturnCodec native_lossless =
      tile_uses_bf16 ? fe::ReturnCodec::kLosslessBf16 : fe::ReturnCodec::kLosslessInt8;
  if (req != fe::ReturnCodec::kLosslessAuto && req != native_lossless) {
    FUSED_EP_CHECK(false, "Explicit return_codec=", return_codec,
                   " is unsupported on tile_mode=", tile_mode, " (world=", world,
                   "); native lossless codec is ", int(native_lossless),
                   " (pass ReturnCodec::kLosslessAuto(-1) for automatic lossless selection)");
  }
  return native_lossless;
}

static double probe_peer_bar1_bw_gbps_impl(UnifiedSession* s, int peer,
                                           size_t max_bytes = 2ULL * 1024 * 1024) {
  if (!s || peer < 0 || peer >= s->world || peer == s->rank) return 0.0;
  if (s->peer_lsa[peer] == nullptr) return 0.0;
  const size_t probe_bytes = std::min<size_t>(max_bytes, s->off.total_bytes) & ~size_t(15);
  if (probe_bytes < 4096) return 0.0;
  const size_t n_vec4 = probe_bytes / sizeof(uint4);
  const int blocks = std::min(std::max(1, s->sm_count), 32);
  constexpr int kProbeThreads = 256;
  constexpr int kTimedIters = 3;

  uint32_t* d_sink = nullptr;
  FUSED_EP_CUDA_CHECK(cudaMalloc(&d_sink, sizeof(uint32_t)));
  cudaEvent_t ev_start = nullptr, ev_stop = nullptr;
  FUSED_EP_CUDA_CHECK(cudaEventCreate(&ev_start));
  FUSED_EP_CUDA_CHECK(cudaEventCreate(&ev_stop));

  uint4* dst = reinterpret_cast<uint4*>(s->peer_lsa[peer]);
  fe::probe_bar1_write_kernel<<<blocks, kProbeThreads>>>(dst, n_vec4, d_sink);
  FUSED_EP_CUDA_CHECK(cudaDeviceSynchronize());

  FUSED_EP_CUDA_CHECK(cudaEventRecord(ev_start, nullptr));
  for (int it = 0; it < kTimedIters; ++it) {
    fe::probe_bar1_write_kernel<<<blocks, kProbeThreads>>>(dst, n_vec4, d_sink);
  }
  FUSED_EP_CUDA_CHECK(cudaEventRecord(ev_stop, nullptr));
  FUSED_EP_CUDA_CHECK(cudaEventSynchronize(ev_stop));

  float elapsed_ms = 0.0f;
  FUSED_EP_CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, ev_start, ev_stop));
  cudaEventDestroy(ev_start);
  cudaEventDestroy(ev_stop);
  cudaFree(d_sink);

  if (!(elapsed_ms > 0.0f)) return 0.0;
  return (double(probe_bytes) * double(kTimedIters)) / (double(elapsed_ms) * 1e6);
}

static void release_session_comm_only(UnifiedSession* s) {
  if (!s) return;
  if (s->device_dev_comm) {
    cudaFree(s->device_dev_comm);
    s->device_dev_comm = nullptr;
  }
  if (s->dev_comm_ok) {
    ncclDevCommDestroy(s->comm, &s->host_dev_comm);
    s->dev_comm_ok = false;
  }
  if (s->win) {
    ncclCommWindowDeregister(s->comm, s->win);
    s->win = nullptr;
  }
  if (s->sym_ptr) {
    ncclMemFree(s->sym_ptr);
    s->sym_ptr = nullptr;
  }
  s->closed = true;
  delete s;
}

static ffi::Map<ffi::String, ffi::Any> topology_to_map(const TopologyClassification& t,
                                                       fe::ReturnCodec last_codec,
                                                       int last_tile_mode = -1,
                                                       bool last_fp8_hw_unpack = false) {
  ffi::Map<ffi::String, ffi::Any> d;
  d.Set(ffi::String("world"), int64_t(t.world));
  d.Set(ffi::String("rank"), int64_t(t.rank));
  d.Set(ffi::String("lsa_mask"), int64_t(t.lsa_mask));
  d.Set(ffi::String("lsa_domain_size"), int64_t(t.lsa_domain_size));
  d.Set(ffi::String("has_gin"), t.has_gin);
  d.Set(ffi::String("n_gin_ctx"), int64_t(t.n_gin_ctx));
  d.Set(ffi::String("cross_socket_bar1_gbps"), t.cross_socket_bar1_gbps);
  d.Set(ffi::String("fast_8g_bar1"), t.fast_8g_bar1);
  d.Set(ffi::String("selected_transport"), ffi::String(t.selected_transport));
  d.Set(ffi::String("default_gin_mask"), int64_t(t.default_gin_mask));
  d.Set(ffi::String("default_p2p_gate"), int64_t(t.default_p2p_gate));
  d.Set(ffi::String("last_return_codec"), int64_t(last_codec));
  d.Set(ffi::String("last_tile_mode"), int64_t(last_tile_mode));
  d.Set(ffi::String("last_fp8_hw_unpack"), bool(last_fp8_hw_unpack));
  return d;
}

void destroy_session(int64_t handle) {
  auto it = g_sessions.find(handle);
  if (it == g_sessions.end()) return;
  UnifiedSession* s = it->second;
  g_sessions.erase(it);
  if (s->closed) {
    delete s;
    return;
  }
  ffi::CUDADeviceGuard guard(s->device);
  cudaDeviceSynchronize();
  cudaFree(s->x_stage);
  cudaFree(s->x_sf_stage);
  cudaFree(s->topk_ids_stage);
  cudaFree(s->topk_w_stage);
  cudaFree(s->inter);
  cudaFree(s->inter_s);
  cudaFree(s->local_fold);
  cudaFree(s->ret_stage);
  cudaFree(s->ret_slot_of);
  cudaFree(s->fcnt);
  cudaFree(s->fcnt_sc);
  cudaFree(s->g_ret_ring);
  cudaFree(s->grp_l1_done);
  cudaFree(s->fc2_rdy_ring);
  if (s->grp_x_done) cudaFree(s->grp_x_done);
  if (s->x_pool) cudaFree(s->x_pool);
  if (s->x_sf_pool) cudaFree(s->x_sf_pool);
  if (s->row_meta) cudaFree(s->row_meta);
  cudaFree(s->ulist);
  cudaFree(s->pos_table);
  cudaFree(s->u_tok_map);
  if (s->p1_scratch) cudaFree(s->p1_scratch);
  cudaFree(s->gmap);
  cudaFree(s->ctrl);
  if (s->probe_d_ptrs) cudaFree(s->probe_d_ptrs);
  if (s->probe_d_mask) cudaFree(s->probe_d_mask);
  if (s->device_dev_comm) cudaFree(s->device_dev_comm);
  if (s->dev_comm_ok) ncclDevCommDestroy(s->comm, &s->host_dev_comm);
  if (s->win) ncclCommWindowDeregister(s->comm, s->win);
  if (s->sym_ptr) ncclMemFree(s->sym_ptr);
  s->closed = true;
  delete s;
}

void stage_bf16(int64_t handle, TensorView x_bf16, TensorView topk_ids, TensorView topk_w,
                int64_t act_dtype) {
  auto it = g_sessions.find(handle);
  FUSED_EP_CHECK(it != g_sessions.end(), "invalid UnifiedSession handle");
  UnifiedSession* s = it->second;
  ffi::CUDADeviceGuard guard(s->device);
  FUSED_EP_CHECK(
      tv_is_cuda(x_bf16) && tv_device_id(x_bf16) == s->device && tv_is_contiguous(x_bf16) &&
          tv_is_bf16(x_bf16) && x_bf16.ndim() == 2 && x_bf16.size(1) == s->H,
      "stage_bf16: x_bf16 must be contiguous CUDA bf16 [T, H] on session device ", s->device);
  const int T = int(x_bf16.size(0));
  FUSED_EP_CHECK(T >= 0 && T <= s->TCAP, "T out of range");
  FUSED_EP_CHECK(tv_is_cuda(topk_ids) && tv_device_id(topk_ids) == s->device &&
                     tv_is_contiguous(topk_ids) && tv_is_int64(topk_ids) && topk_ids.ndim() == 2 &&
                     topk_ids.size(0) == T && topk_ids.size(1) == s->TOPK,
                 "stage_bf16: topk_ids must be contiguous CUDA int64 [T, TOPK] on session device ",
                 s->device);
  FUSED_EP_CHECK(tv_is_cuda(topk_w) && tv_device_id(topk_w) == s->device &&
                     tv_is_contiguous(topk_w) && tv_is_fp32(topk_w) && topk_w.ndim() == 2 &&
                     topk_w.size(0) == T && topk_w.size(1) == s->TOPK,
                 "stage_bf16: topk_w must be contiguous CUDA float32 [T, TOPK] on session device ",
                 s->device);
  if (act_dtype == 1) FUSED_EP_CHECK(s->support_w4a8, "session created with support_w4a8=0");
  s->last_staged_T = T;
  s->last_staged_act_dtype = int(act_dtype);
  if (T == 0) return;
  FUSED_EP_CHECK(tv_is_contiguous(x_bf16) && tv_is_bf16(x_bf16));
  FUSED_EP_CHECK(tv_is_contiguous(topk_ids) && tv_is_int64(topk_ids));
  FUSED_EP_CHECK(tv_is_contiguous(topk_w) && tv_is_fp32(topk_w));
  const int nblk = T * (s->H / 32);
  const int threads = 256;
  const int blocks = (std::max(nblk, T * s->TOPK) + threads - 1) / threads;
  cudaStream_t stream = get_stream(DLDevice{kDLCUDA, s->device});
  if (act_dtype == 1) {
    fe::quant_stage_kernel<fe::ActDtype::kFP8><<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16.data_ptr()), s->x_stage, s->x_sf_stage,
        reinterpret_cast<const int64_t*>(topk_ids.data_ptr()),
        reinterpret_cast<const float*>(topk_w.data_ptr()), s->topk_ids_stage, s->topk_w_stage, T,
        s->H, s->TOPK, 1);
  } else {
    fe::quant_stage_kernel<fe::ActDtype::kMXFP4><<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16.data_ptr()), s->x_stage, s->x_sf_stage,
        reinterpret_cast<const int64_t*>(topk_ids.data_ptr()),
        reinterpret_cast<const float*>(topk_w.data_ptr()), s->topk_ids_stage, s->topk_w_stage, T,
        s->H, s->TOPK, 1);
  }
  FUSED_EP_CUDA_CHECK(cudaGetLastError());
}

void launch_fused_ep(int64_t handle, TensorView x_act, TensorView x_sf, TensorView topk_ids,
                     TensorView topk_w, TensorView out, TensorView w1_fp4, TensorView w2_fp4,
                     TensorView w1_sfb, TensorView w2_sfb, int64_t act_dtype, int64_t scale_layout,
                     int64_t gin_mask, int64_t k_sub, int64_t lag, int64_t skew_cpi,
                     int64_t ret_batch, double swiglu_limit, double routed_scale, int64_t record_ts,
                     int64_t use_staged, int64_t comm_per_gin, int64_t comm_per_lsa,
                     int64_t tile_mode, int64_t n_comm_lsa, int64_t pf0_bytes, int64_t fused_bf16,
                     int64_t zero_barrier, ffi::Optional<TensorView> expert_remap, int64_t p2p_gate,
                     int64_t return_codec, bool allow_lossy_return, int64_t tokens_bound,
                     int64_t fp8_unpack_mode) {
  auto it = g_sessions.find(handle);
  FUSED_EP_CHECK(it != g_sessions.end(), "invalid UnifiedSession handle");
  UnifiedSession* s = it->second;
  ffi::CUDADeviceGuard guard(s->device);

  const int T = int(out.size(0));
  FUSED_EP_CHECK(T >= 0 && T <= s->TCAP, "T=", T, " out of [0, ", s->TCAP, "]");
  FUSED_EP_CHECK(tv_is_cuda(out) && tv_device_id(out) == s->device && tv_is_contiguous(out) &&
                     tv_is_bf16(out) && out.ndim() == 2 && out.size(1) == s->H,
                 "out must be contiguous CUDA bf16 [T, H] on session device ", s->device);
  FUSED_EP_CHECK(act_dtype == 0 || act_dtype == 1, "act_dtype must be 0 (MXFP4) or 1 (FP8)");
  if (act_dtype == 1) FUSED_EP_CHECK(s->support_w4a8, "session created with support_w4a8=0");
  FUSED_EP_CHECK(k_sub >= 1 && k_sub <= fe::kMaxSub && s->EL % k_sub == 0, "k_sub=", k_sub,
                 " invalid for EL=", s->EL);

  const uint32_t gmask = uint32_t(gin_mask) & ((1u << s->world) - 1u) & ~(1u << s->rank);
  const bool has_gin = (gmask != 0u);
  if (has_gin) {
    FUSED_EP_CHECK(s->n_gin_ctx >= 1, "GIN requested (gin_mask=", gin_mask,
                   ") but GIN unavailable");
    if (s->gin_k_sub != 0) {
      FUSED_EP_CHECK(s->gin_k_sub == int(k_sub),
                     "k_sub cannot change across GIN calls in the same session (was ", s->gin_k_sub,
                     ", got ", k_sub, ")");
    }
  }
  FUSED_EP_CHECK(tile_mode >= 0 && tile_mode <= 10, "invalid tile_mode: ", tile_mode);
  if (tile_mode == 8) {
    FUSED_EP_CHECK(!has_gin, "TileMode::kFast160 requires pure LSA (gin_mask==0)");
    FUSED_EP_CHECK(s->H % 256 == 0 && s->I % 128 == 0,
                   "TileMode::kFast160 requires H%256==0, I%128==0");
  }
  if (tile_mode == 5 || tile_mode == 9 || tile_mode == 10) {
    FUSED_EP_CHECK(s->H % 256 == 0 && s->I % 128 == 0,
                   "TileMode::kTmaX128/kTma160/kTmaX256 requires H%256==0, I%128==0");
    if (s->x_pool == nullptr) {
      const size_t x_row_max = s->support_w4a8 ? size_t(s->H) : size_t(s->H / 2);
      const size_t xsf_w = size_t(fe::inter_s_words(s->H));
      FUSED_EP_CUDA_CHECK(cudaMalloc(&s->x_pool, s->max_rows * x_row_max));
      FUSED_EP_CUDA_CHECK(cudaMalloc(&s->x_sf_pool, s->max_rows * xsf_w * sizeof(uint32_t)));
      FUSED_EP_CUDA_CHECK(cudaMalloc(&s->grp_x_done, s->max_groups * sizeof(uint64_t)));
      FUSED_EP_CUDA_CHECK(cudaMemset(s->grp_x_done, 0, s->max_groups * sizeof(uint64_t)));
    }
    if (s->row_meta == nullptr) {
      FUSED_EP_CUDA_CHECK(cudaMalloc(&s->row_meta, s->max_rows * sizeof(uint2)));
    }
  }
  if (tile_mode == 1 || tile_mode == 2) {
    FUSED_EP_CHECK(!has_gin, "TileMode::kSmall128 requires pure LSA (gin_mask==0)");
    FUSED_EP_CHECK(T <= fe::kSmallMaxT, "TileMode::kSmall128 requires T <= ", fe::kSmallMaxT);
    FUSED_EP_CHECK(s->H % 256 == 0 && s->I % 256 == 0,
                   "TileMode::kSmall128 requires H,I % 256 == 0");
  }
  if (tile_mode == 3 || tile_mode == 4 || tile_mode == 6 || tile_mode == 7) {
    FUSED_EP_CHECK(!has_gin, "TileMode::kMid64/kMid128 requires pure LSA (gin_mask==0)");
    FUSED_EP_CHECK(s->H % 256 == 0 && s->I % 256 == 0,
                   "TileMode::kMid64/kMid128 requires H,I % 256 == 0");
    if (tile_mode == 6 || tile_mode == 7) {
      FUSED_EP_CHECK(act_dtype == 0, "TileMode::kMid128 currently supports act_dtype==0 (MXFP4)");
    }
  }
  for (int d = 0; d < s->world; ++d) {
    if (d == s->rank) continue;
    if (((gmask >> d) & 1u) == 0u) {
      FUSED_EP_CHECK(s->peer_lsa[d] != nullptr, "peer ", d, " marked as LSA (gin_mask=", gin_mask,
                     ") but is not LSA-reachable (lsa_mask=", s->lsa_mask, ")");
    }
  }
  bool use_fp6_ret = false;
  const fe::ReturnCodec active_codec = resolve_return_codec_impl(
      tile_mode, s->world, s->rank, gmask, return_codec, allow_lossy_return, &use_fp6_ret);
  FUSED_EP_CHECK(scale_layout == 0 || scale_layout == 1, "scale_layout must be 0 or 1; got ",
                 scale_layout);
  FUSED_EP_CHECK(
      tv_is_cuda(w1_fp4) && tv_is_cuda(w2_fp4) && tv_is_cuda(w1_sfb) && tv_is_cuda(w2_sfb),
      "weights and scales must be CUDA tensors");
  FUSED_EP_CHECK(tv_device_id(w1_fp4) == s->device && tv_device_id(w2_fp4) == s->device &&
                     tv_device_id(w1_sfb) == s->device && tv_device_id(w2_sfb) == s->device &&
                     tv_device_id(out) == s->device,
                 "all EP tensors must reside on session CUDA device ", s->device);
  FUSED_EP_CHECK(tv_is_contiguous(w1_fp4) && tv_is_contiguous(w2_fp4) && tv_is_contiguous(w1_sfb) &&
                     tv_is_contiguous(w2_sfb),
                 "weights and scales must be contiguous CUDA tensors");
  FUSED_EP_CHECK(int64_t(w1_fp4.numel()) * int64_t(tv_elem_bytes(w1_fp4)) >=
                     int64_t(s->EL) * 2 * s->I * (s->H / 2),
                 "w1_fp4 byte storage too small for EL=", s->EL);
  FUSED_EP_CHECK(int64_t(w2_fp4.numel()) * int64_t(tv_elem_bytes(w2_fp4)) >=
                     int64_t(s->EL) * s->H * (s->I / 2),
                 "w2_fp4 byte storage too small for EL=", s->EL);
  FUSED_EP_CHECK(s->world == 1 || tokens_bound >= 0,
                 "Multi-rank EP requires collective tokens_bound >= 0 (got ", tokens_bound, ")");
  if (tokens_bound >= 0) {
    FUSED_EP_CHECK(T <= tokens_bound && tokens_bound <= s->TCAP, "T=", T,
                   " must be <= tokens_bound=", tokens_bound, " <= TCAP=", s->TCAP);
  }

  fe::FusedEpArgs a{};
  if (fused_bf16) {
    FUSED_EP_CHECK(!has_gin, "fused_bf16 in-kernel quant requires pure LSA (gin_mask==0)");
    FUSED_EP_CHECK(tile_mode != 5 && tile_mode != 8 && tile_mode != 9 && tile_mode != 10,
                   "fused_bf16 not supported for fast160/tma128/tma160/tma256");
    FUSED_EP_CHECK(tv_is_cuda(x_act) && tv_device_id(x_act) == s->device &&
                       tv_is_contiguous(x_act) && tv_is_bf16(x_act) && x_act.ndim() == 2 &&
                       x_act.size(0) == T && x_act.size(1) == s->H,
                   "fused_bf16 x_bf16 must be contiguous CUDA bf16 [T, H] on session device");
    FUSED_EP_CHECK(tv_is_cuda(topk_ids) && tv_device_id(topk_ids) == s->device &&
                       tv_is_contiguous(topk_ids) && tv_is_int64(topk_ids) &&
                       topk_ids.ndim() == 2 && topk_ids.size(0) == T && topk_ids.size(1) == s->TOPK,
                   "topk_ids must be contiguous CUDA int64 [T, TOPK] on session device");
    FUSED_EP_CHECK(tv_is_cuda(topk_w) && tv_device_id(topk_w) == s->device &&
                       tv_is_contiguous(topk_w) && tv_is_fp32(topk_w) && topk_w.ndim() == 2 &&
                       topk_w.size(0) == T && topk_w.size(1) == s->TOPK,
                   "topk_w must be contiguous CUDA float32 [T, TOPK] on session device");
    a.x_bf16 = reinterpret_cast<const __nv_bfloat16*>(x_act.data_ptr());
    a.x_act = nullptr;
    a.x_sf = nullptr;
    a.topk_ids = reinterpret_cast<const int64_t*>(topk_ids.data_ptr());
    a.topk_w = reinterpret_cast<const float*>(topk_w.data_ptr());
  } else if (use_staged) {
    FUSED_EP_CHECK(T == s->last_staged_T, "staged BF16 launch out.size(0)=", T,
                   " != last_staged_T=", s->last_staged_T);
    FUSED_EP_CHECK(s->last_staged_act_dtype == int(act_dtype),
                   "staged BF16 act_dtype mismatch: staged=", s->last_staged_act_dtype,
                   ", launch=", act_dtype);
    a.x_bf16 = nullptr;
    a.x_act = s->x_stage;
    a.x_sf = s->x_sf_stage;
    a.topk_ids = s->topk_ids_stage;
    a.topk_w = s->topk_w_stage;
  } else {
    const int64_t x_row = (act_dtype == 1) ? s->H : (s->H / 2);
    FUSED_EP_CHECK(tv_is_cuda(x_act) && tv_device_id(x_act) == s->device &&
                       tv_is_contiguous(x_act) &&
                       int64_t(x_act.numel()) * int64_t(tv_elem_bytes(x_act)) >= int64_t(T) * x_row,
                   "x_act must be contiguous CUDA tensor on session device with >= T*x_row bytes");
    FUSED_EP_CHECK(
        tv_is_cuda(x_sf) && tv_device_id(x_sf) == s->device && tv_is_contiguous(x_sf) &&
            int64_t(x_sf.numel()) * int64_t(tv_elem_bytes(x_sf)) >= int64_t(T) * (s->H / 32),
        "x_sf must be contiguous CUDA tensor on session device with >= T*(H/32) bytes");
    FUSED_EP_CHECK(tv_is_cuda(topk_ids) && tv_device_id(topk_ids) == s->device &&
                       tv_is_contiguous(topk_ids) && tv_is_int64(topk_ids) &&
                       topk_ids.ndim() == 2 && topk_ids.size(0) == T && topk_ids.size(1) == s->TOPK,
                   "topk_ids must be contiguous CUDA int64 [T, TOPK] on session device");
    FUSED_EP_CHECK(tv_is_cuda(topk_w) && tv_device_id(topk_w) == s->device &&
                       tv_is_contiguous(topk_w) && tv_is_fp32(topk_w) && topk_w.ndim() == 2 &&
                       topk_w.size(0) == T && topk_w.size(1) == s->TOPK,
                   "topk_w must be contiguous CUDA float32 [T, TOPK] on session device");
    a.x_bf16 = nullptr;
    a.x_act = reinterpret_cast<const uint8_t*>(x_act.data_ptr());
    a.x_sf = reinterpret_cast<const uint8_t*>(x_sf.data_ptr());
    a.topk_ids = reinterpret_cast<const int64_t*>(topk_ids.data_ptr());
    a.topk_w = reinterpret_cast<const float*>(topk_w.data_ptr());
  }
  a.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  if (expert_remap.has_value()) {
    FUSED_EP_CHECK(expert_remap.value().numel() == s->logical_E, "expert_remap length ",
                   expert_remap.value().numel(), " != session logical_E=", s->logical_E);
    FUSED_EP_CHECK(
        tv_is_cuda(expert_remap.value()) && tv_device_id(expert_remap.value()) == s->device &&
            tv_is_contiguous(expert_remap.value()) && tv_is_int32(expert_remap.value()),
        "expert_remap must be contiguous CUDA int32 tensor on session device ", s->device);
    a.expert_remap = reinterpret_cast<const int32_t*>(expert_remap.value().data_ptr());
    a.remap_len = int(expert_remap.value().numel());
  } else {
    FUSED_EP_CHECK(s->logical_E == s->E, "Padded EP session (logical_E=", s->logical_E,
                   " != physical E=", s->E,
                   ") requires an explicit int32[logical_E] expert_remap tensor");
    a.expert_remap = nullptr;
    a.remap_len = 0;
  }
  a.w1_ptr = reinterpret_cast<const uint8_t*>(w1_fp4.data_ptr());
  a.w2_ptr = reinterpret_cast<const uint8_t*>(w2_fp4.data_ptr());
  a.w1_sfb = reinterpret_cast<const uint32_t*>(w1_sfb.data_ptr());
  a.w2_sfb = reinterpret_cast<const uint32_t*>(w2_sfb.data_ptr());
  a.scale_layout = int(scale_layout);
  if (scale_layout == 1) {
    a.w1s_stride_u32 = size_t(s->H / 128) * (2 * s->I / 16) * 16;
    a.w2s_stride_u32 = size_t(s->I / 128) * (s->H / 16) * 16;
  } else {
    a.w1s_stride_u32 = size_t(2 * s->I) * (s->H / 32) / 4;
    a.w2s_stride_u32 = size_t(s->H) * (s->I / 32) / 4;
  }
  FUSED_EP_CHECK(size_t(w1_sfb.numel()) * size_t(tv_elem_bytes(w1_sfb)) >=
                     size_t(s->EL) * a.w1s_stride_u32 * sizeof(uint32_t),
                 "w1_sfb byte storage too small for EL=", s->EL, ", scale_layout=", scale_layout);
  FUSED_EP_CHECK(size_t(w2_sfb.numel()) * size_t(tv_elem_bytes(w2_sfb)) >=
                     size_t(s->EL) * a.w2s_stride_u32 * sizeof(uint32_t),
                 "w2_sfb byte storage too small for EL=", s->EL, ", scale_layout=", scale_layout);

  // Collective token bound (never diverge across ranks on heterogeneous local T!)
  const int64_t T_coll = (tokens_bound >= 0) ? tokens_bound : int64_t(T);

  // Explicit fp8_unpack_mode: 0 = strict SW unpack (overrides all env/heuristics),
  //                          -1 = env/heuristic auto, 1 = allow HW unpack.
  const bool use_hw_unpack_fp8 = [&]() {
    if (fp8_unpack_mode == 0) return false;
    if (fp8_unpack_mode > 0) return true;
    const char* env = nullptr;
    return (env && env[0] && std::atoi(env) != 0);
  }();
  int n_lsa_peers_l256 = 0;
  for (int w = 0; w < s->world; ++w) {
    if (w != s->rank && (((gin_mask >> w) & 1u) == 0u)) ++n_lsa_peers_l256;
  }
  bool use_prog_l256 =
      (!has_gin && !fused_bf16 &&
       (s->world <= 4 || s->EL <= 16 || (s->EL <= 32 && act_dtype == 1 && T_coll <= 256))) ||
      has_gin;
  if (act_dtype == 1) {
    const char* env_p = nullptr;
    if (env_p && env_p[0]) {
      if (env_p[0] == '0')
        use_prog_l256 = false;
      else if (env_p[0] == '1')
        use_prog_l256 = true;
    } else if (!has_gin) {
      use_prog_l256 = false;
    }
  }
  if (fused_bf16) use_prog_l256 = false;
  const bool use_hw_unpack_l256 = [&]() {
    if (act_dtype != 1 || scale_layout != 1 || use_prog_l256) return false;
    if (fp8_unpack_mode == 0) return false;
    if (fp8_unpack_mode > 0) return true;
    const char* env = nullptr;
    if (env && env[0]) {
      if (env[0] == '0') return false;
      if (env[0] == '1') return true;
    }
    return (s->sm_count <= 128 || s->I <= 1536 || (!has_gin && T_coll <= 512 && s->H <= 6144));
  }();
  if (tile_mode == 0 || tile_mode == 3 || tile_mode == 4 || tile_mode == 5 || tile_mode == 6 ||
      tile_mode == 7 || tile_mode == 8 || tile_mode == 9 || tile_mode == 10) {
    const uint32_t tma_mode =
        (tile_mode == 6 || tile_mode == 7)
            ? 2u
            : ((tile_mode == 3 || tile_mode == 4)
                   ? ((act_dtype == 1) ? (use_hw_unpack_fp8 ? 1u : 0u) : 2u)
                   : ((tile_mode == 5 || tile_mode == 9 || tile_mode == 10)
                          ? ((act_dtype == 1 && use_hw_unpack_fp8) ? 1u : 0u)
                          : ((tile_mode == 0) ? ((act_dtype == 1 && use_hw_unpack_l256) ? 1u : 0u)
                                              : ((act_dtype == 1) ? 1u : 0u))));
    const uint32_t box_m = (tile_mode == 3 || tile_mode == 4)
                               ? 64u
                               : ((tile_mode == 5 || tile_mode == 6 || tile_mode == 7 ||
                                   tile_mode == 8 || tile_mode == 9)
                                      ? 128u
                                      : 256u);
    a.w1_tmap = get_weight_tmap(w1_fp4.data_ptr(), uint64_t(s->EL) * 2 * s->I, uint64_t(s->H / 2),
                                box_m, tma_mode);
    a.w2_tmap = get_weight_tmap(w2_fp4.data_ptr(), uint64_t(s->EL) * s->H, uint64_t(s->I / 2),
                                box_m, tma_mode);
    if (tile_mode == 5 || tile_mode == 9 || tile_mode == 10) {
      const uint32_t x_tma_mode = (act_dtype == 1) ? 2u : 0u;  // UINT8 SW128 (FP8) or SW64 (FP4)
      const uint32_t x_box_m = (tile_mode == 9) ? 32u : ((tile_mode == 10) ? 64u : 128u);
      const uint64_t x_kbytes = (act_dtype == 1) ? uint64_t(s->H) : uint64_t(s->H / 2);
      const uint64_t i_kbytes = (act_dtype == 1) ? uint64_t(s->I) : uint64_t(s->I / 2);
      a.x_tmap = get_weight_tmap(s->x_pool, uint64_t(s->max_rows), x_kbytes, x_box_m, x_tma_mode);
      a.inter_tmap =
          get_weight_tmap(s->inter, uint64_t(s->max_rows), i_kbytes, x_box_m, x_tma_mode);
    }
  }

  a.dev_comm = s->device_dev_comm;
  a.win = s->win;
  a.sym_local = reinterpret_cast<uint8_t*>(s->sym_ptr);
  for (int d = 0; d < s->world; ++d) a.peer_lsa[d] = s->peer_lsa[d];
  a.off = s->off;

  a.inter = s->inter;
  a.inter_s = s->inter_s;
  a.local_fold = s->local_fold;
  a.ret_stage = s->ret_stage;
  a.ret_slot_of = s->ret_slot_of;
  a.fcnt = s->fcnt;
  a.fcnt_sc = s->fcnt_sc;
  a.g_ret_ring = s->g_ret_ring;
  a.grp_l1_done = s->grp_l1_done;
  a.fc2_rdy_ring = s->fc2_rdy_ring;
  a.grp_x_done = s->grp_x_done;
  a.x_pool = s->x_pool;
  a.x_sf_pool = s->x_sf_pool;
  a.row_meta = s->row_meta;
  a.ulist = s->ulist;
  a.pos_table = s->pos_table;
  a.u_tok_map = s->u_tok_map;
  a.p1_scratch = s->p1_scratch;
  a.gmap = s->gmap;
  a.ctrl = s->ctrl;

  a.T = T;
  a.H = s->H;
  a.I = s->I;
  a.EL = s->EL;
  a.el_logical = (s->logical_E > 0 && s->logical_E < s->E)
                     ? std::max(1, (s->logical_E + s->world - 1) / s->world)
                     : s->EL;
  a.W = s->world;
  a.TOPK = s->TOPK;
  a.TCAP = s->TCAP;
  a.ret_cap = (s->TCAP <= 1024) ? (s->TCAP * s->TOPK) : (s->TCAP * 3);
  a.rank = s->rank;
  a.K_SUB = int(k_sub);
  a.lag = int(lag);
  a.skew_cpi = int(skew_cpi);
  a.n_gin_ctx = s->n_gin_ctx;
  a.gin_mask = gmask;
  a.comm_per_gin = int(comm_per_gin);
  a.comm_per_lsa = int(comm_per_lsa);
  const int nc_cap =
      (tile_mode == 2) ? 4 : ((tile_mode == 1) ? fe::kSmallMaxComm : fe::kMaxCommLsa);
  a.n_comm_lsa = std::max(1, std::min(nc_cap, int(n_comm_lsa)));
  a.pf0_bytes = int(pf0_bytes);
  a.ret_batch = int(ret_batch);
  a.swiglu_limit = float(swiglu_limit);
  a.routed_scale = float(routed_scale);
  a.record_ts = int(record_ts);
  a.zero_barrier =
      (zero_barrier != 0 && (tile_mode == 0 || tile_mode == 5 || tile_mode == 9 || tile_mode == 10))
          ? 1
          : 0;
  if (p2p_gate != -2) {
    a.p2p_gate = int(p2p_gate);
  } else {
    const char* env_pg = nullptr;
    a.p2p_gate = (env_pg != nullptr && env_pg[0] != '\0') ? std::atoi(env_pg) : -1;
  }
  a.fp8_pace_sched = 0u;
  a.fp8_pace_sched_skew = 0u;
  a.tune_flags = 0u;

  if (has_gin && s->gin_k_sub == 0) s->gin_k_sub = int(k_sub);
  s->launched = true;
  cudaStream_t stream = get_stream(DLDevice{kDLCUDA, s->device});
  if (record_ts != 0) {
    FUSED_EP_CUDA_CHECK(cudaMemsetAsync(s->ctrl->prof, 0, sizeof(s->ctrl->prof), stream));
  }
  s->last_return_codec = active_codec;
  s->last_tile_mode = int(tile_mode);
  if (act_dtype == 1) {
    const bool is_hw_only_fp8_tile = (tile_mode == 8);
    if (fp8_unpack_mode == 0 && is_hw_only_fp8_tile) {
      FUSED_EP_CHECK(
          false, "Strict W4A8 SW unpack (fp8_unpack_mode=0) is unsupported on HW-only tile_mode=",
          tile_mode,
          "; use large256(0), small128(1/2), mid64(3/4), tma128(5), tma160(9), or tma256(10)");
    }
    if (tile_mode == 0)
      s->last_fp8_hw_unpack = use_hw_unpack_l256;
    else if (tile_mode == 3 || tile_mode == 4 || tile_mode == 5 || tile_mode == 9 ||
             tile_mode == 10)
      s->last_fp8_hw_unpack = use_hw_unpack_fp8;
    else if (is_hw_only_fp8_tile)
      s->last_fp8_hw_unpack = true;
    else
      s->last_fp8_hw_unpack = false;
  } else {
    s->last_fp8_hw_unpack = false;
  }
  void* params[] = {&a};
  if (tile_mode == 1 || tile_mode == 2) {
    const bool nh2 = (tile_mode == 2);
    if (act_dtype == 0) {
      const void* fn =
          nh2 ? reinterpret_cast<const void*>(fe::fused_ep_small128_kernel<fe::ActDtype::kMXFP4, 2>)
              : reinterpret_cast<const void*>(
                    fe::fused_ep_small128_kernel<fe::ActDtype::kMXFP4, 4>);
      FUSED_EP_CUDA_CHECK(cudaLaunchCooperativeKernel(fn, dim3(s->sm_count),
                                                      dim3(fe::kSmallThreads), params, 0, stream));
    } else {
      const void* fn =
          nh2 ? reinterpret_cast<const void*>(fe::fused_ep_small128_kernel<fe::ActDtype::kFP8, 2>)
              : reinterpret_cast<const void*>(fe::fused_ep_small128_kernel<fe::ActDtype::kFP8, 4>);
      FUSED_EP_CUDA_CHECK(cudaLaunchCooperativeKernel(fn, dim3(s->sm_count),
                                                      dim3(fe::kSmallThreads), params, 0, stream));
    }
    return;
  }
  if (tile_mode == 3 || tile_mode == 4) {
    const bool fold = (tile_mode == 3);
    if (act_dtype == 0) {
      const void* fn = fold ? reinterpret_cast<const void*>(
                                  fe::fused_ep_mid64_kernel<fe::ActDtype::kMXFP4, true, false>)
                            : reinterpret_cast<const void*>(
                                  fe::fused_ep_mid64_kernel<fe::ActDtype::kMXFP4, false, false>);
      const int occ = fold ? s->mid64_occ_fp4 : s->mid64_nf_occ_fp4;
      FUSED_EP_CUDA_CHECK(cudaLaunchCooperativeKernel(
          fn, dim3(occ * s->sm_count), dim3(fe::kMidThreads), params,
          fe::FusedEpMid64Geo<fe::ActDtype::kMXFP4, false>::kSmemBytes, stream));
    } else if (use_hw_unpack_fp8) {
      const void* fn = fold ? reinterpret_cast<const void*>(
                                  fe::fused_ep_mid64_kernel<fe::ActDtype::kFP8, true, true>)
                            : reinterpret_cast<const void*>(
                                  fe::fused_ep_mid64_kernel<fe::ActDtype::kFP8, false, true>);
      const int occ = fold ? s->mid64_occ_fp8_hw : s->mid64_nf_occ_fp8_hw;
      FUSED_EP_CUDA_CHECK(cudaLaunchCooperativeKernel(
          fn, dim3(occ * s->sm_count), dim3(fe::kMidThreads), params,
          fe::FusedEpMid64Geo<fe::ActDtype::kFP8, true>::kSmemBytes, stream));
    } else {
      const void* fn = fold ? reinterpret_cast<const void*>(
                                  fe::fused_ep_mid64_kernel<fe::ActDtype::kFP8, true, false>)
                            : reinterpret_cast<const void*>(
                                  fe::fused_ep_mid64_kernel<fe::ActDtype::kFP8, false, false>);
      const int occ = fold ? s->mid64_occ_fp8 : s->mid64_nf_occ_fp8;
      FUSED_EP_CUDA_CHECK(cudaLaunchCooperativeKernel(
          fn, dim3(occ * s->sm_count), dim3(fe::kMidThreads), params,
          fe::FusedEpMid64Geo<fe::ActDtype::kFP8, false>::kSmemBytes, stream));
    }
    return;
  }
  if (tile_mode == 6 || tile_mode == 7) {
    const bool fold = (tile_mode == 6);
    const void* fn = fold ? reinterpret_cast<const void*>(fe::fused_ep_mid128_kernel<true>)
                          : reinterpret_cast<const void*>(fe::fused_ep_mid128_kernel<false>);
    const int occ = fold ? s->mid128_occ_fp4 : s->mid128_nf_occ_fp4;
    FUSED_EP_CUDA_CHECK(cudaLaunchCooperativeKernel(fn, dim3(occ * s->sm_count),
                                                    dim3(fe::kMidThreads), params,
                                                    fe::FusedEpMid128Geo::kSmemBytes, stream));
    return;
  }
  if (tile_mode == 8) {
    if (act_dtype == 0) {
      FUSED_EP_CUDA_CHECK(cudaLaunchCooperativeKernel(
          reinterpret_cast<const void*>(fe::fused_ep_fast160_kernel<fe::ActDtype::kMXFP4>),
          dim3(s->sm_count), dim3(fe::kFastThreads), params,
          fe::FusedEpFast160Geo<fe::ActDtype::kMXFP4>::kSmemBytes, stream));
    } else {
      FUSED_EP_CUDA_CHECK(cudaLaunchCooperativeKernel(
          reinterpret_cast<const void*>(fe::fused_ep_fast160_kernel<fe::ActDtype::kFP8>),
          dim3(s->sm_count), dim3(fe::kFastThreads), params,
          fe::FusedEpFast160Geo<fe::ActDtype::kFP8>::kSmemBytes, stream));
    }
    return;
  }
  if (tile_mode == 5) {
    FUSED_EP_CUDA_CHECK(fused_ep_tma128::launch(has_gin, act_dtype, use_fp6_ret, use_hw_unpack_fp8,
                                                s->sm_count, params, stream));
    return;
  }
  if (tile_mode == 9) {
    FUSED_EP_CUDA_CHECK(fused_ep_tma160::launch(has_gin, act_dtype, use_fp6_ret, use_hw_unpack_fp8,
                                                s->sm_count, params, stream));
    return;
  }
  if (tile_mode == 10) {
    FUSED_EP_CUDA_CHECK(fused_ep_tma256::launch(has_gin, act_dtype, use_fp6_ret, use_hw_unpack_fp8,
                                                s->sm_count, params, stream));
    return;
  }
  FUSED_EP_CUDA_CHECK(fused_ep_large256::launch(has_gin, act_dtype, use_prog_l256,
                                                use_hw_unpack_l256, s->sm_count, params, stream));
}

void reset_session(int64_t handle) {
  auto it = g_sessions.find(handle);
  FUSED_EP_CHECK(it != g_sessions.end(), "invalid UnifiedSession handle");
  UnifiedSession* s = it->second;
  ffi::CUDADeviceGuard guard(s->device);
  FUSED_EP_CUDA_CHECK(cudaDeviceSynchronize());
  FUSED_EP_CUDA_CHECK(
      cudaMemset(s->local_fold, 0, size_t(s->world) * s->TCAP * s->H * sizeof(__nv_bfloat16)));
  FUSED_EP_CUDA_CHECK(
      cudaMemset(s->fcnt, 0, size_t(s->world) * s->TCAP * (s->H / 64) * sizeof(int)));
  FUSED_EP_CUDA_CHECK(cudaMemset(s->fcnt_sc, 0, size_t(s->world) * s->TCAP * sizeof(int)));
  FUSED_EP_CUDA_CHECK(cudaMemset(s->g_ret_ring, 0, size_t(s->world) * s->TCAP * sizeof(uint64_t)));
  FUSED_EP_CUDA_CHECK(cudaMemset(s->grp_l1_done, 0, s->max_groups * sizeof(int)));
  FUSED_EP_CUDA_CHECK(cudaMemset(s->fc2_rdy_ring, 0, s->max_groups * sizeof(uint64_t)));
  if (s->grp_x_done)
    FUSED_EP_CUDA_CHECK(cudaMemset(s->grp_x_done, 0, s->max_groups * sizeof(uint64_t)));
  // Preserve gin_ep / gin_ep_r1 counters so NCCL GIN hardware signals remain synchronized; clear
  // error & work state.
  fe::GinCtrl h{};
  FUSED_EP_CUDA_CHECK(cudaMemcpy(&h, s->ctrl, sizeof(fe::GinCtrl), cudaMemcpyDeviceToHost));
  FUSED_EP_CHECK(!(s->gin_k_sub != 0 && (h.err_code != 0 || h.err_count != 0)),
                 "Cannot reset_session after a GIN fault (hardware GIN signals may be out of sync; "
                 "destroy and recreate session)");
  fe::GinCtrl clean{};
  clean.epoch = h.epoch;
  for (int w = 0; w < fe::kMaxWorld; ++w) {
    clean.gin_ep[w] = h.gin_ep[w];
    clean.gin_ep_r1[w] = h.gin_ep_r1[w];
    clean.gin_ep_prog[w] = h.gin_ep_prog[w];
    clean.gin_ep_ksub[w] = h.gin_ep_ksub[w];
    clean.gin_disp_u_base[w] = h.gin_disp_u_base[w];
  }
  FUSED_EP_CUDA_CHECK(cudaMemcpy(s->ctrl, &clean, sizeof(fe::GinCtrl), cudaMemcpyHostToDevice));
  FUSED_EP_CUDA_CHECK(cudaDeviceSynchronize());
}

ffi::Array<int64_t> session_status(int64_t handle) {
  auto it = g_sessions.find(handle);
  FUSED_EP_CHECK(it != g_sessions.end(), "invalid UnifiedSession handle");
  UnifiedSession* s = it->second;
  ffi::CUDADeviceGuard guard(s->device);
  fe::GinCtrl h{};
  FUSED_EP_CUDA_CHECK(cudaMemcpy(&h, s->ctrl, sizeof(fe::GinCtrl), cudaMemcpyDeviceToHost));
  std::vector<int64_t> out = {int64_t(h.epoch), int64_t(h.err_code), int64_t(h.err_count)};
  for (int i = 0; i < 12; ++i) out.push_back(int64_t(h.ts[i]));
  for (int i = 0; i < 20; ++i) out.push_back(int64_t(h.prof[i]));
  return ffi::Array<int64_t>(out.begin(), out.end());
}

double probe_peer_bar1_bw_gbps(int64_t handle, int64_t peer, int64_t probe_bytes) {
  auto it = g_sessions.find(handle);
  FUSED_EP_CHECK(it != g_sessions.end(), "invalid UnifiedSession handle");
  UnifiedSession* s = it->second;
  ffi::CUDADeviceGuard guard(s->device);
  FUSED_EP_CHECK(
      !s->launched,
      "probe_peer_bar1_bw_gbps may only be called during session initialization before any launch");
  FUSED_EP_CHECK(probe_bytes >= 4096, "probe_bytes must be >= 4096");
  return probe_peer_bar1_bw_gbps_impl(s, int(peer), size_t(probe_bytes));
}

ffi::Map<ffi::String, ffi::Any> session_topology(int64_t handle) {
  auto it = g_sessions.find(handle);
  FUSED_EP_CHECK(it != g_sessions.end(), "invalid UnifiedSession handle");
  UnifiedSession* s = it->second;
  TopologyClassification topo{};
  topo.world = s->world;
  topo.rank = s->rank;
  topo.lsa_mask = s->lsa_mask;
  topo.lsa_domain_size = s->lsa_domain_size;
  topo.has_gin = s->has_gin;
  topo.n_gin_ctx = s->n_gin_ctx;
  topo.cross_socket_bar1_gbps = s->cross_socket_bar1_gbps;
  topo.fast_8g_bar1 = s->fast_8g_bar1;
  topo.selected_transport = s->selected_transport;
  topo.default_gin_mask = s->default_gin_mask;
  topo.default_p2p_gate = s->default_p2p_gate;
  return topology_to_map(topo, s->last_return_codec, s->last_tile_mode, s->last_fp8_hw_unpack);
}

void set_resolved_topology(int64_t handle, double cross_socket_bar1_gbps, bool fast_8g_bar1,
                           ffi::String selected_transport, int64_t default_gin_mask,
                           int64_t default_p2p_gate) {
  auto it = g_sessions.find(handle);
  FUSED_EP_CHECK(it != g_sessions.end(), "invalid UnifiedSession handle");
  UnifiedSession* s = it->second;
  s->cross_socket_bar1_gbps = cross_socket_bar1_gbps;
  s->fast_8g_bar1 = fast_8g_bar1;
  s->selected_transport = std::string(selected_transport);
  s->default_gin_mask = int(default_gin_mask);
  s->default_p2p_gate = int(default_p2p_gate);
}

ffi::Map<ffi::String, ffi::Any> classify_topology_spec(int64_t world, int64_t rank,
                                                       int64_t lsa_mask, int64_t n_gin_ctx,
                                                       double cross_socket_bar1_gbps,
                                                       double fast_bar1_thresh_gbps) {
  const TopologyClassification topo =
      classify_topology_impl(int(world), int(rank), int(lsa_mask), int(n_gin_ctx),
                             cross_socket_bar1_gbps, fast_bar1_thresh_gbps);
  ffi::Map<ffi::String, ffi::Any> d = topology_to_map(topo, fe::ReturnCodec::kLosslessInt8);
  if (topo.selected_transport == "unsupported") {
    d.Set(ffi::String("error_message"),
          ffi::String(build_unsupported_topology_message(topo, fast_bar1_thresh_gbps)));
  }
  return d;
}

ffi::Map<ffi::String, ffi::Any> validate_return_codec_spec(int64_t tile_mode, int64_t world,
                                                           int64_t rank, int64_t gin_mask,
                                                           int64_t return_codec,
                                                           bool allow_lossy_return) {
  const uint32_t gmask = uint32_t(gin_mask) & ((1u << world) - 1u) & ~(1u << rank);
  bool use_fp6 = false;
  const fe::ReturnCodec active = resolve_return_codec_impl(
      tile_mode, world, rank, gmask, return_codec, allow_lossy_return, &use_fp6);
  ffi::Map<ffi::String, ffi::Any> d;
  d.Set(ffi::String("active_codec"), int64_t(active));
  d.Set(ffi::String("use_fp6"), use_fp6);
  return d;
}

// P0-6: Retained 2-phase session initialization (alloc -> collective MIN(ok) -> register) with ZERO
// TOCTOU.
ffi::Array<int64_t> session_alloc(int64_t rank, int64_t world, int64_t dev, int64_t E, int64_t H,
                                  int64_t I, int64_t TOPK, int64_t TCAP, int64_t support_w4a8,
                                  int64_t logical_E) {
  ffi::CUDADeviceGuard guard(dev);
  FUSED_EP_CHECK(world >= 1 && world <= fe::kMaxWorld, "world out of range");
  FUSED_EP_CHECK(rank >= 0 && rank < world, "rank out of range");
  FUSED_EP_CHECK(E > 0 && E % world == 0, "E must be divisible by world");
  const int64_t EL = E / world;
  FUSED_EP_CHECK(EL >= 1 && EL <= fe::kMaxEl, "EL out of range: ", EL);
  FUSED_EP_CHECK(world * EL <= fe::kMaxWE, "W*EL exceeds kMaxWE");
  FUSED_EP_CHECK(TOPK >= 1 && TOPK <= fe::kMaxTopk, "TOPK out of range");
  FUSED_EP_CHECK(TCAP >= 1 && TCAP <= 8192, "TCAP must be in [1, 8192]");
  FUSED_EP_CHECK(H >= 512 && H <= 8192 && H % 512 == 0 && I >= 128 && I % 128 == 0,
                 "H in [512, 8192] with H%512==0 and I%128==0 required");

  auto* s = new UnifiedSession();
  s->device = int(dev);
  s->rank = int(rank);
  s->world = int(world);
  s->E = int(E);
  s->logical_E = (logical_E > 0) ? int(logical_E) : int(E);
  FUSED_EP_CHECK(s->logical_E > 0 && s->logical_E <= s->E, "logical_E out of range");
  s->EL = int(EL);
  s->H = int(H);
  s->I = int(I);
  s->TOPK = int(TOPK);
  s->TCAP = int(TCAP);
  s->support_w4a8 = int(support_w4a8 != 0);

  bool ok = (cudaFree(nullptr) == cudaSuccess);
  if (!ok) cudaGetLastError();
  int coop = 0;
  if (ok &&
      (cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, s->device) != cudaSuccess ||
       !coop)) {
    cudaGetLastError();
    ok = false;
  }
  if (ok && cudaDeviceGetAttribute(&s->sm_count, cudaDevAttrMultiProcessorCount, s->device) !=
                cudaSuccess) {
    cudaGetLastError();
    ok = false;
  }
  if (ok) {
    s->off = compute_offsets(s->world, s->EL, s->H, s->TOPK, s->TCAP, s->support_w4a8);
    if (ncclMemAlloc(&s->sym_ptr, s->off.total_bytes) != ncclSuccess || s->sym_ptr == nullptr) {
      s->sym_ptr = nullptr;
      ok = false;
    } else if (cudaMemset(s->sym_ptr, 0, s->off.total_bytes) != cudaSuccess ||
               cudaDeviceSynchronize() != cudaSuccess) {
      cudaGetLastError();
      ok = false;
    }
  }
  const size_t routes =
      std::min<size_t>(size_t(s->world) * s->TCAP * s->TOPK, size_t(s->EL) * s->world * s->TCAP);
  const size_t max_rows = (routes + size_t(s->EL) * 64 + 256 + 15) & ~size_t(15);
  const size_t max_groups = (routes / 48) + size_t(s->EL) * 2 + 256;
  s->max_rows = max_rows;
  s->max_groups = max_groups;
  auto try_alloc = [&](auto** ptr, size_t bytes, bool zero = false) {
    if (!ok) return;
    if (cudaMalloc(ptr, bytes) != cudaSuccess) {
      *ptr = nullptr;
      cudaGetLastError();
      ok = false;
      return;
    }
    if (zero && cudaMemset(*ptr, 0, bytes) != cudaSuccess) {
      cudaGetLastError();
      ok = false;
    }
  };
  const size_t x_row_max = s->support_w4a8 ? size_t(s->H) : size_t(s->H / 2);
  const size_t inter_row_max = s->support_w4a8 ? size_t(s->I) : size_t(s->I / 2);
  const size_t isw = size_t(fe::inter_s_words(s->I));
  try_alloc(&s->x_stage, size_t(s->TCAP) * x_row_max);
  try_alloc(&s->x_sf_stage, size_t(s->TCAP) * (s->H / 32));
  try_alloc(&s->topk_ids_stage, size_t(s->TCAP) * s->TOPK * sizeof(int64_t));
  try_alloc(&s->topk_w_stage, size_t(s->TCAP) * s->TOPK * sizeof(float));
  try_alloc(&s->inter, max_rows * inter_row_max);
  try_alloc(&s->inter_s, max_rows * isw * sizeof(uint32_t));
  try_alloc(&s->local_fold, size_t(s->world) * s->TCAP * s->H * sizeof(__nv_bfloat16), true);
  try_alloc(&s->ret_stage, size_t(s->world) * s->TCAP * fe::ret_row_bytes(s->H));
  try_alloc(&s->ret_slot_of, size_t(s->world) * s->TCAP * sizeof(uint16_t));
  try_alloc(&s->fcnt, size_t(s->world) * s->TCAP * (s->H / 64) * sizeof(int), true);
  try_alloc(&s->fcnt_sc, size_t(s->world) * s->TCAP * sizeof(int), true);
  try_alloc(&s->g_ret_ring, size_t(s->world) * s->TCAP * sizeof(uint64_t), true);
  try_alloc(&s->grp_l1_done, max_groups * sizeof(int), true);
  try_alloc(&s->fc2_rdy_ring, max_groups * sizeof(uint64_t), true);
  try_alloc(&s->ulist, size_t(fe::kMaxCommLsa) * s->TCAP * (s->world + s->TOPK) * sizeof(int));
  try_alloc(&s->pos_table, size_t(s->TCAP) * s->TOPK * sizeof(int));
  try_alloc(&s->u_tok_map, size_t(s->world) * s->TCAP * sizeof(uint16_t));
  try_alloc(&s->p1_scratch, size_t(3) * fe::kMaxWorld * fe::kP1MaxP * fe::kMaxEl * sizeof(int),
            true);
  try_alloc(&s->gmap, sizeof(fe::GinMap), true);
  try_alloc(&s->ctrl, sizeof(fe::GinCtrl), true);
  try_alloc(&s->device_dev_comm, sizeof(ncclDevComm));
  try_alloc(&s->probe_d_ptrs, sizeof(uint64_t) * fe::kMaxWorld);
  try_alloc(&s->probe_d_mask, sizeof(int));
  if (s->H % 256 == 0 && s->I % 128 == 0) {
    const size_t xsf_w = size_t(fe::inter_s_words(s->H));
    try_alloc(&s->x_pool, max_rows * x_row_max);
    try_alloc(&s->x_sf_pool, max_rows * xsf_w * sizeof(uint32_t));
    try_alloc(&s->grp_x_done, max_groups * sizeof(uint64_t), true);
    try_alloc(&s->row_meta, max_rows * sizeof(uint2));
  }
  int64_t handle = g_next_sess++;
  g_sessions.emplace(handle, s);
  return ffi::Array<int64_t>{handle, int64_t(ok ? 1 : 0)};
}

ffi::Array<int64_t> session_register(int64_t handle, int64_t comm_ptr, bool validate_topology) {
  auto it = g_sessions.find(handle);
  FUSED_EP_CHECK(it != g_sessions.end(), "invalid UnifiedSession handle");
  UnifiedSession* s = it->second;
  ffi::CUDADeviceGuard guard(s->device);
  FUSED_EP_CHECK(s->sym_ptr != nullptr, "session_register called on unallocated session");
  s->comm = reinterpret_cast<ncclComm_t>(comm_ptr);

  FUSED_EP_CUDA_CHECK(fused_ep_large256::configure_all_smem());
  configure_mid64_smem<fe::ActDtype::kMXFP4, true, false>();
  configure_mid64_smem<fe::ActDtype::kFP8, true, false>();
  configure_mid64_smem<fe::ActDtype::kFP8, true, true>();
  configure_mid64_smem<fe::ActDtype::kMXFP4, false, false>();
  configure_mid64_smem<fe::ActDtype::kFP8, false, false>();
  configure_mid64_smem<fe::ActDtype::kFP8, false, true>();
  configure_mid128_smem<true>();
  configure_mid128_smem<false>();
  FUSED_EP_CUDA_CHECK(fused_ep_tma128::configure_all_smem());
  configure_fast160_smem<fe::ActDtype::kMXFP4>();
  configure_fast160_smem<fe::ActDtype::kFP8>();
  FUSED_EP_CUDA_CHECK(fused_ep_tma160::configure_all_smem());
  FUSED_EP_CUDA_CHECK(fused_ep_tma256::configure_all_smem());
  {
    int occ0 = 1, occ1 = 1, occ1_hw = 1, occ2 = 1, occ3 = 1, occ3_hw = 1, occ4 = 1, occ5 = 1;
    FUSED_EP_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &occ0, fe::fused_ep_mid64_kernel<fe::ActDtype::kMXFP4, true, false>, fe::kMidThreads,
        fe::FusedEpMid64Geo<fe::ActDtype::kMXFP4, false>::kSmemBytes));
    FUSED_EP_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &occ1, fe::fused_ep_mid64_kernel<fe::ActDtype::kFP8, true, false>, fe::kMidThreads,
        fe::FusedEpMid64Geo<fe::ActDtype::kFP8, false>::kSmemBytes));
    FUSED_EP_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &occ1_hw, fe::fused_ep_mid64_kernel<fe::ActDtype::kFP8, true, true>, fe::kMidThreads,
        fe::FusedEpMid64Geo<fe::ActDtype::kFP8, true>::kSmemBytes));
    FUSED_EP_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &occ2, fe::fused_ep_mid64_kernel<fe::ActDtype::kMXFP4, false, false>, fe::kMidThreads,
        fe::FusedEpMid64Geo<fe::ActDtype::kMXFP4, false>::kSmemBytes));
    FUSED_EP_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &occ3, fe::fused_ep_mid64_kernel<fe::ActDtype::kFP8, false, false>, fe::kMidThreads,
        fe::FusedEpMid64Geo<fe::ActDtype::kFP8, false>::kSmemBytes));
    FUSED_EP_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &occ3_hw, fe::fused_ep_mid64_kernel<fe::ActDtype::kFP8, false, true>, fe::kMidThreads,
        fe::FusedEpMid64Geo<fe::ActDtype::kFP8, true>::kSmemBytes));
    FUSED_EP_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &occ4, fe::fused_ep_mid128_kernel<true>, fe::kMidThreads,
        fe::FusedEpMid128Geo::kSmemBytes));
    FUSED_EP_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &occ5, fe::fused_ep_mid128_kernel<false>, fe::kMidThreads,
        fe::FusedEpMid128Geo::kSmemBytes));
    s->mid64_occ_fp4 = std::max(1, std::min(3, occ0));
    s->mid64_occ_fp8 = std::max(1, std::min(3, occ1));
    s->mid64_occ_fp8_hw = std::max(1, std::min(3, occ1_hw));
    s->mid64_nf_occ_fp4 = std::max(1, std::min(3, occ2));
    s->mid64_nf_occ_fp8 = std::max(1, std::min(3, occ3));
    s->mid64_nf_occ_fp8_hw = std::max(1, std::min(3, occ3_hw));
    s->mid128_occ_fp4 = std::max(1, std::min(2, occ4));
    s->mid128_nf_occ_fp4 = std::max(1, std::min(2, occ5));
  }

  ncclCommProperties_t props = NCCL_COMM_PROPERTIES_INITIALIZER;
  NCCL_OK(ncclCommQueryProperties(s->comm, &props));
  FUSED_EP_CHECK(props.deviceApiSupport, "NCCL Device API is required for unified Fused-EP");
  const char* env_disable_gin = std::getenv("FLASHINFER_SM120_FUSED_EP_DISABLE_GIN");
  const bool force_no_gin =
      (env_disable_gin && env_disable_gin[0] && std::atoi(env_disable_gin) != 0);
  const bool gin_avail = (!force_no_gin) && (props.ginType == NCCL_GIN_TYPE_GDAKI);

  // Register the ALREADY-ALLOCATED symmetric buffer (zero second ncclMemAlloc, zero TOCTOU!)
  NCCL_OK(ncclCommWindowRegister(s->comm, s->sym_ptr, s->off.total_bytes, &s->win,
                                 NCCL_WIN_COLL_SYMMETRIC));

  ncclDevCommRequirements_t req = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
  if (gin_avail) {
    req.ginContextCount = 3;
    req.ginSignalCount = (fe::kMaxSub + 3) * s->world + 8;
    req.worldGinBarrierCount = 1;
    req.ginConnectionType = NCCL_GIN_CONNECTION_FULL;
    req.ginStrongSignalsRequired = true;
    req.ginVaSignalsRequired = false;
  }
  NCCL_OK(ncclDevCommCreate(s->comm, &req, &s->host_dev_comm));
  s->dev_comm_ok = true;
  s->n_gin_ctx = gin_avail ? int(s->host_dev_comm.ginContextCount) : 0;
  s->has_gin = (s->n_gin_ctx > 0);
  FUSED_EP_CUDA_CHECK(cudaMemcpy(s->device_dev_comm, &s->host_dev_comm, sizeof(ncclDevComm),
                                 cudaMemcpyHostToDevice));

  fe::resolve_lsa_ptrs_kernel<<<1, 1>>>(s->device_dev_comm, s->win, s->world, s->probe_d_ptrs,
                                        s->probe_d_mask);
  FUSED_EP_CUDA_CHECK(cudaDeviceSynchronize());
  uint64_t h_ptrs[fe::kMaxWorld] = {};
  FUSED_EP_CUDA_CHECK(cudaMemcpy(h_ptrs, s->probe_d_ptrs, sizeof(uint64_t) * fe::kMaxWorld,
                                 cudaMemcpyDeviceToHost));
  FUSED_EP_CUDA_CHECK(
      cudaMemcpy(&s->lsa_mask, s->probe_d_mask, sizeof(int), cudaMemcpyDeviceToHost));
  for (int d = 0; d < s->world; ++d) s->peer_lsa[d] = reinterpret_cast<uint8_t*>(h_ptrs[d]);

  double cross_bw_gbps = 0.0;
  if (s->world >= 8) {
    int cross_peer = -1;
    const int paired_peer = s->rank ^ 4;
    if (paired_peer < s->world && s->peer_lsa[paired_peer] != nullptr) {
      cross_peer = paired_peer;
    } else {
      for (int d = 0; d < s->world; ++d) {
        if ((d / 4) != (s->rank / 4) && s->peer_lsa[d] != nullptr) {
          cross_peer = d;
          break;
        }
      }
    }
    if (cross_peer >= 0) {
      cross_bw_gbps = probe_peer_bar1_bw_gbps_impl(s, cross_peer);
    }
  }
  const double fast_bar1_thresh = get_fast_bar1_threshold_gbps();
  const TopologyClassification topo = classify_topology_impl(
      s->world, s->rank, s->lsa_mask, s->n_gin_ctx, cross_bw_gbps, fast_bar1_thresh);
  s->lsa_mask = topo.lsa_mask;
  s->lsa_domain_size = topo.lsa_domain_size;
  s->has_gin = topo.has_gin;
  s->n_gin_ctx = topo.n_gin_ctx;
  s->cross_socket_bar1_gbps = topo.cross_socket_bar1_gbps;
  s->fast_8g_bar1 = topo.fast_8g_bar1;
  s->selected_transport = topo.selected_transport;
  s->default_gin_mask = topo.default_gin_mask;
  s->default_p2p_gate = topo.default_p2p_gate;

  if (validate_topology && s->selected_transport == "unsupported") {
    const std::string err_msg = build_unsupported_topology_message(topo, fast_bar1_thresh);
    destroy_session(handle);
    FUSED_EP_CHECK(false, err_msg);
  }
  return ffi::Array<int64_t>{handle, int64_t(s->sm_count), int64_t(s->n_gin_ctx),
                             int64_t(s->lsa_mask), int64_t(s->off.total_bytes)};
}

bool default_fp8_hw_unpack_enabled() {
  const char* env = nullptr;
  return (env && env[0] && std::atoi(env) != 0);
}

}  // namespace

TVM_FFI_DLL_EXPORT_TYPED_FUNC(session_alloc, session_alloc);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(session_register, session_register);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(destroy_session, destroy_session);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(stage_bf16, stage_bf16);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(launch_fused_ep, launch_fused_ep);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(reset_session, reset_session);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(session_status, session_status);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(session_topology, session_topology);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(set_resolved_topology, set_resolved_topology);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(probe_peer_bar1_bw_gbps, probe_peer_bar1_bw_gbps);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(classify_topology_spec, classify_topology_spec);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(validate_return_codec_spec, validate_return_codec_spec);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(default_fp8_hw_unpack_enabled, default_fp8_hw_unpack_enabled);
