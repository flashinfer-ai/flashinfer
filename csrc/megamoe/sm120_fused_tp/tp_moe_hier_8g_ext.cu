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
// PyTorch C++ extension binding for tp_moe_hier_8g.cuh
// Covers 8G Hierarchical 4+4 Socket-LSA + CX8 GDAKI GIN (both hybrid P2P+GIN and pure-GIN modes)
// plus safe NCCL/CUDA topology probing that never fails when GIN is absent.
#ifndef _CCCL_ATOMIC_UNSAFE_AUTOMATIC_STORAGE
#define _CCCL_ATOMIC_UNSAFE_AUTOMATIC_STORAGE
#endif
#if defined(__CUDA_ARCH__)
#define NCCL_GIN_PROXY_ENABLE 0
#define NCCL_GIN_GPI_ENABLE 0
#endif

#include <cuda_runtime.h>
#include <nccl.h>
#include <nccl_device.h>
#include <tvm/ffi/container/array.h>
#include <tvm/ffi/string.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "tvm_ffi_utils.h"

namespace {
template <typename... Args>
inline std::string fused_tp_fmt_msg(Args&&... args) {
  std::ostringstream oss;
  (oss << ... << std::forward<Args>(args));
  return oss.str();
}

inline std::string fused_tp_fmt_msg() { return {}; }
}  // namespace

#define FUSED_TP_CHECK(cond, ...)                              \
  do {                                                         \
    if (!(cond)) {                                             \
      std::string _msg = fused_tp_fmt_msg(__VA_ARGS__);        \
      if (_msg.empty()) {                                      \
        TVM_FFI_THROW(RuntimeError) << "Check failed: " #cond; \
      } else {                                                 \
        TVM_FFI_THROW(RuntimeError) << _msg;                   \
      }                                                        \
    }                                                          \
  } while (0)

#define FUSED_TP_CUDA_CHECK(expr)                                                   \
  do {                                                                              \
    cudaError_t _err = (expr);                                                      \
    if (_err != cudaSuccess) {                                                      \
      TVM_FFI_THROW(RuntimeError) << #expr " failed: " << cudaGetErrorString(_err); \
    }                                                                               \
  } while (0)

namespace {
inline bool tv_is_cuda(const TensorView& t) { return t.device().device_type == kDLCUDA; }
inline int tv_device_id(const TensorView& t) { return t.device().device_id; }
inline bool tv_is_contiguous(const TensorView& t) { return t.IsContiguous(); }
inline int64_t tv_elem_bytes(const TensorView& t) {
  return (int64_t(t.dtype().bits) * int64_t(t.dtype().lanes) + 7) / 8;
}
inline bool tv_is_bf16(const TensorView& t) {
  return encode_dlpack_dtype(t.dtype()) == bfloat16_code;
}
inline bool tv_is_fp32(const TensorView& t) {
  return encode_dlpack_dtype(t.dtype()) == float32_code;
}
inline bool tv_is_int64(const TensorView& t) {
  return encode_dlpack_dtype(t.dtype()) == int64_code;
}
}  // namespace

#include <flashinfer/megamoe/sm120_fused_tp/tp_moe_hier_8g.cuh>

namespace {
namespace t = tpmoe_v4_8g;

constexpr size_t kProbeBytes = size_t(1) << 20;  // 1 MiB quick BAR1 P2P probe

#define NCCL_OK(expr)                                                             \
  do {                                                                            \
    ncclResult_t _r = (expr);                                                     \
    FUSED_TP_CHECK(_r == ncclSuccess, #expr " failed: ", ncclGetErrorString(_r)); \
  } while (0)

static int popcount_u32(unsigned int x) { return __builtin_popcount(x); }

struct Tp8GSession {
  int device = 0, rank = 0, world = 8;
  int E = 0, H = 0, I_real = 0, I_pad = 0, TOPK = 0, TCAP = 0;
  int sm_count = 0, lsa_mask = 0, lsa_domain_size = 0;
  bool has_gin = false;
  bool partner_p2p_enabled = false;
  double partner_p2p_bw_gbps = 0.0;

  int mode =
      0;  // 0 = 4+4 hierarchical LSA+GIN, 1 = direct 1-hop LSA+GIN (any lsa_domain_size 1..8)
  int lsa_ranks[t::kSockSize] = {};
  int rem_ranks[t::kSockSize] = {};
  int rank_to_lj[t::kMaxWorld] = {};
  int rank_is_local[t::kMaxWorld] = {};
  int loc_r = 0;
  int partner = 0;
  uint8_t* peer_lsa_ptr[t::kMaxWorld] = {};
  int peer_is_lsa[t::kMaxWorld] = {};
  int lsa_peers[t::kMaxWorld] = {};
  int gin_peers[t::kMaxWorld] = {};
  int n_lsa_peers = 0;
  int n_gin_peers = 0;

  ncclComm_t comm = nullptr;
  ncclDevComm host_dev_comm{};
  ncclDevComm* device_dev_comm = nullptr;
  uint64_t* probe_d_ptrs = nullptr;
  int* probe_d_mask = nullptr;
  bool dev_comm_ok = false;
  void* sym_ptr = nullptr;
  ncclWindow_t win = nullptr;
  t::SymOff8G off{};
  t::P2POff8G p2p_off{};
  uint8_t* lsa_ptr[t::kSockSize] = {};
  void* p2p_local = nullptr;
  void* p2p_partner = nullptr;
  cudaIpcMemHandle_t p2p_handle{};

  uint8_t* inter = nullptr;
  uint32_t* inter_s = nullptr;
  int4* tmeta = nullptr;
  int* exp_tok = nullptr;
  float* acc = nullptr;
  int* tokcnt = nullptr;
  t::Map* gmap = nullptr;
  int* ctr = nullptr;
  __nv_bfloat16* rs_stage = nullptr;
  bool closed = false;
};

std::unordered_map<int64_t, Tp8GSession*> g_sess;
int64_t g_next_id = 1;

static t::SymOff8G compute_off(int W, int H, int TCAP) {
  t::SymOff8G o{};
  size_t cur = 0;
  auto take = [&](size_t bytes) -> size_t {
    size_t r = cur;
    cur = t::align256(cur + std::max<size_t>(256, bytes));
    return r;
  };
  o.rx_max = t::pool_row_bytes(H, t::kFP8);
  o.rs_q_row = size_t(H) * sizeof(__nv_bfloat16);
  o.rs_int8_row = ((size_t(H) + ((size_t(H / 32) * 2 + 15) & ~size_t(15))) + 15) & ~size_t(15);
  o.route_in = take(size_t(2) * W * (1 + TCAP) * sizeof(t::RouteRec));
  o.route_hdr = take(size_t(2) * W * sizeof(uint64_t));
  o.pool_in = take(size_t(W) * TCAP * o.rx_max);
  o.tok_flag = take(size_t(W) * TCAP * sizeof(uint64_t));
  const size_t rs_half_dir = size_t(W) * TCAP * o.rs_q_row;
  o.rs_local = take(size_t(2) * rs_half_dir);
  o.rs_proxy = o.rs_local + size_t(2) * t::kSockSize * TCAP * o.rs_q_row;
  o.rs_direct_rx = o.rs_local;
  o.rs_lsa_flag = take(size_t(W) * sizeof(int));
  o.rs_direct_tx = take(size_t(2) * rs_half_dir);
  o.rs_gin_tx = o.rs_direct_tx;
  o.rs_gin_rx = o.rs_direct_tx + size_t(2) * TCAP * o.rs_q_row;
  o.total_bytes = cur;
  return o;
}

static t::P2POff8G compute_p2p_off(int H, int TCAP) {
  t::P2POff8G p{};
  size_t cur = 0;
  auto take = [&](size_t bytes) -> size_t {
    size_t r = cur;
    cur = t::align256(cur + std::max<size_t>(256, bytes));
    return r;
  };
  const size_t rx_max = t::pool_row_bytes(H, t::kFP8);
  p.route_p2p = take(size_t(2) * (1 + TCAP) * sizeof(t::RouteRec));
  p.route_flag_p2p = take(size_t(2) * sizeof(uint64_t));
  p.small_tok_p2p = take(size_t(2) * t::kMaxSmallP2P * rx_max);
  p.small_tok_flag = take(size_t(2) * sizeof(uint64_t));
  p.small_rs_p2p = take(size_t(2) * t::kMaxSmallP2P * H * sizeof(__nv_bfloat16));
  p.small_rs_flag = take(size_t(2) * sizeof(int));
  p.probe_buf = take(kProbeBytes);
  p.total_bytes = cur;
  return p;
}

template <int kAct, int kTileN, int kNb2>
static int grid_size(int dev) {
  static int grids[64] = {};
  if (grids[dev] > 0) return grids[dev];
  int sms = 0, occ = 0;
  FUSED_TP_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess);
  FUSED_TP_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                     &occ, t::tp_moe_v4_8g_kernel<kAct, kTileN, kNb2>, t::kThreads, 0) ==
                 cudaSuccess);
  FUSED_TP_CHECK(occ >= 1, "tp_moe_hier_8g_kernel does not fit on SM");
  return grids[dev] = occ * sms;
}

template <int kAct, int kTileN, int kNb2>
static void launch(t::Args& a, int dev, cudaStream_t s, int grid) {
  void* params[] = {&a};
  const int g = grid > 0 ? grid : grid_size<kAct, kTileN, kNb2>(dev);
  FUSED_TP_CHECK(g >= 3, "tp_moe_hier_8g requires grid >= 3 CTAs (got ", g, ")");
  const cudaError_t err = cudaLaunchCooperativeKernel(
      reinterpret_cast<const void*>(t::tp_moe_v4_8g_kernel<kAct, kTileN, kNb2>), dim3(g),
      dim3(t::kThreads), params, 0, s);
  FUSED_TP_CHECK(err == cudaSuccess, "tp_moe_hier_8g launch: ", cudaGetErrorString(err));
}

template <int kAct, int kTileN, int kNb2>
static int grid_size_gin_direct(int dev) {
  static int grids[64] = {};
  if (grids[dev] > 0) return grids[dev];
  int sms = 0, occ = 0;
  FUSED_TP_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess);
  FUSED_TP_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                     &occ, t::tp_moe_gin_8g_kernel<kAct, kTileN, kNb2>, t::kThreads, 0) ==
                 cudaSuccess);
  FUSED_TP_CHECK(occ >= 1, "tp_moe_gin_8g_kernel does not fit on SM");
  return grids[dev] = occ * sms;
}

template <int kAct, int kTileN, int kNb2>
static void launch_gin_direct(t::Args& a, int dev, cudaStream_t s, int grid) {
  void* params[] = {&a};
  const int g = grid > 0 ? grid : grid_size_gin_direct<kAct, kTileN, kNb2>(dev);
  FUSED_TP_CHECK(g >= 3, "tp_moe_hier_8g requires grid >= 3 CTAs (got ", g, ")");
  const cudaError_t err = cudaLaunchCooperativeKernel(
      reinterpret_cast<const void*>(t::tp_moe_gin_8g_kernel<kAct, kTileN, kNb2>), dim3(g),
      dim3(t::kThreads), params, 0, s);
  FUSED_TP_CHECK(err == cudaSuccess, "tp_moe_gin_8g launch: ", cudaGetErrorString(err));
}

static void populate_topology_partition(Tp8GSession* s, const uint64_t h_ptrs[t::kMaxWorld],
                                        bool force_direct_gin) {
  s->lsa_domain_size = popcount_u32(static_cast<unsigned int>(s->lsa_mask));
  FUSED_TP_CHECK(((s->lsa_mask >> s->rank) & 1) != 0 && h_ptrs[s->rank] != 0, "rank ", s->rank,
                 " not present in its own lsa_mask=0x", std::hex, s->lsa_mask);
  FUSED_TP_CHECK(s->lsa_domain_size >= 1 && s->lsa_domain_size <= t::kMaxWorld,
                 "tp_moe_hier_8g invalid lsa_domain_size=", s->lsa_domain_size,
                 " (lsa_mask=", s->lsa_mask, ") on rank ", s->rank);

  s->n_lsa_peers = 0;
  s->n_gin_peers = 0;
  for (int r = 0; r < s->world; ++r) {
    if ((s->lsa_mask >> r) & 1) {
      FUSED_TP_CHECK(h_ptrs[r] != 0, "LSA peer ", r, " has null pointer on rank ", s->rank);
      s->peer_is_lsa[r] = 1;
      s->peer_lsa_ptr[r] = reinterpret_cast<uint8_t*>(h_ptrs[r]);
      if (r != s->rank) s->lsa_peers[s->n_lsa_peers++] = r;
    } else {
      s->peer_is_lsa[r] = 0;
      s->peer_lsa_ptr[r] = nullptr;
      s->gin_peers[s->n_gin_peers++] = r;
    }
  }

  if (!force_direct_gin &&
      (s->lsa_domain_size == t::kSockSize || s->lsa_domain_size == t::kMaxWorld)) {
    s->mode = 0;
    int eff_local_mask = s->lsa_mask;
    if (s->lsa_domain_size == t::kMaxWorld) {
      eff_local_mask = (s->rank < t::kSockSize) ? 0x0F : 0xF0;
    }
    int n_loc = 0, n_rem = 0;
    for (int r = 0; r < s->world; ++r) {
      if ((eff_local_mask >> r) & 1) {
        FUSED_TP_CHECK(h_ptrs[r] != 0, "LSA peer ", r, " has null pointer on rank ", s->rank);
        s->lsa_ranks[n_loc] = r;
        s->lsa_ptr[n_loc] = reinterpret_cast<uint8_t*>(h_ptrs[r]);
        s->rank_to_lj[r] = n_loc;
        s->rank_is_local[r] = 1;
        if (r == s->rank) s->loc_r = n_loc;
        ++n_loc;
      } else {
        s->rem_ranks[n_rem] = r;
        s->rank_to_lj[r] = n_rem;
        s->rank_is_local[r] = 0;
        ++n_rem;
      }
    }
    FUSED_TP_CHECK(n_loc == t::kSockSize && n_rem == t::kSockSize,
                   "Expected balanced 4+4 hierarchical partition, got ", n_loc, "+", n_rem,
                   " from lsa_mask=", s->lsa_mask);
    s->partner = s->rem_ranks[s->loc_r];
  } else {
    s->mode = 1;
    s->partner = -1;
    s->loc_r = 0;
    FUSED_TP_CHECK(s->rs_stage != nullptr,
                   "tp_moe_hier_8g rs_stage must be pre-allocated before session_register");
  }
}

#define TP8_SWITCH(act, width, nb2, F)                          \
  switch ((act) * 1000 + (width) * 10 + (nb2)) {                \
    case 81:                                                    \
      F(0, 8, 1);                                               \
      break;                                                    \
    case 82:                                                    \
      F(0, 8, 2);                                               \
      break;                                                    \
    case 161:                                                   \
      F(0, 16, 1);                                              \
      break;                                                    \
    case 162:                                                   \
      F(0, 16, 2);                                              \
      break;                                                    \
    case 321:                                                   \
      F(0, 32, 1);                                              \
      break;                                                    \
    case 322:                                                   \
      F(0, 32, 2);                                              \
      break;                                                    \
    case 1081:                                                  \
      F(1, 8, 1);                                               \
      break;                                                    \
    case 1082:                                                  \
      F(1, 8, 2);                                               \
      break;                                                    \
    case 1161:                                                  \
      F(1, 16, 1);                                              \
      break;                                                    \
    case 1162:                                                  \
      F(1, 16, 2);                                              \
      break;                                                    \
    case 1321:                                                  \
      F(1, 32, 1);                                              \
      break;                                                    \
    case 1322:                                                  \
      F(1, 32, 2);                                              \
      break;                                                    \
    default:                                                    \
      FUSED_TP_CHECK(false, "invalid (act_dtype, width, nb2)"); \
  }

static double measure_d2d_gbps(void* dst, const void* src, size_t bytes, cudaStream_t stream) {
  cudaEvent_t ev0 = nullptr, ev1 = nullptr;
  if (cudaEventCreate(&ev0) != cudaSuccess || cudaEventCreate(&ev1) != cudaSuccess) {
    if (ev0) cudaEventDestroy(ev0);
    if (ev1) cudaEventDestroy(ev1);
    cudaGetLastError();
    return 0.0;
  }
  cudaError_t err = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, stream);
  if (err != cudaSuccess) {
    cudaGetLastError();
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    return 0.0;
  }
  constexpr int kIters = 4;
  cudaEventRecord(ev0, stream);
  for (int i = 0; i < kIters; ++i) {
    err = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, stream);
    if (err != cudaSuccess) break;
  }
  cudaEventRecord(ev1, stream);
  if (err != cudaSuccess || cudaEventSynchronize(ev1) != cudaSuccess) {
    cudaGetLastError();
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    return 0.0;
  }
  float ms = 0.f;
  cudaEventElapsedTime(&ms, ev0, ev1);
  cudaEventDestroy(ev0);
  cudaEventDestroy(ev1);
  if (ms <= 0.f) return 0.0;
  return (double(bytes) * kIters) / (double(ms) * 1e6);  // GB/s (1e9 B/s)
}

// Phase 1 (rank-local, no collective NCCL calls): query NCCL properties and peer accessibility.
// Returns: [has_device_api, has_gdaki_gin, raw_gin_type, can_access_all_peers]
ffi::Array<int64_t> probe_query_props(int64_t comm_ptr, int64_t rank, int64_t world, int64_t dev,
                                      ffi::Array<int64_t> peer_devs) {
  ffi::CUDADeviceGuard guard(dev);
  FUSED_TP_CUDA_CHECK(cudaFree(nullptr));
  FUSED_TP_CHECK(world >= 1 && world <= t::kMaxWorld, "world must be in [1, 8]");
  (void)rank;

  ncclComm_t comm = reinterpret_cast<ncclComm_t>(comm_ptr);
  ncclCommProperties_t props = NCCL_COMM_PROPERTIES_INITIALIZER;
  NCCL_OK(ncclCommQueryProperties(comm, &props));
  const bool has_dev_api = bool(props.deviceApiSupport);
  const bool has_gin = has_dev_api && (props.ginType == NCCL_GIN_TYPE_GDAKI);
  const int gin_type = int(props.ginType);

  bool can_access_all = true;
  for (int64_t pd : peer_devs) {
    const int pdev = int(pd);
    if (pdev == int(dev) || pdev < 0) continue;
    int can = 0;
    if (cudaDeviceCanAccessPeer(&can, int(dev), pdev) != cudaSuccess || !can) {
      cudaGetLastError();
      can_access_all = false;
    }
  }
  return ffi::Array<int64_t>{
      int64_t(has_dev_api ? 1 : 0),
      int64_t(has_gin ? 1 : 0),
      int64_t(gin_type),
      int64_t(can_access_all ? 1 : 0),
  };
}

struct ProbeWindowSession {
  int device = 0;
  int rank = 0;
  int world = 1;
  bool do_bw_probe = false;
  size_t chunk_bytes = 1024 * 1024;
  ncclComm_t comm = nullptr;
  void* sym_ptr = nullptr;
  ncclWindow_t win = nullptr;
  ncclDevComm host_dc{};
  bool dc_ok = false;
  uint64_t h_ptrs[t::kMaxWorld] = {};
  int lsa_mask = 0;
  int lsa_domain_size = 1;
};

static std::unordered_map<int64_t, ProbeWindowSession*> g_probe_sess;
static int64_t g_next_probe_id = 1;

// Phase 2a (rank-local, non-throwing preflight): allocate & zero symmetric scratch BEFORE
// collective registration. Returns: [probe_handle, alloc_ok (1=ok, 0=failed)]
ffi::Array<int64_t> probe_window_alloc(int64_t comm_ptr, int64_t rank, int64_t world, int64_t dev,
                                       bool do_bw_probe) {
  ffi::CUDADeviceGuard guard(dev);
  FUSED_TP_CHECK(world >= 1 && world <= t::kMaxWorld, "world must be in [1, 8]");
  FUSED_TP_CHECK(rank >= 0 && rank < world, "rank out of range");

  auto* ps = new ProbeWindowSession();
  ps->device = int(dev);
  ps->rank = int(rank);
  ps->world = int(world);
  ps->do_bw_probe = do_bw_probe;
  ps->comm = reinterpret_cast<ncclComm_t>(comm_ptr);
  ps->lsa_mask = (1 << int(rank));
  const size_t probe_sz = (do_bw_probe && world > 1) ? (size_t(world) * ps->chunk_bytes) : 4096;

  bool ok = true;
  if (cudaFree(nullptr) != cudaSuccess) {
    cudaGetLastError();
    ok = false;
  }
  if (ok && ncclMemAlloc(&ps->sym_ptr, probe_sz) != ncclSuccess) {
    ps->sym_ptr = nullptr;
    ok = false;
  }
  if (ok && cudaMemset(ps->sym_ptr, 0, probe_sz) != cudaSuccess) {
    cudaGetLastError();
    ok = false;
  }
  if (ok && cudaDeviceSynchronize() != cudaSuccess) {
    cudaGetLastError();
    ok = false;
  }
  if (!ok && ps->sym_ptr != nullptr) {
    ncclMemFree(ps->sym_ptr);
    ps->sym_ptr = nullptr;
  }
  const int64_t id = g_next_probe_id++;
  g_probe_sess[id] = ps;
  return ffi::Array<int64_t>{id, int64_t(ok ? 1 : 0)};
}

// Phase 2b (collective across ALL ranks ONLY AFTER collective MIN(alloc_ok) == 1):
// Registers symmetric window, creates ginContextCount=0 dev_comm, and resolves LSA pointers.
// Returns: [lsa_mask, lsa_domain_size]
ffi::Array<int64_t> probe_window_register(int64_t probe_id) {
  ProbeWindowSession* ps = g_probe_sess.at(probe_id);
  ffi::CUDADeviceGuard guard(ps->device);
  FUSED_TP_CHECK(ps->sym_ptr != nullptr,
                 "probe_window_register called on failed/unallocated handle");
  const size_t probe_sz =
      (ps->do_bw_probe && ps->world > 1) ? (size_t(ps->world) * ps->chunk_bytes) : 4096;

  NCCL_OK(
      ncclCommWindowRegister(ps->comm, ps->sym_ptr, probe_sz, &ps->win, NCCL_WIN_COLL_SYMMETRIC));

  // Resolve peer LSA pointers directly via host API (avoids ncclDevCommCreate / GDAKI GIN setup
  // during probe!)
  ps->lsa_mask = 0;
  for (int peer = 0; peer < ps->world; ++peer) {
    void* peer_ptr = nullptr;
    ncclResult_t pr = ncclGetPeerDevicePointer(ps->win, 0, peer, &peer_ptr);
    if (pr == ncclSuccess && peer_ptr != nullptr) {
      ps->h_ptrs[peer] = reinterpret_cast<uint64_t>(peer_ptr);
      ps->lsa_mask |= (1 << peer);
    } else {
      ps->h_ptrs[peer] = 0;
    }
  }
  ps->lsa_mask |= (1 << ps->rank);
  ps->lsa_domain_size = popcount_u32(static_cast<unsigned int>(ps->lsa_mask));
  return ffi::Array<int64_t>{int64_t(ps->lsa_mask), int64_t(ps->lsa_domain_size)};
}

// Phase 3 (between two process-group barriers; non-throwing so every rank reaches the close
// barrier): Returns: [measure_ok, all_lsa, min_gbps_x1000]
ffi::Array<int64_t> probe_window_measure(int64_t probe_id) {
  ProbeWindowSession* ps = g_probe_sess.at(probe_id);
  ffi::CUDADeviceGuard guard(ps->device);
  cudaStream_t stream = get_stream(DLDevice{kDLCUDA, static_cast<int>(ps->device)});

  bool measure_ok = true;
  bool all_lsa = true;
  double min_gbps = 0.0;
  bool have_bw = false;

  if (ps->do_bw_probe && ps->world > 1) {
    void* local_buf = nullptr;
    if (cudaMalloc(&local_buf, ps->chunk_bytes) != cudaSuccess) {
      cudaGetLastError();
      measure_ok = false;
      local_buf = nullptr;
    } else {
      if (cudaMemsetAsync(local_buf, 0x5A, ps->chunk_bytes, stream) != cudaSuccess) {
        cudaGetLastError();
        measure_ok = false;
      } else {
        for (int peer = 0; peer < ps->world; ++peer) {
          if (peer == ps->rank) continue;
          if (ps->h_ptrs[peer] == 0) {
            all_lsa = false;
            continue;
          }
          uint8_t* dst =
              reinterpret_cast<uint8_t*>(ps->h_ptrs[peer]) + size_t(ps->rank) * ps->chunk_bytes;
          double gbps = measure_d2d_gbps(dst, local_buf, ps->chunk_bytes, stream);
          if (!(gbps > 0.0)) {
            measure_ok = false;
          }
          if (!have_bw || gbps < min_gbps) {
            min_gbps = gbps;
            have_bw = true;
          }
        }
        if (cudaStreamSynchronize(stream) != cudaSuccess) {
          cudaGetLastError();
          measure_ok = false;
        }
      }
      cudaFree(local_buf);
    }
  }
  if (!measure_ok || !all_lsa || !have_bw) min_gbps = 0.0;
  return ffi::Array<int64_t>{int64_t(measure_ok ? 1 : 0), int64_t(all_lsa ? 1 : 0),
                             int64_t(min_gbps * 1000.0)};
}

// Phase 4 (called ONLY AFTER post-measure barrier confirms all peers finished Phase 3):
void probe_window_close(int64_t probe_id) {
  auto it = g_probe_sess.find(probe_id);
  if (it == g_probe_sess.end()) return;
  ProbeWindowSession* ps = it->second;
  g_probe_sess.erase(it);
  ffi::CUDADeviceGuard guard(ps->device);
  cudaDeviceSynchronize();
  if (ps->dc_ok) {
    ncclDevCommDestroy(ps->comm, &ps->host_dc);
    ps->dc_ok = false;
  }
  if (ps->win) {
    ncclCommWindowDeregister(ps->comm, ps->win);
    ps->win = nullptr;
  }
  if (ps->sym_ptr) {
    ncclMemFree(ps->sym_ptr);
    ps->sym_ptr = nullptr;
  }
  delete ps;
}

ffi::Array<int64_t> session_alloc(int64_t rank, int64_t world, int64_t dev, int64_t E, int64_t H,
                                  int64_t I_real, int64_t I_pad, int64_t TOPK, int64_t TCAP) {
  ffi::CUDADeviceGuard guard(dev);
  FUSED_TP_CHECK(world == 8, "tp_moe_hier_8g requires world == 8");
  FUSED_TP_CHECK(E > 0 && E <= t::kMaxE && TOPK > 0 && TOPK <= t::kMaxTopk && TCAP > 0 &&
                 TCAP <= t::kMaxTokens && H > 0 && H <= 31744 && H % 256 == 0 && I_real > 0 &&
                 I_real % 32 == 0 && I_pad % 64 == 0 && I_pad >= I_real);

  auto* s = new Tp8GSession();
  s->device = int(dev);
  s->rank = int(rank);
  s->world = int(world);
  s->E = int(E);
  s->H = int(H);
  s->I_real = int(I_real);
  s->I_pad = int(I_pad);
  s->TOPK = int(TOPK);
  s->TCAP = int(TCAP);
  s->has_gin = true;
  bool ok = (cudaFree(nullptr) == cudaSuccess);
  if (!ok) cudaGetLastError();
  if (ok && cudaDeviceGetAttribute(&s->sm_count, cudaDevAttrMultiProcessorCount, s->device) !=
                cudaSuccess) {
    cudaGetLastError();
    ok = false;
  }
  if (ok) {
    s->off = compute_off(s->world, s->H, s->TCAP);
    if (ncclMemAlloc(&s->sym_ptr, s->off.total_bytes) != ncclSuccess || s->sym_ptr == nullptr) {
      s->sym_ptr = nullptr;
      ok = false;
    } else if (cudaMemset(s->sym_ptr, 0, s->off.total_bytes) != cudaSuccess) {
      cudaGetLastError();
      ok = false;
    }
  }
  const size_t max_rows = size_t(s->world) * s->TCAP * s->TOPK + size_t(s->E) * 64;
  const size_t isw = size_t(t::inter_s_words(s->I_pad));
  auto try_alloc = [&](auto** ptr, size_t bytes, int fill = -1) {
    if (!ok) return;
    if (cudaMalloc(ptr, bytes) != cudaSuccess) {
      *ptr = nullptr;
      cudaGetLastError();
      ok = false;
      return;
    }
    if (fill >= 0 && cudaMemset(*ptr, fill, bytes) != cudaSuccess) {
      cudaGetLastError();
      ok = false;
    }
  };
  try_alloc(&s->inter, max_rows * s->I_pad + 65536, 0);
  try_alloc(&s->inter_s, (max_rows * isw + 16384) * sizeof(uint32_t), 127);
  try_alloc(&s->tmeta, max_rows * sizeof(int4));
  try_alloc(&s->exp_tok, size_t(s->world) * s->TCAP * s->TOPK * sizeof(int));
  try_alloc(&s->acc, size_t(s->world) * s->TCAP * s->H * sizeof(float), 0);
  try_alloc(&s->tokcnt, size_t(s->world) * s->TCAP * (s->H / 128) * sizeof(int), 0);
  try_alloc(&s->gmap, 2 * sizeof(t::Map), 0);
  try_alloc(&s->ctr, size_t(t::kCtrInts) * sizeof(int), 0);
  try_alloc(&s->rs_stage, size_t(s->world) * s->TCAP * s->H * sizeof(__nv_bfloat16), 0);
  s->p2p_off = compute_p2p_off(s->H, s->TCAP);
  try_alloc(&s->p2p_local, s->p2p_off.total_bytes, 0);
  try_alloc(&s->device_dev_comm, sizeof(ncclDevComm));
  try_alloc(&s->probe_d_ptrs, sizeof(uint64_t) * t::kMaxWorld);
  try_alloc(&s->probe_d_mask, sizeof(int));
  if (ok && cudaIpcGetMemHandle(&s->p2p_handle, s->p2p_local) != cudaSuccess) {
    cudaGetLastError();
    ok = false;
  }
  const int64_t id = g_next_id++;
  g_sess[id] = s;
  return ffi::Array<int64_t>{id, int64_t(ok ? 1 : 0)};
}

ffi::Array<int64_t> session_register(int64_t id, int64_t comm_ptr, bool force_direct_gin) {
  Tp8GSession* s = g_sess.at(id);
  ffi::CUDADeviceGuard guard(s->device);
  FUSED_TP_CHECK(s->sym_ptr != nullptr, "session_register called on unallocated Tp8GSession");
  ncclComm_t comm = reinterpret_cast<ncclComm_t>(comm_ptr);
  ncclCommProperties_t props = NCCL_COMM_PROPERTIES_INITIALIZER;
  NCCL_OK(ncclCommQueryProperties(comm, &props));
  FUSED_TP_CHECK(props.deviceApiSupport,
                 "NCCL Device API is required for SM120 Fused-TP 8G GIN mode");
  FUSED_TP_CHECK(props.ginType == NCCL_GIN_TYPE_GDAKI,
                 "SM120 Fused-TP 8G GIN session requires NCCL GDAKI GIN (got ginType=",
                 int(props.ginType), ")");
  s->comm = comm;

  NCCL_OK(ncclCommWindowRegister(s->comm, s->sym_ptr, s->off.total_bytes, &s->win,
                                 NCCL_WIN_COLL_SYMMETRIC));
  ncclDevCommRequirements_t req = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
  req.ginContextCount = 2;
  req.ginSignalCount = 8;
  req.worldGinBarrierCount = 0;
  req.ginConnectionType = NCCL_GIN_CONNECTION_FULL;
  req.ginStrongSignalsRequired = true;
  req.ginVaSignalsRequired = false;
  NCCL_OK(ncclDevCommCreate(s->comm, &req, &s->host_dev_comm));
  FUSED_TP_CHECK(s->host_dev_comm.ginContextCount >= 2, "need >= 2 GIN contexts");
  s->dev_comm_ok = true;
  FUSED_TP_CUDA_CHECK(cudaMemcpy(s->device_dev_comm, &s->host_dev_comm, sizeof(ncclDevComm),
                                 cudaMemcpyHostToDevice));

  t::resolve_lsa_ptrs_kernel<<<1, 1>>>(s->device_dev_comm, s->win, s->world, s->probe_d_ptrs,
                                       s->probe_d_mask);
  FUSED_TP_CUDA_CHECK(cudaDeviceSynchronize());
  uint64_t h_ptrs[t::kMaxWorld] = {};
  FUSED_TP_CUDA_CHECK(
      cudaMemcpy(h_ptrs, s->probe_d_ptrs, sizeof(uint64_t) * t::kMaxWorld, cudaMemcpyDeviceToHost));
  FUSED_TP_CUDA_CHECK(
      cudaMemcpy(&s->lsa_mask, s->probe_d_mask, sizeof(int), cudaMemcpyDeviceToHost));

  populate_topology_partition(s, h_ptrs, force_direct_gin);
  return ffi::Array<int64_t>{id,
                             int64_t(s->sm_count),
                             int64_t(s->lsa_mask),
                             int64_t(s->off.total_bytes),
                             int64_t(s->partner),
                             int64_t(s->lsa_domain_size),
                             int64_t(s->mode)};
}

ffi::Bytes get_p2p_handle(int64_t id) {
  Tp8GSession* s = g_sess.at(id);
  return ffi::Bytes(reinterpret_cast<const char*>(&s->p2p_handle), sizeof(cudaIpcMemHandle_t));
}

// Safe cross-socket partner P2P attach:
// 1. Checks cudaDeviceCanAccessPeer BEFORE calling cudaDeviceEnablePeerAccess /
// cudaIpcOpenMemHandle.
// 2. Optionally probes BAR1 D2D bandwidth against min_bw_gbps (default 15.0 GB/s).
// 3. On disabled/slow P2P, leaves p2p_partner = nullptr and returns {0, bw_x1000} cleanly (no
// crash!)
//    so the kernel automatically runs the pure-GIN cross-socket path.
ffi::Array<int64_t> attach_partner_p2p(int64_t id, int64_t partner_dev, ffi::Bytes handle_bytes,
                                       double min_bw_gbps) {
  Tp8GSession* s = g_sess.at(id);
  ffi::CUDADeviceGuard guard(s->device);
  if (s->p2p_partner != nullptr) {
    cudaIpcCloseMemHandle(s->p2p_partner);
    s->p2p_partner = nullptr;
  }
  s->partner_p2p_enabled = false;
  s->partner_p2p_bw_gbps = 0.0;

  if (s->mode == 1 || handle_bytes.size() != sizeof(cudaIpcMemHandle_t) || partner_dev < 0) {
    return ffi::Array<int64_t>{0, 0};
  }

  int can_access = 0;
  cudaError_t ce = cudaDeviceCanAccessPeer(&can_access, s->device, int(partner_dev));
  if (ce != cudaSuccess || !can_access) {
    cudaGetLastError();
    return ffi::Array<int64_t>{0, 0};
  }

  cudaError_t pe = cudaDeviceEnablePeerAccess(int(partner_dev), 0);
  if (pe == cudaErrorPeerAccessAlreadyEnabled) {
    cudaGetLastError();
  } else if (pe != cudaSuccess) {
    cudaGetLastError();
    return ffi::Array<int64_t>{0, 0};
  }

  cudaIpcMemHandle_t h{};
  std::memcpy(&h, handle_bytes.data(), sizeof(cudaIpcMemHandle_t));
  void* remote_ptr = nullptr;
  cudaError_t ie = cudaIpcOpenMemHandle(&remote_ptr, h, cudaIpcMemLazyEnablePeerAccess);
  if (ie != cudaSuccess || remote_ptr == nullptr) {
    cudaGetLastError();
    return ffi::Array<int64_t>{0, 0};
  }

  double bw_gbps = 0.0;
  if (min_bw_gbps > 0.0) {
    cudaStream_t stream = get_stream(DLDevice{kDLCUDA, static_cast<int>(s->device)});
    uint8_t* dst = static_cast<uint8_t*>(s->p2p_local) + s->p2p_off.probe_buf;
    const uint8_t* src = static_cast<const uint8_t*>(remote_ptr) + s->p2p_off.probe_buf;
    bw_gbps = measure_d2d_gbps(dst, src, kProbeBytes, stream);
    s->partner_p2p_bw_gbps = bw_gbps;
    if (bw_gbps < min_bw_gbps) {
      cudaIpcCloseMemHandle(remote_ptr);
      cudaGetLastError();
      return ffi::Array<int64_t>{0, int64_t(bw_gbps * 1000.0)};
    }
  }

  s->p2p_partner = remote_ptr;
  s->partner_p2p_enabled = true;
  return ffi::Array<int64_t>{1, int64_t(bw_gbps * 1000.0)};
}

int64_t disable_partner_p2p(int64_t id) {
  Tp8GSession* s = g_sess.at(id);
  ffi::CUDADeviceGuard guard(s->device);
  bool ok = true;
  if (s->p2p_partner != nullptr) {
    cudaError_t ce = cudaIpcCloseMemHandle(s->p2p_partner);
    if (ce != cudaSuccess) {
      cudaGetLastError();
      ok = false;
    } else {
      s->p2p_partner = nullptr;
    }
  }
  s->partner_p2p_enabled = false;
  return ok ? 1 : 0;
}

ffi::Array<int64_t> session_topology(int64_t id) {
  Tp8GSession* s = g_sess.at(id);
  return ffi::Array<int64_t>{
      int64_t(s->world),           int64_t(s->rank),
      int64_t(s->lsa_mask),        int64_t(s->lsa_domain_size),
      int64_t(s->has_gin ? 1 : 0), int64_t(s->partner_p2p_enabled ? 1 : 0),
      int64_t(s->partner),         int64_t(s->partner_p2p_bw_gbps * 1000.0),
  };
}

void destroy_session(int64_t id) {
  auto it = g_sess.find(id);
  if (it == g_sess.end()) return;
  Tp8GSession* s = it->second;
  g_sess.erase(it);
  if (s->closed) {
    delete s;
    return;
  }
  s->closed = true;
  ffi::CUDADeviceGuard guard(s->device);
  cudaDeviceSynchronize();
  cudaFree(s->inter);
  cudaFree(s->inter_s);
  cudaFree(s->tmeta);
  cudaFree(s->exp_tok);
  cudaFree(s->acc);
  cudaFree(s->tokcnt);
  cudaFree(s->gmap);
  cudaFree(s->ctr);
  if (s->rs_stage) cudaFree(s->rs_stage);
  if (s->p2p_partner) cudaIpcCloseMemHandle(s->p2p_partner);
  if (s->p2p_local) cudaFree(s->p2p_local);
  if (s->probe_d_ptrs) cudaFree(s->probe_d_ptrs);
  if (s->probe_d_mask) cudaFree(s->probe_d_mask);
  if (s->device_dev_comm) cudaFree(s->device_dev_comm);
  if (s->dev_comm_ok) ncclDevCommDestroy(s->comm, &s->host_dev_comm);
  if (s->win) ncclCommWindowDeregister(s->comm, s->win);
  if (s->sym_ptr) ncclMemFree(s->sym_ptr);
  delete s;
}

ffi::Array<int64_t> session_status(int64_t id) {
  Tp8GSession* s = g_sess.at(id);
  ffi::CUDADeviceGuard guard(s->device);
  int h[8] = {};
  FUSED_TP_CUDA_CHECK(cudaMemcpy(h, s->ctr, sizeof(h), cudaMemcpyDeviceToHost));
  return ffi::Array<int64_t>{int64_t(h[t::kCtrEpoch]), int64_t(h[t::kCtrErr]),
                             int64_t(h[t::kCtrErrCount])};
}

void launch_forward(int64_t id, TensorView out, TensorView x_in, TensorView x_sf_in,
                    TensorView x_bf16_in, TensorView topk_ids_in, TensorView topk_w_in,
                    TensorView l1, TensorView l2, TensorView l1s, TensorView l2s,
                    int64_t num_tokens, int64_t act_dtype, int64_t return_codec,
                    double swiglu_limit, int64_t width, int64_t nb2, int64_t split1,
                    int64_t rbmajor, int64_t pf_bytes, int64_t stamps_ptr, int64_t grid) {
  Tp8GSession* s = g_sess.at(id);
  ffi::CUDADeviceGuard guard(s->device);
  FUSED_TP_CHECK(act_dtype == t::kMXFP4 || act_dtype == t::kFP8, "invalid act_dtype");
  FUSED_TP_CHECK(return_codec == t::kLosslessBf16 || return_codec == t::kLosslessInt8,
                 "SM120 Fused-TP forbids lossy return codecs (got ", return_codec,
                 "; only kLosslessBf16=0 and kLosslessInt8=1 are permitted)");

  t::Args a{};
  a.dev_comm = s->device_dev_comm;
  a.win = s->win;
  a.off = s->off;
  a.p2p_off = s->p2p_off;
  for (int j = 0; j < t::kSockSize; ++j) {
    a.lsa_ptr[j] = s->lsa_ptr[j];
    a.lsa_ranks[j] = s->lsa_ranks[j];
    a.rem_ranks[j] = s->rem_ranks[j];
  }
  for (int w = 0; w < t::kMaxWorld; ++w) {
    a.rank_to_lj[w] = s->rank_to_lj[w];
    a.rank_is_local[w] = s->rank_is_local[w];
    a.peer_lsa_ptr[w] = s->peer_lsa_ptr[w];
    a.peer_is_lsa[w] = s->peer_is_lsa[w];
    a.lsa_peers[w] = s->lsa_peers[w];
    a.gin_peers[w] = s->gin_peers[w];
  }
  a.n_lsa_peers = s->n_lsa_peers;
  a.n_gin_peers = s->n_gin_peers;
  a.rs_stage = s->rs_stage;
  a.loc_r = s->loc_r;
  a.partner = s->partner;
  a.return_codec = int(return_codec);
  a.p2p_local = static_cast<uint8_t*>(s->p2p_local);
  a.p2p_partner = s->partner_p2p_enabled ? static_cast<uint8_t*>(s->p2p_partner) : nullptr;

  a.T = int(num_tokens);
  a.H = s->H;
  a.I_real = s->I_real;
  a.I_pad = s->I_pad;
  a.E = s->E;
  a.W = s->world;
  a.TOPK = s->TOPK;
  a.TCAP = s->TCAP;
  a.rank = s->rank;
  FUSED_TP_CHECK(a.T >= 0 && a.T <= a.TCAP);
  FUSED_TP_CHECK(width == 8 || width == 16 || width == 32,
                 "tp_moe_hier_8g width must be 8, 16, or 32; got ", width);
  FUSED_TP_CHECK(nb2 == 1 || nb2 == 2, "tp_moe_hier_8g nb2 must be 1 or 2; got ", nb2);
  const size_t tile_cols = size_t(std::max<int64_t>(256, int64_t(t::kWarps) * nb2 * 16));
  const size_t s_tile_bytes = size_t(width) * tile_cols * sizeof(float);
  const size_t req_tile_bytes =
      ((act_dtype == t::kFP8) ? size_t(a.H) : size_t(a.H / 2)) + size_t(a.H / 32);
  FUSED_TP_CHECK(s_tile_bytes >= req_tile_bytes, "tp_moe_hier_8g s_tile capacity (", s_tile_bytes,
                 " B for width=", width, ", nb2=", nb2, ") < required (", req_tile_bytes,
                 " B for act_dtype=", act_dtype, ", H=", a.H, "); promote width");
  FUSED_TP_CHECK(grid == 0 || grid >= 3, "tp_moe_hier_8g requires grid >= 3 CTAs (got ", grid, ")");
  FUSED_TP_CHECK(split1 == 1 || split1 == 2, "split1 must be 1 or 2; got ", split1);
  FUSED_TP_CHECK((2 * a.I_real) % (t::kRowsPerItem / split1) == 0,
                 "2*I_real must divide rows1=128/split1 (use split1=2 for I_real=288)");

  FUSED_TP_CHECK(tv_is_cuda(out) && tv_device_id(out) == s->device && tv_is_contiguous(out) &&
                     tv_is_bf16(out) && out.ndim() == 2 && out.size(0) == a.T && out.size(1) == a.H,
                 "tp_moe_hier_8g out must be contiguous CUDA bf16 [T, H] on session device");
  FUSED_TP_CHECK(
      tv_is_cuda(topk_ids_in) && tv_device_id(topk_ids_in) == s->device &&
          tv_is_contiguous(topk_ids_in) && tv_is_int64(topk_ids_in) && topk_ids_in.ndim() == 2 &&
          topk_ids_in.size(0) == a.T && topk_ids_in.size(1) == a.TOPK,
      "tp_moe_hier_8g topk_ids must be contiguous CUDA int64 [T, TOPK] on session device");
  FUSED_TP_CHECK(
      tv_is_cuda(topk_w_in) && tv_device_id(topk_w_in) == s->device &&
          tv_is_contiguous(topk_w_in) && tv_is_fp32(topk_w_in) && topk_w_in.ndim() == 2 &&
          topk_w_in.size(0) == a.T && topk_w_in.size(1) == a.TOPK,
      "tp_moe_hier_8g topk_w must be contiguous CUDA float32 [T, TOPK] on session device");
  if (x_bf16_in.numel() > 0) {
    FUSED_TP_CHECK(tv_is_cuda(x_bf16_in) && tv_device_id(x_bf16_in) == s->device &&
                       tv_is_contiguous(x_bf16_in) && tv_is_bf16(x_bf16_in) &&
                       x_bf16_in.ndim() == 2 && x_bf16_in.size(0) == a.T &&
                       x_bf16_in.size(1) == a.H,
                   "tp_moe_hier_8g x_bf16 must be contiguous CUDA bf16 [T, H] on session device");
    a.x_bf16 = reinterpret_cast<const __nv_bfloat16*>(x_bf16_in.data_ptr());
  } else if (a.T > 0) {
    const int64_t x_row = (act_dtype == t::kFP8) ? a.H : (a.H / 2);
    FUSED_TP_CHECK(tv_is_cuda(x_in) && tv_device_id(x_in) == s->device && tv_is_contiguous(x_in) &&
                       int64_t(x_in.numel()) * int64_t(tv_elem_bytes(x_in)) >= int64_t(a.T) * x_row,
                   "tp_moe_hier_8g x_in must be contiguous CUDA tensor on session device");
    FUSED_TP_CHECK(
        tv_is_cuda(x_sf_in) && tv_device_id(x_sf_in) == s->device && tv_is_contiguous(x_sf_in) &&
            int64_t(x_sf_in.numel()) * int64_t(tv_elem_bytes(x_sf_in)) >= int64_t(a.T) * (a.H / 32),
        "tp_moe_hier_8g x_sf_in must be contiguous CUDA tensor on session device");
    a.x = static_cast<const uint8_t*>(x_in.data_ptr());
    a.x_sf = static_cast<const uint8_t*>(x_sf_in.data_ptr());
  }
  a.l1_stride = size_t(2 * a.I_real) * a.H / 2;
  a.l2_stride = size_t(a.H) * a.I_pad / 2;
  a.l1s_stride = a.l1_stride / 16;
  a.l2s_stride = size_t(a.H) * ((a.I_pad + 127) / 128) * 4;
  FUSED_TP_CHECK(
      tv_is_cuda(l1) && tv_device_id(l1) == s->device && tv_is_contiguous(l1) &&
          size_t(l1.numel()) * size_t(tv_elem_bytes(l1)) >= size_t(a.E) * a.l1_stride &&
          tv_is_cuda(l2) && tv_device_id(l2) == s->device && tv_is_contiguous(l2) &&
          size_t(l2.numel()) * size_t(tv_elem_bytes(l2)) >= size_t(a.E) * a.l2_stride &&
          tv_is_cuda(l1s) && tv_device_id(l1s) == s->device && tv_is_contiguous(l1s) &&
          size_t(l1s.numel()) * size_t(tv_elem_bytes(l1s)) >= size_t(a.E) * a.l1s_stride &&
          tv_is_cuda(l2s) && tv_device_id(l2s) == s->device && tv_is_contiguous(l2s) &&
          size_t(l2s.numel()) * size_t(tv_elem_bytes(l2s)) >= size_t(a.E) * a.l2s_stride,
      "tp_moe_hier_8g weights/scales must be contiguous CUDA tensors on session device with "
      "sufficient bytes");
  a.topk_ids = reinterpret_cast<int64_t*>(topk_ids_in.data_ptr());
  a.topk_w = reinterpret_cast<float*>(topk_w_in.data_ptr());
  a.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  a.l1 = static_cast<const uint8_t*>(l1.data_ptr());
  a.l2 = static_cast<const uint8_t*>(l2.data_ptr());
  a.l1s = static_cast<const uint8_t*>(l1s.data_ptr());
  a.l2s = static_cast<const uint8_t*>(l2s.data_ptr());

  a.inter = s->inter;
  a.inter_s = s->inter_s;
  a.tmeta = s->tmeta;
  a.exp_tok = s->exp_tok;
  a.acc = s->acc;
  a.tokcnt = s->tokcnt;
  a.gmap = s->gmap;
  a.ctr = s->ctr;
  a.stamps = reinterpret_cast<unsigned long long*>(stamps_ptr);
  a.pf_bytes = pf_bytes > 0 ? (pf_bytes & ~int64_t(4095)) : 0;
  a.split1 = int(split1);
  a.rbmajor = int(rbmajor);
  a.swiglu_limit = float(swiglu_limit);

  cudaStream_t stream = get_stream(DLDevice{kDLCUDA, static_cast<int>(s->device)});
  if (s->mode == 1) {
#define L_(A_, W_, N_) launch_gin_direct<A_, W_, N_>(a, s->device, stream, int(grid))
    TP8_SWITCH(int(act_dtype), int(width), int(nb2), L_)
#undef L_
  } else {
#define L_(A_, W_, N_) launch<A_, W_, N_>(a, s->device, stream, int(grid))
    TP8_SWITCH(int(act_dtype), int(width), int(nb2), L_)
#undef L_
  }
}

}  // namespace

TVM_FFI_DLL_EXPORT_TYPED_FUNC(probe_query_props, probe_query_props);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(probe_window_alloc, probe_window_alloc);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(probe_window_register, probe_window_register);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(probe_window_measure, probe_window_measure);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(probe_window_close, probe_window_close);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(session_alloc, session_alloc);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(session_register, session_register);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(get_p2p_handle, get_p2p_handle);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(attach_partner_p2p, attach_partner_p2p);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(disable_partner_p2p, disable_partner_p2p);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(session_topology, session_topology);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(destroy_session, destroy_session);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(session_status, session_status);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(launch_forward, launch_forward);
