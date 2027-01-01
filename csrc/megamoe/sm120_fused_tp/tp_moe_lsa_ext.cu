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
// PyTorch C++ extension binding for tp_moe_lsa.cuh
// Covers 4G LSA and 8G Direct BAR1 P2P (Broadcom PEX, full 8-GPU LSA, zero GDAKI GIN required).
// Supports W4A4 + W4A8 + Fused-BF16 input quant, 32-col slicing (I_real/I_pad), strict lossless
// ReturnCodec.

#include <tvm/ffi/container/array.h>
#include <tvm/ffi/string.h>

#include <sstream>
#include <string>
#include <utility>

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

#include <flashinfer/megamoe/sm120_fused_tp/tp_moe_lsa.cuh>

namespace t = tpmoe_v4;

enum Off : int { kTotal = 0, kPool, kTokFlag, kRoute, kRouteHdr, kRs, kRsFlag, kCtr, kNumOff };

template <int kAct, int kTileN, int kNb2>
static int grid_size(int dev) {
  static int grids[64] = {};
  if (grids[dev] > 0) return grids[dev];
  int sms = 0, occ = 0;
  FUSED_TP_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess);
  FUSED_TP_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                     &occ, t::tp_moe_v4_kernel<kAct, kTileN, kNb2>, t::kThreads, 0) == cudaSuccess);
  FUSED_TP_CHECK(occ >= 1, "tp_moe_lsa_kernel does not fit on an SM");
  return grids[dev] = occ * sms;
}

template <int kAct, int kTileN, int kNb2>
static void launch(t::Args& a, int dev, cudaStream_t s, int grid) {
  void* params[] = {&a};
  const int g = grid > 0 ? grid : grid_size<kAct, kTileN, kNb2>(dev);
  FUSED_TP_CHECK(g >= 2, "tp_moe_lsa requires grid >= 2 CTAs (got ", g, ")");
  const cudaError_t err = cudaLaunchCooperativeKernel(
      reinterpret_cast<const void*>(t::tp_moe_v4_kernel<kAct, kTileN, kNb2>), dim3(g),
      dim3(t::kThreads), params, 0, s);
  FUSED_TP_CHECK(err == cudaSuccess, "tp_moe_lsa launch: ", cudaGetErrorString(err));
}

#define TP_LSA_SWITCH(act, width, nb2, F)                       \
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

int64_t tp_lsa_grid(int64_t act_dtype, int64_t width, int64_t nb2, int64_t dev) {
  int g = 0;
#define G_(A_, W_, N_) g = grid_size<A_, W_, N_>(int(dev))
  TP_LSA_SWITCH(int(act_dtype), int(width), int(nb2), G_)
#undef G_
  return g;
}

void tp_lsa_forward(TensorView out, TensorView symm, ffi::Array<int64_t> peer_ptrs, int64_t rank,
                    ffi::Array<int64_t> offsets, TensorView x_in, TensorView x_sf_in,
                    TensorView x_bf16_in, TensorView topk_ids_in, TensorView topk_w_in,
                    TensorView l1, TensorView l2, TensorView l1s, TensorView l2s, TensorView inter,
                    TensorView inter_s, TensorView tmeta, TensorView exp_tok, TensorView acc,
                    TensorView tokcnt, TensorView gmap, ffi::Array<int64_t> dims,
                    int64_t num_tokens, int64_t act_dtype, int64_t return_codec,
                    double swiglu_limit, int64_t width, int64_t stamps_ptr, int64_t pf_bytes,
                    int64_t grid, int64_t nb2, int64_t split1, int64_t rbmajor, int64_t pf_fc2,
                    int64_t ksi, TensorView f1acc, TensorView f1cnt, int64_t f1rows) {
  FUSED_TP_CHECK(offsets.size() == kNumOff && (dims.size() == 5 || dims.size() == 6));
  const int W = static_cast<int>(peer_ptrs.size());
  FUSED_TP_CHECK(W >= 1 && W <= t::kMaxWorld && rank >= 0 && rank < W);
  FUSED_TP_CHECK(act_dtype == t::kMXFP4 || act_dtype == t::kFP8);
  FUSED_TP_CHECK(return_codec == t::kLosslessBf16,
                 "SM120 Fused-TP LSA path implements native BF16 return only (got return_codec=",
                 return_codec, "; pass ReturnCodec::kLosslessBf16=0)");
  t::Args a{};
  a.E = int(dims[0]);
  a.TOPK = int(dims[1]);
  a.H = int(dims[2]);
  a.I_real = int(dims[3]);
  a.TCAP = int(dims[4]);
  a.I_pad = (dims.size() == 6) ? int(dims[5]) : (((a.I_real + 63) / 64) * 64);
  a.W = W;
  a.rank = int(rank);
  a.T = int(num_tokens);
  a.return_codec = int(return_codec);
  FUSED_TP_CHECK(a.E > 0 && a.E <= t::kMaxE && a.TOPK > 0 && a.TOPK <= t::kMaxTopk && a.H > 0 &&
                 a.H % 256 == 0 && a.I_real > 0 && a.I_real % 32 == 0 && a.I_pad >= a.I_real &&
                 a.I_pad % 64 == 0);
  FUSED_TP_CHECK(a.T >= 0 && a.T <= a.TCAP && a.TCAP <= t::kMaxTokens);
  FUSED_TP_CHECK(width == 8 || width == 16 || width == 32,
                 "tp_moe_lsa width must be 8, 16, or 32; got ", width);
  FUSED_TP_CHECK(nb2 == 1 || nb2 == 2, "tp_moe_lsa nb2 must be 1 or 2; got ", nb2);
  const size_t smem_stage_bytes =
      ((act_dtype == t::kFP8) ? size_t(a.H) : size_t(a.H / 2)) + size_t(a.H / 32);
  FUSED_TP_CHECK(size_t(width) * 256 * sizeof(float) >= smem_stage_bytes,
                 "tp_moe_lsa s_tile SMEM (", size_t(width) * 256 * sizeof(float),
                 " B) < staging requirement (", smem_stage_bytes, " B) for width=", width,
                 ", H=", a.H, ", act_dtype=", act_dtype, "; promote width");
  FUSED_TP_CHECK(tv_is_cuda(symm) && tv_is_contiguous(symm), "symm must be contiguous CUDA tensor");
  const int sym_dev = tv_device_id(symm);
  ffi::CUDADeviceGuard dev_guard(sym_dev);
  FUSED_TP_CHECK(tv_is_cuda(out) && tv_device_id(out) == sym_dev && tv_is_bf16(out) &&
                     tv_is_contiguous(out) && out.ndim() == 2 && out.size(0) == a.T &&
                     out.size(1) == a.H,
                 "tp_moe_lsa out must be contiguous CUDA bf16 [T, H] on symm device");
  FUSED_TP_CHECK(tv_is_cuda(topk_ids_in) && tv_device_id(topk_ids_in) == sym_dev &&
                     tv_is_int64(topk_ids_in) && tv_is_contiguous(topk_ids_in) &&
                     topk_ids_in.ndim() == 2 && topk_ids_in.size(0) == a.T &&
                     topk_ids_in.size(1) == a.TOPK,
                 "tp_moe_lsa topk_ids must be contiguous CUDA int64 [T, TOPK] on symm device");
  FUSED_TP_CHECK(tv_is_cuda(topk_w_in) && tv_device_id(topk_w_in) == sym_dev &&
                     tv_is_fp32(topk_w_in) && tv_is_contiguous(topk_w_in) &&
                     topk_w_in.ndim() == 2 && topk_w_in.size(0) == a.T &&
                     topk_w_in.size(1) == a.TOPK,
                 "tp_moe_lsa topk_w must be contiguous CUDA float32 [T, TOPK] on symm device");
  FUSED_TP_CHECK(tv_is_cuda(l1) && tv_device_id(l1) == sym_dev && tv_is_contiguous(l1) &&
                     tv_is_cuda(l2) && tv_device_id(l2) == sym_dev && tv_is_contiguous(l2) &&
                     tv_is_cuda(l1s) && tv_device_id(l1s) == sym_dev && tv_is_contiguous(l1s) &&
                     tv_is_cuda(l2s) && tv_device_id(l2s) == sym_dev && tv_is_contiguous(l2s),
                 "tp_moe_lsa weights/scales must be contiguous CUDA tensors on symm device");
  if (x_bf16_in.numel() > 0) {
    FUSED_TP_CHECK(tv_is_cuda(x_bf16_in) && tv_device_id(x_bf16_in) == sym_dev &&
                       tv_is_contiguous(x_bf16_in) && tv_is_bf16(x_bf16_in) &&
                       x_bf16_in.ndim() == 2 && x_bf16_in.size(0) == a.T &&
                       x_bf16_in.size(1) == a.H,
                   "tp_moe_lsa x_bf16 must be contiguous CUDA bf16 [T, H] on symm device");
  } else if (a.T > 0) {
    const int64_t x_row = (act_dtype == t::kFP8) ? a.H : (a.H / 2);
    FUSED_TP_CHECK(tv_is_cuda(x_in) && tv_device_id(x_in) == sym_dev && tv_is_contiguous(x_in) &&
                       int64_t(x_in.numel()) * int64_t(tv_elem_bytes(x_in)) >= int64_t(a.T) * x_row,
                   "tp_moe_lsa x_in must be contiguous CUDA tensor on symm device");
    FUSED_TP_CHECK(
        tv_is_cuda(x_sf_in) && tv_device_id(x_sf_in) == sym_dev && tv_is_contiguous(x_sf_in) &&
            int64_t(x_sf_in.numel()) * int64_t(tv_elem_bytes(x_sf_in)) >= int64_t(a.T) * (a.H / 32),
        "tp_moe_lsa x_sf_in must be contiguous CUDA tensor on symm device");
  }
  FUSED_TP_CHECK(size_t(out.numel()) >= size_t(a.T) * a.H);
  FUSED_TP_CHECK(split1 == 1 || split1 == 2);
  FUSED_TP_CHECK(ksi == 1 || ksi == 2 || ksi == 4);
  FUSED_TP_CHECK((a.H / (split1 * ksi)) % 128 == 0);
  FUSED_TP_CHECK((2 * a.I_real) % (t::kRowsPerItem / split1) == 0,
                 "2*I_real must be divisible by 128/split1 (use split1=2 for I_real=288)");
  FUSED_TP_CHECK(size_t(gmap.numel()) * tv_elem_bytes(gmap) >= sizeof(t::Map));

  if (x_bf16_in.numel() > 0) {
    FUSED_TP_CHECK(tv_is_bf16(x_bf16_in) && tv_is_contiguous(x_bf16_in));
    FUSED_TP_CHECK(size_t(x_bf16_in.numel()) >= size_t(a.T) * a.H);
    a.x_bf16 = reinterpret_cast<const __nv_bfloat16*>(x_bf16_in.data_ptr());
    a.x = nullptr;
    a.x_sf = nullptr;
  } else {
    a.x_bf16 = nullptr;
    const size_t x_need = (act_dtype == t::kMXFP4) ? (size_t(a.T) * a.H / 2) : (size_t(a.T) * a.H);
    FUSED_TP_CHECK(tv_is_contiguous(x_in) && tv_is_contiguous(x_sf_in));
    FUSED_TP_CHECK(size_t(x_in.numel()) * tv_elem_bytes(x_in) >= x_need);
    FUSED_TP_CHECK(size_t(x_sf_in.numel()) * tv_elem_bytes(x_sf_in) >= size_t(a.T) * (a.H / 32));
    a.x = static_cast<const uint8_t*>(x_in.data_ptr());
    a.x_sf = static_cast<const uint8_t*>(x_sf_in.data_ptr());
  }
  FUSED_TP_CHECK(tv_is_int64(topk_ids_in) && tv_is_contiguous(topk_ids_in));
  FUSED_TP_CHECK(tv_is_fp32(topk_w_in) && tv_is_contiguous(topk_w_in));
  a.topk_ids = reinterpret_cast<int64_t*>(topk_ids_in.data_ptr());
  a.topk_w = reinterpret_cast<float*>(topk_w_in.data_ptr());

  a.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  a.l1 = static_cast<const uint8_t*>(l1.data_ptr());
  a.l2 = static_cast<const uint8_t*>(l2.data_ptr());
  a.l1s = static_cast<const uint8_t*>(l1s.data_ptr());
  a.l2s = static_cast<const uint8_t*>(l2s.data_ptr());
  a.l1_stride = size_t(2 * a.I_real) * a.H / 2;
  a.l2_stride = size_t(a.H) * a.I_pad / 2;
  a.l1s_stride = a.l1_stride / 16;
  a.l2s_stride = size_t(a.H) * ((a.I_pad + 127) / 128) * 4;
  FUSED_TP_CHECK(
      size_t(l1.numel()) * size_t(tv_elem_bytes(l1)) >= size_t(a.E) * a.l1_stride &&
          size_t(l2.numel()) * size_t(tv_elem_bytes(l2)) >= size_t(a.E) * a.l2_stride &&
          size_t(l1s.numel()) * size_t(tv_elem_bytes(l1s)) >= size_t(a.E) * a.l1s_stride &&
          size_t(l2s.numel()) * size_t(tv_elem_bytes(l2s)) >= size_t(a.E) * a.l2s_stride,
      "tp_moe_lsa weight/scale buffer too small for E*stride");

  a.inter = static_cast<uint8_t*>(inter.data_ptr());
  a.inter_s = static_cast<uint32_t*>(inter_s.data_ptr());
  a.tmeta = reinterpret_cast<int4*>(tmeta.data_ptr());
  a.exp_tok = reinterpret_cast<int*>(exp_tok.data_ptr());
  a.acc = reinterpret_cast<float*>(acc.data_ptr());
  a.tokcnt = reinterpret_cast<int*>(tokcnt.data_ptr());
  a.gmap = reinterpret_cast<t::Map*>(gmap.data_ptr());

  char* local = static_cast<char*>(symm.data_ptr());
  a.ctr = reinterpret_cast<int*>(local + offsets[kCtr]);
  a.stamps = reinterpret_cast<unsigned long long*>(stamps_ptr);
  a.pf_bytes = pf_bytes > 0 ? (pf_bytes & ~int64_t(4095)) : 0;
  a.split1 = int(split1);
  a.rbmajor = int(rbmajor);
  a.pf_fc2 = int(pf_fc2);
  a.ksi = int(ksi);
  a.f1acc = f1acc.numel() ? reinterpret_cast<float*>(f1acc.data_ptr()) : nullptr;
  a.f1cnt = f1cnt.numel() ? reinterpret_cast<int*>(f1cnt.data_ptr()) : nullptr;
  a.f1rows = int(f1rows);
  a.swiglu_limit = float(swiglu_limit);

  for (int w = 0; w < W; ++w) {
    char* p = reinterpret_cast<char*>(static_cast<uintptr_t>(peer_ptrs[w]));
    a.peers.pool[w] = reinterpret_cast<uint8_t*>(p + offsets[kPool]);
    a.peers.tok_flag[w] = reinterpret_cast<unsigned long long*>(p + offsets[kTokFlag]);
    a.peers.route[w] = reinterpret_cast<t::RouteRec*>(p + offsets[kRoute]);
    a.peers.route_hdr[w] = reinterpret_cast<unsigned long long*>(p + offsets[kRouteHdr]);
    a.peers.rs[w] = reinterpret_cast<__nv_bfloat16*>(p + offsets[kRs]);
    a.peers.rs_flag[w] = reinterpret_cast<int*>(p + offsets[kRsFlag]);
  }

  ffi::CUDADeviceGuard guard(out.device().device_id);
  const int dev = out.device().device_id;
  cudaStream_t stream = get_stream(DLDevice{kDLCUDA, static_cast<int>(dev)});
#define L_(A_, W_, N_) launch<A_, W_, N_>(a, dev, stream, int(grid))
  TP_LSA_SWITCH(int(act_dtype), int(width), int(nb2), L_)
#undef L_
}

int64_t tp_lsa_map_bytes() { return int64_t(sizeof(t::Map)); }

TVM_FFI_DLL_EXPORT_TYPED_FUNC(forward, tp_lsa_forward);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(grid, tp_lsa_grid);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(map_bytes, tp_lsa_map_bytes);
