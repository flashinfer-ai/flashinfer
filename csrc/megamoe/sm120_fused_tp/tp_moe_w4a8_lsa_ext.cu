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
// torch extension binding of tp_moe.cuh (v3): one cooperative launch per call on the current
// stream (CUDA-graph capturable). Buffer offsets come from tpmoe.py (buffer_layout).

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

#include <flashinfer/megamoe/sm120_fused_tp/tp_moe_w4a8_lsa.cuh>

namespace t = tpmoe;

// symmetric-buffer offsets, in tpmoe.py buffer_layout order (index 0 = total bytes)
enum Off : int {
  kTotal = 0,
  kX,
  kXSf,
  kTopkIdx,
  kTopkW,
  kPool,
  kList,
  kShFlag,
  kRoute,
  kLlRoute,
  kRouteFlag,
  kRs,
  kRsFlag,
  kCtr,
  kAg,
  kAgFlag,
  kLlX,
  kLlRs,
  kNumOff
};

template <int kTileN, int kNb2>
static int grid_size(int dev) {
  static int grids[64] = {};
  if (grids[dev] > 0) return grids[dev];
  int sms = 0, occ = 0;
  FUSED_TP_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess);
  FUSED_TP_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, t::tp_moe_kernel<kTileN, kNb2>,
                                                               t::kWarps * 32, 0) == cudaSuccess);
  FUSED_TP_CHECK(occ >= 1, "tp_moe_kernel does not fit on an SM");
  return grids[dev] = occ * sms;
}

template <int kTileN, int kNb2>
static void launch(t::Args& a, int dev, cudaStream_t s, int grid) {
  constexpr size_t kSmemTileBytes = size_t(kTileN) * 1024;
  if (!a.replicated) {
    FUSED_TP_CHECK(size_t(a.H) + size_t(a.H) / 32 <= kSmemTileBytes, "hidden=", a.H, " requires ",
                   size_t(a.H) + size_t(a.H) / 32,
                   " B of SMEM staging, exceeding s_tile capacity (", kSmemTileBytes,
                   " B) for width=", kTileN, "; use a larger width (16 or 32)");
  }
  void* params[] = {&a};
  const int g = grid > 0 ? grid : grid_size<kTileN, kNb2>(dev);
  const cudaError_t err =
      cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(t::tp_moe_kernel<kTileN, kNb2>),
                                  dim3(g), dim3(t::kWarps * 32), params, 0, s);
  FUSED_TP_CHECK(err == cudaSuccess, "tp_moe launch: ", cudaGetErrorString(err));
}

#define TP_SWITCH(width, nb2, F)                                         \
  switch (width * 10 + nb2) {                                            \
    case 81:                                                             \
      F(8, 1);                                                           \
      break;                                                             \
    case 82:                                                             \
      F(8, 2);                                                           \
      break;                                                             \
    case 161:                                                            \
      F(16, 1);                                                          \
      break;                                                             \
    case 162:                                                            \
      F(16, 2);                                                          \
      break;                                                             \
    case 321:                                                            \
      F(32, 1);                                                          \
      break;                                                             \
    case 322:                                                            \
      F(32, 2);                                                          \
      break;                                                             \
    default:                                                             \
      FUSED_TP_CHECK(false, "width must be 8, 16 or 32 and nb2 1 or 2"); \
  }

int64_t tp_grid(int64_t width, int64_t nb2, int64_t dev) {
  int g = 0;
#define G_(W_, N_) g = grid_size<W_, N_>(int(dev))
  TP_SWITCH(int(width), int(nb2), G_)
#undef G_
  return g;
}

void tp_moe_forward(TensorView out, TensorView symm, ffi::Array<int64_t> peer_ptrs, int64_t rank,
                    ffi::Array<int64_t> offsets, TensorView l1, TensorView l2, TensorView l1s,
                    TensorView l2s, TensorView inter, TensorView inter_s, TensorView tmeta,
                    TensorView acc, TensorView part, TensorView tokcnt, TensorView gmap,
                    TensorView rep_tok, TensorView rep_nvalid, ffi::Array<int64_t> dims,
                    int64_t num_tokens, double swiglu_limit, int64_t width, int64_t stamps_ptr,
                    int64_t pf_bytes, int64_t grid, int64_t nb2, int64_t split1, int64_t rbmajor,
                    int64_t pf_fc2, int64_t ksi, TensorView f1acc, TensorView f1cnt, int64_t f1rows,
                    int64_t replicated, int64_t rep_ar_mode, TensorView x_in, TensorView x_sf_in,
                    TensorView topk_ids_in, TensorView topk_w_in, TensorView sh_l1,
                    TensorView sh_l2, TensorView sh_l1s, TensorView sh_l2s, TensorView sh_inter,
                    TensorView sh_inter_s, int64_t sh_fp8, int64_t I_sh, double sh_swiglu_limit,
                    int64_t ll_rs_max_t, int64_t return_codec) {
  // dims: [E, TOPK, H, I (this rank's slice), TCAP]
  FUSED_TP_CHECK(offsets.size() == kNumOff && dims.size() == 5);
  const int W = static_cast<int>(peer_ptrs.size());
  FUSED_TP_CHECK(W >= 1 && W <= t::kMaxWorld && rank >= 0 && rank < W);
  FUSED_TP_CHECK(return_codec == t::kLosslessBf16,
                 "SM120 Fused-TP LSA path implements native BF16 return only (got return_codec=",
                 return_codec, "; pass ReturnCodec::kLosslessBf16=0)");
  t::Args a{};
  a.E = int(dims[0]), a.TOPK = int(dims[1]), a.H = int(dims[2]), a.I = int(dims[3]),
  a.TCAP = int(dims[4]);
  FUSED_TP_CHECK(a.E > 0 && a.E <= t::kMaxE && a.TOPK > 0 && a.TOPK <= t::kMaxTopk && a.H > 0 &&
                 a.H % 256 == 0 && a.I > 0 && a.I % 32 == 0);
  FUSED_TP_CHECK(a.TCAP > 0 && a.TCAP <= t::kMaxTokens);
  a.replicated = int(replicated != 0);
  FUSED_TP_CHECK(tv_is_cuda(symm) && tv_is_contiguous(symm), "symm must be contiguous CUDA tensor");
  const int dev_id = tv_device_id(symm);
  ffi::CUDADeviceGuard dev_guard(dev_id);
  FUSED_TP_CHECK(tv_is_cuda(out) && tv_device_id(out) == dev_id && tv_is_contiguous(out) &&
                     tv_is_bf16(out) && out.ndim() == 2 && out.size(0) == num_tokens &&
                     out.size(1) == a.H,
                 "tp_moe_w4a8_lsa out must be contiguous CUDA bf16 [T, H] on symm device");
  FUSED_TP_CHECK(tv_is_cuda(l1) && tv_device_id(l1) == dev_id && tv_is_contiguous(l1) &&
                     tv_is_cuda(l2) && tv_device_id(l2) == dev_id && tv_is_contiguous(l2) &&
                     tv_is_cuda(l1s) && tv_device_id(l1s) == dev_id && tv_is_contiguous(l1s) &&
                     tv_is_cuda(l2s) && tv_device_id(l2s) == dev_id && tv_is_contiguous(l2s),
                 "tp_moe_w4a8_lsa weights/scales must be contiguous CUDA tensors on symm device");
  if (num_tokens > 0) {
    FUSED_TP_CHECK(tv_is_cuda(x_in) && tv_device_id(x_in) == dev_id && tv_is_contiguous(x_in) &&
                       x_in.numel() > 0 &&
                       (tv_is_bf16(x_in) || encode_dlpack_dtype(x_in.dtype()) == uint8_code ||
                        encode_dlpack_dtype(x_in.dtype()) == float8_e4m3fn_code),
                   "tp_moe_w4a8_lsa x_in must be non-empty contiguous CUDA bf16, uint8, or "
                   "float8_e4m3fn tensor on symm device");
    FUSED_TP_CHECK(
        tv_is_cuda(topk_ids_in) && tv_device_id(topk_ids_in) == dev_id &&
            tv_is_contiguous(topk_ids_in) && tv_is_int64(topk_ids_in) && topk_ids_in.ndim() == 2 &&
            topk_ids_in.size(0) == num_tokens && topk_ids_in.size(1) == a.TOPK,
        "tp_moe_w4a8_lsa topk_ids must be contiguous CUDA int64 [T, TOPK] on symm device");
    FUSED_TP_CHECK(
        tv_is_cuda(topk_w_in) && tv_device_id(topk_w_in) == dev_id && tv_is_contiguous(topk_w_in) &&
            tv_is_fp32(topk_w_in) && topk_w_in.ndim() == 2 && topk_w_in.size(0) == num_tokens &&
            topk_w_in.size(1) == a.TOPK,
        "tp_moe_w4a8_lsa topk_w must be contiguous CUDA float32 [T, TOPK] on symm device");
    if (!tv_is_bf16(x_in)) {
      FUSED_TP_CHECK(
          tv_is_cuda(x_sf_in) && tv_device_id(x_sf_in) == dev_id && tv_is_contiguous(x_sf_in),
          "tp_moe_w4a8_lsa x_sf_in must be contiguous CUDA tensor on symm device");
    }
  }
  a.rep_ar_mode = int(rep_ar_mode != 0);
  if (a.replicated) {
    FUSED_TP_CHECK(num_tokens >= 0 && num_tokens <= int64_t(W) * a.TCAP,
                   "replicated num_tokens=", num_tokens, " exceeds W * TCAP (", int64_t(W) * a.TCAP,
                   ")");
    if (a.rep_ar_mode == 0) {
      FUSED_TP_CHECK(num_tokens <= a.TCAP,
                     "1-stage direct broadcast requires num_tokens <= TCAP; use rep_ar_mode=1");
    }
  } else {
    FUSED_TP_CHECK(num_tokens >= 0 && num_tokens <= a.TCAP, "DP num_tokens=", num_tokens,
                   " exceeds TCAP (", a.TCAP, ")");
  }
  FUSED_TP_CHECK(tv_is_bf16(out) && tv_is_contiguous(out), "out must be contiguous bfloat16");
  FUSED_TP_CHECK(size_t(out.numel()) >= size_t(num_tokens) * a.H, "out numel ", out.numel(),
                 " < num_tokens * H (", size_t(num_tokens) * a.H, ")");
  FUSED_TP_CHECK(split1 == 1 || split1 == 2, "split1 must be 1 or 2");
  FUSED_TP_CHECK(ksi == 1 || ksi == 2 || ksi == 4, "ksi must be 1, 2 or 4");
  FUSED_TP_CHECK((a.H / (split1 * ksi)) % 128 == 0,
                 "hidden / (split1 * ksi) must be a multiple of 128");
  FUSED_TP_CHECK(ksi == 1 || (size_t(f1acc.numel()) >= size_t(ksi) * f1rows * 2 * a.I &&
                              size_t(f1cnt.numel()) >= size_t(f1rows / 8) * (2 * a.I / 64)));
  FUSED_TP_CHECK((a.H / split1) % 128 == 0 && (2 * a.I) % (t::kRowsPerItem / split1) == 0);
  FUSED_TP_CHECK(size_t(gmap.numel()) * tv_elem_bytes(gmap) >= sizeof(t::Map),
                 "gmap buffer smaller than sizeof(Map)");
  FUSED_TP_CHECK(size_t(rep_tok.numel()) >= size_t(W) * a.TCAP * a.TOPK &&
                 size_t(rep_nvalid.numel()) >= size_t(W) * a.TCAP);

  char* local = static_cast<char*>(symm.data_ptr());
  a.x_bf16 = nullptr;
  if (a.replicated && x_in.numel() > 0) {
    FUSED_TP_CHECK(tv_is_contiguous(x_in) && tv_is_contiguous(x_sf_in) &&
                       tv_is_contiguous(topk_ids_in) && tv_is_contiguous(topk_w_in),
                   "replicated inputs must be contiguous");
    FUSED_TP_CHECK(tv_elem_bytes(x_in) == 1 && size_t(x_in.numel()) >= size_t(num_tokens) * a.H);
    FUSED_TP_CHECK(tv_elem_bytes(x_sf_in) == 1 &&
                   size_t(x_sf_in.numel()) >= size_t(num_tokens) * (a.H / 32));
    FUSED_TP_CHECK(tv_is_int64(topk_ids_in) &&
                   size_t(topk_ids_in.numel()) >= size_t(num_tokens) * a.TOPK);
    FUSED_TP_CHECK(tv_is_fp32(topk_w_in) &&
                   size_t(topk_w_in.numel()) >= size_t(num_tokens) * a.TOPK);
    a.x = static_cast<const uint8_t*>(x_in.data_ptr());
    a.x_sf = static_cast<const uint8_t*>(x_sf_in.data_ptr());
    a.topk_ids = reinterpret_cast<int64_t*>(topk_ids_in.data_ptr());
    a.topk_w = reinterpret_cast<float*>(topk_w_in.data_ptr());
  } else if (!a.replicated && x_in.numel() > 0 && tv_is_bf16(x_in)) {
    FUSED_TP_CHECK(
        tv_is_contiguous(x_in) && tv_is_contiguous(topk_ids_in) && tv_is_contiguous(topk_w_in),
        "fused BF16 DP inputs must be contiguous");
    FUSED_TP_CHECK(size_t(x_in.numel()) >= size_t(num_tokens) * a.H);
    FUSED_TP_CHECK(tv_is_int64(topk_ids_in) &&
                   size_t(topk_ids_in.numel()) >= size_t(num_tokens) * a.TOPK);
    FUSED_TP_CHECK(tv_is_fp32(topk_w_in) &&
                   size_t(topk_w_in.numel()) >= size_t(num_tokens) * a.TOPK);
    a.x_bf16 = reinterpret_cast<const __nv_bfloat16*>(x_in.data_ptr());
    a.x = nullptr;
    a.x_sf = nullptr;
    a.topk_ids = reinterpret_cast<int64_t*>(topk_ids_in.data_ptr());
    a.topk_w = reinterpret_cast<float*>(topk_w_in.data_ptr());
  } else if (!a.replicated && x_in.numel() > 0 && tv_elem_bytes(x_in) == 1) {
    FUSED_TP_CHECK(tv_is_contiguous(x_in) && tv_is_contiguous(x_sf_in) &&
                       tv_is_contiguous(topk_ids_in) && tv_is_contiguous(topk_w_in),
                   "direct FP8 DP inputs must be contiguous");
    FUSED_TP_CHECK(size_t(x_in.numel()) >= size_t(num_tokens) * a.H);
    FUSED_TP_CHECK(tv_elem_bytes(x_sf_in) == 1 &&
                   size_t(x_sf_in.numel()) >= size_t(num_tokens) * (a.H / 32));
    FUSED_TP_CHECK(tv_is_int64(topk_ids_in) &&
                   size_t(topk_ids_in.numel()) >= size_t(num_tokens) * a.TOPK);
    FUSED_TP_CHECK(tv_is_fp32(topk_w_in) &&
                   size_t(topk_w_in.numel()) >= size_t(num_tokens) * a.TOPK);
    a.x = static_cast<const uint8_t*>(x_in.data_ptr());
    a.x_sf = static_cast<const uint8_t*>(x_sf_in.data_ptr());
    a.topk_ids = reinterpret_cast<int64_t*>(topk_ids_in.data_ptr());
    a.topk_w = reinterpret_cast<float*>(topk_w_in.data_ptr());
  } else if (!a.replicated && x_in.numel() == 0 && topk_ids_in.numel() == 0 && num_tokens == 0) {
    a.x = reinterpret_cast<const uint8_t*>(local + offsets[kX]);
    a.x_sf = reinterpret_cast<const uint8_t*>(local + offsets[kXSf]);
    a.topk_ids = reinterpret_cast<int64_t*>(local + offsets[kTopkIdx]);
    a.topk_w = reinterpret_cast<float*>(local + offsets[kTopkW]);
  } else {
    a.x = reinterpret_cast<const uint8_t*>(local + offsets[kX]);
    a.x_sf = reinterpret_cast<const uint8_t*>(local + offsets[kXSf]);
    a.topk_ids = reinterpret_cast<int64_t*>(local + offsets[kTopkIdx]);
    a.topk_w = reinterpret_cast<float*>(local + offsets[kTopkW]);
  }
  a.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  a.l1 = static_cast<const uint8_t*>(l1.data_ptr());
  a.l2 = static_cast<const uint8_t*>(l2.data_ptr());
  a.l1s = static_cast<const uint8_t*>(l1s.data_ptr());
  a.l2s = static_cast<const uint8_t*>(l2s.data_ptr());
  a.l1_stride = size_t(2 * a.I) * a.H / 2;
  a.l2_stride = size_t(a.H) * a.I / 2;
  a.l1s_stride = a.l1_stride / 16;
  a.l2s_stride = size_t(a.H) * ((a.I + 127) / 128) * 4;
  FUSED_TP_CHECK(size_t(l1.numel()) >= a.E * a.l1_stride &&
                 size_t(l2.numel()) >= a.E * a.l2_stride);
  FUSED_TP_CHECK(size_t(l1s.numel()) >= a.E * a.l1s_stride &&
                 size_t(l2s.numel()) >= a.E * a.l2s_stride);

  // Optional fused TP shared expert
  a.has_shared = int(I_sh > 0);
  a.sh_fp8 = int(sh_fp8 != 0);
  a.I_sh = int(I_sh);
  a.sh_swiglu_limit = float(sh_swiglu_limit);
  if (a.has_shared) {
    FUSED_TP_CHECK(a.I_sh > 0 && a.I_sh % 32 == 0, "shared I_sh must be a positive multiple of 32");
    const int sh_split1 = ((2 * a.I_sh) % t::kRowsPerItem != 0) ? 2 : int(split1);
    FUSED_TP_CHECK((2 * a.I_sh) % (t::kRowsPerItem / sh_split1) == 0);
    const size_t sh_l1_need =
        a.sh_fp8 ? (size_t(2 * a.I_sh) * a.H) : (size_t(2 * a.I_sh) * a.H / 2);
    const size_t sh_l2_need = a.sh_fp8 ? (size_t(a.H) * a.I_sh) : (size_t(a.H) * a.I_sh / 2);
    const size_t sh_l1s_need = size_t(2 * a.I_sh) * (a.H / 128) * 4;
    const size_t sh_l2s_need = size_t(a.H) * ((a.I_sh + 127) / 128) * 4;
    FUSED_TP_CHECK(size_t(sh_l1.numel()) >= sh_l1_need && size_t(sh_l2.numel()) >= sh_l2_need &&
                       size_t(sh_l1s.numel()) >= sh_l1s_need &&
                       size_t(sh_l2s.numel()) >= sh_l2s_need,
                   "shared expert weight/scale buffer too small");
    const size_t sh_rows = size_t(W) * a.TCAP;
    FUSED_TP_CHECK(size_t(sh_inter.numel()) >= sh_rows * a.I_sh &&
                       size_t(sh_inter_s.numel()) >= sh_rows * t::inter_s_words(a.I_sh),
                   "shared expert intermediate scratch too small");
    a.sh_l1 = static_cast<const uint8_t*>(sh_l1.data_ptr());
    a.sh_l2 = static_cast<const uint8_t*>(sh_l2.data_ptr());
    a.sh_l1s = static_cast<const uint8_t*>(sh_l1s.data_ptr());
    a.sh_l2s = static_cast<const uint8_t*>(sh_l2s.data_ptr());
    a.sh_inter = static_cast<uint8_t*>(sh_inter.data_ptr());
    a.sh_inter_s = static_cast<uint32_t*>(sh_inter_s.data_ptr());
  }

  a.inter = static_cast<uint8_t*>(inter.data_ptr());
  a.inter_s = static_cast<uint32_t*>(inter_s.data_ptr());
  const size_t min_rows = size_t(W) * a.TCAP * a.TOPK + size_t(a.E) * 32;
  FUSED_TP_CHECK(size_t(inter.numel()) >= min_rows * a.I &&
                 size_t(inter_s.numel()) >= min_rows * t::inter_s_words(a.I) &&
                 size_t(tmeta.numel()) >= min_rows * 4);
  a.tmeta = reinterpret_cast<int4*>(tmeta.data_ptr());
  a.acc = reinterpret_cast<float*>(acc.data_ptr());
  a.part = part.numel() ? reinterpret_cast<float*>(part.data_ptr()) : nullptr;
  a.part_slots = a.TOPK + (a.has_shared ? 1 : 0);
  a.tokcnt = reinterpret_cast<int*>(tokcnt.data_ptr());
  a.gmap = reinterpret_cast<t::Map*>(gmap.data_ptr());
  a.rep_tok = reinterpret_cast<int*>(rep_tok.data_ptr());
  a.rep_nvalid = reinterpret_cast<int*>(rep_nvalid.data_ptr());
  FUSED_TP_CHECK(size_t(tokcnt.numel()) >= size_t(W) * a.TCAP * (a.H / (t::kWarps * 16 * nb2)));
  FUSED_TP_CHECK(!a.part || size_t(part.numel()) >= size_t(W) * a.TCAP * a.part_slots * a.H);
  FUSED_TP_CHECK(a.H % (t::kWarps * 16 * nb2) == 0,
                 "hidden must be a multiple of the FC2 item rows");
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
  for (int w = 0; w < W; ++w) {
    char* b = reinterpret_cast<char*>(peer_ptrs[w]);
    a.peers.pool[w] = reinterpret_cast<uint8_t*>(b + offsets[kPool]);
    a.peers.list[w] = reinterpret_cast<unsigned long long*>(b + offsets[kList]);
    a.peers.sh_flag[w] = reinterpret_cast<unsigned long long*>(b + offsets[kShFlag]);
    a.peers.route[w] = reinterpret_cast<int*>(b + offsets[kRoute]);
    a.peers.ll_route[w] = reinterpret_cast<unsigned long long*>(b + offsets[kLlRoute]);
    a.peers.route_flag[w] = reinterpret_cast<int*>(b + offsets[kRouteFlag]);
    a.peers.rs[w] = reinterpret_cast<__nv_bfloat16*>(b + offsets[kRs]);
    a.peers.rs_flag[w] = reinterpret_cast<int*>(b + offsets[kRsFlag]);
    a.peers.ag[w] = reinterpret_cast<__nv_bfloat16*>(b + offsets[kAg]);
    a.peers.ag_flag[w] = reinterpret_cast<int*>(b + offsets[kAgFlag]);
    a.peers.ll_x[w] = reinterpret_cast<unsigned long long*>(b + offsets[kLlX]);
    a.peers.ll_rs[w] = reinterpret_cast<unsigned long long*>(b + offsets[kLlRs]);
  }
  a.T = int(num_tokens), a.W = W, a.rank = int(rank);
  a.swiglu_limit = float(swiglu_limit);
  a.ll_rs_max_t = int(ll_rs_max_t);
  const int dev = out.device().device_id;
  ffi::CUDADeviceGuard guard(out.device().device_id);
  cudaStream_t s = get_stream(DLDevice{kDLCUDA, static_cast<int>(dev)});
#define L_(W_, N_) launch<W_, N_>(a, dev, s, int(grid))
  TP_SWITCH(int(width), int(nb2), L_)
#undef L_
}

int64_t tp_ctr_ints() { return t::kCtrInts; }
int64_t tp_pool_row_bytes(int64_t H) { return int64_t(t::pool_row_bytes(int(H))); }
int64_t tp_inter_s_words(int64_t I) { return int64_t(t::inter_s_words(int(I))); }
int64_t tp_ll_route_stride(int64_t TCAP, int64_t TOPK) {
  return int64_t(t::ll_route_stride(int(TCAP), int(TOPK)));
}
int64_t tp_gmap_bytes() { return int64_t(sizeof(t::Map)); }
int64_t tp_max_experts() { return int64_t(t::kMaxE); }

TVM_FFI_DLL_EXPORT_TYPED_FUNC(forward, tp_moe_forward);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(grid, tp_grid);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(ctr_ints, tp_ctr_ints);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(pool_row_bytes, tp_pool_row_bytes);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(inter_s_words, tp_inter_s_words);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(ll_route_stride, tp_ll_route_stride);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(gmap_bytes, tp_gmap_bytes);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(max_experts, tp_max_experts);
