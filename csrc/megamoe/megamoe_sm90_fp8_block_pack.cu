// Pack canonical E4M3 block weights directly into the fused kernel's records.
#include "megamoe_sm90_common.cuh"

namespace {
constexpr uint32_t kTileWidth = 128;
constexpr uint32_t kTileValues = kTileWidth * kTileWidth;
constexpr uint32_t kRecordBytes = kTileValues + 128;
constexpr uint32_t kThreads = 256;

template <bool AlignedSource>
__global__ void pack_fp8_block(const uint8_t* weight, const float* scales, uint8_t* output,
                               uint32_t n, uint32_t k, uint32_t output_n_tiles,
                               uint32_t output_k_tiles, uint32_t k_scale_stride, bool interleave) {
  const uint32_t k_tile = blockIdx.x % output_k_tiles;
  const uint32_t expert_and_n = blockIdx.x / output_k_tiles;
  const uint32_t expert = expert_and_n / output_n_tiles;
  const uint32_t n_tile = expert_and_n % output_n_tiles;
  const bool has_tile = n_tile < n / kTileWidth && k_tile < k / kTileWidth;
  uint8_t* record = output + static_cast<uint64_t>(blockIdx.x) * kRecordBytes;

  constexpr uint32_t kChunksPerRow = kTileWidth / sizeof(uint4);
  for (uint32_t chunk = threadIdx.x; chunk < kTileValues / sizeof(uint4); chunk += kThreads) {
    uint4 payload{};
    if (has_tile) {
      const uint32_t row = chunk / kChunksPerRow;
      const uint32_t n_row = n_tile * kTileWidth + row;
      const uint32_t source_row =
          interleave ? (n_row / 16) * 8 + (n_row % 8) + ((n_row & 8u) ? n / 2 : 0) : n_row;
      const uint32_t source_chunk = (chunk % kChunksPerRow) ^ (row & 7u);
      const uint64_t matrix_row = static_cast<uint64_t>(expert) * n + source_row;
      const auto* source =
          weight + matrix_row * k + k_tile * kTileWidth + source_chunk * sizeof(uint4);
      if constexpr (AlignedSource) {
        payload = *reinterpret_cast<const uint4*>(source);
      } else {
        auto* bytes = reinterpret_cast<uint8_t*>(&payload);
#pragma unroll
        for (uint32_t b = 0; b < sizeof(uint4); ++b) bytes[b] = source[b];
      }
    }
    reinterpret_cast<uint4*>(record)[chunk] = payload;
  }

  if (threadIdx.x < 128 / sizeof(uint4)) {
    uint4 trailer{};
    if (threadIdx.x == 0) {
      float gate_scale = 1.0f;
      float up_scale = 1.0f;
      if (has_tile) {
        const uint32_t n_tiles = n / kTileWidth;
        const uint32_t gate_tile = interleave ? n_tile / 2 : n_tile;
        const uint64_t expert_scale = static_cast<uint64_t>(expert) * n_tiles * k_scale_stride;
        gate_scale = scales[expert_scale + gate_tile * k_scale_stride + k_tile];
        up_scale = interleave
                       ? scales[expert_scale + (gate_tile + n_tiles / 2) * k_scale_stride + k_tile]
                       : gate_scale;
      }
      trailer.x = __float_as_uint(gate_scale);
      trailer.y = __float_as_uint(up_scale);
    }
    reinterpret_cast<uint4*>(record + kTileValues)[threadIdx.x] = trailer;
  }
}
}  // namespace

void megamoe_sm90_pack_fp8_block(tvm::ffi::TensorView weight, tvm::ffi::TensorView scales,
                                 tvm::ffi::TensorView output, int64_t padded_hidden,
                                 bool interleave) {
  CHECK_CUDA(weight);
  CHECK_CUDA(scales);
  CHECK_CUDA(output);
  CHECK_CONTIGUOUS(weight);
  CHECK_CONTIGUOUS(scales);
  CHECK_CONTIGUOUS(output);
  const DLDataType u8{kDLUInt, 8, 1}, f32{kDLFloat, 32, 1};
  TVM_FFI_ICHECK_EQ(weight.dtype(), u8);
  TVM_FFI_ICHECK_EQ(scales.dtype(), f32);
  TVM_FFI_ICHECK_EQ(output.dtype(), u8);
  TVM_FFI_ICHECK_EQ(weight.ndim(), 3);
  TVM_FFI_ICHECK_EQ(scales.ndim(), 3);
  TVM_FFI_ICHECK_EQ(output.ndim(), 3);
  const int64_t experts = weight.size(0), n = weight.size(1), k = weight.size(2);
  TVM_FFI_ICHECK_GT(experts, 0);
  TVM_FFI_ICHECK_GT(n, 0);
  TVM_FFI_ICHECK_GT(k, 0);
  TVM_FFI_ICHECK_GE(padded_hidden, interleave ? k : n);
  TVM_FFI_ICHECK_LE(padded_hidden, 1ll << 24);
  TVM_FFI_ICHECK_LE(n, 1ll << 24);
  TVM_FFI_ICHECK_LE(k, 1ll << 24);
  TVM_FFI_ICHECK_EQ(n % kTileWidth, 0);
  TVM_FFI_ICHECK_EQ(k % kTileWidth, 0);
  TVM_FFI_ICHECK_EQ(padded_hidden % kTileWidth, 0);
  if (interleave) TVM_FFI_ICHECK_EQ(n % (2 * kTileWidth), 0);
  TVM_FFI_ICHECK_EQ(scales.size(0), experts);
  TVM_FFI_ICHECK_EQ(scales.size(1), n / kTileWidth);
  const int64_t k_tiles = k / kTileWidth;
  const int64_t scale_stride = scales.size(2);
  TVM_FFI_ICHECK(scale_stride == k_tiles || scale_stride == ((k_tiles + 3) & ~int64_t{3}));
  const int64_t out_n_tiles = (interleave ? n : padded_hidden) / kTileWidth;
  const int64_t out_k_tiles = (interleave ? padded_hidden : k) / kTileWidth;
  TVM_FFI_ICHECK_EQ(output.size(0), experts);
  TVM_FFI_ICHECK_EQ(output.size(1), out_n_tiles * out_k_tiles);
  TVM_FFI_ICHECK_EQ(output.size(2), kRecordBytes);
  TVM_FFI_ICHECK_EQ(weight.device().device_id, scales.device().device_id);
  TVM_FFI_ICHECK_EQ(weight.device().device_id, output.device().device_id);
  TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(output.data_ptr()) % sizeof(uint4), 0);
  TVM_FFI_ICHECK_LE(experts, 0x7fffffffLL / (out_n_tiles * out_k_tiles));
  const auto tiles = static_cast<uint32_t>(experts * out_n_tiles * out_k_tiles);

  const auto* src = static_cast<const uint8_t*>(weight.data_ptr());
  const auto* sf = static_cast<const float*>(scales.data_ptr());
  auto* dst = static_cast<uint8_t*>(output.data_ptr());
  const auto stream = get_stream(output.device());
  if (reinterpret_cast<uintptr_t>(src) % sizeof(uint4) == 0) {
    pack_fp8_block<true><<<tiles, kThreads, 0, stream>>>(src, sf, dst, n, k, out_n_tiles,
                                                         out_k_tiles, scale_stride, interleave);
  } else {
    pack_fp8_block<false><<<tiles, kThreads, 0, stream>>>(src, sf, dst, n, k, out_n_tiles,
                                                          out_k_tiles, scale_stride, interleave);
  }
  TVM_FFI_ICHECK_EQ(cudaGetLastError(), cudaSuccess);
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(megamoe_sm90_pack_fp8_block, megamoe_sm90_pack_fp8_block);
