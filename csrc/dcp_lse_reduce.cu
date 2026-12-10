#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <flashinfer/comm/dcp_lse_reduce.cuh>
#include <optional>
#include <string>
#include <torch/csrc/distributed/c10d/NCCLUtils.hpp>
#include <torch/csrc/distributed/c10d/symm_mem/NCCLSymmetricMemory.hpp>
#include <torch/csrc/distributed/c10d/symm_mem/SymmetricMemory.hpp>
#include <torch/csrc/distributed/c10d/symm_mem/nccl_dev_cap.hpp>
#include <torch/csrc/distributed/c10d/symm_mem/nccl_devcomm_manager.hpp>
#include <vector>

#include "tvm_ffi_utils.h"

namespace flashinfer::comm::dcp {

using c10d::symmetric_memory::NCCLDevCommManager;
using c10d::symmetric_memory::NCCLSymmetricMemory;

namespace {

constexpr int kRowDistributedMinEntries = 16;

void CheckNccl(ncclResult_t result, const char* operation) {
  TORCH_CHECK(result == ncclSuccess, operation, ": ", ncclGetErrorString(result));
}

template <typename Memory>
size_t WindowOffset(Memory* memory) {
  if constexpr (requires { memory->get_window_offset(); }) {
    return memory->get_window_offset();
  } else {
    // Older PyTorch windows start at the data buffer, without a signal-pad prefix.
    return memory->get_offset();
  }
}

#if defined(NCCL_HAS_SYMMEM_DEVICE_SUPPORT) && NCCL_VERSION_CODE >= NCCL_VERSION(2, 29, 0)
template <typename Manager>
ncclDevComm& DeviceCommunicator(Manager& manager, const std::string& group_name) {
  static constexpr char kDevcommKey[] = "flashinfer_decode_cp_a2a_lse_reduce";
  if constexpr (requires(ncclDevComm value) {
                  manager.get_devcomm(group_name, kDevcommKey);
                  manager.register_devcomm(group_name, value, kDevcommKey);
                }) {
    auto devcomm = manager.get_devcomm(group_name, kDevcommKey);
    if (!devcomm) {
      ncclDevCommRequirements reqs = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
      ncclDevComm value;
      CheckNccl(ncclDevCommCreate(manager.get_comm(group_name), &reqs, &value),
                "ncclDevCommCreate failed in decode_cp_a2a_lse_reduce");
      devcomm = manager.register_devcomm(group_name, value, kDevcommKey);
    }
    return devcomm->get();
  } else {
    TORCH_CHECK(false, "decode_cp_a2a_lse_reduce requires PyTorch's named NCCL communicator API");
  }
}
#endif

template <typename T, bool BaseE, bool RowDistributed>
void launch_fused_impl(const T* partial_o, const float* partial_lse, unsigned char* workspace,
                       ncclWindow_t window, size_t signal_window_offset,
                       size_t out_region_window_offset, size_t out_region_local_offset,
                       size_t slot_out_bytes, size_t lse_region_window_offset,
                       size_t lse_region_local_offset, size_t slot_lse_bytes, at::Tensor& output,
                       int rank, int cp_size, int num_tokens, int max_tokens, int local_heads,
                       int head_dim, const bool* mask, cudaStream_t stream) {
  const size_t smem = static_cast<size_t>(cp_size) * sizeof(float);
  int blocks_per_sm = 0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &blocks_per_sm, FusedKernel<T, BaseE, RowDistributed>, kFusedBlockSize, smem));
  const cudaDeviceProp* props = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(props->cooperativeLaunch, "decode_cp_a2a_lse_reduce requires cooperative launch");
  const int max_cooperative_blocks = blocks_per_sm * props->multiProcessorCount;
  TORCH_CHECK(max_cooperative_blocks > 0,
              "decode_cp_a2a_lse_reduce has no cooperative launch capacity");
  const int desired_blocks = std::max(num_tokens * local_heads, cp_size);
  const int grid_blocks = std::min(desired_blocks, max_cooperative_blocks);
  T* output_ptr = reinterpret_cast<T*>(output.data_ptr());
  void* args[] = {
      &partial_o,
      &partial_lse,
      &workspace,
      &window,
      &signal_window_offset,
      &out_region_window_offset,
      &out_region_local_offset,
      &slot_out_bytes,
      &lse_region_window_offset,
      &lse_region_local_offset,
      &slot_lse_bytes,
      &output_ptr,
      &rank,
      &cp_size,
      &num_tokens,
      &max_tokens,
      &local_heads,
      &head_dim,
      &mask,
  };
  C10_CUDA_CHECK(
      cudaLaunchCooperativeKernel(reinterpret_cast<void*>(FusedKernel<T, BaseE, RowDistributed>),
                                  dim3(grid_blocks), dim3(kFusedBlockSize), args, smem, stream));
}

template <typename T, bool BaseE>
void launch_fused(const T* partial_o, const float* partial_lse, unsigned char* workspace,
                  ncclWindow_t window, size_t signal_window_offset, size_t out_region_window_offset,
                  size_t out_region_local_offset, size_t slot_out_bytes,
                  size_t lse_region_window_offset, size_t lse_region_local_offset,
                  size_t slot_lse_bytes, at::Tensor& output, int rank, int cp_size, int num_tokens,
                  int max_tokens, int local_heads, int head_dim, const bool* mask,
                  cudaStream_t stream) {
  // Small decode batches keep all rows for one destination in its owning
  // block, avoiding an extra grid synchronization. Once there are enough
  // rows to occupy the cooperative grid, distribute (destination, row) pairs
  // across blocks so multiple blocks can serve the same destination.
  if (num_tokens * local_heads >= kRowDistributedMinEntries) {
    launch_fused_impl<T, BaseE, true>(
        partial_o, partial_lse, workspace, window, signal_window_offset, out_region_window_offset,
        out_region_local_offset, slot_out_bytes, lse_region_window_offset, lse_region_local_offset,
        slot_lse_bytes, output, rank, cp_size, num_tokens, max_tokens, local_heads, head_dim, mask,
        stream);
  } else {
    launch_fused_impl<T, BaseE, false>(
        partial_o, partial_lse, workspace, window, signal_window_offset, out_region_window_offset,
        out_region_local_offset, slot_out_bytes, lse_region_window_offset, lse_region_local_offset,
        slot_lse_bytes, output, rank, cp_size, num_tokens, max_tokens, local_heads, head_dim, mask,
        stream);
  }
}

}  // namespace

at::Tensor dcp_lse_reduce(const at::Tensor& partial_o, const at::Tensor& partial_lse,
                          const at::Tensor& workspace, int64_t cp_rank, int64_t cp_size,
                          bool is_lse_base_on_e, const std::string& group_name,
                          const std::optional<at::Tensor>& mask) {
// PyTorch 2.13 exposes device support without defining NCCL_HAS_DEVCOMM.
#if defined(NCCL_HAS_SYMMEM_DEVICE_SUPPORT) && NCCL_VERSION_CODE >= NCCL_VERSION(2, 29, 0)
  TORCH_CHECK(partial_o.is_cuda(), "partial_o must be a CUDA tensor");
  TORCH_CHECK(partial_lse.is_cuda(), "partial_lse must be a CUDA tensor");
  TORCH_CHECK(workspace.is_cuda(), "workspace must be a CUDA tensor");
  TORCH_CHECK(partial_o.is_contiguous(), "partial_o must be contiguous");
  TORCH_CHECK(partial_lse.is_contiguous(), "partial_lse must be contiguous");
  TORCH_CHECK(workspace.is_contiguous(), "workspace must be contiguous");
  TORCH_CHECK(partial_o.dim() >= 3,
              "partial_o must be at least 3-D [..., cp_size, heads, head_dim]");
  TORCH_CHECK(partial_lse.dim() == partial_o.dim() - 1,
              "partial_lse must have one fewer dimension than partial_o");
  TORCH_CHECK(partial_o.scalar_type() == at::kHalf || partial_o.scalar_type() == at::kBFloat16,
              "partial_o must be float16 or bfloat16");
  TORCH_CHECK(partial_lse.scalar_type() == at::kFloat, "partial_lse must be float32");
  TORCH_CHECK(workspace.scalar_type() == at::kByte, "workspace must be a uint8 tensor");
  TORCH_CHECK(
      partial_o.device() == partial_lse.device() && partial_o.device() == workspace.device(),
      "partial_o, partial_lse, and workspace must be on the same device");
  TORCH_CHECK(cp_size > 0 && cp_size <= kMaxRanks, "cp_size must be in [1, ", kMaxRanks, "]");
  TORCH_CHECK(cp_rank >= 0 && cp_rank < cp_size, "cp_rank must be in [0, cp_size)");
  TORCH_CHECK(partial_o.size(-3) == cp_size,
              "partial_o third-to-last dimension must equal cp_size");
  TORCH_CHECK(partial_lse.size(-2) == cp_size,
              "partial_lse second-to-last dimension must equal cp_size");
  for (int64_t i = 0; i < partial_lse.dim(); ++i) {
    TORCH_CHECK(partial_o.size(i) == partial_lse.size(i),
                "partial_o and partial_lse leading dimensions must match");
  }

  const int64_t head_dim_i64 = partial_o.size(-1);
  TORCH_CHECK(head_dim_i64 > 0 && head_dim_i64 <= INT_MAX,
              "head_dim must be positive and fit a kernel integer");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(partial_o.data_ptr()) % 16 == 0 &&
                  head_dim_i64 * partial_o.element_size() % 16 == 0,
              "partial_o rows must be 16-byte aligned");
  const int64_t local_heads_i64 = partial_o.size(-2);
  TORCH_CHECK(local_heads_i64 > 0 && local_heads_i64 <= INT_MAX / cp_size,
              "heads must be positive and fit kernel work indices");
  int64_t num_tokens_i64 = 1;
  for (int64_t i = 0; i < partial_o.dim() - 3; ++i) {
    TORCH_CHECK(partial_o.size(i) > 0 &&
                    num_tokens_i64 <= INT_MAX / cp_size / local_heads_i64 / partial_o.size(i),
                "input leading dimensions must be positive and fit kernel work indices");
    num_tokens_i64 *= partial_o.size(i);
  }
  const bool* mask_ptr = nullptr;
  if (mask.has_value()) {
    const auto& mask_tensor = *mask;
    TORCH_CHECK(partial_o.dim() == 4 && partial_lse.dim() == 3,
                "mask requires 4-D partial_o and 3-D partial_lse");
    TORCH_CHECK(mask_tensor.device() == partial_o.device() &&
                    mask_tensor.scalar_type() == at::kBool && mask_tensor.dim() == 1 &&
                    mask_tensor.size(0) == partial_o.size(0) && mask_tensor.is_contiguous(),
                "mask must be contiguous CUDA bool [batch] on the input device");
    mask_ptr = mask_tensor.data_ptr<bool>();
  }

  auto symm_mem = c10d::symmetric_memory::rendezvous(workspace, group_name);
  TORCH_CHECK(symm_mem != nullptr,
              "workspace must be allocated via torch symmetric memory and rendezvoused first");
  auto* nccl_hdl = dynamic_cast<NCCLSymmetricMemory*>(symm_mem.get());
  TORCH_CHECK(nccl_hdl != nullptr, "workspace requires the NCCL torch symmetric-memory backend");

  c10::cuda::CUDAGuard guard(partial_o.device());
  const auto stream = at::cuda::getCurrentCUDAStream();
  TORCH_CHECK(nccl_hdl->get_group_name() == group_name,
              "workspace was rendezvoused with a different process group");
  auto& manager = NCCLDevCommManager::get(partial_o.device());
  ncclDevComm& devcomm = DeviceCommunicator(manager, group_name);
  TORCH_CHECK(devcomm.nRanks == cp_size, "cp_size does not match the workspace group");
  TORCH_CHECK(devcomm.rank == cp_rank, "cp_rank does not match the workspace group");
  TORCH_CHECK(devcomm.lsaSize == cp_size,
              "decode_cp_a2a_lse_reduce requires one NCCL LSA/NVLink domain");

  ncclWindow_t window = nccl_hdl->get_window();
  TORCH_CHECK(window != nullptr, "NCCL symmetric-memory window is null");
  TORCH_CHECK(workspace.storage_offset() == 0,
              "workspace must be the base symmetric-memory tensor, not a view");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(workspace.data_ptr()) % 16 == 0,
              "workspace must be 16-byte aligned");
  const size_t payload_offset = PayloadOffset(cp_size);
  const size_t window_base_offset = WindowOffset(nccl_hdl);
  TORCH_CHECK((window_base_offset + payload_offset) % 16 == 0,
              "payload offset within the NCCL symmetric window must be 16-byte aligned");

  const size_t workspace_bytes = static_cast<size_t>(workspace.numel());
  const size_t bytes_per_token =
      kNumSlots * static_cast<size_t>(cp_size) * static_cast<size_t>(local_heads_i64) *
      (static_cast<size_t>(head_dim_i64) * partial_o.element_size() + sizeof(float));
  TORCH_CHECK(workspace_bytes >= payload_offset &&
                  (workspace_bytes - payload_offset) % bytes_per_token == 0,
              "workspace has an invalid size for this tensor geometry");
  const int64_t max_tokens_i64 =
      static_cast<int64_t>((workspace_bytes - payload_offset) / bytes_per_token);
  TORCH_CHECK(num_tokens_i64 <= max_tokens_i64, "input token count exceeds workspace capacity");

  TORCH_CHECK(num_tokens_i64 <= INT_MAX && local_heads_i64 <= INT_MAX && head_dim_i64 <= INT_MAX &&
                  max_tokens_i64 <= INT_MAX,
              "tensor geometry exceeds kernel integer limits");
  const int num_tokens = static_cast<int>(num_tokens_i64);
  const int local_heads = static_cast<int>(local_heads_i64);
  const int head_dim = static_cast<int>(head_dim_i64);
  const int max_tokens = static_cast<int>(max_tokens_i64);

  const size_t rows_per_slot = static_cast<size_t>(cp_size) * max_tokens * local_heads;
  const size_t slot_out_bytes = rows_per_slot * head_dim * partial_o.element_size();
  const size_t slot_lse_bytes = rows_per_slot * sizeof(float);
  const size_t signal_window_offset = window_base_offset + kMetadataBytes;
  const size_t out_region_window_offset = window_base_offset + payload_offset;
  const size_t lse_region_window_offset = out_region_window_offset + kNumSlots * slot_out_bytes;
  auto* workspace_ptr = static_cast<unsigned char*>(workspace.data_ptr());
  const size_t out_region_local_offset = payload_offset;
  const size_t lse_region_local_offset = out_region_local_offset + kNumSlots * slot_out_bytes;

  std::vector<int64_t> output_shape(partial_o.sizes().begin(), partial_o.sizes().end() - 3);
  output_shape.push_back(local_heads_i64);
  output_shape.push_back(head_dim_i64);
  at::Tensor output = at::empty(output_shape, partial_o.options());

  if (partial_o.scalar_type() == at::kHalf) {
    if (is_lse_base_on_e) {
      launch_fused<__half, true>(reinterpret_cast<const __half*>(partial_o.data_ptr()),
                                 partial_lse.data_ptr<float>(), workspace_ptr, window,
                                 signal_window_offset, out_region_window_offset,
                                 out_region_local_offset, slot_out_bytes, lse_region_window_offset,
                                 lse_region_local_offset, slot_lse_bytes, output, cp_rank, cp_size,
                                 num_tokens, max_tokens, local_heads, head_dim, mask_ptr, stream);
    } else {
      launch_fused<__half, false>(reinterpret_cast<const __half*>(partial_o.data_ptr()),
                                  partial_lse.data_ptr<float>(), workspace_ptr, window,
                                  signal_window_offset, out_region_window_offset,
                                  out_region_local_offset, slot_out_bytes, lse_region_window_offset,
                                  lse_region_local_offset, slot_lse_bytes, output, cp_rank, cp_size,
                                  num_tokens, max_tokens, local_heads, head_dim, mask_ptr, stream);
    }
  } else {
    if (is_lse_base_on_e) {
      launch_fused<__nv_bfloat16, true>(
          reinterpret_cast<const __nv_bfloat16*>(partial_o.data_ptr()),
          partial_lse.data_ptr<float>(), workspace_ptr, window, signal_window_offset,
          out_region_window_offset, out_region_local_offset, slot_out_bytes,
          lse_region_window_offset, lse_region_local_offset, slot_lse_bytes, output, cp_rank,
          cp_size, num_tokens, max_tokens, local_heads, head_dim, mask_ptr, stream);
    } else {
      launch_fused<__nv_bfloat16, false>(
          reinterpret_cast<const __nv_bfloat16*>(partial_o.data_ptr()),
          partial_lse.data_ptr<float>(), workspace_ptr, window, signal_window_offset,
          out_region_window_offset, out_region_local_offset, slot_out_bytes,
          lse_region_window_offset, lse_region_local_offset, slot_lse_bytes, output, cp_rank,
          cp_size, num_tokens, max_tokens, local_heads, head_dim, mask_ptr, stream);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
#else
  TORCH_CHECK(false,
              "decode_cp_a2a_lse_reduce requires NCCL >= 2.29 with device communicator support");
#endif
}

}  // namespace flashinfer::comm::dcp

TORCH_LIBRARY_FRAGMENT(flashinfer, m) {
  m.def(
      "decode_cp_a2a_lse_reduce(Tensor partial_o, Tensor partial_lse, Tensor(a!) workspace, "
      "int cp_rank, int cp_size, bool is_lse_base_on_e, str group_name, "
      "Tensor? mask=None) -> Tensor");
}

TORCH_LIBRARY_IMPL(flashinfer, CUDA, m) {
  m.impl("decode_cp_a2a_lse_reduce", TORCH_FN(flashinfer::comm::dcp::dcp_lse_reduce));
}

// Give FlashInfer's TVM-FFI JIT loader an exported symbol; loading this module
// also runs the TORCH_LIBRARY static initializers above.
namespace {
bool isDcpLseReduceLoaded() { return true; }
}  // namespace
TVM_FFI_DLL_EXPORT_TYPED_FUNC(dcp_lse_reduce_loaded, isDcpLseReduceLoaded);
