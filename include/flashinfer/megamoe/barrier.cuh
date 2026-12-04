#pragma once

#include <cutlass/arch/barrier.h>

#include <flashinfer/megamoe/detail/ptx.cuh>
#include <flashinfer/megamoe/layout.cuh>
#include <flashinfer/megamoe/sym_buffer.cuh>

namespace flashinfer::megamoe::comm {

CUTLASS_DEVICE void cluster_sync_with_relaxed_arrive() {
  // Perform cluster_sync with `barrier.cluster.arrive.relaxed`
  // This is slightly faster than `cute::cluster_sync` but has weaker memory ordering guarantee
  cute::cluster_arrive_relaxed();
  cute::cluster_wait();
}

template <uint32_t kNumSMs, uint32_t kGridSyncIndex = 0, typename sync_scope_t>
CUTLASS_DEVICE void grid_sync(const layout::Workspace& workspace, const uint32_t& sm_idx,
                              const uint32_t& thread_idx, const sync_scope_t& sync_scope) {
  // NOTES: the implementation idea is from `cooperative_groups::this_grid().sync()`
  static constexpr uint32_t kFinishSumTag = 0x80000000u;
  sync_scope();
  if (thread_idx == 0) {
    const auto count_ptr = workspace.get_grid_sync_count_ptr<kGridSyncIndex>();
    const auto old_value =
        ptx::atomic_add_rel(count_ptr, sm_idx == 0 ? (kFinishSumTag - (kNumSMs - 1)) : 1);
    uint32_t new_value;
    do {
      new_value = ptx::ld_acq(count_ptr);
    } while (((new_value ^ old_value) & kFinishSumTag) == 0);
  }
  sync_scope();
}

// Barrier over the ranks of this rank's node (`kNumLocalRanks` consecutive
// ranks, node-major): with ranks on several nodes only the NVLink-reachable
// peers take part; the cross-node readiness travels as inter-node signals.
template <uint32_t kNumRanks, uint32_t kNumSMs, uint32_t kNumThreads, uint32_t kGridSyncIndex,
          uint32_t kTag, uint32_t kNumLocalRanks = kNumRanks, typename sync_scope_t>
CUTLASS_DEVICE void nvlink_barrier(const layout::Workspace& workspace,
                                   const layout::SymBuffer<kNumRanks>& sym_buffer,
                                   const uint32_t& sm_idx, const uint32_t& thread_idx,
                                   const sync_scope_t& sync_scope, const bool& sync_prologue = true,
                                   const bool& sync_epilogue = true) {
  FI_MEGAMOE_STATIC_ASSERT(kNumLocalRanks <= kNumThreads, "Insufficient threads");
  FI_MEGAMOE_STATIC_ASSERT(kNumRanks % kNumLocalRanks == 0, "Ranks must split evenly across nodes");
  const uint32_t local_rank_base = sym_buffer.rank_idx / kNumLocalRanks * kNumLocalRanks;

  // Grid sync before NVLink signaling
  if (sync_prologue) grid_sync<kNumSMs, kGridSyncIndex>(workspace, sm_idx, thread_idx, sync_scope);

  // NVLink cross-rank barrier, only SM 0 participates
  if (sm_idx == 0) {
    auto* counter_ptr = workspace.get_nvl_barrier_counter_ptr();
    const auto status = (*counter_ptr) & 3;
    const auto signal_phase = status & 1, signal_sign = status >> 1;
    auto* signal_ptr = workspace.get_nvl_barrier_signal_ptr(signal_phase);

    // Send signals to remote ranks
    if (thread_idx < kNumLocalRanks)
      ptx::red_add_rel_sys(sym_buffer.map(signal_ptr, local_rank_base + thread_idx),
                           signal_sign ? -1 : 1);
    sync_scope();

    // Update status and wait arrival (with 30s timeout, at 2 GHz)
    constexpr int64_t kNumTimeoutCycles = 30ll * 2000000000ll;
    if (thread_idx == 0) {
      ptx::red_add(counter_ptr, 1);
      const int target = signal_sign ? 0 : static_cast<int>(kNumLocalRanks);
      const auto start_clock = clock64();
      while (ptx::ld_acq_sys(signal_ptr) != target) {
        if (clock64() - start_clock >= kNumTimeoutCycles) {
#if defined(FI_MEGAMOE_NVLINK_BARRIER_TRAP_ONLY_TIMEOUT)
          FI_MEGAMOE_TRAP_ONLY_DEVICE_ASSERT(false and "NVLink barrier timeout");
#else
          printf(
              "DeepGEMM NVLink barrier timeout (30s): rank=%d, counter=%d, signal=%d, target=%d, "
              "phase=%d, sign=%d, tag=%d\n",
              sym_buffer.rank_idx, *counter_ptr, ptx::ld_acq_sys(signal_ptr), target, signal_phase,
              signal_sign, kTag);
          FI_MEGAMOE_DEVICE_ASSERT(false and "NVLink barrier timeout");
#endif
        }
      }
    }
  }

  // Grid sync after NVLink completion
  if (sync_epilogue) grid_sync<kNumSMs, kGridSyncIndex>(workspace, sm_idx, thread_idx, sync_scope);
}

// Last-CTA TailSignal NVLink barrier (eliminates prologue/epilogue grid_syncs).
// Every CTA reads `epoch_ptr` before taking an arrival ticket; the last CTA
// resets `arrival_ptr`, advances `epoch_ptr`, and issues one warp-wide
// sys-scope release to every rank on this node. When `kWaitAllCTAs` is true
// (combine barrier), all CTAs wait directly on `signal_ptr` in parallel; when
// false (cleanup barrier), only the last CTA waits so other CTAs retire early.
// Returns true on warp 0 of the last CTA.
template <uint32_t kNumRanks, uint32_t kNumSMs, uint32_t kNumThreads, uint32_t kTag,
          uint32_t kNumLocalRanks = kNumRanks, bool kWaitAllCTAs = true, typename sync_scope_t>
CUTLASS_DEVICE bool nvlink_tail_barrier(uint32_t* arrival_ptr, uint32_t* epoch_ptr, int* signal_ptr,
                                        const layout::SymBuffer<kNumRanks>& sym_buffer,
                                        const uint32_t& thread_idx,
                                        const sync_scope_t& sync_scope) {
  FI_MEGAMOE_STATIC_ASSERT(kNumLocalRanks <= 32, "Local ranks must fit in one signalling warp");
  FI_MEGAMOE_STATIC_ASSERT(kNumLocalRanks <= kNumThreads, "Insufficient threads");
  FI_MEGAMOE_STATIC_ASSERT(kNumRanks % kNumLocalRanks == 0, "Ranks must split evenly across nodes");
  const uint32_t local_rank_base = sym_buffer.rank_idx / kNumLocalRanks * kNumLocalRanks;

  const uint32_t epoch = ptx::ld_volatile(epoch_ptr);
  sync_scope();

  bool is_last = false;
  if (thread_idx < 32u) {
    uint32_t arrived = 0u;
    if (thread_idx == 0u) arrived = ptx::atomic_add_acq_rel(arrival_ptr, 1u);
    arrived = __shfl_sync(0xffffffff, arrived, 0);
    is_last = (arrived == kNumSMs - 1u);
    if (is_last) {
      if (thread_idx == 0u) {
        *arrival_ptr = 0u;
        *epoch_ptr = epoch + 1u;
      }
      if (thread_idx < kNumLocalRanks) {
        ptx::red_add_rel_sys(sym_buffer.map(signal_ptr, local_rank_base + thread_idx), 1);
      }
    }
    __syncwarp();
  }

  const int target = static_cast<int>((epoch + 1u) * kNumLocalRanks);
  constexpr int64_t kNumTimeoutCycles = 30ll * 2000000000ll;
  if constexpr (kWaitAllCTAs) {
    if (thread_idx == 0u) {
      const auto start_clock = clock64();
      while (ptx::ld_volatile(signal_ptr) - target < 0) {
        if (clock64() - start_clock >= kNumTimeoutCycles) {
#if defined(FI_MEGAMOE_NVLINK_BARRIER_TRAP_ONLY_TIMEOUT)
          FI_MEGAMOE_TRAP_ONLY_DEVICE_ASSERT(false and "NVLink tail barrier timeout");
#else
          printf("NVLink tail barrier timeout (30s): rank=%d, signal=%d, target=%d, tag=%d\n",
                 sym_buffer.rank_idx, ptx::ld_volatile(signal_ptr), target, kTag);
          FI_MEGAMOE_DEVICE_ASSERT(false and "NVLink tail barrier timeout");
#endif
        }
      }
      while (ptx::ld_acq_sys(signal_ptr) - target < 0) {
      }
    }
    sync_scope();
  } else {
    if (thread_idx < 32u && is_last) {
      if (thread_idx == 0u) {
        const auto start_clock = clock64();
        while (ptx::ld_volatile(signal_ptr) - target < 0) {
          if (clock64() - start_clock >= kNumTimeoutCycles) {
#if defined(FI_MEGAMOE_NVLINK_BARRIER_TRAP_ONLY_TIMEOUT)
            FI_MEGAMOE_TRAP_ONLY_DEVICE_ASSERT(false and "NVLink tail barrier timeout");
#else
            printf("NVLink tail barrier timeout (30s): rank=%d, signal=%d, target=%d, tag=%d\n",
                   sym_buffer.rank_idx, ptx::ld_volatile(signal_ptr), target, kTag);
            FI_MEGAMOE_DEVICE_ASSERT(false and "NVLink tail barrier timeout");
#endif
          }
        }
        while (ptx::ld_acq_sys(signal_ptr) - target < 0) {
        }
      }
      __syncwarp();
    }
  }
  return is_last;
}

}  // namespace flashinfer::megamoe::comm
