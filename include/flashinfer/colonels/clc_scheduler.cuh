#pragma once

#include <cstdint>

#include "fused_moe_helpers.cuh"

template <int STAGES>
struct clc_smem {
  alignas(16) int4 response[STAGES];
  alignas(8) uint64_t full[STAGES];
  alignas(8) uint64_t empty[STAGES];
  alignas(8) uint64_t req[STAGES];
};

template <int STAGES, int CLUSTERS, int READERS>
struct clc_cursor {
  int stage = 0;
  int phase = 0;

  __device__ __forceinline__ static void init(clc_smem<STAGES>& smem, int cta_rank) {
    for (int i = 0; i < STAGES; ++i) {
      init_barrier(smem.full + i, 1, 0);
      expect_bytes(smem.full + i, sizeof(int4));
      if (cta_rank == 0) {
        init_barrier(smem.empty + i, READERS, 0);
        init_barrier(smem.req + i, 1, 0);
      }
    }
  }

  __device__ __forceinline__ void request(clc_smem<STAGES>& smem, int cta_rank) const {
    if (cta_rank == 0) {
      arrive(smem.req + stage);
    }
  }

  __device__ __forceinline__ bool next(clc_smem<STAGES>& smem, uint32_t total_work,
                                       uint32_t& work_idx) {
    uint32_t is_valid;
    wait<CLUSTERS>(smem.full + stage, phase);
    clc_query_response(smem.response + stage, is_valid, work_idx);
    work_idx /= CLUSTERS;
    arrive<CLUSTERS, 0>(smem.empty + stage);
    if (++stage == STAGES) {
      stage = 0;
      phase ^= 1;
    }
    return is_valid && work_idx < total_work;
  }

  __device__ __forceinline__ void run_scheduler(clc_smem<STAGES>& smem, uint32_t total_work,
                                                int cta_rank) {
    bool first_pass = true;
    uint32_t is_valid = 0;
    uint32_t work_idx = 0;
    while (true) {
      if (cta_rank == 0) {
        if (!first_pass) {
          wait<CLUSTERS>(smem.empty + stage, phase ^ 1);
        }
        wait<CLUSTERS>(smem.req + stage, phase);
        clc_try_cancel(smem.response + stage, smem.full + stage);
      }
      wait<CLUSTERS>(smem.full + stage, phase);
      clc_query_response(smem.response + stage, is_valid, work_idx);
      work_idx /= CLUSTERS;
      if (!is_valid || work_idx >= total_work) break;
      expect_bytes(smem.full + stage, sizeof(int4));
      arrive<CLUSTERS, 0>(smem.empty + stage);
      if (++stage == STAGES) {
        stage = 0;
        phase ^= 1;
        first_pass = false;
      }
    }
    // A cancelled padding block ends worker processing; a failed cancellation
    // ends CLC entirely, since retrying after observing failure is undefined.
    if (is_valid) {
      arrive<CLUSTERS, 0>(smem.empty + stage);
      if (cta_rank == 0) {
        // Every reader must release the terminal response before reuse.
        wait<CLUSTERS>(smem.empty + stage, phase);
        do {
          // Reuse this one slot locally; peer schedulers have stopped.
          phase ^= 1;
          expect_bytes(smem.full + stage, sizeof(int4));
          clc_try_cancel<false>(smem.response + stage, smem.full + stage);
          wait<CLUSTERS>(smem.full + stage, phase);
          clc_query_response(smem.response + stage, is_valid, work_idx);
        } while (is_valid);
      }
    }
  }
};
