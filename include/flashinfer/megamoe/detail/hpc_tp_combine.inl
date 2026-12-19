// Each output entry represents a TP lane's partial on this source token before
// the model's latent-up and shared expert merge. The remote DP partner returned
// an independent BF16 subtotal for every TP lane.
constexpr uint32_t kWordsPerRow = kHidden * sizeof(nv_bfloat16) / sizeof(uint4);
auto* result = static_cast<uint4*>(y);
for (uint32_t job = sm_idx * kNumEpilogueWarps + epilogue_warp_idx;
     job < num_tokens * kNumLocalRanks; job += kNumSMs * kNumEpilogueWarps) {
  const uint32_t token = job / kNumLocalRanks;
  const uint32_t column = job % kNumLocalRanks;
  const uint64_t route = static_cast<uint64_t>(token) * kNumTopk + lane_idx;
  const int64_t expert =
      lane_idx < kNumTopk ? input_topk_idx_buffer.get_base_ptr<int64_t>()[route] : -1;
  const bool owns_slot = expert >= 0 && static_cast<uint32_t>(expert) / kNumExpertsPerRank ==
                                            my_node * kNumLocalRanks + column;
  const uint32_t mask = __ballot_sync(0xffffffffu, owns_slot);
  const float weight = owns_slot ? input_topk_weights_buffer.get_base_ptr<float>()[route] : 0.0f;
  auto* row = result + (static_cast<uint64_t>(column) * num_tokens + token) * kWordsPerRow;
  for (uint32_t c = lane_idx; c < kWordsPerRow; c += 32) {
    row[c] = hpc_tp_subtotal(mask, weight, [&](uint32_t slot) {
      return combine_token_buffer.get_rank_buffer(slot)
          .get_data_buffer(token)
          .get_base_ptr<uint4>()[c];
    });
  }
}
// Only a warp that reads a remote result needs to acquire the GIN signal.
// This CTA retains each output word's ownership for both local and DP phases.
bool needs_return = false;
for (uint32_t job = sm_idx * kNumEpilogueWarps + epilogue_warp_idx;
     job < num_tokens * kNumLocalRanks; job += kNumSMs * kNumEpilogueWarps) {
  needs_return |= remote.packed_slot_map(0)[job / kNumLocalRanks] >= 0;
}
if (needs_return) {
  if (cute::elect_one_sync()) {
    comm::RemoteIO<kNumRemoteNodes> io(remote_links);
    io.wait(0, remote.return_flag(0), launch_epoch + 1);
  }
  __syncwarp();
  for (uint32_t job = sm_idx * kNumEpilogueWarps + epilogue_warp_idx;
       job < num_tokens * kNumLocalRanks; job += kNumSMs * kNumEpilogueWarps) {
    const uint32_t token = job / kNumLocalRanks;
    const uint32_t column = job % kNumLocalRanks;
    const int32_t slot = remote.packed_slot_map(0)[token];
    if (slot < 0) continue;
    auto* row = result + (static_cast<uint64_t>(column) * num_tokens + token) * kWordsPerRow;
    const auto* paired = static_cast<const uint4*>(remote.return_inbox(0)) +
                         (static_cast<uint64_t>(slot) * kNumLocalRanks + column) * kWordsPerRow;
    for (uint32_t c = lane_idx; c < kWordsPerRow; c += 32) row[c] = hpc_tp_add(row[c], paired[c]);
  }
}
