// Node geometry and inter-node region handles shared by the dispatch and the
// combine of the MXFP4 fused kernel (included once at body level after the
// buffer set). With one node the values are unused.
const uint32_t my_node = sym_buffer.rank_idx / kNumLocalRanks;
constexpr uint32_t kNumExpertsPerNode = kNumExpertsPerRank * kNumLocalRanks;
const auto node_of_expert = [&](const uint32_t& expert_idx) {
  return expert_idx / kNumExpertsPerNode;
};
// Index of `node` among this rank's remote nodes, and back.
const auto remote_index_of_node = [&](const uint32_t& node) {
  return node < my_node ? node : node - 1;
};
const auto node_of_remote_index = [&](const uint32_t& j) { return j < my_node ? j : j + 1; };
const auto& remote = buffers.remote;
const uint32_t launch_epoch = kNumRemoteNodes > 0 ? ptx::ld_volatile(remote.launch_epoch()) : 0u;

// Byte offsets of the four input buffers inside the input block; the inbox
// repeats them.
const auto input_block_base = reinterpret_cast<int64_t>(input_token_buffer.get_base_ptr());
const int64_t sf_block_offset =
    reinterpret_cast<int64_t>(input_sf_buffer.get_base_ptr()) - input_block_base;
const int64_t idx_block_offset =
    reinterpret_cast<int64_t>(input_topk_idx_buffer.get_base_ptr()) - input_block_base;
const int64_t weights_block_offset =
    reinterpret_cast<int64_t>(input_topk_weights_buffer.get_base_ptr()) - input_block_base;
constexpr uint32_t kSFBytes = kHidden / 32;
constexpr uint32_t kIdxBytes = kNumTopk * sizeof(int64_t);
constexpr uint32_t kWeightBytes = kNumTopk * sizeof(float);

// Compact single-put inter-node payload for tiny decode batches (M <= 2) running
// inside a larger capacity buffer: eliminates both the second GIN put and the
// sparse `num_experts_per_node * capacity` header_list transfer (measured -2.4 us
// on V4.1 EP16 M=1; gated to <= 2 because per-expert proxy scan scales with M).
constexpr uint32_t kCompactPutMaxTokens = 2u;
const int64_t compact_sf_offset_raw =
    static_cast<int64_t>(math::align<uint64_t>(static_cast<uint64_t>(num_tokens) * kHidden, 16u));
const int64_t compact_idx_offset_raw = static_cast<int64_t>(math::align<uint64_t>(
    static_cast<uint64_t>(compact_sf_offset_raw) + static_cast<uint64_t>(num_tokens) * kSFBytes,
    16u));
const int64_t compact_weights_offset_raw = static_cast<int64_t>(math::align<uint64_t>(
    static_cast<uint64_t>(compact_idx_offset_raw) + static_cast<uint64_t>(num_tokens) * kIdxBytes,
    16u));
const int64_t compact_ctrl_offset_raw =
    static_cast<int64_t>(math::align<uint64_t>(static_cast<uint64_t>(compact_weights_offset_raw) +
                                                   static_cast<uint64_t>(num_tokens) * kWeightBytes,
                                               16u));
const uint64_t compact_remote_put_bytes =
    math::align<uint64_t>(static_cast<uint64_t>(compact_ctrl_offset_raw) + 16u, 16u);
const bool use_compact_remote_put =
    (kNumRemoteNodes > 0) && (num_tokens <= kCompactPutMaxTokens) &&
    (kNumMaxTokensPerRank > kCompactPutMaxTokens) &&
    (compact_remote_put_bytes <= static_cast<uint64_t>(sf_block_offset));
const int64_t remote_sf_offset = use_compact_remote_put ? compact_sf_offset_raw : sf_block_offset;
const int64_t remote_idx_offset =
    use_compact_remote_put ? compact_idx_offset_raw : idx_block_offset;
const int64_t remote_weights_offset =
    use_compact_remote_put ? compact_weights_offset_raw : weights_block_offset;
const int64_t remote_ctrl_offset = compact_ctrl_offset_raw;
