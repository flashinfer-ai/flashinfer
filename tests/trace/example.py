"""
fi_trace example: generate flashinfer-bench definition JSON files via auto-dump.

Run:
    python tests/trace/example.py

When FLASHINFER_TRACE_DUMP=1 (set below), every @flashinfer_api(trace=...) decorated
function automatically writes a trace JSON on its first call for each unique input
shape.  Subsequent calls with the same shape are deduplicated (no re-write).

The output directory is controlled by FLASHINFER_TRACE_DUMP_DIR.

Requires a CUDA-capable GPU.

Results:
- single_prefill_h32_kv8_d128.json
- single_prefill_hnd_h32_kv8_d128.json
- single_prefill_custom_mask_asym_h32_kv8_d128_dv64.json
- single_prefill_custom_mask_h32_kv8_d128.json
- single_prefill_custom_mask_hnd_h32_kv8_d128.json
- ulysses_exchange_chunks_ws1_c256.json
- ulysses_lowp_k_sum_v_amax_h8_d64.json
- ulysses_lowp_q_grouped_amax_h8_d64_p8.json
- ulysses_lowp_k_grouped_amax_h8_d64_p8.json
- ulysses_lowp_quant_qkv_pack_h8_d64_p8.json
- ulysses_lowp_unpack_for_sage_h1_d64_p8.json
- ulysses_lowp_k_sum_v_amax_h8_d128.json
- ulysses_lowp_q_grouped_amax_h8_d128_p8.json
- ulysses_lowp_k_grouped_amax_h8_d128_p8.json
- ulysses_lowp_quant_qkv_pack_h8_d128_p8.json
- ulysses_lowp_unpack_for_sage_h1_d128_p8.json
- ulysses_scatter_qkv_sage2_sm90_h8_d64_p8_u513.json
- ulysses_scatter_qkv_sage2_sm90_h8_d128_p8_u513.json
- ulysses_scatter_qkv_sage2_sm89_sm120_h8_d64_p8_u513.json
- ulysses_scatter_qkv_sage2_sm89_sm120_h8_d128_p8_u513.json
- We would get these example json files under fi_trace_out directory:
qsa_forward_h12_kv1_d256.json
qsa_indexed_forward_h12_kv1_d256.json
qsa_sparse_paged_attention_nvfp4_h12_kv1_d256_ps16.json
deco_attention_h16_d128.json
alphamoe_fused_router_e512_k8_bm16_shared0.json
alphamoe_nvfp4_aligned_moe_topk2_e4_h256_n256_bm8.json
bmm_mxfp8_N128_K128.json
cute_dsl_fused_moe_bf16_h2048_e128_topk8.json
cute_dsl_fused_moe_topk2_e3_h768.json
decode_cp_a2a_lse_reduce_tokens_d512.json
dsv41_fp4_quantize_pack_sparse_mla_cache_3d_hnd_ps8.json
dsv41_fp4_quantize_pack_sparse_mla_cache_3d_nhd_ps8.json
dsv41_fp4_quantize_append_sparse_mla_cache_2d_hnd_ps8.json
dsv41_fp4_quantize_append_sparse_mla_cache_2d_nhd_ps8.json
dsv41_fp8_quantize_pack_sparse_mla_cache_3d_hnd_ps8.json
dsv41_fp8_quantize_pack_sparse_mla_cache_3d_nhd_ps8.json
dsv41_fp8_quantize_append_sparse_mla_cache_2d_hnd_ps8.json
dsv41_fp8_quantize_append_sparse_mla_cache_2d_nhd_ps8.json
fused_add_rmsnorm_h5120.json
gated_residual_rmsnorm_h8192.json
gated_residual_next_rmsnorm_h8192.json
gated_residual_next_rmsnorm_scalar_alpha_h8192.json
fused_add_rmsnorm_quant_h7168.json
fmha_v2_prefill_deepseek_h96_d128.json
fmha_v2_prefill_deepseek_h20_d256.json
fmha_v2_prefill_sm120_h4_d128.json
fmha_v2_prefill_sm120_h96_d128.json
fmha_v2_prefill_sm120_h20_d256.json
gdn_decode_qk4_v8_d128.json
gdn_decode_paged_qk4_v8_d128.json
gdn_fused_decode_h5120_v48_d128.json
gdn_mtp_qk4_v8_d128.json
gdn_replayssm_commit_k2_v8_d128.json
gdn_prefill_qk4_v8_d128.json
gdn_prefill_gates_q4_k4_v8_d128.json
gdn_prefill_paged_q4_k4_v8_d128_ps64.json
gdn2_prefill_qk4_v8_d128.json
gdp_prefill_n2_qk4_v8_d128.json
gdp_conv_replay_banked_f16_t4_h8_rc8_s12.json
gdp_conv_replay_canonical_f16_t4_h8_rc8_r16.json
gdp_gated_rmsnorm_h8.json
gdp_gated_rmsnorm_2d_h8.json
sdsa_gather_key_sample_page_size64_dim128.json
sdsa_group_union_masks_top_k2048.json
sdsa_gather_nvfp4_kv_cache_by_position_heads1_ps64_pd128_sd16_k512_one1_cd512_sides2.json
sdsa_compact_nvfp4_kv_cache_heads1_ps64_pd128_sd16_k512_one1_cd512_sides2.json
recurrent_kda_q8_v16_d128.json
packed_kda_decode_h12_d128.json
fused_kda_decode_h12_d128.json
packed_fused_kda_decode_t3_h12_d128.json
gemm_bf16_N256_K7168.json
gemm_bf16_N4096_K4096.json
gemm_tf32_N256_K8192.json
gemm_fp4_N2048_K7168_block_size16.json
mm_fp4_gelu_quantize_N4352_kp576.json
gemm_fp8_N1536_K7168.json
mm_bf16_fp8_N4096_K4096.json
mm_fp16_fp8_N4096_K4096.json
gemm_fp8_nt_groupwise_n1536_k7168.json
group_gemm_fp8_nt_groupwise_contiguous_g2_n128_k128.json
gemm_mxfp8_N4096_K4096.json
gemm_nvfp4_svdquant_N3072_K_packed1536_rank32.json
gemma_fused_add_rmsnorm_h4608.json
gemma_rmsnorm_h4608.json
gelu_and_mul_h16384.json
gelu_tanh_and_mul_h16384.json
fp8_paged_mqa_logits_nn2_H64_D128_bs64.json
fp4_paged_mqa_logits_nn2_H64_Dp64_bs64.json
fp8_token_head_quantize_append_paged_kv_cache_with_slot_mapping_kv2_d128_sl144_ps4.json
fp8_token_head_quantize_append_paged_kv_cache_with_slot_mapping_hnd_kv2_d128_sl144_ps4.json
fp8_token_head_quantize_append_paged_kv_cache_with_slot_mapping_e5m2_kv2_d128_sl144_ps4.json
fp8_token_head_quantize_append_paged_kv_cache_with_slot_mapping_hnd_e5m2_kv2_d128_sl144_ps4.json
gqa_paged_decode_h32_kv8_d128_ps16.json
gqa_paged_decode_h32_kv8_d128_ps64.json
gqa_paged_prefill_h32_kv8_d128_ps16.json
gqa_ragged_h32_kv8_d128.json
sdsa_indexer_scores_page_size64_dim128.json
sdsa_indexer_scores_page_size64_dim64.json
sdsa_indexer_threshold_select_page_size64_dim128_counters2_pair2.json
layernorm_h768.json
layernorm_quant_h768.json
linear_nvfp4_svdquant_N3072_K3072_K_packed1536_rank32.json
merge_state_h32_d128.json
merge_state_in_place_h32_d128.json
merge_states_h32_d128.json
minimax_h3_mxfp8_pre_attention_p8_hdst7_d128.json
minimax_h3_nvfp4_pre_attention_p8_hdst7_d128.json
minimax_h3_qkv_quantize_pack_p8_hdst7_d128_pk64.json
mla_paged_decode_h16_ckv512_kpe64_ps1.json
mla_paged_decode_h16_ckv512_kpe64_ps64.json
mla_swa_decode_sq1_h64_d1088_dv1024_ps64.json
attention_ts_decode_tuple_multi_q_sq4_h32_kv4_d128_ps32.json
prims_ts_context_fixed_bf16_q_fp8_kv_bfloat16_causal_h4_kv2_d128_wl-1.json
prims_ts_context_nhd_fp8_q_nvfp4_kv_bfloat16_causal_h4_kv2_d128_wl-1_ps32.json
prims_ts_decode_wrapper_tuple_multi_q_causal_sq4_maxq4_maxk2048_wl-1_pf0_um0_h32_kv4_d128_ps32.json
prims_ts_decode_wrapper_tuple_multi_q_causal_sq4_maxq4_maxk2048_wl-1_pf0_um0_h32_kv4_d128_ps32_scales_ft.json
prims_ts_decode_wrapper_tuple_multi_q_causal_plan_seq_lens_sq4_maxq4_maxk2048_wl-1_pf1_um1_h32_kv4_d128_ps32.json
attention_ts_decode_tuple_encoded_page4_multi_q_sq4_h32_kv4_d128_sps4_ps32.json
prims_ts_decode_wrapper_tuple_encoded_page4_multi_q_causal_sq4_maxq4_maxk2048_wl-1_pf0_um0_h32_kv4_d128_sps4_ps32.json
prims_ts_decode_wrapper_tuple_encoded_page4_multi_q_causal_plan_seq_lens_sq4_maxq4_maxk2048_wl-1_pf1_um1_h32_kv4_d128_sps4_ps32.json
prims_ts_decode_mla_one_shot_h128_d_qk576_ckv512_kpe64_ps32_sq4.json
prims_ts_decode_mla_one_shot_h128_d_qk576_ckv512_kpe64_ps32_sq4_scales_tf.json
prims_ts_decode_mla_one_shot_cp8_i128_h128_d_qk576_ckv512_kpe64_ps32_sq4.json
prims_ts_decode_mla_wrapper_causal_maxq4_maxk2048_h128_d_qk576_ckv512_kpe64_ps32_sq4.json
prims_ts_q_token_kv_block_sparse_packed_shared_bf16_q_bf16_kv_h32_kv4_d128_ps32_topk16.json
prims_ts_q_token_kv_block_sparse_wrapper_packed_shared_bf16_q_bf16_kv_h32_kv4_d128_ps32_topk16_kb4_maxk2048_g4.json
mm_bf16_fp4_cudnn_N2048_K7168_block_size16.json
mm_bf16_fp4_cute_dsl_N2048_K7168_block_size16.json
mm_bf16_fp4_cute_dsl_native_sf1d_N256_K1024_K_packed512_block_size16_SF_dim_016384.json
gemv_bf16_fp4_gather_r215552_k2048_K_packed1024_K_sf128_n248320.json
mono_moe_topk8_h2048_i512.json
multi_head_latent_moe_sm90_h8_e32_d256_k4_i128.json
multi_head_latent_moe_sm120_d512_h2_e8_d512_k4_i2048.json
moe_fp4_block_scale_default_routing_topk8_e32_h7168_i2048.json
moe_fp4_block_scale_ds_routing_topk8_e32_h7168_i2048_ng8_kg4.json
moe_fp4_block_scale_ds_shared_experts_s1_e33_topk8_h256_i128_act3_ng8_kg4.json
moe_fp4_block_scale_llama4_routing_topk1_e32_h7168_i2048.json
moe_fp4_block_scale_renormalize_naive_routing_topk8_e32_h7168_i2048.json
moe_fp4_block_scale_renormalize_routing_topk2_e8_h1024_i512_act3.json
moe_fp4_block_scale_renormalize_routing_topk8_e32_h7168_i2048.json
moe_fp4_block_scale_topk_routing_topk8_e32_h7168_i2048.json
moe_fp8_block_scale_default_routing_topk8_e32_h7168_i2048.json
moe_fp8_block_scale_ds_routing_topk8_ng8_kg4_e32_h7168_i2048.json
moe_fp8_block_scale_ds_shared_experts_s1_e33_topk8_ng8_kg4_h7168_i2048.json
moe_fp8_block_scale_llama4_routing_topk1_e32_h7168_i2048.json
moe_fp8_block_scale_renormalize_naive_routing_topk8_e32_h7168_i2048.json
moe_fp8_block_scale_renormalize_routing_topk2_e8_h1024_i512.json
moe_fp8_block_scale_renormalize_routing_topk8_e32_h7168_i2048.json
moe_fp8_block_scale_topk_routing_topk8_e32_h7168_i2048.json
msa_proxy_score_fp4_h4_kv1.json
msa_proxy_score_h4_kv1_d128.json
msa_sparse_attention_h64_kv4_d128_topk16.json
msa_sparse_decode_attention_h64_kv4_d128_topk16.json
msa_topk_select_h4_topk16.json
mxfp8_grouped_quantize_k4096.json
nvfp4_kv_dequantize_paged_h2_dk64_dv128_ps4.json
nvfp4_kv_dequantize_paged_hnd_h2_dk64_dv128_ps4.json
pcie_ipc_all_gather_tp4_h6144.json
pcie_ipc_reduce_scatter_tp4_h6144.json
prims_ts_block_sparse_h8_kv8_d128_qb64_kb64.json
prims_ts_block_sparse_dense_h8_kv8_d128_qb64_kb64.json
prims_ts_block_sparse_dense_h8_kv8_d128_qb64_kb64_scales_tt.json
prims_ts_block_sparse_wrapper_h8_kv8_d128.json
prims_ts_block_sparse_wrapper_dense_h8_kv8_d128.json
prims_ts_paged_block_sparse_combined_h8_kv8_d128_qb64_kb64_ps64.json
prims_ts_paged_block_sparse_tuple_h8_kv8_d128_qb64_kb64_ps64.json
prims_ts_paged_block_sparse_wrapper_combined_h8_kv8_d128_ps64.json
prims_ts_paged_block_sparse_wrapper_tuple_h8_kv8_d128_ps64.json
prims_ts_bf16_moe_partitioned_topk2_e8_h1024_i512_p2.json
prims_ts_fp4_block_scale_moe_partitioned_topk2_e8_h1024_i512_p2.json
prims_ts_fp8_block_scale_moe_partitioned_topk2_e8_h1024_i512_p2.json
prims_ts_fp8_per_tensor_scale_moe_partitioned_topk2_e8_h1024_i512_p2.json
quantize_nvfp4_smooth_N3072.json
sdsa_quantize_write_index_qk_nvfp4_dim128_page_size64_packed_dim64_scales8.json
rmsnorm_h4096.json
rmsnorm_h7168.json
rmsnorm_sigmoid_gate_nh32_h64.json
rmsnorm_quant_h7168.json
silu_and_mul_h16384.json
silu_and_mul_mxfp8_experts_quantize_k8192.json
silu_and_mul_nvfp4_quantize_k16384.json
softcap_sampling_from_logits_v262144.json
sdsa_thresholds_from_sample_counters2.json
sdsa_token_sparse_kv_indices_top_k2048_lists2.json
sdsa_top_k_from_candidates_pair2_range2.json
top_k_sampling_v128256.json
top_k_top_p_sampling_v128256.json
top_k_top_p_sampling_v151936.json
top_k_varlen_n4096_k512.json
top_k_varlen_n8192_k1024.json
top_p_sampling_v128256.json
top_p_sampling_v151936.json
trtllm_batch_decode_mla_sparse_h64_d_qk576_ckv512_kpe64_nope192_ps32_topk2048.json
trtllm_bf16_moe_topk2_e8_h1024_i512.json
trtllm_bf16_routed_moe_topk2_e8_h1024.json
trtllm_fp4_block_scale_routed_moe_topk2_e8_h1024_act3.json
trtllm_fp4_block_scale_routed_moe_topk2_e8_h1024_act3_r4o61.json
trtllm_fp8_block_scale_routed_moe_topk2_e8_h1024.json
trtllm_fp8_per_tensor_scale_moe_topk2_e8_h1024_i512.json
trtllm_fp8_per_tensor_scale_routed_moe_topk8_e32_h7168.json
trtllm_gen_routing_e256_k8_t8.json
moe_layer_cudnn_frost_bf16.json
moe_layer_cudnn_frost_mxfp8.json
moe_layer_cudnn_frost_nvfp4.json
moe_layer_cudnn_frost_mxfp8_mxfp4.json
ulysses_exchange_chunks_ws1_c128.json
ulysses_gather_heads_ws1_d128.json
ulysses_scatter_heads_ws1_d128.json

Note: top_p_sampling files appear for vocab_size=151936 because
top_k_top_p_sampling calls top_p_sampling internally.
FP4 MoE files are only generated on Blackwell (SM100+) GPUs with fp4_quantize available.
GDN prefill files require SM90+ (Hopper) GPU.
MSA (msa_*) files require SM120/SM121 (consumer Blackwell) GPUs.
dsv41_fp4_quantize_*_sparse_mla_cache_*.json and dsv41_fp8_quantize_*_sparse_mla_cache_*.json
are only generated on SM120/SM121 GPUs.
trtllm_batch_decode_block_sparse_h16_kv2_d128_ps16.json requires SM100/SM103 GPUs.
trtllm_batch_decode_token_sparse_h16_kv1_d256_ps1_topk512.json requires SM100/SM103 GPUs.
trtllm_gen_routing_e256_k8_t8.json requires SM100/SM103/SM120/SM121 GPUs.
qsa_sparse_paged_attention_nvfp4_h12_kv1_d256_ps16.json requires SM80 through SM90 or SM12x GPUs.
deco_attention_h16_d128.json requires SM100/SM103/SM107/SM120 GPUs.
top_k_varlen_n4096_k512.json (windowed prefill mode, gvr_2) requires SM100/SM103/SM107 GPUs.
softcap_sampling_from_logits_v262144.json requires SM90/SM100/SM103 GPUs.
"""

import contextlib
import importlib.util
import json
import os
from pathlib import Path


def main() -> None:
    # Must be set before any flashinfer import: template.py reads these at module load time.
    os.environ.setdefault(
        "FLASHINFER_TRACE_DUMP_DIR",
        str(Path(__file__).parent / "fi_trace_out"),
    )
    os.environ.setdefault("FLASHINFER_TRACE_DUMP", "1")

    SAVE_DIR = Path(os.environ["FLASHINFER_TRACE_DUMP_DIR"])

    import torch
    import torch.distributed as dist

    import flashinfer
    import flashinfer.activation
    import flashinfer.cascade
    import flashinfer.comm
    import flashinfer.fused_moe
    import flashinfer.gdn_decode
    import flashinfer.gemm
    import flashinfer.kda_decode
    import flashinfer.norm
    import flashinfer.sampling
    from flashinfer.attention.prims_ts.variants.block_sparse import (
        BlockSparsePagedTSWrapper,
        BlockSparseTSWrapper,
        block_sparse_attention,
        block_sparse_attention_with_paged_kv_cache,
    )
    from flashinfer.cake_minimax_h3 import (
        MiniMaxH3Mxfp8PreAttention,
        MiniMaxH3Nvfp4PreAttention,
        MiniMaxH3QkvQuantizePack,
    )
    from flashinfer.comm import (
        PcieIpcAllGatherWorkspace,
        PcieIpcReduceScatterWorkspace,
        decode_cp_a2a_lse_reduce,
    )
    from flashinfer.decode import BatchDecodeWithPagedKVCacheWrapper
    from flashinfer.fi_trace import fi_trace
    from flashinfer.green_ctx import split_device_green_ctx_by_sm_count
    from flashinfer.jit.cpp_ext import is_cuda_version_at_least
    from flashinfer.mla import BatchMLAPagedAttentionWrapper
    from flashinfer.prefill import (
        BatchPrefillWithPagedKVCacheWrapper,
        BatchPrefillWithRaggedKVCacheWrapper,
        fmha_v2_prefill_deepseek,
        fmha_v2_prefill_sm120,
    )
    from flashinfer.prims_ts.moe import MoePartitionResources
    from flashinfer.utils import is_sm100a_supported
    from tests.trace.example_moe_layer import generate as generate_moe_layer_traces
    from tests.utils_fp8 import to_float8

    # Public MoELayer pack schemas, including all four Frost quantization formats.
    generate_moe_layer_traces(SAVE_DIR)

    device = "cuda"

    # Metadata-only SM90 MLA+SWA example, also usable without SM90 hardware.
    from flashinfer.mla import (
        batch_decode_with_kv_cache_mla_swa,
        get_mla_swa_workspace_size_bytes,
    )

    batch_decode_with_kv_cache_mla_swa.fi_trace(
        save_dir=SAVE_DIR,
        query=torch.empty((1, 1, 64, 1088), device="meta", dtype=torch.bfloat16),
        kv_cache=torch.empty((9, 64, 1088), device="meta", dtype=torch.bfloat16),
        workspace_buffer=torch.empty(
            get_mla_swa_workspace_size_bytes(1, 1), device="meta", dtype=torch.uint8
        ),
        block_tables=torch.empty((1, 9), device="meta", dtype=torch.int32),
        seq_lens=torch.empty((1,), device="meta", dtype=torch.int32),
        window_left=512,
        sm_scale=0.0625,
    )
    WORKSPACE = 128 * 1024 * 1024  # 128 MB

    # DCP schema tracing needs tensor metadata, not a collective workspace.
    fi_trace(
        decode_cp_a2a_lse_reduce,
        partial_o=torch.empty((4, 8, 2, 512), dtype=torch.bfloat16, device="meta"),
        partial_lse=torch.empty((4, 8, 2), dtype=torch.float32, device="meta"),
        workspace=torch.empty(16, dtype=torch.uint8, device="meta"),
        cp_rank=0,
        cp_size=8,
        lse_mode="base2",
        mask=torch.empty(4, dtype=torch.bool, device="meta"),
        save_dir=SAVE_DIR,
    )

    # PCIe traces need only world_size and tensor metadata, not an IPC allocation
    # or peer GPUs. Real collective execution must construct the workspace normally.
    for _workspace_type, _collective, _input_rows in (
        (PcieIpcAllGatherWorkspace, "all_gather", 8),
        (PcieIpcReduceScatterWorkspace, "reduce_scatter", 32),
    ):
        _workspace = object.__new__(_workspace_type)
        _workspace._world_size = 4
        fi_trace(
            getattr(_workspace, _collective),
            inp=torch.empty((_input_rows, 6144), dtype=torch.bfloat16, device="meta"),
            save_dir=SAVE_DIR,
        )

    # MiniMax-H3 uses a prepared, caller-owned API. Emit its definition from meta
    # tensors so generating the trace fixture does not compile all exact-shape CUDA
    # stages or allocate the 115 MiB prepacked weight on the current GPU.
    _mh_M, _mh_P = 1, 8
    MiniMaxH3Mxfp8PreAttention.run.fi_trace(
        save_dir=SAVE_DIR,
        x=torch.empty((_mh_M, 5376), dtype=torch.bfloat16, device="meta"),
        x_norm_weight=torch.empty((5376,), dtype=torch.bfloat16, device="meta"),
        adaln_scale=torch.empty((9, 5376), dtype=torch.bfloat16, device="meta"),
        adaln_shift=torch.empty((9, 5376), dtype=torch.bfloat16, device="meta"),
        adaln_index=torch.empty((_mh_M,), dtype=torch.int32, device="meta"),
        qkv_weight_q=torch.empty(
            (21504, 5376), dtype=torch.float8_e4m3fn, device="meta"
        ),
        qkv_weight_sf=torch.empty(
            (21504 * (5376 // 32),), dtype=torch.uint8, device="meta"
        ),
        q_norm_weight=torch.empty((128,), dtype=torch.bfloat16, device="meta"),
        k_norm_weight=torch.empty((128,), dtype=torch.bfloat16, device="meta"),
        rope_cos_sin=torch.empty((_mh_M, 96), dtype=torch.bfloat16, device="meta"),
        out_q=torch.empty(
            (_mh_P, _mh_M, 56 // _mh_P, 3, 128),
            dtype=torch.float8_e4m3fn,
            device="meta",
        ),
        out_sf=torch.empty((_mh_P, 512), dtype=torch.uint8, device="meta"),
    )

    # NVFP4 (W4A4) sibling: E2M1 nibble pairs are half-width uint8 rows and the
    # swizzled-128x4 E4M3 block-16 scale tile is 8 bytes per 128-wide head row.
    MiniMaxH3Nvfp4PreAttention.run.fi_trace(
        save_dir=SAVE_DIR,
        x=torch.empty((_mh_M, 5376), dtype=torch.bfloat16, device="meta"),
        x_norm_weight=torch.empty((5376,), dtype=torch.bfloat16, device="meta"),
        adaln_scale=torch.empty((9, 5376), dtype=torch.bfloat16, device="meta"),
        adaln_shift=torch.empty((9, 5376), dtype=torch.bfloat16, device="meta"),
        adaln_index=torch.empty((_mh_M,), dtype=torch.int32, device="meta"),
        x_global_scale=torch.empty((1,), dtype=torch.float32, device="meta"),
        qkv_weight_q=torch.empty((21504, 5376 // 2), dtype=torch.uint8, device="meta"),
        qkv_weight_sf=torch.empty(
            (21504 * (5376 // 16),), dtype=torch.uint8, device="meta"
        ),
        w_global_scale=torch.empty((1,), dtype=torch.float32, device="meta"),
        q_norm_weight=torch.empty((128,), dtype=torch.bfloat16, device="meta"),
        k_norm_weight=torch.empty((128,), dtype=torch.bfloat16, device="meta"),
        rope_cos_sin=torch.empty((_mh_M, 96), dtype=torch.bfloat16, device="meta"),
        out_global_scale=torch.empty((1,), dtype=torch.float32, device="meta"),
        out_q=torch.empty(
            (_mh_P, _mh_M, 56 // _mh_P, 3, 128 // 2),
            dtype=torch.uint8,
            device="meta",
        ),
        out_sf=torch.empty((_mh_P, 1024), dtype=torch.uint8, device="meta"),
    )

    # One-pass QKV quantize-and-pack helper (issue #4532 candidate 7): the NVFP4
    # send-buffer layout of the sibling above, produced directly from BF16 Q/K/V.
    MiniMaxH3QkvQuantizePack.run.fi_trace(
        save_dir=SAVE_DIR,
        q=torch.empty((_mh_M, 56, 128), dtype=torch.bfloat16, device="meta"),
        k=torch.empty((_mh_M, 56, 128), dtype=torch.bfloat16, device="meta"),
        v=torch.empty((_mh_M, 56, 128), dtype=torch.bfloat16, device="meta"),
        out_global_scale=torch.empty((1,), dtype=torch.float32, device="meta"),
        out_q=torch.empty(
            (_mh_P, _mh_M, 56 // _mh_P, 3, 128 // 2),
            dtype=torch.uint8,
            device="meta",
        ),
        out_sf=torch.empty((_mh_P, 1024), dtype=torch.uint8, device="meta"),
    )

    print(f"\nAuto-dumping fi_trace JSON files to {SAVE_DIR}/\n")

    # ── rmsnorm ───────────────────────────────────────────────────────────────────
    # Llama-3.1-8B (hidden=4096) and DeepSeek-V3 (hidden=7168)
    for hidden_size in (4096, 7168):
        hidden = torch.randn(32, hidden_size, dtype=torch.bfloat16, device=device)
        weight = torch.ones(hidden_size, dtype=torch.bfloat16, device=device)
        flashinfer.rmsnorm(hidden, weight)

    # ── fused_add_rmsnorm (Qwen3-14B, hidden=5120) ───────────────────────────────
    x = torch.randn(32, 5120, dtype=torch.bfloat16, device=device)
    res = torch.randn(32, 5120, dtype=torch.bfloat16, device=device)
    w = torch.ones(5120, dtype=torch.bfloat16, device=device)
    flashinfer.fused_add_rmsnorm(x, res, w)

    # ── fused gated normalization (SM103) ──────────────────────────────
    if torch.cuda.get_device_capability() == (10, 3):
        gated_h = 8192
        gated_branch = torch.randn(8, gated_h, dtype=torch.bfloat16, device=device)
        gated_residual = torch.randn(8, gated_h, dtype=torch.float32, device=device)
        gated_weight = torch.randn(gated_h, dtype=torch.bfloat16, device=device)
        gated_alpha = torch.randn(gated_h, dtype=torch.float32, device=device)
        gated_beta = torch.randn(gated_h, dtype=torch.float32, device=device)
        flashinfer.norm.gated_residual_rmsnorm(
            gated_branch,
            gated_residual,
            gated_weight,
            gated_alpha,
            gated_beta,
            1e-6,
        )
        for alpha in (gated_alpha, 1.0):
            flashinfer.norm.gated_residual_next_rmsnorm(
                gated_branch,
                gated_residual,
                gated_weight,
                alpha,
                gated_beta,
                post_eps=1e-8,
                next_eps=1e-5,
                next_gain_center=1.0,
                post_weight=gated_weight,
                post_gain_center=1.0,
            )

        gate_input = torch.randn(8, 32, 64, dtype=torch.bfloat16, device=device)
        gate = torch.randn_like(gate_input)
        flashinfer.norm.rmsnorm_sigmoid_gate(gate_input, gate)

    # ── rmsnorm_quant + fused_add_rmsnorm_quant (DeepSeek-V3 down-proj, h=7168) ──
    # Quantize to FP8 E4M3 after normalization; scale is per-tensor.
    norm_h = 7168
    norm_in = torch.randn(32, norm_h, dtype=torch.bfloat16, device=device)
    norm_w = torch.ones(norm_h, dtype=torch.bfloat16, device=device)
    norm_scale = torch.tensor([1.0], dtype=torch.float32, device=device)
    norm_out = torch.empty(32, norm_h, dtype=torch.float8_e4m3fn, device=device)
    flashinfer.rmsnorm_quant(norm_out, norm_in, norm_w, norm_scale)

    norm_res = torch.randn(32, norm_h, dtype=torch.bfloat16, device=device)
    flashinfer.fused_add_rmsnorm_quant(norm_out, norm_in, norm_res, norm_w, norm_scale)

    # ── gemma_rmsnorm + gemma_fused_add_rmsnorm (Gemma-2-27B, hidden=4608) ───────
    gemma_h = 4608
    gemma_in = torch.randn(32, gemma_h, dtype=torch.bfloat16, device=device)
    gemma_w = torch.zeros(gemma_h, dtype=torch.bfloat16, device=device)
    flashinfer.gemma_rmsnorm(gemma_in, gemma_w)

    gemma_res = torch.randn(32, gemma_h, dtype=torch.bfloat16, device=device)
    flashinfer.gemma_fused_add_rmsnorm(gemma_in, gemma_res, gemma_w)

    # ── layernorm (GPT-2/BERT, hidden=768) ────────────────────────────────────────
    ln_h = 768
    ln_in = torch.randn(32, ln_h, dtype=torch.bfloat16, device=device)
    ln_gamma = torch.ones(ln_h, dtype=torch.float32, device=device)
    ln_beta = torch.zeros(ln_h, dtype=torch.float32, device=device)
    flashinfer.layernorm(ln_in, ln_gamma, ln_beta)

    ln_scale = torch.tensor([1.0], dtype=torch.float32, device=device)
    ln_quant_out = torch.empty(32, ln_h, dtype=torch.float8_e4m3fn, device=device)
    flashinfer.layernorm_quant(ln_quant_out, ln_in, ln_gamma, ln_beta, ln_scale)

    # ── sampling (Llama vocab=128256) ─────────────────────────────────────────────
    probs = torch.rand(64, 128256, dtype=torch.float32, device=device)
    top_k = torch.full((64,), 50, dtype=torch.int32, device=device)
    top_p = torch.full((64,), 0.9, dtype=torch.float32, device=device)
    flashinfer.top_k_sampling_from_probs(probs, top_k)
    flashinfer.top_p_sampling_from_probs(probs, top_p)
    flashinfer.top_k_top_p_sampling_from_probs(probs, top_k, top_p)

    # ── sampling (Qwen3 vocab=151936) ─────────────────────────────────────────────
    probs = torch.rand(64, 151936, dtype=torch.float32, device=device)
    flashinfer.top_k_top_p_sampling_from_probs(probs, top_k, top_p)

    # ── Activation functions (LLaMA/Mistral FFN, hidden=8192 gate+up) ─────────────
    # Input shape is [T, 2*H] where H is the output (post-gate) hidden dim.
    act_input = torch.randn(128, 2 * 8192, dtype=torch.bfloat16, device=device)
    flashinfer.silu_and_mul(act_input)
    flashinfer.gelu_tanh_and_mul(act_input)
    flashinfer.gelu_and_mul(act_input)

    # ── Cascade / merge attention states ─────────────────────────────────────────
    # Cascade attention merges partial V/S states from different KV segments.
    ms_T, ms_H, ms_D = 128, 32, 128
    v_a = torch.randn(ms_T, ms_H, ms_D, dtype=torch.bfloat16, device=device)
    s_a = torch.randn(ms_T, ms_H, dtype=torch.float32, device=device)
    v_b = torch.randn(ms_T, ms_H, ms_D, dtype=torch.bfloat16, device=device)
    s_b = torch.randn(ms_T, ms_H, dtype=torch.float32, device=device)
    flashinfer.merge_state(v_a, s_a, v_b, s_b)
    flashinfer.merge_state_in_place(v_a, s_a, v_b, s_b)
    # merge_states: [T, num_states, H, D]
    v_multi = torch.randn(ms_T, 4, ms_H, ms_D, dtype=torch.bfloat16, device=device)
    s_multi = torch.randn(ms_T, 4, ms_H, dtype=torch.float32, device=device)
    flashinfer.merge_states(v_multi, s_multi)

    # ── RoPE (Llama-3.1-8B: h=32/kv=8/d=128, batch=4, seq=128) ────────────────────
    rope_B, rope_S, rope_Hq, rope_Hk, rope_D = 4, 128, 32, 8, 128
    rope_nnz = rope_B * rope_S
    rope_q = torch.randn(rope_nnz, rope_Hq, rope_D, dtype=torch.bfloat16, device=device)
    rope_k = torch.randn(rope_nnz, rope_Hk, rope_D, dtype=torch.bfloat16, device=device)
    rope_indptr = torch.arange(rope_B + 1, dtype=torch.int32, device=device) * rope_S
    rope_offsets = torch.zeros(rope_B, dtype=torch.int32, device=device)
    rope_pos_ids = torch.arange(rope_nnz, dtype=torch.int32, device=device) % rope_S
    flashinfer.apply_rope(rope_q, rope_k, rope_indptr, rope_offsets)
    flashinfer.apply_rope_inplace(
        rope_q.clone(), rope_k.clone(), rope_indptr, rope_offsets
    )
    flashinfer.apply_rope_pos_ids(rope_q, rope_k, rope_pos_ids)
    flashinfer.apply_rope_pos_ids_inplace(rope_q.clone(), rope_k.clone(), rope_pos_ids)
    flashinfer.apply_llama31_rope(rope_q, rope_k, rope_indptr, rope_offsets)
    flashinfer.apply_llama31_rope_inplace(
        rope_q.clone(), rope_k.clone(), rope_indptr, rope_offsets
    )
    flashinfer.apply_llama31_rope_pos_ids(rope_q, rope_k, rope_pos_ids)
    flashinfer.apply_llama31_rope_pos_ids_inplace(
        rope_q.clone(), rope_k.clone(), rope_pos_ids
    )

    # ── RoPE with cos/sin cache (SGL/vLLM-compatible) ─────────────────────────────
    rope_query = torch.randn(
        rope_nnz, rope_Hq * rope_D, dtype=torch.bfloat16, device=device
    )
    rope_key = torch.randn(
        rope_nnz, rope_Hk * rope_D, dtype=torch.bfloat16, device=device
    )
    rope_cos_sin = torch.randn(8192, rope_D, dtype=torch.float32, device=device)
    rope_positions = torch.arange(rope_nnz, dtype=torch.int32, device=device) % 8192
    flashinfer.apply_rope_with_cos_sin_cache(
        rope_positions, rope_query, rope_key, rope_D, rope_cos_sin
    )
    flashinfer.apply_rope_with_cos_sin_cache_inplace(
        rope_positions, rope_query.clone(), rope_key.clone(), rope_D, rope_cos_sin
    )

    def example_qsa():
        capability = torch.cuda.get_device_capability(device)
        if capability not in ((10, 0), (10, 3), (10, 7)):
            print("Skipping QSA examples: requires SM100/SM103/SM107")
            return
        q = torch.randn(8, 12, 256, dtype=torch.bfloat16, device=device)
        k = torch.randn(8, 1, 256, dtype=torch.bfloat16, device=device)
        v = torch.randn_like(k)
        token = torch.arange(8, device=device, dtype=torch.int32)
        zeros = torch.zeros_like(token)
        first = torch.tensor([0, 4], device=device, dtype=torch.int32)
        flashinfer.qsa_forward(
            q,
            k,
            v,
            torch.ones(8, 2, device=device, dtype=torch.uint8),
            zeros,
            token,
            zeros,
            zeros,
            first,
            first + 3,
        )
        if capability in ((10, 0), (10, 3)):
            indices = torch.where(token[None, :] <= token[:, None], token[None, :], -1)
            flashinfer.qsa_indexed_forward(q, k, v, indices)

    example_qsa()

    def example_qsa_sparse_paged_attention():
        if torch.cuda.get_device_capability(device)[0] not in (8, 9, 12):
            print(
                "Skipping QSA sparse paged attention example: requires SM80 through SM90 "
                "or SM12x"
            )
            return
        rows, num_blocks, page_size, width = 4, 8, 16, 64
        q = torch.randn(rows, 12, 256, dtype=torch.bfloat16, device=device)
        # NVFP4 cache: packed E2M1 bytes and one E4M3 block scale per 16 dims.
        k_cache = torch.randint(
            0, 256, (num_blocks, page_size, 1, 128), dtype=torch.uint8, device=device
        )
        v_cache = torch.randint_like(k_cache, 0, 256)
        k_sf, v_sf = (
            torch.rand(num_blocks, page_size, 1, 16, device=device).to(
                torch.float8_e4m3fn
            )
            for _ in range(2)
        )
        tokens = torch.arange(width, dtype=torch.int32, device=device)
        logical_indices = torch.cat(
            [
                tokens.expand(rows, width),
                torch.full((rows, 1), width, dtype=torch.int32, device=device),
            ],
            dim=1,
        ).contiguous()
        block_table = torch.arange(
            num_blocks, dtype=torch.int32, device=device
        ).unsqueeze(0)
        token_to_req = torch.zeros(rows, dtype=torch.int32, device=device)
        flashinfer.qsa_sparse_paged_attention(
            q,
            k_cache,
            v_cache,
            logical_indices,
            block_table,
            token_to_req,
            False,
            k_scale=1.0,
            v_scale=1.0,
            output_gate=torch.randn_like(q),
            k_sf=k_sf,
            v_sf=v_sf,
            backend="default",
        )

    example_qsa_sparse_paged_attention()

    def example_deco_attention():
        if torch.cuda.get_device_capability(device) not in (
            (10, 0),
            (10, 3),
            (10, 7),
            (12, 0),
        ):
            print("Skipping DeCo attention example: requires SM100/SM103/SM107/SM120")
            return
        q, k, v = (
            torch.randn(2, 1024, 16, 128, dtype=torch.bfloat16, device=device)
            for _ in range(3)
        )
        valid_seq_lens = torch.tensor([1024, 777], dtype=torch.int32, device=device)
        flashinfer.deco_attention(q, k, v, valid_seq_lens=valid_seq_lens)

    example_deco_attention()

    def example_dsv41_fp4_cache():
        from flashinfer.mla import (
            dsv41_fp4_quantize_append_sparse_mla_cache,
            dsv41_fp4_quantize_pack_sparse_mla_cache,
        )
        from flashinfer.utils import get_compute_capability

        if get_compute_capability(torch.device(device)) not in ((12, 0), (12, 1)):
            print("Skipping DSV4.1 FP4 cache examples: requires SM120/SM121")
            return
        latent = torch.randn(4, 8, 512, dtype=torch.bfloat16, device=device)
        for layout in ("HND", "NHD"):
            cache = dsv41_fp4_quantize_pack_sparse_mla_cache(latent, kv_layout=layout)
            slots = torch.tensor([0, 9, 9, -1, 32], dtype=torch.int64, device=device)
            dsv41_fp4_quantize_append_sparse_mla_cache(
                latent.reshape(-1, 512)[:5], slots, cache
            )

    example_dsv41_fp4_cache()

    def example_dsv41_fp8_cache():
        from flashinfer.mla import (
            dsv41_fp8_quantize_append_sparse_mla_cache,
            dsv41_fp8_quantize_pack_sparse_mla_cache,
        )
        from flashinfer.utils import get_compute_capability

        if get_compute_capability(torch.device(device)) not in ((12, 0), (12, 1)):
            print("Skipping DSV4.1 FP8 cache examples: requires SM120/SM121")
            return
        latent = torch.randn(4, 8, 512, dtype=torch.bfloat16, device=device)
        for layout in ("HND", "NHD"):
            cache = dsv41_fp8_quantize_pack_sparse_mla_cache(latent, kv_layout=layout)
            slots = torch.tensor([0, 9, 9, -1, 32], dtype=torch.int64, device=device)
            dsv41_fp8_quantize_append_sparse_mla_cache(
                latent.reshape(-1, 512)[:5], slots, cache
            )

    example_dsv41_fp8_cache()

    # ── Quantization (FP4 / NVFP4 / MXFP4 / MXFP8, SM100+) ────────────────────────
    # Kernels are SM100+ only; trace is dumped before kernel launch so JSONs are
    # generated on any GPU — runtime failures are suppressed.
    from flashinfer.quantization.fp4_quantization import (
        fp4_quantize,
        mxfp4_quantize,
        nvfp4_kv_dequantize_paged,
        nvfp4_quantize,
        silu_and_mul_nvfp4_quantize,
    )
    from flashinfer.quantization.fp8_quantization import (
        mxfp8_grouped_quantize,
        mxfp8_quantize,
        silu_and_mul_mxfp8_experts_quantize,
    )

    quant_M, quant_K = 128, 4096
    quant_input_bf16 = torch.randn(
        quant_M, quant_K, dtype=torch.bfloat16, device=device
    )
    quant_global_sf = torch.tensor([1.0], dtype=torch.float32, device=device)

    with contextlib.suppress(Exception):
        fp4_quantize(quant_input_bf16, quant_global_sf, sf_vec_size=16)
    with contextlib.suppress(Exception):
        nvfp4_quantize(quant_input_bf16, quant_global_sf)
    with contextlib.suppress(Exception):
        mxfp4_quantize(quant_input_bf16)
    with contextlib.suppress(Exception):
        mxfp8_quantize(quant_input_bf16)
    # Match silu_and_mul_h16384 with a gated [M, 2K] input and packed [M, K/2] output.
    with contextlib.suppress(Exception):
        silu_and_mul_nvfp4_quantize(
            torch.randn(quant_M, 2 * 8192, dtype=torch.bfloat16, device=device),
            quant_global_sf,
            sf_vec_size=16,
        )

    # Paged NVFP4 KV dequantization helper: NHD and HND cache layouts.
    with contextlib.suppress(Exception):
        deq_b, deq_s, deq_h, deq_kd, deq_vd, deq_ps = 2, 8, 2, 64, 128, 4
        deq_pages = deq_b * ((deq_s + deq_ps - 1) // deq_ps)
        deq_k_cache_nhd = torch.randint(
            0,
            256,
            (deq_pages, deq_ps, deq_h, deq_kd // 2),
            dtype=torch.uint8,
            device=device,
        )
        deq_v_cache_nhd = torch.randint(
            0,
            256,
            (deq_pages, deq_ps, deq_h, deq_vd // 2),
            dtype=torch.uint8,
            device=device,
        )
        deq_k_scales_nhd = torch.randint(
            1,
            120,
            (deq_pages, deq_ps, deq_h, deq_kd // 16),
            dtype=torch.uint8,
            device=device,
        ).view(torch.float8_e4m3fn)
        deq_v_scales_nhd = torch.randint(
            1,
            120,
            (deq_pages, deq_ps, deq_h, deq_vd // 16),
            dtype=torch.uint8,
            device=device,
        ).view(torch.float8_e4m3fn)
        deq_block_tables = torch.arange(
            deq_pages, dtype=torch.int32, device=device
        ).reshape(deq_b, -1)
        deq_seq_lens = torch.full((deq_b,), deq_s, dtype=torch.int32, device=device)
        deq_k_scale = torch.ones(1, dtype=torch.float32, device=device)
        deq_v_scale = torch.ones(1, dtype=torch.float32, device=device)
        deq_out_k = torch.empty(
            deq_b, deq_s, deq_h, deq_kd, dtype=torch.bfloat16, device=device
        )
        deq_out_v = torch.empty(
            deq_b, deq_s, deq_h, deq_vd, dtype=torch.bfloat16, device=device
        )
        nvfp4_kv_dequantize_paged(
            (deq_k_cache_nhd, deq_v_cache_nhd),
            (deq_k_scales_nhd, deq_v_scales_nhd),
            deq_block_tables,
            deq_seq_lens,
            deq_k_scale,
            deq_v_scale,
            deq_out_k,
            deq_out_v,
            kv_layout="NHD",
        )
        nvfp4_kv_dequantize_paged(
            (
                deq_k_cache_nhd.permute(0, 2, 1, 3).contiguous(),
                deq_v_cache_nhd.permute(0, 2, 1, 3).contiguous(),
            ),
            (
                deq_k_scales_nhd.permute(0, 2, 1, 3).contiguous(),
                deq_v_scales_nhd.permute(0, 2, 1, 3).contiguous(),
            ),
            deq_block_tables,
            deq_seq_lens,
            deq_k_scale,
            deq_v_scale,
            deq_out_k,
            deq_out_v,
            kv_layout="HND",
        )

    # Grouped MXFP8 (cuTile, SM100+): [B, M, K] -> masked grouped GEMM layout.
    with contextlib.suppress(Exception):
        grouped_a = torch.randn(2, 256, quant_K, dtype=torch.bfloat16, device=device)
        grouped_mask = torch.full((2,), 256, dtype=torch.int32, device=device)
        mxfp8_grouped_quantize(grouped_a, grouped_mask)

    # Fused SiLU + mul + masked MXFP8 (SM100+): [B, M, 2K] -> masked grouped GEMM layout.
    with contextlib.suppress(Exception):
        experts_a = torch.randn(
            2, 256, 2 * quant_K, dtype=torch.bfloat16, device=device
        )
        experts_mask = torch.full((2,), 256, dtype=torch.int32, device=device)
        silu_and_mul_mxfp8_experts_quantize(experts_a, experts_mask)

    # ── Single-request attention (non-batched) ───────────────────────────────────
    sa_Hq, sa_Hk, sa_D, sa_KV = 32, 8, 128, 256
    sa_q_dec = torch.randn(sa_Hq, sa_D, dtype=torch.bfloat16, device=device)
    sa_k_dec = torch.randn(sa_KV, sa_Hk, sa_D, dtype=torch.bfloat16, device=device)
    sa_v_dec = torch.randn(sa_KV, sa_Hk, sa_D, dtype=torch.bfloat16, device=device)
    with contextlib.suppress(Exception):
        flashinfer.single_decode_with_kv_cache(sa_q_dec, sa_k_dec, sa_v_dec)

    sa_Q = 128
    sa_q_pf = torch.randn(sa_Q, sa_Hq, sa_D, dtype=torch.bfloat16, device=device)
    sa_k_pf = torch.randn(sa_KV, sa_Hk, sa_D, dtype=torch.bfloat16, device=device)
    sa_v_pf = torch.randn(sa_KV, sa_Hk, sa_D, dtype=torch.bfloat16, device=device)
    with contextlib.suppress(Exception):
        flashinfer.single_prefill_with_kv_cache(sa_q_pf, sa_k_pf, sa_v_pf, causal=True)
    with contextlib.suppress(Exception):
        flashinfer.single_prefill_with_kv_cache(
            sa_q_pf,
            sa_k_pf.transpose(0, 1).contiguous(),
            sa_v_pf.transpose(0, 1).contiguous(),
            kv_layout="HND",
            causal=True,
        )
    with contextlib.suppress(Exception):
        sa_mask = torch.ones(sa_Q, sa_KV, dtype=torch.bool, device=device).tril(
            sa_KV - sa_Q
        )
        flashinfer.single_prefill_with_kv_cache(
            sa_q_pf, sa_k_pf, sa_v_pf, custom_mask=sa_mask
        )
    with contextlib.suppress(Exception):
        flashinfer.single_prefill_with_kv_cache(
            sa_q_pf, sa_k_pf, sa_v_pf[..., :64].contiguous(), custom_mask=sa_mask
        )
    with contextlib.suppress(Exception):
        flashinfer.single_prefill_with_kv_cache(
            sa_q_pf,
            sa_k_pf.transpose(0, 1).contiguous(),
            sa_v_pf.transpose(0, 1).contiguous(),
            kv_layout="HND",
            custom_mask=sa_mask,
        )

    # ── GEMM bf16 ─────────────────────────────────────────────────────────────────
    # Llama-3.1-8B o_proj (4096×4096) and DeepSeek-V3 moe.gate (256×7168)
    # mm_bf16 expects b in column-major layout with shape [K, N].
    # randn(N, K).T gives shape [K, N] with strides (1, N); the kernel transposes
    # b back to [N, K] (contiguous) before calling the C++ matmul.
    # backend="auto" picks cudnn on SM80/89/90 and cutlass on SM100+.
    for N, K in ((4096, 4096), (256, 7168)):
        a = torch.randn(128, K, dtype=torch.bfloat16, device=device)
        b = torch.randn(
            N, K, dtype=torch.bfloat16, device=device
        ).T  # [K, N] column-major; b.T is contiguous
        with contextlib.suppress(Exception):
            flashinfer.mm_bf16(a, b, backend="auto")

    # ── GEMM tf32 ─────────────────────────────────────────────────────────────────
    # MoE router logits with fp32 weights (256 experts x 8192 hidden), M tokens.
    a = torch.randn(16, 8192, dtype=torch.float32, device=device)
    b = torch.randn(256, 8192, dtype=torch.float32, device=device).T  # [K, N] col-major
    with contextlib.suppress(Exception):
        flashinfer.mm_tf32(a, b)

    # ── W8A16 FP8 GEMM (bf16 activation, e4m3 weight [N, K], per-tensor scale) ────
    # Trace is dumped before kernel launch; suppress Hopper/Blackwell-only failures.
    with contextlib.suppress(Exception):
        M, K, N = 128, 4096, 4096
        b_w8a16 = torch.zeros(N, K, dtype=torch.float8_e4m3fn, device=device)
        alpha_w8a16 = torch.ones(1, dtype=torch.float32, device=device)
        flashinfer.gemm.mm_bf16_fp8(
            torch.zeros(M, K, dtype=torch.bfloat16, device=device), b_w8a16, alpha_w8a16
        )
        flashinfer.gemm.mm_fp16_fp8(
            torch.zeros(M, K, dtype=torch.float16, device=device), b_w8a16, alpha_w8a16
        )

    # ── GEMM fp8 block-scale (DeepSeek-V3 q_proj: M×7168→1536, block=128) ────────
    # Trace is dumped before kernel launch; suppress SM100-only runtime failures.
    with contextlib.suppress(Exception):
        M, K, N, BS = 128, 7168, 1536, 128
        a_fp8 = torch.zeros(M, K, dtype=torch.float8_e4m3fn, device=device)
        b_fp8 = torch.zeros(K // BS, N, BS, dtype=torch.float8_e4m3fn, device=device)
        alpha_fp8 = torch.tensor(1.0, dtype=torch.float32, device=device)
        flashinfer.mm_fp8(a_fp8, b_fp8, alpha_fp8)

    # ── GEMM fp8 nt groupwise (DeepSeek-V3 q_proj trtllm path: M×7168 @ [1536, 7168]) ─
    # trtllm canonical layout: a_scale = [M, K//bs], b_scale = [N//bs, K//bs]; bs=128.
    # (b_scale is transposed vs flashinfer's gemm_base.py docstring — see
    # tests/gemm/test_groupwise_scaled_gemm_fp8.py:128-129 which does
    # `b_scale.t().contiguous()` for the trtllm path.)
    # Trace is dumped before kernel launch; suppress SM-specific runtime failures.
    with contextlib.suppress(Exception):
        M, K, N, BS = 128, 7168, 1536, 128
        a_g = torch.zeros(M, K, dtype=torch.float8_e4m3fn, device=device)
        b_g = torch.zeros(N, K, dtype=torch.float8_e4m3fn, device=device)
        a_scale_g = torch.ones(M, K // BS, dtype=torch.float32, device=device)
        b_scale_g = torch.ones(N // BS, K // BS, dtype=torch.float32, device=device)
        flashinfer.gemm.gemm_fp8_nt_groupwise(
            a_g, b_g, a_scale_g, b_scale_g, backend="trtllm"
        )

    # Contiguous grouped FP8: two experts, with a partial final M tile.
    with contextlib.suppress(Exception):
        from flashinfer.trace.templates.gemm import (
            group_gemm_fp8_nt_groupwise_contiguous_trace,
        )

        contiguous_inputs = group_gemm_fp8_nt_groupwise_contiguous_trace.init(
            M=129, num_groups=2, N=128, K=128, device=device
        )
        flashinfer.gemm.group_gemm_fp8_nt_groupwise_contiguous(
            **contiguous_inputs, validate_indices=True
        )

    # ── GEMM mxfp8 (Blackwell SM100+: M×4096@4096×4096, block=32) ────────────────
    try:
        M, K, N = 128, 4096, 4096
        scale_cols = (K // 32 + 3) // 4 * 4
        a_scale_size = ((M + 127) // 128 * 128) * scale_cols
        b_scale_size = ((N + 127) // 128 * 128) * scale_cols
        a_mxfp8 = torch.zeros(M, K, dtype=torch.float8_e4m3fn, device=device)
        weight_mxfp8 = torch.zeros(N, K, dtype=torch.float8_e4m3fn, device=device)
        a_ds = torch.full((a_scale_size,), 127, dtype=torch.uint8, device=device)
        b_ds = torch.full((b_scale_size,), 127, dtype=torch.uint8, device=device)
        flashinfer.gemm.mm_mxfp8(a_mxfp8, weight_mxfp8.T, a_ds, b_ds)
    except Exception:
        pass  # Requires Blackwell (SM100+)

    # ── BMM mxfp8 (Blackwell SM100+: 2×128×128, block=32) ────────────────────────
    try:
        batch_size, M, K, N = 2, 128, 128, 128
        scale_cols = (K // 32 + 3) // 4 * 4
        a_scale_size = batch_size * ((M + 127) // 128 * 128) * scale_cols
        b_scale_size = batch_size * ((N + 127) // 128 * 128) * scale_cols
        a_mxfp8 = torch.zeros(
            batch_size, M, K, dtype=torch.float8_e4m3fn, device=device
        )
        weight_mxfp8 = torch.zeros(
            batch_size, N, K, dtype=torch.float8_e4m3fn, device=device
        )
        a_ds = torch.full((a_scale_size,), 127, dtype=torch.uint8, device=device)
        b_ds = torch.full((b_scale_size,), 127, dtype=torch.uint8, device=device)
        flashinfer.gemm.bmm_mxfp8(
            a_mxfp8,
            weight_mxfp8.transpose(-2, -1),
            a_ds,
            b_ds,
            torch.bfloat16,
        )
    except Exception:
        pass  # Requires Blackwell (SM100+)

    # ── GEMM fp4 (Blackwell SM100+: M×7168@2048×7168, block=16) ─────────────────
    try:
        M, K, N, BS4 = 128, 7168, 2048, 16
        a_fp4 = torch.zeros(M, K, dtype=torch.uint8, device=device)
        b_fp4 = torch.zeros(K, N, dtype=torch.uint8, device=device)
        a_d4 = torch.ones(M, K // BS4, dtype=torch.float8_e4m3fn, device=device)
        b_d4 = torch.ones(K, N // BS4, dtype=torch.float8_e4m3fn, device=device)
        flashinfer.gemm.mm_fp4(a_fp4, b_fp4, a_d4, b_d4, block_size=BS4)
    except Exception:
        pass  # Requires Blackwell (SM100+)

    # Dense NVFP4 GEMM with a tanh-GELU and NVFP4 output epilogue (SM120/SM121).
    try:
        from flashinfer.trace.templates.gemm import _mm_fp4_gelu_quantize_init

        flashinfer.mm_fp4_gelu_quantize(
            **_mm_fp4_gelu_quantize_init(M=1984, N=4352, K_packed=576, device=device)
        )
    except Exception:
        pass  # Requires SM12x.

    # ── SVDQuant fused NVFP4 GEMM (Blackwell: M×3072@3072×3072, rank 32) ─────────
    try:
        M, K, N, RANK = 128, 3072, 3072, 32
        a_svdq = torch.zeros(M, K // 2, dtype=torch.uint8, device=device)
        b_svdq = torch.zeros(N, K // 2, dtype=torch.uint8, device=device)
        sf_len = ((M + 127) // 128 * 128) * (K // 16)
        wsf_len = ((N + 127) // 128 * 128) * (K // 16)
        a_sf_svdq = torch.zeros(sf_len, dtype=torch.uint8, device=device)
        b_sf_svdq = torch.zeros(wsf_len, dtype=torch.uint8, device=device)
        alpha_svdq = torch.ones(1, dtype=torch.float32, device=device)
        d_svdq = torch.zeros(M, RANK, dtype=torch.bfloat16, device=device)
        l1_svdq = torch.zeros(N, RANK, dtype=torch.bfloat16, device=device)
        flashinfer.gemm.mm_nvfp4_svdquant(
            a_svdq, b_svdq, a_sf_svdq, b_sf_svdq, alpha_svdq, d_svdq, l1_svdq
        )
    except Exception:
        pass  # Requires SM100/SM103 CUTLASS or SM120/SM121 CuTe DSL support

    # ── SVDQuant smooth-quantize + composed linear (Blackwell) ──────────────────
    try:
        M, K, N, RANK = 128, 3072, 3072, 32
        x_sq = torch.zeros(M, K, dtype=torch.bfloat16, device=device)
        pqs_sq = torch.ones(K, dtype=torch.bfloat16, device=device)
        gs_sq = torch.ones(1, dtype=torch.float32, device=device)
        flashinfer.gemm.nvfp4_quantize_smooth(x_sq, pqs_sq, gs_sq)
    except Exception:
        pass  # Requires SM100/SM103 CUTLASS or SM120/SM121 CuTe DSL support

    try:
        M, K, N, RANK = 128, 3072, 3072, 32
        x_sl = torch.zeros(M, K, dtype=torch.bfloat16, device=device)
        w_sl = torch.zeros(N, K // 2, dtype=torch.uint8, device=device)
        wsf_sl = torch.zeros(
            ((N + 127) // 128 * 128) * (K // 16), dtype=torch.uint8, device=device
        )
        alpha_sl = torch.ones(1, dtype=torch.float32, device=device)
        pqs_sl = torch.ones(K, dtype=torch.bfloat16, device=device)
        l2t_sl = torch.zeros(K, RANK, dtype=torch.bfloat16, device=device)
        l1_sl = torch.zeros(N, RANK, dtype=torch.bfloat16, device=device)
        gs_sl = torch.ones(1, dtype=torch.float32, device=device)
        flashinfer.gemm.svdquant_linear(
            x_sl, w_sl, wsf_sl, alpha_sl, pqs_sl, l2t_sl, l1_sl, gs_sl
        )
    except Exception:
        pass  # Requires SM100/SM103 CUTLASS or SM120/SM121 CuTe DSL support

    # ── GEMM bf16 x fp4: mm_bf16_fp4 (weight-only) ──────────────────────────────
    # Blackwell SM100+: M×7168@2048×7168, block=16. b/b_descale shapes are the
    # *prepared* layouts (prepare_bf16_fp4_weights).
    try:
        M, K, N, BSW = 128, 7168, 2048, 16
        a_w4 = torch.zeros(M, K, dtype=torch.bfloat16, device=device)
        alpha_w4 = torch.ones(1, dtype=torch.float32, device=device)
        # cuDNN layout: canonical packed weight + linear fp8 scales.
        b_w4 = torch.zeros(N, K // 2, dtype=torch.uint8, device=device)
        sf_w4 = torch.ones(N, K // BSW, dtype=torch.float8_e4m3fn, device=device)
        flashinfer.mm_bf16_fp4(
            a_w4, b_w4, sf_w4, alpha_w4, backend="cudnn", block_size=BSW
        )
    except Exception:
        pass  # Requires Blackwell (SM100+) and cuDNN >= 9.23.1
    try:
        M, K, N, BSW = 128, 7168, 2048, 16
        a_w4 = torch.zeros(M, K, dtype=torch.bfloat16, device=device)
        alpha_w4 = torch.ones(1, dtype=torch.float32, device=device)
        # cute-DSL layout: tile-packed int32 weight + S0E5M3 uint8 scales.
        b_w4 = torch.zeros(K // 16, N * 2, dtype=torch.int32, device=device)
        sf_w4 = torch.ones(K // BSW, N, dtype=torch.uint8, device=device)
        flashinfer.mm_bf16_fp4(
            a_w4, b_w4, sf_w4, alpha_w4, backend="cute-dsl", block_size=BSW
        )
    except Exception:
        pass  # Requires Blackwell (SM100+)

    # Native W4A16 shares canonical weights and 128x4-swizzled scales.
    if torch.cuda.is_available() and torch.cuda.get_device_capability(device) in (
        (12, 0),
        (12, 1),
    ):
        a_native = torch.zeros(4, 1024, dtype=torch.bfloat16, device=device)
        b_native = torch.zeros(256, 512, dtype=torch.uint8, device=device)
        sf_native = torch.ones(256 * 64, dtype=torch.float8_e4m3fn, device=device)
        flashinfer.mm_bf16_fp4(a_native, b_native, sf_native, backend="cute-dsl-native")

    # ── Gathered-row GEMV: gemv_bf16_fp4_gather (sparse draft LM head) ───────────
    # SM120/121: a Qwen3.6-35B-A3B-sized drafter head (K=2048, vocab 248320) whose
    # first 32768 logits come from a dense GEMM; 16384 of the remaining rows are
    # picked per token and scattered into the full-vocabulary logits.
    if torch.cuda.is_available() and torch.cuda.get_device_capability(device) in (
        (12, 0),
        (12, 1),
    ):
        M, J, K, R, OFF = 4, 16384, 2048, 215552, 32768
        flashinfer.gemv_bf16_fp4_gather(
            torch.zeros(M, K, dtype=torch.bfloat16, device=device),
            torch.zeros(R, K // 2, dtype=torch.uint8, device=device),
            torch.ones(R, K // 16, dtype=torch.float8_e4m3fn, device=device),
            torch.ones(1, dtype=torch.float32, device=device),
            torch.arange(J, dtype=torch.int32, device=device).repeat(M, 1),
            torch.zeros(M, OFF + R, dtype=torch.bfloat16, device=device),
            out_col_offset=OFF,
        )

    # ── GQA paged decode (Llama-3.1-8B, h=32/kv=8/d=128) ────────────────────────
    num_qo, num_kv, head_dim, batch_size = 32, 8, 128, 32

    for page_size, num_pages in ((16, 128), (64, 32)):
        total = batch_size * num_pages
        kv_indptr = (
            torch.arange(batch_size + 1, dtype=torch.int32, device=device) * num_pages
        )
        kv_indices = torch.arange(total, dtype=torch.int32, device=device)
        kv_last = torch.full((batch_size,), page_size, dtype=torch.int32, device=device)

        ws = torch.empty(WORKSPACE, dtype=torch.uint8, device=device)
        dec = BatchDecodeWithPagedKVCacheWrapper(ws, "NHD")
        dec.plan(
            kv_indptr,
            kv_indices,
            kv_last,
            num_qo,
            num_kv,
            head_dim,
            page_size,
            q_data_type=torch.bfloat16,
            kv_data_type=torch.bfloat16,
        )
        q_d = torch.randn(
            batch_size, num_qo, head_dim, dtype=torch.bfloat16, device=device
        )
        kc = torch.randn(
            total, page_size, num_kv, head_dim, dtype=torch.bfloat16, device=device
        )
        vc = torch.randn(
            total, page_size, num_kv, head_dim, dtype=torch.bfloat16, device=device
        )
        dec.run(q_d, (kc, vc))

    # ── GQA paged prefill (Llama-3.1-8B, h=32/kv=8/d=128, page_size=16) ─────────
    n_req, total_q, np_pf, page_size = 4, 512, 32, 16
    total_pf = n_req * np_pf
    qo_indptr = torch.tensor([0, 128, 256, 384, 512], dtype=torch.int32, device=device)
    kv_indptr_p = torch.arange(n_req + 1, dtype=torch.int32, device=device) * np_pf
    kv_idx_p = torch.arange(total_pf, dtype=torch.int32, device=device)
    kv_last_p = torch.full((n_req,), page_size, dtype=torch.int32, device=device)

    ws_pf = torch.empty(WORKSPACE, dtype=torch.uint8, device=device)
    pf = BatchPrefillWithPagedKVCacheWrapper(ws_pf, "NHD")
    pf.plan(
        qo_indptr,
        kv_indptr_p,
        kv_idx_p,
        kv_last_p,
        num_qo,
        num_kv,
        head_dim,
        page_size,
        causal=True,
        q_data_type=torch.bfloat16,
        kv_data_type=torch.bfloat16,
    )
    q_pf = torch.randn(total_q, num_qo, head_dim, dtype=torch.bfloat16, device=device)
    kc_pf = torch.randn(
        total_pf, page_size, num_kv, head_dim, dtype=torch.bfloat16, device=device
    )
    vc_pf = torch.randn(
        total_pf, page_size, num_kv, head_dim, dtype=torch.bfloat16, device=device
    )
    pf.run(q_pf, (kc_pf, vc_pf))

    # ── GQA ragged prefill (Llama-3.1-8B) ────────────────────────────────────────
    qo_indptr_r = torch.tensor([0, 64, 128, 192, 256], dtype=torch.int32, device=device)
    kv_indptr_r = torch.tensor(
        [0, 128, 256, 384, 512], dtype=torch.int32, device=device
    )

    ws_r = torch.empty(WORKSPACE, dtype=torch.uint8, device=device)
    rag = BatchPrefillWithRaggedKVCacheWrapper(ws_r, "NHD")
    rag.plan(
        qo_indptr_r,
        kv_indptr_r,
        num_qo,
        num_kv,
        head_dim,
        causal=True,
        q_data_type=torch.bfloat16,
        kv_data_type=torch.bfloat16,
    )
    q_r = torch.randn(256, num_qo, head_dim, dtype=torch.bfloat16, device=device)
    k_r = torch.randn(512, num_kv, head_dim, dtype=torch.bfloat16, device=device)
    v_r = torch.randn(512, num_kv, head_dim, dtype=torch.bfloat16, device=device)
    rag.run(q_r, k_r, v_r)

    # ── PrimTS block-sparse (fixed-top-k MHA, compact BSHD) ───────────────────
    # Trace the one-shot APIs directly so their schemas remain available without
    # compiling the SM100/SM103 kernel. Reusable-wrapper traces below use a real
    # plan and are guarded for machines that cannot build the PrimTS kernel.
    bs_B, bs_Sq, bs_Skv, bs_H, bs_D = 2, 128, 512, 8, 128
    bs_q_block, bs_kv_block, bs_topk = 64, 64, 4
    bs_num_q_blocks = (bs_Sq + bs_q_block - 1) // bs_q_block
    bs_num_rows = bs_B * bs_H * bs_num_q_blocks
    bs_q = torch.randn(bs_B, bs_Sq, bs_H, bs_D, dtype=torch.float16, device=device)
    bs_k = torch.randn(bs_B, bs_Skv, bs_H, bs_D, dtype=torch.float16, device=device)
    bs_v = torch.randn_like(bs_k)
    bs_row_bases = (
        torch.arange(bs_B * bs_H, dtype=torch.int32, device=device)
        * (bs_num_q_blocks * bs_topk)
    ).reshape(bs_B, bs_H, 1)
    bs_row_offsets = (
        torch.arange(bs_num_q_blocks + 1, dtype=torch.int32, device=device) * bs_topk
    )
    bs_block_indptr = (bs_row_bases + bs_row_offsets).contiguous()
    bs_block_indices = torch.tensor(
        [0, 2, 4, 6], dtype=torch.int32, device=device
    ).repeat(bs_num_rows)
    bs_valid_bits = torch.full(
        (bs_B, (bs_Skv + 31) // 32),
        0xFFFFFFFF,
        dtype=torch.uint32,
        device=device,
    )
    bs_out = torch.empty_like(bs_q)

    block_sparse_attention.fi_trace(
        save_dir=SAVE_DIR,
        q=bs_q,
        k=bs_k,
        v=bs_v,
        block_indptr=bs_block_indptr,
        block_indices=bs_block_indices,
        q_block_size=bs_q_block,
        kv_block_size=bs_kv_block,
        kv_valid_bits=bs_valid_bits,
        mask_type="dense",
        out=bs_out,
    )
    # The dense mode of the same API attends over the whole K/V sequence.
    block_sparse_attention.fi_trace(
        save_dir=SAVE_DIR,
        q=bs_q,
        k=bs_k,
        v=bs_v,
        block_indptr=None,
        block_indices=None,
        q_block_size=bs_q_block,
        kv_block_size=bs_kv_block,
        use_block_sparse=False,
        mask_type="dense",
        out=bs_out,
    )

    # Device global multipliers remain tensor inputs in the benchmark schema.
    block_sparse_attention.fi_trace(
        save_dir=SAVE_DIR,
        q=bs_q,
        k=bs_k,
        v=bs_v,
        q_block_size=bs_q_block,
        kv_block_size=bs_kv_block,
        use_block_sparse=False,
        sm_scale=torch.full((1,), bs_D**-0.5, dtype=torch.float32, device=device),
        output_scale=torch.full((1,), 0.75, dtype=torch.float32, device=device),
        out=bs_out,
    )

    # ── PrimTS paged block-sparse (both public cache forms) ──────────────────
    bs_page_size = 64
    bs_pages_per_request = bs_Skv // bs_page_size
    bs_num_pages = bs_B * bs_pages_per_request
    # Keep one spare column to demonstrate that page tables may use a padded row
    # stride: only the first ceil(seq_lens_kv[b] / page_size) entries are live.
    bs_block_table_storage = torch.full(
        (bs_B, bs_pages_per_request + 1), -1, dtype=torch.int32, device=device
    )
    bs_block_tables = bs_block_table_storage[:, :bs_pages_per_request]
    bs_block_tables.copy_(
        torch.arange(bs_num_pages, dtype=torch.int32, device=device).view(bs_B, -1)
    )
    bs_seq_lens_kv = torch.full((bs_B,), bs_Skv, dtype=torch.int32, device=device)
    # Exercise a live length that does not fill its last page.
    bs_seq_lens_kv[0] = bs_Skv - bs_page_size // 2
    bs_k_cache = torch.randn(
        bs_num_pages,
        bs_H,
        bs_page_size,
        bs_D,
        dtype=torch.float16,
        device=device,
    )
    bs_v_cache = torch.randn_like(bs_k_cache)
    bs_combined_cache = torch.stack((bs_k_cache, bs_v_cache), dim=1)

    for bs_paged_cache in ((bs_k_cache, bs_v_cache), bs_combined_cache):
        block_sparse_attention_with_paged_kv_cache.fi_trace(
            save_dir=SAVE_DIR,
            q=bs_q,
            paged_kv_cache=bs_paged_cache,
            block_tables=bs_block_tables,
            seq_lens_kv=bs_seq_lens_kv,
            block_indptr=bs_block_indptr,
            block_indices=bs_block_indices,
            q_block_size=bs_q_block,
            kv_block_size=bs_kv_block,
            max_seq_len_kv=bs_Skv,
            kv_valid_bits=bs_valid_bits,
            mask_type="dense",
            out=bs_out,
        )

    with contextlib.suppress(Exception):
        bs_wrapper = BlockSparseTSWrapper()
        bs_wrapper.plan(
            bs_B,
            bs_Sq,
            bs_Skv,
            bs_H,
            bs_H,
            bs_D,
            bs_q_block,
            bs_kv_block,
            device=device,
            max_blocks_per_row=bs_topk,
            use_kv_valid_bits=True,
        )
        bs_wrapper.run(
            bs_q,
            bs_k,
            bs_v,
            bs_block_indptr,
            bs_block_indices,
            kv_valid_bits=bs_valid_bits,
            out=bs_out,
        )

    with contextlib.suppress(Exception):
        bs_dense_wrapper = BlockSparseTSWrapper()
        bs_dense_wrapper.plan(
            bs_B,
            bs_Sq,
            bs_Skv,
            bs_H,
            bs_H,
            bs_D,
            bs_q_block,
            bs_kv_block,
            device=device,
            use_block_sparse=False,
        )
        bs_dense_wrapper.run(bs_q, bs_k, bs_v, out=bs_out)

    with contextlib.suppress(Exception):
        bs_paged_wrapper = BlockSparsePagedTSWrapper()
        bs_paged_wrapper.plan(
            bs_B,
            bs_Sq,
            bs_Skv,
            bs_H,
            bs_H,
            bs_D,
            bs_q_block,
            bs_kv_block,
            bs_page_size,
            device=device,
            max_blocks_per_row=bs_topk,
            use_kv_valid_bits=True,
        )
        for bs_paged_cache in ((bs_k_cache, bs_v_cache), bs_combined_cache):
            bs_paged_wrapper.run(
                bs_q,
                bs_paged_cache,
                bs_block_tables,
                bs_seq_lens_kv,
                bs_block_indptr,
                bs_block_indices,
                kv_valid_bits=bs_valid_bits,
                out=bs_out,
            )
    # ── MLA paged decode (DeepSeek-V3 TP=8, h=16/ckv=512/kpe=64) ─────────────────
    mla_b, mla_h, ckv, kpe = 128, 16, 512, 64

    for mla_ps, mla_np in ((64, 32), (1, 2048)):
        total_mla = mla_b * mla_np
        mla_qo_indptr = torch.arange(mla_b + 1, dtype=torch.int32, device=device)
        mla_kv_indptr = (
            torch.arange(mla_b + 1, dtype=torch.int32, device=device) * mla_np
        )
        mla_kv_indices = torch.arange(total_mla, dtype=torch.int32, device=device)
        mla_kv_len = torch.full(
            (mla_b,), mla_np * mla_ps, dtype=torch.int32, device=device
        )

        ws_mla = torch.empty(WORKSPACE, dtype=torch.uint8, device=device)
        mla = BatchMLAPagedAttentionWrapper(ws_mla)
        mla.plan(
            mla_qo_indptr,
            mla_kv_indptr,
            mla_kv_indices,
            mla_kv_len,
            mla_h,
            ckv,
            kpe,
            mla_ps,
            causal=False,
            sm_scale=1.0 / (ckv**0.5),
            q_data_type=torch.bfloat16,
            kv_data_type=torch.bfloat16,
        )
        q_nope = torch.randn(mla_b, mla_h, ckv, dtype=torch.bfloat16, device=device)
        q_pe = torch.randn(mla_b, mla_h, kpe, dtype=torch.bfloat16, device=device)
        ckv_cache = torch.randn(
            total_mla, mla_ps, ckv, dtype=torch.bfloat16, device=device
        )
        kpe_cache = torch.randn(
            total_mla, mla_ps, kpe, dtype=torch.bfloat16, device=device
        )
        mla.run(q_nope, q_pe, ckv_cache, kpe_cache)

    # ── GDN prefill (Qwen3-Next TP=4, chunk prefill) ─────────────────────────────
    with contextlib.suppress(Exception):
        import flashinfer.gdn_prefill  # noqa: PLC0415

        gp_T, gp_H, gp_HV, gp_K = 256, 4, 8, 128
        cu_seqlens = torch.tensor(
            [0, 64, 128, 192, 256], dtype=torch.int64, device=device
        )
        gp_q = torch.randn(gp_T, gp_H, gp_K, dtype=torch.bfloat16, device=device)
        gp_k = torch.randn(gp_T, gp_H, gp_K, dtype=torch.bfloat16, device=device)
        gp_v = torch.randn(gp_T, gp_HV, gp_K, dtype=torch.bfloat16, device=device)
        flashinfer.gdn_prefill.chunk_gated_delta_rule(
            gp_q, gp_k, gp_v, cu_seqlens=cu_seqlens
        )

    # ── GDN raw gate fusion (trace-only; no optional cuDNN dependency) ───────────
    from flashinfer.trace.templates.gdn import gdn_prefill_trace

    flashinfer.gdn_prefill.chunk_gated_delta_rule.fi_trace(
        **gdn_prefill_trace(use_gate_in_kernel=True).init(
            total_seq_len=256, device=device
        ),
        backend="cudnn",
        save_dir=SAVE_DIR,
    )

    # ── GDN on a paged recurrent-state pool (trace-only) ─────────────────────────
    import flashinfer.gdn_paged
    from flashinfer.trace.templates.gdn import (
        gdn_decode_paged_trace,
        gdn_prefill_paged_trace,
    )

    flashinfer.gdn_paged.chunk_gated_delta_rule_paged.fi_trace(
        **gdn_prefill_paged_trace.init(total_seq_len=256, page_size=64, device=device),
        save_dir=SAVE_DIR,
    )
    flashinfer.gdn_paged.gated_delta_rule_decode_paged.fi_trace(
        **gdn_decode_paged_trace.init(batch_size=4, page_size=64, device=device),
        save_dir=SAVE_DIR,
    )

    # ── GDN-2 prefill (channel-wise gates, chunk prefill) ────────────────────────
    with contextlib.suppress(Exception):
        import flashinfer.gdn2_prefill  # noqa: PLC0415

        g2_T, g2_H, g2_HV, g2_K = 256, 4, 8, 128
        g2_cu_seqlens = torch.tensor(
            [0, 64, 128, 192, 256], dtype=torch.int64, device=device
        )
        g2_q = torch.randn(g2_T, g2_H, g2_K, dtype=torch.bfloat16, device=device)
        g2_k = torch.randn(g2_T, g2_H, g2_K, dtype=torch.bfloat16, device=device)
        g2_v = torch.randn(g2_T, g2_HV, g2_K, dtype=torch.bfloat16, device=device)
        g2_g = torch.rand(g2_T, g2_HV, g2_K, dtype=torch.float32, device=device)
        g2_beta = torch.rand(g2_T, g2_HV, g2_K, dtype=torch.bfloat16, device=device)
        g2_w = torch.rand(g2_T, g2_HV, g2_K, dtype=torch.bfloat16, device=device)
        flashinfer.gdn2_prefill.chunk_gated_delta_rule2(
            g2_q, g2_k, g2_v, g2_g, g2_beta, g2_w, cu_seqlens=g2_cu_seqlens
        )

    # ── GDP prefill (num_householder sub-token expansion, chunk prefill) ─────────
    with contextlib.suppress(Exception):
        import flashinfer.gdp_prefill  # noqa: PLC0415

        gp2_T, gp2_N, gp2_H, gp2_HV, gp2_K = 256, 2, 4, 8, 128
        gp2_cu_seqlens = torch.tensor(
            [0, 64, 128, 192, 256], dtype=torch.int64, device=device
        )
        gp2_q = torch.randn(gp2_T, gp2_H, gp2_K, dtype=torch.bfloat16, device=device)
        gp2_k = torch.randn(
            gp2_T * gp2_N, gp2_H, gp2_K, dtype=torch.bfloat16, device=device
        )
        gp2_v = torch.randn(
            gp2_T * gp2_N, gp2_HV, gp2_K, dtype=torch.bfloat16, device=device
        )
        gp2_g = torch.rand(gp2_T, gp2_HV, dtype=torch.float32, device=device)
        gp2_beta = torch.rand(gp2_T * gp2_N, gp2_HV, dtype=torch.float32, device=device)
        flashinfer.gdp_prefill.chunk_gated_delta_product(
            gp2_q,
            gp2_k,
            gp2_v,
            gp2_g,
            gp2_beta,
            gp2_N,
            cu_seqlens=gp2_cu_seqlens,
        )

    # ── GDP conv + replay speculative decode, T=4, H=8, both history layouts, and the
    #    standalone gated RMSNorm, 3-D and 2-D rows (SM100/SM103) ────────────────────
    # Suppressed like the GDP prefill example: without CuTe DSL (or on a compile failure)
    # the later examples still run.
    with contextlib.suppress(Exception):
        if flashinfer.utils.get_compute_capability(torch.device(device)) in (
            (10, 0),
            (10, 3),
        ):
            import flashinfer.gdp_conv_replay_decode as gdp_decode  # noqa: PLC0415

            for gdp_layout in ("banked", "canonical"):
                gdp_decode.gdp_conv_replay(
                    **gdp_decode.gdp_conv_replay.fi_init(
                        batch_size=8,
                        pool_size=16,
                        conv_lines=16,
                        hist_layout=gdp_layout,
                    )
                )
            gdp_decode.gdp_gated_rmsnorm(
                **gdp_decode.gdp_gated_rmsnorm.fi_init(num_tokens=32)
            )
            gdp_decode.gdp_gated_rmsnorm(
                **gdp_decode.gdp_gated_rmsnorm.fi_init(num_tokens=32, flat=True)
            )

    # ── GDN decode (Qwen3-Next TP=4, qk=4/v=8/d=128) ────────────────────────────
    B, H, HV, K = 4, 4, 8, 128
    q = torch.randn(B, 1, H, K, dtype=torch.bfloat16, device=device)
    k = torch.randn(B, 1, H, K, dtype=torch.bfloat16, device=device)
    v = torch.randn(B, 1, HV, K, dtype=torch.bfloat16, device=device)
    state = torch.zeros(B, HV, K, K, dtype=torch.float32, device=device)
    A_log = torch.zeros(HV, dtype=torch.float32, device=device)
    a = torch.zeros(B, 1, HV, dtype=torch.bfloat16, device=device)
    dt_bias = torch.zeros(HV, dtype=torch.float32, device=device)
    b_ = torch.zeros(B, 1, HV, dtype=torch.bfloat16, device=device)
    flashinfer.gdn_decode.gated_delta_rule_decode(q, k, v, state, A_log, a, dt_bias, b_)

    # ── GDN MTP (Qwen3-Next TP=4, spec_len=4) ────────────────────────────────────
    T_mtp, pool_size = 4, 8
    q_m = torch.randn(B, T_mtp, H, K, dtype=torch.bfloat16, device=device)
    k_m = torch.randn(B, T_mtp, H, K, dtype=torch.bfloat16, device=device)
    v_m = torch.randn(B, T_mtp, HV, K, dtype=torch.bfloat16, device=device)
    init_state = torch.zeros(pool_size, HV, K, K, dtype=torch.float32, device=device)
    init_idx = torch.arange(B, dtype=torch.int32, device=device)
    A_log_m = torch.zeros(HV, dtype=torch.float32, device=device)
    a_m = torch.zeros(B, T_mtp, HV, dtype=torch.bfloat16, device=device)
    dt_bias_m = torch.zeros(HV, dtype=torch.float32, device=device)
    b_m = torch.zeros(B, T_mtp, HV, dtype=torch.bfloat16, device=device)
    flashinfer.gdn_decode.gated_delta_rule_mtp(
        q_m, k_m, v_m, init_state, init_idx, A_log_m, a_m, dt_bias_m, b_m
    )

    # ── ReplaySSM accepted-prefix commit (SM100/SM103) ────────────────────────
    if torch.cuda.get_device_capability()[0] == 10:
        from flashinfer.trace.templates.gdn import gdn_replayssm_commit_trace

        flashinfer.gdn_decode.gated_delta_rule_replayssm_commit(
            **gdn_replayssm_commit_trace.init(device=device)
        )

    # ── GDN fused decode step (the registry's SM120 geometry, TP=1) ──────────────
    # Suppressed like the other optional-dependency examples: on a non-SM120 card
    # the op falls back to its composable path (which still traces), and the trace
    # is emitted before any kernel dispatch either way.
    with contextlib.suppress(Exception):
        from flashinfer.trace.templates.gdn import (  # noqa: PLC0415
            gdn_fused_decode_trace,
        )

        flashinfer.gdn_fused_decode_step(
            **gdn_fused_decode_trace.init(batch_size=4, num_pages=8, device=device)
        )

    # ── recurrent KDA decode with separate committed state ───────────────────────
    rk_B, rk_H, rk_HV, rk_D = 4, 8, 16, 128
    rk_q = torch.randn(rk_B, 1, rk_H, rk_D, dtype=torch.bfloat16, device=device)
    rk_k = torch.randn_like(rk_q)
    rk_v = torch.randn(rk_B, 1, rk_HV, rk_D, dtype=torch.bfloat16, device=device)
    rk_g = torch.randn_like(rk_v)
    rk_beta = torch.randn(rk_B, 1, rk_HV, dtype=torch.bfloat16, device=device)
    rk_state = torch.zeros(rk_B, rk_HV, rk_D, rk_D, dtype=torch.bfloat16, device=device)
    rk_source = torch.randn(
        rk_B + 2, rk_HV, rk_D, rk_D, dtype=torch.bfloat16, device=device
    )
    rk_source_indices = torch.arange(rk_B, dtype=torch.int32, device=device)
    flashinfer.recurrent_kda(
        rk_q,
        rk_k,
        rk_v,
        rk_g,
        rk_beta,
        initial_state=rk_state,
        initial_state_source=rk_source,
        initial_state_indices=rk_source_indices,
        beta_is_logit=True,
    )

    # ── AlphaMoE NVFP4 (SM100/SM103, pre-aligned route plan) ────────────────────
    # The trace is emitted before validation/JIT, so unsupported GPUs still dump
    # the definition while the actual call is suppressed.
    with contextlib.suppress(Exception):
        _am_M, _am_N, _am_K, _am_E, _am_topk, _am_bm = 8, 256, 256, 4, 2, 8
        _am_x = torch.zeros(_am_M, _am_K // 2, dtype=torch.uint8, device=device)
        _am_x_sf = torch.ones(
            _am_M, _am_K // 16, dtype=torch.float8_e4m3fn, device=device
        )
        _am_w1 = torch.zeros(_am_E, _am_N, _am_K // 2, dtype=torch.uint8, device=device)
        _am_w1_sf = torch.ones(
            _am_E,
            _am_N,
            _am_K // 16,
            dtype=torch.float8_e4m3fn,
            device=device,
        )
        _am_w2 = torch.zeros(_am_E, _am_K, _am_N // 4, dtype=torch.uint8, device=device)
        _am_w2_sf = torch.ones(
            _am_E,
            _am_K,
            _am_N // 32,
            dtype=torch.float8_e4m3fn,
            device=device,
        )
        _am_sorted = torch.zeros(48, dtype=torch.int32, device=device)
        _am_experts = torch.zeros(6, dtype=torch.int32, device=device)
        _am_gate_scale = torch.ones(_am_E, dtype=torch.float32, device=device)
        _am_up_scale = torch.ones(_am_E, dtype=torch.float32, device=device)
        _am_down_scale = torch.ones(_am_E, dtype=torch.float32, device=device)
        _am_extent = torch.zeros(1, dtype=torch.int32, device=device)
        _am_weights = torch.zeros(_am_M, _am_topk, dtype=torch.float32, device=device)
        _am_out = torch.zeros(_am_M, _am_K, dtype=torch.bfloat16, device=device)
        flashinfer.fused_moe.alphamoe_nvfp4_aligned_moe(
            _am_x,
            _am_x_sf,
            _am_w1,
            _am_w1_sf,
            _am_w2,
            _am_w2_sf,
            _am_gate_scale,
            _am_up_scale,
            _am_down_scale,
            _am_sorted,
            _am_experts,
            _am_extent,
            _am_weights,
            _am_out,
            _am_topk,
            _am_bm,
            2.5,
        )

    # ── serving-native packed Kimi K3 KDA decode ────────────────────────────────
    # The trace is emitted before the exact-SM kernel is loaded, so suppressing an
    # unsupported-device/JIT error still leaves a useful definition JSON.
    with contextlib.suppress(Exception):
        pk_B, pk_H, pk_D = 4, 12, 128
        pk_hidden = pk_H * pk_D
        pk_mixed_qkv = torch.randn(
            pk_B, 3 * pk_hidden, dtype=torch.bfloat16, device=device
        )
        pk_raw_gate = torch.randn(pk_B, pk_hidden, dtype=torch.bfloat16, device=device)
        pk_raw_beta = torch.randn(pk_B, pk_H, dtype=torch.bfloat16, device=device)
        pk_A_log = torch.randn(pk_H, dtype=torch.float32, device=device)
        pk_dt_bias = torch.randn(pk_hidden, dtype=torch.float32, device=device)
        pk_state = torch.zeros(
            pk_B, pk_H, pk_D, pk_D, dtype=torch.bfloat16, device=device
        )
        pk_indices = torch.arange(pk_B, dtype=torch.int32, device=device)
        pk_output = torch.empty(
            pk_B, 1, pk_H, pk_D, dtype=torch.bfloat16, device=device
        )
        flashinfer.packed_kda_decode(
            pk_mixed_qkv,
            pk_raw_gate,
            pk_raw_beta,
            pk_A_log,
            pk_dt_bias,
            pk_state,
            pk_indices,
            output=pk_output,
        )

    # ── fused Kimi K3 KDA decode (conv + recurrence + gated RMSNorm) ────────────
    fk_N, fk_H, fk_D = 4, 12, 128
    fk_hidden = fk_H * fk_D
    fk_x = torch.randn(fk_N, 3 * fk_hidden, dtype=torch.bfloat16, device=device)
    fk_weight = torch.randn(3, 4, fk_hidden, dtype=torch.float32, device=device)
    fk_conv_storage = torch.zeros(
        fk_N + 1, 3 * fk_hidden, 3, dtype=torch.bfloat16, device=device
    )
    fk_conv_state = fk_conv_storage.transpose(1, 2).contiguous().transpose(1, 2)
    fk_raw_gate = torch.randn(1, fk_N, fk_H, fk_D, dtype=torch.bfloat16, device=device)
    fk_raw_beta = torch.randn(1, fk_N, fk_H, dtype=torch.bfloat16, device=device)
    fk_A_log = torch.randn(fk_H, dtype=torch.float32, device=device)
    fk_dt_bias = torch.randn(fk_hidden, dtype=torch.float32, device=device)
    fk_indices = torch.arange(fk_N, 0, -1, dtype=torch.int32, device=device)
    fk_state = torch.zeros(
        fk_N + 1, fk_H, fk_D, fk_D, dtype=torch.float32, device=device
    )
    fk_output_gate = torch.randn(fk_N, fk_H, fk_D, dtype=torch.bfloat16, device=device)
    fk_norm_weight = torch.randn(fk_D, dtype=torch.float32, device=device)
    flashinfer.kda_decode.fused_kda_decode(
        fk_x,
        fk_weight,
        fk_conv_state,
        fk_raw_gate,
        fk_raw_beta,
        fk_A_log,
        fk_dt_bias,
        fk_indices,
        fk_state,
        fk_output_gate,
        fk_norm_weight,
    )

    # ── packed fused Kimi K3 speculative decode (conv + KDA + gated RMSNorm) ────
    # T>1 packed decode is SM10x-only.
    if torch.cuda.get_device_capability(device)[0] == 10:
        fkp_N, fkp_T = 2, 3
        fkp_rows = fkp_N * fkp_T
        fkp_slots = fkp_rows + 1
        fkp_x = torch.randn(
            fkp_rows, 3 * fk_hidden, dtype=torch.bfloat16, device=device
        )
        fkp_conv_storage = torch.zeros(
            fkp_slots, fkp_T + 2, 3 * fk_hidden, dtype=torch.bfloat16, device=device
        )
        fkp_conv_state = fkp_conv_storage.transpose(1, 2)
        fkp_raw_gate = torch.randn(
            1, fkp_rows, fk_H, fk_D, dtype=torch.bfloat16, device=device
        )
        fkp_raw_beta = torch.randn(
            1, fkp_rows, fk_H, dtype=torch.bfloat16, device=device
        )
        fkp_indices = torch.arange(
            fkp_rows, 0, -1, dtype=torch.int32, device=device
        ).reshape(fkp_N, fkp_T)
        fkp_query_start = torch.arange(
            0, fkp_rows + 1, fkp_T, dtype=torch.int32, device=device
        )
        fkp_accepted = torch.ones(fkp_N, dtype=torch.int32, device=device)
        fkp_state = torch.zeros(
            fkp_slots, fk_H, fk_D, fk_D, dtype=torch.float32, device=device
        )
        fkp_output_gate = torch.randn(
            fkp_rows, fk_H, fk_D, dtype=torch.bfloat16, device=device
        )
        flashinfer.kda_decode.packed_fused_kda_decode(
            fkp_x,
            fk_weight,
            fkp_conv_state,
            fkp_raw_gate,
            fkp_raw_beta,
            fk_A_log,
            fk_dt_bias,
            fkp_indices,
            fkp_state,
            fkp_output_gate,
            fk_norm_weight,
            query_start_loc=fkp_query_start,
            num_accepted_tokens=fkp_accepted,
        )
    else:
        print("Skipping packed fused KDA example: requires SM10x")

    # ── AlphaMoE fused router (SM100/SM103) ──────────────────────────────────────
    _alpha_router_logits = torch.randn(32, 512, dtype=torch.float32, device=device)
    _alpha_router_cc = torch.cuda.get_device_capability(device)
    if (
        _alpha_router_cc in {(10, 0), (10, 3)}
        and is_sm100a_supported(torch.device(device))
        and is_cuda_version_at_least("12.9" if _alpha_router_cc == (10, 3) else "12.8")
    ):
        flashinfer.fused_moe.alphamoe_fused_router(
            _alpha_router_logits,
            top_k=8,
            block_m=16,
            has_shared_expert=False,
        )
    else:
        flashinfer.fused_moe.alphamoe_fused_router.fi_trace(
            logits=_alpha_router_logits,
            top_k=8,
            block_m=16,
            has_shared_expert=False,
            save_dir=SAVE_DIR,
        )

    # ── mono_moe / monomoe (Qwen3.5-35B block-FP8 MonoMoe kernel, SM90a) ────────────
    # Fixed shape: E=256, N(intermediate)=512, K(hidden)=2048, BS<=8 tokens.
    # Routing is fused in-kernel from router_logits.  SM90a-only and JIT-built,
    # so wrapped in suppress(): the trace JSON dumps before the kernel launches,
    # so the definition file appears even when the kernel can't run here.
    with contextlib.suppress(Exception):
        _mm_E, _mm_N, _mm_K, _mm_M = 256, 512, 2048, 8
        _mm_BLK = 128
        _mm_act = torch.randn(_mm_M, _mm_K, dtype=torch.bfloat16, device=device)
        _mm_logits = torch.randn(_mm_M, _mm_E, dtype=torch.bfloat16, device=device)
        _mm_w13 = torch.zeros(
            _mm_E, 2 * _mm_N, _mm_K, dtype=torch.float8_e4m3fn, device=device
        )
        _mm_s13 = torch.ones(
            _mm_E,
            (2 * _mm_N) // _mm_BLK,
            _mm_K // _mm_BLK,
            dtype=torch.float32,
            device=device,
        )
        _mm_w2 = torch.zeros(
            _mm_E, _mm_K, _mm_N, dtype=torch.float8_e4m3fn, device=device
        )
        _mm_s2 = torch.ones(
            _mm_E,
            _mm_K // _mm_BLK,
            _mm_N // _mm_BLK,
            dtype=torch.float32,
            device=device,
        )
        flashinfer.fused_moe.mono_moe(
            _mm_act,
            _mm_logits,
            _mm_w13,
            _mm_s13,
            _mm_w2,
            _mm_s2,
            top_k=8,
            scoring_func="softmax",
            renormalize=True,
        )

    # ── CuTe-DSL NVFP4 routing weights before FC2 ──────────────────────────────
    # This call reuses ClampedRelu2's runtime clamp tensor and rounds each
    # activation stage to BF16 before quantizing the weighted GEMM2 input.
    with contextlib.suppress(Exception):
        from flashinfer.cute_dsl.utils import convert_sf_to_mma_layout
        from flashinfer.tllm_enums import ActivationType

        _pre_T, _pre_H, _pre_I, _pre_E, _pre_K = 17, 768, 4096, 3, 2

        def _pre_sf(rows, width):
            scales = (
                torch.ones((_pre_E * rows, width // 16), device=device)
                .to(torch.float8_e4m3fn)
                .view(torch.uint8)
            )
            return convert_sf_to_mma_layout(scales, rows, width, num_groups=_pre_E)

        _pre_output = flashinfer.cute_dsl_fused_moe(
            x=torch.zeros((_pre_T, _pre_H // 2), dtype=torch.uint8, device=device),
            x_sf=torch.ones((_pre_T, _pre_H // 16), device=device)
            .to(torch.float8_e4m3fn)
            .view(torch.uint8),
            token_selected_experts=(
                torch.arange(_pre_T * _pre_K, device=device).reshape(_pre_T, _pre_K)
                % _pre_E
            ).int(),
            token_final_scales=torch.full((_pre_T, _pre_K), 0.5, device=device),
            w1_weight=torch.zeros(
                (_pre_E, _pre_I, _pre_H // 2), dtype=torch.uint8, device=device
            ),
            w1_weight_sf=_pre_sf(_pre_I, _pre_H),
            w1_alpha=torch.ones(_pre_E, device=device),
            fc2_input_scale=torch.ones(1, device=device),
            w2_weight=torch.zeros(
                (_pre_E, _pre_H, _pre_I // 2), dtype=torch.uint8, device=device
            ),
            w2_weight_sf=_pre_sf(_pre_H, _pre_I),
            w2_alpha=torch.ones(_pre_E, device=device),
            num_experts=_pre_E,
            top_k=_pre_K,
            activation_type=ActivationType.ClampedRelu2.value,
            clamped_relu2_limit=torch.tensor([16.0], device=device),
            routing_weights_before_fc2=True,
        )

    # ── SM90 CuTe-DSL fused MoE (Qwen3-30B-A3B: E=128, topk=8, h=2048, i=768) ───
    # Unquantized bf16, pre-routed. SM90-only and JIT-built, so wrapped in
    # suppress(): the trace JSON dumps before the kernel launches, so the
    # definition files appear even when the kernel can't run here.
    with contextlib.suppress(Exception):
        _s9_T, _s9_H, _s9_I, _s9_E, _s9_K = 128, 2048, 768, 128, 8
        _s9_x = torch.randn(_s9_T, _s9_H, dtype=torch.bfloat16, device=device)
        _s9_w13 = torch.randn(
            _s9_E, 2 * _s9_I, _s9_H, dtype=torch.bfloat16, device=device
        )
        _s9_w2 = torch.randn(_s9_E, _s9_H, _s9_I, dtype=torch.bfloat16, device=device)
        _s9_scores = torch.rand(_s9_T, _s9_E, device=device)
        _s9_wt, _s9_ids = torch.topk(_s9_scores, _s9_K, dim=-1)
        _s9_scales = (_s9_wt / _s9_wt.sum(dim=-1, keepdim=True)).float()
        # Frameworks repack [gate; up]-concatenated w13 into the kernel's
        # 32-column up/gate interleave once at weight load.
        _s9_w1 = (
            torch.stack(
                (
                    _s9_w13[:, _s9_I:].reshape(_s9_E, _s9_I // 32, 32, _s9_H),
                    _s9_w13[:, :_s9_I].reshape(_s9_E, _s9_I // 32, 32, _s9_H),
                ),
                dim=2,
            )
            .reshape(_s9_E, 2 * _s9_I, _s9_H)
            .contiguous()
        )
        flashinfer.fused_moe.cute_dsl_fused_moe_bf16(
            _s9_x,
            _s9_ids.to(torch.int32),
            _s9_scales,
            _s9_w1,
            _s9_w2,
            num_experts=_s9_E,
            top_k=_s9_K,
        )

    # ── BF16 multi-head latent MoE ────────────────────────────────────────────
    _mh_arch = torch.cuda.get_device_capability(device)[0]
    if _mh_arch == 9 or (
        _mh_arch == 12 and importlib.util.find_spec("triton") is not None
    ):
        from flashinfer.fused_moe.multi_head_latent_moe import (
            multi_head_latent_moe,
            prepare_multi_head_latent_moe_weights,
        )

        if _mh_arch == 12:
            _mh_t, _mh_h, _mh_e, _mh_d, _mh_i = 128, 2, 8, 512, 2048
        else:
            _mh_t, _mh_h, _mh_e, _mh_d, _mh_i = 128, 8, 32, 256, 128
        _mh_g = _mh_h * _mh_e
        _mh_weight = prepare_multi_head_latent_moe_weights(
            torch.randn(_mh_g, _mh_d, _mh_i, device=device, dtype=torch.bfloat16),
            torch.randn(_mh_g, _mh_d, _mh_i, device=device, dtype=torch.bfloat16),
            torch.randn(_mh_g, _mh_i, _mh_d, device=device, dtype=torch.bfloat16),
            torch.randn(_mh_h, _mh_e, _mh_d, device=device),
        )
        _mh_x = torch.randn(_mh_t, _mh_h, _mh_d, device=device, dtype=torch.bfloat16)
        _mh_bias = torch.zeros(_mh_h, _mh_e, device=device)
        multi_head_latent_moe(_mh_x, _mh_weight, _mh_bias, top_k=4)

    # ── MoE FP8 (256 experts, 32 local, h=7168, i=2048) ─────────────────────────
    # routing_method_type: 0=Default, 1=Renormalize, 2=DeepSeekV3,
    #                      3=Llama4,   4=RenormalizeNaive, 5=TopK
    T_moe, H_moe, I_moe, E_tot, E_loc, BS = 128, 7168, 2048, 256, 32, 128
    routing_logits = torch.randn(T_moe, E_tot, dtype=torch.float32, device=device)
    routing_bias = torch.zeros(E_tot, dtype=torch.bfloat16, device=device)
    hs = torch.zeros(T_moe, H_moe, dtype=torch.float8_e4m3fn, device=device)
    hs_scale = torch.ones(H_moe // BS, T_moe, dtype=torch.float32, device=device)
    w1 = torch.zeros(E_loc, 2 * I_moe, H_moe, dtype=torch.float8_e4m3fn, device=device)
    w1s = torch.ones(
        E_loc, (2 * I_moe) // BS, H_moe // BS, dtype=torch.float32, device=device
    )
    w2 = torch.zeros(E_loc, H_moe, I_moe, dtype=torch.float8_e4m3fn, device=device)
    w2s = torch.ones(
        E_loc, H_moe // BS, I_moe // BS, dtype=torch.float32, device=device
    )
    _moe_common = dict(
        num_experts=E_tot,
        intermediate_size=I_moe,
        local_expert_offset=0,
        local_num_experts=E_loc,
        routed_scaling_factor=2.5,
    )
    _moe_args = (routing_logits, routing_bias, hs, hs_scale, w1, w1s, w2, w2s)

    # Each routing type in its own try/except so a GPU-support failure on one
    # variant does not prevent the remaining traces from being dumped.

    # 0: Default routing (Softmax -> TopK)
    with contextlib.suppress(Exception):
        flashinfer.fused_moe.trtllm_fp8_block_scale_moe(
            *_moe_args,
            top_k=8,
            n_group=None,
            topk_group=None,
            routing_method_type=0,
            **_moe_common,
        )

    # 1: Renormalize routing (TopK -> Softmax)
    with contextlib.suppress(Exception):
        flashinfer.fused_moe.trtllm_fp8_block_scale_moe(
            *_moe_args,
            top_k=8,
            n_group=None,
            topk_group=None,
            routing_method_type=1,
            **_moe_common,
        )

    # 2: DeepSeekV3 routing (Sigmoid -> group selection -> top_k=8)
    with contextlib.suppress(Exception):
        flashinfer.fused_moe.trtllm_fp8_block_scale_moe(
            *_moe_args,
            top_k=8,
            n_group=8,
            topk_group=4,
            routing_method_type=2,
            **_moe_common,
        )

    # 3: Llama4 routing (Top1 -> Sigmoid)
    with contextlib.suppress(Exception):
        flashinfer.fused_moe.trtllm_fp8_block_scale_moe(
            *_moe_args,
            top_k=1,
            n_group=None,
            topk_group=None,
            routing_method_type=3,
            **_moe_common,
        )

    # 4: RenormalizeNaive routing (Softmax -> TopK -> Renormalize)
    with contextlib.suppress(Exception):
        flashinfer.fused_moe.trtllm_fp8_block_scale_moe(
            *_moe_args,
            top_k=8,
            n_group=None,
            topk_group=None,
            routing_method_type=4,
            **_moe_common,
        )

    # 5: TopK routing (plain TopK, no normalisation)
    with contextlib.suppress(Exception):
        flashinfer.fused_moe.trtllm_fp8_block_scale_moe(
            *_moe_args,
            top_k=8,
            n_group=None,
            topk_group=None,
            routing_method_type=5,
            **_moe_common,
        )

    # 2 + fused shared experts: DeepSeekV3 routing with S=1.
    # Needs its own tensors rather than reusing _moe_args: fused shared experts
    # require the full routed expert set on this rank (local_num_experts ==
    # num_experts), whereas the block above is EP-sharded (E_loc=32, E_tot=256).
    # The expert-major tensors carry E + S rows while local_num_experts stays
    # routed-only.
    _S_fused = 1
    _E_shared = 32
    _rows_shared = _E_shared + _S_fused
    _sh_logits = torch.randn(T_moe, _E_shared, dtype=torch.float32, device=device)
    _sh_bias = torch.zeros(_E_shared, dtype=torch.bfloat16, device=device)
    _sh_w1 = torch.zeros(
        _rows_shared, 2 * I_moe, H_moe, dtype=torch.float8_e4m3fn, device=device
    )
    _sh_w1s = torch.ones(
        _rows_shared, (2 * I_moe) // BS, H_moe // BS, dtype=torch.float32, device=device
    )
    _sh_w2 = torch.zeros(
        _rows_shared, H_moe, I_moe, dtype=torch.float8_e4m3fn, device=device
    )
    _sh_w2s = torch.ones(
        _rows_shared, H_moe // BS, I_moe // BS, dtype=torch.float32, device=device
    )
    with contextlib.suppress(Exception):
        flashinfer.fused_moe.trtllm_fp8_block_scale_moe(
            _sh_logits,
            _sh_bias,
            hs,
            hs_scale,
            _sh_w1,
            _sh_w1s,
            _sh_w2,
            _sh_w2s,
            num_experts=_E_shared,
            intermediate_size=I_moe,
            local_expert_offset=0,
            local_num_experts=_E_shared,
            routed_scaling_factor=2.5,
            top_k=8,
            n_group=8,
            topk_group=4,
            routing_method_type=2,
            num_fused_shared_experts=_S_fused,
        )

    # ── Standalone trtllm-gen routing stage (SM100/SM103/SM120/SM121) ───────────
    # Same routing kernels the fused MoE launchers run before their GEMMs, exposed
    # on their own. Reuses the DeepSeek-V3-shaped logits from the MoE block above.
    with contextlib.suppress(Exception):
        flashinfer.fused_moe.trtllm_gen_routing(
            routing_logits,
            None,
            flashinfer.RoutingMethodType.Renormalize,
            8,
            tile_tokens_dim=8,
            local_num_experts=E_tot,
        )

    # ── Routed MoE FP8 per-tensor scale (packed expert ids + weights) ────────────
    _routed_topk_ids = (
        torch.arange(T_moe * 8, dtype=torch.int32, device=device).reshape(T_moe, 8)
        % E_loc
    )
    _routed_topk_weights = torch.full(
        (T_moe, 8), 1.0 / 8.0, dtype=torch.bfloat16, device=device
    )
    _routed_packed_topk = (_routed_topk_ids << 16) | _routed_topk_weights.view(
        torch.int16
    ).to(torch.int32)
    _routed_scales = torch.ones(E_loc, dtype=torch.float32, device=device)
    with contextlib.suppress(Exception):
        flashinfer.fused_moe.trtllm_fp8_per_tensor_scale_routed_moe(
            topk_ids=_routed_packed_topk,
            routing_bias=None,
            hidden_states=hs,
            gemm1_weights=w1,
            output1_scales_scalar=_routed_scales,
            output1_scales_gate_scalar=_routed_scales,
            gemm2_weights=w2,
            output2_scales_scalar=_routed_scales,
            num_experts=E_tot,
            top_k=8,
            n_group=None,
            topk_group=None,
            intermediate_size=I_moe,
            local_expert_offset=0,
            local_num_experts=E_loc,
            routed_scaling_factor=None,
            use_routing_scales_on_input=False,
            routing_method_type=1,
        )

    # ── MoE FP4 (NvFP4, 256 experts, 32 local, h=7168, i=2048) ──────────────────
    # routing_method_type: 0=Default, 1=Renormalize, 2=DeepSeekV3,
    #                      3=Llama4,   4=RenormalizeNaive, 5=TopK
    # NvFP4: block_size=16; hidden_states packed as [T, H//2] uint8,
    #        scale as [T, H//16] float8.
    try:
        import flashinfer
        from flashinfer import fp4_quantize

        T_fp4, H_fp4, I_fp4, E_tot_fp4, E_loc_fp4 = 128, 7168, 2048, 256, 32
        SF_VEC = 16

        routing_logits_fp4 = torch.randn(
            T_fp4, E_tot_fp4, dtype=torch.bfloat16, device=device
        )
        hs_bf16 = torch.randn(T_fp4, H_fp4, dtype=torch.bfloat16, device=device) * 0.1
        hs_fp4, hs_fp4_scale = fp4_quantize(
            hs_bf16,
            torch.tensor([448.0 * 6.0], device=device),
            sf_vec_size=SF_VEC,
            sf_use_ue8m0=False,
            is_sf_swizzled_layout=False,
        )
        hs_fp4_scale = hs_fp4_scale.view(torch.float8_e4m3fn).reshape(T_fp4, -1)

        w13_bf16 = (
            torch.randn(
                E_loc_fp4, 2 * I_fp4, H_fp4, dtype=torch.bfloat16, device=device
            )
            * 0.1
        )
        w13_fp4, w13_fp4_scale = fp4_quantize(
            w13_bf16,
            torch.tensor([448.0 * 6.0], device=device),
            sf_vec_size=SF_VEC,
            sf_use_ue8m0=False,
        )
        w13_fp4_scale = w13_fp4_scale.view(torch.float8_e4m3fn).reshape(
            E_loc_fp4, 2 * I_fp4, -1
        )
        w2_bf16 = (
            torch.randn(E_loc_fp4, H_fp4, I_fp4, dtype=torch.bfloat16, device=device)
            * 0.1
        )
        w2_fp4, w2_fp4_scale = fp4_quantize(
            w2_bf16,
            torch.tensor([448.0 * 6.0], device=device),
            sf_vec_size=SF_VEC,
            sf_use_ue8m0=False,
        )
        w2_fp4_scale = w2_fp4_scale.view(torch.float8_e4m3fn).reshape(
            E_loc_fp4, H_fp4, -1
        )

        scale_val = 1.0 / 448.0 / 6.0
        out1_scale = torch.full((E_loc_fp4,), scale_val**2, device=device)
        out1_gate_scale = torch.full((E_loc_fp4,), scale_val**2, device=device)
        out2_scale = torch.full((E_loc_fp4,), scale_val**2, device=device)

        _fp4_moe_common = dict(
            num_experts=E_tot_fp4,
            intermediate_size=I_fp4,
            local_expert_offset=0,
            local_num_experts=E_loc_fp4,
            routed_scaling_factor=None,
        )
        _fp4_moe_args = (
            routing_logits_fp4,
            None,  # routing_bias
            hs_fp4,
            hs_fp4_scale,
            w13_fp4,
            w13_fp4_scale,
            None,  # gemm1_bias
            None,  # gemm1_alpha
            None,  # gemm1_beta
            None,  # gemm1_clamp_limit
            w2_fp4,
            w2_fp4_scale,
            None,  # gemm2_bias
            out1_scale,
            out1_gate_scale,
            out2_scale,
        )
    except Exception:
        _fp4_moe_args = None  # fp4_quantize unavailable

    if _fp4_moe_args is not None:
        # 0: Default routing (Softmax -> TopK)
        with contextlib.suppress(Exception):
            flashinfer.fused_moe.trtllm_fp4_block_scale_moe(
                *_fp4_moe_args,
                top_k=8,
                n_group=None,
                topk_group=None,
                routing_method_type=0,
                **_fp4_moe_common,
            )

        # 1: Renormalize routing (TopK -> Softmax)
        with contextlib.suppress(Exception):
            flashinfer.fused_moe.trtllm_fp4_block_scale_moe(
                *_fp4_moe_args,
                top_k=8,
                n_group=None,
                topk_group=None,
                routing_method_type=1,
                **_fp4_moe_common,
            )

        # 2: DeepSeekV3 routing (Sigmoid -> group selection -> top_k=8)
        with contextlib.suppress(Exception):
            flashinfer.fused_moe.trtllm_fp4_block_scale_moe(
                *_fp4_moe_args,
                top_k=8,
                n_group=8,
                topk_group=4,
                routing_method_type=2,
                **_fp4_moe_common,
            )

        # DeepSeekV3 with one fused shared expert. Use a compact all-local shape:
        # routed E=32 and physical weight rows E+S=33.
        with contextlib.suppress(Exception):
            _T, _H, _I, _E, _S = 8, 256, 128, 32, 1
            _rows = _E + _S
            _x = torch.randn(_T, _H, dtype=torch.bfloat16, device=device)
            _xq, _xsf = fp4_quantize(
                _x,
                torch.ones(1, device=device),
                sf_vec_size=16,
                sf_use_ue8m0=False,
                is_sf_swizzled_layout=False,
            )
            _xsf = _xsf.view(torch.float8_e4m3fn).reshape(_T, -1)
            _w1 = torch.randn(_rows, 2 * _I, _H, dtype=torch.bfloat16, device=device)
            _w1q, _w1sf = fp4_quantize(
                _w1,
                torch.ones(1, device=device),
                sf_vec_size=16,
                sf_use_ue8m0=False,
            )
            _w1sf = _w1sf.view(torch.float8_e4m3fn).reshape(_rows, 2 * _I, -1)
            _w2 = torch.randn(_rows, _H, _I, dtype=torch.bfloat16, device=device)
            _w2q, _w2sf = fp4_quantize(
                _w2,
                torch.ones(1, device=device),
                sf_vec_size=16,
                sf_use_ue8m0=False,
            )
            _w2sf = _w2sf.view(torch.float8_e4m3fn).reshape(_rows, _H, -1)
            _ones = torch.ones(_rows, dtype=torch.float32, device=device)
            flashinfer.fused_moe.trtllm_fp4_block_scale_moe(
                routing_logits=torch.randn(_T, _E, dtype=torch.bfloat16, device=device),
                routing_bias=torch.zeros(_E, dtype=torch.bfloat16, device=device),
                hidden_states=_xq,
                hidden_states_scale=_xsf,
                gemm1_weights=_w1q,
                gemm1_weights_scale=_w1sf,
                gemm1_bias=None,
                gemm1_alpha=_ones,
                gemm1_beta=None,
                gemm1_clamp_limit=None,
                gemm2_weights=_w2q,
                gemm2_weights_scale=_w2sf,
                gemm2_bias=None,
                output1_scale_scalar=_ones,
                output1_scale_gate_scalar=_ones,
                output2_scale_scalar=_ones,
                num_experts=_E,
                top_k=8,
                n_group=8,
                topk_group=4,
                intermediate_size=_I,
                local_expert_offset=0,
                local_num_experts=_E,
                routed_scaling_factor=2.5,
                routing_method_type=2,
                num_fused_shared_experts=_S,
            )

        # 3: Llama4 routing (Top1 -> Sigmoid)
        with contextlib.suppress(Exception):
            flashinfer.fused_moe.trtllm_fp4_block_scale_moe(
                *_fp4_moe_args,
                top_k=1,
                n_group=None,
                topk_group=None,
                routing_method_type=3,
                **_fp4_moe_common,
            )

        # 4: RenormalizeNaive routing (Softmax -> TopK -> Renormalize)
        with contextlib.suppress(Exception):
            flashinfer.fused_moe.trtllm_fp4_block_scale_moe(
                *_fp4_moe_args,
                top_k=8,
                n_group=None,
                topk_group=None,
                routing_method_type=4,
                **_fp4_moe_common,
            )

        # 5: TopK routing (plain TopK, no normalisation)
        with contextlib.suppress(Exception):
            flashinfer.fused_moe.trtllm_fp4_block_scale_moe(
                *_fp4_moe_args,
                top_k=8,
                n_group=None,
                topk_group=None,
                routing_method_type=5,
                **_fp4_moe_common,
            )

    # ── PrimsTS MoE public APIs ──────────────────────────────────────────────────
    # Use the H=1024, I=512, E=8, top-k=2 shape covered by the routed PrimsTS MoE
    # tests. Explicit fi_trace calls exercise all seven decorators without loading
    # the backend kernels; their distinct shape vector avoids colliding with the
    # H=7168 TRT-LLM definitions above even though both backends share templates.
    _pts_moe_T, _pts_moe_H, _pts_moe_I = 32, 1024, 512
    _pts_moe_E, _pts_moe_K = 8, 2
    _pts_moe_logits = torch.empty(
        _pts_moe_T, _pts_moe_E, dtype=torch.bfloat16, device=device
    )
    _pts_moe_bias = torch.empty(_pts_moe_E, dtype=torch.bfloat16, device=device)
    _pts_moe_hidden_bf16 = torch.empty(
        _pts_moe_T, _pts_moe_H, dtype=torch.bfloat16, device=device
    )
    _pts_moe_w1_bf16 = torch.empty(
        _pts_moe_E,
        2 * _pts_moe_I,
        _pts_moe_H,
        dtype=torch.bfloat16,
        device=device,
    )
    _pts_moe_w2_bf16 = torch.empty(
        _pts_moe_E,
        _pts_moe_H,
        _pts_moe_I,
        dtype=torch.bfloat16,
        device=device,
    )
    _pts_moe_topk_ids = (
        torch.arange(_pts_moe_T * _pts_moe_K, dtype=torch.int32, device=device).reshape(
            _pts_moe_T, _pts_moe_K
        )
        % _pts_moe_E
    )
    _pts_moe_topk_weights = torch.full(
        (_pts_moe_T, _pts_moe_K),
        1.0 / _pts_moe_K,
        dtype=torch.bfloat16,
        device=device,
    )
    _pts_moe_packed_topk = (_pts_moe_topk_ids << 16) | _pts_moe_topk_weights.view(
        torch.int16
    ).to(torch.int32)
    _pts_moe_common = dict(
        num_experts=_pts_moe_E,
        top_k=_pts_moe_K,
        n_group=None,
        topk_group=None,
        intermediate_size=_pts_moe_I,
        local_expert_offset=0,
        local_num_experts=_pts_moe_E,
        routed_scaling_factor=None,
        routing_method_type=1,
    )

    flashinfer.prims_ts_bf16_moe.fi_trace(
        routing_logits=_pts_moe_logits,
        routing_bias=_pts_moe_bias,
        hidden_states=_pts_moe_hidden_bf16,
        gemm1_weights=_pts_moe_w1_bf16,
        gemm2_weights=_pts_moe_w2_bf16,
        **_pts_moe_common,
    )
    flashinfer.prims_ts_bf16_routed_moe.fi_trace(
        topk_ids=_pts_moe_packed_topk,
        hidden_states=_pts_moe_hidden_bf16,
        gemm1_weights=_pts_moe_w1_bf16,
        gemm2_weights=_pts_moe_w2_bf16,
        **_pts_moe_common,
    )

    _pts_moe_hidden_fp8 = torch.empty(
        _pts_moe_T, _pts_moe_H, dtype=torch.float8_e4m3fn, device=device
    )
    _pts_moe_w1_fp8 = torch.empty_like(_pts_moe_w1_bf16, dtype=torch.float8_e4m3fn)
    _pts_moe_w2_fp8 = torch.empty_like(_pts_moe_w2_bf16, dtype=torch.float8_e4m3fn)
    _pts_moe_tensor_scales = torch.ones(_pts_moe_E, dtype=torch.float32, device=device)
    flashinfer.prims_ts_fp8_per_tensor_scale_moe.fi_trace(
        routing_logits=_pts_moe_logits,
        routing_bias=_pts_moe_bias,
        hidden_states=_pts_moe_hidden_fp8,
        gemm1_weights=_pts_moe_w1_fp8,
        output1_scales_scalar=_pts_moe_tensor_scales,
        output1_scales_gate_scalar=_pts_moe_tensor_scales,
        gemm2_weights=_pts_moe_w2_fp8,
        output2_scales_scalar=_pts_moe_tensor_scales,
        use_routing_scales_on_input=False,
        **_pts_moe_common,
    )

    _pts_moe_hidden_fp8_scale = torch.ones(
        _pts_moe_H // 128, _pts_moe_T, dtype=torch.float32, device=device
    )
    _pts_moe_w1_fp8_scale = torch.ones(
        _pts_moe_E,
        (2 * _pts_moe_I) // 128,
        _pts_moe_H // 128,
        dtype=torch.float32,
        device=device,
    )
    _pts_moe_w2_fp8_scale = torch.ones(
        _pts_moe_E,
        _pts_moe_H // 128,
        _pts_moe_I // 128,
        dtype=torch.float32,
        device=device,
    )
    _pts_moe_fp8_block_common = dict(
        routing_bias=_pts_moe_bias,
        hidden_states=_pts_moe_hidden_fp8,
        hidden_states_scale=_pts_moe_hidden_fp8_scale,
        gemm1_weights=_pts_moe_w1_fp8,
        gemm1_weights_scale=_pts_moe_w1_fp8_scale,
        gemm2_weights=_pts_moe_w2_fp8,
        gemm2_weights_scale=_pts_moe_w2_fp8_scale,
        **_pts_moe_common,
    )
    flashinfer.prims_ts_fp8_block_scale_moe.fi_trace(
        routing_logits=_pts_moe_logits,
        **_pts_moe_fp8_block_common,
    )
    flashinfer.prims_ts_fp8_block_scale_routed_moe.fi_trace(
        topk_ids=_pts_moe_packed_topk,
        **_pts_moe_fp8_block_common,
    )

    _pts_moe_hidden_fp4 = torch.empty(
        _pts_moe_T, _pts_moe_H // 2, dtype=torch.uint8, device=device
    )
    _pts_moe_hidden_fp4_scale = torch.empty(
        _pts_moe_T,
        _pts_moe_H // 16,
        dtype=torch.float8_e4m3fn,
        device=device,
    )
    _pts_moe_w1_fp4 = torch.empty(
        _pts_moe_E,
        2 * _pts_moe_I,
        _pts_moe_H // 2,
        dtype=torch.uint8,
        device=device,
    )
    _pts_moe_w1_fp4_scale = torch.empty(
        _pts_moe_E,
        2 * _pts_moe_I,
        _pts_moe_H // 16,
        dtype=torch.float8_e4m3fn,
        device=device,
    )
    _pts_moe_w2_fp4 = torch.empty(
        _pts_moe_E,
        _pts_moe_H,
        _pts_moe_I // 2,
        dtype=torch.uint8,
        device=device,
    )
    _pts_moe_w2_fp4_scale = torch.empty(
        _pts_moe_E,
        _pts_moe_H,
        _pts_moe_I // 16,
        dtype=torch.float8_e4m3fn,
        device=device,
    )
    _pts_moe_gemm1_bias = torch.empty(
        _pts_moe_E, 2 * _pts_moe_I, dtype=torch.float32, device=device
    )
    _pts_moe_gemm2_bias = torch.empty(
        _pts_moe_E, _pts_moe_H, dtype=torch.float32, device=device
    )
    _pts_moe_activation_params = torch.ones(
        _pts_moe_E, dtype=torch.float32, device=device
    )
    _pts_moe_fp4_common = dict(
        routing_bias=_pts_moe_bias,
        hidden_states=_pts_moe_hidden_fp4,
        hidden_states_scale=_pts_moe_hidden_fp4_scale,
        gemm1_weights=_pts_moe_w1_fp4,
        gemm1_weights_scale=_pts_moe_w1_fp4_scale,
        gemm1_bias=_pts_moe_gemm1_bias,
        gemm1_alpha=_pts_moe_activation_params,
        gemm1_beta=_pts_moe_activation_params,
        gemm1_clamp_limit=_pts_moe_activation_params,
        gemm2_weights=_pts_moe_w2_fp4,
        gemm2_weights_scale=_pts_moe_w2_fp4_scale,
        gemm2_bias=_pts_moe_gemm2_bias,
        output1_scale_scalar=_pts_moe_tensor_scales,
        output1_scale_gate_scalar=_pts_moe_tensor_scales,
        output2_scale_scalar=_pts_moe_tensor_scales,
        activation_type=3,
        **_pts_moe_common,
    )
    flashinfer.prims_ts_fp4_block_scale_moe.fi_trace(
        routing_logits=_pts_moe_logits,
        **_pts_moe_fp4_common,
    )
    flashinfer.prims_ts_fp4_block_scale_routed_moe.fi_trace(
        topk_ids=_pts_moe_packed_topk,
        **_pts_moe_fp4_common,
    )
    from flashinfer.quantization.nvfp4_quantization_utils import (  # noqa: E402
        NVFP44Over6Config,
    )

    # An explicit 4over6 recipe adds the derived nvfp4_4over6 axis (r4o6 + wire
    # code, 1 for the default recipe); the definitions above leave it unset and so
    # carry no such axis.
    flashinfer.fused_moe.trtllm_fp4_block_scale_routed_moe.fi_trace(
        topk_ids=_pts_moe_packed_topk,
        per_token_scale=torch.ones(_pts_moe_T, dtype=torch.float32, device=device),
        nvfp4_4over6=NVFP44Over6Config(),
        **_pts_moe_fp4_common,
    )

    # Partitioned Prims-TS APIs consume two prepared MajorK shards and caller-owned
    # streams. Use TP-N/TP-K here so FC1 is split by output rows while FC2 is split
    # by reduction K, matching the public two-way partition contract.
    _pts_partition_device = torch.device("cuda", torch.cuda.current_device())
    _pts_properties = torch.cuda.get_device_properties(_pts_partition_device)
    _pts_green_streams, _pts_green_resources = split_device_green_ctx_by_sm_count(
        _pts_partition_device, [_pts_properties.multi_processor_count // 2]
    )
    _pts_partition_resources = MoePartitionResources(
        streams=(_pts_green_streams[0], _pts_green_streams[1])
    )
    _pts_partition_common = dict(
        routing_logits=_pts_moe_logits,
        routing_bias=_pts_moe_bias,
        topk_ids=None,
        hidden_states=_pts_moe_hidden_bf16,
        num_experts=_pts_moe_E,
        top_k=_pts_moe_K,
        n_group=None,
        topk_group=None,
        intermediate_size=_pts_moe_I,
        local_expert_offset=0,
        local_num_experts=_pts_moe_E,
        partition_resources=_pts_partition_resources,
        partition_strategy="tp_n_tp_k",
        routed_scaling_factor=None,
        routing_method_type=1,
    )
    _pts_partition_w1_bf16 = tuple(
        torch.empty(
            _pts_moe_E,
            _pts_moe_I,
            _pts_moe_H,
            dtype=torch.bfloat16,
            device=device,
        )
        for _ in range(2)
    )
    _pts_partition_w2_bf16 = tuple(
        torch.empty(
            _pts_moe_E,
            _pts_moe_H,
            _pts_moe_I // 2,
            dtype=torch.bfloat16,
            device=device,
        )
        for _ in range(2)
    )
    flashinfer.prims_ts_bf16_moe_partitioned.fi_trace(
        expert_weights=None,
        gemm1_weights=_pts_partition_w1_bf16,
        gemm2_weights=_pts_partition_w2_bf16,
        **_pts_partition_common,
    )

    _pts_partition_w1_fp8 = tuple(
        shard.to(torch.float8_e4m3fn) for shard in _pts_partition_w1_bf16
    )
    _pts_partition_w2_fp8 = tuple(
        shard.to(torch.float8_e4m3fn) for shard in _pts_partition_w2_bf16
    )
    flashinfer.prims_ts_fp8_per_tensor_scale_moe_partitioned.fi_trace(
        expert_weights=None,
        gemm1_weights=_pts_partition_w1_fp8,
        output1_scales_scalar=_pts_moe_tensor_scales,
        output1_scales_gate_scalar=_pts_moe_tensor_scales,
        gemm2_weights=_pts_partition_w2_fp8,
        output2_scales_scalar=_pts_moe_tensor_scales,
        use_routing_scales_on_input=False,
        **{
            **_pts_partition_common,
            "hidden_states": _pts_moe_hidden_fp8,
        },
    )

    _pts_partition_w1_fp4 = tuple(
        torch.empty(
            _pts_moe_E,
            _pts_moe_I,
            _pts_moe_H // 2,
            dtype=torch.uint8,
            device=device,
        )
        for _ in range(2)
    )
    _pts_partition_w2_fp4 = tuple(
        torch.empty(
            _pts_moe_E,
            _pts_moe_H,
            _pts_moe_I // 4,
            dtype=torch.uint8,
            device=device,
        )
        for _ in range(2)
    )
    _pts_partition_w1_fp4_scale = tuple(
        torch.empty(
            _pts_moe_E * _pts_moe_I * (_pts_moe_H // 16),
            dtype=torch.float8_e4m3fn,
            device=device,
        )
        for _ in range(2)
    )
    _pts_partition_w2_fp4_scale = tuple(
        torch.empty(
            _pts_moe_E * _pts_moe_H * ((_pts_moe_I // 2) // 16),
            dtype=torch.float8_e4m3fn,
            device=device,
        )
        for _ in range(2)
    )
    flashinfer.prims_ts_fp4_block_scale_moe_partitioned.fi_trace(
        topk_weights=None,
        hidden_states_scale=_pts_moe_hidden_fp4_scale.reshape(-1),
        gemm1_weights=_pts_partition_w1_fp4,
        gemm1_weights_scale=_pts_partition_w1_fp4_scale,
        gemm2_weights=_pts_partition_w2_fp4,
        gemm2_weights_scale=_pts_partition_w2_fp4_scale,
        output1_scale_scalar=_pts_moe_tensor_scales,
        output1_scale_gate_scalar=_pts_moe_tensor_scales,
        output2_scale_scalar=_pts_moe_tensor_scales,
        **{
            **_pts_partition_common,
            "hidden_states": _pts_moe_hidden_fp4,
        },
    )

    _pts_partition_hidden_mxfp8_scale = torch.empty(
        _pts_moe_T * (_pts_moe_H // 32),
        dtype=torch.uint8,
        device=device,
    )
    _pts_partition_w1_fp8_scale = tuple(
        torch.empty(
            _pts_moe_E * _pts_moe_I * (_pts_moe_H // 32),
            dtype=torch.uint8,
            device=device,
        )
        for _ in range(2)
    )
    _pts_partition_w2_fp8_scale = tuple(
        torch.empty(
            _pts_moe_E * _pts_moe_H * ((_pts_moe_I // 2) // 32),
            dtype=torch.uint8,
            device=device,
        )
        for _ in range(2)
    )
    flashinfer.prims_ts_fp8_block_scale_moe_partitioned.fi_trace(
        expert_weights=None,
        hidden_states_scale=_pts_partition_hidden_mxfp8_scale,
        gemm1_weights=_pts_partition_w1_fp8,
        gemm1_weights_scale=_pts_partition_w1_fp8_scale,
        gemm2_weights=_pts_partition_w2_fp8,
        gemm2_weights_scale=_pts_partition_w2_fp8_scale,
        **{
            **_pts_partition_common,
            "hidden_states": _pts_moe_hidden_fp8,
        },
    )

    # ── Summary ───────────────────────────────────────────────────────────────────
    files = sorted(SAVE_DIR.glob("*.json"))
    print(f"\nWrote {len(files)} definition files:\n")
    for f in files:
        defn = json.loads(f.read_text())
        print(f"  {f.name}")
        print(f"    op_type : {defn['op_type']}")
        print(
            f"    fi_api  : {next(t for t in defn['tags'] if t.startswith('fi_api:'))}"
        )
        const_axes = {
            k: v["value"]
            for k, v in defn["axes"].items()
            if v["type"] == "const" and "value" in v
        }
        if const_axes:
            print(f"    axes    : {const_axes}")
        print()

    # ── Extra APIs (category A+B additions) ───────────────────────────────────────
    # Many of these require SM100+ kernels; traces dump before the kernel runs so
    # the JSONs appear on any GPU. Wrap runtime-only calls in contextlib.suppress.

    # append_paged_kv_cache: exercise via a single page write.
    with contextlib.suppress(Exception):
        from flashinfer import append_paged_kv_cache

        _pap_B, _pap_H, _pap_D, _pap_PS = 2, 8, 128, 16
        _pap_nnz = 4
        _k_cache = torch.zeros(
            4, _pap_PS, _pap_H, _pap_D, dtype=torch.bfloat16, device=device
        )
        _v_cache = torch.zeros_like(_k_cache)
        _append_k = torch.randn(
            _pap_nnz, _pap_H, _pap_D, dtype=torch.bfloat16, device=device
        )
        _append_v = torch.randn_like(_append_k)
        _bidx = torch.tensor([0, 0, 1, 1], dtype=torch.int32, device=device)
        _pos = torch.tensor([0, 1, 0, 1], dtype=torch.int32, device=device)
        _kv_idx = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=device)
        _kv_indptr = torch.tensor([0, 2, 4], dtype=torch.int32, device=device)
        _last = torch.tensor([2, 2], dtype=torch.int32, device=device)
        append_paged_kv_cache(
            _append_k,
            _append_v,
            _bidx,
            _pos,
            (_k_cache, _v_cache),
            _kv_idx,
            _kv_indptr,
            _last,
        )

    # nvfp4_quantize_append_paged_kv_cache: tuple packed cache plus scale cache.
    with contextlib.suppress(Exception):
        from flashinfer import nvfp4_quantize_append_paged_kv_cache

        _nqap_B, _nqap_H, _nqap_D, _nqap_PS = 2, 2, 64, 4
        _nqap_nnz = 4
        _nqap_k_cache = torch.zeros(
            4, _nqap_PS, _nqap_H, _nqap_D // 2, dtype=torch.uint8, device=device
        )
        _nqap_v_cache = torch.zeros_like(_nqap_k_cache)
        _nqap_k_sf = torch.zeros(
            4,
            _nqap_PS,
            _nqap_H,
            _nqap_D // 16,
            dtype=torch.float8_e4m3fn,
            device=device,
        )
        _nqap_v_sf = torch.zeros_like(_nqap_k_sf)
        _nqap_k = torch.randn(
            _nqap_nnz, _nqap_H, _nqap_D, dtype=torch.bfloat16, device=device
        )
        _nqap_v = torch.randn_like(_nqap_k)
        _nqap_bidx = torch.tensor([0, 0, 1, 1], dtype=torch.int32, device=device)
        _nqap_pos = torch.tensor([0, 1, 0, 1], dtype=torch.int32, device=device)
        _nqap_kv_idx = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=device)
        _nqap_kv_indptr = torch.tensor([0, 2, 4], dtype=torch.int32, device=device)
        _nqap_last = torch.tensor([2, 2], dtype=torch.int32, device=device)
        nvfp4_quantize_append_paged_kv_cache(
            _nqap_k,
            _nqap_v,
            _nqap_bidx,
            _nqap_pos,
            (_nqap_k_cache, _nqap_v_cache),
            (_nqap_k_sf, _nqap_v_sf),
            _nqap_kv_idx,
            _nqap_kv_indptr,
            _nqap_last,
            1.0,
            1.0,
        )

    # nvfp4_quantize_append_paged_kv_cache_with_slot_mapping: flat slot mapping.
    with contextlib.suppress(Exception):
        from flashinfer import nvfp4_quantize_append_paged_kv_cache_with_slot_mapping

        _nqsm_H, _nqsm_D, _nqsm_PS = 2, 64, 4
        _nqsm_nnz = 4
        _nqsm_k_cache = torch.zeros(
            4, _nqsm_PS, _nqsm_H, _nqsm_D // 2, dtype=torch.uint8, device=device
        )
        _nqsm_v_cache = torch.zeros_like(_nqsm_k_cache)
        _nqsm_k_sf = torch.zeros(
            4,
            _nqsm_PS,
            _nqsm_H,
            _nqsm_D // 16,
            dtype=torch.float8_e4m3fn,
            device=device,
        )
        _nqsm_v_sf = torch.zeros_like(_nqsm_k_sf)
        _nqsm_k = torch.randn(
            _nqsm_nnz, _nqsm_H, _nqsm_D, dtype=torch.bfloat16, device=device
        )
        _nqsm_v = torch.randn_like(_nqsm_k)
        _nqsm_slots = torch.tensor([0, 1, 4, 5], dtype=torch.int32, device=device)
        _nqsm_k_scale = torch.ones(1, dtype=torch.float32, device=device)
        _nqsm_v_scale = torch.ones(1, dtype=torch.float32, device=device)
        nvfp4_quantize_append_paged_kv_cache_with_slot_mapping(
            _nqsm_k,
            _nqsm_v,
            _nqsm_slots,
            (_nqsm_k_cache, _nqsm_v_cache),
            (_nqsm_k_sf, _nqsm_v_sf),
            _nqsm_k_scale,
            _nqsm_v_scale,
        )

    # fp8_token_head_quantize_append_paged_kv_cache_with_slot_mapping: flat slot mapping.
    with contextlib.suppress(Exception):
        from flashinfer import (
            fp8_token_head_quantize_append_paged_kv_cache_with_slot_mapping,
        )

        for _fpth_layout in ("NHD", "HND"):
            for _fpth_format in ("e4m3", "e5m2"):
                _fpth_inputs = fp8_token_head_quantize_append_paged_kv_cache_with_slot_mapping.fi_init(
                    nnz_kv=4,
                    num_pages=4,
                    num_kv_heads=2,
                    head_dim=128,
                    page_size=4,
                    kv_layout=_fpth_layout,
                    kv_data_type=_fpth_format,
                    device=device,
                )
                fp8_token_head_quantize_append_paged_kv_cache_with_slot_mapping(
                    **_fpth_inputs
                )

    # nvfp4_quantize_append_paged_mla_kv_cache: packed ckv plus FP8 kpe cache.
    with contextlib.suppress(Exception):
        from flashinfer import nvfp4_quantize_append_paged_mla_kv_cache

        _nqam_CKV, _nqam_KPE, _nqam_PS = 512, 64, 4
        _nqam_nnz = 4
        _nqam_ckv_cache = torch.zeros(
            4, _nqam_PS, _nqam_CKV // 2, dtype=torch.uint8, device=device
        )
        _nqam_ckv_sf = torch.zeros(
            4, _nqam_PS, _nqam_CKV // 16, dtype=torch.float8_e4m3fn, device=device
        )
        _nqam_kpe_cache = torch.zeros(
            4, _nqam_PS, _nqam_KPE, dtype=torch.float8_e4m3fn, device=device
        )
        _nqam_ckv = torch.randn(
            _nqam_nnz, _nqam_CKV, dtype=torch.bfloat16, device=device
        )
        _nqam_kpe = torch.randn(
            _nqam_nnz, _nqam_KPE, dtype=torch.bfloat16, device=device
        )
        _nqam_bidx = torch.tensor([0, 0, 1, 1], dtype=torch.int32, device=device)
        _nqam_pos = torch.tensor([0, 1, 0, 1], dtype=torch.int32, device=device)
        _nqam_kv_idx = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=device)
        _nqam_kv_indptr = torch.tensor([0, 2, 4], dtype=torch.int32, device=device)
        _nqam_last = torch.tensor([2, 2], dtype=torch.int32, device=device)
        nvfp4_quantize_append_paged_mla_kv_cache(
            _nqam_ckv,
            _nqam_kpe,
            _nqam_bidx,
            _nqam_pos,
            _nqam_ckv_cache,
            _nqam_ckv_sf,
            _nqam_kpe_cache,
            _nqam_kv_idx,
            _nqam_kv_indptr,
            _nqam_last,
            1.0,
            1.0,
        )

    # SegmentGEMMWrapper: small per-segment matmul.
    with contextlib.suppress(Exception):
        ws = torch.empty(WORKSPACE, dtype=torch.uint8, device=device)
        seg = flashinfer.SegmentGEMMWrapper(ws)
        seg_x = torch.randn(256, 128, dtype=torch.bfloat16, device=device)
        seg_w = torch.randn(4, 128, 64, dtype=torch.bfloat16, device=device)
        seg_indptr = torch.tensor(
            [0, 64, 128, 192, 256], dtype=torch.int64, device=device
        )
        seg.run(
            seg_x,
            seg_w,
            batch_size=4,
            weight_column_major=False,
            seg_indptr=seg_indptr,
        )

    # softmax + sampling_from_probs + sampling_from_logits + min_p_sampling.
    _sp_probs = torch.rand(64, 32000, dtype=torch.float32, device=device)
    _sp_probs = _sp_probs / _sp_probs.sum(dim=-1, keepdim=True)
    _sp_logits = torch.randn(64, 32000, dtype=torch.float32, device=device)
    with contextlib.suppress(Exception):
        flashinfer.softmax(_sp_logits, temperature=1.0)
    with contextlib.suppress(Exception):
        flashinfer.softmax(
            _sp_logits.to(torch.bfloat16),
            temperature=1.0,
            batch_invariant=True,
            out_dtype=torch.float32,
        )
    with contextlib.suppress(Exception):
        flashinfer.log_softmax(_sp_logits, temperature=1.0)
    with contextlib.suppress(Exception):
        _lp_ids = torch.randint(0, 32000, (64,), dtype=torch.int64, device=device)
        flashinfer.log_probs(_sp_logits, _lp_ids, temperature=1.0)
    with contextlib.suppress(Exception):
        _lp_ids_k = torch.randint(0, 32000, (64, 4), dtype=torch.int64, device=device)
        flashinfer.log_probs(_sp_logits, _lp_ids_k, temperature=1.0)
    with contextlib.suppress(Exception):
        flashinfer.sampling_from_probs(_sp_probs)
    with contextlib.suppress(Exception):
        flashinfer.sampling_from_logits(_sp_logits)
    with contextlib.suppress(Exception):
        flashinfer.min_p_sampling_from_probs(_sp_probs, 0.1)
    with contextlib.suppress(Exception):
        flashinfer.top_p_renorm_probs(_sp_probs, 0.9)
    with contextlib.suppress(Exception):
        flashinfer.top_k_renorm_probs(_sp_probs, 50)
    with contextlib.suppress(Exception):
        flashinfer.top_k_mask_logits(_sp_logits, 50)
    with contextlib.suppress(Exception):
        flashinfer.top_k_top_p_sampling_from_logits(_sp_logits, 50, 0.9)

    # softcap_sampling_from_logits (Gemma vocab=262144), with an int seed and with a device seed.
    _sc_logits = (torch.randn(8, 262144, device=device) * 3.0).to(torch.bfloat16)
    _sc_temperature = torch.full((2,), 0.6, dtype=torch.float32, device=device)
    for _sc_seed in (1234, torch.tensor([1234], dtype=torch.int64, device=device)):
        with contextlib.suppress(Exception):
            flashinfer.softcap_sampling_from_logits(
                _sc_logits, _sc_temperature, _sc_seed, 30.0
            )

    # chain_speculative_sampling.
    with contextlib.suppress(Exception):
        _csd_B, _csd_S, _csd_V = 4, 3, 32000
        _draft_p = torch.softmax(
            torch.randn(_csd_B, _csd_S + 1, _csd_V, dtype=torch.float32, device=device),
            dim=-1,
        )
        _target_p = torch.softmax(
            torch.randn(_csd_B, _csd_S + 1, _csd_V, dtype=torch.float32, device=device),
            dim=-1,
        )
        _draft_ids = torch.randint(
            0,
            _csd_V,
            (_csd_B, _csd_S),
            dtype=torch.int32,
            device=device,
        )
        flashinfer.chain_speculative_sampling(_draft_p, _draft_ids, _target_p)

    # rope_quantize_fp8 (GQA layout) + mla_rope_quantize_fp8 (MLA 2D latents).
    with contextlib.suppress(Exception):
        _rqf_nnz = 32
        _rqf_Hq, _rqf_Hk = 8, 2
        _rqf_rope, _rqf_nope = 64, 64
        _rqf_q_rope = torch.randn(
            _rqf_nnz, _rqf_Hq, _rqf_rope, dtype=torch.bfloat16, device=device
        )
        _rqf_k_rope = torch.randn(
            _rqf_nnz, _rqf_Hk, _rqf_rope, dtype=torch.bfloat16, device=device
        )
        _rqf_q_nope = torch.randn(
            _rqf_nnz, _rqf_Hq, _rqf_nope, dtype=torch.bfloat16, device=device
        )
        _rqf_k_nope = torch.randn(
            _rqf_nnz, _rqf_Hk, _rqf_nope, dtype=torch.bfloat16, device=device
        )
        _rqf_t = torch.arange(4096, dtype=torch.float32, device=device)
        _rqf_inv = 1.0 / (
            1e4
            ** (
                torch.arange(0, _rqf_rope, 2, dtype=torch.float32, device=device)
                / _rqf_rope
            )
        )
        _rqf_cache = torch.cat(
            [
                torch.cos(_rqf_t.unsqueeze(-1) * _rqf_inv.unsqueeze(0)),
                torch.sin(_rqf_t.unsqueeze(-1) * _rqf_inv.unsqueeze(0)),
            ],
            dim=-1,
        )
        _rqf_pos = torch.arange(_rqf_nnz, dtype=torch.int32, device=device)
        from flashinfer.rope import rope_quantize_fp8 as _rope_quantize_fp8

        _rope_quantize_fp8(
            _rqf_q_rope,
            _rqf_k_rope,
            _rqf_q_nope,
            _rqf_k_nope,
            _rqf_cache,
            _rqf_pos,
            is_neox=False,
        )

    with contextlib.suppress(Exception):
        _mrqf_nnz, _mrqf_Hq = 16, 128
        _mrqf_rope, _mrqf_nope = 64, 512
        _mrqf_q_rope = torch.randn(
            _mrqf_nnz, _mrqf_Hq, _mrqf_rope, dtype=torch.bfloat16, device=device
        )
        _mrqf_k_rope = torch.randn(
            _mrqf_nnz, _mrqf_rope, dtype=torch.bfloat16, device=device
        )
        _mrqf_q_nope = torch.randn(
            _mrqf_nnz, _mrqf_Hq, _mrqf_nope, dtype=torch.bfloat16, device=device
        )
        _mrqf_k_nope = torch.randn(
            _mrqf_nnz, _mrqf_nope, dtype=torch.bfloat16, device=device
        )
        _mrqf_t = torch.arange(4096, dtype=torch.float32, device=device)
        _mrqf_inv = 1.0 / (
            1e4
            ** (
                torch.arange(0, _mrqf_rope, 2, dtype=torch.float32, device=device)
                / _mrqf_rope
            )
        )
        _mrqf_cache = torch.cat(
            [
                torch.cos(_mrqf_t.unsqueeze(-1) * _mrqf_inv.unsqueeze(0)),
                torch.sin(_mrqf_t.unsqueeze(-1) * _mrqf_inv.unsqueeze(0)),
            ],
            dim=-1,
        )
        _mrqf_pos = torch.arange(_mrqf_nnz, dtype=torch.int32, device=device)
        from flashinfer.rope import mla_rope_quantize_fp8 as _mla_rope_quantize_fp8

        _mla_rope_quantize_fp8(
            _mrqf_q_rope,
            _mrqf_k_rope,
            _mrqf_q_nope,
            _mrqf_k_nope,
            _mrqf_cache,
            _mrqf_pos,
            is_neox=False,
        )

    # trtllm_batch_decode_with_kv_cache_mla (DeepSeek MLA decode, SM100/103 only).
    with contextlib.suppress(Exception):
        import math as _math

        from flashinfer.mla import trtllm_batch_decode_with_kv_cache_mla

        _tmla_B = 4
        _tmla_num_heads = 128
        _tmla_ckv, _tmla_kpe, _tmla_nope = 512, 64, 512
        _tmla_D_qk = _tmla_ckv + _tmla_kpe  # 576
        _tmla_q_len = 1
        _tmla_page = 64
        _tmla_seq = 128
        _tmla_n_pages = (_tmla_seq + _tmla_page - 1) // _tmla_page
        _tmla_tot = _tmla_n_pages * _tmla_B
        _tmla_query = torch.randn(
            _tmla_B,
            _tmla_q_len,
            _tmla_num_heads,
            _tmla_D_qk,
            dtype=torch.float16,
            device=device,
        )
        _tmla_kv = torch.randn(
            _tmla_tot, _tmla_page, _tmla_D_qk, dtype=torch.float16, device=device
        )
        _tmla_bt = torch.arange(_tmla_tot, dtype=torch.int32, device=device).reshape(
            _tmla_B, _tmla_n_pages
        )
        _tmla_sl = torch.full((_tmla_B,), _tmla_seq, dtype=torch.int32, device=device)
        _tmla_ws = torch.empty(256 * 1024 * 1024, dtype=torch.int8, device=device)
        trtllm_batch_decode_with_kv_cache_mla(
            query=_tmla_query,
            kv_cache=_tmla_kv,
            workspace_buffer=_tmla_ws,
            qk_nope_head_dim=_tmla_nope,
            kv_lora_rank=_tmla_ckv,
            qk_rope_head_dim=_tmla_kpe,
            block_tables=_tmla_bt,
            seq_lens=_tmla_sl,
            max_seq_len=_tmla_seq,
            bmm1_scale=1.0 / _math.sqrt(_tmla_D_qk),
            bmm2_scale=1.0,
            is_var_seq=False,
        )

    # Mixed-KV context is traced through the live planned wrapper.
    if torch.cuda.get_device_capability() == (10, 0):
        _ctx_plan = dict(
            device=device,
            batch_size=1,
            max_q_len=32,
            max_kv_len=128,
            num_qo_heads=4,
            num_kv_heads=2,
            head_dim=128,
            out_dtype=torch.bfloat16,
            mask_type="causal",
        )
        try:
            from flashinfer.attention.prims_ts import BatchPrefillTSWrapper

            _ctx_fixed = BatchPrefillTSWrapper()
            _ctx_fixed.plan(
                **_ctx_plan, q_dtype=torch.bfloat16, k_dtype=torch.float8_e4m3fn
            )
            _ctx_q = torch.empty((1, 32, 4, 128), device=device, dtype=torch.bfloat16)
            _ctx_kv = torch.empty(
                (1, 128, 2, 128), device=device, dtype=torch.float8_e4m3fn
            )
        except Exception as exc:
            print(f"Skipping fixed BF16-Q/FP8-KV context trace: {exc}")
        else:
            fi_trace(_ctx_fixed.run, q=_ctx_q, k=_ctx_kv, v=_ctx_kv, save_dir=SAVE_DIR)

        try:
            from flashinfer.attention.prims_ts import BatchPrefillPagedTSWrapper

            _ctx_paged = BatchPrefillPagedTSWrapper("NHD")
            _ctx_paged.plan(
                **_ctx_plan,
                page_size=32,
                q_dtype=torch.float8_e4m3fn,
                k_dtype=torch.uint8,
            )
            _ctx_paged_q = torch.empty(
                (32, 4, 128), device=device, dtype=torch.float8_e4m3fn
            )
            _ctx_pages = torch.empty((4, 32, 2, 64), device=device, dtype=torch.uint8)
            _ctx_sf = torch.empty(
                (4, 32, 2, 8), device=device, dtype=torch.float8_e4m3fn
            )
            _ctx_qo_indptr = torch.tensor([0, 32], device=device, dtype=torch.int32)
            _ctx_block_tables = torch.arange(4, device=device, dtype=torch.int32)[None]
            _ctx_seq_lens = torch.tensor([128], device=device, dtype=torch.int32)
        except Exception as exc:
            print(f"Skipping paged NHD FP8-Q/NVFP4-KV context trace: {exc}")
        else:
            fi_trace(
                _ctx_paged.run,
                q=_ctx_paged_q,
                k_cache=_ctx_pages,
                v_cache=_ctx_pages,
                kv_scale_factors=(_ctx_sf, _ctx_sf),
                qo_indptr=_ctx_qo_indptr,
                block_tables=_ctx_block_tables,
                seq_lens_kv=_ctx_seq_lens,
                save_dir=SAVE_DIR,
            )

    # PrimTS FMHA decode: causal SQ4 through the one-shot, caller-workspace, and
    # reusable-wrapper public surfaces (SM100/SM103 only).
    for _pts_semantic_PS in (32, 4):
        with contextlib.suppress(Exception):
            from flashinfer.attention.prims_ts.variants.decode import (
                BatchDecodePagedTSWrapper as _PrimTSDecodeWrapper,
            )
            from flashinfer.attention.prims_ts.variants.decode import (
                batch_decode_with_paged_kv_cache as _attention_ts_decode,
            )
            from flashinfer.attention.prims_ts.variants.decode import (
                get_prims_ts_batch_decode_workspace_size as _prims_ts_fmha_ws_size,
            )

            _pts_B, _pts_SQ, _pts_SK = 4, 4, 2048
            _pts_Hq, _pts_Hkv, _pts_D, _pts_PS = 32, 4, 128, 32
            _pts_pages_per_request = _pts_SK // _pts_PS
            _pts_num_pages = _pts_B * _pts_pages_per_request
            _pts_q = torch.randn(
                _pts_B,
                _pts_SQ,
                _pts_Hq,
                _pts_D,
                dtype=torch.bfloat16,
                device=device,
            )
            _pts_k = torch.randn(
                _pts_num_pages,
                _pts_Hkv,
                _pts_PS,
                _pts_D,
                dtype=torch.bfloat16,
                device=device,
            )
            _pts_v = torch.randn_like(_pts_k)
            _pts_semantic_pages = _pts_SK // _pts_semantic_PS
            _pts_indices = torch.arange(
                _pts_B * _pts_semantic_pages, dtype=torch.int32, device=device
            )
            _pts_block_tables = _pts_indices.view(_pts_B, _pts_semantic_pages)
            _pts_seq_lens = torch.full(
                (_pts_B,), _pts_SK, dtype=torch.int32, device=device
            )
            _pts_cache = (_pts_k, _pts_v)

            _attention_ts_decode(
                _pts_q,
                _pts_cache,
                _pts_block_tables,
                _pts_seq_lens,
                seq_len_q=_pts_SQ,
                mask_type="causal",
                page_size=_pts_semantic_PS,
            )

            _pts_workspace_size = _prims_ts_fmha_ws_size(
                _pts_B,
                _pts_Hq,
                _pts_Hkv,
                _pts_D,
                _pts_semantic_PS,
                _pts_SK,
                seq_len_q=_pts_SQ,
                q_dtype=_pts_q.dtype,
                k_dtype=_pts_k.dtype,
                v_dtype=_pts_v.dtype,
                out_dtype=torch.bfloat16,
                mask_type="causal",
                device=_pts_q.device,
                storage_page_size=_pts_PS,
            )
            _pts_workspace = torch.zeros(
                _pts_workspace_size, dtype=torch.int8, device=device
            )
            _attention_ts_decode(
                _pts_q,
                _pts_cache,
                _pts_block_tables,
                _pts_seq_lens,
                workspace_buffer=_pts_workspace,
                max_kv_len=_pts_SK,
                seq_len_q=_pts_SQ,
                mask_type="causal",
                kv_layout="HND",
                page_size=_pts_semantic_PS,
            )

            _pts_wrapper = _PrimTSDecodeWrapper(kv_layout="HND")
            for _pts_plan_seq_lens in (None, [_pts_SK] * _pts_B):
                _pts_wrapper.plan(
                    _pts_q.device,
                    _pts_B,
                    _pts_Hq,
                    _pts_Hkv,
                    _pts_D,
                    _pts_semantic_PS,
                    _pts_SK,
                    max_q_len=_pts_SQ,
                    packed_query=False,
                    q_dtype=_pts_q.dtype,
                    k_dtype=_pts_k.dtype,
                    v_dtype=_pts_v.dtype,
                    out_dtype=torch.bfloat16,
                    mask_type="causal",
                    workspace_buffer=_pts_workspace,
                    storage_page_size=_pts_PS,
                    seq_lens_kv=_pts_plan_seq_lens,
                )
                _pts_wrapper.run(
                    _pts_q,
                    _pts_cache,
                    None if _pts_plan_seq_lens is not None else _pts_seq_lens,
                    _pts_block_tables,
                )

            if _pts_semantic_PS == 32:
                # Mixed float/tensor ABI, with the tensor inherited from the plan.
                _pts_output_scale = torch.full(
                    (1,), 0.75, dtype=torch.float32, device=device
                )
                _pts_wrapper.plan(
                    _pts_q.device,
                    _pts_B,
                    _pts_Hq,
                    _pts_Hkv,
                    _pts_D,
                    _pts_semantic_PS,
                    _pts_SK,
                    max_q_len=_pts_SQ,
                    q_dtype=_pts_q.dtype,
                    k_dtype=_pts_k.dtype,
                    v_dtype=_pts_v.dtype,
                    out_dtype=torch.bfloat16,
                    mask_type="causal",
                    softmax_scale=_pts_D**-0.5,
                    output_scale=_pts_output_scale,
                    workspace_buffer=_pts_workspace,
                )
                _pts_wrapper.run(_pts_q, _pts_cache, _pts_seq_lens, _pts_block_tables)

    # PrimTS QToken-KvBlock-Sparse-Attention: packed one-shot and reusable wrapper
    # public surfaces (SM100/SM103/SM107).
    with contextlib.suppress(Exception):
        _qt_B, _qt_total_q = 2, 8
        _qt_Hq, _qt_Hkv, _qt_D, _qt_PS = 32, 4, 128, 32
        _qt_topk, _qt_max_kv, _qt_G, _qt_kb = 16, 2048, 4, 4
        _qt_pages_per_req = _qt_max_kv // _qt_PS
        _qt_num_pages = _qt_B * _qt_pages_per_req
        _qt_q = torch.randn(
            _qt_total_q, _qt_Hq, _qt_D, dtype=torch.bfloat16, device=device
        )
        _qt_k = torch.zeros(
            _qt_num_pages, _qt_Hkv, _qt_PS, _qt_D, dtype=torch.bfloat16, device=device
        )
        _qt_v = torch.zeros_like(_qt_k)
        for _qt_req in range(_qt_B):
            _qt_page = _qt_req * _qt_pages_per_req
            _qt_k[_qt_page, :, :4, :] = torch.randn(
                _qt_Hkv, 4, _qt_D, dtype=torch.bfloat16, device=device
            )
            _qt_v[_qt_page, :, :4, :] = torch.randn(
                _qt_Hkv, 4, _qt_D, dtype=torch.bfloat16, device=device
            )
        _qt_block_table = torch.arange(
            _qt_num_pages, dtype=torch.int32, device=device
        ).view(_qt_B, _qt_pages_per_req)
        _qt_indexer_block_ids = torch.zeros(
            _qt_total_q, _qt_topk, dtype=torch.int32, device=device
        )
        _qt_token_to_request = torch.tensor(
            [0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.int32, device=device
        )
        _qt_query_positions = torch.tensor(
            [0, 1, 2, 3, 0, 1, 2, 3], dtype=torch.int32, device=device
        )
        _qt_qo_indptr = torch.tensor([0, 4, 8], dtype=torch.int32, device=device)
        _qt_ws_size = flashinfer.get_q_token_kv_block_sparse_workspace_size(
            _qt_q,
            _qt_k,
            _qt_block_table,
            block_topk=_qt_topk,
            max_seq_len_kv=_qt_max_kv,
            qo_indptr=_qt_qo_indptr,
            group_size=_qt_G,
            kv_block_size=_qt_kb,
        )
        _qt_workspace = torch.zeros(_qt_ws_size, dtype=torch.int8, device=device)
        flashinfer.q_token_kv_block_sparse_attention_with_paged_kv_cache(
            _qt_q,
            (_qt_k, _qt_v),
            _qt_block_table,
            _qt_indexer_block_ids,
            _qt_token_to_request,
            _qt_query_positions,
            _qt_workspace,
            max_seq_len_kv=_qt_max_kv,
            group_size=_qt_G,
            kv_block_size=_qt_kb,
            qo_indptr=_qt_qo_indptr,
        )
        _qt_wrapper = flashinfer.QTokenKvBlockSparsePagedTSWrapper()
        _qt_wrapper.plan(
            _qt_qo_indptr.numel() - 1,
            _qt_Hq,
            _qt_Hkv,
            _qt_D,
            _qt_kb,
            _qt_PS,
            _qt_topk,
            _qt_max_kv,
            device=_qt_q.device,
            workspace_buffer=_qt_workspace,
            packed_query=True,
            group_size=_qt_G,
            q_dtype=_qt_q.dtype,
            kv_dtype=_qt_k.dtype,
            out_dtype=_qt_q.dtype,
        )
        _qt_wrapper.run(
            _qt_q,
            (_qt_k, _qt_v),
            _qt_block_table,
            _qt_indexer_block_ids,
            _qt_token_to_request,
            _qt_query_positions,
            qo_indptr=_qt_qo_indptr,
        )

    # PrimTS MLA decode: the same causal SQ4 contract through all three public
    # surfaces (SM100/SM103 only).
    with contextlib.suppress(Exception):
        from flashinfer.attention.prims_ts.variants.mla_decode import (
            BatchMLADecodePagedTSWrapper as _PrimTSMLADecodeWrapper,
        )
        from flashinfer.attention.prims_ts.variants.mla_decode import (
            batch_mla_decode_with_paged_kv_cache as _attention_ts_mla_decode,
        )
        from flashinfer.attention.prims_ts.variants.mla_decode import (
            get_prims_ts_batch_mla_decode_workspace_size as _prims_ts_mla_ws_size,
        )

        _pmla_B, _pmla_SQ, _pmla_SK, _pmla_PS = 4, 4, 2048, 32
        _pmla_H, _pmla_CKV, _pmla_KPE = 128, 512, 64
        _pmla_D = _pmla_CKV + _pmla_KPE
        _pmla_pages_per_request = _pmla_SK // _pmla_PS
        _pmla_num_pages = _pmla_B * _pmla_pages_per_request
        _pmla_q = torch.randn(
            _pmla_B,
            _pmla_SQ,
            _pmla_H,
            _pmla_D,
            dtype=torch.bfloat16,
            device=device,
        )
        _pmla_cache = torch.randn(
            _pmla_num_pages,
            _pmla_PS,
            _pmla_D,
            dtype=torch.bfloat16,
            device=device,
        )
        _pmla_block_tables = torch.arange(
            _pmla_num_pages, dtype=torch.int32, device=device
        ).reshape(_pmla_B, _pmla_pages_per_request)
        _pmla_seq_lens = torch.full(
            (_pmla_B,), _pmla_SK, dtype=torch.int32, device=device
        )

        _attention_ts_mla_decode.fi_trace(
            save_dir=SAVE_DIR,
            query=_pmla_q,
            kv_cache=_pmla_cache,
            block_tables=_pmla_block_tables,
            seq_lens_kv=_pmla_seq_lens,
            max_q_len=_pmla_SQ,
            max_kv_len=_pmla_SK,
            kv_lora_rank=_pmla_CKV,
            qk_rope_head_dim=_pmla_KPE,
            mask_type="causal",
            cp_world=8,
            cp_interleave_size=128,
            cp_rank=0,
            zero_empty_rows=True,
        )

        _attention_ts_mla_decode(
            _pmla_q,
            _pmla_cache,
            _pmla_block_tables,
            _pmla_seq_lens,
            kv_lora_rank=_pmla_CKV,
            qk_rope_head_dim=_pmla_KPE,
            mask_type="causal",
            max_kv_len=_pmla_SK,
        )

        # The reverse mixed ABI: device QK multiplier and host output multiplier.
        _attention_ts_mla_decode.fi_trace(
            save_dir=SAVE_DIR,
            query=_pmla_q,
            kv_cache=_pmla_cache,
            block_tables=_pmla_block_tables,
            seq_lens_kv=_pmla_seq_lens,
            kv_lora_rank=_pmla_CKV,
            qk_rope_head_dim=_pmla_KPE,
            mask_type="causal",
            max_kv_len=_pmla_SK,
            softmax_scale=torch.full(
                (1,), _pmla_D**-0.5, dtype=torch.float32, device=device
            ),
            output_scale=0.75,
        )

        _pmla_workspace_size = _prims_ts_mla_ws_size(
            _pmla_B,
            _pmla_H,
            _pmla_CKV,
            _pmla_KPE,
            _pmla_PS,
            _pmla_SK,
            max_q_len=_pmla_SQ,
            q_dtype=_pmla_q.dtype,
            kv_dtype=_pmla_cache.dtype,
            out_dtype=torch.bfloat16,
            mask_type="causal",
            device=_pmla_q.device,
        )
        _pmla_workspace = torch.empty(
            _pmla_workspace_size, dtype=torch.int8, device=device
        )
        _attention_ts_mla_decode(
            _pmla_q,
            _pmla_cache,
            _pmla_block_tables,
            _pmla_seq_lens,
            workspace_buffer=_pmla_workspace,
            max_kv_len=_pmla_SK,
            kv_lora_rank=_pmla_CKV,
            qk_rope_head_dim=_pmla_KPE,
            max_q_len=_pmla_SQ,
            mask_type="causal",
        )

        _pmla_wrapper = _PrimTSMLADecodeWrapper()
        _pmla_wrapper.plan(
            _pmla_q.device,
            _pmla_B,
            _pmla_H,
            _pmla_CKV,
            _pmla_KPE,
            _pmla_PS,
            _pmla_SK,
            max_q_len=_pmla_SQ,
            packed_query=False,
            q_dtype=_pmla_q.dtype,
            kv_dtype=_pmla_cache.dtype,
            out_dtype=torch.bfloat16,
            mask_type="causal",
            workspace_buffer=_pmla_workspace,
        )
        _pmla_wrapper.run(
            _pmla_q,
            _pmla_cache,
            _pmla_block_tables,
            _pmla_seq_lens,
        )

    # trtllm_batch_decode_with_kv_cache with block-sparse attention (per-KV-head
    # page tables and seq lens; SM100/103 only).
    with contextlib.suppress(Exception):
        from flashinfer.decode import trtllm_batch_decode_with_kv_cache
        from flashinfer.trace.templates.attention import (
            _trtllm_batch_decode_block_sparse_init,
        )

        _tbs_inputs = _trtllm_batch_decode_block_sparse_init(
            num_tokens=4,
            num_heads=16,
            num_kv_heads=2,
            head_dim=128,
            page_size=16,
            batch_size=4,
            max_pages_per_seq=8,
            device=device,
        )
        trtllm_batch_decode_with_kv_cache(**_tbs_inputs)

    # trtllm_batch_decode_with_kv_cache with token-sparse attention (each query
    # token attends to its own K and V slot lists; SM100/103 only).
    with contextlib.suppress(Exception):
        from flashinfer.decode import trtllm_batch_decode_with_kv_cache
        from flashinfer.trace.templates.attention import (
            _trtllm_batch_decode_token_sparse_init,
        )

        trtllm_batch_decode_with_kv_cache(
            **_trtllm_batch_decode_token_sparse_init(
                num_tokens=4,
                num_heads=16,
                head_dim=256,
                sparse_top_k=512,
                device=device,
            )
        )

    # concat_mla_k (DeepSeek MLA K concat, fixed shape per docstring).
    with contextlib.suppress(Exception):
        from flashinfer.concat_ops import concat_mla_k as _concat_mla_k

        _cmk_T, _cmk_H = 2048, 128
        _cmk_nope, _cmk_rope = 128, 64
        _cmk_k = torch.empty(
            _cmk_T, _cmk_H, _cmk_nope + _cmk_rope, dtype=torch.bfloat16, device=device
        )
        _cmk_k_nope = torch.randn(
            _cmk_T, _cmk_H, _cmk_nope, dtype=torch.bfloat16, device=device
        )
        _cmk_k_rope = torch.randn(
            _cmk_T, 1, _cmk_rope, dtype=torch.bfloat16, device=device
        )
        _concat_mla_k(_cmk_k, _cmk_k_nope, _cmk_k_rope)

    # concat_mla_kv_quant_fp8 (MLA context K/V pack + fp8 cast, 12 local heads).
    with contextlib.suppress(Exception):
        from flashinfer import concat_mla_kv_quant_fp8 as _concat_mla_kv_quant_fp8

        _ckv_T, _ckv_H = 2048, 12
        _ckv_kv_nope = torch.randn(
            _ckv_T, _ckv_H, 256, dtype=torch.bfloat16, device=device
        )
        _ckv_k_pe = torch.randn(_ckv_T, 64, dtype=torch.bfloat16, device=device)
        _concat_mla_kv_quant_fp8(_ckv_kv_nope, _ckv_k_pe)

    # xqa_batch_decode_with_kv_cache (SM100+ XQA decode wrapper, NHD 5-D cache).
    with contextlib.suppress(Exception):
        import math as _math2

        from flashinfer.decode import xqa_batch_decode_with_kv_cache as _xqa_dec

        _xqa_B, _xqa_Hq, _xqa_Hk, _xqa_D, _xqa_PS = 2, 8, 2, 128, 16
        _xqa_MP = 2
        _xqa_NP = _xqa_B * _xqa_MP
        _xqa_kvlen = _xqa_PS * _xqa_MP
        _xqa_kv = torch.randn(
            _xqa_NP, 2, _xqa_PS, _xqa_Hk, _xqa_D, dtype=torch.bfloat16, device=device
        )
        _xqa_q = torch.randn(
            _xqa_B, _xqa_Hq, _xqa_D, dtype=torch.bfloat16, device=device
        )
        _xqa_bt = torch.arange(_xqa_NP, dtype=torch.int32, device=device).reshape(
            _xqa_B, _xqa_MP
        )
        _xqa_sl = torch.full((_xqa_B,), _xqa_kvlen, dtype=torch.int32, device=device)
        _xqa_ws = torch.empty(256 * 1024 * 1024, dtype=torch.int8, device=device)
        _xqa_dec(
            _xqa_q,
            _xqa_kv,
            _xqa_ws,
            _xqa_bt,
            _xqa_sl,
            _xqa_kvlen,
            bmm1_scale=1.0 / _math2.sqrt(_xqa_D),
            bmm2_scale=1.0,
            kv_layout="NHD",
        )

    # xqa_batch_decode_with_kv_cache_mla (SM120/121 XQA MLA decode, FP8).
    with contextlib.suppress(Exception):
        import math as _math3

        from flashinfer.mla import (
            xqa_batch_decode_with_kv_cache_mla as _xmla_mla_dec,
        )

        _xmla_B, _xmla_H = 2, 128
        _xmla_ckv, _xmla_kpe, _xmla_nope = 512, 64, 512
        _xmla_D = _xmla_ckv + _xmla_kpe
        _xmla_PS = 64
        _xmla_seq = 128
        _xmla_np = (_xmla_seq + _xmla_PS - 1) // _xmla_PS
        _xmla_tot = _xmla_np * _xmla_B
        _xmla_q = torch.randn(
            _xmla_B, 1, _xmla_H, _xmla_D, dtype=torch.float32, device=device
        ).to(torch.float8_e4m3fn)
        _xmla_kv = torch.randn(
            _xmla_tot, _xmla_PS, _xmla_D, dtype=torch.float32, device=device
        ).to(torch.float8_e4m3fn)
        _xmla_bt = torch.arange(_xmla_tot, dtype=torch.int32, device=device).reshape(
            _xmla_B, _xmla_np
        )
        _xmla_sl = torch.full((_xmla_B,), _xmla_seq, dtype=torch.int32, device=device)
        _xmla_ws = torch.empty(256 * 1024 * 1024, dtype=torch.int8, device=device)
        _xmla_mla_dec(
            query=_xmla_q,
            kv_cache=_xmla_kv,
            workspace_buffer=_xmla_ws,
            qk_nope_head_dim=_xmla_nope,
            kv_lora_rank=_xmla_ckv,
            qk_rope_head_dim=_xmla_kpe,
            block_tables=_xmla_bt,
            seq_lens=_xmla_sl,
            max_seq_len=_xmla_seq,
            bmm1_scale=1.0 / _math3.sqrt(_xmla_D),
            bmm2_scale=1.0,
        )

    # rope_quantize_fp8_append_paged_kv_cache (fused RoPE+FP8+append, GQA).
    with contextlib.suppress(Exception):
        from flashinfer.rope import (
            rope_quantize_fp8_append_paged_kv_cache as _rqfap,
        )

        _rqfap_nnz, _rqfap_Hq, _rqfap_Hk = 16, 8, 2
        _rqfap_rope, _rqfap_nope = 64, 64
        _rqfap_d = _rqfap_rope + _rqfap_nope
        _rqfap_NP, _rqfap_PS = 4, 16
        _rqfap_q_rope = torch.randn(
            _rqfap_nnz, _rqfap_Hq, _rqfap_rope, dtype=torch.bfloat16, device=device
        )
        _rqfap_k_rope = torch.randn(
            _rqfap_nnz, _rqfap_Hk, _rqfap_rope, dtype=torch.bfloat16, device=device
        )
        _rqfap_q_nope = torch.randn(
            _rqfap_nnz, _rqfap_Hq, _rqfap_nope, dtype=torch.bfloat16, device=device
        )
        _rqfap_k_nope = torch.randn(
            _rqfap_nnz, _rqfap_Hk, _rqfap_nope, dtype=torch.bfloat16, device=device
        )
        _rqfap_v = torch.randn(
            _rqfap_nnz, _rqfap_Hk, _rqfap_d, dtype=torch.bfloat16, device=device
        )
        _rqfap_t = torch.arange(4096, dtype=torch.float32, device=device)
        _rqfap_inv = 1.0 / (
            1e4
            ** (
                torch.arange(0, _rqfap_rope, 2, dtype=torch.float32, device=device)
                / _rqfap_rope
            )
        )
        _rqfap_cache = torch.cat(
            [
                torch.cos(_rqfap_t.unsqueeze(-1) * _rqfap_inv.unsqueeze(0)),
                torch.sin(_rqfap_t.unsqueeze(-1) * _rqfap_inv.unsqueeze(0)),
            ],
            dim=-1,
        )
        _rqfap_pos = torch.arange(_rqfap_nnz, dtype=torch.int32, device=device)
        _rqfap_k_cache = torch.zeros(
            _rqfap_NP,
            _rqfap_PS,
            _rqfap_Hk,
            _rqfap_d,
            dtype=torch.float8_e4m3fn,
            device=device,
        )
        _rqfap_v_cache = torch.zeros_like(_rqfap_k_cache)
        _rqfap_kv_indices = torch.arange(_rqfap_NP, dtype=torch.int32, device=device)
        _rqfap_kv_indptr = torch.tensor(
            [0, _rqfap_NP // 2, _rqfap_NP], dtype=torch.int32, device=device
        )
        _rqfap_batch_indices = torch.cat(
            [
                torch.zeros(_rqfap_nnz // 2, dtype=torch.int32, device=device),
                torch.ones(_rqfap_nnz // 2, dtype=torch.int32, device=device),
            ]
        )
        _rqfap_positions = torch.arange(
            _rqfap_nnz, dtype=torch.int32, device=device
        ) % (_rqfap_nnz // 2)
        _rqfap(
            _rqfap_q_rope,
            _rqfap_k_rope,
            _rqfap_q_nope,
            _rqfap_k_nope,
            _rqfap_v,
            _rqfap_cache,
            _rqfap_pos,
            (_rqfap_k_cache, _rqfap_v_cache),
            _rqfap_kv_indices,
            _rqfap_kv_indptr,
            _rqfap_batch_indices,
            _rqfap_positions,
            is_neox=False,
            page_size=_rqfap_PS,
            kv_layout="NHD",
        )

    # ── SM120 FP8 self-attention with separate Q/K/V ─────────────────────────────
    if torch.cuda.get_device_capability() in ((12, 0), (12, 1)):
        _fmha_B, _fmha_S, _fmha_H, _fmha_D = 1, 128, 4, 128
        _fmha_shape = (_fmha_B, _fmha_S, _fmha_H, _fmha_D)
        _fmha_q = torch.randn(_fmha_shape, dtype=torch.bfloat16, device=device)
        _fmha_k = torch.randn_like(_fmha_q)
        _fmha_v = torch.randn_like(_fmha_q)
        _fmha_q_scale = max(_fmha_q.abs().max().float().item() / 448.0, 1.0e-12)
        _fmha_k_scale = max(_fmha_k.abs().max().float().item() / 448.0, 1.0e-12)
        _fmha_v_scale = max(_fmha_v.abs().max().float().item() / 448.0, 1.0e-12)
        _fmha_q = (_fmha_q / _fmha_q_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        _fmha_k = (_fmha_k / _fmha_k_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        _fmha_v = (_fmha_v / _fmha_v_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        _fmha_out = torch.empty(_fmha_shape, dtype=torch.bfloat16, device=device)
        _fmha_scale_bmm2_d = torch.tensor(
            [_fmha_v_scale], dtype=torch.float32, device=device
        )
        _fmha_scale_bmm1_d = torch.tensor(
            [_fmha_q_scale * _fmha_k_scale / (_fmha_D**0.5)],
            dtype=torch.float32,
            device=device,
        )
        fmha_v2_prefill_sm120(
            _fmha_q,
            _fmha_k,
            _fmha_v,
            _fmha_out,
            _fmha_H,
            _fmha_D,
            _fmha_S,
            scale_softmax=1.0,
            scale_bmm1=_fmha_q_scale * _fmha_k_scale / (_fmha_D**0.5),
            scale_bmm2=_fmha_v_scale,
            scale_bmm1_d=_fmha_scale_bmm1_d,
            scale_bmm2_d=_fmha_scale_bmm2_d,
            causal=True,
        )

        # GLM-4.7 has 96 query heads and 8 KV heads, each with head dimension 128.
        _glm47_q, _glm47_q_scale = to_float8(
            torch.randn((1, 128, 96, 128), dtype=torch.bfloat16, device=device)
        )
        _glm47_k, _glm47_k_scale = to_float8(
            torch.randn((1, 128, 8, 128), dtype=torch.bfloat16, device=device)
        )
        _glm47_v, _glm47_v_scale = to_float8(
            torch.randn((1, 128, 8, 128), dtype=torch.bfloat16, device=device)
        )
        _glm47_bmm1_scale = (_glm47_q_scale * _glm47_k_scale).item() / (128**0.5)
        _glm47_bmm2_scale = _glm47_v_scale.item()
        fmha_v2_prefill_deepseek(
            _glm47_q,
            _glm47_k,
            _glm47_v,
            torch.empty((1, 128, 96, 128), dtype=torch.bfloat16, device=device),
            num_heads=96,
            head_dim=128,
            seq_len=128,
            scale_softmax=1.0,
            scale_bmm1=_glm47_bmm1_scale,
            scale_bmm2=_glm47_bmm2_scale,
            scale_bmm1_d=torch.tensor(
                [_glm47_bmm1_scale], dtype=torch.float32, device=device
            ),
            scale_bmm2_d=torch.tensor(
                [_glm47_bmm2_scale], dtype=torch.float32, device=device
            ),
        )

        # MLA context uses expanded per-head Q/K/V, not the compressed latent cache.
        _glm47_flash_shape = (1, 128, 20, 256)
        _glm47_flash_q, _glm47_flash_q_scale = to_float8(
            torch.randn(_glm47_flash_shape, dtype=torch.bfloat16, device=device)
        )
        _glm47_flash_k, _glm47_flash_k_scale = to_float8(
            torch.randn(_glm47_flash_shape, dtype=torch.bfloat16, device=device)
        )
        _glm47_flash_v, _glm47_flash_v_scale = to_float8(
            torch.randn(_glm47_flash_shape, dtype=torch.bfloat16, device=device)
        )
        _glm47_flash_bmm1_scale = (
            _glm47_flash_q_scale * _glm47_flash_k_scale
        ).item() / (256**0.5)
        _glm47_flash_bmm2_scale = _glm47_flash_v_scale.item()
        fmha_v2_prefill_deepseek(
            _glm47_flash_q,
            _glm47_flash_k,
            _glm47_flash_v,
            torch.empty(_glm47_flash_shape, dtype=torch.bfloat16, device=device),
            num_heads=20,
            head_dim=256,
            seq_len=128,
            scale_softmax=1.0,
            scale_bmm1=_glm47_flash_bmm1_scale,
            scale_bmm2=_glm47_flash_bmm2_scale,
            scale_bmm1_d=torch.tensor(
                [_glm47_flash_bmm1_scale], dtype=torch.float32, device=device
            ),
            scale_bmm2_d=torch.tensor(
                [_glm47_flash_bmm2_scale], dtype=torch.float32, device=device
            ),
        )

    # ── Minimax Sparse Attention (MSA) numeric ops (SM120/SM121) ─────────────────
    # M3 shapes: indexer 4 index heads / 1 index-kv-head; attention 64 qo / 4 kv,
    # topk=16 blocks of 128 tokens. Traces dump before launch, so the JSONs appear
    # on any GPU; the kernels themselves require SM120/SM121.
    with contextlib.suppress(Exception):
        import flashinfer.msa_ops as _msa

        _msa_BLK = 128
        _msa_dev, _msa_dt = device, torch.bfloat16

        _idx_seqs_q, _idx_seqs_k = [128, 128], [2048, 2048]
        _idx_cu_q = torch.tensor(
            [0] + list(torch.tensor(_idx_seqs_q).cumsum(0)),
            dtype=torch.int32,
            device=_msa_dev,
        )
        _idx_cu_k = torch.tensor(
            [0] + list(torch.tensor(_idx_seqs_k).cumsum(0)),
            dtype=torch.int32,
            device=_msa_dev,
        )
        _idx_tq, _idx_tk = int(_idx_cu_q[-1]), int(_idx_cu_k[-1])
        _idx_Hq, _idx_Hkv = 4, 1
        _idx_q = torch.randn(_idx_tq, _idx_Hq, 128, dtype=_msa_dt, device=_msa_dev) / 3
        _idx_k = torch.randn(_idx_tk, _idx_Hkv, 128, dtype=_msa_dt, device=_msa_dev) / 3

        with contextlib.suppress(Exception):
            _msa.msa_proxy_score(_idx_q, _idx_k, _idx_cu_q, _idx_cu_k, causal=True)

        with contextlib.suppress(Exception):
            from flashinfer.msa_ops.proxy_score import _quantize_qk_to_nvfp4

            _q_fp4, _q_sf, _inv_q = _quantize_qk_to_nvfp4(_idx_q)
            _k_fp4, _k_sf, _inv_k = _quantize_qk_to_nvfp4(_idx_k)
            _msa.msa_proxy_score_fp4(
                _q_fp4,
                _k_fp4,
                _q_sf,
                _k_sf,
                _inv_q,
                _inv_k,
                _idx_cu_q,
                _idx_cu_k,
                causal=True,
            )

        # msa_proxy_score output format; 256 blocks = 32k-token context
        _ts_score = torch.randn(
            _idx_Hq, 256, _idx_tq, dtype=torch.float32, device=_msa_dev
        )
        with contextlib.suppress(Exception):
            _msa.msa_topk_select(_ts_score, 16)

        # block ids ascending and in range per (kv-head, query): the msa_topk_select format
        _sp_Hq, _sp_Hkv, _sp_topk = 64, 4, 16
        _sp_q = torch.randn(_idx_tq, _sp_Hq, 128, dtype=_msa_dt, device=_msa_dev) / 3
        _sp_k = torch.randn(_idx_tk, _sp_Hkv, 128, dtype=_msa_dt, device=_msa_dev) / 3
        _sp_v = torch.randn(_idx_tk, _sp_Hkv, 128, dtype=_msa_dt, device=_msa_dev) / 3
        _sp_idx = torch.full(
            (_sp_Hkv, _idx_tq, _sp_topk), -1, dtype=torch.int32, device=_msa_dev
        )
        _cuq_l, _cuk_l = _idx_cu_q.tolist(), _idx_cu_k.tolist()
        for _b in range(len(_idx_seqs_q)):
            _nb = (_cuk_l[_b + 1] - _cuk_l[_b] + _msa_BLK - 1) // _msa_BLK
            _keep = min(_sp_topk, _nb)
            _sp_idx[:, _cuq_l[_b] : _cuq_l[_b + 1], :_keep] = torch.arange(
                _keep, dtype=torch.int32, device=_msa_dev
            )

        with contextlib.suppress(Exception):
            _msa.msa_sparse_attention(
                _sp_q, _sp_k, _sp_v, _sp_idx, _idx_cu_q, _idx_cu_k, causal=True
            )

        _dec_B, _dec_Hq, _dec_Hkv, _dec_topk = 128, 64, 4, 16
        _dec_seqs_k = [4096] * _dec_B
        _dec_cu_k = torch.tensor(
            [0] + list(torch.tensor(_dec_seqs_k).cumsum(0)),
            dtype=torch.int32,
            device=_msa_dev,
        )
        _dec_tk = int(_dec_cu_k[-1])
        _dec_q = torch.randn(_dec_B, _dec_Hq, 128, dtype=_msa_dt, device=_msa_dev) / 3
        _dec_k = torch.randn(_dec_tk, _dec_Hkv, 128, dtype=_msa_dt, device=_msa_dev) / 3
        _dec_v = torch.randn(_dec_tk, _dec_Hkv, 128, dtype=_msa_dt, device=_msa_dev) / 3
        _dec_nb = (4096 + _msa_BLK - 1) // _msa_BLK
        _dec_idx = torch.full(
            (_dec_Hkv, _dec_B, _dec_topk), -1, dtype=torch.int32, device=_msa_dev
        )
        _dec_idx[:, :, : min(_dec_topk, _dec_nb)] = torch.arange(
            min(_dec_topk, _dec_nb), dtype=torch.int32, device=_msa_dev
        )
        with contextlib.suppress(Exception):
            _msa.msa_sparse_decode_attention(
                _dec_q,
                _dec_k,
                _dec_v,
                _dec_idx,
                cu_seqlens_k=_dec_cu_k,
                seqlen_q=1,
                causal=True,
            )

    # ── Paged MQA logits (attn_scores) — DeepSeek MLA sparse indexer (SM100/SM103/SM107) ──
    # FP8 (per-token fp32 KV scale) and FP4 (MXFP4 block-scaled). Traces dump before
    # launch, so the JSONs appear on any GPU; the kernels require SM100/SM103 or
    # Rubin (SM107). Inputs
    # are built with each template's own init (H=64, D=128).
    with contextlib.suppress(Exception):
        import flashinfer.attn_scores  # noqa: F401  (triggers @flashinfer_api registration)
        from flashinfer.trace.templates.attn_scores import (
            fp4_paged_mqa_logits_trace as _fp4_pmqa_trace,
        )
        from flashinfer.trace.templates.attn_scores import (
            fp8_paged_mqa_logits_trace as _fp8_pmqa_trace,
        )

        _pmqa_kw = dict(
            batch_size=4,
            next_n=2,
            num_heads=64,
            head_dim=128,
            block_size=64,
            max_seq_len=4096,
            device=device,
        )

        with contextlib.suppress(Exception):
            _fp8_in = _fp8_pmqa_trace.init(**_pmqa_kw)
            flashinfer.fp8_paged_mqa_logits(
                _fp8_in["q"],
                _fp8_in["kv_fused"],
                _fp8_in["weights"],
                _fp8_in["block_tables"],
                _fp8_in["seq_lens"],
                _fp8_in["max_seq_len"],
            )

        with contextlib.suppress(Exception):
            _fp4_in = _fp4_pmqa_trace.init(**_pmqa_kw)
            flashinfer.fp4_paged_mqa_logits(
                _fp4_in["q"],
                _fp4_in["q_sf"],
                _fp4_in["kv_fused"],
                _fp4_in["weights"],
                _fp4_in["block_tables"],
                _fp4_in["seq_lens"],
                _fp4_in["max_seq_len"],
            )

    # Ulysses trace schemas can be generated on CPU, independently of kernel support.
    def dump_ulysses_exchange_chunks_trace(save_dir):
        from types import SimpleNamespace

        from flashinfer.comm import UlyssesCommunicator

        # A schema-only single-rank reference. No communicator construction or
        # collective is needed; real multi-rank payloads are tested in tests/comm/.
        definition = UlyssesCommunicator.exchange_chunks.fi_trace(
            self=SimpleNamespace(world_size=1),
            x=torch.empty(1, 1, 1, 256, dtype=torch.uint8),
            dtype=torch.uint8,
        )
        path = save_dir / f"{definition['name']}.json"
        path.write_text(json.dumps(definition, indent=2) + "\n")

    dump_ulysses_exchange_chunks_trace(SAVE_DIR)

    def dump_ulysses_lowp_traces(save_dir):
        from flashinfer.comm import _ulysses_lowp as lowp

        for head_dim in (64, 128):
            q = torch.empty(1, 65, 8, head_dim, dtype=torch.bfloat16)
            mean = torch.empty(1, 8, head_dim, dtype=q.dtype)
            qs = torch.empty(1, 8, 3, dtype=torch.float32)
            ks = torch.empty(1, 8, 2, dtype=torch.float32)
            spec = lowp.payload_spec(
                batch_size=1,
                local_sequence=65,
                num_heads=8,
                head_dim=head_dim,
                world_size=8,
            )
            calls = (
                (lowp.k_sum_v_amax, dict(k=q, v=q)),
                (lowp.q_grouped_amax, dict(q=q, rank=0, world_size=8)),
                (
                    lowp.k_grouped_amax,
                    dict(k=q, k_mean_global=mean, rank=0, world_size=8),
                ),
                (
                    lowp.quant_qkv_pack,
                    dict(
                        q=q,
                        k=q,
                        v=q,
                        k_mean_global=mean,
                        q_amax_final=qs,
                        k_amax_final=ks,
                        v_scale_global=mean.float(),
                        rank=0,
                        world_size=8,
                    ),
                ),
                (
                    lowp.unpack_for_sage,
                    dict(
                        recv_u8=torch.empty(8, spec["chunk_bytes"], dtype=torch.uint8),
                        batch_size=1,
                        local_sequence=65,
                        local_heads=1,
                        head_dim=head_dim,
                        world_size=8,
                    ),
                ),
            )
            for fn, kwargs in calls:
                definition = fn.fi_trace(**kwargs)
                path = save_dir / f"{definition['name']}.json"
                path.write_text(json.dumps(definition, indent=2) + "\n")

    dump_ulysses_lowp_traces(SAVE_DIR)

    def dump_ulysses_qkv_traces(save_dir):
        from types import SimpleNamespace

        from flashinfer.comm import UlyssesCommunicator

        # Schema generation only. Real execution obtains this metadata from
        # comm.prepare_qkv(), called collectively by all ranks before inference.
        # Do not create a communicator or launch collectives in this example.
        for layout in ("sage2_sm90", "sage2_sm89_sm120"):
            metadata = SimpleNamespace(layout=layout, world_size=8, used_sequence=513)
            for head_dim in (64, 128):
                q = torch.empty(1, 65, 8, head_dim, dtype=torch.bfloat16)
                definition = UlyssesCommunicator.scatter_qkv.fi_trace(
                    q=q, k=q, v=q, workspace=metadata
                )
                path = save_dir / f"{definition['name']}.json"
                path.write_text(json.dumps(definition, indent=2) + "\n")

    dump_ulysses_qkv_traces(SAVE_DIR)

    # ── top_k_varlen (DeepSeek sparse-attention indexer top-k) ─────────────────
    # decode shape: one row per request, per-request lengths; the radix_cutlass
    # backend runs on any GPU -> top_k_varlen_n8192_k1024.json
    from flashinfer.trace.templates.topk import top_k_varlen_trace as _tkv_trace

    _tkv_in = _tkv_trace.init(
        batch_size=32, max_seq_len=8192, top_k=1024, device=device
    )
    flashinfer.top_k_varlen(**_tkv_in)

    # windowed (prefill) shape: one row per prompt token, every request's keys
    # packed along the column axis, row r ranks [row_starts[r], row_starts[r] +
    # seq_lens[r]) and returns absolute columns; served by the gvr_2 engines
    # (SM100/SM103/SM107) -> top_k_varlen_n4096_k512.json
    _tkv_cc = torch.cuda.get_device_capability()
    if flashinfer.top_k_varlen.is_backend_supported(
        "gvr_2", _tkv_cc[0] * 10 + _tkv_cc[1]
    ):
        _tkv_R, _tkv_L = 2, 2048  # two 2048-token prompts
        _tkv_logits = torch.randn(
            _tkv_R * _tkv_L, _tkv_R * _tkv_L, dtype=torch.float32, device=device
        )
        _tkv_starts = torch.tensor(
            [(r * _tkv_L) for r in range(_tkv_R) for _ in range(_tkv_L)],
            dtype=torch.int32,
            device=device,
        )
        _tkv_lens = torch.tensor(
            [i + 1 for _ in range(_tkv_R) for i in range(_tkv_L)],
            dtype=torch.int32,
            device=device,
        )
        flashinfer.top_k_varlen(
            _tkv_logits,
            _tkv_lens,
            512,
            row_starts=_tkv_starts,
            max_window_len=_tkv_L,
            absolute_indices=True,
            backend="gvr_2",
        )

    # ── Ulysses layout transforms (single-rank trace reference) ──────────────────
    # The trace template intentionally models world_size=1. Multi-rank data movement
    # is covered by tests/comm and cannot be represented by a single-process
    # flashinfer-bench reference function.
    _ulysses_owns_process_group = False
    try:
        # Only the process-group bring-up is allowed to fail quietly: it is the one
        # step this script cannot assume (no NCCL, no CUDA). A communicator or
        # collective that fails after that is a real defect, and suppressing it
        # would let this script exit 0 having silently skipped the Ulysses traces.
        if not dist.is_initialized():
            with contextlib.suppress(Exception):
                dist.init_process_group(
                    "nccl", store=dist.HashStore(), rank=0, world_size=1
                )
                _ulysses_owns_process_group = True
        if dist.is_initialized() and dist.get_world_size() == 1:
            _ulysses_x = torch.randn(
                1, 128, 8, 128, dtype=torch.bfloat16, device=device
            )
            with flashinfer.comm.UlyssesCommunicator(
                max_bytes=_ulysses_x.nbytes,
                dtype=_ulysses_x.dtype,
                backend="nccl",
                device=_ulysses_x.device,
            ) as _ulysses_comm:
                _ulysses_comm.scatter_heads(_ulysses_x)
                _ulysses_comm.gather_heads(_ulysses_x)
            # Chunk exchange takes [1, 1, world_size, chunk], so it needs its own
            # operand rather than a view of the head-major one above.
            _ulysses_chunks = torch.randn(
                1, 1, 1, 128, dtype=torch.bfloat16, device=device
            )
            with flashinfer.comm.UlyssesCommunicator(
                max_bytes=_ulysses_chunks.nbytes,
                dtype=_ulysses_chunks.dtype,
                backend="nccl",
                device=_ulysses_chunks.device,
            ) as _ulysses_chunk_comm:
                _ulysses_chunk_comm.exchange_chunks(_ulysses_chunks)
    finally:
        if _ulysses_owns_process_group:
            dist.destroy_process_group()

    # ── Token-sparse attention inputs: K/V slot lists, group unions and masks ─────
    from flashinfer.sdsa.token_sparse import group_union_masks, token_sparse_kv_indices

    token_sparse_kv_indices.fi_trace(
        save_dir=SAVE_DIR,
        positions=torch.empty(4, 2048, dtype=torch.int32),
        requests=torch.zeros(4, dtype=torch.int32),
        block_table=torch.empty(2, 64, dtype=torch.int32),
        block_tables=torch.empty(8, 2, 2048, dtype=torch.int32),
        seq_lens=torch.empty(8, dtype=torch.int32),
        requests_per_token=2,
    )

    group_union_masks.fi_trace(
        save_dir=SAVE_DIR,
        positions=torch.empty(8, 2048, dtype=torch.int32),
        query_rows=torch.arange(8, dtype=torch.int32),
        group_unions=torch.arange(2, dtype=torch.int32),
        requests=torch.zeros(2, dtype=torch.int32),
        block_table=torch.empty(1, 256, dtype=torch.int32),
        union=torch.empty(2, 8192, dtype=torch.int32),
        union_sizes=torch.empty(2, dtype=torch.int32),
        mask=torch.empty(8, 256, dtype=torch.int32),
        num_keys=16384,
    )

    # Selected NVFP4 KV tokens to FP8 for token-sparse attention, from key positions.
    from flashinfer.sdsa.token_sparse import (
        compact_nvfp4_kv_cache,
        gather_nvfp4_kv_cache_by_position,
    )

    _nvfp4_kv = dict(
        paged_kv_cache=tuple(
            torch.empty(4, 1, 64, 128, dtype=torch.uint8) for _ in range(2)
        ),
        kv_cache_sf=tuple(
            torch.empty(4, 1, 64, 16, dtype=torch.float8_e4m3fn) for _ in range(2)
        ),
        positions=torch.empty(2, 512, dtype=torch.int32),
        block_table=torch.empty(2, 4, dtype=torch.int32),
        out=torch.empty(1025, 1, 1, 512, dtype=torch.float8_e4m3fn),
        block_tables=torch.empty(2, 2, 512, dtype=torch.int32),
        seq_lens=torch.empty(2, dtype=torch.int32),
    )

    gather_nvfp4_kv_cache_by_position.fi_trace(
        save_dir=SAVE_DIR,
        requests=torch.arange(2, dtype=torch.int32),
        requests_per_row=1,
        **_nvfp4_kv,
    )

    compact_nvfp4_kv_cache.fi_trace(
        save_dir=SAVE_DIR,
        row_groups=torch.zeros(2, dtype=torch.int32),
        group_requests=torch.zeros(1, dtype=torch.int32),
        group_offsets=torch.zeros(1, dtype=torch.int64),
        scratch=torch.empty(1155, dtype=torch.int32),
        bitmap=torch.zeros(129, dtype=torch.int32),
        max_keys=4096,
        max_capacity=1024,
        zero_row=1024,
        group_base=0,
        requests_per_row=1,
        **_nvfp4_kv,
    )

    # ── SDSA (Simplified DSA) indexer ─────────────────────────────────────────────
    from flashinfer.sdsa import (
        gather_key_sample,
        indexer_scores,
        indexer_threshold_select,
        quantize_write_index_qk_nvfp4,
        thresholds_from_sample,
        top_k_from_candidates,
    )

    indexer_scores.fi_trace(
        save_dir=SAVE_DIR,
        query=torch.empty(8, 128, dtype=torch.bfloat16),
        key_cache=torch.empty(64, 64, 128, dtype=torch.bfloat16),
        block_table=torch.empty(4, 16, dtype=torch.int32),
        context_lengths=torch.empty(4, dtype=torch.int32),
        requests=torch.arange(4, dtype=torch.int32),
        scores=torch.empty(8, 1024),
    )

    indexer_scores.fi_trace(
        save_dir=SAVE_DIR,
        query=torch.empty(8, 64, dtype=torch.uint8),
        key_cache=torch.empty(64, 64, 64, dtype=torch.uint8),
        block_table=torch.empty(4, 16, dtype=torch.int32),
        context_lengths=torch.empty(4, dtype=torch.int32),
        requests=torch.arange(4, dtype=torch.int32),
        scores=torch.empty(8, 1024),
        query_scales=torch.empty(8, 8, dtype=torch.float8_e4m3fn),
        key_scales=torch.empty(64, 64, 8, dtype=torch.float8_e4m3fn),
    )

    quantize_write_index_qk_nvfp4.fi_trace(
        save_dir=SAVE_DIR,
        key=torch.empty(16, 128, dtype=torch.bfloat16),
        slots=torch.arange(16, dtype=torch.int64),
        query=torch.empty(16, 128, dtype=torch.bfloat16),
        query_rows=torch.arange(16, dtype=torch.int64),
        key_cache=torch.empty(4, 64, 64, dtype=torch.uint8),
        key_scales=torch.empty(4, 64, 8, dtype=torch.float8_e4m3fn),
        packed_query=torch.empty(16, 64, dtype=torch.uint8),
        query_scales=torch.empty(16, 8, dtype=torch.float8_e4m3fn),
    )

    indexer_threshold_select.fi_trace(
        save_dir=SAVE_DIR,
        query=torch.empty(256, 128, dtype=torch.bfloat16),
        key_cache=torch.empty(64, 64, 128, dtype=torch.bfloat16),
        row_ends=torch.empty(256, dtype=torch.int32),
        tile_requests=torch.zeros(2, dtype=torch.int32),
        block_table=torch.empty(1, 64, dtype=torch.int32),
        thresholds=torch.empty(256),
        counters=torch.empty(256, 2, dtype=torch.int32),
        candidates=torch.empty(256, 4096, 2, dtype=torch.int32),
        max_context=4096,
        top_k=2048,
        arrivals=torch.zeros(2, dtype=torch.int32),
        ranges=torch.empty(2, 256, dtype=torch.int32),
    )

    gather_key_sample.fi_trace(
        save_dir=SAVE_DIR,
        key_cache=torch.empty(64, 64, 128, dtype=torch.bfloat16),
        block_table=torch.empty(2, 32, dtype=torch.int32),
        offsets=torch.empty(128, dtype=torch.uint8),
        sample_ends=torch.empty(2, dtype=torch.int32),
        sample_keys=torch.empty(2, 128, 128, dtype=torch.bfloat16),
        samples_per_run=3,
        pages_per_run=2,
    )

    thresholds_from_sample.fi_trace(
        save_dir=SAVE_DIR,
        sample_scores=torch.empty(256, 128),
        sample_top=torch.empty(256, 64, dtype=torch.int32),
        thresholds=torch.empty(256),
        counters=torch.empty(256, 2, dtype=torch.int32),
    )

    top_k_from_candidates.fi_trace(
        save_dir=SAVE_DIR,
        candidates=torch.empty(256, 4096, 2, dtype=torch.int32),
        ranges=torch.empty(2, 256, dtype=torch.int32),
        top_keys=torch.empty(256, 2048, dtype=torch.int32),
    )

    # cuDNN token-sparse MLA: GLM geometry, physical token IDs, auto at 128 rows.
    def example_cudnn_sparse_mla():
        from flashinfer.mla import trtllm_batch_decode_with_kv_cache_mla
        from flashinfer.mla._cudnn_sparse import _get_sparse_attention_forward
        from flashinfer.trace.templates.attention import (
            trtllm_batch_decode_mla_sparse_trace,
        )

        if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
            return
        if _get_sparse_attention_forward() is None:
            return
        inputs = trtllm_batch_decode_mla_sparse_trace.init(
            batch_size=128,
            q_len_per_request=1,
            num_query_rows=128,
            num_heads=64,
            qk_nope_head_dim=192,
            num_pages=128,
            page_size=32,
            sparse_mla_top_k=2048,
            workspace_size=32 << 20,
        )
        inputs["workspace_buffer"].zero_()
        inputs["bmm1_scale"] = 1 / 16
        topk_lengths = inputs.pop("sparse_mla_top_k_lens")
        trtllm_batch_decode_with_kv_cache_mla(**inputs, backend="auto")
        trtllm_batch_decode_with_kv_cache_mla.fi_trace(
            save_dir=SAVE_DIR, **inputs, sparse_mla_top_k_lens=topk_lengths
        )

    example_cudnn_sparse_mla()


if __name__ == "__main__":
    main()
