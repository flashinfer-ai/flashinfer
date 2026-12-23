# FlashInfer Perf Benchmarking Framework -- `flashinfer_benchmark.py`

The aim of `flashinfer_benchmark.py` is to provide a single framework for benchmarking any FlashInfer kernel and replace standalone benchmarking scripts.

`bench_recurrent_kda_prefill.py --case-set h12` runs the six Kimi-K3 TP8 H12
public-API cases. `reduce_kda_h12.py` combines successful SM100a and SM103a
result files without producing a cross-shape aggregate. The benchmark defaults
to the natural device/shape dispatcher and records its resolved module; use
`--candidate-route nonpersistent` for a B200 direct-family route A/B.
`bench_recurrent_kda_prefill.py --case-set small_bh` runs the four fixed-layout
small-BH cases through the same cold-L2 CUPTI path.
`bench_recurrent_kda_prefill.py --case-set production --backend cake` runs the
complete 29-shape fixed/packed inference portfolio. Its JSON records the logical
route, every physical Cake module used (including BT16 prepare plus chain), and
the explicit per-shape dry/repeat iteration budget. Large state shapes reduce
the sample count to stay within the rotating-state capacity and set
`timing_iteration_budget.low_sample_count` when fewer than ten measured
iterations fit. `--dry-run-iters` and `--repeat-iters` request fixed iteration
counts; they are not duration targets.

## Overview

This framework provides tools to:
- Benchmark FlashInfer's Attention, GEMM, MOE, Norm, Quantization, Sampling, RoPE, Mamba, GDN, and KDA API performance from different kernel backends such as FlashAttention2/3, cuDNN, cuBLAS, CUTLASS, PrimTS, CuTe-DSL, TensorRT-LLM, and Triton
- Compare performance across different configurations
- Batch performance test multiple test cases

Currently supports testing attention, gemm, fused MOE, normalization, quantization, sampling, RoPE, Mamba, GDN (Gated Delta Net), and KDA APIs:
- Attention:
    - `BatchDecodeWithPagedKVCacheWrapper` - Decode attention with paged KV cache.
        - Also supports computationally similar `cudnn_batch_decode_with_kv_cache` and `trtllm_batch_decode_with_kv_cache`.
        - `trtllm-native` calls `trtllm_batch_decode_with_kv_cache(backend="auto")` (trtllm-gen on SM10x, XQA elsewhere; the CSV `resolved_backend` names which); `xqa` forces XQA. `cute-dsl` is the wrapper backend of that name.
        - Speculative decode is supported by setting `--s_qo > 1` (subject to backend limitations noted below).
    - `BatchPrefillWithPagedKVCacheWrapper` - Prefill attention with paged KV cache.
        - Also supports computationally similar `cudnn_batch_prefill_with_kv_cache` and  `trtllm_batch_context_with_kv_cache` (causal and non-causal). `cute-dsl` is the wrapper's CuTe DSL backend. `batch-attention` runs `flashinfer.BatchAttention` (holistic persistent prefill/decode kernel) on the same paged batch; its fixed workspace can reject large batches, in which case it is skipped.
    - `BatchPrefillWithRaggedKVCacheWrapper` - Prefill attention with ragged KV cache.
        - Also supports computationally similar `cudnn_batch_prefill_with_kv_cache` (cudnn-native) and  `trtllm_ragged_attention_deepseek` (`trtllm-native`, and `cute-dsl` with `backend="cute-dsl"`). `auto` is the wrapper's auto selection (the CSV `resolved_backend` names the pick); `cutile` needs equal q/kv lengths.
    - The three dense routines accept `--window_left`, `--logits_soft_cap` and `--sinks`; backends that cannot serve a requested mode are skipped rather than run without it.
    - `append_paged_kv_cache` - KV-cache write path: `append_paged_kv_cache`, `append_paged_mla_kv_cache` (`--kv_cache_kind mla`) and their NVFP4 quantize-append variants (`--kv_dtype nvfp4`, optional `--slot_mapping`). `--s_qo` is the per-request append length and `--s_kv` the cache length after the append; reports bandwidth only.
    - `merge_states` - cascade attention-state merge: `merge_state` for `--num_states 2`, `merge_states` for more. `--batch_size` is the token count; reports bandwidth only.
    - `BatchMLAPagedAttentionWrapper` - MLA attention proposed in DeepSeek series of models.
        - Wrapper backends: `fa2`, `fa3`, `cutlass`, `cutile` (SM100/SM103/SM107/SM12x, BF16, `s_qo=1`), `trtllm-gen` (the wrapper's own trtllm-gen backend, SM100/SM103/SM107) and `cute-dsl-rubin-mtp` (SM107 only).
        - Direct `trtllm_batch_decode_with_kv_cache_mla` backends: `trtllm-native` (backend="trtllm-gen"), `cute-dsl` and `auto` (pairs with `--autotune`). `prims-ts` runs the task-scheduled MLA decode.
        - `--sparse_mla_top_k K` benchmarks token-sparse (DSA / DeepSeek-V3.2 / GLM-5) decode on `trtllm-native`/`auto`: every query row attends `K` causally visible tokens (seeded random selection); throughput counts the selected tokens and `--refcheck` checks sampled rows against an FP32 gather oracle. With `--s_qo > 1` the KV bytes are counted per query row, so sparse MTP `tb_per_sec` is not comparable with dense MTP rows.
        - `--use_fp16_softmax` selects the SM107-only FP16-softmax trtllm-gen cubins for `trtllm-native`.
    - `trtllm_batch_decode_sparse_mla_dsv4` - DeepSeek-V4 sparse MLA (public API) with backend `trtllm-gen` (SM100/SM103/SM107) and, for `--dsv4_layer hca`, `cute-dsl` (CuTe DSL HCA kernel, FP8; listed on SM100/SM103). Supports varlen prefill-style query lengths, causal SWA and compressed-cache sparse tables (`--dsv4_layer csa`, default) or the heavily-compressed layer (`hca`: ratio-128 pool, every row attended), FP8/BF16 inputs and sampled FP32 reference checking of every backend.
    - `concat_mla_k` - MLA prefill key assembly `k = [k_nope | k_rope]` (fixed 128 heads, nope 128, rope 64; `num_tokens = batch_size * s_kv`, `--kv_dtype` bf16/fp16/fp8). Backend `cuda` (`backend="default"`). Reports bandwidth; `--refcheck` is a bit-exact `torch.cat` comparison.
    - `concat_mla_kv_quant_fp8` - fused MLA context K/V pack + FP8 cast (`flashinfer.mla_kv_pack`): bf16 `[k_nope | v]` and shared `k_pe` to fp8 `key`/`value` (`--num_kv_heads` local heads, `num_tokens = batch_size * s_kv`). Backends `specialized` (SM100+) and `auto` (the CSV `resolved_backend` names the kernel that served it); a backend that would take the torch fallback is skipped. `--refcheck` is bit-exact.
    - All four wrapper attention routines above accept `--backends prims-ts` on SM100/SM103/SM107.
- Sparse attention / DSA indexer:
    - `MSAProxyScore`, `MSASparseAttention`, `MSASparseDecode`, `MSAPipeline`, `MSATopKSelect` - MiniMax Sparse Attention ops (`flashinfer.msa_ops`, backend `cudsl` = the public call; `MSASparseDecode` also `trtllm-gen` = `trtllm_batch_decode_with_kv_cache(enable_block_sparse_attention=True)`).
        - MSA paged and packed caches use 128-token pages. In causal decode with `trtllm-gen`, the selection retains all pages that intersect the query span so the two backends mask the same tokens. `trtllm-gen` is skipped if top-k cannot retain that span or if noncausal multi-token decode is requested.
    - `paged_mqa_logits` - DSA lightning-indexer logits over a paged KV cache (`fp8_paged_mqa_logits` / `fp4_paged_mqa_logits`, `cute-dsl`). Set `--page_size` here to change the default 64-token page size.
    - `BlockSparseAttentionWrapper` - block-sparse (VSA) attention, backends `cutile`, `vsa_sm100_blk64`, `vsa_sm120_blk64`. The default is `vsa_sm120_blk64` (Cake VSA) on SM120/SM121 and `cutile` on SM100/SM103/SM107.
    - `top_k_varlen` - DSA indexer top-K KV selection (`radix`, `gvr`, `gvr_2`, `radix_cutlass`, `radix_filter`, `auto`); `--topk_mode prefill` (windowed `row_starts` mode) and `--page_size` (fused page-table output) are served by `gvr_2`/`auto`.
    - `BatchDecodeWithPagedKVCacheWrapper` and `BatchPrefillWithPagedKVCacheWrapper` accept `--backends cake` on SM100 for the Nemotron 3.5 Super NVFP4-KV geometry (32 query heads, 2 KV heads, head dimension 128, `--page_size 128`, FP8 Q/O).
- GEMM:
    - `gemm_fp8_nt_groupwise` - GEMM with FP8 data types using groupwise scaling (cutlass, trtllm, cutile (K-major), cute-dsl (SM107), auto). `--input_dtype fp8_e5m2 --mat2_dtype fp8_e5m2` (both operands) and `--scale_granularity_m 128` (= `gemm_fp8_nt_blockscaled`; needs `--tile_size 128` and `m % 128 == 0`) are CUTLASS-only modes.
    - `group_gemm_fp8_nt_groupwise` - Group GEMM with FP8 data types using groupwise scaling (cutlass; with K-major scales also cutile, deepgemm = `group_deepgemm_fp8_nt_groupwise`, cute-dsl = `group_gemm_fp8_nt_groupwise_contiguous`).
    - `bmm_fp8` - Batched matrix multiplication with FP8 inputs.
    - `mm_mxfp8` / `bmm_mxfp8` - Dense / batched MXFP8 matrix multiplication.
    - `mm_fp8` - Matrix multiplication with FP8 inputs (trtllm_low_latency with pre-shuffled weights, cutedsl_low_latency, cublas, cudnn, cutlass, auto, and prims-ts = `flashinfer.gemm.fp8_linear`).
    - `mm_fp4` - Matrix multiplication with NVFP4 / MXFP4 inputs (prims-ts = `flashinfer.gemm.fp4_linear`, NVFP4 + 128x4 only).
    - `mm_bf16_fp4` - BF16 activation x NVFP4 weight matrix multiplication.
    - `mm_bf16` - Matrix multiplication with BF16 inputs (Blackwell SM10.0+).
    - `mm_tf32` - Matrix multiplication with FP32 inputs and output, TF32 MMAs (CuTe DSL cluster split-K on SM100/SM103/SM107; cuBLAS on SM80+).
    - `bmm_bf16` - Batched matrix multiplication with BF16 inputs (Blackwell SM10.0+).
    - `tinygemm_bf16` - Small-M BF16 GEMM.
    - `router_gemm` - The shape-specialized MoE router GEMMs `mm_M1_16_K{k}_N{n}[_bf16]` (picked by `--k`, `--n`, `--out_dtype`).
    - `group_gemm_mxfp4_nt_groupwise` - MXFP8 x MXFP4 grouped GEMM (CUTLASS).
    - `masked_grouped_gemm` - Masked (G, max_m, K) grouped GEMM: deepgemm (`batch_deepgemm_fp8_nt_groupwise`), cute-dsl (`grouped_gemm_nt_masked`), cutile (`masked_bmm` / `masked_scaled_bmm`).
    - `grouped_mm` - Ragged (`m_indptr`) grouped GEMM: cudnn (`grouped_mm_{bf16,fp8,mxfp8,fp4}`), cutile (`ragged_bmm` / `ragged_scaled_bmm`).
    - `mm_nvfp4_svdquant` - NVFP4 GEMM with a fused rank-r LoRA-up correction (SVDQuant).
    - `fused_linear` - PrimsTS dense FP8 / NVFP4 GEMM with a fused `linear`, `swiglu` or `qkv_qknorm_rope` epilogue.
    - `mm_mxfp8_mxfp4` - Dense MXFP8 x MXFP4 GEMM (`flashinfer.gemm.mm_mxfp8_mxfp4`). Its only kernel is the batch-invariant one, so the backend is `batch_invariant`.
    - Batch-invariant mode: `--backends batch_invariant` runs `gemm_fp8_nt_groupwise`, `bmm_fp8`, `mm_fp4`, `mm_mxfp8`, `mm_bf16` and `mm_mxfp8_mxfp4` with `batch_invariant=True` (SM100 / SM103 / SM107). See [Batch-invariant mode](#batch-invariant-mode).
- MOE:
    - `trtllm_fp4_block_scale_moe` - MOE with FP4 quantized weights and block-wise scaling (NVFP4, MXFP4 x MXFP8, MXFP4 x BF16).
    - `trtllm_fp8_block_scale_moe` - MOE with FP8 quantized weights and block-wise scaling (DeepSeek 128x128 blocks, or MXFP8 via `--fp8_quant_type mxfp8`).
    - `trtllm_fp8_per_tensor_scale_moe` - MOE with FP8 quantized weights and per-tensor scaling (or per-channel weight scales via `--fp8_scale_granularity per_channel`).
    - `trtllm_bf16_moe` - TRT-LLM Gen BF16 x BF16 fused MoE (BlockMajorK weights).
    - `trtllm_mxint4_block_scale_moe` - TRT-LLM Gen MxInt4 weights x BF16 activations (e.g. Kimi-K2 INT4).
    - The `trtllm_*` routines take `--backends trtllm prims-ts` (Prims-TS GEMMs behind the same signature; SM100/SM103, and SM107 with a CuTe DSL that targets it) and `--routing_input precomputed` (the `*_routed_moe` APIs with packed top-k ids from a torch reference of `--routing_method`).
    - `cutlass_fused_moe` - CUTLASS fused MoE (base/fp8/nvfp4 variants with optional TP/EP)
    - `cute_dsl_fp4_block_scale_moe` - CuTe-DSL NVFP4 (W4A4) fused MoE on SM100/SM103/SM107 with SwiGLU, GeGLU-Tanh or ReLU2. W4A8/W4A16/MXFP8 are benchmarked through `unified_moe --backends cute_dsl`.
    - `cute_dsl_bf16_moe` - CuTe-DSL BF16/FP16 fused MoE for Hopper.
    - `b12x_fused_moe` - b12x (CuTe-DSL SM120/SM121) NVFP4 or W4A16 fused MoE.
    - `alphamoe_nvfp4_aligned_moe` - AlphaMoE NVFP4 megakernel (SM100/SM103) over a pre-aligned plan, or `--alphamoe_routing routed` for `alphamoe_nvfp4_routed_moe` (route alignment + MoE in one call).
    - `unified_nvfp4_moe` - `MoELayer` cross-backend NVFP4 autotune over CuTe-DSL and TRT-LLM.
    - `bgmv_moe` - Multi-LoRA BGMV shrink + expand kernels for MoE experts.
    - `moe_routing` - Standalone MoE routing kernels on the same logits: `trtllm` (`trtllm_gen_routing`, every routing method), `dsv3` (`fused_topk_deepseek`), `alphamoe` (`alphamoe_fused_router`) and `hash` (`hash_topk`, DeepSeek-V4). `--refcheck` compares each backend's expert selection with a torch reference. `deepseek_v3` needs `--n_group` and `--topk_group`.
    - `unified_moe` - Unified MoE API (`MoELayer` runners) comparison on identical inputs across the CUTLASS, cuTile, b12x, SM12x, cuDNN grouped-GEMM, TRT-LLM Gen (`trtllm`), CuTe-DSL (`cute_dsl`), Prims-TS (`prims_ts`), cuDNN Frost (`cudnn_frost`, SM107/SM120), Frost low-latency decode (`frost_low_latency`, 1-8 tokens) and Cake StepFun (`cake_stepfun`) backends. It supports BF16, NVFP4 and MXFP4 W4A4/W4A16, per-tensor FP8 W8A8/W8A16, DeepSeek block FP8 (`deepseek_fp8`), MXFP8 W8A8/W8A16, MXFP4 W4A8 and MxInt4 W4A16 with gated SwiGLU, SwiGLU-Step, GeGLU, GeGLU-Tanh, SiTU and PowLU or non-gated GELU, ReLU, SiLU, ReLU2, and Identity; filters unsupported backends at runtime; and can autotune each backend independently.
- MOE Communication: no routine yet; standalone scripts cover it. `benchmarks/moe_ep/bench_moe_ep_comm.py` times dispatch + combine of the `flashinfer.moe_ep` communication backends (launched with `torchrun`), `benchmarks/moe_ep/bench_moe_ep_split_layer.py` times one MoE layer of separate kernels (quantize + dispatch + expert computation + combine) per stage over the same backends, `benchmarks/moe_ep/bench_moe_ep_mega_layer.py` times one fused MegaMoE layer (`MoEEpMegaLayer`) of any registered MegaMoE backend, and `benchmarks/moe_ep/bench_moe_ep_fleet.py` times the layer over the Fleet/Handle transports (`nccl_ep`, `nixl_ep`), including the NCCL-EP `ep_bench` reference cases.
- AllReduce Communication:
    - `allreduce_fusion` - AllReduce fusion benchmark for multi-GPU inference. Requires `mpirun` for multi-GPU execution. Backends (`--ar_backend`, one or more): `auto`, `trtllm`, `mnnvl`, `mnnvl-cutedsl` (MNNVL CuTe DSL, bf16, SM10x), and the unfused `vllm` (`vllm_all_reduce`) and `quantized_fp8` (`quantized_all_reduce`). Patterns: every `AllReduceFusionPattern` (plain, + residual + RMSNorm, static / dynamic / per-token-group FP8, NVFP4, MXFP8, MoE reduction / finalize); unsupported backend x pattern pairs are skipped.
- Norm:
    - `rmsnorm` - Root Mean Square Layer Normalization.
    - `fused_add_rmsnorm` - Fused residual add + RMSNorm.
    - `gemma_rmsnorm` - Gemma-style RMSNorm using `(weight + 1)`.
    - `gemma_fused_add_rmsnorm` - Gemma-style fused residual add + RMSNorm.
    - `rmsnorm_quant` - RMSNorm with FP8 quantized output.
    - `fused_add_rmsnorm_quant` - Fused residual add + RMSNorm with FP8 quantized output.
    - `rmsnorm_fp4quant` - RMSNorm with FP4 quantized output (CuTe-DSL, Blackwell SM10.0+).
    - `add_rmsnorm_fp4quant` - Fused residual add + RMSNorm with FP4 quantized output (CuTe-DSL, Blackwell SM10.0+).
    - Batch-invariant mode: `--backends batch_invariant` runs `rmsnorm` with `batch_invariant=True` (SM100 / SM103 / SM107). See [Batch-invariant mode](#batch-invariant-mode).
- Quantization:
    - `mxfp8_quantize` - Quantize tensor to MxFP8 format (Blackwell SM10.0+).
    - `mxfp4_quantize` - Quantize tensor to MxFP4 format (Blackwell SM10.0+).
    - `nvfp4_quantize` - Quantize tensor to NVFP4 format with configurable scale factor layout (Blackwell SM10.0+).
    - `nvfp4_batched_quantize` - Batched NVFP4 quantization (Blackwell SM10.0+).
    - Batch-invariant mode: `--backends batch_invariant` runs `mxfp8_quantize`, `mxfp4_quantize` and `nvfp4_quantize` with `batch_invariant=True` (SM100 / SM103 / SM107). See [Batch-invariant mode](#batch-invariant-mode).
- Sampling:
    - `softmax` - Softmax with optional temperature scaling.
    - `log_softmax` - Row-wise log-softmax in fp32 with optional temperature scaling (`flashinfer.sampling.log_softmax`; SM100 / SM103 / SM107).
    - `log_probs` - The log-probability of one token id per row in fp32 (`flashinfer.sampling.log_probs`; SM100 / SM103 / SM107).
    - Batch-invariant mode: `--backends batch_invariant` runs `softmax`, `log_softmax` and `log_probs` with `batch_invariant=True` (SM100 / SM103 / SM107). See [Batch-invariant mode](#batch-invariant-mode).
    - `sampling_from_probs` - Sample token indices from probability distributions.
    - `sampling_from_logits` - Sample token indices from logits (fused softmax + sampling).
    - `top_k_sampling_from_probs` - Top-K sampling from probabilities.
    - `top_p_sampling_from_probs` - Top-P (nucleus) sampling from probabilities.
    - `top_k_top_p_sampling_from_probs` - Combined Top-K and Top-P sampling from probabilities.
    - `top_k_top_p_sampling_from_logits` - Combined Top-K and Top-P sampling from logits.
    - `min_p_sampling_from_probs` - Min-P sampling from probabilities.
    - `top_k_renorm_probs` - Renormalize probabilities after Top-K filtering.
    - `top_p_renorm_probs` - Renormalize probabilities after Top-P filtering.
    - `top_k_mask_logits` - Mask logits outside Top-K values.
    - `chain_speculative_sampling` - Chain speculative sampling for speculative decoding.
    - `top_k` - Radix-based Top-K selection.
    - `top_k_page_table_transform` - Fused Top-K with page table lookup.
    - `top_k_ragged_transform` - Fused Top-K with ragged index transform.
- RoPE (Rotary Positional Embeddings):
    - `apply_rope` - Apply RoPE with indptr/offsets.
    - `apply_rope_pos_ids` - Apply RoPE with position IDs.
    - `apply_llama31_rope` - Apply Llama 3.1 style RoPE with indptr/offsets.
    - `apply_llama31_rope_pos_ids` - Apply Llama 3.1 style RoPE with position IDs.
    - `apply_rope_with_cos_sin_cache` - Apply RoPE with precomputed cos/sin cache.
    - `mla_rope_quantize_fp8` - MLA RoPE with FP8 quantization (SM8.9+).
    - `rope_quantize_fp8` - RoPE with FP8 quantization (SM8.9+).
    - `rope_quantize_fp8_append_paged_kv_cache` - RoPE with FP8 quantization and paged KV cache append (SM8.9+).
- Mamba (Selective State Space Models):
    - `selective_state_update` - Selective state update for Mamba layers (generation phase). STP and MTP (`--cache_steps`), varlen, int16 block-scaled state, spec-decode intermediate states / dst checkpoints, Philox stochastic rounding, `--algorithm`. Backends: `flashinfer` (CUDA, base/SM90/SM100+ modules) and `triton` (reference).
    - `ssd_combined` - Mamba2 SSD chunked prefill (`flashinfer.mamba.SSDCombined`). Backends: `cute-dsl` (tcgen05 CuTe-DSL, cc major 10/11 incl. SM107) and `triton` (reference).
    - `checkpointing_ssu` - ReplaySSM checkpointing MTP decode. Backends: `flashinfer` (autotuned), `flashinfer-monolith`, `flashinfer-two-kernel`, `triton`.
    - `replayssm_materialize` - ReplaySSM prefix materialization (`flashinfer`; timed eagerly).
- GDN (Gated Delta Net linear attention, SM90+):
    - `gated_delta_rule_decode` - Single-token (T=1) gated delta rule decode. `--state_layout` selects between `gated_delta_rule_decode_pretranspose` ([B, HV, V, K] state, default) and `gated_delta_rule_decode` ([B, HV, K, V] state). `--state_dtype bfloat16` selects the BF16 state kernels (head_size=128, pretranspose only). Backends: `flashinfer` (the public API with its default `backend="auto"`: whatever FlashInfer dispatches to on this GPU), `cute` (`backend="flashinfer"`: the generic CuTe-DSL kernels), `cake_gdn` (`backend="cake_gdn"`: the Cake GDN kernels; SM100/SM103/SM107, bf16 inputs), `triton` (reference), `rubin` (`backend="rubin"`: the Rubin-tuned T=1 bf16-state kernel; SM107 only) and `rubin_ugpu` (`rubin` with uGPU localization: a `ugpu_state_pool`, each die updates the half of every state in its own memory).
    - `gated_delta_rule_mtp` - Multi-token (T>=2) gated delta rule for speculative-decoding verification, with a state pool + indices. Backends: `flashinfer`, `cute-dsl` (bfloat16 state only: the float32-state MTP API has no backend selector), `cute-dsl-wy` (output-only WY BF16-state kernel), `triton`. `--cache_replayssm` also persists the ReplaySSM raw window (SM10x).
    - `gated_delta_rule_replayssm_commit` - Fold the accepted prefix of a ReplaySSM verify into every layer's checkpoint (SM10x). Backends: `flashinfer` (auto), `simt`, `tcgen05`.
    - `chunk_gated_delta_rule` - Chunked GDN prefill over varlen sequences. Backends: `flashinfer` (library auto, also on SM110; `--use_cp` steers this row), `cute-dsl`, `cute-dsl-cp` (context-parallel), `cudnn`, `fla` (flash-linear-attention Triton baseline, perf-only).
    - `chunk_gated_delta_rule2` / `chunk_gated_delta_product` - cuDNN GDN-2 and gated delta product prefill (`cudnn`).
    - `gated_delta_rule_mtp_ucache` / `gated_delta_rule_mtp_ucache_flush` - ReplaySSM u-cache verify / verify+flush kernels (`cute-dsl`).
    - `gdn_fused_decode_step` - fused GEMV + conv1d + GDN decode step (`flashinfer`, `specialized`; SM120 registry).
- KDA (Kimi Delta Attention):
    - `recurrent_kda_prefill` - Multi-token recurrent KDA prefill with fixed, packed or ragged inputs. Backends: `flashinfer` (library auto), `cute-dsl`, `cute-dsl-persistent`, `ptx` (SM103), `small-bh`, `cudnn`, the pinned SM120 variants `flashinfer-decomp` / `flashinfer-fused`, and optional external `cutekda` / `flash-kda` baselines.
    - `recurrent_kda_decode` - T=1 and speculative (1+S) decode (`flashinfer`, `cute-dsl`).
    - `recurrent_kda_output_only` - frozen-state verify (`disable_state_update=True`; `cute-dsl`).
    - `fused_kda_decode` / `packed_fused_kda_decode` - fused conv + KDA + gated RMSNorm decode and its packed MTP form (`cute-dsl`).
- Apart from the `cake_gdn` GDN decode row, the Cake backends of these families (`backend="cake"`, Cake-only KDA/SSD exports) are not benchmarked by this harness.

## Quick Start
### Single Test Run
A test case is generally invoked as `python3 flashinfer_benchmark.py --routine <routine_name> <flags>`.

The unified MoE comparison runs the selected backends from the same routing, activation,
and weight inputs; backends without a config for the requested `--quant-variant`,
without support for the GPU, or failing a first eager call are skipped.
Supported cuTile quantization modes are `bf16`, `nvfp4`,
`nvfp4_w4a16`, `mxfp4`, `mxfp4_w4a16`, `fp8`, `fp8_w8a16`, `mxfp8`,
`mxfp8_w8a16`, and `mxfp4_w4a8`. `fp8` uses per-tensor E4M3 scaling;
`mxfp8` uses E8M0 block scales. The W8A16 modes retain BF16 activations;
`mxfp4_w4a8` uses MXFP4 weights with MXFP8 activations. A8 modes include
BF16-to-FP8 quantization before both GEMMs in the timed region. The cuDNN
grouped-GEMM backend (`cudnn`) supports `bf16`, `fp8`, `mxfp8` and `nvfp4`. This example uses the
Nemotron-3.5-Lightning MoE shape:

```bash
python3 flashinfer_benchmark.py --routine unified_moe --backends cutlass cutile cudnn --quant-variant bf16 --num_tokens 128 --hidden_size 2688 --intermediate_size 1856 --num_experts 128 --top_k 6 --activation-type Relu2 --input_dtype bfloat16 --autotune
```

CUDA graph timing is enabled by default and captures one MoE invocation per
graph replay with cold-L2 benchmarking enabled; pass `--no_cuda_graph` for eager
timing. Without `--autotune`, results are named after the backend (`cutlass`,
`cutile`, `b12x`, `cudnn`); autotuned results append `_autotune`.
CUTLASS comparisons also support `fp8` (per-tensor W8A8) and `mxfp4_w4a8`
on supported architectures. These CUTLASS runners and the cuDNN `fp8` runner take
prequantized activations, so the benchmark includes their public `prepare_activations`
conversion in the main BF16-input latency. The additional CSV columns `prequantized_median_time`
and `prequantized_std_time` (milliseconds) report the runner-only timing without
that input conversion. Per-tensor CUTLASS uses its fixed GEMM2 activation scale,
whereas cuTile dynamically scales GEMM2 input; equal precision pairs do not imply
identical quantization policies. CUTLASS `mxfp4_w4a8` requires hidden and
intermediate sizes divisible by 128; unsupported shapes are skipped.
The cuDNN grouped-GEMM `mxfp8` and `nvfp4` runners take the pre-quantized
activation pack of their config's `prepare_activations`, built once outside the
timed region; these block-scaled formats require hidden and intermediate sizes
divisible by 128.
On SM120/SM121, `--backends b12x cutile` also compares NVFP4 W4A4 (`nvfp4`)
and W4A16 (`nvfp4_w4a16`). The b12x runner exposes a single heuristic tactic;
`--autotune` does not expand its search space. MXFP4 is not supported by b12x.

Representative Qwen3.6 and Nemotron cases are in `samples/sample_testlist.txt`.

*See samples in samples/sample_testlist.txt for various example test flags.*
Example commands and outputs areas follows

```bash
# bmm_fp8
$ python3 flashinfer_benchmark.py --routine bmm_fp8 --batch_size 256 --m 1 --n 1024 --k 7168 --input_dtype fp8_e4m3 --mat2_dtype fp8_e4m3 --out_dtype bfloat16 --backends cudnn cublas cutlass --refcheck -vv --generate_repro_command
[INFO] args = Namespace(routine='bmm_fp8', no_cuda_graph=False, use_cupti=False, refcheck=True, allow_output_mismatch=False, random_seed=42, verbose=2, output_path=None, num_iters=30, dry_run_iters=5, case_tag=None, generate_repro_command=True, repro_command='', batch_size=256, m=1, n=1024, k=7168, tile_size=128, group_size=1, scale_major_mode='MN', input_dtype='fp8_e4m3', mat2_dtype='fp8_e4m3', out_dtype='bfloat16', mma_sm=1, backends=['cudnn', 'cublas', 'cutlass'], use_128x4_sf_layout=False, use_nvfp4=False, autotune=False)
[INFO] Running testBmmFp8
[INFO] FlashInfer version: 0.3.1
[VVERBOSE] gpu_name = 'NVIDIA_B200'
[INFO] To reproduce this test case, run the following command: python3 flashinfer_benchmark.py --routine bmm_fp8 --batch_size 256 --m 1 --n 1024 --k 7168 --input_dtype fp8_e4m3 --mat2_dtype fp8_e4m3 --out_dtype bfloat16 --backends cudnn cublas cutlass --refcheck -vv --generate_repro_command
[VVERBOSE] input_fp8.shape = torch.Size([256, 1, 7168])
[VVERBOSE] input_fp8.dtype = torch.float8_e4m3fn
[VVERBOSE] mat2_fp8.shape = torch.Size([256, 7168, 1024])
[VVERBOSE] mat2_fp8.dtype = torch.float8_e4m3fn
[VVERBOSE] input_inv_s = tensor(0.0109, device='cuda:0')
[VVERBOSE] input_inv_s.dtype = torch.float32
[VVERBOSE] mat2_inv_s = tensor(0.0135, device='cuda:0')
[VVERBOSE] mat2_inv_s.dtype = torch.float32
[PERF] cudnn          :: median time 0.285 ms; std 0.000 ms; achieved tflops 13.180 TFLOPs/sec; achieved tb_per_sec 0.026 TB/sec
[PERF] cublas         :: median time 0.286 ms; std 0.000 ms; achieved tflops 13.159 TFLOPs/sec; achieved tb_per_sec 0.026 TB/sec
[PERF] cutlass        :: median time 0.266 ms; std 0.001 ms; achieved tflops 14.137 TFLOPs/sec; achieved tb_per_sec 0.028 TB/sec

# non-paged (ragged) prefill
$ python3 flashinfer_benchmark.py --routine BatchPrefillWithRaggedKVCacheWrapper --backends fa2 fa3 cutlass cudnn --batch_size 16 --s_qo 1024 --s_kv 1024 --num_qo_heads 128 --num_kv_heads 128 --head_dim_qk 192 --head_dim_vo 128 --random_actual_seq_len -vv --refcheck --causal --q_dtype bfloat16 --kv_dtype bfloat16 --allow_output_mismatch --generate_repro_command --case_tag "DeepSeek-R1"
[INFO] args = Namespace(routine='BatchPrefillWithRaggedKVCacheWrapper', no_cuda_graph=False, use_cupti=False, refcheck=True, allow_output_mismatch=True, random_seed=42, verbose=2, output_path=None, num_iters=30, dry_run_iters=5, case_tag='DeepSeek-R1', generate_repro_command=True, repro_command='', backends=['fa2', 'fa3', 'cutlass', 'cudnn'], page_size=0, batch_size=16, s_qo=1024, s_kv=1024, num_qo_heads=128, num_kv_heads=128, head_dim_qk=192, head_dim_vo=128, head_dim_ckv=None, head_dim_kpe=None, q_dtype='bfloat16', kv_dtype='bfloat16', causal=True, random_actual_seq_len=True)
[INFO] Running testBatchPrefillWithRaggedKVCacheWrapper
[INFO] FlashInfer version: 0.3.1
[VVERBOSE] gpu_name = 'NVIDIA_B200'
[INFO] To reproduce this test case, run the following command: python3 flashinfer_benchmark.py --routine BatchPrefillWithRaggedKVCacheWrapper --backends fa2 fa3 cutlass cudnn --batch_size 16 --s_qo 1024 --s_kv 1024 --num_qo_heads 128 --num_kv_heads 128 --head_dim_qk 192 --head_dim_vo 128 --random_actual_seq_len -vv --refcheck --causal --q_dtype bfloat16 --kv_dtype bfloat16 --allow_output_mismatch --generate_repro_command --case_tag DeepSeek-R1
[WARNING] fa3 for routine BatchPrefillWithRaggedKVCacheWrapper is not supported on compute capability 10.0. Skipping.
[VVERBOSE] s_qo == s_kv, making actual_seq_lens_kv the same as actual_seq_lens_q
[VERBOSE] Average actual qo seq len: 327
[VERBOSE] Average actual kv seq len: 327
[VVERBOSE] actual_seq_lens_q.flatten() = tensor([103, 436, 861, 271, 107,  72, 701,  21, 615, 122, 467, 215, 331, 459,
         88, 373], dtype=torch.int32)
[VVERBOSE] actual_seq_lens_kv.flatten() = tensor([103, 436, 861, 271, 107,  72, 701,  21, 615, 122, 467, 215, 331, 459,
         88, 373], dtype=torch.int32)
[VVERBOSE] q.shape = torch.Size([5242, 128, 192])
[VVERBOSE] k.shape = torch.Size([5242, 128, 192])
[VVERBOSE] v.shape = torch.Size([5242, 128, 128])
[VVERBOSE] qo_indptr.shape = torch.Size([17])
[VVERBOSE] kv_indptr.shape = torch.Size([17])
[VVERBOSE] scale = 0.07216878364870323
[PERF] fa2            :: median time 0.495 ms; std 0.006 ms; achieved tflops 219.336 TFLOPs/sec; achieved tb_per_sec 1.736 TB/sec
[PERF] cutlass        :: median time 0.530 ms; std 0.002 ms; achieved tflops 204.674 TFLOPs/sec; achieved tb_per_sec 1.620 TB/sec
[PERF] cudnn          :: median time 0.313 ms; std 0.000 ms; achieved tflops 346.715 TFLOPs/sec; achieved tb_per_sec 2.745 TB/sec

# RMSNorm with FP8 quantized output
$ python3 flashinfer_benchmark.py --routine rmsnorm_quant --batch_size 32 --hidden_size 4096 --input_dtype bfloat16 --out_dtype fp8_e4m3 --scale 1.0 --refcheck -vv --generate_repro_command --case_tag "rmsnorm_quant_fp8_e4m3"
[INFO] Running testRmsnormQuant
[INFO] FlashInfer version: 0.6.1
[VVERBOSE] gpu_name = 'NVIDIA_B300_SXM6_AC'
[INFO] To reproduce this test case, run the following command: python3 flashinfer_benchmark.py --routine rmsnorm_quant --batch_size 32 --hidden_size 4096 --input_dtype bfloat16 --out_dtype fp8_e4m3 --scale 1.0 --refcheck -vv --generate_repro_command --case_tag rmsnorm_quant_fp8_e4m3
[VVERBOSE] input_tensor.shape = torch.Size([32, 4096])
[VVERBOSE] input_tensor.dtype = torch.bfloat16
[VVERBOSE] weight.shape = torch.Size([4096])
[VVERBOSE] out_tensor.dtype = torch.float8_e4m3fn
[VVERBOSE] scale = 1.0
[PERF] cuda           :: median time 0.003 ms; std 0.000 ms; achieved tflops 0.229 TFLOPs/sec; achieved tb_per_sec 0.140 TB/sec

# MxFP8 Quantization (Blackwell SM10.0+ only)
$ python3 flashinfer_benchmark.py --routine mxfp8_quantize --m 2048 --k 8192 --input_dtype bfloat16 --refcheck -vv --generate_repro_command --case_tag "mxfp8_quantize"
[INFO] args = Namespace(routine='mxfp8_quantize', no_cuda_graph=False, use_cupti=False, use_cuda_events=False, refcheck=True, allow_output_mismatch=False, random_seed=42, verbose=2, output_path=None, num_iters=30, dry_run_iters=5, case_tag='mxfp8_quantize', generate_repro_command=True, repro_command='', m=2048, k=8192, input_dtype='bfloat16', is_sf_swizzled_layout=True, no_sf_swizzled_layout=False, alignment=32, enable_pdl=False, backends=['cuda'], batch_size=None, global_scale=1.0, sf_layout='128x4', do_shuffle=False, sf_vec_size=16)
[INFO] Running testMxfp8Quantize
[INFO] FlashInfer version: 0.6.1
[VVERBOSE] gpu_name = 'NVIDIA_B300_SXM6_AC'
[INFO] To reproduce this test case, run the following command: python3 flashinfer_benchmark.py --routine mxfp8_quantize --m 2048 --k 8192 --input_dtype bfloat16 --refcheck -vv --generate_repro_command --case_tag mxfp8_quantize
[VVERBOSE] input_tensor.shape = torch.Size([2048, 8192])
[VVERBOSE] input_tensor.dtype = torch.bfloat16
[VVERBOSE] is_sf_swizzled_layout = True
[VVERBOSE] alignment = 32
[VVERBOSE] enable_pdl = False
[VVERBOSE] Backend cuda: x_q.shape = torch.Size([2048, 8192]), x_q.dtype = torch.float8_e4m3fn, sf.shape = torch.Size([524288]), sf.dtype = torch.uint8
[VVERBOSE] Round-trip error: 0/16777216 (0.00%) elements differ
[PERF] cuda           :: median time 0.016 ms; std 0.000 ms; achieved tflops 3.118 TFLOPs/sec; achieved tb_per_sec 3.150 TB/sec
```

### Batch Testing

Run multiple tests from a file and save results:
```bash
python3 flashinfer_benchmark.py --testlist samples/sample_testlist.txt --output_path samples/sample_testlist_output.csv
```

See `samples/sample_testlist.txt` for an example stdout output from the above command; `samples/sample_testlist_output.csv` for csv output from the same run.

The output CSV will contain detailed metrics including:
- Median execution time
- Standard deviation
- TFLOPS/sec
- Memory throughput (TB/sec)
- Input flags
- Reproducer commands if `--generate_repro_command` is provided

## Command Line Arguments
### General Flags
| Flag                     | Description                                                                                                 |
|--------------------------|-------------------------------------------------------------------------------------------------------------|
| `--routine`              | Test routine to run. See [Overview](#overview) for full list including attention, GEMM, MOE, norm, and quantization routines. |
| `--num_iters`            | Number of iterations for performance measurement                                                           |
| `--dry_run_iters`        | Number of warmup iterations                                                                                |
| `--no_cuda_graph`        | Disable CUDA graph to execute kernels outside of the graph.                                                |
| `--use_cupti`            | Use CUPTI for timing GPU kernels when available. |
| `--refcheck`             | Verify outputs match between different backends                                                            |
| `--allow_output_mismatch`| Continue testing even if outputs don't pass refcheck                                              |
| `--random_seed`          | Random seed for reproducibility                                                                            |
| `--output_path`          | Path to save CSV results                                                                                   |
| `--testlist`             | Path to a file containing a list of test cases to run in batch mode                                        |
| `--verbose`, `-v`        | Print additional information (can be used multiple times for more verbosity, e.g. `-vv`)                   |
| `--case_tag`              | Optional tag for the test case, useful for annotating or filtering results in the output CSV.              |
| `--generate_repro_command`| If set, prints a reproducer command for the test case and stores it in the output CSV.                     |
| `--backends`             | Space-separated list of backends to test, e.g. fa2, fa2_tc, fa3, auto, cudnn, cudnn-native, cutlass, trtllm, trtllm-gen, trtllm-native, prims-ts, cake, cute-dsl, cute-dsl-prims, cublas, trtllm_low_latency, batch_invariant. (`prims_ts` aliases `prims-ts`; `auto` support is routine-dependent; `batch_invariant` is described below.)|

### Batch-invariant mode
`--backends batch_invariant` runs the routine's operator with `batch_invariant=True` and uses `backend="auto"`
where the operator accepts a backend argument. This selects the
batch-invariant classes of `flashinfer.batch_invariant`, whose output bits for a row depend only on that row's inputs,
never on the batch size, the row's position in the batch or the kernel configuration (see
`flashinfer/batch_invariant/README.md`). It can be listed next to a routine's other backends, so one run compares it with them.

- `--refcheck` applies the routine's usual check against the torch reference and, for this backend, a bitwise check:
  the same rows computed alone, in a sub-batch and under a permutation of the batch must give the same bits as the whole
  batch (run-to-run too). A mismatch is an error regardless of `--allow_output_mismatch`. For `nvfp4_quantize`, whose
  refcheck compares the backends' codes and scales bit for bit, set `FLASHINFER_DISABLE_FP4_QUANT_FAST_MATH=1` so the
  `cuda` / `cute-dsl` backends take the exact path the class computes.
- cuDNN selects the batch-invariant GEMM execution plan, except for `gemm_fp8_nt_groupwise`, whose class keeps FlashInfer's
  kernel: there `--autotune` profiles the class's top configurations (reported as `batch_invariant_autotune`).
  `--autotune` also applies to the other GEMM backends that support it.
- `log_softmax`, `log_probs` and `mm_mxfp8_mxfp4` use `batch_invariant` as their sole benchmark backend and select it by default.
- `rmsnorm` runs cuDNN's batch-invariant RMSNorm plan; the warm-up builds its graph, so the timed calls are the kernel's.
  `benchmarks/bench_batch_invariant_rmsnorm.py` measures the host time of an eager call against the regular `rmsnorm`.

### Attention Flags
| Flag                     | Description                                                                                                 |
|--------------------------|-------------------------------------------------------------------------------------------------------------|
| `--page_size`            | Page size for paged attention. Required for paged attention tests.                                          |
| `--batch_size`           | Number of sequences to process in parallel                                                                  |
| `--s_qo`                 | Query/output sequence length. For decode, `1` is standard decode and `>1` enables speculative decode on supported backends. |
| `--s_kv`                 | Key/value sequence length (context length)                                                                  |
| `--num_qo_heads`         | Number of query/output attention heads                                                                      |
| `--num_kv_heads`         | Number of key/value attention heads                                                                         |
| `--head_dim_qk`          | Head dimension for Q/K. Backend-dependent; PrimTS supports 64/128/256 for FMHA decode and 128/256 for FMHA context. |
| `--head_dim_vo`          | Head dimension for V/O. Usually equals head_dim_qk.                                                        |
| `--head_dim_ckv`         | Head dimension for C/K/V (MLA attention).                                                                  |
| `--head_dim_kpe`         | Head dimension for KPE (MLA attention).                                                                    |
| `--mla_softmax_rescale_threshold_log2` | MLA prims-ts only: `plan(tuning=MLAAttentionTuning(softmax_rescale_threshold_log2=...))`. A positive value skips the O rescale while a K tile raises a row maximum by at most this many binades (bound 8 for FP8, 32 for BF16). FP8 P is then quantized at `448 * 2**-T` instead of 448, which loses E4M3 precision for probabilities far below the row anchor. Default 0 keeps the exact rescale. |
| `--q_dtype`              | Data type for the query tensor. Default: bfloat16. Supports float16, bfloat16, fp8_e4m3, and fp8_e5m2 where the selected backend permits them. |
| `--kv_dtype`             | Data type for the key and value tensors. Default: bfloat16. Supports float16, bfloat16, fp8_e4m3, and fp8_e5m2 where the selected backend permits them. |
| `--v_dtype`              | Data type for the value tensor. Default: same as kv_dtype. Only the prims-ts backend accepts a V dtype different from kv_dtype, and only as `--kv_dtype bfloat16 --v_dtype fp8_e4m3` (QK-BF16/PV-FP8); other backends then read the FP8-rounded V in kv_dtype. |
| `--out_dtype`            | Data type for the output tensor. Default: same as q_dtype. Backend-dependent; PrimTS context accepts bfloat16, float16, or fp8_e4m3, while PrimTS FP8 decode accepts float16 or fp8_e4m3. FP8 ragged comparisons with non-PrimTS backends require bfloat16 or float16. |
| `--causal`               | Use causal attention masking for context/prefill. Multi-query FMHA and MLA decode use bottom-right causal masking automatically. |
| `--random_actual_seq_len`| Use random sequence lengths up to max length. If False, use max length.                                    |
| `--swa_topk`             | DSV4 sparse MLA only: sliding-window segment width. Must be 128.                                           |
| `--compressed_topk`      | DSV4 sparse MLA only: maximum compressed-cache rows selected per query. Default: 1920.                    |
| `--compressed_kv_len`    | DSV4 sparse MLA only: compressed-cache rows per request. Default: `ceil(s_kv / 4)`.                       |
| `--compressed_page_size` | DSV4 sparse MLA only: compressed-cache page size. Default: 64.                                             |
| `--kv_layout`            | DSV4 sparse MLA and `append_paged_kv_cache` only: `HND` (default) or `NHD` for the KV-cache pools.          |
| `--dsv4_layer`           | DSV4 sparse MLA only: `csa` (default; ratio-4 pool, `--compressed_topk` rows) or `hca` (ratio-128 pool, every row attended; enables `cute-dsl`). |
| `--sparse_mla_top_k`     | `BatchMLAPagedAttentionWrapper` only: token-sparse MLA decode attending K selected tokens per query row (`trtllm-native`/`auto`). Default 0 (dense). |
| `--window_left`          | Dense decode/prefill routines: left sliding-window size (`-1`, the default, disables it). Backends without window support are skipped. `tflops` and `tb_per_sec` count only the in-window keys. |
| `--logits_soft_cap`      | Dense decode/prefill routines: logits soft-cap (`0`, the default, disables it). Served by fa2/fa3/auto (and cute-dsl paged prefill). |
| `--sinks`                | Dense decode/prefill routines: learned per-head attention-sink logit (GPT-OSS style). fa2/fa3/auto paged prefill run it through `BatchAttentionWithAttentionSinkWrapper`. |
| `--use_fp16_softmax`, `--uses_spcompress` | Paged/ragged prefill (and MLA `trtllm-native`), trtllm-gen backends only: SM107-only FP16-softmax / Spcomp cubins. Other devices skip the backend. |
| `--skip_softmax_threshold_scale_factor` | Dense decode/prefill, trtllm-gen/trtllm-native (and cute-dsl decode) only. |
| `--kv_cache_kind`        | `append_paged_kv_cache` only: `mha` (default) or `mla` (ckv/kpe rows). `--kv_dtype nvfp4` selects the NVFP4 quantize-append variant. |
| `--slot_mapping`         | `append_paged_kv_cache --kv_cache_kind mha --kv_dtype nvfp4` only: the slot-mapping variant. |
| `--num_states`           | `merge_states` only: attention states merged per token (default 2, which calls `merge_state`). |

### GEMM Flags
| Flag                     | Description                                                                                                 |
|--------------------------|-------------------------------------------------------------------------------------------------------------|
| `--m`                    | Number of rows of matrix A and output matrix (GEMM M dimension)                                            |
| `--n`                    | Number of columns of matrix B and output matrix (GEMM N dimension)                                         |
| `--k`                    | Number of columns of matrix A / rows of matrix B (GEMM K dimension)                                        |
| `--tile_size`            | Tile size for the GEMM operation (affects performance and scaling)                                         |
| `--group_size`           | Number of groups for group GEMM (batching multiple GEMMs together)                                         |
| `--scale_major_mode`     | Layout for FP8 scaling: `MN` (per output tile) or `K` (per input tile)                                     |
| `--out_dtype`            | Output data type: `bfloat16` or `float16`                                                                  |
| `--mma_sm`               | Number of SMs to use for the MMA operation (1 or 2)                                                        |
| `--input_dtype`          | Data type for input matrix (for FP8 GEMM, e.g. `fp8_e4m3`)                                                 |
| `--mat2_dtype`           | Data type for second matrix (for FP8 GEMM, e.g. `fp8_e4m3`)                                                |
| `--use_128x4_sf_layout`  | Use 128x4 scale/format layout for FP4 GEMM (for `mm_fp4` routine)                                          |
| `--use_nvfp4`            | Whether to use nvfp4 quantization or mxfp4 quantization, defaults to False.(for `mm_fp4` routine)          |
| `--autotune`             | Enable autotune for supported operation (`mm_fp4`, `bmm_fp8`, `mm_fp8`, `bmm_mxfp8`, `mm_mxfp8`, `mm_bf16`, `mm_tf32`, `bmm_bf16` routines; the `batch_invariant` backend of `gemm_fp8_nt_groupwise`) |
| `--bias`                 | Use bias for `mm_bf16` (Enabled for TGV backend), `tinygemm_bf16`, `mm_nvfp4_svdquant`, `fused_linear` (`linear` / `swiglu` epilogues only) |
| `--scale_granularity_m`  | `gemm_fp8_nt_groupwise`: rows per A scale; `128` benchmarks `gemm_fp8_nt_blockscaled` (CUTLASS only)       |
| `--expected_m`           | `masked_grouped_gemm`: requested mean valid rows per group (default `m // 2`). The CSV column records this request; the log prints the mean actually drawn |
| `--rank`                 | `mm_nvfp4_svdquant`: LoRA rank (multiple of 32)                                                            |
| `--epilogue`             | `fused_linear`: `linear`, `swiglu` (output N/2) or `qkv_qknorm_rope` (N % 384 == 0)                        |

### MOE Flags
| Flag                     | Description                                                                                                 |
|--------------------------|-------------------------------------------------------------------------------------------------------------|
| `--num_tokens`           | Number of input tokens                                                                                     |
| `--hidden_size`          | Hidden dimension size                                                                                      |
| `--intermediate_size`    | Intermediate dimension size (FF layer dimension)                                                           |
| `--num_experts`          | Total number of experts                                                                                    |
| `--top_k`                | Number of experts to route to per token                                                                    |
| `--n_group`              | Number of expert groups (for DeepSeek routing). Default: 1                                                 |
| `--topk_group`           | Number of groups to consider for top-k routing. Default: 1                                                 |
| `--routed_scaling_factor`| Scaling factor for routing. Default: 2.5                                                                   |
| `--local_expert_offset`  | Offset of local experts in global expert space. Default: 0                                                 |
| `--local_num_experts`    | Number of experts handled by this device. Default: equals num_experts                                      |                                                                    |
| `--routing_method`       | Routing method: `default`, `renormalize`, `deepseek_v3`, `llama4`, `renormalize_naive`, `topk`, `sigmoid_renorm`, `minimax2`, `sigmoid`, `topk_sigmoid`, `logit_bias_sigmoid_renorm`, `logit_bias_sigmoid` (all `RoutingMethodType` values; the `logit_bias_*` methods need `--use_routing_bias`), or `hash` (`moe_routing` only). Default: `deepseek_v3`. |
| `--backends`             | `trtllm_*` routines: `trtllm` (default) and/or `prims-ts`. `moe_routing`: `trtllm`, `dsv3`, `alphamoe`, `hash` (default: all that implement the routing method, except `alphamoe`, which runs only when named). `unified_moe`: see the routine description. A backend that rejects the configuration is reported and skipped; the other backends still produce rows. |
| `--routing_input`        | `trtllm_*` routines: `logits` (default, in-kernel routing) or `precomputed` (`*_routed_moe` APIs with packed top-k ids) |
| `--fp8_quant_type`       | `trtllm_fp8_block_scale_moe`: `deepseek` (default, 128x128 FP8 blocks) or `mxfp8`                           |
| `--fp8_scale_granularity`| `trtllm_fp8_per_tensor_scale_moe`: `per_tensor` (default) or `per_channel` (`trtllm_fp8_per_channel_scale_moe`) |
| `--swiglu_alpha` / `--swiglu_beta` / `--swiglu_limit` | gpt-oss style SwiGLU parameters (`trtllm_*` routines where the API accepts them, `cutlass_fused_moe`) |
| `--gemm_bias`            | Add FC1/FC2 expert biases (`trtllm_fp4_block_scale_moe`)                                                    |
| `--refcheck` (`trtllm_*` routines) | `trtllm_bf16_moe`, `trtllm_mxint4_block_scale_moe` and `--fp8_quant_type mxfp8` compare the output with a BF16 torch reference. The other modes use synthetic scales, so they compare a `--routing_input precomputed` call with its logits-routed twin and each later backend with the first; a line with neither prints a warning. |
| `--valid_hidden_size` / `--valid_intermediate_size` | `trtllm_*` routines: unpadded sizes when `--hidden_size` / `--intermediate_size` are padded (e.g. GPT-OSS 3072/2944 with valid 2880/2880) |
| `--num_fused_shared_experts` | Fused shared experts appended to the routed experts (`trtllm_fp4/fp8_block_scale_moe`, DeepSeekV3 routing, logits input) |
| `--alphamoe_routing`     | `alphamoe_nvfp4_aligned_moe`: `aligned` (default, pre-aligned plan) or `routed` (`alphamoe_nvfp4_routed_moe`) |
| `--tile_tokens_dim` / `--hash_vocab_size` | `moe_routing`: trtllm token tile (default 8) / hash-routing vocabulary (default 129280)  |
| `--use_shuffled_weight`  | Whether to use shuffled weight layout                                                                      |
| `--weight_layout`        | Weight layout: 0=MajorK, 1=MajorMn,  2=BlockMajorK. Default: 0                                             |
| `--use_routing_bias`     | Whether to use routing bias                                                                                |
| `--use_routing_scales_on_input` | Whether to use routing scales on input (for Llama4 routing)                                         |
| `--input_dtype`          | Data type of the input hidden states. Default: bfloat16                                                    |
| `--weight_dtype`         | Data type of the weights (before quantization). Default: bfloat16                                          |
| `--cutlass_variant`      | CUTLASS MoE variant: `base` (no quant), `fp8` (per-tensor FP8), `nvfp4` (FP4 block-scale)                   |
| `--quantized_input`      | For `nvfp4` only: quantize input activations to FP4                                                         |
| `--tp_size`              | Tensor-parallel world size                                                                                  |
| `--tp_rank`              | Tensor-parallel rank                                                                                        |
| `--ep_size`              | Expert-parallel world size                                                                                  |
| `--ep_rank`              | Expert-parallel rank                                                                                        |
| `--activation-type`      | Activation function: `Swiglu` (default), `Geglu`, `SwigluStep` (clipped SwiGLU, limit=7.0), `Relu2`, etc.  |
| `--autotune`             | Enable autotune for supported operation (all `trtllm_*` routines, `cutlass_fused_moe`, `cute_dsl_*`, `unified_moe`) |

### MOE Routing Method Compatibility

| Routing Method         | Requirements | Compatible MOE Types |
|------------------------|--------------|---------------------|
| **deepseek_v3**        | `top_k <= 8`, `topk_group <= 4`, requires `--n_group`, `--topk_group`, `--routed_scaling_factor`, `--use_routing_bias` | FP4, FP8 Block Scale |
| **renormalize**        | `top_k == 1` for FP8 Block Scale, `top_k <= 8` for FP4. Do NOT use `--n_group` or `--topk_group` | All MOE types |
| **llama4**             | `top_k == 1`, requires `--routed_scaling_factor`, `--use_routing_bias`, `--use_routing_scales_on_input`. Do NOT use `--n_group` or `--topk_group` | FP8 Per-Tensor |
| **renormalize_naive**  | `top_k == 1` for FP8 Block Scale, `top_k <= 8` for FP4. Do NOT use `--n_group` or `--topk_group` | FP4 primarily |

Notes:
- Group parameters (`--n_group`, `--topk_group`) are ONLY used with DeepSeekV3 routing method. Using them with other routing methods will cause the error: "Routing kernel with groups implies DeepSeekV3 routing method."
- Different MOE kernel implementations have different `top_k` constraints. FP8 MOE kernels (both Block Scale and Per-Tensor) have stricter limits than FP4 for non-DeepSeekV3 routing methods.
- FP8 MOE kernels require integer values for group parameters, while FP4 MOE kernels accept optional values.
- CUTLASS fused MoE (`cutlass_fused_moe`) ignores `--routing_method`, `--n_group`, and `--topk_group`; it computes routing via softmax+top-k internally from the provided logits.

### AllReduce Communication Flags (allreduce_fusion)
The `allreduce_fusion` routine benchmarks AllReduce fusion operations for multi-GPU inference. It must be launched with `mpirun`. Both oneshot and twoshot strategies are benchmarked automatically and reported side by side, except for the MoE patterns and the `mnnvl-cutedsl`, `vllm` and `quantized_fp8` backends, which write one row. `vllm` needs an even world size of at most 8 and is timed without CUDA graphs; `quantized_fp8` is bf16-only with a power-of-two world size.

| Flag                     | Description                                                                                                 |
|--------------------------|-------------------------------------------------------------------------------------------------------------|
| `--num_tokens`           | Number of tokens (rows) in the input tensor. Default: 64                                                   |
| `--hidden_size`          | Hidden dimension size. Default: 4096                                                                       |
| `--input_dtype`          | Data type for input tensors: `bfloat16` (default) or `float16`                                             |
| `--ar_backend`           | One or more of `auto` (default), `trtllm`, `mnnvl`, `mnnvl-cutedsl`, `vllm`, `quantized_fp8`              |
| `--pattern`              | Fusion pattern, e.g. `allreduce` (default), `ar_residual_rmsnorm`, `ar_residual_rmsnorm_{fp8,out_fp8,fp4,out_fp4,dynamic_fp8,out_dynamic_fp8,group_fp8,out_group_fp8,mxfp8,out_mxfp8}`, `moe_reduction`, `moe_finalize`, `moe_finalize_fp8` |
| `--layout_code`          | Scale layout for the NVFP4 / MXFP8 patterns: `swizzled_128x4` (default), `swizzled_8x4` (NVFP4 on `trtllm` only), `linear`; rejected for other patterns        |
| `--block_quant_group_size` / `--weight_bias` / `--fp32_acc` | Group size of the group-FP8 patterns (must divide `--hidden_size`); RMSNorm weight bias (1.0 = Gemma; RMSNorm patterns only); FP32 accumulation (trtllm non-MoE patterns only; other backends/patterns are skipped with a `[WARNING]`) |
| `--top_k` / `--shared_expert` | MoE patterns' experts per token (default 8; also selects the mnnvl-cutedsl preset, which must match exactly: default 10 when that backend is requested) and shared-expert add (`moe_finalize*` only) |
| `--validate`             | Run correctness validation before benchmarking: residual / norm outputs against a torch reference, quantized outputs dequantized with their scales (`moe_reduction`: finite values only) |

**Launch Examples:**
```bash
# Basic allreduce with auto backend
mpirun -np 8 python benchmarks/flashinfer_benchmark.py \
    --routine allreduce_fusion \
    --num_tokens 64 --hidden_size 4096

# With specific backend
mpirun -np 8 python benchmarks/flashinfer_benchmark.py \
    --routine allreduce_fusion \
    --num_tokens 64 --hidden_size 4096 \
    --ar_backend mnnvl

# AllReduce + Residual + RMSNorm fusion
mpirun -np 8 python benchmarks/flashinfer_benchmark.py \
    --routine allreduce_fusion \
    --num_tokens 64 --hidden_size 4096 \
    --pattern ar_residual_rmsnorm

# With validation
mpirun -np 8 python benchmarks/flashinfer_benchmark.py \
    --routine allreduce_fusion \
    --num_tokens 64 --hidden_size 4096 \
    --validate
```

### Norm Flags
| Flag                     | Description                                                                                                 |
|--------------------------|-------------------------------------------------------------------------------------------------------------|
| `--batch_size`           | Batch size (number of sequences)                                                                           |
| `--hidden_size`          | Hidden dimension size                                                                                      |
| `--num_heads`            | Number of heads for 3D input shape (batch, num_heads, hidden_size). Optional; if not set, uses 2D shape.   |
| `--input_dtype`          | Input data type: `bfloat16` (default) or `float16`                                                         |
| `--eps`                  | Epsilon for numerical stability. Default: 1e-6                                                             |
| `--enable_pdl`           | Enable programmatic dependent launch                                                                       |
| `--scale`                | Scale factor for FP8 quantization (used by `rmsnorm_quant`, `fused_add_rmsnorm_quant`). Default: 1.0       |
| `--out_dtype`            | Output dtype: `fp8_e4m3`, `fp8_e5m2` (for FP8 quant); `nvfp4`, `mxfp4` (for FP4 quant). Default: `fp8_e4m3`|
| `--use_global_scale`     | Use global scale factor for NVFP4 format (FP4 routines only)                                               |
| `--is_sf_swizzled_layout`| Use swizzled scale factor layout for tensor core GEMM (FP4 routines only)                                  |
| `--backends`             | Backend to test. Defaults to `cute-dsl` for rmsnorm/rmsnorm_quant/fused_add_rmsnorm/fused_add_rmsnorm_quant/gemma_rmsnorm/gemma_fused_add_rmsnorm/rmsnorm_fp4quant/add_rmsnorm_fp4quant (CuTe-DSL kernels) and `cuda` otherwise. Pass `--backends cuda` to force the CUDA JIT fallback (set `FLASHINFER_USE_CUDA_NORM=1` to actually run the CUDA path). `--backends batch_invariant` (rmsnorm only, SM100 / SM103 / SM107) runs `rmsnorm(batch_invariant=True)`, the cuDNN Frontend's batch-invariant class. |

### Quantization Flags
| Flag                     | Description                                                                                                 |
|--------------------------|-------------------------------------------------------------------------------------------------------------|
| `--m`                    | Number of rows in input tensor                                                                             |
| `--k`                    | Number of columns in input tensor (must be divisible by 32)                                                |
| `--input_dtype`          | Input data type: `bfloat16` (default) or `float16`                                                         |
| `--is_sf_swizzled_layout`| Use swizzled layout for scale factors. Default: True                                                       |
| `--no_sf_swizzled_layout`| Disable swizzled layout for scale factors                                                                  |
| `--alignment`            | sfVecSize for quantization. Default: 32                                                                    |
| `--enable_pdl`           | Enable programmatic dependent launch                                                                       |
| `--batch_size`           | Batch size for batched quantization (`nvfp4_batched_quantize` only)                                        |
| `--global_scale`         | Global scale factor for NVFP4 quantization. Default: 1.0                                                   |
| `--sf_layout`            | Scale factor layout for FP4 quantization: `128x4` (default), `8x4`, or `linear`                             |
| `--do_shuffle`           | Shuffle scale factors for TRTLLM backend (`nvfp4_quantize` only)                                           |
| `--sf_vec_size`          | Scale factor vector size for NVFP4 quantization. Default: 16                                               |
| `--backends`             | Backend to test: `cuda` (default), `cute-dsl`, `batch_invariant` (`mxfp8_quantize`, `mxfp4_quantize`, `nvfp4_quantize`; see [Batch-invariant mode](#batch-invariant-mode)) |

### Sampling Flags
| Flag                     | Description                                                                                                 |
|--------------------------|-------------------------------------------------------------------------------------------------------------|
| `--batch_size`           | Batch size (number of sequences)                                                                           |
| `--vocab_size`           | Vocabulary size                                                                                            |
| `--input_dtype`          | Input data type for logits: `float32` (default), `float16`, or `bfloat16`                                  |
| `--top_k`                | Top-K value for top-k sampling. Default: 50                                                                |
| `--top_p`                | Top-P threshold for top-p (nucleus) sampling. Default: 0.9                                                 |
| `--min_p`                | Min-P threshold for min-p sampling. Default: 0.1                                                           |
| `--temperature`          | Temperature for softmax. Default: 1.0                                                                      |
| `--filter_apply_order`   | Order of applying top-k and top-p filters: `top_k_first` (default) or `joint`                              |
| `--num_speculate_tokens` | Number of speculative tokens for chain speculative sampling. Default: 5                                    |
| `--max_len`              | Max sequence length for `top_k_page_table_transform` and `top_k_ragged_transform`. Default: 4096           |
| `--num_rows`             | Number of rows for `top_k_page_table_transform` and `top_k_ragged_transform`. Defaults to batch_size       |
| `--backends`             | Backend to test: `cuda` (default) or `batch_invariant` for `softmax`; `batch_invariant` only (and the default) for `log_softmax` and `log_probs`. See [Batch-invariant mode](#batch-invariant-mode) |

### RoPE Flags
| Flag                     | Description                                                                                                 |
|--------------------------|-------------------------------------------------------------------------------------------------------------|
| `--batch_size`           | Batch size (number of sequences)                                                                           |
| `--seq_len`              | Sequence length (qkv_len or kv_len)                                                                        |
| `--num_qo_heads`         | Number of query/output heads                                                                               |
| `--num_kv_heads`         | Number of key/value heads                                                                                  |
| `--head_dim`             | Head dimension                                                                                             |
| `--rotary_dim`           | Rotary dimension (defaults to head_dim if not specified)                                                   |
| `--no_rope_dim`          | Number of dimensions without RoPE (for MLA). Default: 0                                                    |
| `--input_dtype`          | Input data type: `float16` (default) or `bfloat16`                                                         |
| `--quant_dtype`          | Quantized data type for FP8 routines: `fp8_e4m3` (default) or `fp8_e5m2`                                   |
| `--rope_scale`           | RoPE scaling factor. Default: 1.0                                                                          |
| `--rope_theta`           | RoPE theta base frequency. Default: 10000.0                                                                |
| `--interleave`           | Use interleaved rotary embedding (GPT-J style)                                                             |
| `--page_size`            | Page size for paged KV cache. Default: 16                                                                  |
| `--kv_layout`            | KV cache layout: `NHD` (default) or `HND`                                                                  |
| `--low_freq_factor`      | Low frequency factor for Llama 3.1 RoPE. Default: 1.0                                                      |
| `--high_freq_factor`     | High frequency factor for Llama 3.1 RoPE. Default: 4.0                                                     |
| `--old_context_len`      | Old context length for Llama 3.1 RoPE. Default: 8192                                                       |
| `--backends`             | Backend to test: `cuda` (default)                                                                          |

### Norm / Activation / Quantization / RoPE / Sampling additions (2026-10)
New routines (all write `refcheck`-checked rows where a reference exists):

| Routine | API | Backends (CSV `backend`) | Notes |
|---|---|---|---|
| `fused_add_rmsnorm_fp8_block_quant` | `flashinfer.norm.fused_add_rmsnorm_fp8_block_quant` | `cuda` | add + RMSNorm + 1x128 block-fp8 (DeepGEMM scale layout) |
| `layernorm` | `flashinfer.layernorm` | `cute-dsl` (CUDA JIT fallback in `resolved_backend`) | bf16 in/out, fp32 gamma/beta |
| `act_and_mul` | `silu_and_mul` / `gelu_and_mul` / `gelu_tanh_and_mul` | `cuda` | `--act_type silu\|gelu\|gelu_tanh`; `--hidden_size` = output width |
| `mhc` | `flashinfer.mhc.mhc_post` / `mhc_pre_big_fuse[_with_prenorm]` | `cuda` | `--mhc_mode`, `--num_splits` |
| `gated_residual_rmsnorm`, `gated_residual_next_rmsnorm`, `rmsnorm_sigmoid_gate` | `flashinfer.*` | `cute-dsl` (forces `backend="cute"`) | SM100/103/107; hidden 8192 / head dim 64; `--norm_variant` |
| `scaled_fp4_grouped_quantize`, `mxfp8_grouped_quantize`, `silu_and_mul_scaled_nvfp4_experts_quantize`, `silu_and_mul_mxfp8_experts_quantize` | masked grouped `[B, M, K]` quantizers | `cuda` (+ `cutile` for mxfp8 grouped) | `--batch_size` = groups, `--masked_m` valid rows |
| `per_token_group_quant_8bit` | `flashinfer.quantization.per_token_group_quant_8bit` | `cutile` | `--group_size --quant_dtype --column_major_scales --scale_tma_aligned --scale_ue8m0` |
| `silu_and_mul_nvfp4_quantize` | fused SwiGLU + NVFP4 | `cute-dsl` | input `[m, 2k]` |
| `nvfp4_kv_quantize`, `nvfp4_kv_dequantize`, `nvfp4_kv_dequantize_paged` | NVFP4 KV cache (de)quant | `cuda` | paged: `--num_kv_heads --page_size --kv_layout` |
| `packbits`, `segment_packbits` | `flashinfer.packbits` | `cuda` | `--bitorder big\|little` |

New modes on existing routines: `nvfp4_quantize --per_token_activation`, `--nvfp4_4over6 env|off|mae|mse`,
fp8 input, `8x4`/`linear` layouts, cute-dsl vs cuda bitwise refcheck; RoPE `--inplace` (the `*_inplace` APIs),
`--mla_kv`, `rope_quantize_fp8 --backends cutile`; sampling `--param_mode tensor` (per-request tensors),
`--deterministic`, `--input_distribution`; top-k `--backends radix|clusters|cub` (forced through
`FLASHINFER_TOPK_ALGO`; `cuda` = library auto-dispatch), `--sorted`, `--tie_break`, `--dsa_graph_safe`,
top-k page-table `--page_size`. The Cake backend is not benchmarked by these routines.

New mode flags are written as new CSV columns and stay empty on rows that do not use them
(`blank_unused_mode_columns`), so pre-existing testlist lines keep the same CSV row.
Two existing columns change on purpose:

- `resolved_backend` is `cute-dsl` (was empty) on norm rows that ran the CuTe-DSL kernel.
- `sf_layout` is `linear` (was `128x4`) on `mxfp8_quantize --no_sf_swizzled_layout` rows. The old
  value was the unused `--sf_layout` default; the row always ran the linear layout.

### Mamba Flags
| Flag                     | Description                                                                                                 |
|--------------------------|-------------------------------------------------------------------------------------------------------------|
| `--batch_size`           | Batch size (number of sequences)                                                                           |
| `--nheads`               | Number of SSM heads                                                                                        |
| `--dim`                  | Head dimension (headdim)                                                                                   |
| `--dstate`               | SSM state size                                                                                             |
| `--ngroups`              | Number of groups for B and C matrices. `nheads` must be divisible by `ngroups`. Default: 8 |
| `--cache_steps`          | Number of steps/tokens for multi-token prediction (MTP). 0 = single-token prediction (STP). Default: 0    |
| `--input_dtype`          | Data type for input tensors (x, B, C, z): `bfloat16` (default); `selective_state_update` also takes `float16` |
| `--state_dtype`          | Data type for the SSM state cache: `bfloat16` (default), `float16`, `float32`; `selective_state_update` also `int16` (block-scaled, float32 `state_scale`); `checkpointing_ssu` / `replayssm_materialize` also `int8` and `fp8_e4m3` (block-scaled); `ssd_combined` takes `bfloat16` / `float16` only |
| `--weight_dtype`         | Data type for weight tensors (dt, D, dt_bias): `float32` (default) or `bfloat16`                           |
| `--has_z`                | Include z tensor for gating (`z * sigmoid(z)` applied to output)                                           |
| `--dt_softplus`          | Apply softplus to dt before use. Either way the effective step is small and positive (without it, dt is generated already activated) |
| `--varlen` / `--algorithm` / `--intermediate_states` / `--disable_state_update` / `--dst_checkpoint_step` / `--philox_rounds` | `selective_state_update` spec-decode and quantization modes (see `routines/mamba.py`) |
| `--seqlen` / `--chunk_size` / `--initial_states` / `--no_d` / `--d_has_hdim` | `ssd_combined` knobs                                                               |
| `--max_window` / `--prev_tokens` / `--d_split` / `--num_layers` / `--replay_prefix_len` / `--active_requests` | `checkpointing_ssu` / `replayssm_materialize` knobs                  |
| `--backends`             | Per routine, see the routine list above. Refcheck compares against the Triton / torch reference              |

### GDN Flags
Applies to the GDN routines: decode / MTP, the prefill family (`chunk_gated_delta_rule`, `chunk_gated_delta_rule2`, `chunk_gated_delta_product`), the u-cache verify routines, `gdn_fused_decode_step` and `gated_delta_rule_replayssm_commit`. A flag a routine does not read is rejected.

| Flag                          | Description                                                                                                 |
|-------------------------------|-------------------------------------------------------------------------------------------------------------|
| `--batch_size`                | Decode/MTP: number of concurrent requests. Prefill: number of sequences                                    |
| `--num_q_heads`               | Number of query heads. Default: 16                                                                         |
| `--num_k_heads`               | Number of key heads. Default: 16                                                                           |
| `--num_v_heads`               | Number of value heads (GVA when > `num_q_heads`). Default: 32                                              |
| `--head_size`                 | Head dimension (K = V = head_size). Default: 128                                                           |
| `--input_dtype`               | Data type for q/k/v/a/b tensors: `bfloat16` (default) or `float16`                                         |
| `--state_dtype`               | Recurrent state dtype: `float32` (default) or `bfloat16` (BF16 state kernels; decode/MTP, head_size=128, pretranspose). Prefill also takes `float16` / FP8 state on some backends; the u-cache routines are `bfloat16` only (their default) |
| `--state_layout`              | Decode only: `pretranspose` ([B, HV, V, K], default) or `nontranspose` ([B, HV, K, V])                     |
| `--pool_mode`                 | `single` (default, read == write slots) or `split` (pool of 2B; reads slots [0..B), writes [B..2B))        |
| `--seq_len`                   | MTP: tokens per request (>= 2, default 2). U-cache routines: 4 (default) or 8. ReplaySSM commit: window length |
| `--s_qo`                      | Prefill only: per-sequence length (the mean with `--seqlen_dist ragged`). Default: 2048                    |
| `--use_cp`                    | Prefill only: `use_cp` of `chunk_gated_delta_rule`: `auto` (default), `true` (context-parallel route) or `false` (non-CP kernel) |
| `--update_state`              | MTP only: write the final state back (`disable_state_update=False`). BF16 state always updates in-place    |
| `--cache_intermediate_states` | MTP: cache per-token intermediate states (`float32` state, or `bfloat16` state on `flashinfer` / `cute-dsl`)  |
| `--no_qk_l2norm`              | Decode/MTP: disable in-kernel Q/K L2 normalization                                                         |
| `--pool_mode indexed` / `--strided_qkv` / `--output_only` / `--use_ssm_state_indices` / `--cache_replayssm` | Decode/MTP pool and spec-decode modes (see `routines/gdn.py`)              |
| `--initial_state` / `--seqlen_dist` / `--use_state_indices` / `--checkpoint_every_n_tokens` / `--qk_l2norm_in_kernel` | Prefill workload modes                                                   |
| `--hist_len` / `--flush_rate` | U-cache routines: filled history slots per request (below `17 - seq_len` for flush) and percent of requests that fold |
| `--hidden_size` / `--conv_layout` | `gdn_fused_decode_step`: model hidden size (default 2048 with 32 value heads, else 5120) and conv-state layout |
| `--num_layers`                | `gated_delta_rule_replayssm_commit`: layers folded by one call. Default: 1                                 |
| `--backends`                  | Decode/MTP: `flashinfer` (default, `backend="auto"`), `triton`; decode also `cute` (generic CuTe-DSL kernels), `cake_gdn` (SM100/SM103/SM107, bf16 inputs) and, with `--state_dtype bfloat16`, `rubin` and `rubin_ugpu` (SM107); MTP also `cute-dsl` (bfloat16 state only), `cute-dsl-wy`. Prefill: `flashinfer` (default), `cute-dsl`, `cute-dsl-cp`, `cudnn`, `fla` (requires `pip install flash-linear-attention`; perf-only, excluded from refcheck) |

Notes:
- Refcheck compares the output and the state the call wrote (final state at its destination slots, intermediate / per-token states, or an untouched pool for output-only calls) against the torch reference in `tests/gdn/reference_delta_rule.py`. A backend that fails is reported as `[ERROR]` and loses its row; the other backends keep theirs.
- Prefill pre-L2-normalizes k and calls the kernel with `use_qk_l2norm_in_kernel=False` so the kernel and reference see identical inputs; `--qk_l2norm_in_kernel` passes raw q/k and normalizes in the kernel instead.

## `flashinfer_benchmark.py` Routine & Backend Support Matrix
The following table summarizes the support surface of each routine & backend's on various [CUDA Compute Capabilities](https://developer.nvidia.com/cuda-gpus).

Each column represents a compute capability. Backends inside cells represent supported backends. A blank cell means no backend is supported for that routine at that compute capability.

<!--
Legend:
- fa2: FlashAttention-2
- fa2_tc: FlashAttention-2 (Tensor Core)
- fa3: FlashAttention-3
- cudnn: cuDNN (via wrapper API)
- cudnn-native: cuDNN (direct API call)
- cutlass: CUTLASS
- trtllm: TensorRT-LLM
- trtllm-gen: TensorRT-LLM (generic wrapper)
- trtllm-native: TensorRT-LLM (native API)
- prims-ts: Experimental task-scheduled attention (SM100/SM103)
- cake: Cake FMHA (SM100)
-->
| Routine | 7.5 | 8.0 | 8.6 | 8.9 | 9.0 | 10.0 | 10.3 | 12.0 |
|---------|-----|-----|-----|-----|-----|-------|-------|-------|
| **BatchDecodeWithPagedKVCacheWrapper** | fa2 | fa2, fa2_tc, cudnn | fa2, fa2_tc, cudnn | fa2, fa2_tc, cudnn | fa2, fa2_tc, cudnn | fa2, fa2_tc, cudnn, trtllm-gen, trtllm-native, prims-ts, cake | fa2, fa2_tc, cudnn, trtllm-gen, trtllm-native, prims-ts | fa2, fa2_tc, cudnn |
| **BatchPrefillWithPagedKVCacheWrapper** |  | fa2, cudnn, cudnn-native | fa2, cudnn, cudnn-native | fa2, cudnn, cudnn-native | fa2, fa3, cudnn, cudnn-native | fa2, cudnn, cudnn-native, trtllm-gen, trtllm-native, prims-ts, cake | fa2, cudnn, cudnn-native, trtllm-gen, trtllm-native, prims-ts | fa2, cudnn, cudnn-native, trtllm-fmha-v2, cute-dsl-prims |
| **BatchPrefillWithRaggedKVCacheWrapper** |  | fa2, cudnn, cudnn-native | fa2, cudnn, cudnn-native | fa2, cudnn, cudnn-native | fa2, fa3, cudnn, cudnn-native | fa2, cudnn, cudnn-native, cutlass, trtllm-native, prims-ts | fa2, cudnn, cudnn-native, cutlass, trtllm-native, prims-ts | fa2, cudnn, cudnn-native, trtllm-fmha-v2, cute-dsl-prims |
| **BatchMLAPagedAttentionWrapper** |  | fa2 | fa2 | fa2 | fa2, fa3 | fa2, cutlass, trtllm-native, cute-dsl, prims-ts | fa2, cutlass, trtllm-native, prims-ts | fa2 |
| **trtllm_batch_decode_sparse_mla_dsv4** |  |  |  |  |  | trtllm-gen | trtllm-gen |  |
| **gemm_fp8_nt_groupwise** |  |  |  |  |  | cutlass, trtllm, cutile, auto, batch_invariant | cutlass, trtllm, cutile, auto, batch_invariant | cutlass, cutile, auto |
| **group_gemm_fp8_nt_groupwise** |  |  |  |  |  | cutlass, cutile, deepgemm, cute-dsl | cutlass, cutile, deepgemm, cute-dsl | cutlass, cutile |
| **bmm_fp8** |  |  |  | cudnn, cublas, auto | cudnn, cublas, auto | cudnn, cublas, cutlass, auto, batch_invariant | cudnn, cublas, cutlass, auto, batch_invariant | cudnn, cublas, cutlass, auto |
| **mm_fp8** |  |  |  | cublas, cudnn, auto | cublas, cudnn, auto | trtllm_low_latency, cutedsl_low_latency, cublas, cudnn, cutlass, prims-ts, auto | trtllm_low_latency, cutedsl_low_latency, cublas, cudnn, cutlass, prims-ts, auto | cublas, cudnn, cutlass, auto |
| **mm_fp4** |  |  |  |  |  | cudnn, trtllm, cutlass, cute-dsl, cutedsl_low_latency, prims-ts, auto, batch_invariant | cudnn, trtllm, cutlass, cute-dsl, cutedsl_low_latency, prims-ts, auto, batch_invariant | cudnn, cutlass, cute-dsl, b12x, auto |
| **mm_mxfp8** |  |  |  |  |  | cutlass, cute-dsl, cutedsl_low_latency, trtllm, cudnn, auto, batch_invariant | cutlass, cute-dsl, cutedsl_low_latency, trtllm, cudnn, auto, batch_invariant | cutlass, cudnn, b12x, auto |
| **bmm_mxfp8** |  |  |  |  |  | cudnn, auto | cudnn, auto | cudnn, cutlass, auto |
| **mm_bf16_fp4** |  |  |  |  |  | cudnn, cute-dsl, blackwell-native, blackwell-tiled | cudnn, cute-dsl, blackwell-native, blackwell-tiled | cudnn, cute-dsl, cute-dsl-native |
| **mm_bf16** |  | cudnn, cublaslt, auto | cudnn, cublaslt, auto | cudnn, cublaslt, auto | cudnn, cublaslt, tinygemm, cutile, auto | cudnn, cutlass, tgv, cublaslt, tinygemm, cutile, cute-dsl, auto, batch_invariant | cudnn, cutlass, tgv, cublaslt, tinygemm, cutile, cute-dsl, auto, batch_invariant | cudnn, cublaslt, tinygemm, cutile, cute-dsl, auto |
| **mm_tf32** |  | cublas, auto | cublas, auto | cublas, auto | cublas, auto | cute-dsl, cublas, auto | cute-dsl, cublas, auto | cublas, auto |
| **bmm_bf16** |  | cudnn, auto | cudnn, auto | cudnn, auto | cudnn, cutile, auto | cudnn, cutlass, cutile, tgv, auto | cudnn, cutlass, cutile, tgv, auto | cudnn, cutile, auto |
| **tinygemm_bf16** |  |  |  |  | tinygemm | tinygemm | tinygemm | tinygemm |
| **router_gemm** |  |  |  |  | dsv3 | dsv3 | dsv3 |  |
| **group_gemm_mxfp4_nt_groupwise** |  |  |  |  |  | cutlass | cutlass | cutlass |
| **masked_grouped_gemm** |  |  |  |  | cutile | deepgemm, cute-dsl, cutile | deepgemm, cute-dsl, cutile | cutile |
| **grouped_mm** |  | cudnn | cudnn | cudnn | cudnn, cutile | cudnn, cutile | cudnn, cutile | cudnn, cutile |
| **mm_nvfp4_svdquant** |  |  |  |  |  | cutlass, auto | cutlass, auto | cute-dsl, cute-dsl-unfused, cutlass-sm120, auto |
| **fused_linear** |  |  |  |  |  | prims-ts | prims-ts |  |
| **mm_mxfp8_mxfp4** |  |  |  |  |  | batch_invariant | batch_invariant |  |
| **trtllm_fp4_block_scale_moe** |  |  |  |  |  | trtllm | trtllm |  |
| **trtllm_fp8_block_scale_moe** |  |  |  |  |  | trtllm | trtllm |  |
| **trtllm_fp8_per_tensor_scale_moe** |  |  |  |  |  | trtllm | trtllm |  |
| **cutlass_fused_moe** |  |  |  |  |  | cutlass | cutlass |  |
| **cute_dsl_bf16_moe** |  |  |  |  | cute-dsl |  |  |  |
| **unified_moe** |  | cudnn (BF16) | cudnn (BF16) | cutlass (BF16), cutile (BF16, NVFP4/MXFP4 W4A16), cudnn (BF16, FP8) | cutlass (BF16, MXFP4 W4A16), cutile (BF16, NVFP4/MXFP4 W4A16), cudnn (BF16, FP8) | cutlass, cudnn | cutlass, cudnn | cutlass (BF16, NVFP4 W4A4), cutile (BF16, NVFP4/MXFP4 W4A4/W4A16), b12x (NVFP4 W4A4/W4A16), cudnn |
| **allreduce_fusion** |  |  |  |  |  | allreduce | allreduce |  |
| **rmsnorm** | cute-dsl | cute-dsl | cute-dsl | cute-dsl | cute-dsl | cute-dsl, batch_invariant | cute-dsl, batch_invariant | cute-dsl |
| **fused_add_rmsnorm** | cute-dsl | cute-dsl | cute-dsl | cute-dsl | cute-dsl | cute-dsl | cute-dsl | cute-dsl |
| **gemma_rmsnorm** | cute-dsl | cute-dsl | cute-dsl | cute-dsl | cute-dsl | cute-dsl | cute-dsl | cute-dsl |
| **gemma_fused_add_rmsnorm** | cute-dsl | cute-dsl | cute-dsl | cute-dsl | cute-dsl | cute-dsl | cute-dsl | cute-dsl |
| **rmsnorm_quant** | cute-dsl | cute-dsl | cute-dsl | cute-dsl | cute-dsl | cute-dsl | cute-dsl | cute-dsl |
| **fused_add_rmsnorm_quant** | cute-dsl | cute-dsl | cute-dsl | cute-dsl | cute-dsl | cute-dsl | cute-dsl | cute-dsl |
| **rmsnorm_fp4quant** |  |  |  |  |  | cute-dsl | cute-dsl |  |
| **add_rmsnorm_fp4quant** |  |  |  |  |  | cute-dsl | cute-dsl |  |
| **mxfp8_quantize** |  |  |  |  |  | cuda, cute-dsl, batch_invariant | cuda, cute-dsl, batch_invariant | cuda, cute-dsl |
| **mxfp4_quantize** |  |  |  |  |  | cuda, cute-dsl, batch_invariant | cuda, cute-dsl, batch_invariant | cuda, cute-dsl |
| **nvfp4_quantize** |  |  |  |  |  | cuda, cute-dsl, batch_invariant | cuda, cute-dsl, batch_invariant | cuda, cute-dsl |
| **nvfp4_batched_quantize** |  |  |  |  |  | cuda | cuda |  |
| **softmax** | cuda | cuda | cuda | cuda | cuda | cuda, batch_invariant | cuda, batch_invariant | cuda |
| **log_softmax** |  |  |  |  |  | batch_invariant | batch_invariant |  |
| **log_probs** |  |  |  |  |  | batch_invariant | batch_invariant |  |
| **sampling_from_probs** | cuda | cuda | cuda | cuda | cuda | cuda | cuda | cuda |
| **sampling_from_logits** | cuda | cuda | cuda | cuda | cuda | cuda | cuda | cuda |
| **top_k_sampling_from_probs** | cuda | cuda | cuda | cuda | cuda | cuda | cuda | cuda |
| **top_p_sampling_from_probs** | cuda | cuda | cuda | cuda | cuda | cuda | cuda | cuda |
| **top_k_top_p_sampling_from_probs** | cuda | cuda | cuda | cuda | cuda | cuda | cuda | cuda |
| **top_k_top_p_sampling_from_logits** | cuda | cuda | cuda | cuda | cuda | cuda | cuda | cuda |
| **min_p_sampling_from_probs** | cuda | cuda | cuda | cuda | cuda | cuda | cuda | cuda |
| **top_k_renorm_probs** | cuda | cuda | cuda | cuda | cuda | cuda | cuda | cuda |
| **top_p_renorm_probs** | cuda | cuda | cuda | cuda | cuda | cuda | cuda | cuda |
| **top_k_mask_logits** | cuda | cuda | cuda | cuda | cuda | cuda | cuda | cuda |
| **chain_speculative_sampling** | cuda | cuda | cuda | cuda | cuda | cuda | cuda | cuda |
| **top_k** | cuda | cuda | cuda | cuda | cuda | cuda | cuda | cuda |
| **top_k_page_table_transform** | cuda | cuda | cuda | cuda | cuda | cuda | cuda | cuda |
| **top_k_ragged_transform** | cuda | cuda | cuda | cuda | cuda | cuda | cuda | cuda |
| **apply_rope** | cuda | cuda | cuda | cuda | cuda | cuda | cuda | cuda |
| **apply_rope_pos_ids** | cuda | cuda | cuda | cuda | cuda | cuda | cuda | cuda |
| **apply_llama31_rope** | cuda | cuda | cuda | cuda | cuda | cuda | cuda | cuda |
| **apply_llama31_rope_pos_ids** | cuda | cuda | cuda | cuda | cuda | cuda | cuda | cuda |
| **apply_rope_with_cos_sin_cache** | cuda | cuda | cuda | cuda | cuda | cuda | cuda | cuda |
| **mla_rope_quantize_fp8** |  |  |  | cuda | cuda | cuda | cuda | cuda |
| **rope_quantize_fp8** |  |  |  | cuda | cuda | cuda | cuda | cuda |
| **rope_quantize_fp8_append_paged_kv_cache** |  |  |  | cuda | cuda | cuda | cuda | cuda |
| **selective_state_update** | triton | flashinfer, triton | flashinfer, triton | flashinfer, triton | flashinfer, triton | flashinfer, triton | flashinfer, triton | flashinfer, triton |
| **ssd_combined** |  |  |  |  |  | cute-dsl, triton | cute-dsl, triton |  |
| **checkpointing_ssu** |  | flashinfer(-monolith, -two-kernel), triton | flashinfer(-monolith, -two-kernel), triton | flashinfer(-monolith, -two-kernel), triton | flashinfer(-monolith, -two-kernel), triton | flashinfer(-monolith, -two-kernel), triton | flashinfer(-monolith, -two-kernel), triton | flashinfer(-monolith, -two-kernel), triton |
| **replayssm_materialize** |  | flashinfer | flashinfer | flashinfer | flashinfer | flashinfer | flashinfer | flashinfer |
| **gated_delta_rule_decode** |  |  |  |  | flashinfer, cute, triton | flashinfer, cute, cake_gdn, triton | flashinfer, cute, cake_gdn, triton | triton |
| **gated_delta_rule_mtp** |  |  |  |  | flashinfer, triton | flashinfer, cute-dsl, cute-dsl-wy, triton | flashinfer, cute-dsl, cute-dsl-wy, triton | triton |
| **gated_delta_rule_replayssm_commit** |  |  |  |  |  | flashinfer, simt, tcgen05 | flashinfer, simt, tcgen05 |  |
| **chunk_gated_delta_rule** |  | flashinfer, cute-dsl, cute-dsl-cp | flashinfer, cute-dsl, cute-dsl-cp | flashinfer, cute-dsl, cute-dsl-cp | flashinfer, cute-dsl, cute-dsl-cp, fla | flashinfer, cute-dsl, cute-dsl-cp, cudnn, fla | flashinfer, cute-dsl, cute-dsl-cp, cudnn, fla | flashinfer, cute-dsl, cute-dsl-cp |
| **chunk_gated_delta_rule2** / **chunk_gated_delta_product** |  |  |  |  |  | cudnn | cudnn |  |
| **gated_delta_rule_mtp_ucache(_flush)** |  |  |  |  |  | cute-dsl | cute-dsl |  |
| **gdn_fused_decode_step** |  |  |  |  |  |  |  | flashinfer, specialized |
| **recurrent_kda_prefill** |  |  |  |  |  | flashinfer, cute-dsl, cute-dsl-persistent, small-bh, cudnn | flashinfer, cute-dsl, cute-dsl-persistent, ptx, small-bh, cudnn | flashinfer, flashinfer-decomp, flashinfer-fused, cutekda, flash-kda |
| **recurrent_kda_decode** |  |  |  |  |  | flashinfer, cute-dsl | flashinfer, cute-dsl |  |
| **recurrent_kda_output_only** / **fused_kda_decode** / **packed_fused_kda_decode** |  |  |  |  |  | cute-dsl | cute-dsl |  |

GEMM routines on the compute capabilities the table above has no column for (8.7 = Orin, 10.7 = Rubin, 11.0 = Thor, 12.1). Same source: `routine_cc_to_supported_backends` in `routines/flashinfer_benchmark_utils.py`.

| GEMM routine | 8.7 | 10.7 | 11.0 | 12.1 |
|---------|-----|-----|-----|-----|
| **gemm_fp8_nt_groupwise** |  | cutlass, trtllm, cutile, cute-dsl, auto, batch_invariant | cutile | cutlass, cutile, auto |
| **group_gemm_fp8_nt_groupwise** |  | cutlass, cutile, deepgemm, cute-dsl |  | cutlass, cutile |
| **bmm_fp8** |  | cudnn, cublas, cutlass, cute-dsl, auto, batch_invariant | cudnn, cublas, cutlass, auto | cudnn, cublas, cutlass, auto |
| **mm_fp8** |  | trtllm_low_latency, cutedsl_low_latency, cublas, cudnn, cutlass, prims-ts, auto | cublas, cudnn, cutlass, auto | cublas, cudnn, cutlass, auto |
| **bmm_mxfp8** |  | cudnn, cute-dsl, auto | cudnn, auto | cudnn, cutlass, auto |
| **mm_fp4** |  | cudnn, trtllm, cutlass, cute-dsl, cutedsl_low_latency, prims-ts, auto, batch_invariant | cudnn, cutlass, auto | cudnn, cutlass, cute-dsl, b12x, auto |
| **mm_bf16_fp4** |  | cudnn, cute-dsl | cudnn, cute-dsl | cudnn, cute-dsl, cute-dsl-native |
| **mm_mxfp8** |  | cutlass, cute-dsl, cutedsl_low_latency, trtllm, cudnn, auto, batch_invariant | cutlass, cudnn, auto | cutlass, cudnn, b12x, auto |
| **mm_bf16** | cudnn, cublaslt, auto | cudnn, cutlass, tgv, cublaslt, tinygemm, cutile, cute-dsl, auto, batch_invariant | cudnn, cublaslt, tinygemm, cutile, auto | cudnn, cublaslt, tinygemm, cutile, auto |
| **mm_tf32** | cublas, auto | cute-dsl, cublas, auto | cublas, auto | cublas, auto |
| **bmm_bf16** | cudnn, auto | cudnn, cutlass, cutile, tgv, auto | cudnn, cutile, auto | cudnn, cutile, auto |
| **tinygemm_bf16** |  | tinygemm | tinygemm | tinygemm |
| **router_gemm** |  | dsv3 |  |  |
| **group_gemm_mxfp4_nt_groupwise** |  | cutlass |  | cutlass |
| **masked_grouped_gemm** |  | deepgemm, cute-dsl | cutile | cutile |
| **grouped_mm** | cudnn | cudnn | cudnn, cutile | cudnn, cutile |
| **mm_nvfp4_svdquant** |  | cutlass, auto |  | cute-dsl, cute-dsl-unfused, auto |
| **fused_linear** |  | prims-ts |  |  |
| **mm_mxfp8_mxfp4** |  | batch_invariant |  |  |

Backend Legend:
- fa2: FlashAttention2
- fa2_tc: FlashAttention2 (with Tensor Cores for `BatchDecodeWithPagedKVCacheWrapper`)
- fa3: FlashAttention-3
- cublas: cuBLAS
- cudnn: cuDNN (via wrapper API)
- cudnn-native: cuDNN (direct API call)
- cutlass: CUTLASS
- tgv: TGV
- trtllm: TensorRT-LLM
- trtllm-gen: TensorRT-LLM
- trtllm-native: TensorRT-LLM (out-of-wrapper)
- prims-ts: Experimental task-scheduled attention kernels (Blackwell SM100/SM103)
- cake: Cake FMHA (Blackwell SM100)
- cuda: FlashInfer CUDA kernels
- cute-dsl: FlashInfer CuTe-DSL kernels (Hopper SM90; Blackwell SM100+)
- batch_invariant: batch-invariant operators, with cuDNN execution plans for GEMM except `gemm_fp8_nt_groupwise`, which keeps FlashInfer's kernel (`batch_invariant=True`: a row's bits depend only on its own
  inputs, never on the batch size, its position or the configuration; Blackwell SM100 / SM103 / SM107; see
  `flashinfer/batch_invariant/README.md` and [Batch-invariant mode](#batch-invariant-mode))
- cute-dsl-prims: SM120 PRIMS FP8 batch-prefill kernels. Ragged inputs use
  packed NHD storage, while paged K/V uses HND storage. Paged attention accepts
  the standard combined cache or separate K/V pools without copying. The
  backend supports FP32 log2 LSE and requires `cutlass.experimental`.

SM120 PRIMS examples:

```bash
python benchmarks/flashinfer_benchmark.py \
  --routine BatchPrefillWithRaggedKVCacheWrapper \
  --backends cute-dsl-prims --batch_size 16 --s_qo 256 --s_kv 2048 \
  --num_qo_heads 32 --num_kv_heads 8 \
  --head_dim_qk 128 --head_dim_vo 128 \
  --q_dtype fp8_e4m3 --kv_dtype fp8_e4m3 \
  --out_dtype bfloat16 --causal --refcheck -vv

python benchmarks/flashinfer_benchmark.py \
  --routine BatchPrefillWithPagedKVCacheWrapper \
  --backends cute-dsl-prims --page_size 64 \
  --batch_size 16 --s_qo 256 --s_kv 2048 \
  --num_qo_heads 32 --num_kv_heads 8 \
  --head_dim_qk 128 --head_dim_vo 128 \
  --q_dtype fp8_e4m3 --kv_dtype fp8_e4m3 \
  --out_dtype bfloat16 --causal --refcheck -vv
```
- moe_a2a: MoE All-to-All communication (requires mpirun, Blackwell SM10.0+ with MNNVL)
- allreduce: AllReduce fusion communication (requires mpirun, Blackwell SM10.0+ with MNNVL)
- triton: Triton reference kernels (used for Mamba selective_state_update and GDN decode/MTP)
- fla: flash-linear-attention Triton kernels (GDN prefill baseline)
- flashinfer-decomp / flashinfer-fused: pinned SM120 KDA prefill variants
- cutekda / flash-kda: optional external SM120 KDA prefill baselines
