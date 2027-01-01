"""
Copyright (c) 2025 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

AOT build script for FlashInfer.

NOTE (Zihao): The following modules are intentionally excluded from the AOT build:
- gen_pod_module
- gen_deepgemm_sm100_module (it doesn't involve host-side compilation)
"""

import argparse
import os
import shutil
from itertools import product
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

import torch
from packaging.version import Version

from .compilation_context import CompilationContext
from .jit import JitSpec, build_jit_specs
from .jit import env as jit_env
from .jit.activation import act_func_def_str, gen_act_and_mul_module
from .jit.allreduce_fusion_ws2_specialized import (
    gen_allreduce_fusion_ws2_specialized_module,
)
from .jit.attention import (
    gen_batch_decode_module,
    gen_batch_mla_module,
    gen_batch_prefill_module,
    gen_cudnn_fmha_module,
    gen_fmha_cutlass_sm100a_module,
    gen_trtllm_gen_fmha_module,
    gen_trtllm_fmha_v2_sm120_module,
)
from .jit.attention.modules import (
    _gen_batch_attention_primary_module,
    _gen_batch_prefill_primary_module,
)
from .jit.attention.utils import _is_nvfp4_kv_dtype
from .jit.cascade import gen_cascade_module
from .jit.cake_fmha import gen_cake_fmha_compat_module
from .jit.cake_fmha_super_nvfp4 import gen_cake_fmha_super_nvfp4_module
from .jit.cake_sdsa_nvfp4 import gen_cake_sdsa_nvfp4_module
from .jit.cake_fp4_allreduce import gen_cake_fp4_allreduce_aot_modules
from .jit.cpp_ext import get_cuda_version
from .jit.fp4_quantization import (
    gen_fp4_quantization_sm80_module,
    gen_fp4_quantization_sm90_module,
    gen_fp4_quantization_sm100_module,
    gen_fp4_quantization_sm103_module,
    gen_fp4_quantization_sm107_module,
    gen_fp4_quantization_sm110_module,
    gen_fp4_quantization_sm120_module,
    gen_fp4_quantization_sm120f_module,
    gen_fp4_quantization_sm121_module,
)
from .jit.fp4_kv_dequantization import gen_fp4_kv_dequantization_module
from .jit.fp4_kv_quantization import gen_fp4_kv_quantization_module
from .jit.blackwell_msa import (
    BLACKWELL_MSA_VARIANTS_BY_TARGET,
    BlackwellMSATarget,
    gen_blackwell_msa_module,
)
from .jit.cake_kda import (
    CAKE_KDA_AFFINE_ROLES,
    CakeKDATarget,
    cake_kda_affine_is_available,
    gen_cake_kda_affine_module,
    gen_cake_kda_m128_unbounded_softplus_module,
)
from .jit.cake_kda_decode import (
    CAKE_KDA_DECODE_DIRECT_VARIANTS,
    gen_cake_kda_decode_module,
)
from .jit.flash_kda import (
    GeneratedFlashKDATarget,
    gen_flash_kda_generated_module,
    gen_flash_kda_m128_n16_checkpoint_module,
    get_flash_kda_generated_variant_ids,
)
from .jit.flash_kda_decode import (
    FLASH_KDA_DECODE_DIRECT_VARIANTS,
    FLASH_KDA_DECODE_VARIANTS,
    gen_flash_kda_decode_module,
)
from .jit.cake_flash_kda_packed_t1 import (
    FLASH_KDA_PACKED_T1_VARIANTS,
    gen_flash_kda_packed_t1_module,
)
from .jit.cake_kda_packed_t1 import (
    CAKE_KDA_PACKED_T1_VARIANTS,
    gen_cake_kda_packed_t1_module,
)
from .jit.cake_megamoe_topk_reduce import gen_cake_megamoe_topk_reduce_module
from .fused_moe.backends.specialized.registry import gen_specialized_moe_aot_modules
from .jit.nvfp4_attention_sm120 import gen_nvfp4_attention_sm120_module
from .jit.fp8_quantization import gen_mxfp8_quantization_sm100_module
from .jit.cudnn_frost import FROST_DTYPES, gen_cudnn_frost_moe_module
from .jit.fused_qk_norm_rope import gen_fused_qk_norm_rope_module
from .jit.fused_moe import (
    gen_alphamoe_fused_router_module,
    gen_alphamoe_sm100_module,
    gen_alphamoe_nvfp4_sm100_module,
    gen_cutlass_fused_moe_sm90_module,
    gen_cutlass_fused_moe_sm100_module,
    gen_cutlass_fused_moe_sm103_module,
    gen_cutlass_fused_moe_sm120_module,
    gen_trtllm_gen_fused_moe_sm100_module,
    gen_trtllm_gen_routing_module,
    gen_w4a16_moe_sm80_module,
)
from .jit.cake_fused_moe_warp_decode import (
    gen_cake_fused_moe_warp_decode_module,
)
from .jit.cake_fused_moe_mxfp8 import (
    aot_specs as gen_cake_fused_moe_mxfp8_aot_modules,
)
from .jit.bgmv_moe import (
    BGMV_MOE_SUPPORTED_MAJOR_VERSIONS,
    gen_bgmv_moe_module,
)
from .jit.cake_bgmv_moe import (
    CAKE_BGMV_MOE_DTYPES,
    CAKE_BGMV_MOE_GENERIC_RANKS,
    CAKE_BGMV_MOE_HIDDEN_SIZES,
    gen_cake_bgmv_moe_generic_module,
    gen_cake_bgmv_moe_module,
)
from .jit.monomoe import gen_monomoe_module
from .jit.cute_sm12x_gemm import gen_gemm_sm120_module_cute
from .jit.gemm import (
    gen_fp8_blockscale_gemm_sm90_module,
    gen_fp8bs_gemm_decodem_sm90_module,
    gen_gemm_module,
    gen_gemm_sm90_module,
    gen_gemm_sm100_module,
    gen_gemm_sm100_module_cutlass_fp4,
    gen_gemm_sm100_module_cutlass_nvfp4_svdquant,
    gen_gemm_sm120_module_cutlass_nvfp4_svdquant,
    gen_specialized_gemm_fp8_blockwise_sm120_module,
    gen_gemm_sm100_module_cutlass_fp8,
    gen_gemm_sm100_module_cutlass_mxfp8,
    gen_gemm_sm103_module_cutlass_fp4,
    gen_gemm_sm120_module,
    gen_fp4_gemm_gelu_quantize_sm120_module,
    gen_gemm_sm120_module_cutlass_fp4,
    gen_gemm_sm100_module_cutlass_bf16,
    gen_mm_bf16_cublaslt_module,
    gen_mm_mxfp8_smallm_sm107_module,
    gen_gemm_sm120_module_cutlass_mxfp8,
    gen_tgv_gemm_sm10x_module,
    gen_trtllm_gen_gemm_module,
    gen_trtllm_low_latency_gemm_module,
    gen_blackwell_bf16_bmm_module,
)
from .jit.gemm.cake_blackwell_bf16_bmm import BlackwellBf16BmmTarget
from .jit.gemm.cake_grouped_fp8_gemm import (
    MODULES as CAKE_GROUPED_FP8_GEMM_MODULES,
    gen_cake_grouped_fp8_gemm_module,
)
from .jit.gemm.cake_grouped_fp8_fused_silu_quant import (
    MODULES as CAKE_GROUPED_FP8_FUSED_SILU_QUANT_MODULES,
    gen_cake_grouped_fp8_fused_silu_quant_module,
)
from .jit.mamba import (
    gen_selective_state_update_module,
    gen_selective_state_update_sm90_module,
)
from .jit.mamba.cake_selective_state_update import (
    gen_cake_selective_state_update_modules,
)
from .jit.mhc import gen_mhc_module
from .jit.mhc_pre_glm import gen_mhc_pre_glm_module
from .jit.cake_minimax_h3_mxfp8_pre_attention import (
    aot_specs as gen_cake_minimax_h3_mxfp8_pre_attention_aot_modules,
)
from .jit.cake_minimax_h3_nvfp4_pre_attention import (
    aot_specs as gen_cake_minimax_h3_nvfp4_pre_attention_aot_modules,
)
from .jit.cake_minimax_h3_qkv_quantize_pack import (
    aot_specs as gen_cake_minimax_h3_qkv_quantize_pack_aot_modules,
)
from .jit.mla import (
    gen_mla_module,
    gen_mla_swa_sm90_module,
    gen_sparse_mla_sm90_module,
    gen_sparse_mla_sm120_module,
)
from .jit.cake_sparse_mla_sm120_dsv4_nvfp4 import (
    gen_cake_sparse_mla_sm120_dsv4_nvfp4_module,
)
from .jit.cake_dsv4_nvfp4_rope_insert import (
    cake_dsv4_nvfp4_rope_insert_available,
    gen_cake_dsv4_nvfp4_rope_insert_module,
)
from .jit.cake_sparse_mla_sm120_dsv41_mixed import (
    cake_sparse_mla_sm120_dsv41_mixed_available,
    gen_cake_sparse_mla_sm120_dsv41_mixed_module,
)
from .jit.cake_concat_mla_kv_quant_fp8 import (
    # Aliased to the gen_*_modules form the CPU AOT tests stub by name.
    aot_specs as gen_cake_concat_mla_kv_quant_fp8_aot_modules,
)
from .jit.cake_grouped_mxfp8_quantize import (
    aot_specs as gen_cake_grouped_mxfp8_quantize_aot_modules,
)
from .jit.cake_deco_fp8_attention import (
    aot_specs as gen_cake_deco_fp8_attention_aot_modules,
)
from .jit.cake_bf16_bmm_swap_ab import (
    aot_specs as gen_cake_bf16_bmm_swap_ab_aot_modules,
)
from .jit.cake_vsa_sm120 import (
    aot_specs as gen_cake_vsa_sm120_aot_modules,
)
from .jit.mla_kv_pack import gen_mla_kv_pack_fp8_module
from .jit.api_log_stats import gen_api_log_stats_module
from .jit.norm import gen_norm_module
from .jit.rmsnorm_silu import (
    gen_rmsnorm_silu_module,
    select_knobs,
    _estimate_ctas_per_row,
    _compute_default_knobs,
    _SUPPORTED_C,
    _SUPPORTED_TOKENS,
)
from .jit.page import gen_page_module
from .jit.quantization import gen_quantization_module
from .jit.q_token_kv_block_sparse_metadata import (
    gen_prims_ts_q_token_kv_block_sparse_metadata_module,
)
from .jit.qsa_sparse_paged import gen_qsa_sparse_paged_module
from .jit.rope import gen_rope_module
from .jit.cake_blackwell_softmax import gen_blackwell_softmax_module
from .jit.sampling import gen_sampling_module
from .jit.top_p_renorm_specialized import gen_top_p_renorm_specialized_module
from .jit.spdlog import gen_spdlog_module
from .jit.moe_utils import gen_moe_utils_module
from .jit.colonels import gen_colonels_aot_modules
from .jit.hash_topk import gen_hash_topk_module
from .jit import cake_tinygemm2_tcgen05, cake_tinygemm2_wgmma
from .jit.tinygemm2 import (
    gen_tinygemm2_module,
    gen_tinygemm2_sm100_module,
    tinygemm2_sm100_has_targets,
)
from .jit.tllm_utils import gen_trtllm_utils_module
from .jit.topk import gen_topk_module
from .jit.cake_sampling import gen_cake_sampling_module
from .jit.xqa import gen_xqa_module, gen_xqa_module_mla


def gen_fa2(
    dtype_qo: torch.dtype,
    dtype_kv: torch.dtype,
    head_dim_qk: int,
    head_dim_vo: int,
    use_sliding_window: bool,
    use_logits_soft_cap: bool,
    prefill_only: bool = False,
    use_token_head_sf: bool = False,
) -> Iterator[JitSpec]:
    if dtype_qo.itemsize == dtype_kv.itemsize and dtype_qo != dtype_kv:
        return
    if dtype_qo.itemsize == 1:
        return  # fp8 tensor cores not supported in fa2
    # FP8 token-head scale requires an FP8 KV cache and a 16-bit Q/O.
    if use_token_head_sf and dtype_kv.itemsize != 1:
        return

    yield _gen_batch_prefill_primary_module(
        backend="fa2",
        dtype_q=dtype_qo,
        dtype_kv=dtype_kv,
        dtype_o=dtype_qo,
        dtype_idx=torch.int32,
        head_dim_qk=head_dim_qk,
        head_dim_vo=head_dim_vo,
        pos_encoding_mode=0,
        use_sliding_window=use_sliding_window,
        use_logits_soft_cap=use_logits_soft_cap,
        use_fp16_qk_reduction=False,
        use_token_head_sf=use_token_head_sf,
    )

    if not prefill_only and not use_token_head_sf:
        # Token-head scale decode reuses the prefill (tensor-core) module, so no
        # dedicated decode variant is generated for it.
        yield gen_batch_decode_module(
            dtype_q=dtype_qo,
            dtype_kv=dtype_kv,
            dtype_o=dtype_qo,
            dtype_idx=torch.int32,
            head_dim_qk=head_dim_qk,
            head_dim_vo=head_dim_vo,
            pos_encoding_mode=0,
            use_sliding_window=use_sliding_window,
            use_logits_soft_cap=use_logits_soft_cap,
        )


def gen_fa3(
    dtype_q: torch.dtype,
    dtype_kv: torch.dtype,
    dtype_o: torch.dtype,
    head_dim_qk: int,
    head_dim_vo: int,
    use_sliding_window: bool,
    use_logits_soft_cap: bool,
) -> Iterator[JitSpec]:
    if dtype_q != dtype_kv:
        return  # fa3 template do not support mixed precision
    if dtype_q.itemsize == 2:
        if dtype_q != dtype_o:
            return  # for fp16, dtype_o must be the same as dtype_q/dtype_kv

    if dtype_kv.itemsize == 1:
        if head_dim_qk == 192 or head_dim_qk == 64:
            return  # (192, 128) & (64, 64) not supported for fp8 yet.

    yield gen_batch_prefill_module(
        backend="fa3",
        dtype_q=dtype_q,
        dtype_kv=dtype_kv,
        dtype_o=dtype_o,
        dtype_idx=torch.int32,
        head_dim_qk=head_dim_qk,
        head_dim_vo=head_dim_vo,
        pos_encoding_mode=0,
        use_sliding_window=use_sliding_window,
        use_logits_soft_cap=use_logits_soft_cap,
        use_fp16_qk_reduction=False,
    )


def gen_block_extend_attention(
    backend: str,
    dtypes: List[torch.dtype],
    head_dims: List[Tuple[int, int]],
) -> Iterator[JitSpec]:
    """Prebuild common fixed-mode kernels independently of the standard mask product."""
    from ._block_extend import gen_block_extend_single_prefill_spec
    from ._block_extend_batch import build_block_extend_jit_args
    from .jit.attention.modules import gen_customize_block_extend_batch_prefill_module

    for (qk, vo), dtype in product(head_dims, dtypes):
        if (
            qk != vo
            or qk not in (64, 128)
            or dtype not in (torch.float16, torch.bfloat16)
        ):
            continue
        yield gen_block_extend_single_prefill_spec(qk, dtype, backend)
        for layout in ("ragged", "paged"):
            args, kwargs = build_block_extend_jit_args(
                qk, dtype, torch.int32, backend, layout
            )
            yield gen_customize_block_extend_batch_prefill_module(
                backend, *args, **kwargs
            )


def gen_attention(
    f16_dtype_: List[torch.dtype],
    f8_dtype_: List[torch.dtype],
    fa2_head_dim_: List[Tuple[int, int]],
    fa3_head_dim_: List[Tuple[int, int]],
    use_sliding_window_: List[bool],
    use_logits_soft_cap_: List[bool],
    has_sm90: bool,
    has_sm100: bool,
    has_sm103: bool,
    has_sm107: bool,
    has_sm110: bool,
    add_gemma: bool,
    add_oai_oss: bool,
) -> Iterator[JitSpec]:
    head_dim_ckv = 512
    head_dim_kpe = 64

    # For 16-bit and FP8 KV, head_dim > 256 FA2 modules use the Ampere+
    # large-head path. NVFP4 KV large-head is validated for FA2 batch prefill
    # on SM8+, while NVFP4 decode remains SM100+-only.
    from .jit.core import current_compilation_context

    has_sm8_or_newer = any(
        major >= 8 for major, _ in current_compilation_context.TARGET_CUDA_ARCHS
    )
    has_sm10_or_newer = any(
        major >= 10 for major, _ in current_compilation_context.TARGET_CUDA_ARCHS
    )
    yield from gen_block_extend_attention("fa2", f16_dtype_, fa2_head_dim_)
    if has_sm90:
        yield from gen_block_extend_attention("fa3", f16_dtype_, fa3_head_dim_)

    # FA2 MHA / MQA / GQA
    for (
        (head_dim_qk, head_dim_vo),
        dtype_qo,
        dtype_kv,
        use_sliding_window,
        use_logits_soft_cap,
    ) in product(
        fa2_head_dim_,
        f16_dtype_,
        f16_dtype_ + f8_dtype_,
        use_sliding_window_,
        use_logits_soft_cap_,
    ):
        large_head = head_dim_qk > 256 or head_dim_vo > 256
        nvfp4_large_head = large_head and _is_nvfp4_kv_dtype(dtype_kv)
        if large_head and not has_sm8_or_newer:
            continue
        yield from gen_fa2(
            dtype_qo=dtype_qo,
            dtype_kv=dtype_kv,
            head_dim_qk=head_dim_qk,
            head_dim_vo=head_dim_vo,
            use_sliding_window=use_sliding_window,
            use_logits_soft_cap=use_logits_soft_cap,
            prefill_only=nvfp4_large_head and not has_sm10_or_newer,
        )
        # The holistic (persistent) batch-attention kernel
        # does not support head_dim=512.
        if head_dim_qk <= 256 and head_dim_vo <= 256:
            yield _gen_batch_attention_primary_module(
                dtype_q=dtype_qo,
                dtype_kv=dtype_kv,
                dtype_o=dtype_qo,
                dtype_idx=torch.int32,
                head_dim_qk=head_dim_qk,
                head_dim_vo=head_dim_vo,
                pos_encoding_mode=0,
                # use_sliding_window=use_sliding_window,
                use_logits_soft_cap=use_logits_soft_cap,
                use_profiler=False,
            )

    # FA2 FP8 token-head scale (per-(token, head) scale in a separate float32
    # tensor mirroring the KV layout minus head_dim). Covers the same config
    # space as the non-scale FA2 path (all head_dim pairs, sliding window,
    # logits soft cap), restricted to an FP8 KV cache and a 16-bit Q/O.
    for (
        (head_dim_qk, head_dim_vo),
        dtype_qo,
        dtype_kv,
        use_sliding_window,
        use_logits_soft_cap,
    ) in product(
        fa2_head_dim_,
        f16_dtype_,
        f8_dtype_,
        use_sliding_window_,
        use_logits_soft_cap_,
    ):
        # One-byte (FP8) large-head modules stay SM100+-only.
        if (head_dim_qk > 256 or head_dim_vo > 256) and not has_sm10_or_newer:
            continue
        yield from gen_fa2(
            dtype_qo=dtype_qo,
            dtype_kv=dtype_kv,
            head_dim_qk=head_dim_qk,
            head_dim_vo=head_dim_vo,
            use_sliding_window=use_sliding_window,
            use_logits_soft_cap=use_logits_soft_cap,
            use_token_head_sf=True,
        )

    # FA3 MHA / MQA / GQA
    if has_sm90:
        for (
            (head_dim_qk, head_dim_vo),
            dtype_qkv,
            dtype_o,
            use_sliding_window,
            use_logits_soft_cap,
        ) in product(
            fa3_head_dim_,
            f16_dtype_ + f8_dtype_,
            f16_dtype_,
            use_sliding_window_,
            use_logits_soft_cap_,
        ):
            yield from gen_fa3(
                dtype_q=dtype_qkv,
                dtype_kv=dtype_qkv,
                dtype_o=dtype_o,
                head_dim_qk=head_dim_qk,
                head_dim_vo=head_dim_vo,
                use_sliding_window=use_sliding_window,
                use_logits_soft_cap=use_logits_soft_cap,
            )

    # Gemma
    if add_gemma:
        for (
            dtype_qo,
            dtype_kv,
            (use_sliding_window, use_logits_soft_cap),
        ) in product(
            f16_dtype_,
            f16_dtype_ + f8_dtype_,
            [(True, True)],
        ):
            yield from gen_fa2(
                dtype_qo=dtype_qo,
                dtype_kv=dtype_kv,
                head_dim_qk=256,
                head_dim_vo=256,
                use_sliding_window=use_sliding_window,
                use_logits_soft_cap=use_logits_soft_cap,
            )
        if has_sm90:
            for (
                dtype_qkv,
                dtype_o,
                (use_sliding_window, use_logits_soft_cap),
            ) in product(
                f16_dtype_ + f8_dtype_,
                f16_dtype_,
                [(True, True)],
            ):
                yield from gen_fa3(
                    dtype_q=dtype_qkv,
                    dtype_kv=dtype_qkv,
                    dtype_o=dtype_o,
                    head_dim_qk=256,
                    head_dim_vo=256,
                    use_sliding_window=use_sliding_window,
                    use_logits_soft_cap=use_logits_soft_cap,
                )

    # OAI OSS
    if add_oai_oss:
        from .jit.attention import gen_batch_prefill_attention_sink_module

        for dtype in f16_dtype_:
            for backend in ["fa2"] + (["fa3"] if has_sm90 else []):
                for use_swa in [True, False]:
                    yield gen_batch_prefill_attention_sink_module(
                        backend=backend,
                        dtype_q=dtype,
                        dtype_kv=dtype,
                        dtype_o=dtype,
                        dtype_idx=torch.int32,
                        head_dim_qk=64,
                        head_dim_vo=64,
                        pos_encoding_mode=0,
                        use_sliding_window=use_swa,
                    )

    # fmha_cutlass_sm100a
    # NOTE: currently there's only one uri.
    if has_sm100 or has_sm103 or has_sm110:
        yield gen_fmha_cutlass_sm100a_module(
            dtype_q=torch.bfloat16,
            dtype_kv=torch.bfloat16,
            dtype_o=torch.bfloat16,
            dtype_idx=torch.int32,
            head_dim_qk=128,
            head_dim_vo=128,
            pos_encoding_mode=0,
            use_sliding_window=False,
            use_logits_soft_cap=False,
        )

    if has_sm100 or has_sm103 or has_sm107:
        # trtllm_gen_fmha loads prebuilt trtllm-gen cubins, which exist for
        # SM100/SM103/SM107 but not SM110, so SM110 cannot share it.
        yield gen_trtllm_gen_fmha_module()

    # MLA
    # NOTE: fp8 kv not supported in MLA
    mla_backend_ = ["fa2"] + (["fa3"] if has_sm90 else [])
    for dtype_qo in f16_dtype_:
        for backend in mla_backend_:
            yield gen_batch_mla_module(
                backend=backend,
                dtype_q=dtype_qo,
                dtype_kv=dtype_qo,
                dtype_o=dtype_qo,
                dtype_idx=torch.int32,
                head_dim_ckv=head_dim_ckv,
                head_dim_kpe=head_dim_kpe,
                use_profiler=False,
            )

    # MLA SM100 (also builds for SM110)
    if has_sm100 or has_sm103 or has_sm110:
        yield gen_mla_module()


# (head_dim, q/kv head ratio) pairs prebuilt beyond the 1/2/4/8 product, without
# sliding window. From public HF configs at TP 1-8.
XQA_EXTRA_HEAD_DIM_GROUP_RATIOS: Tuple[Tuple[int, int], ...] = (
    (128, 5),
    (128, 6),
    (128, 12),
    (128, 16),
    (256, 3),
    (256, 6),
    (256, 16),
)
# Speculative-decode (MTP) forms of the Qwen3.5/3.8-27B attention (head_dim 256,
# ratio 6, bf16): q_seq_len = 1 + draft tokens, uniform and ragged Q, at the
# pages vLLM's FlashInfer backend offers off SM10x.
XQA_SPEC_DEC_HEAD_DIM_GROUP_RATIOS: Tuple[Tuple[int, int], ...] = ((256, 6),)
XQA_SPEC_DEC_Q_SEQ_LENS: Tuple[int, ...] = (2, 3, 4)
XQA_SPEC_DEC_PAGE_SIZES: Tuple[int, ...] = (16, 32, 64)
# NVFP4 KV cache (uint8, SM12x only at runtime) for the common head_dim 128 / 256
# GQA shapes, decode plus the spec-decode widths above.
XQA_NVFP4_KV_HEAD_DIM_GROUP_RATIOS: Tuple[Tuple[int, int], ...] = (
    (128, 4),
    (128, 8),
    (256, 6),
)


def gen_xqa(
    input_type_: List[torch.dtype],
    fp8_kv_cache_: List[bool],
    token_per_page_: List[int],
    head_size_: List[int],
    head_grp_size_: List[int],
    use_sliding_window_: List[bool],
    has_sm90: bool,
    has_sm100: bool,
    has_sm103: bool,
    has_sm120: bool,
    has_sm121: bool,
) -> Iterator[JitSpec]:
    """Generate XQA modules for various configurations."""
    if not any((has_sm90, has_sm100, has_sm103, has_sm120, has_sm121)):
        return  # XQA requires SM90+

    for (
        input_type,
        fp8_kv_cache,
        token_per_page,
        head_size,
        head_grp_size,
        use_sliding_window,
    ) in product(
        input_type_,
        fp8_kv_cache_,
        token_per_page_,
        head_size_,
        head_grp_size_,
        use_sliding_window_,
    ):
        # Skip invalid configurations
        if head_size % 16 != 0 or head_size > 256 or head_size < 16:
            continue
        if token_per_page not in [16, 32, 64, 128]:
            continue

        if fp8_kv_cache:
            kv_cache_dtype = torch.float8_e4m3fn
        else:
            kv_cache_dtype = input_type

        yield gen_xqa_module(
            input_dtype=input_type,
            kv_cache_dtype=kv_cache_dtype,
            page_size=token_per_page,
            head_dim=head_size,
            head_group_ratio=head_grp_size,
            use_sliding_window=use_sliding_window,
            output_dtype=input_type,
        )

    if has_sm120 or has_sm121:
        for token_per_page in token_per_page_:
            yield gen_xqa_module_mla(
                input_dtype=torch.float8_e4m3fn,
                kv_cache_dtype=torch.float8_e4m3fn,
                page_size=token_per_page,
                head_dim=576,
                head_group_ratio=128,
                use_sliding_window=False,
            )


def _gen_cake_grouped_fp8_gemm_aot_specs(sm_capabilities: dict) -> List[JitSpec]:
    """Generated contiguous grouped FP8 GEMM programs (SM100a only)."""
    if not sm_capabilities.get("sm100a_exact", False):
        return []
    return [
        gen_cake_grouped_fp8_gemm_module(name)
        for name, record in sorted(CAKE_GROUPED_FP8_GEMM_MODULES.items())
        if record["arch"] == "sm_100a"
    ]


def _gen_cake_grouped_fp8_fused_silu_quant_aot_specs(
    sm_capabilities: dict,
) -> List[JitSpec]:
    """Generated fused grouped FP8 gate_up GEMM + SwiGLU + FP8 quant programs (SM100a only)."""
    if not sm_capabilities.get("sm100a_exact", False):
        return []
    return [
        gen_cake_grouped_fp8_fused_silu_quant_module(name)
        for name, record in sorted(CAKE_GROUPED_FP8_FUSED_SILU_QUANT_MODULES.items())
        if record["arch"] == "sm_100a"
    ]


def _gen_cake_tinygemm2_aot_specs(sm_capabilities: dict) -> List[JitSpec]:
    """Generated programs that tinygemm_bf16 tries before the tinygemm2 kernels.

    The router GEMM serves the shapes in their measured windows with the wgmma
    programs on SM90 and the tcgen05 programs on SM100/SM103/SM107, one library
    each per exact target (36 tcgen05 programs per target, 84 wgmma programs).
    """
    specs: List[JitSpec] = []
    if sm_capabilities.get("sm90a_exact", False):
        specs.extend(cake_tinygemm2_wgmma.aot_specs("sm_90a"))
    if sm_capabilities.get("sm100a_exact", False):
        specs.extend(cake_tinygemm2_tcgen05.aot_specs("sm_100a"))
    if sm_capabilities.get("sm103a_exact", False):
        specs.extend(cake_tinygemm2_tcgen05.aot_specs("sm_103a"))
    # The sm_107a programs need CUDA 13.4, as the router GEMM requires at runtime.
    if sm_capabilities.get("sm107a_exact", False) and get_cuda_version() >= Version(
        "13.4"
    ):
        specs.extend(cake_tinygemm2_tcgen05.aot_specs("sm_107a"))
    return specs


def _gen_blackwell_bf16_bmm_aot_specs(sm_capabilities: dict) -> List[JitSpec]:
    targets: List[BlackwellBf16BmmTarget] = []
    if sm_capabilities.get("sm100a_exact", False):
        targets.append("sm100a")
    if sm_capabilities.get("sm103a_exact", False):
        targets.append("sm103a")
    specs = [gen_blackwell_bf16_bmm_module(target) for target in targets]
    # The generated swap-AB programs serving the decode rows of
    # bmm_bf16(backend="cake"), one library each per exact target.
    if sm_capabilities.get("sm100a_exact", False):
        specs.extend(gen_cake_bf16_bmm_swap_ab_aot_modules("sm_100a"))
    if sm_capabilities.get("sm103a_exact", False):
        specs.extend(gen_cake_bf16_bmm_swap_ab_aot_modules("sm_103a"))
    return specs


def gen_all_modules(
    f16_dtype_: List[torch.dtype],
    f8_dtype_: List[torch.dtype],
    fa2_head_dim_: List[Tuple[int, int]],
    fa3_head_dim_: List[Tuple[int, int]],
    use_sliding_window_: List[bool],
    use_logits_soft_cap_: List[bool],
    sm_capabilities: dict,
    add_comm: bool,
    add_gemma: bool,
    add_oai_oss: bool,
    add_moe: bool,
    add_act: bool,
    add_misc: bool,
    add_xqa: bool,
) -> List[JitSpec]:
    jit_specs: List[JitSpec] = []
    jit_specs.append(gen_spdlog_module())
    has_bgmv_moe = sm_capabilities.get("bgmv_moe", False)
    has_sm80 = sm_capabilities.get("sm80", False)
    has_sm89 = sm_capabilities.get("sm89", False)
    has_sm90 = sm_capabilities.get("sm90", False)
    has_sm100 = sm_capabilities.get("sm100", False)
    has_blackwell_msa_sm100a = sm_capabilities.get("blackwell_msa_sm100a", False)
    has_blackwell_msa_sm103a = sm_capabilities.get("blackwell_msa_sm103a", False)
    has_sm100a_exact = sm_capabilities.get("sm100a_exact", False)
    has_flash_kda_prefill_sm100a = sm_capabilities.get(
        "flash_kda_prefill_sm100a", False
    )
    has_flash_kda_prefill_sm103a = sm_capabilities.get(
        "flash_kda_prefill_sm103a", False
    )
    has_cake_kda_prefill_sm100a = sm_capabilities.get("cake_kda_prefill_sm100a", False)
    has_cake_kda_prefill_sm103a = sm_capabilities.get("cake_kda_prefill_sm103a", False)
    has_flash_kda_decode_sm100a_legacy = sm_capabilities.get(
        "flash_kda_decode_sm100a_legacy", False
    )
    has_flash_kda_decode_sm100f = sm_capabilities.get("flash_kda_decode_sm100f", False)
    has_flash_kda_decode_sm103a_direct = sm_capabilities.get(
        "flash_kda_decode_sm103a_direct", False
    )
    has_cake_kda_decode_sm100a_legacy = sm_capabilities.get(
        "cake_kda_decode_sm100a_legacy", False
    )
    has_cake_kda_decode_sm100f = sm_capabilities.get("cake_kda_decode_sm100f", False)
    has_cake_kda_decode_sm103a_direct = sm_capabilities.get(
        "cake_kda_decode_sm103a_direct", False
    )
    has_flash_kda_packed_t1_sm100a = sm_capabilities.get(
        "flash_kda_packed_t1_sm100a", False
    )
    has_flash_kda_packed_t1_sm100f = sm_capabilities.get(
        "flash_kda_packed_t1_sm100f", False
    )
    has_cake_megamoe_topk_reduce_sm100a = sm_capabilities.get(
        "cake_megamoe_topk_reduce_sm100a", False
    )
    has_cake_megamoe_topk_reduce_sm103a = sm_capabilities.get(
        "cake_megamoe_topk_reduce_sm103a", False
    )
    has_cake_megamoe_topk_reduce_sm107a = sm_capabilities.get(
        "cake_megamoe_topk_reduce_sm107a", False
    )
    has_cake_selective_state_update_sm100a = sm_capabilities.get(
        "cake_selective_state_update_sm100a", False
    )
    has_cake_selective_state_update_sm103a = sm_capabilities.get(
        "cake_selective_state_update_sm103a", False
    )
    has_sm100f = sm_capabilities.get("sm100f", False)
    has_sm103 = sm_capabilities.get("sm103", False)
    has_sm103a_exact = sm_capabilities.get("sm103a_exact", False)
    has_sm107a_exact = sm_capabilities.get("sm107a_exact", False)
    has_sm107 = sm_capabilities.get("sm107", False)
    has_sm110 = sm_capabilities.get("sm110", False)
    has_sm120 = sm_capabilities.get("sm120", False)
    has_sm120f = sm_capabilities.get("sm120f", False)
    has_sm121 = sm_capabilities.get("sm121", False)

    jit_specs += list(
        gen_attention(
            f16_dtype_,
            f8_dtype_,
            fa2_head_dim_,
            fa3_head_dim_,
            use_sliding_window_,
            use_logits_soft_cap_,
            has_sm90,
            has_sm100,
            has_sm103,
            has_sm107,
            has_sm110,
            add_gemma,
            add_oai_oss,
        )
    )
    # Cake FMHA packages exact tcgen05/TMEM cubins for B200 and B300.  Do not
    # compile a family target here: the standalone manifest authenticates one
    # architecture-specific source payload and ABI for each exact target.
    if has_sm100a_exact:
        jit_specs.append(gen_cake_fmha_compat_module("sm100a"))
    if has_sm103a_exact:
        jit_specs.append(gen_cake_fmha_compat_module("sm103a"))
    # Cake FMHA super_nvfp4 routes: sm_100a only, CUDA 13.0 or newer.
    if has_sm100a_exact and get_cuda_version() >= Version("13.0"):
        jit_specs.append(gen_cake_fmha_super_nvfp4_module())
    # Cake SDSA NVFP4 core attention: one module per exact target, CUDA 13.4 or newer.
    if get_cuda_version() >= Version("13.4"):
        if has_sm100a_exact:
            jit_specs.append(gen_cake_sdsa_nvfp4_module("sm100"))
        if has_sm103a_exact:
            jit_specs.append(gen_cake_sdsa_nvfp4_module("sm103"))
        if has_sm107a_exact:
            jit_specs.append(gen_cake_sdsa_nvfp4_module("sm107"))
    # Fused MLA context K/V pack (attention side, not MoE), two backends behind
    # concat_mla_kv_quant_fp8: the Cake programs, one per head group, one
    # library each per exact target (the loader spells the targets "sm_100a" /
    # "sm_103a") ...
    if has_sm100a_exact:
        jit_specs.extend(gen_cake_concat_mla_kv_quant_fp8_aot_modules("sm_100a"))
    if has_sm103a_exact:
        jit_specs.extend(gen_cake_concat_mla_kv_quant_fp8_aot_modules("sm_103a"))
    # ... and the specialized kernel (auto's pick for 12 local heads), one
    # module, pre-built for the same exact Blackwell targets as the Cake
    # programs (other targets JIT it on first use).
    if has_sm100a_exact or has_sm103a_exact:
        jit_specs.append(gen_mla_kv_pack_fp8_module())
    # Fused full-op GLM mHC PRE kernel (backend="specialized" of mhc_pre),
    # SM103-exact: without this registration a jit-cache install cannot serve
    # explicit "specialized" calls and "auto" loses the fast path when nvcc
    # is unavailable.
    if has_sm103a_exact:
        jit_specs.append(gen_mhc_pre_glm_module())
    if has_sm120 or has_sm121:
        jit_specs.append(gen_nvfp4_attention_sm120_module())
    # QSA sparse paged attention: one build (SM80 instructions) over the 8.x, 9.x and 12.x
    # targets.
    if has_sm80 or has_sm90 or has_sm120 or has_sm121:
        jit_specs.append(gen_qsa_sparse_paged_module())
    # PrimTS QToken-KV-block-sparse C++ metadata kernel (SM100/SM103/SM107).
    if has_sm100 or has_sm103 or has_sm107:
        jit_specs.append(gen_prims_ts_q_token_kv_block_sparse_metadata_module())
    # Cake SM120 block-64 block-sparse attention (backend="vsa_sm120_blk64" of
    # BlockSparseAttentionWrapper): the bfloat16 and float16 programs, one
    # library each per exact target.
    if has_sm120:
        jit_specs.extend(gen_cake_vsa_sm120_aot_modules("sm_120a"))
    if has_sm121:
        jit_specs.extend(gen_cake_vsa_sm120_aot_modules("sm_121a"))
    blackwell_msa_targets: tuple[tuple[BlackwellMSATarget, bool], ...] = (
        ("sm100a", has_blackwell_msa_sm100a),
        ("sm103a", has_blackwell_msa_sm103a),
    )
    for blackwell_msa_target, enabled in blackwell_msa_targets:
        if enabled:
            jit_specs.extend(
                gen_blackwell_msa_module(variant, blackwell_msa_target)
                for variant in BLACKWELL_MSA_VARIANTS_BY_TARGET[blackwell_msa_target]
            )

    # Cake MiniMax-H3 MXFP8 pre-attention: the norm stage and the fused GEMM of
    # each exact sm_100a / sm_103a target.
    if has_sm100a_exact:
        jit_specs.extend(gen_cake_minimax_h3_mxfp8_pre_attention_aot_modules("sm_100a"))
    if has_sm103a_exact:
        jit_specs.extend(gen_cake_minimax_h3_mxfp8_pre_attention_aot_modules("sm_103a"))

    # Cake MiniMax-H3 NVFP4 pre-attention: the norm stage and, per output
    # format, the fused GEMM of each exact sm_100a / sm_103a target.
    if has_sm100a_exact:
        jit_specs.extend(gen_cake_minimax_h3_nvfp4_pre_attention_aot_modules("sm_100a"))
    if has_sm103a_exact:
        jit_specs.extend(gen_cake_minimax_h3_nvfp4_pre_attention_aot_modules("sm_103a"))

    # Cake MiniMax-H3 QKV quantize-and-pack: eight generated programs (NVFP4 /
    # MXFP8 x P in 1, 2, 4, 8), each an exact sm_100a / sm_103a library.
    if has_sm100a_exact:
        jit_specs.extend(gen_cake_minimax_h3_qkv_quantize_pack_aot_modules("sm_100a"))
    if has_sm103a_exact:
        jit_specs.extend(gen_cake_minimax_h3_qkv_quantize_pack_aot_modules("sm_103a"))

    # Cake grouped MXFP8 quantize (backend="cake" of mxfp8_grouped_quantize):
    # the bfloat16 and float16 programs, one library each per exact Blackwell
    # target; the loader spells the targets "sm_100a" / "sm_103a".
    if has_sm100a_exact:
        jit_specs.extend(gen_cake_grouped_mxfp8_quantize_aot_modules("sm_100a"))
    if has_sm103a_exact:
        jit_specs.extend(gen_cake_grouped_mxfp8_quantize_aot_modules("sm_103a"))

    # Cake FP8 DeCo-Attention (deco_fp8_attention): five-stage pipeline across
    # SM90, SM100, SM103 and SM107.
    if sm_capabilities.get("sm90a_exact", False):
        jit_specs.extend(gen_cake_deco_fp8_attention_aot_modules("sm_90a"))
    if has_sm100a_exact:
        jit_specs.extend(gen_cake_deco_fp8_attention_aot_modules("sm_100a"))
    if has_sm103a_exact:
        jit_specs.extend(gen_cake_deco_fp8_attention_aot_modules("sm_103a"))
    if sm_capabilities.get("sm107a_exact", False) and get_cuda_version() >= Version(
        "13.4"
    ):
        jit_specs.extend(gen_cake_deco_fp8_attention_aot_modules("sm_107a"))

    # Register the physical source-closed portfolio independently for each
    # exact Blackwell target. Each JitSpec contains one generated selector TU.
    # The checkpoint route remains as the only legacy fallback because it is
    # intentionally outside the generated portfolio.
    flash_kda_targets: tuple[tuple[GeneratedFlashKDATarget, bool], ...] = (
        ("sm100a", has_flash_kda_prefill_sm100a),
        ("sm103a", has_flash_kda_prefill_sm103a),
    )
    for flash_kda_target, enabled in flash_kda_targets:
        if enabled:
            jit_specs.extend(
                gen_flash_kda_generated_module(variant_id)
                for variant_id in get_flash_kda_generated_variant_ids(flash_kda_target)
            )
            jit_specs.append(gen_flash_kda_m128_n16_checkpoint_module(flash_kda_target))

    # The Cake-owned unbounded-softplus export remains an exact-architecture
    # artifact on B200 and B300.
    cake_kda_targets: tuple[tuple[CakeKDATarget, bool], ...] = (
        ("sm100a", has_cake_kda_prefill_sm100a),
        ("sm103a", has_cake_kda_prefill_sm103a),
    )
    for cake_kda_target, enabled in cake_kda_targets:
        if enabled:
            jit_specs.append(
                gen_cake_kda_m128_unbounded_softplus_module(cake_kda_target)
            )
            if cake_kda_affine_is_available():
                jit_specs.extend(
                    gen_cake_kda_affine_module(cake_kda_target, role)
                    for role in CAKE_KDA_AFFINE_ROLES
                )

    # CUDA 12.8 predates the SM100-family target, so B200 keeps one exact
    # SM100a module for every frozen body. CUDA 12.9+ builds the 21-body
    # family portfolio once for both CC 10.0 and CC 10.3. GB300 additionally
    # retains exact-SM103a modules for the two precomputed direct-T1 variants
    # and four Kimi-Linear direct-T1 variants.
    if has_flash_kda_decode_sm100a_legacy:
        jit_specs.extend(
            gen_flash_kda_decode_module(variant, "sm100a")
            for variant in FLASH_KDA_DECODE_VARIANTS
        )
    if has_flash_kda_decode_sm100f:
        jit_specs.extend(
            gen_flash_kda_decode_module(variant, "sm100f")
            for variant in FLASH_KDA_DECODE_VARIANTS
        )
    if has_flash_kda_decode_sm103a_direct:
        jit_specs.extend(
            gen_flash_kda_decode_module(variant, "sm103a")
            for variant in FLASH_KDA_DECODE_DIRECT_VARIANTS
        )
    # The Cake-owned direct T1 kernels follow the same legacy/family/exact
    # target policy as the provenanced FlashKDA decode portfolio.
    if has_cake_kda_decode_sm100a_legacy:
        jit_specs.extend(
            gen_cake_kda_decode_module(variant, "sm100a")
            for variant in CAKE_KDA_DECODE_DIRECT_VARIANTS
        )
    if has_cake_kda_decode_sm100f:
        jit_specs.extend(
            gen_cake_kda_decode_module(variant, "sm100f")
            for variant in CAKE_KDA_DECODE_DIRECT_VARIANTS
        )
    if has_cake_kda_decode_sm103a_direct:
        jit_specs.extend(
            gen_cake_kda_decode_module(variant, "sm103a")
            for variant in CAKE_KDA_DECODE_DIRECT_VARIANTS
        )

    # Packed Kimi K3 decode follows the same legacy-exact/family split.
    if has_flash_kda_packed_t1_sm100a:
        jit_specs.extend(
            gen_flash_kda_packed_t1_module(variant, "sm100a")
            for variant in FLASH_KDA_PACKED_T1_VARIANTS
        )
        jit_specs.extend(
            gen_cake_kda_packed_t1_module(variant, "sm100a")
            for variant in CAKE_KDA_PACKED_T1_VARIANTS
        )
    if has_flash_kda_packed_t1_sm100f:
        jit_specs.extend(
            gen_flash_kda_packed_t1_module(variant, "sm100f")
            for variant in FLASH_KDA_PACKED_T1_VARIANTS
        )
        jit_specs.extend(
            gen_cake_kda_packed_t1_module(variant, "sm100f")
            for variant in CAKE_KDA_PACKED_T1_VARIANTS
        )

    # The experimental fused GDN decode step is deliberately NOT built here.
    # Its preferred backend is CuTe-DSL, which this AOT pass does not cover at
    # all, so an AOT entry could only ever pre-build the second-choice CUDA
    # impl -- which never serves a registered geometry on an install where the
    # CuTe-DSL one loads.  Paying jit-cache size for a kernel that does not run
    # is the wrong trade when that budget is shared with kernels that do.  It
    # JIT-compiles on first eager dispatch instead, which is already how the
    # CuTe-DSL impl reaches the CUDA-graph capture phase warm.  See
    # flashinfer/gdn_kernels/experimental/README.md.

    if add_act:
        for act_name in act_func_def_str:
            jit_specs.append(gen_act_and_mul_module(act_name))

    if add_moe:
        if has_sm90 and get_cuda_version() >= Version("12.5"):
            jit_specs.extend(gen_colonels_aot_modules(90))
        if has_sm103a_exact:
            jit_specs.extend(gen_colonels_aot_modules(103))
        jit_specs.append(gen_gemm_module())
        if has_sm100a_exact or has_sm103a_exact:
            jit_specs.append(gen_alphamoe_nvfp4_sm100_module())
        # Multi-LoRA MoE BGMV kernel
        if has_bgmv_moe:
            jit_specs.append(gen_bgmv_moe_module())
        # No sm90a row: its specialized token window is None (the generic bundle
        # always serves there) and detect_sm_capabilities() has no sm90a flag.
        for cake_bgmv_arch, cake_bgmv_flag in (
            ("sm100a", "sm100a_exact"),
            ("sm103a", "sm103a_exact"),
            ("sm107a", "sm107a_exact"),
        ):
            if sm_capabilities.get(cake_bgmv_flag, False):
                jit_specs.extend(
                    gen_cake_bgmv_moe_module(hidden_size, dtype, cake_bgmv_arch)
                    for hidden_size in CAKE_BGMV_MOE_HIDDEN_SIZES
                    for dtype in CAKE_BGMV_MOE_DTYPES
                )
                jit_specs.extend(
                    gen_cake_bgmv_moe_generic_module(rank, dtype, cake_bgmv_arch)
                    for rank in CAKE_BGMV_MOE_GENERIC_RANKS
                    for dtype in CAKE_BGMV_MOE_DTYPES
                )
        if sm_capabilities.get("sm100a_exact", False):
            jit_specs.append(gen_cake_fused_moe_warp_decode_module("sm100a"))
            jit_specs.extend(gen_cake_fused_moe_mxfp8_aot_modules("sm_100a"))
        # DSv4 hash-based MoE routing (SM-portable)
        jit_specs.append(gen_hash_topk_module())
        # For cuDNN grouped_mm unified MoE API
        if any(
            (
                has_sm80,
                has_sm90,
                has_sm100,
                has_sm100f,
                has_sm103,
                has_sm107,
                has_sm110,
                has_sm120,
                has_sm120f,
                has_sm121,
            )
        ):
            jit_specs.append(gen_moe_utils_module())
        if has_cake_megamoe_topk_reduce_sm100a:
            jit_specs.append(gen_cake_megamoe_topk_reduce_module("sm_100a"))
        if has_cake_megamoe_topk_reduce_sm103a:
            jit_specs.append(gen_cake_megamoe_topk_reduce_module("sm_103a"))
        if has_cake_megamoe_topk_reduce_sm107a:
            jit_specs.append(gen_cake_megamoe_topk_reduce_module("sm_107a"))
        # Cake selective state update: every program instantiation a route of the architecture selects
        # (the four-CTA residency schedule of the paired row-major program has an sm_100a band only).
        if has_cake_selective_state_update_sm100a:
            jit_specs.extend(gen_cake_selective_state_update_modules("sm_100a"))
        if has_cake_selective_state_update_sm103a:
            jit_specs.extend(gen_cake_selective_state_update_modules("sm_103a"))
        if has_sm80 and get_cuda_version() >= Version("12.8"):
            jit_specs.append(gen_fp4_quantization_sm80_module())
            jit_specs.append(gen_mxfp8_quantization_sm100_module("80"))
            # float16/float32-output variants for the SM8x dense GEMMs
            jit_specs.append(gen_w4a16_moe_sm80_module(out="f16"))
            jit_specs.append(gen_w4a16_moe_sm80_module(out="f32"))
            # SM86/SM89 mm_fp4's FP16-accumulate modules
            jit_specs.append(gen_w4a16_moe_sm80_module(f16="acc"))
            jit_specs.append(gen_w4a16_moe_sm80_module(f16="acc_bf16"))
        # SM80 W4A16 MoE (BF16, FP16) and FP4 routing; needs CUDA 12.8's E8M0
        if has_sm80 and get_cuda_version() >= Version("12.8"):
            jit_specs.append(gen_w4a16_moe_sm80_module())
            jit_specs.append(gen_w4a16_moe_sm80_module(f16=True))
            # MXFP4 weights beyond 30 binades of block scales (BF16 only)
            jit_specs.append(gen_w4a16_moe_sm80_module(wide=True))
            jit_specs.append(gen_trtllm_gen_routing_module())  # FP4 MoE routing
        if has_sm90:
            jit_specs.append(gen_gemm_sm90_module())
            # fp8 blockscale GEMM (SM90)
            jit_specs.append(gen_fp8_blockscale_gemm_sm90_module())
            # Match the toolkit gate for the enabled stock block-scale op.
            if get_cuda_version() >= Version("12.8"):
                jit_specs.append(gen_fp8bs_gemm_decodem_sm90_module())
            jit_specs.append(gen_fp4_quantization_sm90_module())
            # The generic module only: the device-specific prebuilt-D variants are
            # selected at JIT time and must not follow the build host's GPU.
            jit_specs.append(gen_cutlass_fused_moe_sm90_module(enable_prebuilt_d=False))
            # MonoMoe kernel: single-kernel block-FP8 top-K MoE, Hopper
            # (SM90a) only (uses wgmma.mma_async + TMA).  Hard-specialized to
            # the fixed E=256/N=512/K=2048 shape (BS8).
            jit_specs.append(gen_monomoe_module())
        if has_sm100:
            # SM103 registers its own FP4 quantization, CUTLASS fused MoE and FP4 GEMM
            # below, and takes the SM100f TGV GEMMs instead of these sm_100a ones.
            jit_specs.append(gen_fp4_quantization_sm100_module())
            jit_specs.append(gen_gemm_sm100_module_cutlass_fp4())
        if has_sm100 or has_sm107 or has_sm110:
            # The SM100-named MoE also serves SM107 (via SM100f) and SM110.
            jit_specs.append(gen_cutlass_fused_moe_sm100_module())
        # Both TGV variants share a module name, so a build that also targets SM103
        # must keep only the SM100f one, which runs on both.
        if has_sm100 and not has_sm103:
            # Add TGV GEMM modules for both bf16 and fp16
            jit_specs.append(
                gen_tgv_gemm_sm10x_module(torch.bfloat16, use_sm_100f=False)
            )
            jit_specs.append(
                gen_tgv_gemm_sm10x_module(torch.float16, use_sm_100f=False)
            )
        if has_sm100 or has_sm103:
            # SM103 loads these SM100-named modules too; they build for the targeted SM10x arch.
            jit_specs.append(gen_trtllm_gen_gemm_module())
            jit_specs.append(gen_trtllm_low_latency_gemm_module())
            jit_specs.append(gen_gemm_sm100_module_cutlass_nvfp4_svdquant())
            jit_specs.append(gen_trtllm_gen_fused_moe_sm100_module())
            jit_specs.append(gen_trtllm_gen_routing_module())
        if has_sm100 or has_sm103 or has_sm107:
            # Groupwise FP8 / MXFP4 group GEMM; SM107 loads it via SM100f.
            jit_specs.append(gen_gemm_sm100_module())
        if has_sm100 or has_sm103 or has_sm107 or has_sm110:
            # SM107 (via SM100f) and SM110 load these SM100-named modules too.
            jit_specs.append(gen_gemm_sm100_module_cutlass_fp8())
            jit_specs.append(gen_gemm_sm100_module_cutlass_mxfp8())
        if has_sm100 or has_sm103 or has_sm107 or has_sm110 or has_sm120 or has_sm121:
            # mxfp8_quantize(backend="auto") loads it on every SM >= 10.
            jit_specs.append(gen_mxfp8_quantization_sm100_module())
        if has_sm100f or has_sm103 or has_sm107:
            # Add TGV GEMM modules compiled with SM100f flags for both bf16 and fp16
            jit_specs.append(
                gen_tgv_gemm_sm10x_module(torch.bfloat16, use_sm_100f=True)
            )
            jit_specs.append(gen_tgv_gemm_sm10x_module(torch.float16, use_sm_100f=True))
        if has_sm100a_exact or has_sm103a_exact:
            jit_specs.append(gen_alphamoe_fused_router_module())
        jit_specs.extend(_gen_blackwell_bf16_bmm_aot_specs(sm_capabilities))
        jit_specs.extend(_gen_cake_grouped_fp8_gemm_aot_specs(sm_capabilities))
        jit_specs.extend(
            _gen_cake_grouped_fp8_fused_silu_quant_aot_specs(sm_capabilities)
        )
        if has_sm100a_exact or has_sm103a_exact:
            jit_specs.append(gen_alphamoe_sm100_module())
        if has_sm103:
            jit_specs.append(gen_fp4_quantization_sm103_module())
            jit_specs.append(gen_cutlass_fused_moe_sm103_module())
            jit_specs.append(gen_gemm_sm103_module_cutlass_fp4())
        if sm_capabilities.get("sm103a_exact", False):
            jit_specs.append(gen_cake_fused_moe_warp_decode_module("sm103a"))
            jit_specs.extend(gen_cake_fused_moe_mxfp8_aot_modules("sm_103a"))
        # Kernels of the specialized MoELayer backend register their own modules
        # (flashinfer/fused_moe/backends/specialized/kernels/).
        jit_specs.extend(gen_specialized_moe_aot_modules(sm_capabilities))
        if has_sm107:
            jit_specs.extend(
                gen_cudnn_frost_moe_module(dtype) for dtype in FROST_DTYPES
            )
            jit_specs.append(gen_fp4_quantization_sm107_module())
            jit_specs.append(gen_trtllm_gen_gemm_module(enable_rubin=True))
            jit_specs.append(gen_trtllm_low_latency_gemm_module(enable_rubin=True))
            jit_specs.append(gen_trtllm_gen_fused_moe_sm100_module(enable_rubin=True))
            jit_specs.append(gen_trtllm_gen_routing_module())
        if has_sm107a_exact:
            # Small-M MXFP8 "specialized" GEMM backend: sm_107a-exact (fused
            # scaled cvt + DSMEM cluster reductions), so it ships pre-built
            # only for exact-SM107a wheels; other targets JIT it on demand.
            jit_specs.append(gen_mm_mxfp8_smallm_sm107_module())
        if has_sm107:
            # fp4_gemm_cutlass loads this SM100-named module on SM107 (via SM100f).
            jit_specs.append(gen_gemm_sm100_module_cutlass_fp4())
        if has_sm110:
            jit_specs.append(gen_fp4_quantization_sm110_module())
            # fp4_gemm_cutlass also targets SM110 and must ship in its provider
            # (fused_moe_100 is registered with SM100/SM107 above).
            if not has_sm100:
                jit_specs.append(gen_gemm_sm100_module_cutlass_fp4())
        if has_sm120:
            jit_specs.extend(
                gen_cudnn_frost_moe_module(dtype, "sm_120a") for dtype in FROST_DTYPES
            )
            jit_specs.append(gen_fp4_quantization_sm120_module())
            # Imported here: the package import initializes flashinfer.moe_ep (every
            # MegaMoE backend), which builds without SM120 do not need.
            from flashinfer.moe_ep.shims.sm120.cake_mxfp4 import (
                cake_sm120_megamoe_available,
                gen_cake_sm120_megamoe_aot_modules,
            )

            # Cake SM120 MXFP4 x MXFP8 MegaMoE (moe_ep backend sm120_mxfp4_mxfp8_bf16_cake):
            # the binding and the default DeepSeek-V4-Flash device instances.  Both need
            # the NCCL 2.30.7 Device API (headers + library) at build time.
            if cake_sm120_megamoe_available():
                jit_specs.extend(gen_cake_sm120_megamoe_aot_modules())
            # SM120 only: the CUTLASS SVDQuant kernel is compiled for sm120a and
            # is not shared with SM121, unlike the modules in the branch below.
            jit_specs.append(gen_gemm_sm120_module_cutlass_nvfp4_svdquant())
            # SM120 only: the specialized fp8 blockwise-scale decode GEMMs
            # (gemm_fp8_nt_groupwise backend "specialized") are pinned to the
            # exact sm_120a target (64 KB dynamic-smem opt-in, measured
            # allowlist); SM121 resolves to the stock backends. The kernels
            # use 256-bit ld.global.nc v8.b32 loads (PTX ISA 8.8), first
            # shipped with CUDA 12.9: older toolkits cannot compile the
            # module, matching the runtime dispatch guard.
            if get_cuda_version() >= Version("12.9"):
                jit_specs.append(gen_specialized_gemm_fp8_blockwise_sm120_module())
        if has_sm121:
            jit_specs.append(gen_fp4_quantization_sm121_module())
        if has_sm120 or has_sm121:
            # SM120 and SM121 share the same kernels for fused MOE, GEMM, and attention.
            # The SM120 module generators use supported_major_versions=[12] which
            # compiles for all SM12x targets.
            jit_specs.append(gen_cutlass_fused_moe_sm120_module())
            jit_specs.append(gen_gemm_sm120_module())
            jit_specs.append(gen_gemm_sm120_module_cute())
            jit_specs.append(gen_fp4_gemm_gelu_quantize_sm120_module())
            jit_specs.append(gen_gemm_sm120_module_cutlass_fp4())
            jit_specs.append(gen_gemm_sm120_module_cutlass_mxfp8())
            jit_specs.append(gen_trtllm_fmha_v2_sm120_module())
        if has_sm120f:
            jit_specs.append(gen_fp4_quantization_sm120f_module())

    if (
        has_sm90
        or has_sm100
        or has_sm103
        or has_sm107
        or has_sm110
        or has_sm120
        or has_sm121
    ):
        # mm_bf16(backend="tinygemm") and the router GEMM load this module on
        # SM90+; without it they run nvcc on first use.
        jit_specs.append(gen_tinygemm2_module())
    if (has_sm100 or has_sm103 or has_sm107) and tinygemm2_sm100_has_targets():
        # Generated SM100/SM103/SM107 variant, selected by the router GEMM bias path.
        jit_specs.append(gen_tinygemm2_sm100_module())
    # The Cake programs tinygemm_bf16 tries first, per exact build target.
    jit_specs.extend(_gen_cake_tinygemm2_aot_specs(sm_capabilities))
    if (
        has_sm80
        or has_sm89
        or has_sm90
        or has_sm100
        or has_sm103
        or has_sm107
        or has_sm110
        or has_sm120
        or has_sm121
    ):
        # mm_bf16(backend="cublaslt") supports SM80+ and loads it without MoE.
        jit_specs.append(gen_mm_bf16_cublaslt_module())
    if has_sm100 or has_sm103 or has_sm107:
        # mm_bf16(backend="cutlass") supports SM100/SM103/SM107, without MoE.
        jit_specs.append(gen_gemm_sm100_module_cutlass_bf16())

    if add_comm:
        from .jit.comm import (
            gen_dcp_alltoall_module,
            gen_dcp_lse_reduce_module,
            gen_cake_alltoall_module,
            gen_nvlink_one_sided_alltoall_module,
            gen_nvlink_two_sided_alltoall_module,
            gen_pcie_ipc_ag_rs_module,
            gen_pcie_ipc_comm_module,
            gen_trtllm_comm_module,
            gen_trtllm_mnnvl_comm_module,
            gen_ulysses_lowp_module,
            gen_ulysses_lowp_sm90_module,
            gen_vllm_comm_module,
        )

        jit_specs.append(gen_nvlink_two_sided_alltoall_module())
        if has_sm89 or has_sm120:
            # One module emits the requested SM89/SM120 targets; register it once.
            jit_specs.append(gen_ulysses_lowp_module())
        if has_sm90:
            # The SM90 grid (16/128) lives in its own translation unit pinned to
            # -gencode sm_90a, so it needs its own prebuild; without this every
            # Hopper caller JIT-compiles ulysses_lowp_sm90.cu on first use.
            jit_specs.append(gen_ulysses_lowp_sm90_module())
        if (
            has_sm90
            or has_sm100
            or has_sm100f
            or has_sm103
            or has_sm107
            or has_sm120
            or has_sm120f
            or has_sm121
        ):
            jit_specs.append(gen_trtllm_comm_module())
        if has_sm100 or has_sm103 or has_sm107:
            jit_specs.append(gen_trtllm_mnnvl_comm_module())
        # Specialized two-rank AR + residual + RMSNorm (allreduce_fusion on compute
        # capability 10.3): one module, built for the exact sm_103a target only.
        if has_sm103a_exact:
            jit_specs.append(gen_allreduce_fusion_ws2_specialized_module())
        if has_sm100 or has_sm103 or has_sm107 or has_sm110:
            # dcp_alltoall: kernel itself supports SM90+, but ptxas 12.6.0 has
            # a known state-space inference bug on cp.async.bulk that aborts
            # compilation. has_sm100/has_sm103/has_sm107 imply CUDA >= 12.8 and
            # has_sm110 implies CUDA >= 13.0, which avoids the bug.
            # SM90/SM12x users still get this via JIT.
            jit_specs.append(gen_dcp_alltoall_module())
        if (
            has_sm90
            or has_sm100
            or has_sm100f
            or has_sm103
            or has_sm107
            or has_sm110
            or has_sm120
            or has_sm120f
            or has_sm121
        ):
            jit_specs.append(gen_dcp_lse_reduce_module())
        if has_sm100a_exact:
            jit_specs.append(gen_cake_alltoall_module("sm100a"))
        if has_sm103a_exact:
            jit_specs.append(gen_cake_alltoall_module("sm103a"))
        # Cake NVFP4-transport tensor-parallel all-reduce: exact-architecture
        # programs, one module per (program, exact target); never a family
        # target.
        if has_sm100a_exact:
            jit_specs.extend(gen_cake_fp4_allreduce_aot_modules("sm_100a"))
        if has_sm103a_exact:
            jit_specs.extend(gen_cake_fp4_allreduce_aot_modules("sm_103a"))
        if has_sm107a_exact:
            jit_specs.extend(gen_cake_fp4_allreduce_aot_modules("sm_107a"))
        # NVLink one-sided MoE all-to-all behind flashinfer.moe_ep. The fence path
        # needs SM90+.
        if has_sm90 or has_sm100 or has_sm100f or has_sm103 or has_sm107:
            jit_specs.append(gen_nvlink_one_sided_alltoall_module())
        jit_specs.append(gen_vllm_comm_module())
        # No architecture gate: the kernels use only plain PTX loads/stores
        # and CUDA IPC, and target PCIe machines without NVLink, which is
        # orthogonal to the SM version.
        jit_specs.append(gen_pcie_ipc_comm_module())
        jit_specs.append(gen_pcie_ipc_ag_rs_module())
        # gen_ulysses_a2a_module and gen_ulysses_pcie_module are deliberately
        # absent: Ulysses is JIT-only, and the PCIe module additionally links
        # -libverbs -lmlx5 -lcuda, which an AOT wheel builder cannot be assumed
        # to have.
        # RDMA MoE AlltoAll also remains JIT-only. Its GIN module compiles
        # against external NCCL device headers and links a matching libnccl;
        # the verified SDK/library identity is part of its cache key. Generic
        # AOT builders cannot assume that installation or reuse its binary
        # safely with a different NCCL already loaded by the application.
        # Both loaders in jit.rdma_moe_alltoall are intentionally unregistered;
        # their sources ship through the standard csrc/include package data.

    if add_misc:
        jit_specs += [
            gen_api_log_stats_module(),
            gen_cascade_module(),
            gen_mhc_module(),
            gen_fused_qk_norm_rope_module(),
            gen_norm_module(),
            gen_page_module(),
            gen_quantization_module(),
            gen_rope_module(),
            gen_sampling_module(),
            gen_topk_module(),
        ]
        # Specialized cluster top-p renorm (top_p_renorm_probs on compute capability 10.3):
        # one module, built for the exact sm_103a target only.
        if has_sm103a_exact:
            jit_specs.append(gen_top_p_renorm_specialized_module())
        if has_sm100 or has_sm103 or has_sm107:
            jit_specs.append(gen_blackwell_softmax_module())
        # Cake radix sampling: one fatbin over every 9.x-12.x target (clusters + DSM only).
        if any(
            (has_sm90, has_sm100, has_sm103, has_sm107, has_sm110, has_sm120, has_sm121)
        ):
            jit_specs.append(gen_cake_sampling_module())
        # Fused RMSNorm+SiLU: pre-compile all LUT configs (SM100+ only)
        if has_sm100 or has_sm103:
            for C in _SUPPORTED_C:
                for tokens in _SUPPORTED_TOKENS:
                    for dtype in ["bf16", "fp8", "nvfp4"]:
                        knobs = select_knobs(C, tokens, dtype)
                        if knobs is None:
                            continue
                        wm, sc, kcfg, occ, bpl = knobs
                        cpr = _estimate_ctas_per_row(C, sc, kcfg, bpl)
                        jit_specs.append(
                            gen_rmsnorm_silu_module(C, dtype, wm, cpr, bpl, kcfg, occ)
                        )
            # Fallback configs for common hidden sizes not in the LUT.
            # Fallback knobs depend only on (C, dtype), not num_tokens,
            # so one module per (C, dtype) covers all token counts.
            _FALLBACK_C = [
                768,
                1280,
                1536,
                2048,
                2560,
                3072,
                4096,
                5120,
                6144,
                8192,
            ]
            for C in _FALLBACK_C:
                for dtype in ["bf16", "fp8", "nvfp4"]:
                    knobs = _compute_default_knobs(C, dtype)
                    if knobs is None:
                        continue
                    wm, sc, kcfg, occ, bpl = knobs
                    cpr = _estimate_ctas_per_row(C, sc, kcfg, bpl)
                    jit_specs.append(
                        gen_rmsnorm_silu_module(C, dtype, wm, cpr, bpl, kcfg, occ)
                    )
        # selective_state_update: one module per dtype combo per GPU arch
        _ssu_dtype_combos = [
            # (state,        input,          weight,         matrixA,      stateIndex, state_scale_dtype)
            (
                torch.bfloat16,
                torch.bfloat16,
                torch.bfloat16,
                torch.float32,
                torch.int64,
                None,
            ),
            # int16 state (block-scaled quantization, scale stored as float32)
            (
                torch.int16,
                torch.bfloat16,
                torch.bfloat16,
                torch.float32,
                torch.int64,
                torch.float32,
            ),
            (
                torch.float32,
                torch.bfloat16,
                torch.bfloat16,
                torch.float32,
                torch.int64,
                None,
            ),
        ]
        _ssu_dims = [64]
        _ssu_dstates = [128]
        _ssu_ntokens = [1, 4, 6, 8]
        _ssu_cu_seqlens_dtypes = [torch.int32, torch.int64]
        _ssu_num_accepted_dtypes = [torch.int32, torch.int64]
        if has_sm80:
            for dtype_combo, dim, dstate, ntokens, cs_dtype, na_dtype in product(
                _ssu_dtype_combos,
                _ssu_dims,
                _ssu_dstates,
                _ssu_ntokens,
                _ssu_cu_seqlens_dtypes,
                _ssu_num_accepted_dtypes,
            ):
                jit_specs.append(
                    # false positive: mypy can't resolve the signature because flashinfer.jit deps (filelock etc.)
                    # are absent in mypy's isolated env, causing it to infer an incorrect function signature
                    gen_selective_state_update_module(
                        *dtype_combo, dim, dstate, ntokens, cs_dtype, na_dtype
                    )  # type: ignore[call-arg]
                )
        if has_sm90:
            for dtype_combo, dim, dstate, ntokens, cs_dtype, na_dtype in product(
                _ssu_dtype_combos,
                _ssu_dims,
                _ssu_dstates,
                _ssu_ntokens,
                _ssu_cu_seqlens_dtypes,
                _ssu_num_accepted_dtypes,
            ):
                jit_specs.append(
                    # same false positive as above
                    gen_selective_state_update_sm90_module(  # type: ignore[call-arg]
                        *dtype_combo, dim, dstate, ntokens, cs_dtype, na_dtype
                    )
                )
        # The autotuner's delay_kernel lives here on every arch; it needs only
        # __nanosleep (SM70+).
        jit_specs.append(gen_trtllm_utils_module())
        # FP4 KV cache quantization/dequantization
        jit_specs.append(gen_fp4_kv_dequantization_module())
        if (
            has_sm80
            or has_sm100
            or has_sm103
            or has_sm107
            or has_sm110
            or has_sm120
            or has_sm121
        ):
            jit_specs.append(gen_fp4_kv_quantization_module())

    if (
        add_xqa and get_cuda_version() > Version("12.8")
    ):  # TODO: Earlier cuda versions have compile issues, will be fixed in future releases
        # Define XQA configurations to iterate over
        xqa_input_type_ = [torch.float16, torch.bfloat16]
        xqa_fp8_kv_cache_ = [True, False]
        xqa_token_per_page_ = [16, 32, 64, 128]
        xqa_head_size_ = [64, 128, 256]
        xqa_head_grp_size_ = [1, 2, 4, 8]  # Different group sizes for MQA/GQA

        jit_specs += list(
            gen_xqa(
                xqa_input_type_,
                xqa_fp8_kv_cache_,
                xqa_token_per_page_,
                xqa_head_size_,
                xqa_head_grp_size_,
                use_sliding_window_,
                has_sm90,
                has_sm100,
                has_sm103,
                has_sm120,
                has_sm121,
            )
        )
        # Other per-TP-shard q/kv head ratios of public GQA models, e.g. 6 for
        # Qwen3.5-27B (head_dim 256) and MiniMax-M2, 12 for GLM-4.5. SM90/SM12x
        # only: backend="auto" picks trtllm-gen over XQA on SM10x.
        for xqa_head_size, xqa_head_grp_size in XQA_EXTRA_HEAD_DIM_GROUP_RATIOS:
            jit_specs += list(
                gen_xqa(
                    xqa_input_type_,
                    xqa_fp8_kv_cache_,
                    xqa_token_per_page_,
                    [xqa_head_size],
                    [xqa_head_grp_size],
                    [False],
                    has_sm90,
                    False,
                    False,
                    has_sm120,
                    has_sm121,
                )
            )
        if has_sm90 or has_sm120 or has_sm121:
            for (
                (xqa_head_size, xqa_head_grp_size),
                fp8_kv_cache,
                token_per_page,
                q_seq_len,
                use_ragged_q,
            ) in product(
                XQA_SPEC_DEC_HEAD_DIM_GROUP_RATIOS,
                xqa_fp8_kv_cache_,
                XQA_SPEC_DEC_PAGE_SIZES,
                XQA_SPEC_DEC_Q_SEQ_LENS,
                [False, True],
            ):
                # Ragged Q yields the uniform module's name unless it changes
                # the build (SM90 targets only); dedup below drops the repeat.
                jit_specs.append(
                    gen_xqa_module(
                        input_dtype=torch.bfloat16,
                        kv_cache_dtype=(
                            torch.float8_e4m3fn if fp8_kv_cache else torch.bfloat16
                        ),
                        page_size=token_per_page,
                        head_dim=xqa_head_size,
                        head_group_ratio=xqa_head_grp_size,
                        use_sliding_window=False,
                        output_dtype=torch.bfloat16,
                        q_seq_len=q_seq_len,
                        use_ragged_q=use_ragged_q,
                    )
                )

        if has_sm120 or has_sm121:
            for (
                (xqa_head_size, xqa_head_grp_size),
                token_per_page,
                q_seq_len,
            ) in product(
                XQA_NVFP4_KV_HEAD_DIM_GROUP_RATIOS,
                XQA_SPEC_DEC_PAGE_SIZES,
                (1,) + XQA_SPEC_DEC_Q_SEQ_LENS,
            ):
                jit_specs.append(
                    gen_xqa_module(
                        input_dtype=torch.bfloat16,
                        kv_cache_dtype=torch.uint8,
                        page_size=token_per_page,
                        head_dim=xqa_head_size,
                        head_group_ratio=xqa_head_grp_size,
                        use_sliding_window=False,
                        output_dtype=torch.bfloat16,
                        q_seq_len=q_seq_len,
                    )
                )

    if has_sm90:
        jit_specs.append(gen_mla_swa_sm90_module())
        # DSA sparse-MLA decode over the fp8_ds_mla Page64 cache (SM90).
        jit_specs.append(gen_sparse_mla_sm90_module())

    # Sparse-MLA paged attention for SM120 family (DSv4 + DSv3.2 / GLM5.1).
    if has_sm120 or has_sm121:
        jit_specs.append(gen_sparse_mla_sm120_module())
        # Cake DSv4 NVFP4 sparse-MLA decode + prefill (backend="cake" on SM120/SM121).
        jit_specs.append(gen_cake_sparse_mla_sm120_dsv4_nvfp4_module())
        # Cake DSv4 NVFP4 cache writers (fused GPT-J RoPE + quantize + paged insert
        # for the backend="cake" / kv_cache_format="nvfp4" route); present once exported.
        if cake_dsv4_nvfp4_rope_insert_available():
            jit_specs.append(gen_cake_dsv4_nvfp4_rope_insert_module())
        # Cake DSv4.1 mixed-cache sparse-MLA decode (backend="cake",
        # kv_cache_format="fp8_dsv41_fp4_ca"); present once the family is exported.
        if cake_sparse_mla_sm120_dsv41_mixed_available():
            jit_specs.append(gen_cake_sparse_mla_sm120_dsv41_mixed_module())

    # Add cuDNN FMHA module
    jit_specs.append(gen_cudnn_fmha_module())

    # dedup
    names = set()
    ret: List[JitSpec] = []
    for jit_spec in jit_specs:
        if jit_spec.name not in names:
            names.add(jit_spec.name)
            ret.append(jit_spec)
    return ret


def copy_built_kernels(
    jit_specs: List[JitSpec],
    out_dir: Path,
) -> None:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    for jit_spec in jit_specs:
        # module.dll on Windows and <name>.so elsewhere: the file the loader opens.
        library_name = jit_env.jit_library_name(jit_spec.name)
        src = jit_env.FLASHINFER_JIT_DIR / jit_spec.name / library_name
        dst = out_dir / jit_spec.name / library_name
        dst.parent.mkdir(exist_ok=False, parents=False)
        shutil.copy2(src, dst)


def generate_jit_specs(
    project_root: Path,
    build_dir: Path,
    config: dict = None,
    verbose: bool = False,
) -> List[JitSpec]:
    """
    Generate the AOT JIT specs without compiling them.

    Points the JIT environment at ``project_root`` and ``build_dir`` (generated
    sources are written below ``build_dir``) and returns every spec the build
    would compile for ``FLASHINFER_CUDA_ARCH_LIST``. That variable must be set
    before ``flashinfer`` is first imported, since the compilation context reads
    it at import.

    Args:
        project_root: Project root directory
        build_dir: Build directory for generated sources
        config: Configuration dictionary to override defaults (optional)
        verbose: Whether to print a build summary
    """
    # Start with default config and override with user config
    final_config = get_default_config()
    if config is not None:
        final_config.update(config)
    config = final_config
    # Cuda Arch
    if "FLASHINFER_CUDA_ARCH_LIST" not in os.environ:
        raise RuntimeError("Please explicitly set env var FLASHINFER_CUDA_ARCH_LIST.")

    sm_capabilities = detect_sm_capabilities()

    # Update data dir
    jit_env.FLASHINFER_CSRC_DIR = project_root / "csrc"
    jit_env.FLASHINFER_INCLUDE_DIR = project_root / "include"
    jit_env.CUTLASS_INCLUDE_DIRS = [
        project_root / "3rdparty" / "cutlass" / "include",
        project_root / "3rdparty" / "cutlass" / "tools" / "util" / "include",
    ]
    jit_env.SPDLOG_INCLUDE_DIR = project_root / "3rdparty" / "spdlog" / "include"

    # Update workdir
    jit_env.FLASHINFER_WORKSPACE_DIR = build_dir
    jit_env.FLASHINFER_JIT_DIR = build_dir / "cached_ops"
    jit_env.FLASHINFER_GEN_SRC_DIR = build_dir / "generated"
    jit_env.FLASHINFER_JIT_DIR.mkdir(parents=True, exist_ok=True)
    jit_env.FLASHINFER_GEN_SRC_DIR.mkdir(parents=True, exist_ok=True)

    # Print summary
    if verbose:
        print("AOT build summary:")
        print("  build_dir:", build_dir)
        print("  fa2_head_dim:", config["fa2_head_dim"])
        print("  fa3_head_dim:", config["fa3_head_dim"])
        print("  f16_dtype:", config["f16_dtype"])
        print("  f8_dtype:", config["f8_dtype"])
        print("  use_sliding_window:", config["use_sliding_window"])
        print("  use_logits_soft_cap:", config["use_logits_soft_cap"])
        print("  FLASHINFER_CUDA_ARCH_LIST:", os.environ["FLASHINFER_CUDA_ARCH_LIST"])
        print("  SM capabilities detected:")
        for sm_name, has_sm in sm_capabilities.items():
            if has_sm:
                print(f"    {sm_name}: True")
        for key in [
            "add_comm",
            "add_gemma",
            "add_oai_oss",
            "add_moe",
            "add_act",
            "add_misc",
            "add_xqa",
        ]:
            print(f"  {key}:", config[key])

    # Generate JIT specs
    if verbose:
        print("Generating JIT specs...")
    jit_specs = gen_all_modules(
        config["f16_dtype"],
        config["f8_dtype"],
        config["fa2_head_dim"],
        config["fa3_head_dim"],
        config["use_sliding_window"],
        config["use_logits_soft_cap"],
        sm_capabilities,
        config["add_comm"],
        config["add_gemma"],
        config["add_oai_oss"],
        config["add_moe"],
        config["add_act"],
        config["add_misc"],
        config["add_xqa"],
    )
    if verbose:
        print("Total ops:", len(jit_specs))
    return jit_specs


def compile_and_package_modules(
    out_dir: Optional[Path],
    build_dir: Path,
    project_root: Path,
    config: dict = None,
    verbose: bool = False,
    skip_prebuilt: bool = True,
) -> None:
    """
    Compile and package modules based on the provided configuration.

    Args:
        out_dir: Output directory for packaged modules
        build_dir: Build directory for compilation
        project_root: Project root directory
        config: Configuration dictionary to override defaults (optional)
        verbose: Whether to print verbose build output
        skip_prebuilt: Whether to skip pre-built modules
    """
    if verbose and out_dir is not None:
        print("AOT output directory:", out_dir)
    jit_specs = generate_jit_specs(
        project_root, build_dir, config=config, verbose=verbose
    )

    # Build
    build_jit_specs(jit_specs, verbose=verbose, skip_prebuilt=skip_prebuilt)

    # Copy built kernels
    if out_dir is not None:
        copy_built_kernels(jit_specs, out_dir)
    if verbose:
        print("AOT kernels saved to:", out_dir)


def parse_bool(s: str) -> bool:
    if s.lower() in ("true", "1"):
        return True
    elif s.lower() in ("false", "0"):
        return False
    else:
        raise ValueError(f"Invalid boolean value: {s}")


def parse_head_dim(head_dim: str) -> Tuple[int, int]:
    qo, kv = map(int, head_dim.split(","))
    return qo, kv


def get_default_config():
    """Get default AOT configuration"""
    return {
        # Note: head_dim=512 (FA2 prefill/decode, SM80+) excluded to reduce
        # space in the jit-cache wheel.
        "fa2_head_dim": [(64, 64), (128, 128), (256, 256)],
        "fa3_head_dim": [(192, 128), (128, 128), (64, 64), (256, 256)],
        "f16_dtype": [torch.float16, torch.bfloat16],
        "f8_dtype": [torch.float8_e4m3fn],
        "use_sliding_window": [False, True],
        "use_logits_soft_cap": [False, True],
        "add_comm": True,
        "add_gemma": True,
        "add_oai_oss": True,
        "add_moe": True,
        "add_act": True,
        "add_misc": True,
        "add_xqa": True,
    }


def detect_sm_capabilities():
    """Detect SM capabilities"""
    compilation_context = CompilationContext()
    gencode_flags_list = compilation_context.get_nvcc_flags_list(
        supported_major_versions=None
    )

    def has_sm(compute: str, version: str) -> bool:
        if not any(compute in flag for flag in gencode_flags_list):
            return False
        return get_cuda_version() >= Version(version)

    # Check https://docs.nvidia.com/cuda/parallel-thread-execution/#release-notes
    # for CUDA version and SM compatibility.
    # `sm80` is true if any 8.x arch (sm_80/sm_86/sm_89) is in the build —
    # all support cp.async, which the SSU MTP-simple kernel requires.
    has_any_sm8x = any(major == 8 for major, _ in compilation_context.TARGET_CUDA_ARCHS)
    cuda_version = get_cuda_version()
    flash_kda_family_arches = {
        (10, "0a"),
        (10, "0f"),
        (10, "3a"),
        (10, "3f"),
        (10, "7a"),
    }
    flash_kda_decode_sm103_arches = {(10, "3a"), (10, "3f")}
    return {
        "bgmv_moe": any(
            major in BGMV_MOE_SUPPORTED_MAJOR_VERSIONS
            for major, _ in compilation_context.TARGET_CUDA_ARCHS
        ),
        "sm80": has_any_sm8x and cuda_version >= Version("11.0"),
        # Keep the existing CUDA >= 12.8 floor for Lowp AOT builds.
        "sm89": has_sm("compute_89", "12.8"),
        "sm90": has_sm("compute_90", "12.3"),
        "sm90a_exact": (9, "0a") in compilation_context.TARGET_CUDA_ARCHS
        and cuda_version >= Version("12.3"),
        "sm100": has_sm("compute_100", "12.8"),
        "sm100a_exact": (10, "0a") in compilation_context.TARGET_CUDA_ARCHS
        and cuda_version >= Version("12.8"),
        "blackwell_msa_sm100a": (
            (10, "0a") in compilation_context.TARGET_CUDA_ARCHS
            and cuda_version >= Version("12.8")
        ),
        "blackwell_msa_sm103a": (
            bool({(10, "3a"), (10, "3f")} & compilation_context.TARGET_CUDA_ARCHS)
            and cuda_version >= Version("12.9")
        ),
        "flash_kda_prefill_sm100a": (
            (10, "0a") in compilation_context.TARGET_CUDA_ARCHS
            and cuda_version >= Version("12.8")
        ),
        "flash_kda_prefill_sm103a": (
            (10, "3a") in compilation_context.TARGET_CUDA_ARCHS
            and cuda_version >= Version("12.9")
        ),
        "cake_kda_prefill_sm100a": (
            (10, "0a") in compilation_context.TARGET_CUDA_ARCHS
            and cuda_version >= Version("12.8")
        ),
        "cake_kda_prefill_sm103a": (
            (10, "3a") in compilation_context.TARGET_CUDA_ARCHS
            and cuda_version >= Version("12.9")
        ),
        "sm100f": has_sm("compute_100", "12.9"),
        "flash_kda_decode_sm100a_legacy": (
            (10, "0a") in compilation_context.TARGET_CUDA_ARCHS
            and Version("12.8") <= cuda_version < Version("12.9")
        ),
        "flash_kda_decode_sm100f": bool(
            flash_kda_family_arches & compilation_context.TARGET_CUDA_ARCHS
        )
        and cuda_version >= Version("12.9"),
        "flash_kda_decode_sm103a_direct": bool(
            flash_kda_decode_sm103_arches & compilation_context.TARGET_CUDA_ARCHS
        )
        and cuda_version >= Version("12.9"),
        "cake_kda_decode_sm100a_legacy": (
            (10, "0a") in compilation_context.TARGET_CUDA_ARCHS
            and Version("12.8") <= cuda_version < Version("12.9")
        ),
        "cake_kda_decode_sm100f": bool(
            flash_kda_family_arches & compilation_context.TARGET_CUDA_ARCHS
        )
        and cuda_version >= Version("12.9"),
        "cake_kda_decode_sm103a_direct": bool(
            flash_kda_decode_sm103_arches & compilation_context.TARGET_CUDA_ARCHS
        )
        and cuda_version >= Version("12.9"),
        "flash_kda_packed_t1_sm100a": (
            (10, "0a") in compilation_context.TARGET_CUDA_ARCHS
            and Version("12.8") <= cuda_version < Version("12.9")
        ),
        "flash_kda_packed_t1_sm100f": (
            bool(flash_kda_family_arches & compilation_context.TARGET_CUDA_ARCHS)
            and cuda_version >= Version("12.9")
        ),
        "cake_megamoe_topk_reduce_sm100a": (
            (10, "0a") in compilation_context.TARGET_CUDA_ARCHS
            and cuda_version >= Version("12.8")
        ),
        "cake_megamoe_topk_reduce_sm103a": (
            (10, "3a") in compilation_context.TARGET_CUDA_ARCHS
            and cuda_version >= Version("12.9")
        ),
        "cake_megamoe_topk_reduce_sm107a": (
            (10, "7a") in compilation_context.TARGET_CUDA_ARCHS
            and cuda_version >= Version("13.0")
        ),
        "cake_selective_state_update_sm100a": (
            (10, "0a") in compilation_context.TARGET_CUDA_ARCHS
            and cuda_version >= Version("12.8")
        ),
        "cake_selective_state_update_sm103a": (
            (10, "3a") in compilation_context.TARGET_CUDA_ARCHS
            and cuda_version >= Version("12.9")
        ),
        "sm103": has_sm("compute_103", "12.9"),
        "sm103a_exact": (10, "3a") in compilation_context.TARGET_CUDA_ARCHS
        and cuda_version >= Version("12.9"),
        "sm107a_exact": (10, "7a") in compilation_context.TARGET_CUDA_ARCHS
        and cuda_version >= Version("13.0"),
        "sm107": has_sm("compute_107", "12.9"),
        "sm110": has_sm("compute_110", "13.0"),
        "sm120": has_sm("compute_120", "12.8"),
        "sm120f": has_sm("compute_120f", "12.9"),
        "sm121": has_sm("compute_121", "12.9"),
    }


def register_default_modules() -> int:
    """Register the default set of modules"""
    config = get_default_config()
    sm_capabilities = detect_sm_capabilities()

    jit_specs = gen_all_modules(
        config["f16_dtype"],
        config["f8_dtype"],
        config["fa2_head_dim"],
        config["fa3_head_dim"],
        config["use_sliding_window"],
        config["use_logits_soft_cap"],
        sm_capabilities,
        config["add_comm"],
        config["add_gemma"],
        config["add_oai_oss"],
        config["add_moe"],
        config["add_act"],
        config["add_misc"],
        config["add_xqa"],
    )
    return len(jit_specs)


def main():
    parser = argparse.ArgumentParser(
        description="Ahead-of-Time (AOT) build all modules"
    )
    parser.add_argument("--out-dir", type=Path, help="Output directory")
    parser.add_argument("--build-dir", type=Path, help="Build directory")
    parser.add_argument(
        "--fa2-head-dim",
        nargs="*",
        help="FA2 head dim pair of qk and vo, separated by comma",
    )
    parser.add_argument(
        "--fa3-head-dim",
        nargs="*",
        help="FA3 head dim pair of qk and vo, separated by comma",
    )
    parser.add_argument(
        "--f16-dtype",
        nargs="*",
        choices=["float16", "bfloat16"],
        help="16-bit data type",
    )
    parser.add_argument(
        "--f8-dtype",
        nargs="*",
        choices=["float8_e4m3fn", "float8_e5m2"],
        help="8-bit data type",
    )
    parser.add_argument(
        "--use-sliding-window", nargs="*", help="Use sliding window attention"
    )
    parser.add_argument("--use-logits-soft-cap", nargs="*", help="Use logits soft cap")
    parser.add_argument(
        "--add-comm",
        type=parse_bool,
        help="Add communication kernels (trtllm_comm, vllm_comm, pcie_ipc_comm, pcie_ipc_ag_rs)",
    )
    parser.add_argument(
        "--add-gemma",
        type=parse_bool,
        help="Add kernels for Gemma Model (head_dim=256, use_sliding_window, use_logits_soft_cap)",
    )
    parser.add_argument(
        "--add-oai-oss",
        type=parse_bool,
        help="Add kernels for OAI OSS Model (head_dim=64, use_sliding_window)",
    )
    parser.add_argument("--add-moe", type=parse_bool, help="Add MoE kernels")
    parser.add_argument("--add-act", type=parse_bool, help="Add activation kernels")
    parser.add_argument("--add-misc", type=parse_bool, help="Add miscellaneous kernels")
    parser.add_argument(
        "--add-xqa", type=parse_bool, help="Add XQA (Cross-Query Attention) kernels"
    )
    args = parser.parse_args()

    # Start with default configuration
    project_root = Path(__file__).resolve().parents[1]
    config = get_default_config()
    build_dir = jit_env.FLASHINFER_WORKSPACE_DIR
    out_dir: Optional[Path] = None
    if args.out_dir:
        out_dir = Path(args.out_dir)
    if args.build_dir:
        build_dir = Path(args.build_dir)
    if args.fa2_head_dim:
        config["fa2_head_dim"] = [parse_head_dim(dim) for dim in args.fa2_head_dim]
    if args.fa3_head_dim:
        config["fa3_head_dim"] = [parse_head_dim(dim) for dim in args.fa3_head_dim]
    if args.f16_dtype:
        config["f16_dtype"] = [getattr(torch, dtype) for dtype in args.f16_dtype]
    if args.f8_dtype:
        config["f8_dtype"] = [getattr(torch, dtype) for dtype in args.f8_dtype]
    if args.use_sliding_window:
        config["use_sliding_window"] = [parse_bool(s) for s in args.use_sliding_window]
    if args.use_logits_soft_cap:
        config["use_logits_soft_cap"] = [
            parse_bool(s) for s in args.use_logits_soft_cap
        ]

    for key in [
        "add_comm",
        "add_gemma",
        "add_oai_oss",
        "add_moe",
        "add_act",
        "add_misc",
        "add_xqa",
    ]:
        arg_value = getattr(args, key, None)
        if arg_value is not None:
            config[key] = arg_value

    # Use the reusable compile_and_package_modules function
    compile_and_package_modules(
        out_dir=out_dir,
        build_dir=build_dir,
        project_root=project_root,
        config=config,
        verbose=True,
        skip_prebuilt=False,
    )


if __name__ == "__main__":
    main()
