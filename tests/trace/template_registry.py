# Copyright (c) 2025-2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Deterministic discovery of APIs registered with trace templates.

Pytest first collects the complete suite to build the sharding manifest, then
collects one source file per worker process.  A source file must therefore
produce the same parametrized node IDs regardless of modules imported by other
tests.  Import every registration module here, filter out unrelated registry
state, and sort the result by stable API identity.

Keep ``_TRACE_REGISTRATION_MODULES`` synchronized with modules containing
``@flashinfer_api(trace=...)``.  ``test_template_registry.py`` enforces this
inventory.
"""

from __future__ import annotations

import importlib
from typing import Any, Callable

TraceRegistryEntry = tuple[Callable[..., Any], Any, str]


_TRACE_REGISTRATION_MODULES = (
    "flashinfer.activation",
    "flashinfer.attention._core",
    "flashinfer.attention.prims_ts.variants.q_token_kv_block_sparse_metadata",
    "flashinfer.attn_scores.attn_scores",
    "flashinfer.cake_vsa",
    "flashinfer.cascade",
    "flashinfer.comm._ulysses_lowp",
    "flashinfer.comm.allreduce",
    "flashinfer.comm.dcp_alltoall",
    "flashinfer.comm.dcp_lse_reduce",
    "flashinfer.comm.mnnvl_cutedsl_ag",
    "flashinfer.comm.mnnvl_cutedsl_moe_finalize",
    "flashinfer.comm.pcie_ipc_ar",
    "flashinfer.comm.pcie_ipc_collectives.all_gather",
    "flashinfer.comm.pcie_ipc_collectives.reduce_scatter",
    "flashinfer.comm.rdma_moe_alltoall",
    "flashinfer.comm.tp_moe_finalize_rmsnorm",
    "flashinfer.comm.ulysses",
    "flashinfer.concat_ops",
    "flashinfer.cudnn.decode",
    "flashinfer.cudnn.prefill",
    "flashinfer.cute_dsl.add_rmsnorm_fp4quant",
    "flashinfer.cute_dsl.attention.wrappers.batch_mla",
    "flashinfer.cute_dsl.attention.wrappers.batch_prefill",
    "flashinfer.cute_dsl.rmsnorm_fp4quant",
    "flashinfer.deco",
    "flashinfer.decode",
    "flashinfer.diffusion_ops.minimax_h3",
    "flashinfer.fused_moe.alphamoe_sm100",
    "flashinfer.fused_moe.backends.prims_ts.bf16_op",
    "flashinfer.fused_moe.backends.prims_ts.fp4_op",
    "flashinfer.fused_moe.backends.prims_ts.fp8_op",
    "flashinfer.fused_moe.alphamoe_fused_router",
    "flashinfer.fused_moe.core",
    "flashinfer.fused_moe.alphamoe_nvfp4_sm100",
    "flashinfer.fused_moe.cute_dsl.b12x_moe",
    "flashinfer.fused_moe.cute_dsl.fused_moe",
    "flashinfer.fused_moe.cute_dsl.sm90_fused_moe",
    "flashinfer.fused_moe.fused_routing_dsv3",
    "flashinfer.fused_moe.hash_topk",
    "flashinfer.fused_moe.layer",
    "flashinfer.fused_moe.monomoe",
    "flashinfer.fused_moe.multi_head_latent_moe._layer",
    "flashinfer.fused_moe.multi_head_latent_moe.api",
    "flashinfer.fused_moe.prepare",
    "flashinfer.fused_moe.trtllm_gen_routing",
    "flashinfer.fused_moe.w4a16_mxfp4_moe",
    "flashinfer.gdn2_prefill",
    "flashinfer.gdp_prefill",
    "flashinfer.gdp_conv_replay_decode",
    "flashinfer.gdn_decode",
    "flashinfer.gdn_kernels.experimental.gdn_fused_decode",
    "flashinfer.gdn_paged",
    "flashinfer.gdn_prefill",
    "flashinfer.gemm.fp4_gelu",
    "flashinfer.gemm.gemm_base",
    "flashinfer.gemm.gemm_bf16_fp4",
    "flashinfer.gemm.gemm_bf16_fp4_gather",
    "flashinfer.gemm.gemm_svdquant",
    "flashinfer.gemm.kernels.grouped_gemm_masked_wrapper",
    "flashinfer.gemm.routergemm",
    "flashinfer.gemm.gemm_bf16_fp8",
    "flashinfer.kda",
    "flashinfer.kda_decode",
    "flashinfer.mamba.selective_state_update",
    "flashinfer.mamba.ssd_combined",
    "flashinfer.mhc",
    "flashinfer.mla._batch_mla._wrapper",
    "flashinfer.mla._core",
    "flashinfer.mla._sparse_mla_sm120._api",
    "flashinfer.mla._swa",
    "flashinfer.mla_kv_pack",
    "flashinfer.cake_minimax_h3",
    "flashinfer.msa_ops.proxy_score",
    "flashinfer.msa_ops.sparse_decode",
    "flashinfer.msa_ops.sparse_prefill",
    "flashinfer.msa_ops.sparse_topk_select",
    "flashinfer.norm",
    "flashinfer.nvfp4_attention_sm120",
    "flashinfer.page",
    "flashinfer.pod",
    "flashinfer.prefill",
    "flashinfer.qsa",
    "flashinfer.quantization.fp4_quantization",
    "flashinfer.quantization.fp8_quantization",
    "flashinfer.rope",
    "flashinfer.sampling",
    "flashinfer.sdsa.indexer",
    "flashinfer.sdsa.token_sparse",
    "flashinfer.sparse",
    "flashinfer.topk",
    "flashinfer.topk_varlen.topk_varlen",
    "flashinfer.xqa",
)


def trace_registry_entry_key(entry: TraceRegistryEntry) -> tuple[str, str, str]:
    func, _, label = entry
    return func.__module__, func.__qualname__, label


def collect_registered_trace_templates() -> list[TraceRegistryEntry]:
    """Return available trace registrations in deterministic order.

    Optional backends are allowed to be unavailable.  An entry is included
    only when its defining module imports successfully in this process, so a
    partially imported optional module cannot leak state from earlier pytest
    collection.
    """

    available_modules: set[str] = set()
    for module_name in _TRACE_REGISTRATION_MODULES:
        try:
            importlib.import_module(module_name)
        except ImportError:
            continue
        available_modules.add(module_name)

    from flashinfer.api_logging import _TRACE_REGISTRY

    # Experimental APIs live in core modules, so filter them by the flag that
    # @flashinfer_experimental_api sets on the registered function; they are
    # exercised by the experimental lane, not the stable trace tests.
    entries = [
        entry
        for entry in _TRACE_REGISTRY
        if entry[0].__module__ in available_modules
        and not getattr(entry[0], "is_experimental", False)
    ]
    keys = [trace_registry_entry_key(entry) for entry in entries]
    if len(keys) != len(set(keys)):
        raise RuntimeError(
            "duplicate trace-template registration identities prevent "
            "deterministic pytest parameter IDs"
        )
    return sorted(entries, key=trace_registry_entry_key)
