# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0

"""JIT spec for the QSA stage-1 prefill top-k block indexer (flat BF16 keys, SM107)."""

from pathlib import Path

from ...jit.core import JitSpec, current_compilation_context, gen_jit_spec


def gen_qsa_prefill_topk_indexer_module() -> JitSpec:
    nvcc_flags = current_compilation_context.get_nvcc_flags_list(
        supported_major_versions=[10]
    )
    return gen_jit_spec(
        "qsa_prefill_topk_indexer",
        [Path(__file__).resolve().parent / "csrc" / "qsa_prefill_topk_indexer.cu"],
        extra_cuda_cflags=nvcc_flags,
    )
