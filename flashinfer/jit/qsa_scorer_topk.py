# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0

from . import env as jit_env
from .core import JitSpec, current_compilation_context, gen_jit_spec


def gen_qsa_scorer_topk_module() -> JitSpec:
    return gen_jit_spec(
        "qsa_scorer_topk",
        [
            jit_env.FLASHINFER_CSRC_DIR / "qsa_scorer_topk.cu",
            jit_env.FLASHINFER_CSRC_DIR / "qsa_scorer_topk_jit_binding.cu",
        ],
        extra_cuda_cflags=current_compilation_context.get_nvcc_flags_list(
            supported_major_versions=[8, 9, 10, 11, 12]
        ),
    )
