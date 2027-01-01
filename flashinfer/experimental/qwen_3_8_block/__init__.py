# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Backend of the experimental Qwen 3.8 Flash-Next gated attention block API (``flashinfer.qwen_3_8_block``).

The whole Qwen 3.8 Flash-Next sparse-attention sub-layer -- the DECODE step, and the EXTEND step behind the ``extend`` /
``prefill`` forms (a uniform chunk of every sequence behind a cached prefix; it writes the serving caches a decode step reads) --:
the QKV + gate + indexer projection, QK-RMSNorm with partial RoPE, the paged-KV write-through, the in-block indexer (the raw-key
ring, the paged compressed-key cache, the paged scorer, the per-row top-k), block-sparse GQA attention at head dim 256 over the
selected 4-token blocks, the sigmoid gate and the out projection -- in ONE call over the serving stack's own caches, on SM107 (Rubin, cc 10.7) only, bf16, as CuTe DSL kernels
from the installed cuDNN Frontend package (``nvidia-cudnn-frontend``, imported as ``cudnn``), behind the same version gate as the Qwen
3.5 package (``support.CUDNN_FRONTEND_REQUIRED``).  Nothing here imports the DSL, the kernels or
torch at package-import time: the lightweight ``support`` module answers the dispatch question, ``api`` builds and runs plans on
first use.  The three forms are one cuDNN Frontend declaration form and are served together (``support.FORMS == ("prefill", "extend",
"decode")`` on a served device); the extend forms take a chunk of any length up to the block table's reach, at any batch (the band slab's
projection rides the JIT route at every row count since cuDNN Frontend 1.36); ONE run of any form holds at most 65,535 rows
(``batch x q_len_per_req``) at this pin -- ``support.EXTEND_ROWS_GRID_MAX``: cuDNN Frontend's indexer's query compress, the decode step's and
the extend step's, launches with the run's row count as a CUDA grid dimension, so a run past that count is a typed decline until the
compressor's grid is flattened upstream.
"""

__all__ = ["api", "support", "weights", "rope"]


def __getattr__(name):
    # A deferred support-check import must not load the execution implementation (the cudnn_frost precedent).
    if name in __all__:
        import importlib

        return importlib.import_module("." + name, __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
