# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Experimental SM120 decode attention over a page-interleaved NVFP4 KV cache.

Selected only with ``trtllm_batch_decode_with_kv_cache(backend="sm120_cute")``. See README.md.
"""

from .backend import PAGE_BYTES, page_pool_views, run, workspace_size

__all__ = ["PAGE_BYTES", "page_pool_views", "run", "workspace_size"]
