# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""cuDNN-FE kernels shipped with a FlashInfer jit-cache provider.

A jit-cache provider wheel (one per CUDA architecture) may carry
``jit_cache/cudnn_frontend/``: cuDNN-FE compiled-cache entries of the portable
tier, built with :func:`build_cudnn_frontend_bundle` on a GPU of that
architecture. Before its first cuDNN graph build, a process installs them into
cuDNN-FE's compiled cache (:func:`seed_cudnn_frontend_bundles`). cuDNN-FE accepts
an entry only when its environment manifest equals the running one (cuDNN-FE
version and source, CuTe DSL, tvm-ffi, compute capability, host architecture),
so a bundle serves exactly the cuDNN-FE it was built with and is ignored
otherwise.
"""

import functools
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Iterable, Optional, Tuple

import torch

BUNDLE_DIR_NAME = "cudnn_frontend"

# (num_qo_heads, num_kv_heads, head_dim, page_size) of the paged-prefill configs a bundle covers by default.
DEFAULT_PAGED_PREFILL_CONFIGS: Tuple[Tuple[int, int, int, int], ...] = (
    (32, 8, 128, 16),
    (32, 8, 128, 64),
    (64, 8, 128, 16),
    (64, 8, 128, 64),
)


def build_cudnn_frontend_bundle(
    out_dir,
    configs: Iterable[Tuple[int, int, int, int]] = DEFAULT_PAGED_PREFILL_CONFIGS,
    dtype: torch.dtype = torch.bfloat16,
) -> int:
    """Compile every paged-prefill kernel of ``configs`` and copy the portable entries to ``out_dir``.

    Runs on a GPU of the target architecture. The compiles run in a fresh child
    process: graphs this process already built would otherwise be served from
    its in-process caches and compile nothing. Returns the number of entries written.
    """
    code = (
        "import json, sys, torch\n"
        "from flashinfer.cudnn.warmup import precompile_cudnn_paged_prefill\n"
        "for config in json.loads(sys.argv[1]):\n"
        "    precompile_cudnn_paged_prefill(*config, dtype=getattr(torch, sys.argv[2]))\n"
    )
    with tempfile.TemporaryDirectory() as scratch:
        env = dict(os.environ, CUDNN_FRONTEND_COMPILED_CACHE=scratch)
        subprocess.run(
            [
                sys.executable,
                "-c",
                code,
                json.dumps([list(c) for c in configs]),
                str(dtype).rsplit(".", 1)[-1],
            ],
            env=env,
            check=True,
        )
        written = 0
        for manifest in Path(scratch).rglob("manifest.json"):
            if json.loads(manifest.read_text()).get("tier") != "portable":
                continue
            environment = manifest.parent
            target = Path(out_dir) / BUNDLE_DIR_NAME / environment.relative_to(scratch)
            shutil.copytree(environment, target, dirs_exist_ok=True)
            written += sum(1 for _ in target.rglob("entry.json"))
    return written


@functools.cache
def seed_cudnn_frontend_bundles(device: Optional[int] = None) -> int:
    """Install every bundled entry cuDNN-FE accepts for ``device`` (default: current); returns how many.

    Seeding is best effort: a cache that cannot be written leaves the kernels to compile as usual.
    """
    try:
        from cudnn.frost import compiled_cache
    except ImportError:
        return 0
    if not (
        hasattr(compiled_cache, "read_entry") and hasattr(compiled_cache, "seed_entry")
    ):
        return 0
    from ..jit.core import logger
    from ..jit.env import FLASHINFER_AOT_DIRS
    from ..utils import _configure_cudnn_compiled_cache

    # Seeding writes into the cache directory; it must be the one the handles will use.
    _configure_cudnn_compiled_cache()
    accepted = 0
    for aot_dir in FLASHINFER_AOT_DIRS:
        root = Path(aot_dir) / BUNDLE_DIR_NAME
        if not root.is_dir():
            continue
        for record in root.rglob("entry.json"):
            entry = compiled_cache.read_entry(record.parent)
            if entry is None:
                continue
            try:
                accepted += compiled_cache.seed_entry(*entry, device=device)
            except OSError as e:
                logger.warning("cuDNN-FE bundle seeding stopped: %s", e)
                return accepted
    return accepted
