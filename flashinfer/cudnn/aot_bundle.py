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
# Set in the bundle builder's child process: no installed bundle may stand in for a compile.
_NO_SEED_ENV = "FLASHINFER_CUDNN_BUNDLE_BUILD"

# (num_qo_heads, num_kv_heads, head_dim, page_size) of the paged-prefill configs a bundle covers by default.
DEFAULT_PAGED_PREFILL_CONFIGS: Tuple[Tuple[int, int, int, int], ...] = (
    (32, 8, 128, 16),
    (32, 8, 128, 64),
    (64, 8, 128, 16),
    (64, 8, 128, 64),
    (32, 8, 64, 16),
    (32, 8, 64, 64),
    (64, 8, 64, 16),
    (64, 8, 64, 64),
)

# (num_qo_heads, num_kv_heads, head_dim) of the ragged-prefill configs a bundle covers by default.
DEFAULT_RAGGED_PREFILL_CONFIGS: Tuple[Tuple[int, int, int], ...] = (
    (32, 8, 128),
    (64, 8, 128),
    (64, 8, 64),
)

DEFAULT_DTYPES: Tuple[torch.dtype, ...] = (torch.bfloat16, torch.float16)

# (num_qo_heads, num_kv_heads, head_dim, page_size) of the batch-invariant configs a bundle covers by default.
DEFAULT_BATCH_INVARIANT_CONFIGS: Tuple[Tuple[int, int, int, int], ...] = (
    (32, 8, 128, 16),
    (32, 8, 64, 16),
)


def build_cudnn_frontend_bundle(
    out_dir,
    configs: Iterable[Tuple[int, int, int, int]] = DEFAULT_PAGED_PREFILL_CONFIGS,
    dtypes: Iterable[torch.dtype] = DEFAULT_DTYPES,
    ragged_configs: Iterable[Tuple[int, int, int]] = DEFAULT_RAGGED_PREFILL_CONFIGS,
    batch_invariant_configs: Iterable[
        Tuple[int, int, int, int]
    ] = DEFAULT_BATCH_INVARIANT_CONFIGS,
) -> int:
    """Compile every paged-prefill kernel of ``configs`` and every ragged-prefill kernel of
    ``ragged_configs``, in each of ``dtypes``, both for what ``backend="auto"`` routes to cuDNN
    and for ``backend="cudnn"``, plus the ``batch_invariant=True`` kernels of
    ``batch_invariant_configs``, and copy the portable entries to ``out_dir``.

    Runs on a GPU of the target architecture. The compiles run in a fresh child
    process: graphs this process already built would otherwise be served from
    its in-process caches and compile nothing. Returns the number of entries written.
    """
    code = (
        "import json, sys, torch\n"
        "from flashinfer.cudnn.warmup import precompile_cudnn_batch_invariant, precompile_cudnn_paged_prefill, precompile_cudnn_ragged_prefill\n"
        "paged, ragged, dtypes, bi = json.loads(sys.argv[1])\n"
        "for backend in ('auto', 'cudnn'):\n"
        "    for name in dtypes:\n"
        "        for config in paged:\n"
        "            precompile_cudnn_paged_prefill(*config, dtype=getattr(torch, name), backend=backend)\n"
        "        for config in ragged:\n"
        "            precompile_cudnn_ragged_prefill(*config, dtype=getattr(torch, name), backend=backend)\n"
        "for name in dtypes:\n"
        "    for config in bi:\n"
        "        precompile_cudnn_batch_invariant(*config, dtype=getattr(torch, name))\n"
    )
    plan = [
        [list(c) for c in configs],
        [list(c) for c in ragged_configs],
        [str(d).rsplit(".", 1)[-1] for d in dtypes],
        [list(c) for c in batch_invariant_configs],
    ]
    with tempfile.TemporaryDirectory() as scratch:
        # An installed bundle would serve kernels in place, so they would never reach the scratch cache.
        env = dict(
            os.environ, CUDNN_FRONTEND_COMPILED_CACHE=scratch, **{_NO_SEED_ENV: "1"}
        )
        subprocess.run(
            [sys.executable, "-c", code, json.dumps(plan)],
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
    """Make the bundled entries reachable by cuDNN-FE's compiled cache for ``device`` (default: current).

    A cuDNN-FE that reads lookup roots loads them in place, and this returns the number of bundle
    directories registered. An older one gets every entry it accepts copied into its cache, and this
    returns how many were installed. Seeding is best effort: a cache that cannot be written leaves the
    kernels to compile as usual.
    """
    if os.environ.get(_NO_SEED_ENV) == "1":
        return 0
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
    roots = []
    for d in FLASHINFER_AOT_DIRS:
        root = Path(d) / BUNDLE_DIR_NAME
        try:
            if root.is_dir():
                roots.append(root)
        except OSError as e:  # an unreadable parent: skip the root, compile as usual
            logger.warning("cuDNN-FE bundle root %s skipped: %s", root, e)
    if hasattr(compiled_cache, "add_lookup_root"):
        registered = 0
        for root in roots:
            try:
                compiled_cache.add_lookup_root(root)
                registered += 1
            except OSError as e:
                logger.warning("cuDNN-FE bundle root %s skipped: %s", root, e)
        return registered
    accepted = 0
    for root in roots:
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


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Build the default cuDNN-FE bundle for this GPU's architecture."
    )
    parser.add_argument("out_dir", help="directory that receives cudnn_frontend/")
    print(build_cudnn_frontend_bundle(parser.parse_args().out_dir), "entries")
