"""
Copyright (c) 2026 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

from pathlib import Path

from . import env as jit_env
from .core import JitSpec, gen_jit_spec


_DEFAULT_PACKAGE_CSRC_DIR = Path(__file__).resolve().parents[1] / "data" / "csrc"


def _q_token_kv_block_sparse_source_paths() -> tuple[list[Path], list[str | Path]]:
    """Resolve QToken-KvBlock-Sparse-Attention sources from FLASHINFER_CSRC_DIR.

    Falls back to the importing checkout only when ``FLASHINFER_CSRC_DIR`` is
    still the default runtime package-data path (editable checkout without
    ``flashinfer/data``). Explicit overrides such as ``aot.generate_jit_specs``
    never silently pull files from the importing checkout.
    """

    csrc_dir = Path(jit_env.FLASHINFER_CSRC_DIR)
    csrc_sources = [
        csrc_dir / "prims_ts_q_token_kv_block_sparse_metadata.cu",
        csrc_dir / "prims_ts_q_token_kv_block_sparse_metadata_jit_binding.cu",
    ]
    if all(path.is_file() for path in csrc_sources):
        return csrc_sources, []
    if csrc_dir.resolve() == _DEFAULT_PACKAGE_CSRC_DIR.resolve():
        checkout = Path(__file__).resolve().parents[2]
        checkout_sources = [
            checkout / "csrc" / "prims_ts_q_token_kv_block_sparse_metadata.cu",
            checkout
            / "csrc"
            / "prims_ts_q_token_kv_block_sparse_metadata_jit_binding.cu",
        ]
        checkout_include = checkout / "include"
        if (
            all(path.is_file() for path in checkout_sources)
            and checkout_include.is_dir()
        ):
            return checkout_sources, [checkout_include]
    return csrc_sources, []


def gen_prims_ts_q_token_kv_block_sparse_metadata_module() -> JitSpec:
    """Build the JIT spec for direct Q1 and grouped sort-union metadata."""

    sources, include_paths = _q_token_kv_block_sparse_source_paths()
    return gen_jit_spec(
        "prims_ts_q_token_kv_block_sparse_metadata_head_aware",
        sources,
        extra_include_paths=include_paths,
    )
