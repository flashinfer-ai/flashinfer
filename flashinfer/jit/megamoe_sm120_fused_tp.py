# Copyright (c) 2026 by FlashInfer team.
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

"""JIT module generators for SM120 Fused-TP MoE kernels."""

from __future__ import annotations

from pathlib import Path

from . import env as jit_env
from .core import JitSpec, gen_jit_spec, sm120a_nvcc_flags, write_if_different


def _resolve_root(installed: Path, checkout_rel: str) -> Path:
    if installed.exists():
        return installed
    checkout = Path(__file__).resolve().parents[2] / checkout_rel
    if checkout.exists():
        return checkout
    raise FileNotFoundError(
        f"FlashInfer path not found (checked {installed}, {checkout})"
    )


def _gen_tp_module(
    uri_base: str,
    source_name: str,
    *,
    use_fast_math: bool = True,
    with_nccl: bool = False,
    min_blocks_macro: str | None = None,
    min_blocks: int = 2,
) -> JitSpec:
    csrc_root = _resolve_root(jit_env.FLASHINFER_CSRC_DIR, "csrc")
    include_root = _resolve_root(jit_env.FLASHINFER_INCLUDE_DIR, "include")
    csrc = csrc_root / "megamoe" / "sm120_fused_tp"

    uri = uri_base
    if min_blocks != 2:
        uri += f"_mb{int(min_blocks)}"
    if use_fast_math:
        uri += "_fm"
    directory = jit_env.FLASHINFER_GEN_SRC_DIR / uri
    directory.mkdir(parents=True, exist_ok=True)
    dst = directory / source_name
    write_if_different(dst, (csrc / source_name).read_text(encoding="utf-8"))

    extra_cuda_cflags = [
        "-std=c++17",
        "-O3",
        "--expt-relaxed-constexpr",
        "--expt-extended-lambda",
        "-D_CCCL_ATOMIC_UNSAFE_AUTOMATIC_STORAGE",
        *sm120a_nvcc_flags,
    ]
    if min_blocks_macro is not None:
        extra_cuda_cflags.append(f"-D{min_blocks_macro}={int(min_blocks)}")
    extra_include_paths: list[Path] = [include_root, csrc, csrc_root]
    extra_ldflags: list[str] = ["-lcuda"]
    if with_nccl:
        from .megamoe import _sm120_nccl

        nccl_include, nccl_library = _sm120_nccl()
        extra_include_paths.append(nccl_include)
        extra_ldflags.extend(
            [str(nccl_library), f"-Wl,-rpath,{nccl_library.parent}"]
        )

    return gen_jit_spec(
        uri,
        [dst],
        extra_cflags=["-O3", "-std=c++17"],
        extra_cuda_cflags=extra_cuda_cflags,
        extra_ldflags=extra_ldflags,
        extra_include_paths=extra_include_paths,
        use_fast_math=use_fast_math,
    )


def gen_megamoe_sm120_fused_tp_lsa_module(
    use_fast_math: bool = True, min_blocks: int = 2
) -> JitSpec:
    """SM120 Fused-TP LSA (4-GPU LSA & 8-GPU direct BAR1 P2P, W4A4 + W4A8 + BF16)."""
    return _gen_tp_module(
        "megamoe_sm120_fused_tp_lsa",
        "tp_moe_lsa_ext.cu",
        use_fast_math=use_fast_math,
        with_nccl=False,
        min_blocks_macro="TPMOE_V4_MIN_BLOCKS",
        min_blocks=min_blocks,
    )


def gen_megamoe_sm120_fused_tp_w4a8_lsa_module(
    use_fast_math: bool = True, min_blocks: int = 2
) -> JitSpec:
    """SM120 Fused-TP W4A8 LSA fast-path (fused BF16->MXFP8, route-first, selfsmem)."""
    return _gen_tp_module(
        "megamoe_sm120_fused_tp_w4a8_lsa",
        "tp_moe_w4a8_lsa_ext.cu",
        use_fast_math=use_fast_math,
        with_nccl=False,
        min_blocks_macro="TPMOE_MIN_BLOCKS",
        min_blocks=min_blocks,
    )


def gen_megamoe_sm120_fused_tp_hier_8g_module(
    use_fast_math: bool = True, min_blocks: int = 2
) -> JitSpec:
    """SM120 Fused-TP 8-GPU hierarchical 4+4 LSA + GDAKI GIN (with kMaxSmallP2P=16 BAR1 fast-path)."""
    return _gen_tp_module(
        "megamoe_sm120_fused_tp_hier_8g",
        "tp_moe_hier_8g_ext.cu",
        use_fast_math=use_fast_math,
        with_nccl=True,
        min_blocks_macro="TPMOE_V4_8G_MIN_BLOCKS",
        min_blocks=min_blocks,
    )
