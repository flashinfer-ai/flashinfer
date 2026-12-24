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

"""JIT module generation for the SM120 unified Fused-EP MegaMoE backend."""

from __future__ import annotations

from pathlib import Path

from . import env as jit_env
from .core import JitSpec, gen_jit_spec, sm120a_nvcc_flags, write_if_different

_SOURCE_FILES = (
    "binding_unified.cu",
    "tma128_inst.cu",
    "tma160_inst.cu",
    "tma256_inst.cu",
    "large256_inst.cu",
)


def _resolve_root(installed: Path, checkout_rel: str) -> Path:
    if installed.exists():
        return installed
    checkout = Path(__file__).resolve().parents[2] / checkout_rel
    if checkout.exists():
        return checkout
    raise FileNotFoundError(
        f"FlashInfer path not found (checked {installed}, {checkout})"
    )


def gen_megamoe_sm120_fused_ep_module(
    use_fast_math: bool = True,
    enable_fp8_hw_unpack: bool = False,
) -> JitSpec:
    """Build the TVM-FFI JIT module for SM120 unified Fused-EP (W4A4 + W4A8).

    Compiles ``binding_unified.cu`` and the four split tile instantiation units
    (``tma128_inst.cu``, ``tma160_inst.cu``, ``tma256_inst.cu``,
    ``large256_inst.cu``) in parallel via ninja against NCCL Device API
    (LSA + GDAKI GIN).
    """
    csrc_root = _resolve_root(jit_env.FLASHINFER_CSRC_DIR, "csrc")
    include_root = _resolve_root(jit_env.FLASHINFER_INCLUDE_DIR, "include")
    csrc = csrc_root / "megamoe" / "sm120_fused_ep"
    from .megamoe import _sm120_nccl

    nccl_include, nccl_library = _sm120_nccl()

    uri = "megamoe_sm120_fused_ep"
    if enable_fp8_hw_unpack:
        uri += "_hwunpack"
    if use_fast_math:
        uri += "_fm"

    directory = jit_env.FLASHINFER_GEN_SRC_DIR / uri
    directory.mkdir(parents=True, exist_ok=True)
    sources: list[Path] = []
    for filename in _SOURCE_FILES:
        dst = directory / filename
        write_if_different(dst, (csrc / filename).read_text(encoding="utf-8"))
        sources.append(dst)

    extra_cuda_cflags = [
        "-std=c++17",
        "-O3",
        "--expt-relaxed-constexpr",
        "--expt-extended-lambda",
        "-D_CCCL_ATOMIC_UNSAFE_AUTOMATIC_STORAGE",
        "-DFUSED_EP_ENABLE_FP8_HW_UNPACK=" + ("1" if enable_fp8_hw_unpack else "0"),
        *sm120a_nvcc_flags,
    ]
    extra_ldflags = [
        "-lcuda",
        str(nccl_library),
        f"-Wl,-rpath,{nccl_library.parent}",
    ]
    extra_include_paths = [
        include_root,
        csrc,
        csrc_root,
        nccl_include,
    ]

    return gen_jit_spec(
        uri,
        sources,
        extra_cflags=["-O3", "-std=c++17"],
        extra_cuda_cflags=extra_cuda_cflags,
        extra_ldflags=extra_ldflags,
        extra_include_paths=extra_include_paths,
        use_fast_math=use_fast_math,
    )
