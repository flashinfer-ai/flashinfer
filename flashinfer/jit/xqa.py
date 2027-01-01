"""
Copyright (c) 2025 by FlashInfer team.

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

import functools

from . import env as jit_env
import torch
from .utils import filename_safe_dtype_map
from ..compilation_context import CompilationContext
from .core import (
    JitSpec,
    gen_jit_spec,
)
from .cpp_ext import is_windows

xqa_nvcc_flags = [
    "-DNDEBUG=1",
    "-DBEAM_WIDTH=1",
    "-DUSE_INPUT_KV=0",
    "-DUSE_CUSTOM_BARRIER=1",
]


def swap_ab_eligible(q_seq_len: int, head_group_ratio: int) -> bool:
    """True when the shape fits the SM90 kernel's SPEC_Q_SEQ_LEN (SWAP_AB)
    specialization."""
    return q_seq_len * head_group_ratio <= 32


@functools.cache
def _has_sm90_target() -> bool:
    return any(major == 9 for major, _ in CompilationContext().TARGET_CUDA_ARCHS)


@functools.cache
def _only_sm90_target() -> bool:
    archs = CompilationContext().TARGET_CUDA_ARCHS
    return bool(archs) and all(major == 9 for major, _ in archs)


def sm90_m16_spec_dec_eligible(
    input_dtype: torch.dtype,
    kv_cache_dtype: torch.dtype,
    head_dim: int,
    head_group_ratio: int,
    q_seq_len: int,
) -> bool:
    """True when SM90 speculative decoding should use M_TILESIZE=16 with
    single-buffered K (nbKBuffers=1) to fit 2 CTAs/SM within 227 KB SMEM."""
    rows = q_seq_len * head_group_ratio
    return (
        _only_sm90_target()
        and q_seq_len > 1
        and head_group_ratio > 0
        and 0 < rows <= 80
        and (rows - 1) % 32 < 16
        and input_dtype in (torch.float16, torch.bfloat16)
        and kv_cache_dtype == input_dtype
        and head_dim == 128
    )


def ragged_q_changes_build(q_seq_len: int, head_group_ratio: int) -> bool:
    """True when ragged Q changes the build: it suppresses SPEC_Q_SEQ_LEN
    (SWAP_AB), which only the SM90 kernel uses."""
    return swap_ab_eligible(q_seq_len, head_group_ratio) and _has_sm90_target()


def gen_xqa_module(
    input_dtype: torch.dtype,
    kv_cache_dtype: torch.dtype,
    page_size: int,
    head_dim: int,
    head_group_ratio: int,
    use_sliding_window: bool,
    output_dtype: torch.dtype,
    q_seq_len: int = 1,
    use_ragged_q: bool = False,
) -> JitSpec:
    if input_dtype == torch.float16:
        flag_input_dtype = ["-DINPUT_FP16=1", "-DDTYPE=__half"]
    elif input_dtype == torch.bfloat16:
        flag_input_dtype = ["-DINPUT_FP16=0", "-DDTYPE=__nv_bfloat16"]
    else:
        raise ValueError(
            f"Invalid dtype: {input_dtype} for XQA, only float16 and bfloat16 input are supported"
        )

    if kv_cache_dtype == torch.float8_e4m3fn:
        flag_kv_cache_dtype = ["-DCACHE_ELEM_ENUM=2"]
    elif kv_cache_dtype == torch.int8:
        flag_kv_cache_dtype = ["-DCACHE_ELEM_ENUM=1"]
    elif kv_cache_dtype == torch.uint8:
        flag_kv_cache_dtype = ["-DCACHE_ELEM_ENUM=3"]
    elif kv_cache_dtype == input_dtype:
        flag_kv_cache_dtype = ["-DCACHE_ELEM_ENUM=0"]
    else:
        raise ValueError(
            f"Unsupported kv_cache_dtype {kv_cache_dtype} for input_dtype {input_dtype}; "
            "16-bit KV cache dtype must match input_dtype, or use float8_e4m3fn/int8/uint8"
        )

    if page_size not in [16, 32, 64, 128]:
        raise ValueError(
            f"Invalid page_size: {page_size}, only 16, 32, 64, 128 are supported"
        )
    flag_tokens_per_page = [f"-DTOKENS_PER_PAGE={page_size}"]

    if head_dim % 16 != 0 or head_dim > 512 or head_dim < 16:
        raise ValueError(
            f"Invalid head_dim: {head_dim}, must be divisible by 16 and in range [16, 512]"
        )
    if head_dim > 256:
        # headElems > 256 uses per-warp head-dim splits in mha.cu (see nbHeadSplits);
        # the specialized SPEC_DEC/SM90-GMMA paths do not support it, and the
        # persistent-Q smem budget requires head_group_ratio <= 16.
        if q_seq_len > 1:
            raise ValueError(
                f"head_dim {head_dim} > 256 does not support speculative decoding (q_seq_len > 1)"
            )
        if head_group_ratio > 16:
            raise ValueError(
                f"head_dim {head_dim} > 256 requires head_group_ratio <= 16, got {head_group_ratio}"
            )
    flag_head_dim = [f"-DHEAD_ELEMS={head_dim}"]

    flag_head_group_ratio = [f"-DHEAD_GRP_SIZE={head_group_ratio}"]

    if use_sliding_window:
        flag_sliding_window = ["-DSLIDING_WINDOW=1"]
    else:
        flag_sliding_window = ["-DSLIDING_WINDOW=0"]

    if output_dtype == torch.float8_e4m3fn:
        flag_low_prec_output = ["-DLOW_PREC_OUTPUT=1"]
    else:
        flag_low_prec_output = ["-DLOW_PREC_OUTPUT=0"]

    if q_seq_len > 1:
        use_spec_dec = True
        # The SPEC_Q_SEQ_LEN (SWAP_AB) specialization requires a uniform q
        # length across the batch, so it must be skipped for ragged Q.
        ragged_changes_flags = use_ragged_q and ragged_q_changes_build(
            q_seq_len, head_group_ratio
        )
        if swap_ab_eligible(q_seq_len, head_group_ratio) and not ragged_changes_flags:
            flag_spec_dec = ["-DSPEC_DEC=1", f"-DSPEC_Q_SEQ_LEN={q_seq_len}"]
        else:
            flag_spec_dec = ["-DSPEC_DEC=1"]
        # The xqa() mask API indexes draft tokens by row position (linear
        # chains only); non-tree mode enables per-row sliding-window masking.
        flag_spec_dec.append("-DIS_SPEC_DEC_TREE=0")
        use_sm90_m16 = sm90_m16_spec_dec_eligible(
            input_dtype,
            kv_cache_dtype,
            head_dim,
            head_group_ratio,
            q_seq_len,
        )
        if use_sm90_m16:
            flag_spec_dec.append("-DM_TILESIZE=16")
    else:
        if use_ragged_q:
            raise ValueError("use_ragged_q requires q_seq_len > 1 (speculative decode)")
        flag_spec_dec = ["-DSPEC_DEC=0"]
        use_spec_dec = False
        ragged_changes_flags = False
        use_sm90_m16 = False

    compilation_context = CompilationContext()
    nvcc_flags = compilation_context.get_nvcc_flags_list(
        supported_major_versions=[9, 10, 12], map_sm107_to_100f=True
    )
    sm_nvcc_flags = nvcc_flags

    flag_mla_wrapper = ["-DMLA_WRAPPER=0"]

    sources = [
        jit_env.FLASHINFER_CSRC_DIR / "xqa/mha.cu",
        jit_env.FLASHINFER_CSRC_DIR / "xqa/xqa_wrapper.cu",
        jit_env.FLASHINFER_CSRC_DIR / "flashinfer_xqa_binding.cu",
    ]

    if _has_sm90_target() and head_dim <= 256:
        # The SM90 GMMA kernel does not support head_dim > 256.
        sources.append(jit_env.FLASHINFER_CSRC_DIR / "xqa/mha_sm90.cu")
        sources.append(jit_env.FLASHINFER_CSRC_DIR / "xqa/tensorMap.cpp")
        flag_sm90_mha = ["-DUSE_SM90_MHA=1"]
    else:
        flag_sm90_mha = ["-DUSE_SM90_MHA=0"]

    m16_suffix = "_m16" if use_sm90_m16 else ""
    # Suffix the URI only when ragged Q actually changes the compile flags
    # (i.e. it suppressed the SPEC_Q_SEQ_LEN specialization above).
    ragged_suffix = "_ragged_q" if ragged_changes_flags else ""
    return gen_jit_spec(
        f"xqa_input_{filename_safe_dtype_map[input_dtype]}_kv_cache_{filename_safe_dtype_map[kv_cache_dtype]}_output_{filename_safe_dtype_map[output_dtype]}_page_size_{page_size}_head_dim_{head_dim}_head_group_ratio_{head_group_ratio}_use_sliding_window_{use_sliding_window}_use_spec_dec_{use_spec_dec}_spec_q_seq_len_{q_seq_len}{m16_suffix}{ragged_suffix}",
        sources,
        extra_cuda_cflags=xqa_nvcc_flags
        + sm_nvcc_flags
        + flag_tokens_per_page
        + flag_head_dim
        + flag_input_dtype
        + flag_kv_cache_dtype
        + flag_head_group_ratio
        + flag_sliding_window
        + flag_low_prec_output
        + flag_spec_dec
        + flag_mla_wrapper
        + flag_sm90_mha,
        extra_ldflags=["-lcuda"],  # Add CUDA Driver API library
    )


def get_xqa_mla_uri(
    input_dtype: torch.dtype,
    kv_cache_dtype: torch.dtype,
    page_size: int,
    head_dim: int,
    head_group_ratio: int,
    use_sliding_window: bool,
) -> str:
    # Windows limits a path to 260 characters and the JIT cache repeats the module
    # name inside its directory, so the module name is shortened there.
    # Linux keeps the original name, so existing caches and AOT modules are unchanged.
    if not is_windows:
        return f"xqa_mla_input_{filename_safe_dtype_map[input_dtype]}_kv_cache_{filename_safe_dtype_map[kv_cache_dtype]}_page_size_{page_size}_head_dim_{head_dim}_head_group_ratio_{head_group_ratio}_use_sliding_window_{use_sliding_window}"
    return f"xm{filename_safe_dtype_map[input_dtype]}k{filename_safe_dtype_map[kv_cache_dtype]}p{page_size}h{head_dim}g{head_group_ratio}w{use_sliding_window}"


def gen_xqa_module_mla(
    input_dtype: torch.dtype,
    kv_cache_dtype: torch.dtype,
    page_size: int,
    head_dim: int,
    head_group_ratio: int,
    use_sliding_window: bool = False,
) -> JitSpec:
    assert head_group_ratio == 128, "Only head group ratio 128 is supported for xqa MLA"
    assert head_dim == 576, "Only head dim 576 is supported for xqa_module_mla"
    assert input_dtype in (torch.float8_e4m3fn, torch.bfloat16), (
        f"Only fp8 and bf16 input are supported for xqa_module_mla, got {input_dtype}"
    )
    assert kv_cache_dtype in (torch.float8_e4m3fn, torch.bfloat16), (
        f"Only fp8 and bf16 kv cache are supported for xqa_module_mla, got {kv_cache_dtype}"
    )
    assert input_dtype == kv_cache_dtype, (
        f"input_dtype ({input_dtype}) and kv_cache_dtype ({kv_cache_dtype}) must match for xqa MLA"
    )
    assert not use_sliding_window, "Sliding window is not supported for xqa_module_mla"

    if input_dtype == torch.float8_e4m3fn:
        flag_kv_cache_dtype = ["-DCACHE_ELEM_ENUM=2"]
    else:
        flag_kv_cache_dtype = ["-DCACHE_ELEM_ENUM=0", "-DMLA_BF16=1"]

    if page_size not in [16, 32, 64, 128]:
        raise ValueError(
            f"Invalid page_size: {page_size}, only 16, 32, 64, 128 are supported"
        )
    flag_tokens_per_page = [f"-DTOKENS_PER_PAGE={page_size}"]

    flag_head_dim = [f"-DHEAD_ELEMS={head_dim}"]

    flag_head_group_ratio = [f"-DHEAD_GRP_SIZE={head_group_ratio}"]

    flag_sliding_window = ["-DSLIDING_WINDOW=0"]

    compilation_context = CompilationContext()
    nvcc_flags = compilation_context.get_nvcc_flags_list(supported_major_versions=[12])
    sm_nvcc_flags = nvcc_flags

    flag_mla_wrapper = ["-DMLA_WRAPPER=1"]

    uri = get_xqa_mla_uri(
        input_dtype,
        kv_cache_dtype,
        page_size,
        head_dim,
        head_group_ratio,
        use_sliding_window,
    )

    return gen_jit_spec(
        uri,
        [
            jit_env.FLASHINFER_CSRC_DIR / "xqa/mla_sm120.cu",
            jit_env.FLASHINFER_CSRC_DIR / "xqa/tensorMap.cpp",
            jit_env.FLASHINFER_CSRC_DIR / "xqa/xqa_wrapper.cu",
            jit_env.FLASHINFER_CSRC_DIR / "flashinfer_xqa_binding.cu",
        ],
        extra_cuda_cflags=xqa_nvcc_flags
        + sm_nvcc_flags
        + flag_tokens_per_page
        + flag_head_dim
        + flag_kv_cache_dtype
        + flag_head_group_ratio
        + flag_sliding_window
        + flag_mla_wrapper,
        extra_ldflags=["-lcuda"],  # Add CUDA Driver API library
    )
