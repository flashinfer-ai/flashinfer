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

import os
import platform
import shlex
import shutil
from pathlib import Path
from typing import List, Optional, Union

from . import env as jit_env
from ..artifacts import ArtifactPath, CheckSumHash
from .core import (
    JitSpec,
    common_nvcc_flags,
    gen_jit_spec,
    current_compilation_context,
    sm90a_nvcc_flags,
    sm89_nvcc_flags,
)
from .cpp_ext import (
    get_cuda_path,
    host_compiler_is_gcc,
    is_cuda_version_at_least,
    is_windows,
)
from .cubin_loader import (
    get_artifact,
    get_meta_hash,
    ensure_symlink,
    verify_symlinked_headers,
)
from .gemm.cutlass.generate_kernels import generate_gemm_operations
from .trtllm_gen_metainfo import (
    BLACKWELL_CUBIN_ARCHS,
    RUBIN_CUBIN_ARCHS,
    write_filtered_metainfo,
)
from .windows_header_overlay import get_windows_header_overlay


def _should_enable_sm90_moe_prebuilt_d_descriptor() -> bool:
    """Return whether to use the H20-specific prebuilt-D JIT variant."""
    if os.environ.get("FLASHINFER_DISABLE_JIT"):
        return False

    try:
        import torch

        properties = torch.cuda.get_device_properties(torch.cuda.current_device())
        # H20 and H20-3e expose 78 SMs, unlike H100 and H200.
        return properties.multi_processor_count == 78
    except Exception:  # noqa: BLE001 - an unknown device must use the generic path
        return False


_SM90_MOE_GENERIC_MODULE = "fused_moe_90"
_SM90_MOE_H100_PREBUILT_D_MODULE = "fused_moe_90_h100_prebuilt_d"


def _should_enable_sm90_moe_h100_prebuilt_d_descriptor() -> bool:
    """Return whether to use the H100-specific prebuilt-D JIT variant.

    Only the measured H100 SXM 80GB (HBM3, 132 SMs) qualifies; other H100
    variants keep the generic module. Prefer the H100 AOT artifact when it is
    installed. An installed generic AOT module stays selected even when the
    JIT toolchain is present. JIT this variant only when neither artifact is
    installed and the required JIT commands can be found.
    """
    if os.environ.get("FLASHINFER_DISABLE_JIT"):
        return False

    try:
        import torch

        properties = torch.cuda.get_device_properties(torch.cuda.current_device())
        if not (
            properties.major == 9
            and properties.name == "NVIDIA H100 80GB HBM3"
            and properties.multi_processor_count == 132
        ):
            return False
        if jit_env.get_aot_artifacts(_SM90_MOE_H100_PREBUILT_D_MODULE):
            return True
        # jit-cache ships the generic module. Do not JIT the H100 variant on
        # top of an installed generic artifact.
        if jit_env.get_aot_artifacts(_SM90_MOE_GENERIC_MODULE):
            return False
        # Ninja uses CXX (or c++) for the host sources and link step.
        cxx = shlex.split(os.environ.get("CXX", "c++"))
        if not cxx or shutil.which(cxx[0]) is None:
            return False
        # Ninja also needs the CUDA toolkit root for headers and libraries,
        # even when the compiler executable is overridden separately.
        cuda_path = get_cuda_path()
        nvcc = os.environ.get("FLASHINFER_NVCC") or str(Path(cuda_path) / "bin/nvcc")
        return shutil.which(nvcc) is not None and shutil.which("ninja") is not None
    except Exception:  # noqa: BLE001 - an unknown device must use the generic path
        return False


BMM_EXPORT_HEADERS = [
    "BatchedGemmEnums.h",
    "BatchedGemmInterface.h",
    "BatchedGemmOptions.h",
    "Enums.h",
    "GemmGatedActOptions.h",
    "GemmOptions.h",
    "KernelParams.h",
    "KernelParamsDecl.h",
    "KernelTraits.h",
    "TmaDescriptor.h",
    "trtllm/gen/CommonUtils.h",
    "trtllm/gen/CudaArchDecl.h",
    "trtllm/gen/CudaKernelLauncher.h",
    "trtllm/gen/DtypeDecl.h",
    "trtllm/gen/MmaDecl.h",
    "trtllm/gen/SfLayoutDecl.h",
    "trtllm/gen/SparsityDecl.h",
]


def _alphamoe_nvfp4_sm100_nvcc_flags() -> List[str]:
    """Return flags for exactly the AlphaMoE-supported Blackwell targets.

    Filtering only by CUDA major version is not sufficient here: major 10
    also contains targets such as SM107 whose instruction and cubin contracts
    differ from the frozen SM100/SM103 Loom schedule.
    """

    supported_archs = {(10, "0a"), (10, "3a")}
    target_archs = sorted(
        current_compilation_context.TARGET_CUDA_ARCHS.intersection(supported_archs)
    )
    if not target_archs:
        raise RuntimeError(
            "alphamoe_nvfp4_sm100 requires an exact SM100a or SM103a compilation target"
        )
    return [
        *(
            f"-gencode=arch=compute_{major}{minor},code=sm_{major}{minor}"
            for major, minor in target_archs
        ),
        "--use_fast_math",
        *common_nvcc_flags,
    ]


def gen_cutlass_fused_moe_sm120_module(use_fast_build: bool = False) -> JitSpec:
    nvcc_flags = [
        "-DCOMPILE_BLACKWELL_TMA_GEMMS",
        "-DCOMPILE_BLACKWELL_SM120_TMA_GROUPED_GEMMS",
        "-DENABLE_BF16",
        "-DENABLE_FP8",
        "-DENABLE_FP4",
        "-DUSING_OSS_CUTLASS_MOE_GEMM",
        "-DCUTLASS_ENABLE_GDC_FOR_SM100=1",
    ]

    nvcc_flags += current_compilation_context.get_nvcc_flags_list(
        supported_major_versions=[12]
    )

    return gen_cutlass_fused_moe_module(nvcc_flags, "120", use_fast_build)


def gen_cutlass_fused_moe_sm103_module(use_fast_build: bool = False) -> JitSpec:
    nvcc_flags = [
        "-DCOMPILE_BLACKWELL_TMA_GEMMS",
        "-DCOMPILE_BLACKWELL_TMA_GROUPED_GEMMS",
        "-DENABLE_BF16",
        "-DENABLE_FP8",
        "-DENABLE_FP4",
        "-DUSING_OSS_CUTLASS_MOE_GEMM",
        "-DCOMPILE_BLACKWELL_SM103_TMA_GROUPED_GEMMS",
        "-DCUTLASS_ENABLE_GDC_FOR_SM100=1",
    ]

    nvcc_flags += current_compilation_context.get_nvcc_flags_list(
        supported_major_versions=[10], map_sm107_to_100f=True
    )

    return gen_cutlass_fused_moe_module(nvcc_flags, "103", use_fast_build)


def gen_cutlass_fused_moe_sm100_module(use_fast_build: bool = False) -> JitSpec:
    nvcc_flags = [
        "-DCOMPILE_BLACKWELL_TMA_GEMMS",
        "-DCOMPILE_BLACKWELL_TMA_GROUPED_GEMMS",
        "-DENABLE_BF16",
        "-DENABLE_FP8",
        "-DENABLE_FP4",
        "-DUSING_OSS_CUTLASS_MOE_GEMM",
        "-DCUTLASS_ENABLE_GDC_FOR_SM100=1",
    ]

    nvcc_flags += current_compilation_context.get_nvcc_flags_list(
        supported_major_versions=[10, 11], map_sm107_to_100f=True
    )

    return gen_cutlass_fused_moe_module(nvcc_flags, "100", use_fast_build)


def gen_cutlass_fused_moe_sm90_module(
    use_fast_build: bool = False,
    *,
    enable_prebuilt_d: bool = True,
    use_prebuilt_d_descriptor: Optional[bool] = None,
) -> JitSpec:
    """Generate the SM90 cutlass fused MoE JitSpec.

    When ``use_prebuilt_d_descriptor`` is set, it selects the H20 prebuilt-D
    variant (``True``) or the generic module (``False``) without probing the
    build host's GPU (for AOT builds).

    Otherwise, with ``enable_prebuilt_d`` (the default), an H20 (which takes
    precedence) or a measured H100 SXM selects its prebuilt-D module variant.
    An H100 with only the generic AOT module installed keeps that module.
    Every other device or ``enable_prebuilt_d=False`` gets the generic module.

    Raises:
        ValueError: If ``use_prebuilt_d_descriptor=True`` conflicts with
            ``enable_prebuilt_d=False``.
    """
    if use_prebuilt_d_descriptor and not enable_prebuilt_d:
        raise ValueError(
            "use_prebuilt_d_descriptor=True conflicts with enable_prebuilt_d=False"
        )
    nvcc_flags = sm90a_nvcc_flags + [
        "-DCOMPILE_HOPPER_TMA_GEMMS",
        "-DCOMPILE_HOPPER_TMA_GROUPED_GEMMS",
        "-DENABLE_BF16",
        "-DENABLE_FP8",
        "-DENABLE_FP8_BLOCK_SCALE" if is_cuda_version_at_least("12.8") else "",
        "-DENABLE_FP4",
        "-DUSING_OSS_CUTLASS_MOE_GEMM",
        "-DCUTLASS_ENABLE_GDC_FOR_SM90=1",
        "-DCUTLASS_MIXED_GEMM_FP4_FP8_PREPROCESSED_SIGNS=1",
    ]
    module_name = None
    if use_prebuilt_d_descriptor is not None:
        if use_prebuilt_d_descriptor:
            nvcc_flags.append("-DFLASHINFER_SM90_MOE_PREBUILT_D_DESCRIPTOR=1")
            module_name = "fused_moe_90_h20_prebuilt_d"
    elif enable_prebuilt_d:
        if _should_enable_sm90_moe_prebuilt_d_descriptor():
            nvcc_flags.append("-DFLASHINFER_SM90_MOE_PREBUILT_D_DESCRIPTOR=1")
            module_name = "fused_moe_90_h20_prebuilt_d"
        elif _should_enable_sm90_moe_h100_prebuilt_d_descriptor():
            nvcc_flags.append("-DFLASHINFER_SM90_MOE_H100_PREBUILT_D_DESCRIPTOR=1")
            module_name = _SM90_MOE_H100_PREBUILT_D_MODULE
    return gen_cutlass_fused_moe_module(
        nvcc_flags, "90", use_fast_build, module_name=module_name
    )


def gen_cutlass_fused_moe_sm89_module(use_fast_build: bool = False) -> JitSpec:
    nvcc_flags = sm89_nvcc_flags + [
        "-DENABLE_BF16",
        "-DENABLE_FP8",
        "-DENABLE_FP8_BLOCK_SCALE" if is_cuda_version_at_least("12.8") else "",
        "-DUSING_OSS_CUTLASS_MOE_GEMM",
    ]
    return gen_cutlass_fused_moe_module(nvcc_flags, "89", use_fast_build)


def gen_w4a16_moe_sm80_module(
    nvfp4_4over6_config=None,
    disable_fp4_quant_fast_math: bool = False,
    act: Optional[int] = None,
    f16: Union[bool, str] = False,
    out: Optional[str] = None,
    wide: bool = False,
) -> JitSpec:
    """SM80 W4A16 MoE kernels (BF16, or FP16 if ``f16``, or NVFP4 activations; ``f16="acc"``:
    FP16 with the dense GEMM's k128 sums in FP16; ``f16="acc_bf16"``: that dense GEMM alone on a
    BF16 ``a``, writing BF16): sm_80 code for SM8x,
    plus sm_87 for SM87. The NVFP4 activation quantizer runs in software
    (FLASHINFER_FP4_SOFTWARE_CVT), with the 4over6 ``nvfp4_4over6_config`` (an
    ``NVFP44Over6Config``) and without fast math if ``disable_fp4_quant_fast_math``
    (FLASHINFER_DISABLE_FP4_QUANT_FAST_MATH), a module each; with ``act`` (an ``ActivationType``)
    the GEMMs' epilogue extensions for that activation. ``out`` ("f16" or "f32"): a BF16 module
    whose GEMM2 (alone: no finalize, no row scales) writes FP16 or FP32. ``wide`` (a BF16
    module): the weights' block scales are BF16 exponents (127 binades per expert, not 30), see
    ``prepare_sm80_mxfp4_weights``."""
    from ..quantization.nvfp4_quantization_utils import nvfp4_4over6_cache_key

    archs = current_compilation_context.TARGET_CUDA_ARCHS
    flags = []
    if any(major == 8 for major, _ in archs):
        flags.append("-gencode=arch=compute_80,code=sm_80")
    if (8, "7") in archs:  # Tegra (Jetson Orin) does not run desktop sm_80 cubins
        flags.append("-gencode=arch=compute_80,code=sm_87")
    if not flags:
        raise RuntimeError("SM80 W4A16 MoE kernels need an SM8x target")
    defines = (
        "ENABLE_BF16 ENABLE_FP8 ENABLE_FP4 FLASHINFER_FP4_SOFTWARE_CVT "
        "FLASHINFER_FP4_SOFTWARE_CVT_FFMA"
    )
    name = "w4a16_moe_sm80"
    if nvfp4_4over6_config is not None:
        defines += (
            f" W4A16_SM80_4OVER6_E4M3_MAX={nvfp4_4over6_config.e4m3_max}"
            f" W4A16_SM80_4OVER6_ERR_MODE={int(nvfp4_4over6_config.err_mode)}"
        )
        defines += (
            " W4A16_SM80_4OVER6_ERR_USE_FAST_MATH="
            f"{int(nvfp4_4over6_config.err_use_fast_math)}"
        )
        name += "_" + nvfp4_4over6_cache_key(nvfp4_4over6_config)
    if disable_fp4_quant_fast_math:
        defines += " W4A16_SM80_DISABLE_FP4_QUANT_FAST_MATH"
        name += "_no_fast_math"
    if act is not None:
        defines += f" W4A16_SM80_ACT={int(act)}"
        name += f"_act{int(act)}"
    if f16:
        defines, name = defines + " W4A16_SM80_F16", name + "_f16"
        # SM86/SM89 mm_fp4 variants (see the docstring)
        if f16 in ("acc", "acc_bf16"):
            defines, name = defines + " W4A16_SM80_F16_ACC", name + "acc"
        if f16 == "acc_bf16":
            defines, name = defines + " W4A16_SM80_IO_BF16", name + "_io_bf16"
    if out is not None:
        if f16 or out not in ("f16", "f32"):
            raise ValueError(f"out={out!r}: 'f16' or 'f32', a BF16 module's")
        defines, name = defines + f" W4A16_SM80_OUT_{out.upper()}", name + f"_out_{out}"
    if wide:
        if f16:
            raise ValueError(
                "wide scales are a BF16 module's: FP16 has 5 exponent bits"
            )
        defines, name = defines + " W4A16_SM80_WIDE_SCALE", name + "_wide"
    nv_internal = jit_env.FLASHINFER_CSRC_DIR / "nv_internal"
    return gen_jit_spec(
        name,
        [jit_env.FLASHINFER_CSRC_DIR / "w4a16_moe_sm80.cu"],
        extra_cuda_cflags=flags + [f"-D{d}" for d in defines.split()],
        extra_include_paths=[nv_internal, nv_internal / "include"],
        use_fast_math=False,
    )


def gen_cutlass_fused_moe_module(
    nvcc_flags: List[str],
    device_arch: str,
    use_fast_build: bool = False,
    module_name: Optional[str] = None,
) -> JitSpec:
    """
    Generate a JitSpec for the cutlass fused moe module.
    """
    # Use FLASHINFER_GEN_SRC_DIR (user's writable cache) instead of FLASHINFER_CSRC_DIR
    # (package directory which may be read-only after installation)
    output_dir = (
        jit_env.FLASHINFER_GEN_SRC_DIR / f"cutlass_instantiations/{device_arch}"
    )

    try:
        # Create output directory if it doesn't exist
        output_dir.mkdir(parents=True, exist_ok=True)

        generate_gemm_operations(
            output_dir,
            f"{device_arch};{device_arch}-real",
        )

    except Exception as e:
        raise RuntimeError(f"Failed to generate Cutlass kernels: {e}") from e

    sources = [
        jit_env.FLASHINFER_CSRC_DIR
        / "nv_internal/tensorrt_llm/kernels/cutlass_kernels/moe_gemm/moe_gemm_tma_warp_specialized_input.cu",
        jit_env.FLASHINFER_CSRC_DIR
        / "nv_internal/tensorrt_llm/kernels/cutlass_kernels/moe_gemm/moe_gemm_kernels_fp8_uint4.cu",
        jit_env.FLASHINFER_CSRC_DIR
        / "nv_internal/tensorrt_llm/kernels/cutlass_kernels/moe_gemm/moe_gemm_kernels_fp8_fp8.cu",
        jit_env.FLASHINFER_CSRC_DIR
        / "nv_internal/tensorrt_llm/kernels/cutlass_kernels/moe_gemm/moe_gemm_kernels_fp8_fp4.cu",
        jit_env.FLASHINFER_CSRC_DIR
        / "nv_internal/tensorrt_llm/kernels/cutlass_kernels/moe_gemm/moe_gemm_kernels_fp4_fp4.cu",
        jit_env.FLASHINFER_CSRC_DIR
        / "nv_internal/tensorrt_llm/kernels/cutlass_kernels/moe_gemm/moe_gemm_kernels_fp32_fp32.cu",
        jit_env.FLASHINFER_CSRC_DIR
        / "nv_internal/tensorrt_llm/kernels/cutlass_kernels/moe_gemm/moe_gemm_kernels_fp16_uint8.cu",
        jit_env.FLASHINFER_CSRC_DIR
        / "nv_internal/tensorrt_llm/kernels/cutlass_kernels/moe_gemm/moe_gemm_kernels_fp16_uint4.cu",
        jit_env.FLASHINFER_CSRC_DIR
        / "nv_internal/tensorrt_llm/kernels/cutlass_kernels/moe_gemm/moe_gemm_kernels_fp16_fp16.cu",
        jit_env.FLASHINFER_CSRC_DIR
        / "nv_internal/tensorrt_llm/kernels/cutlass_kernels/moe_gemm/moe_gemm_kernels_bf16_uint8.cu",
        jit_env.FLASHINFER_CSRC_DIR
        / "nv_internal/tensorrt_llm/kernels/cutlass_kernels/moe_gemm/moe_gemm_kernels_bf16_uint4.cu",
        jit_env.FLASHINFER_CSRC_DIR
        / "nv_internal/tensorrt_llm/kernels/cutlass_kernels/moe_gemm/moe_gemm_kernels_bf16_fp8.cu",
        jit_env.FLASHINFER_CSRC_DIR
        / "nv_internal/tensorrt_llm/kernels/cutlass_kernels/moe_gemm/moe_gemm_kernels_bf16_bf16.cu",
        jit_env.FLASHINFER_CSRC_DIR
        / "nv_internal/tensorrt_llm/kernels/cutlass_kernels/moe_gemm/moe_gemm_kernels_bf16_fp4.cu",
        jit_env.FLASHINFER_CSRC_DIR
        / "nv_internal/tensorrt_llm/kernels/cutlass_kernels/moe_gemm/moe_gemm_kernels_fp16_fp4.cu",
        jit_env.FLASHINFER_CSRC_DIR
        / "nv_internal/tensorrt_llm/kernels/cutlass_kernels/fp8_blockscale_gemm/fp8_blockscale_gemm.cu",
        jit_env.FLASHINFER_CSRC_DIR
        / "nv_internal/tensorrt_llm/kernels/cutlass_kernels/moe_gemm/moe_gemm_mixed_utils.cu",
        jit_env.FLASHINFER_CSRC_DIR
        / "fused_moe/cutlass_backend/flashinfer_cutlass_fused_moe_binding.cu",
        jit_env.FLASHINFER_CSRC_DIR / "fused_moe/cutlass_backend/deepgemm_jit_setup.cu",
        jit_env.FLASHINFER_CSRC_DIR
        / "fused_moe/cutlass_backend/cutlass_fused_moe_instantiation.cu",
        *(output_dir / kernel for kernel in output_dir.rglob("*.generated.cu")),
        jit_env.FLASHINFER_CSRC_DIR / "nv_internal/cpp/common/envUtils.cpp",
        jit_env.FLASHINFER_CSRC_DIR / "nv_internal/cpp/common/logger.cpp",
        jit_env.FLASHINFER_CSRC_DIR / "nv_internal/cpp/common/stringUtils.cpp",
        jit_env.FLASHINFER_CSRC_DIR / "nv_internal/cpp/common/tllmException.cpp",
        jit_env.FLASHINFER_CSRC_DIR / "nv_internal/cpp/common/memoryUtils.cu",
        jit_env.FLASHINFER_CSRC_DIR
        / "nv_internal/tensorrt_llm/kernels/preQuantScaleKernel.cu",
        jit_env.FLASHINFER_CSRC_DIR
        / "nv_internal/tensorrt_llm/kernels/cutlass_kernels/cutlass_heuristic.cpp",
        jit_env.FLASHINFER_CSRC_DIR / "nv_internal/tensorrt_llm/kernels/lora/lora.cpp",
    ]

    return gen_jit_spec(
        module_name or f"fused_moe_{device_arch}",
        sources,
        extra_cuda_cflags=nvcc_flags,
        extra_cflags=["-DFAST_BUILD"] if use_fast_build else [],
        extra_ldflags=["-lnvrtc"],
        extra_include_paths=[
            jit_env.FLASHINFER_CSRC_DIR / "nv_internal",
            jit_env.FLASHINFER_CSRC_DIR / "nv_internal" / "include",
            jit_env.FLASHINFER_CSRC_DIR
            / "nv_internal"
            / "tensorrt_llm"
            / "cutlass_extensions"
            / "include",
            jit_env.FLASHINFER_CSRC_DIR
            / "nv_internal"
            / "tensorrt_llm"
            / "kernels"
            / "cutlass_kernels"
            / "include",
            jit_env.FLASHINFER_CSRC_DIR
            / "nv_internal"
            / "tensorrt_llm"
            / "kernels"
            / "cutlass_kernels",
            # Include the generated output directory for header files
            output_dir,
        ],
    )


# The trtllm-gen kernel manifest is a large table of prebuilt-cubin descriptors.
# Its entry type is not a literal type -- it embeds the polymorphic option
# structs, which own heap members -- so the table cannot be a compile-time
# constant and cannot live in read-only data. The host compiler materializes it
# as load-time initialization code instead, concentrating the whole manifest
# into one enormous straight-line basic block.
#
# GCC schedules instructions once before and once after register allocation, and
# the pre-allocation pass is superlinear in basic block size. x86 already
# disables that pass by default, because lengthening live ranges ahead of
# allocation costs more than it gains on a register-poor target; aarch64 leaves
# it on. An initializer that only stores constants gives the pass nothing worth
# reordering, so on aarch64 it ends up dominating the build time of this module
# for no benefit. Turning it off there is just adopting the x86 default.
#
# Scoped to GCC on aarch64: the spelling is GCC's, and on x86 the pass is
# already off. Post-allocation scheduling still runs everywhere. -Xcompiler
# reaches only the host compiler, so device compilation is untouched and the
# emitted cubins are identical; what is given up applies to code that runs once
# per process during initialization.
def _manifest_host_compile_flags() -> List[str]:
    if platform.machine() != "aarch64" or not host_compiler_is_gcc():
        return []
    return ["-Xcompiler", "-fno-schedule-insns"]


def trtllm_gen_fused_moe_build_inputs(
    module_name: str,
    enable_rubin: bool = False,
    nvcc_flags: Optional[List[str]] = None,
) -> tuple[List[Path], List[str], List[Union[str, Path]]]:
    """Host sources, nvcc flags, and include paths of a trtllm-gen fused-MoE module.

    Resolves the BMM artifact (manifest header, export headers) into the
    per-module export root ``module_name`` so the public module and the Cake
    StepFun module (which compiles the same host sources with its own flags)
    share one plumbing. ``nvcc_flags`` defaults to the current compilation
    context's Blackwell/Rubin architecture flags.
    """
    # Fetch "flashinferMetaInfo.h" from the online kernel cache. This file
    # contains the `tllmGenBatchedGemmList` as the list of available kernels
    # online. It is included when compiling `trtllm_fused_moe_runner.cu`, etc.
    # One BMM package serves both Blackwell and Rubin; only the compile flags
    # and the module name still differ between the two variants.
    bmm_path = ArtifactPath.TRTLLM_GEN_BMM
    bmm_checksum = CheckSumHash.TRTLLM_GEN_BMM
    rubin_flags = ["-DTLLM_RUBIN_FEATURES"] if enable_rubin else []
    include_path = f"{bmm_path}/include"
    header_name = "flashinferMetaInfo"

    # Check if checksums.txt exists in the cubin directory
    checksum_path = f"{bmm_path}/checksums.txt"
    checksum = get_artifact(checksum_path, bmm_checksum)
    assert checksum, f"Failed to get checksums.txt from {checksum_path}"
    meta_hash = get_meta_hash(checksum)

    # use `get_artifact` to get "flashinferMetaInfo.h"
    metainfo = get_artifact(
        f"{include_path}/{header_name}.h",
        meta_hash,
    )
    # make sure "flashinferMetaInfo.h" is downloaded or cached
    assert metainfo, f"{header_name}.h not found"

    # Fetch BMM export headers via get_artifact() and symlink for C++ includes.
    bmm_export_path = f"{include_path}/trtllmGen_bmm_export"
    for header in BMM_EXPORT_HEADERS:
        h = get_artifact(f"{bmm_export_path}/{header}", get_meta_hash(checksum, header))
        assert h, f"{header} not found"
    canonical_export_path = jit_env.FLASHINFER_CUBIN_DIR / bmm_export_path
    # Per-module export-header root: the Blackwell and Rubin variants must not
    # share generated headers, or the last generated module can skew the other
    # module's ABI during AOT builds.
    gen_root = jit_env.FLASHINFER_GEN_SRC_DIR / "trtllm_export" / module_name
    if is_windows:
        verify_symlinked_headers(canonical_export_path, BMM_EXPORT_HEADERS, checksum)
        windows_header_overlay = get_windows_header_overlay(
            canonical_export_path,
            module_name,
            BMM_EXPORT_HEADERS,
            ("flashinfer", "trtllm", "batched_gemm", "trtllmGen_bmm_export"),
        )
    else:
        symlink_path = (
            gen_root / "flashinfer" / "trtllm" / "batched_gemm" / "trtllmGen_bmm_export"
        )
        ensure_symlink(symlink_path, canonical_export_path)
        verify_symlinked_headers(symlink_path, BMM_EXPORT_HEADERS, checksum)
        windows_header_overlay = None

    # flashinferMetaInfo.h is generated by trtllm_gen_metainfo.py, which filters
    # the manifest to only include architectures the module can actually reach.
    # The filtered copy lands in gen_root, replacing the raw artifact include
    # dir on the search path so exactly one flashinferMetaInfo.h is visible to
    # the compiler.
    write_filtered_metainfo(
        gen_root / f"{header_name}.h",
        metainfo,
        RUBIN_CUBIN_ARCHS if enable_rubin else BLACKWELL_CUBIN_ARCHS,
    )

    if nvcc_flags is None:
        # currently only support Blackwell (SM107 compiles as sm100f)
        nvcc_flags = current_compilation_context.get_nvcc_flags_list(
            supported_major_versions=[10, 12],
            map_sm107_to_100f=True,
        )

    sources = [
        jit_env.FLASHINFER_CSRC_DIR / "nv_internal/cpp/kernels/quantization.cu",
        jit_env.FLASHINFER_CSRC_DIR / "nv_internal/cpp/common/envUtils.cpp",
        jit_env.FLASHINFER_CSRC_DIR / "nv_internal/cpp/common/logger.cpp",
        jit_env.FLASHINFER_CSRC_DIR / "nv_internal/cpp/common/stringUtils.cpp",
        jit_env.FLASHINFER_CSRC_DIR / "nv_internal/cpp/common/tllmException.cpp",
        jit_env.FLASHINFER_CSRC_DIR / "nv_internal/cpp/common/memoryUtils.cu",
        jit_env.FLASHINFER_CSRC_DIR / "trtllm_fused_moe_kernel_launcher.cu",
        jit_env.FLASHINFER_CSRC_DIR / "trtllm_fused_moe_runner.cu",
        jit_env.FLASHINFER_CSRC_DIR
        / "fused_moe/trtllm_backend/trtllm_fused_moe_routing_runner.cu",
        jit_env.FLASHINFER_CSRC_DIR
        / "fused_moe/trtllm_backend/trtllm_fused_moe_routing_deepseek.cu",
        jit_env.FLASHINFER_CSRC_DIR
        / "fused_moe/trtllm_backend/trtllm_fused_moe_routing_llama4.cu",
        jit_env.FLASHINFER_CSRC_DIR
        / "fused_moe/trtllm_backend/trtllm_fused_moe_routing_minimax2_single_cta.cu",
        jit_env.FLASHINFER_CSRC_DIR
        / "fused_moe/trtllm_backend/trtllm_fused_moe_routing_custom_block.cu",
        jit_env.FLASHINFER_CSRC_DIR
        / "fused_moe/trtllm_backend/trtllm_fused_moe_routing_custom_cluster.cu",
        jit_env.FLASHINFER_CSRC_DIR
        / "fused_moe/trtllm_backend/trtllm_fused_moe_routing_custom_cluster_large.cu",
        jit_env.FLASHINFER_CSRC_DIR
        / "fused_moe/trtllm_backend/trtllm_fused_moe_routing_custom_entry.cu",
        jit_env.FLASHINFER_CSRC_DIR
        / "fused_moe/trtllm_backend/trtllm_fused_moe_routing_common.cu",
        jit_env.FLASHINFER_CSRC_DIR
        / "fused_moe/trtllm_backend/trtllm_fused_moe_dev_kernel.cu",
        jit_env.FLASHINFER_CSRC_DIR / "trtllm_batched_gemm_runner.cu",
    ]
    cflags = [
        "-DTLLM_GEN_EXPORT_INTERFACE",
        "-DTLLM_GEN_EXPORT_FLASHINFER",
        *rubin_flags,
        "-DTLLM_ENABLE_CUDA",
        "-DENABLE_BF16",
        "-DENABLE_FP8",
        "-DENABLE_FP4",
        "-DCUTLASS_ENABLE_GDC_FOR_SM100=1",
        f'-DTLLM_GEN_GEMM_CUBIN_PATH=\\"{bmm_path}\\"',
        *_manifest_host_compile_flags(),
        *nvcc_flags,
    ]
    include_paths: List[Union[str, Path]] = [
        # On Windows the export headers come from a patched overlay instead of
        # a symlink (see windows_header_overlay.py); it must come first.
        *([windows_header_overlay] if windows_header_overlay is not None else []),
        # gen_root supplies both the export-header symlink and the
        # arch-filtered flashinferMetaInfo.h; the artifact's own include/
        # dir is deliberately not on the path so the unfiltered manifest
        # cannot be picked up instead.
        gen_root,
        jit_env.FLASHINFER_GEN_SRC_DIR,
        jit_env.FLASHINFER_CUBIN_DIR,
        jit_env.FLASHINFER_CSRC_DIR / "nv_internal",
        jit_env.FLASHINFER_CSRC_DIR / "nv_internal/include",
    ]
    return sources, cflags, include_paths


def gen_trtllm_gen_fused_moe_sm100_module(enable_rubin: bool = False) -> JitSpec:
    module_name = "fused_moe_trtllm_sm107" if enable_rubin else "fused_moe_trtllm_sm100"
    sources, cflags, include_paths = trtllm_gen_fused_moe_build_inputs(
        module_name, enable_rubin
    )
    return gen_jit_spec(
        module_name,
        sources,
        extra_cuda_cflags=cflags,
        extra_include_paths=include_paths,
    )


def gen_trtllm_gen_routing_module() -> JitSpec:
    """JitSpec for the standalone trtllm-gen MoE routing stage.

    Compiles only the routing kernels plus the Routing::Runner dispatcher
    (trtllm_fused_moe_routing_runner.cu), so the routing stage can be built and
    tested without the batched-GEMM stack of fused_moe_trtllm_sm100. Only the
    BMM export headers are needed (for btg::Dtype et al.), not the GEMM cubins.
    """
    checksum = get_artifact(
        f"{ArtifactPath.TRTLLM_GEN_BMM}/checksums.txt", CheckSumHash.TRTLLM_GEN_BMM
    )
    assert checksum, "Failed to get checksums.txt"
    bmm_export_path = f"{ArtifactPath.TRTLLM_GEN_BMM}/include/trtllmGen_bmm_export"
    for header in BMM_EXPORT_HEADERS:
        h = get_artifact(f"{bmm_export_path}/{header}", get_meta_hash(checksum, header))
        assert h, f"{header} not found"
    symlink_path = (
        jit_env.FLASHINFER_CUBIN_DIR
        / "flashinfer"
        / "trtllm"
        / "batched_gemm"
        / "trtllmGen_bmm_export"
    )
    ensure_symlink(symlink_path, jit_env.FLASHINFER_CUBIN_DIR / bmm_export_path)
    verify_symlinked_headers(symlink_path, BMM_EXPORT_HEADERS, checksum)

    nvcc_flags = [
        "-DTLLM_GEN_EXPORT_INTERFACE",
        "-DTLLM_ENABLE_CUDA",
        "-DENABLE_BF16",
        "-DENABLE_FP8",
        "-DENABLE_FP4",
    ] + current_compilation_context.get_nvcc_flags_list(
        supported_major_versions=[8, 10, 12]
    )

    return gen_jit_spec(
        "trtllm_gen_routing",
        [
            jit_env.FLASHINFER_CSRC_DIR / "trtllm_fused_moe_routing_binding.cu",
            jit_env.FLASHINFER_CSRC_DIR
            / "fused_moe/trtllm_backend/trtllm_fused_moe_routing_runner.cu",
            jit_env.FLASHINFER_CSRC_DIR
            / "fused_moe/trtllm_backend/trtllm_fused_moe_routing_deepseek.cu",
            jit_env.FLASHINFER_CSRC_DIR
            / "fused_moe/trtllm_backend/trtllm_fused_moe_routing_llama4.cu",
            jit_env.FLASHINFER_CSRC_DIR
            / "fused_moe/trtllm_backend/trtllm_fused_moe_routing_minimax2_single_cta.cu",
            jit_env.FLASHINFER_CSRC_DIR
            / "fused_moe/trtllm_backend/trtllm_fused_moe_routing_custom_block.cu",
            jit_env.FLASHINFER_CSRC_DIR
            / "fused_moe/trtllm_backend/trtllm_fused_moe_routing_custom_cluster.cu",
            jit_env.FLASHINFER_CSRC_DIR
            / "fused_moe/trtllm_backend/trtllm_fused_moe_routing_custom_cluster_large.cu",
            jit_env.FLASHINFER_CSRC_DIR
            / "fused_moe/trtllm_backend/trtllm_fused_moe_routing_custom_entry.cu",
            jit_env.FLASHINFER_CSRC_DIR
            / "fused_moe/trtllm_backend/trtllm_fused_moe_routing_common.cu",
        ],
        extra_cuda_cflags=nvcc_flags,
        extra_include_paths=[
            jit_env.FLASHINFER_CSRC_DIR,
            jit_env.FLASHINFER_CSRC_DIR / "nv_internal",
            jit_env.FLASHINFER_CSRC_DIR / "nv_internal/include",
            jit_env.FLASHINFER_CUBIN_DIR,
        ],
    )


def gen_alphamoe_fused_router_module() -> JitSpec:
    """Generate the exact-SM100a/SM103a AlphaMoE router JIT spec.

    Do not select this source by CUDA major version: CC 10.7 and other future
    SM10x targets are not part of the frozen kernel's validated instruction
    contract.
    """

    supported_archs = set()
    if is_cuda_version_at_least("12.8"):
        supported_archs.add((10, "0a"))
    if is_cuda_version_at_least("12.9"):
        supported_archs.add((10, "3a"))
    selected_archs = sorted(
        current_compilation_context.TARGET_CUDA_ARCHS & supported_archs
    )
    if not selected_archs:
        raise RuntimeError(
            "AlphaMoE fused router requires an exact SM100a or SM103a "
            "compilation target; configured targets are "
            f"{sorted(current_compilation_context.TARGET_CUDA_ARCHS)}"
        )
    nvcc_flags = [
        f"-gencode=arch=compute_{major}{minor},code=sm_{major}{minor}"
        for major, minor in selected_archs
    ]
    # The frozen Loom artifact was generated and compiled with this option.
    nvcc_flags.append("--use_fast_math")
    nvcc_flags += common_nvcc_flags
    from .alphamoe_nvrtc import get_alphamoe_nvrtc_spec

    closure_key, embedded_flags, cubin_factory = get_alphamoe_nvrtc_spec(
        jit_env.FLASHINFER_CSRC_DIR / "alphamoe_router", selected_archs
    )
    return gen_jit_spec(
        f"alphamoe_fused_router_nvrtc_{closure_key}",
        [jit_env.FLASHINFER_CSRC_DIR / "alphamoe_fused_router.cu"],
        extra_cuda_cflags=[*nvcc_flags, *embedded_flags],
        extra_include_paths=[jit_env.FLASHINFER_CSRC_DIR],
        embedded_cubin_factory=cubin_factory,
    )


def gen_alphamoe_sm100_module() -> JitSpec:
    """Generate the JIT spec for the alphamoe_sm100 fused W8A8 MoE kernel.

    ``csrc/alphamoe_sm100.cu`` is a single translation unit holding the
    generated schedule with a zero-activation guard and its TVM-FFI binding,
    mirroring the ``csrc/tinygemm2_sm100.cu`` layout.
    """
    targets = sorted(
        current_compilation_context.TARGET_CUDA_ARCHS & {(10, "0a"), (10, "3a")}
    )
    if not targets:
        raise RuntimeError(
            "AlphaMoE W8A8 requires an SM100a or SM103a compilation target"
        )
    if not is_cuda_version_at_least("12.8"):
        raise RuntimeError("AlphaMoE W8A8 on SM100a requires CUDA 12.8 or newer")
    if (10, "3a") in targets and not is_cuda_version_at_least("12.9"):
        raise RuntimeError("AlphaMoE W8A8 on SM103a requires CUDA 12.9 or newer")
    nvcc_flags = [
        f"-gencode=arch=compute_{major}{minor},code=sm_{major}{minor}"
        for major, minor in targets
    ] + current_compilation_context.COMMON_NVCC_FLAGS
    return gen_jit_spec(
        "alphamoe_sm100",
        [jit_env.FLASHINFER_CSRC_DIR / "alphamoe_sm100.cu"],
        extra_cuda_cflags=nvcc_flags,
        extra_include_paths=[jit_env.FLASHINFER_CSRC_DIR],
    )


def gen_alphamoe_nvfp4_sm100_module() -> JitSpec:
    """Generate the frozen SM100/SM103 AlphaMoE NVFP4 module."""

    return gen_jit_spec(
        "alphamoe_nvfp4_sm100",
        [
            jit_env.FLASHINFER_CSRC_DIR / "alphamoe_nvfp4_sm100.cu",
            jit_env.FLASHINFER_CSRC_DIR / "alphamoe_nvfp4_c346_finalize.cu",
            jit_env.FLASHINFER_CSRC_DIR / "alphamoe_nvfp4_c368_finalize.cu",
            jit_env.FLASHINFER_CSRC_DIR / "alphamoe_nvfp4_c376_alignment.cu",
            jit_env.FLASHINFER_CSRC_DIR / "alphamoe_nvfp4_c386_up.cu",
            jit_env.FLASHINFER_CSRC_DIR / "alphamoe_nvfp4_c388_up.cu",
        ],
        extra_cuda_cflags=_alphamoe_nvfp4_sm100_nvcc_flags(),
        extra_include_paths=[jit_env.FLASHINFER_CSRC_DIR],
    )


def gen_w4a16_mxfp4_latent_moe_sm90_module() -> JitSpec:
    """SM90 W4A16 latent-MoE routed-expert block (mxfp4-g32 weights, bf16
    activations), fixed geometry E_local=56 / top_k=16 / L=3584 / I=3072.

    Built lazily, and only when the guard in
    flashinfer/fused_moe/w4a16_mxfp4_moe.py admits a call; no existing
    module is affected.  ``--ftz=false`` is part of the kernel's numeric
    contract (the ue8m0 scale decode keeps the zero-exponent case normal),
    so it is pinned after the default fast-math flag.
    """
    return gen_jit_spec(
        "fused_moe_w4a16_mxfp4_latent_sm90",
        [
            jit_env.FLASHINFER_CSRC_DIR / "fused_moe_w4a16_mxfp4_latent_sm90.cu",
            jit_env.FLASHINFER_CSRC_DIR
            / "flashinfer_fused_moe_w4a16_mxfp4_latent_sm90_binding.cu",
        ],
        extra_cuda_cflags=sm90a_nvcc_flags + ["-O3", "--ftz=false", "-lineinfo"],
    )
