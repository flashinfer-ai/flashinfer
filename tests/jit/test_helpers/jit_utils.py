"""
Copyright (c) 2023 by FlashInfer team.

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

from collections import Counter
import itertools
from pathlib import Path
import shutil
import subprocess

import pytest
import torch

import flashinfer
from flashinfer.jit import JitSpec
from flashinfer.jit.attention.modules import (
    _gen_batch_attention_primary_module,
)
from flashinfer.jit.core import MissingJITCacheError, _HeterogeneousAOTModule
from flashinfer.jit.cpp_ext import get_cuda_path, is_windows
from flashinfer.utils import (
    is_fa3_backend_supported,
    is_fa3_prefill_head_dim_supported,
    is_sm90a_supported,
)


def gen_decode_attention_modules(
    q_dtypes,
    kv_dtypes,
    head_dims,
    pos_encoding_modes,
    use_sliding_window_options,
    use_logits_soft_cap_options,
) -> list[JitSpec]:
    jit_specs: list[JitSpec] = []

    for (
        q_dtype,
        kv_dtype,
        head_dim,
        pos_encoding_mode,
        use_sliding_window,
        use_logits_soft_cap,
    ) in itertools.product(
        q_dtypes,
        kv_dtypes,
        head_dims,
        pos_encoding_modes,
        use_sliding_window_options,
        use_logits_soft_cap_options,
    ):
        if q_dtype != kv_dtype:
            if kv_dtype.itemsize > 1:
                continue  # skip fp16/bf16 mixed precision

        jit_specs.append(
            flashinfer.decode.gen_single_decode_module(
                q_dtype,
                kv_dtype,
                q_dtype,
                head_dim,  # head_dim_qk
                head_dim,  # head_dim_vo
                pos_encoding_mode,
                use_sliding_window,
                use_logits_soft_cap,
            )
        )
        jit_specs.append(
            flashinfer.decode.gen_batch_decode_module(
                q_dtype,
                kv_dtype,
                q_dtype,
                torch.int32,
                head_dim,  # head_dim_qk
                head_dim,  # head_dim_vo
                pos_encoding_mode,
                use_sliding_window,
                use_logits_soft_cap,
            )
        )

    return jit_specs


def gen_persistent_batch_attention_modules(
    q_dtypes,
    kv_dtypes,
    head_dims,
    use_logits_soft_cap_options,
) -> list[JitSpec]:
    jit_specs: list[JitSpec] = []

    for (
        q_dtype,
        kv_dtype,
        head_dim,
        use_logits_soft_cap,
    ) in itertools.product(
        q_dtypes,
        kv_dtypes,
        head_dims,
        use_logits_soft_cap_options,
    ):
        if q_dtype != kv_dtype:
            if kv_dtype.itemsize > 1:
                continue  # skip fp16/bf16 mixed precision

        # The baseline suite uses packed K/V with equal strides. Unequal-stride
        # regression tests compile their own independent modules on demand.
        jit_specs.append(
            _gen_batch_attention_primary_module(
                q_dtype,
                kv_dtype,
                q_dtype,
                torch.int32,
                head_dim,  # head_dim_qk
                head_dim,  # head_dim_vo
                0,  # pos_encoding_mode
                use_logits_soft_cap,
                False,  # use_profiler
            )
        )

    return jit_specs


def gen_prefill_attention_modules(
    q_dtypes,
    kv_dtypes,
    head_dims,
    pos_encoding_modes,
    use_sliding_window_options,
    use_logits_soft_cap_options,
    use_fp16_qk_reduction_options,
) -> list[JitSpec]:
    jit_specs: list[JitSpec] = []

    for (
        q_dtype,
        kv_dtype,
        head_dim,
        pos_encoding_mode,
        use_sliding_window,
        use_logits_soft_cap,
        use_fp16_qk_reduction,
    ) in itertools.product(
        q_dtypes,
        kv_dtypes,
        head_dims,
        pos_encoding_modes,
        use_sliding_window_options,
        use_logits_soft_cap_options,
        use_fp16_qk_reduction_options,
    ):
        if q_dtype != kv_dtype:
            if kv_dtype.itemsize > 1:
                continue  # skip fp16/bf16 mixed precision

        if (
            is_sm90a_supported(torch.device("cuda"))
            and is_fa3_backend_supported(
                pos_encoding_mode,
                use_fp16_qk_reduction,
                use_custom_mask=False,
                dtype_q=q_dtype,
                dtype_kv=kv_dtype,
            )
            and is_fa3_prefill_head_dim_supported(head_dim, head_dim)
        ):
            if q_dtype != kv_dtype:
                continue  # fa3 template do not support mixed precision

            jit_specs.append(
                flashinfer.prefill.gen_single_prefill_module(
                    "fa3",
                    q_dtype,
                    kv_dtype,
                    q_dtype,
                    head_dim,  # head_dim_qk
                    head_dim,  # head_dim_vo
                    pos_encoding_mode,
                    use_sliding_window,
                    use_logits_soft_cap,
                    use_fp16_qk_reduction,
                )
            )

            jit_specs.append(
                flashinfer.prefill.gen_batch_prefill_module(
                    "fa3",
                    q_dtype,
                    kv_dtype,
                    q_dtype,
                    torch.int32,
                    head_dim,  # head_dim_qk
                    head_dim,  # head_dim_vo
                    pos_encoding_mode,
                    use_sliding_window,
                    use_logits_soft_cap,
                    use_fp16_qk_reduction,
                )
            )
        jit_specs.append(
            flashinfer.prefill.gen_single_prefill_module(
                "fa2",
                q_dtype,
                kv_dtype,
                q_dtype,
                head_dim,  # head_dim_qk
                head_dim,  # head_dim_vo
                pos_encoding_mode,
                use_sliding_window,
                use_logits_soft_cap,
                use_fp16_qk_reduction,
            )
        )
        jit_specs.append(
            flashinfer.prefill.gen_batch_prefill_module(
                "fa2",
                q_dtype,
                kv_dtype,
                q_dtype,
                torch.int32,
                head_dim,  # head_dim_qk
                head_dim,  # head_dim_vo
                pos_encoding_mode,
                use_sliding_window,
                use_logits_soft_cap,
                use_fp16_qk_reduction,
            )
        )

    # required for attention with custom mask
    jit_specs.append(flashinfer.quantization.gen_quantization_module())

    jit_specs.append(flashinfer.page.gen_page_module())

    return jit_specs


def find_cuobjdump() -> str | None:
    """Locate the CUDA ``cuobjdump`` executable, or return ``None`` if absent."""
    exe = "cuobjdump.exe" if is_windows else "cuobjdump"
    found = shutil.which(exe)
    if found is not None:
        return found
    try:
        candidate = Path(get_cuda_path()) / "bin" / exe
    except (RuntimeError, OSError):
        return None
    return str(candidate) if candidate.is_file() else None


def _resolve_loaded_library_paths(spec: JitSpec) -> tuple[Path, ...]:
    """Load ``spec`` (building via JIT if needed) and return the loaded library paths."""
    loaded = spec.try_load()
    if loaded is None:
        try:
            loaded = spec.build_and_load()
        except MissingJITCacheError:
            pytest.skip(
                f"JIT disabled and {spec.name} is not in the installed AOT cache"
            )
        if isinstance(loaded, _HeterogeneousAOTModule):
            return tuple(artifact.path for artifact, _ in loaded._loaded_modules)
        return (spec.jit_library_path,)
    if isinstance(loaded, _HeterogeneousAOTModule):
        return tuple(artifact.path for artifact, _ in loaded._loaded_modules)
    aot_artifacts = spec.aot_artifacts
    if len(aot_artifacts) == 1:
        return (aot_artifacts[0].path,)
    loaded_aot_paths: list[Path] = []
    for artifact in aot_artifacts:
        try:
            spec.load(artifact.path)
        except Exception:
            continue
        loaded_aot_paths.append(artifact.path)
    return tuple(loaded_aot_paths)


def assert_unique_entry_kernels(spec: JitSpec) -> None:
    """Assert every loaded library for ``spec`` has unique ``STO_ENTRY`` symbols per arch."""
    cuobjdump = find_cuobjdump()
    if cuobjdump is None:
        pytest.skip("cuobjdump is required to inspect ELF entry symbols")

    lib_paths = _resolve_loaded_library_paths(spec)
    assert lib_paths, f"expected at least one loaded library for {spec.name}"

    for lib_path in lib_paths:
        out = subprocess.check_output(
            [cuobjdump, "--dump-elf-symbols", str(lib_path)],
            text=True,
        )
        arch = "unknown"
        counts: Counter[tuple[str, str]] = Counter()
        for line in out.splitlines():
            if line.startswith("arch = "):
                arch = line.split("=", 1)[1].strip()
            elif "STO_ENTRY" in line:
                counts[(arch, line.split()[-1])] += 1
        assert counts, f"expected at least one STO_ENTRY kernel in {lib_path.name}"
        duplicates = {k: v for k, v in counts.items() if v > 1}
        assert not duplicates, (
            f"duplicate entry kernels in {lib_path.name}: {duplicates}"
        )
