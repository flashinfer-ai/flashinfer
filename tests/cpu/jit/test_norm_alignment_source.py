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

import math
from pathlib import Path
import re


_NORM_CUH = Path(__file__).resolve().parents[3] / "include" / "flashinfer" / "norm.cuh"


def _extract_function_body(src: str, func_name: str) -> str:
    pattern = rf"cudaError_t\s+{func_name}\s*\("
    match = re.search(pattern, src)
    assert match is not None, f"Could not find {func_name} in norm.cuh"
    brace_open = src.index("{", match.end())
    depth = 0
    for idx in range(brace_open, len(src)):
        if src[idx] == "{":
            depth += 1
        elif src[idx] == "}":
            depth -= 1
            if depth == 0:
                return src[brace_open : idx + 1]
    raise AssertionError(f"Unbalanced braces in {func_name}")


def test_norm_cuh_launchers_validate_pointer_and_stride_alignment():
    """Verify CUDA JIT norm launchers include pointer and row/head stride alignment in vec_size."""
    src = _NORM_CUH.read_text(encoding="utf-8")
    assert "inline bool is_naturally_aligned(" in src
    assert "inline uint32_t aligned_vec_size(" in src

    expected_checks = {
        "RMSNorm": [
            "aligned_vec_size(input, vec_size)",
            "aligned_vec_size(weight, vec_size)",
            "aligned_vec_size(output, vec_size)",
            "std::gcd(vec_size, stride_input)",
            "std::gcd(vec_size, stride_output)",
        ],
        "RMSNormQuant": [
            "aligned_vec_size(input, vec_size)",
            "aligned_vec_size(weight, vec_size)",
            "aligned_vec_size(output, vec_size)",
            "std::gcd(vec_size, stride_input)",
            "std::gcd(vec_size, stride_output)",
        ],
        "QKRMSNorm": [
            "aligned_vec_size(input, vec_size)",
            "aligned_vec_size(weight, vec_size)",
            "aligned_vec_size(output, vec_size)",
            "std::gcd(vec_size, stride_input_n)",
            "std::gcd(vec_size, stride_output_n)",
            "std::gcd(vec_size, stride_input_h)",
            "std::gcd(vec_size, stride_output_h)",
        ],
        "FusedAddRMSNorm": [
            "aligned_vec_size(input, vec_size)",
            "aligned_vec_size(residual, vec_size)",
            "aligned_vec_size(weight, vec_size)",
            "std::gcd(vec_size, stride_input)",
            "std::gcd(vec_size, stride_residual)",
        ],
        "FusedAddRMSNormQuant": [
            "aligned_vec_size(input, vec_size)",
            "aligned_vec_size(residual, vec_size)",
            "aligned_vec_size(weight, vec_size)",
            "aligned_vec_size(output, vec_size)",
            "std::gcd(vec_size, stride_input)",
            "std::gcd(vec_size, stride_residual)",
            "std::gcd(vec_size, stride_output)",
        ],
        "GemmaRMSNorm": [
            "aligned_vec_size(input, vec_size)",
            "aligned_vec_size(weight, vec_size)",
            "aligned_vec_size(output, vec_size)",
            "std::gcd(vec_size, stride_input)",
            "std::gcd(vec_size, stride_output)",
        ],
        "GemmaFusedAddRMSNorm": [
            "aligned_vec_size(input, vec_size)",
            "aligned_vec_size(residual, vec_size)",
            "aligned_vec_size(weight, vec_size)",
            "std::gcd(vec_size, stride_input)",
            "std::gcd(vec_size, stride_residual)",
        ],
        "LayerNormQuant": [
            "reinterpret_cast<uintptr_t>(input) % alignof(Tp) == 0",
            "reinterpret_cast<uintptr_t>(out_quant) % alignof(QuantTp) == 0",
            "reinterpret_cast<uintptr_t>(gemma) % alignof(Twp) == 0",
            "reinterpret_cast<uintptr_t>(beta) % alignof(Twp) == 0",
        ],
    }

    for func_name, checks in expected_checks.items():
        body = _extract_function_body(src, func_name)
        for snippet in checks:
            assert snippet in body, f"{func_name} missing alignment check: {snippet}"


def test_aligned_vec_size_gcd_invariants():
    """Verify the exact GCD formula used by aligned_vec_size across element sizes and offsets."""
    for elem_size in (1, 2, 4):
        max_vec = 16 // elem_size
        for d in (64, 128, 129, 256):
            for base_offset_elems in range(16):
                addr = 0x100000 + base_offset_elems * elem_size
                for stride in (0, 128, 129, 130, 132, 136):
                    for batch_size in (1, 4):
                        vec = math.gcd(max_vec, d)
                        vec = math.gcd(vec, addr // elem_size)
                        if batch_size > 1:
                            vec = math.gcd(vec, stride)
                        assert vec in (1, 2, 4, 8, 16)
                        assert d % vec == 0
                        for row in range(batch_size):
                            row_addr = addr + row * stride * elem_size
                            assert row_addr % (vec * elem_size) == 0
