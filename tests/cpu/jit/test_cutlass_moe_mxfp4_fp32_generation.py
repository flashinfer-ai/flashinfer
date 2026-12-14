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

import pytest

from flashinfer.jit.gemm.cutlass.generate_kernels import (
    DataType,
    e2m1,
    generate_sm90_mixed_type_grouped_gemm_operations,
    instantiate_operation_tma_warp_specialized,
)


@pytest.mark.cpu_only
def test_sm90_mxfp4_fp32_launchers():
    operations = generate_sm90_mixed_type_grouped_gemm_operations(True)
    signatures = {}
    for dtype in (DataType.bf16, DataType.f32):
        selected = [
            op
            for op in operations
            if op.act_type == DataType.bf16
            and op.weight_type == e2m1
            and op.output_type == dtype
        ]
        assert selected
        signatures[dtype] = {
            (
                tuple(op.cta_shape),
                tuple(op.cga_shape),
                op.mainloop_schedule,
                op.epi_schedule,
                op.quant_op,
            )
            for op in selected
        }
        for op in selected:
            assert op.scalezero_type == DataType.ue8m0
            assert op.bias_type == dtype
            assert op.mixed_input_scale_mode == "post_mma"
            code = instantiate_operation_tma_warp_specialized(op)
            output_type = "float" if dtype == DataType.f32 else "__nv_bfloat16"
            assert (
                f"GroupedGemmInput<__nv_bfloat16, SafeFP4, {output_type}, {output_type}>"
                in code
            )
    # Each existing BF16 tactic must also have an FP32 launcher.
    assert signatures[DataType.bf16] == signatures[DataType.f32]
    assert generate_sm90_mixed_type_grouped_gemm_operations(False) == []
