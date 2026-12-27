# Copyright (c) 2026 by FlashInfer team.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import functools
import cutlass
import cutlass.cute as cute
from ...._compile_cache import disk_cached_compile
from ...._selective_math_policy import supports_native_recovery
from ..api import DTYPES, _weight_dtype


@functools.lru_cache(maxsize=128)
@disk_cached_compile(
    "queue_gemm", omit_defaults=("runtime_grid", "uniform_query_weight")
)
def _compile_gemm(
    qkv_dtype,
    mode,
    k,
    cap,
    packed,
    dtype,
    ctas,
    splits,
    sample_size,
    signature,
    safe_relu,
    tuning,
    heads=64,
    glm_short_recovery=False,
    glm_mid_idle=False,
    pdl=False,
    native_bf16=False,
    native_fp16=False,
    single_row_tasks=False,
    deterministic=False,
    sort=True,
    runtime_grid=False,
    uniform_query_weight=False,
):
    block_fp8 = qkv_dtype == "mxfp8"
    if block_fp8:
        qkv_dtype = "mxfp4"
    if native_bf16 and native_fp16:
        raise ValueError("native modes are mutually exclusive")
    # Only banked PrimsTS prefill uses the runtime recovery grid.
    if native_fp16 and (
        qkv_dtype not in ("fp8", "mxfp4")
        or not supports_native_recovery(
            heads, k, primsts_fp16=runtime_grid and qkv_dtype == "fp8"
        )
        or safe_relu
    ):
        raise ValueError(
            "native_fp16 requires H4/H32/H64 FP8 or MXFP4 inputs "
            "(H8 FP8 also supported at TopK 512 or 2048 with the PrimsTS runtime grid) "
            "and FP16/BF16/FP32 logits with strict sampler"
        )
    if native_bf16 and (
        qkv_dtype not in ("fp8", "mxfp4") or heads not in (4, 32, 64) or safe_relu
    ):
        raise ValueError(
            "native_bf16 requires H4/H32/H64 FP8 or MXFP4 inputs and FP16/BF16/FP32 logits with strict sampler"
        )
    if mode != "recover":
        raise ValueError("only recovery GEMM is supported")
    weight_dtype = (
        cutlass.Float32 if uniform_query_weight else _weight_dtype(qkv_dtype, signature)
    )
    bf16_weights = weight_dtype == cutlass.BFloat16
    allow_glm = not (native_bf16 or native_fp16 or bf16_weights or uniform_query_weight)
    if qkv_dtype == "fp8":
        if glm_mid_idle and allow_glm:
            from .fp8_glmflash_queue_recovery import FP8PrefillMQALogitsKernel as GEMM
        else:
            from .fp8_queue_recovery import FP8PrefillMQALogitsKernel as GEMM
    elif glm_short_recovery and not block_fp8 and allow_glm:
        from .fp4_glmflash_queue_recovery import FP4PrefillMQALogitsKernel as GEMM
    else:
        from .fp4_queue_recovery import FP4PrefillMQALogitsKernel as GEMM
    attrs = dict(
        pdl=pdl,
        num_heads=heads,
        head_dim=128,
        num_sms=ctas,
        epi_dtype=cutlass.Float32,
        output_dtype=dtype,
        mode=mode,
        top_k=k,
        capacity=cap,
        splits=splits,
        packed=packed,
        sample_size=sample_size,
        use_relu_trick=safe_relu,
    )
    if qkv_dtype == "mxfp4":
        attrs.update(use_batched_store=False)
    attrs.update(dict(tuning))
    if native_bf16:
        attrs.update(native_bf16=True)
    if native_fp16:
        attrs.update(native_fp16=True)
    if block_fp8:
        attrs.update(input_dtype=cutlass.Float8E4M3FN, num_kv_stages=4)
    if uniform_query_weight:
        attrs["uniform_query_weight"] = True
    elif weight_dtype != cutlass.Float32:
        attrs["weight_dtype"] = weight_dtype
    if single_row_tasks:
        if (
            qkv_dtype != "mxfp4"
            or block_fp8
            or not native_bf16
            or heads != 32
            or k != 512
        ):
            raise ValueError("single-row recovery requires native H32 MXFP4 Top512")
        from .single_row_recovery import FP4PrefillMQALogitsKernel as GEMM
    kernel = GEMM(**attrs, deterministic=deterministic, sort=sort)
    # Fix contiguous head/feature dimensions for TMA and MMA, while rows remain dynamic.
    tensors = []
    for index, spec in enumerate(signature):
        if spec in (None, "f32"):
            tensors.append(None if spec is None else cutlass.Float32(1.0))
            continue
        d, shape = spec
        dims = tuple(cute.sym_int() if x < 0 else x for x in shape)
        order = tuple(reversed(range(len(shape))))
        if qkv_dtype == "mxfp4" and index in (2, 3, 4):
            order = (1, 0, 2) if index == 2 else (0, 1)
        if index in (len(signature) - 10, len(signature) - 5):
            # Dense recovery can exceed 2^31 elements (4K Q x 1M K).
            # Keep the original INT64 row-stride ABI for recovery scratch.
            tensors.append(
                cute.runtime.make_fake_tensor(
                    DTYPES[d], dims, stride=(cute.sym_int64(), 1), assumed_align=16
                )
            )
        else:
            tensors.append(
                cute.runtime.make_fake_compact_tensor(
                    DTYPES[d], dims, stride_order=order, assumed_align=16
                )
            )
    operands = (*tensors, cutlass.Int32(1), cutlass.Int32(1))
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    if runtime_grid:
        if not hasattr(kernel, "runtime"):
            raise ValueError("runtime_grid requires the FP8 queue recovery kernel")
        return cute.compile(
            kernel.runtime, operands, cutlass.Int32(1), stream, options="--enable-tvm-ffi"
        )
    return cute.compile(kernel, *operands, stream, options="--enable-tvm-ffi")
