# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Dense, single-fold CuTe DSL references for batch-invariant GEMM and grouped MoE."""

from functools import partial

import torch

_KERNELS = {}


def fi_sm107_mixed(
    a, bt, sfa, sfb, alpha, out_dtype=torch.bfloat16, tile=(128, 128), cluster=(1, 1)
):
    """FlashInfer's ``Sm107BlockScaledPersistentDenseGemmKernel`` on its mixed path (``A{e4m3} x B{e2m1}``: the same
    ``kind::mxf8f6f4`` K = 64 instruction, the packed e2m1 operand, two steps per stage, K ascending, alpha then one
    conversion), driven through its pointer entry (the tensor entry rejects mixed dtypes): the bit-equality oracle of
    ``gemm.mxfp4w8a.kfold64``. That kernel rounds alpha to the output type, so a power-of-two alpha for bf16 / f16 outputs."""
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_ptr

    from flashinfer.cute_dsl.utils import get_max_active_clusters
    from flashinfer.gemm.kernels.dense_blockscaled_gemm_sm107 import (
        Sm107BlockScaledPersistentDenseGemmKernel,
    )

    M, K = a.shape
    N = bt.shape[0]
    assert bt.shape[1] * 2 == K
    sf_m, sf_n, sf_k = -(-M // 128), -(-N // 128), -(-(K // 32) // 4)
    c_dt = {
        torch.bfloat16: cutlass.BFloat16,
        torch.float16: cutlass.Float16,
        torch.float32: cutlass.Float32,
    }[out_dtype]
    key = ("mxfp4w8a_k64", a.device, tile, cluster, out_dtype)
    if key not in _KERNELS:
        gemm = Sm107BlockScaledPersistentDenseGemmKernel(
            32,
            (tile[0], tile[1], 64),
            (tile[0], tile[1], 128),
            cluster,
            prefetch_dist=0,
        )
        mac = get_max_active_clusters(cluster[0] * cluster[1])
        a_ptr = make_ptr(
            cutlass.Float8E4M3FN, 16, cute.AddressSpace.gmem, assumed_align=16
        )
        b_ptr = make_ptr(
            cutlass.Float4E2M1FN, 16, cute.AddressSpace.gmem, assumed_align=16
        )
        sf_ptr = make_ptr(
            cutlass.Float8E8M0FNU, 16, cute.AddressSpace.gmem, assumed_align=16
        )
        c_ptr = make_ptr(c_dt, 16, cute.AddressSpace.gmem, assumed_align=16)
        alpha_fake = cute.runtime.make_fake_compact_tensor(
            cutlass.Float32, (1,), assumed_align=4
        )
        stream_fake = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        _KERNELS[key] = cute.compile(
            gemm.wrapper_ptrs,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            a_ptr,
            b_ptr,
            sf_ptr,
            sf_ptr,
            c_ptr,
            alpha_fake,
            0,
            mac,
            stream_fake,
            False,
            options="--opt-level 2 --enable-tvm-ffi",
        )
    out = torch.empty(M, N, dtype=out_dtype, device=a.device)
    a, bt = a.contiguous(), bt.contiguous()
    _KERNELS[key](
        M,
        N,
        K,
        sf_m,
        sf_n,
        sf_k,
        a.data_ptr(),
        bt.data_ptr(),
        sfa.data_ptr(),
        sfb.data_ptr(),
        out.data_ptr(),
        alpha.reshape(1).float().contiguous(),
        0,
    )
    return out


def _sm100_mixed_accumulators(a, weight, a_scale, b_scale):
    """SM100 mixed K32 MMA with one FP32 accumulator, also available on SM107."""
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings import driver

    from flashinfer.batch_invariant.quantization.layout import unswizzle_sf
    from flashinfer.gemm.kernels.cute_dsl.low_latency_blockscaled_gemm import (
        LowLatencyBlockscaledGemmKernel,
        reorder_scale_factors_per_cta,
        to_cute_tensors,
    )

    m, k = a.shape
    n = weight.shape[0]
    # Each 8-column tile reads its own 128-row scale atom. Keep the UE8M0
    # bytes as integers while rearranging them for this kernel.
    sf_rows = unswizzle_sf(b_scale.view(torch.uint8), n, k, 32)
    sfb = reorder_scale_factors_per_cta(sf_rows.unsqueeze(-1), 8, k, 32)
    a = a.contiguous()
    weight = weight.view(torch.float4_e2m1fn_x2)
    out = torch.empty((n, m), device=a.device, dtype=torch.float32).t()
    ap, bp, sap, sbp, cp, _, _ = to_cute_tensors(
        a,
        weight,
        a_scale.view(torch.float8_e8m0fnu),
        sfb.view(torch.float8_e8m0fnu),
        out,
    )
    sizes = tuple(cutlass.Int32(size) for size in (m, n, k, 1))
    args = (ap, sap, bp, sbp, cp, None, None, sizes)
    key = ("mxfp4w8a", a.device)
    if key not in _KERNELS:
        gemm = LowLatencyBlockscaledGemmKernel(
            mma_tiler_mnk=(128, 8, 128), sf_vec_size=32, num_sfb_tmem_stage=1, split_k=1
        )
        _KERNELS[key] = cute.compile(gemm, *args, cute.runtime.make_fake_stream())
    _KERNELS[key](
        *args, driver.CUstream(torch.cuda.current_stream(a.device).cuda_stream)
    )
    return out


def dense_blockscaled_reference(
    a, b, a_scale, b_scale, *, in_fmt, out_dtype=torch.float32
):
    """Apply the expert's MMA step to A [M,K], B [K,N] and swizzled block scales.

    FP4 operands pack two K elements per byte. The standalone CuTe DSL kernel
    writes raw FP32 accumulators so the MoE tests can apply their own epilogues.
    """
    import cutlass

    from flashinfer.gemm.gemm_mm_fp4_cute_dsl import _compile_block_scaled_gemm

    fmt, _, variant = in_fmt.partition("_")
    packed_a = fmt in ("nvfp4", "mxfp4")
    block = 16 if fmt == "nvfp4" else 32
    weight = b.t().contiguous()
    if fmt == "mxfp4w8a":
        with torch.cuda.device(a.device):
            if in_fmt == "mxfp4w8a_k64":
                alpha = torch.ones(1, device=a.device, dtype=torch.float32)
                return fi_sm107_mixed(a, weight, a_scale, b_scale, alpha, out_dtype)
            assert in_fmt == "mxfp4w8a"
            return _sm100_mixed_accumulators(a, weight, a_scale, b_scale).to(out_dtype)

    tile, cluster = (128, 128), (1, 1)
    if variant:
        from flashinfer.gemm.kernels.dense_blockscaled_gemm_sm107 import (
            Sm107BlockScaledPersistentDenseGemmKernel,
        )

        step = 128 if packed_a else 64
        assert variant == f"k{step}"
        make_kernel = partial(
            Sm107BlockScaledPersistentDenseGemmKernel,
            block,
            (*tile, step),
            (*tile, 2 * step),
            cluster,
        )
    else:
        from flashinfer.gemm.kernels.dense_blockscaled_gemm_sm100 import (
            Sm100BlockScaledPersistentDenseGemmKernel,
        )

        make_kernel = partial(
            Sm100BlockScaledPersistentDenseGemmKernel,
            block,
            tile,
            cluster,
            enable_pdl=False,
        )

    m, k = a.shape
    n = weight.shape[0]
    if packed_a:
        k *= 2
    sf_m, sf_n, sf_k = (m + 127) // 128, (n + 127) // 128, (k // block + 3) // 4
    with torch.cuda.device(a.device):
        kernel, _ = _compile_block_scaled_gemm(
            _KERNELS,
            in_fmt,
            make_kernel,
            ab_cutlass_dtype=cutlass.Uint8 if packed_a else cutlass.Float8E4M3FN,
            sf_dtype=cutlass.Float8E4M3FN if fmt == "nvfp4" else cutlass.Float8E8M0FNU,
            c_cutlass_dtype=cutlass.Float32,
            ab_assumed_align=16,
            cluster_shape_mn=cluster,
            swap_ab=False,
            sf_m=sf_m,
            sf_n=sf_n,
            sf_k=sf_k,
            batch_size=1,
        )
        out = torch.empty((m, n), device=a.device, dtype=torch.float32)
        one = torch.ones(1, device=a.device, dtype=torch.float32)
        kernel(
            a,
            weight,
            out,
            sf_m,
            sf_n,
            sf_k,
            a_scale.data_ptr(),
            b_scale.data_ptr(),
            one,
        )
        return out.to(out_dtype)
