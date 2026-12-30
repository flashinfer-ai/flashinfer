# SPDX-License-Identifier: Apache-2.0
"""CuTe 2-CTA E4M3 launchers for MAGI-2 D512 routed experts."""

import functools

import torch

from ._sm100 import _sm_count


def _operand(dtype, rank):
    """Dynamic expert-major stride, contiguous K, or a dense vector."""
    import cutlass.cute as cute

    shape = tuple(cute.sym_int() for _ in range(rank))
    stride = (
        (1,)
        if rank == 1
        else (cute.sym_int64(), 1) + tuple(cute.sym_int64() for _ in range(rank - 2))
    )
    return cute.runtime.make_fake_tensor(dtype, shape, stride, assumed_align=16)


@functools.cache
def _compiled(up):
    import cutlass
    import cutlass.cute as cute

    from ._fp8_2cta_cu import GroupedGemm2CtaSm100

    k, n = (512, 4096) if up else (2048, 512)
    kernel = GroupedGemm2CtaSm100(k, n, up, 256, gather_resident=up)
    fp8 = cutlass.Float8E4M3FN
    return cute.compile(
        kernel,
        _operand(fp8, 2),
        _operand(fp8, 3),
        _operand(fp8 if up else cutlass.BFloat16, 2),
        *(_operand(cutlass.Int32, 1) for _ in range(5)),
        _operand(cutlass.Float32, 1),
        _operand(cutlass.Float32, 1),
        _operand(cutlass.Float32, 1),
        cutlass.Float32(1.0),
        cutlass.Float32(1.0),
        cutlass.Int32(1),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


def run_experts(xq, xs, src, blk_e, nvb, w13, w2, s13, s2, m_max, units, alpha, limit):
    """Use the same device-side pair plan for both projections."""
    with torch.cuda.device(xq.device):
        clusters = max(1, min(_sm_count(xq.device.index or 0) // 2, blk_e.numel()))
        hidden = torch.empty((m_max, 2048), device=xq.device, dtype=torch.float8_e4m3fn)
        out = torch.empty((m_max, 512), device=xq.device, dtype=torch.bfloat16)
        for up, a, b, c in (
            (True, xq, w13, hidden),
            (False, hidden, w2, out),
        ):
            _compiled(up)(
                a,
                b.permute(1, 2, 0),
                c,
                blk_e,
                nvb,
                src,
                units[0],
                units[1],
                xs,
                s13,
                s2,
                float(alpha),
                float(limit),
                clusters,
            )
    return out
