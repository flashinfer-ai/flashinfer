# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Combine of the multi-head latent MoE, CuTe DSL (SIMT, any SM90+ GPU).

``out[r] = bf16(sum_k probs[r, k] * y[pos[r * K + k]])``: fp32 accumulator from 0, one ``fma(probs, y, acc)`` per slot in the
fixed order k = 0..K-1, one round-to-nearest-even bf16 rounding. Slot rows are bf16; every thread owns 8 consecutive columns
of a row (one 16-byte load per slot row). All K slot loads of all the thread's rows are issued before the first FMA, so each
thread keeps ``K * rows`` loads in flight (the kernel is bound by reading the slot rows). Row offsets are 64-bit (slot rows x D
may exceed 2^31 elements).
"""

import functools

import cutlass
import cutlass.cute as cute
import torch

VEC = 8  # columns per thread: one 16-byte load per bf16 slot row
THREADS = 128
ROWS = 1  # rows per thread (the CTA covers ROWS * THREADS * VEC / D rows)


class _Combine:
    def __init__(
        self,
        dim: int,
        top_k: int,
        rows: int = ROWS,
        threads: int = THREADS,
        vec: int = VEC,
    ):
        if dim % vec or threads % (dim // vec):
            raise ValueError(
                f"head dim {dim} must be a multiple of {vec} with D / {vec} dividing {threads}"
            )
        self.dim, self.top_k, self.rows, self.threads, self.vec = (
            dim,
            top_k,
            rows,
            threads,
            vec,
        )
        self.row_threads = dim // vec  # threads per row
        self.rows_per_pass = threads // self.row_threads
        self.rows_per_cta = rows * self.rows_per_pass

    @cute.jit
    def __call__(
        self,
        mY: cute.Tensor,
        mPos: cute.Tensor,
        mProbs: cute.Tensor,
        mOut: cute.Tensor,
        stream,
    ):
        n_rows = mOut.shape[0]
        self.kernel(mY, mPos, mProbs, mOut, n_rows).launch(
            grid=((n_rows + self.rows_per_cta - 1) // self.rows_per_cta, 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mY: cute.Tensor,
        mPos: cute.Tensor,
        mProbs: cute.Tensor,
        mOut: cute.Tensor,
        n_rows: cutlass.Int32,
    ):
        D, K, R, VEC = self.dim, self.top_k, self.rows, self.vec
        f32 = cutlass.Float32
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        col = (tidx % self.row_threads) * VEC
        row0 = bidx * self.rows_per_cta + tidx // self.row_threads
        yv = cute.make_rmem_tensor(cute.make_layout((VEC, K, R)), cutlass.BFloat16)
        w = cute.make_rmem_tensor(cute.make_layout((K, R)), f32)
        # loads: rows past the end read the last row (their results are not stored), so every load is unconditional
        for r in cutlass.range_constexpr(R):
            row = cutlass.min(row0 + r * self.rows_per_pass, n_rows - 1)
            for k in cutlass.range_constexpr(K):
                p = mPos[row * K + k]
                w[k, r] = mProbs[row, k]
                src = cute.make_tensor(
                    mY.iterator + cute.assume(cutlass.Int64(p) * D + col, divby=VEC),
                    cute.make_layout(VEC),
                )
                cute.autovec_copy(src, yv[None, k, r])
        for r in cutlass.range_constexpr(R):
            row = row0 + r * self.rows_per_pass
            acc = cute.make_rmem_tensor(cute.make_layout(VEC), f32)
            acc.fill(0.0)
            for k in cutlass.range_constexpr(K):
                for i in cutlass.range_constexpr(VEC):
                    acc[i] = cute.fma(w[k, r], f32(yv[i, k, r]), acc[i])
            ob = cute.make_rmem_tensor(cute.make_layout(VEC), cutlass.BFloat16)
            ob.store(acc.load().to(cutlass.BFloat16))
            if row < n_rows:
                dst = cute.make_tensor(
                    mOut.iterator
                    + cute.assume(cutlass.Int64(row) * D + col, divby=VEC),
                    cute.make_layout(VEC),
                )
                cute.autovec_copy(ob, dst)


@functools.cache
def _compiled(
    dim: int,
    top_k: int,
    device_index: int,
    rows: int = ROWS,
    threads: int = THREADS,
    vec: int = VEC,
):
    major, minor = torch.cuda.get_device_capability(device_index)
    y = cute.runtime.make_fake_tensor(
        cutlass.BFloat16, (cute.sym_int(), dim), (dim, 1), assumed_align=16
    )
    pos = cute.runtime.make_fake_tensor(
        cutlass.Int32, (cute.sym_int(),), (1,), assumed_align=4
    )
    probs = cute.runtime.make_fake_tensor(
        cutlass.Float32, (cute.sym_int(), top_k), (top_k, 1), assumed_align=4
    )
    out = cute.runtime.make_fake_tensor(
        cutlass.BFloat16, (cute.sym_int(), dim), (dim, 1), assumed_align=16
    )
    return cute.compile(
        _Combine(dim, top_k, rows, threads, vec),
        y,
        pos,
        probs,
        out,
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options=f"--enable-tvm-ffi --gpu-arch=sm_{major}{minor}a",
    )


def combine(
    y: torch.Tensor,
    pos: torch.Tensor,
    probs: torch.Tensor,
    out_rows: torch.Tensor,
    rows=None,
    threads=None,
    vec=None,
):
    """out_rows[r] = bf16(sum_k probs[r, k] * y[pos[r*K + k]]) in fp32, slots in fixed order k = 0..K-1 (one FMA each).
    ``y`` [M, D] bf16 slot rows, ``pos`` [R*K] int32, ``probs`` [R, K] fp32, ``out_rows`` [R, D] bf16; returns out_rows."""
    n_rows, dim = out_rows.shape
    top_k = probs.shape[1]
    if (
        y.dtype != torch.bfloat16
        or y.dim() != 2
        or y.shape[1] != dim
        or not y.is_contiguous()
        or y.data_ptr() % 16
    ):
        raise ValueError(f"y must be contiguous 16-byte aligned bf16 [M, {dim}]")
    if (
        out_rows.dtype != torch.bfloat16
        or not out_rows.is_contiguous()
        or out_rows.data_ptr() % 16
    ):
        raise ValueError("out_rows must be contiguous 16-byte aligned bf16 [R, D]")
    if (
        probs.dtype != torch.float32
        or probs.shape[0] != n_rows
        or not probs.is_contiguous()
    ):
        raise ValueError("probs must be contiguous fp32 [R, K]")
    if (
        pos.dtype != torch.int32
        or pos.numel() != n_rows * top_k
        or not pos.is_contiguous()
    ):
        raise ValueError("pos must be contiguous int32 [R * K]")
    if n_rows == 0:
        return out_rows
    rows, threads, vec = rows or ROWS, threads or THREADS, vec or VEC
    if dim % vec or threads % (dim // vec):
        rows, threads, vec = 1, max(THREADS, dim // VEC), VEC
    device = (
        out_rows.device.index
        if out_rows.device.index is not None
        else torch.cuda.current_device()
    )
    _compiled(dim, top_k, device, rows, threads, vec)(y, pos.view(-1), probs, out_rows)
    return out_rows
