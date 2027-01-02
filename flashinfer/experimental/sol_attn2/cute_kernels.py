# SPDX-License-Identifier: Apache-2.0
"""CuTe DSL data movement and independent Sol-Attn2 output correction."""

import cutlass
import cutlass.cute as cute
import torch

from ...cute_dsl.launch import launch


@cute.jit
def _vector(tensor: cute.Tensor, offset: cutlass.Int64):
    # One thread moves eight adjacent BF16 values in a 128-bit transaction.
    return cute.make_tensor(
        tensor.iterator + cute.assume(offset, divby=8), cute.make_layout(8)
    )


@cute.jit
def _move(src: cute.Tensor, dst: cute.Tensor, start: cutlass.Int64, end: cutlass.Int64):
    reg = cute.make_rmem_tensor(8, cutlass.BFloat16)
    cute.autovec_copy(_vector(src, start), reg)
    cute.autovec_copy(reg, _vector(dst, end))


@cute.kernel
def _pack_qkv(
    q: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    send: cute.Tensor,
    rows: cutlass.Int32,
):
    # Consecutive CTAs read adjacent head groups in token-major order.
    flat = cute.arch.block_idx()[0]
    row, peer = flat // 8, flat % 8
    tid = cute.arch.thread_idx()[0]
    src = cutlass.Int64(flat)
    dst = (cutlass.Int64(peer) * rows + row) * 1280 + tid * 8
    # Keep Q in registers until the first half warp has issued both KV reads.
    rq = cute.make_rmem_tensor(8, cutlass.BFloat16)
    cute.autovec_copy(_vector(q, src * 1024 + tid * 8), rq)
    if tid < 16:
        rk = cute.make_rmem_tensor(8, cutlass.BFloat16)
        rv = cute.make_rmem_tensor(8, cutlass.BFloat16)
        cute.autovec_copy(_vector(k, src * 128 + tid * 8), rk)
        cute.autovec_copy(_vector(v, src * 128 + tid * 8), rv)
        cute.autovec_copy(rk, _vector(send, dst + 1024))
        cute.autovec_copy(rv, _vector(send, dst + 1152))
    cute.autovec_copy(rq, _vector(send, dst))


@cute.kernel
def _restore_output(recv: cute.Tensor, dst: cute.Tensor, rows: cutlass.Int32):
    row, peer, _ = cute.arch.block_idx()
    col = cute.arch.thread_idx()[0] * 8
    src = cutlass.Int64(peer) * rows + row
    target = cutlass.Int64(row) * 8 + peer
    _move(recv, dst, src * 1024 + col, target * 1024 + col)


@cute.jit
def _scaled(
    src: cute.Tensor,
    dst: cute.Tensor,
    start: cutlass.Int64,
    end: cutlass.Int64,
    weight: cutlass.Float32,
):
    reg = cute.make_rmem_tensor(8, cutlass.BFloat16)
    cute.autovec_copy(_vector(src, start), reg)
    reg.store((reg.load().to(cutlass.Float32) * weight).to(cutlass.BFloat16))
    cute.autovec_copy(reg, _vector(dst, end))


@cute.kernel
def _scale_output(
    src: cute.Tensor, weights: cute.Tensor, dst: cute.Tensor, tokens: cutlass.Int32
):
    # The provider benchmark already computed the weights in PyTorch.
    row = cute.arch.block_idx()[0]
    tid = cute.arch.thread_idx()[0]
    offset = cutlass.Int64(row) * 1024 + tid * 8
    _scaled(src, dst, offset, offset, weights[(tid // 16) * tokens + row])


@cute.kernel
def _correct(
    src: cute.Tensor,
    basis: cute.Tensor,
    denominator: cute.Tensor,
    sinks: cute.Tensor,
    dst: cute.Tensor,
    tokens: cutlass.Int32,
    prefix: cutlass.Int32,
    heads: cutlass.Constexpr[int],
):
    tid = cute.arch.thread_idx()[0]
    row = cute.arch.block_idx()[0] * 8 + tid // 16
    col = (tid % 16) * 8
    end = cutlass.Int64(row) * 128 + col
    if row < dst.shape[0]:
        t = row // heads
        if t < tokens:
            h = row % heads
            pos = cutlass.select_(
                t >= tokens - prefix, t - (tokens - prefix), t + prefix
            )
            state = h * tokens + pos
            log_mass = (
                cute.math.log(denominator[state]) + basis[state] * 0.6931471805599453
            )
            weight = 1.0 / (1.0 + cute.math.exp(sinks[h] - log_mass))
            start = (cutlass.Int64(pos) * heads + h) * 128 + col
            _scaled(src, dst, start, end, weight)
        else:
            zero = cute.make_rmem_tensor(8, cutlass.BFloat16)
            zero.fill(cutlass.BFloat16(0))
            cute.autovec_copy(zero, _vector(dst, end))


def _run(kernel, grid, args, constants=()):
    launch(
        kernel, grid, 128, args, constants, module="sol_attn2_io", key_files=(__file__,)
    )


def pack_qkv(q, k, v):
    """Pack contiguous [rows, 64/8/8, 128] BF16 shards in destination-rank order."""
    rows = q.shape[0]
    send = q.new_empty((8 * rows, 10, 128))
    _run(_pack_qkv, (rows * 8, 1), (q, k, v, send, rows))
    return send


def restore_output(recv):
    """Transpose the received rank blocks to contiguous token-major order."""
    rows = recv.shape[0] // 8
    dst = recv.new_empty((rows, 64, 128))
    _run(_restore_output, (rows, 8), (recv, dst, rows))
    return dst


def scale_output(src, weights, dst):
    """Apply the reference provider's [T, 8] FP32 weights to its BF16 output."""
    # log_mass.T - sinks typically has unit token stride.
    _run(
        _scale_output,
        (len(src), 1),
        (src, weights.T.contiguous().view(-1), dst, len(src)),
    )


def apply_sinks(output, basis, denominator, sinks, prefix, padded_tokens):
    tokens, heads, _ = output.shape
    with torch.cuda.device(output.device):
        # The public API accepts contiguous views with an unaligned storage offset.
        if output.data_ptr() % 16:
            output = output.clone()
        result = output.new_empty((padded_tokens, heads, 128))
        _run(
            _correct,
            ((padded_tokens * heads + 7) // 8, 1),
            (
                output.view(-1, 128),
                basis.view(-1),
                denominator.view(-1),
                sinks,
                result.view(-1, 128),
                tokens,
                prefix,
            ),
            (heads,),
        )
        return result
