# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Quantize BF16 activations and stage routing in one launch.

One kernel replaces the Torch chain of ``stage_mega_moe_inputs`` for the safe
per-token E4M3 path: row absmax, scale, E4M3 payload (optionally in the NVFP4
K order), the four-column scale wire, the routing copies and the ``-1`` tail
of the routing ids. Every byte it writes equals what the Torch path writes for
finite and infinite inputs; rows that hold a NaN are outside the contract.

Rows whose scale lies in ``[2**-64, 2**64]`` (and all-zero rows) divide with a
per-row reciprocal and an FMA-corrected quotient, which rounds to the same
E4M3 byte as the reference division for every BF16 value of such a row. All
other rows run the reference arithmetic of ``safe_quantize`` unchanged.

With an expert range ``[begin, end)`` the routing copy also maps the ids to
a rank-local session's experts: ``id - begin`` inside the range, ``-1`` (a
masked route) outside it. The range is a compile-time constant.

Compilation is cached by hidden width, top-k, K order, expert range and device;
token count and workspace capacity are launch-time sizes.
"""

import warnings
from typing import Any

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64
from cutlass._mlir.dialects import llvm

from .safe_quantize import (
    _E4M3_MAX,
    _FP32_MAX,
    _LEGACY_EPS,
    _MIN_AMAX,
    _TINY_AMAX,
    _div_rn,
    _mul_rn,
    quantize_from_amax,
)

_THREADS = 256
_WARPS = _THREADS // 32
_QUAD = 4  # hidden columns per 64-bit load and per 32-bit store
_MAX_HIDDEN = 16384  # 16 loaded 64-bit words per thread stay in registers
_FAST_SCALE_MIN = 2.0**-64
_FAST_SCALE_MAX = 2.0**64
_KPERM_CHOICES = (0, 32, 64)
# Staging argument order: hidden states, weights, ids, then the four workspace
# planes. The alignments are what the 64-bit loads and 32-bit stores assume.
_DTYPES = (
    torch.bfloat16,
    torch.float32,
    torch.int64,
    torch.float8_e4m3fn,
    torch.float32,
    torch.int64,
    torch.float32,
)
_ALIGNMENTS = (8, 4, 8, 4, 4, 8, 4)

# One column: q0 = x * rcp, then q = q0 - (q0 * scale - x) * rcp. The explicit
# rounding modes keep ptxas from contracting or reordering the sequence.
_LANE = (
    "mov.b32 x, b{0}; mul.rn.f32 q{0}, x, $3; neg.f32 x, x; "
    "fma.rn.f32 x, q{0}, $4, x; fma.rn.f32 q{0}, x, n, q{0}; "
)
_QUAD_ASM = (
    "{ .reg .b32 b0, b1, b2, b3; .reg .f32 x, n, q0, q1, q2, q3; "
    ".reg .b16 lo, hi; neg.f32 n, $3; "
    "shl.b32 b0, $1, 16; and.b32 b1, $1, 0xffff0000; "
    "shl.b32 b2, $2, 16; and.b32 b3, $2, 0xffff0000; "
    + "".join(_LANE.format(lane) for lane in range(_QUAD))
    + "cvt.rn.satfinite.e4m3x2.f32 lo, q1, q0; "
    "cvt.rn.satfinite.e4m3x2.f32 hi, q3, q2; mov.b32 $0, {lo, hi}; }"
)


@cute.jit
def _magnitude(word: Int64):
    """Largest 15-bit magnitude field of the four BF16 columns in ``word``."""
    lo = word.to(Int32)
    hi = (word >> 32).to(Int32)
    return cutlass.max(
        lo & 0x7FFF, (lo >> 16) & 0x7FFF, hi & 0x7FFF, (hi >> 16) & 0x7FFF
    )


@cute.jit
def _quantize_quad(word: Int64, rcp: Float32, scale: Float32):
    """Four E4M3 bytes of the four BF16 columns in ``word`` divided by scale."""
    return Int32(
        llvm.inline_asm(
            Int32.mlir_type,
            [
                word.to(Int32).ir_value(),
                (word >> 32).to(Int32).ir_value(),
                rcp.ir_value(),
                scale.ir_value(),
            ],
            _QUAD_ASM,
            "=r,r,r,f,f",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


class _FusedStage:
    def __init__(
        self,
        hidden: int,
        top_k: int,
        kperm: int,
        expert_range: tuple[int, int] | None = None,
    ):
        self.top_k = top_k
        self.expert_range = expert_range
        self.quads = hidden // _QUAD
        # Thread t handles quads t, t + 256, ... of its row: ``full`` of them
        # in every thread and one more in the first ``tail`` threads.
        self.full, self.tail = divmod(self.quads, _THREADS)
        self.chunk = kperm // _QUAD  # quads per permuted K chunk, 0 = natural

    @cute.jit
    def __call__(
        self,
        hidden_states: cute.Tensor,
        topk_weights: cute.Tensor,
        topk_ids: cute.Tensor,
        x_fp8: cute.Tensor,
        x_sf: cute.Tensor,
        topk_idx_out: cute.Tensor,
        topk_weights_out: cute.Tensor,
        stream,
    ):
        # Block b quantizes row b if it exists and writes up to 256 entries
        # of the routing plane, so the grid is the larger of the two counts.
        rows = Int64(cute.size(hidden_states, mode=[0]))
        plane = Int64(cute.size(x_fp8, mode=[0])) * Int64(self.top_k)
        self.kernel(
            hidden_states,
            topk_weights,
            topk_ids,
            x_fp8,
            x_sf,
            topk_idx_out,
            topk_weights_out,
        ).launch(
            grid=(cutlass.max(rows, (plane + _THREADS - 1) // _THREADS), 1, 1),
            block=(_THREADS, 1, 1),
            stream=stream,
        )

    @cute.jit
    def _row_words(self, tensor: cute.Tensor, row: Int64, dtype):
        """View one row as ``quads`` machine words (alignment checked by host)."""
        ptr = tensor.iterator
        width = dtype.width // 8
        return cute.make_tensor(
            cute.make_ptr(
                dtype,
                ptr.toint() + row * Int64(self.quads * width),
                ptr.memspace,
                assumed_align=width,
            ),
            cute.make_layout((self.quads,)),
        )

    @cute.kernel
    def kernel(
        self,
        hidden_states: cute.Tensor,
        topk_weights: cute.Tensor,
        topk_ids: cute.Tensor,
        x_fp8: cute.Tensor,
        x_sf: cute.Tensor,
        topk_idx_out: cute.Tensor,
        topk_weights_out: cute.Tensor,
    ):
        tid, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        rows = Int64(cute.size(hidden_states, mode=[0]))
        row = Int64(block)
        if row < rows:
            source = self._row_words(hidden_states, row, Int64)
            target = self._row_words(x_fp8, row, Int32)
            # NVFP4 K order moves whole quads inside a chunk: payload quad w
            # holds source quad (w % 4) * (chunk // 4) + w // 4. A chunk
            # divides the block, so the offset depends on the thread only.
            shift = Int32(0)
            if cutlass.const_expr(self.chunk != 0):
                w = tid % self.chunk
                shift = (w % 4) * (self.chunk // 4) + w // 4 - w

            # Load the thread's source words once; they stay in registers for
            # the store. Threads past the row end hold a zero word.
            kept = cute.make_rmem_tensor((self.full + 1,), Int64)
            for turn in cutlass.range_constexpr(self.full):
                kept[turn] = source[tid + turn * _THREADS + shift]
            kept[self.full] = Int64(0)
            if tid < self.tail:
                kept[self.full] = source[tid + self.full * _THREADS + shift]

            # BF16 magnitudes order like their low 15 bits, so the row absmax
            # is an integer maximum and its FP32 pattern is that field << 16.
            peak = Int32(0)
            for turn in cutlass.range_constexpr(self.full + 1):
                peak = cutlass.max(peak, _magnitude(kept[turn]))
            for bit in cutlass.range_constexpr(5):
                peak = cutlass.max(
                    peak, cute.arch.shuffle_sync_bfly(peak, offset=1 << bit)
                )
            shared = cutlass.utils.SmemAllocator().allocate_tensor(
                Int32, cute.make_layout((_WARPS,)), byte_alignment=4
            )
            if tid % 32 == 0:
                shared[tid // 32] = peak
            cute.arch.sync_threads()
            for warp in cutlass.range_constexpr(_WARPS):
                peak = cutlass.max(peak, shared[warp])
            amax = Float32(llvm.bitcast(Float32.mlir_type, (peak << 16).ir_value()))

            # Scale arithmetic of safe_quantize, statement for statement.
            scale = _mul_rn(amax, Float32(1.0 / _E4M3_MAX))
            if scale < Float32(_LEGACY_EPS):
                scale = Float32(_LEGACY_EPS)
            tiny = (amax > Float32(0.0)) & (amax < Float32(_TINY_AMAX))
            gain = Float32(0.0)
            if tiny:
                safe_amax = amax
                if safe_amax < Float32(_MIN_AMAX):
                    safe_amax = Float32(_MIN_AMAX)
                gain = _div_rn(Float32(_E4M3_MAX), safe_amax)
                if gain > Float32(_FP32_MAX):
                    gain = Float32(_FP32_MAX)
                scale = _div_rn(Float32(1.0), gain)
            if tid < 4:
                x_sf[row, tid] = scale

            if (peak == 0) | (
                (scale >= Float32(_FAST_SCALE_MIN))
                & (scale <= Float32(_FAST_SCALE_MAX))
            ):
                rcp = _div_rn(Float32(1.0), scale)
                for turn in cutlass.range_constexpr(self.full):
                    target[tid + turn * _THREADS] = _quantize_quad(
                        kept[turn], rcp, scale
                    )
                if tid < self.tail:
                    target[tid + self.full * _THREADS] = _quantize_quad(
                        kept[self.full], rcp, scale
                    )
            else:
                # Tiny, huge and non-finite rows: the reference statements,
                # one element per iteration so the division exists once.
                for element in cutlass.range((self.full + 1) * _QUAD, unroll=1):
                    quad = tid + (element // _QUAD) * _THREADS
                    if quad < self.quads:
                        column = quad * _QUAD + element % _QUAD
                        source_column = column + shift * _QUAD
                        value = hidden_states[row, source_column].to(Float32)
                        scaled = Float32(0.0)
                        if tiny:
                            scaled = _mul_rn(value, gain)
                        else:
                            scaled = _div_rn(value, scale)
                        x_fp8[row, column] = scaled.to(cutlass.Float8E4M3FN)

        # Routing plane. Every launch masks the whole capacity tail: captured
        # graphs of other batch sizes replay without any host bookkeeping.
        index = Int64(block) * Int64(_THREADS) + Int64(tid)
        if index < Int64(cute.size(x_fp8, mode=[0])) * Int64(self.top_k):
            token = index // Int64(self.top_k)
            slot = index % Int64(self.top_k)
            if token < rows:
                if cutlass.const_expr(self.expert_range is not None):
                    begin, end = self.expert_range
                    expert = topk_ids[token, slot]
                    if (expert >= Int64(begin)) & (expert < Int64(end)):
                        topk_idx_out[token, slot] = expert - Int64(begin)
                    else:
                        topk_idx_out[token, slot] = Int64(-1)
                else:
                    topk_idx_out[token, slot] = topk_ids[token, slot]
                topk_weights_out[token, slot] = topk_weights[token, slot]
            else:
                topk_idx_out[token, slot] = Int64(-1)


def _compile(hidden: int, top_k: int, kperm: int, expert_range: tuple[int, int] | None):
    tokens = cute.sym_int()
    capacity = cute.sym_int()
    planes = (
        (cutlass.BFloat16, tokens, hidden),
        (Float32, tokens, top_k),
        (Int64, tokens, top_k),
        (cutlass.Float8E4M3FN, capacity, hidden),
        (Float32, capacity, 4),
        (Int64, capacity, top_k),
        (Float32, capacity, top_k),
    )
    return cute.compile(
        _FusedStage(hidden, top_k, kperm, expert_range),
        *(
            cute.runtime.make_fake_compact_tensor(
                dtype, (rows, cols), stride_order=(1, 0), assumed_align=align
            )
            for (dtype, rows, cols), align in zip(planes, _ALIGNMENTS, strict=True)
        ),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


# (hidden, top_k, kperm, expert range, device index) -> compiled kernel, or
# None after a failed build (the Torch path then serves that key for the
# process lifetime).
_KERNELS: dict[tuple[Any, ...], Any] = {}


def _launch(key: tuple[Any, ...], tensors: tuple) -> bool:
    """Launch on the current device and stream; build the kernel on first use."""
    if key in _KERNELS:
        kernel = _KERNELS[key]
        if kernel is not None:
            kernel(*tensors)
        return kernel is not None
    if torch.cuda.is_current_stream_capturing():
        return False  # a cache miss cannot compile inside capture
    try:
        # Build the Torch path's quantizer too: a later captured call that
        # falls back must find it warm, as it does without this kernel.
        device = tensors[0].device
        quantize_from_amax(
            torch.zeros((1, key[0]), dtype=torch.float32, device=device),
            torch.zeros((1, 1), dtype=torch.float32, device=device),
        )
        kernel = _compile(*key[:4])
        kernel(*tensors)
    except Exception as error:  # keep serving through the Torch path
        _KERNELS[key] = None
        warnings.warn(
            f"fused SM90 staging is disabled for hidden={key[0]}, "
            f"top_k={key[1]}, kperm={key[2]}, expert_range={key[3]}: {error!r}",
            RuntimeWarning,
            stacklevel=3,
        )
        return False
    _KERNELS[key] = kernel
    return True


def fused_stage(
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    x_fp8: torch.Tensor,
    x_sf: torch.Tensor,
    topk_idx_out: torch.Tensor,
    topk_weights_out: torch.Tensor,
    *,
    payload_kperm: int = 0,
    expert_range: tuple[int, int] | None = None,
) -> bool:
    """Stage supported CUDA layouts; return False for the Torch fallback.

    False means the caller's Torch path must run: for layouts the kernel does
    not take, an empty batch, a first use inside CUDA graph capture and a
    kernel that failed to build. Unsupported layouts are never an error here.
    """
    if hidden_states.ndim != 2 or topk_ids.ndim != 2 or x_fp8.ndim != 2:
        return False
    rows, hidden = hidden_states.shape
    top_k = topk_ids.shape[1]
    capacity = x_fp8.shape[0]
    device = hidden_states.get_device()
    if (
        type(payload_kperm) is not int
        or payload_kperm not in _KPERM_CHOICES
        or not 0 < rows <= capacity
        or top_k == 0
        or not 0 < hidden <= _MAX_HIDDEN
        or hidden % (payload_kperm or _QUAD)
        or device < 0
    ):
        return False
    live, whole = (rows, top_k), (capacity, top_k)
    tensors = (
        hidden_states,
        topk_weights,
        topk_ids,
        x_fp8,
        x_sf,
        topk_idx_out,
        topk_weights_out,
    )
    spans = []
    for tensor, shape, dtype, align in zip(
        tensors,
        ((rows, hidden), live, live, (capacity, hidden), (capacity, 4), whole, whole),
        _DTYPES,
        _ALIGNMENTS,
        strict=True,
    ):
        begin = tensor.data_ptr()
        if (
            tensor.shape != shape
            or tensor.dtype != dtype
            or tensor.get_device() != device
            or not tensor.is_contiguous()
            or begin % align
        ):
            return False
        spans.append((begin, begin + tensor.nbytes))
    # The Torch copies run in sequence; one concurrent kernel must not see a
    # workspace plane that overlaps another tensor (neighbours by address).
    spans.sort()
    for index in range(len(spans) - 1):
        if spans[index][1] > spans[index + 1][0]:
            return False

    with torch.cuda.device(device):
        return _launch((hidden, top_k, payload_kperm, expert_range, device), tensors)


__all__ = ["fused_stage"]
