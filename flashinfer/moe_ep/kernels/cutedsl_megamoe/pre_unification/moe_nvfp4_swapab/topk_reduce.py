# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Device combine reduce: collapse per-(token, topk) fc2 cells into one row.

The combine step writes one fc2 output per ``(token, topk)`` cell; this reduces
over the topk axis into the token-centric ``(token, hidden)`` output. The wire
format is described by ``CombineFormat``:

    bf16          -- no staging: bf16 terms reduced directly.
    32e4m3xe8m0   -- MXFP8: fp8 e4m3 data + per-32 e8m0 (power-of-2) scale.
    16e2m1xbf16   -- fp4 e2m1 data + per-16 bf16 amax (one level, no global);
                     dequant per element x = fp4 * (amax * (1 / 6)).

Task partition: each worker owns one ``(token, hidden_tile)`` and loops topk; the
flat worker index decodes into ``(token_idx, hidden_tile_idx)`` via a constant
divide by ``hidden_tiles``. The per-block scale is broadcast to a logical
per-hidden view (stride 0) so it tiles by the same worker index as the data. The
activation load stays in the topk loop (too large to hoist); the small scale and
score loads are hoisted ahead of the loop when topk is small.
"""

import os
from typing import ClassVar, Optional, Tuple, Union

import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
from cutlass.cutlass_dsl import Float32, Int32, Int64, T
from cutlass._mlir.dialects import llvm

from cutlass.cute.typing import AddressSpace

from ..common.megamoe_constants import Nvfp4E2M1RcpLimit
from ..comm.token_comm import CombineFormat


@cute.jit
def mark_alignment(tensor: cute.Tensor, byte_alignment: int) -> cute.Tensor:
    pointer = tensor.iterator
    return cute.make_tensor(
        cute.make_ptr(
            pointer.dtype,
            pointer.toint(),
            pointer.memspace,
            assumed_align=byte_alignment,
        ),
        tensor.layout,
    )


# ---------------------------------------------------------------------------
# fp4 (e2m1) -> fp32 register decode.
#
# Blackwell has no e2m1->f32 upconvert: the framework's ``term.load().to(f32)``
# lowers to an ALU subnormal-normalization path (~60% DRAM SOL). Both helpers
# below force a table-driven decode instead; ``e2m1_reg`` (N e2m1 codes, N % 8
# == 0) is read as packed b32 words and N fp32 values are written into
# ``fp32_reg`` in code order. The 16 e2m1 values are exact in fp32, so the two
# decoders are bit-for-bit identical (cross-check the optimal one against the
# cvt one over all 16 codes).
# ---------------------------------------------------------------------------


@cute.jit
def cvt_e2m1_to_fp32_cvt_ptx(e2m1_reg: cute.Tensor, fp32_reg: cute.Tensor) -> None:
    """Decode via the e2m1->f16 HW cvt (``cvt.rn.f16x2.e2m1x2``) then widen f16->f32.

    Safe baseline: the per-pair ``cvt`` instruction is itself a two-op hardware sequence, so
    the e2m1->f16 step already avoids ALU normalization; f16->f32 is one cheap
    ``cvt.f32.f16`` per element.
    """
    src_words = cute.recast_tensor(e2m1_reg, Int32)  # (N,) e2m1 -> (N/8,) b32
    for w in cutlass.range_constexpr(cute.size(src_words)):
        res = llvm.inline_asm(
            llvm.StructType.get_literal([T.f32()] * 8),
            [src_words[w].ir_value()],
            "{\n"
            "  .reg .b8  b0, b1, b2, b3;\n"
            "  .reg .b32 p0, p1, p2, p3;\n"
            "  .reg .b16 c0, d0, c1, d1, c2, d2, c3, d3;\n"
            "  mov.b32 {b0, b1, b2, b3}, $8;\n"
            "  cvt.rn.f16x2.e2m1x2 p0, b0;\n"
            "  cvt.rn.f16x2.e2m1x2 p1, b1;\n"
            "  cvt.rn.f16x2.e2m1x2 p2, b2;\n"
            "  cvt.rn.f16x2.e2m1x2 p3, b3;\n"
            "  mov.b32 {c0, d0}, p0;\n"
            "  mov.b32 {c1, d1}, p1;\n"
            "  mov.b32 {c2, d2}, p2;\n"
            "  mov.b32 {c3, d3}, p3;\n"
            "  cvt.f32.f16 $0, c0;\n"
            "  cvt.f32.f16 $1, d0;\n"
            "  cvt.f32.f16 $2, c1;\n"
            "  cvt.f32.f16 $3, d1;\n"
            "  cvt.f32.f16 $4, c2;\n"
            "  cvt.f32.f16 $5, d2;\n"
            "  cvt.f32.f16 $6, c3;\n"
            "  cvt.f32.f16 $7, d3;\n"
            "}",
            "=f,=f,=f,=f,=f,=f,=f,=f,r",
            has_side_effects=False,
        )
        for i in cutlass.range_constexpr(8):
            fp32_reg[w * 8 + i] = Float32(llvm.extractvalue(T.f32(), res, [i]))


@cute.jit
def cvt_e2m1_to_fp32_optimal_ptx(e2m1_reg: cute.Tensor, fp32_reg: cute.Tensor) -> None:
    """Decode via a register-resident bf16 LUT + byte permutes, landing fp32 directly.

    The 8 e2m1 magnitudes ``{0,.5,1,1.5,2,3,4,6}`` are exact bf16, so a byte permute
    byte-gather of the per-magnitude hi/lo bytes builds the bf16; ``fp32 =
    bf16 << 16`` makes the widen free. Sign (nibble bit3) is spread to the 4
    output-byte MSBs with one ``prmt`` of ``{word<<4, word}`` (selector 0x5140),
    avoiding the non-uniform shift the 4-bit-vs-8-bit stride would otherwise need.
    """
    src_words = cute.recast_tensor(e2m1_reg, Int32)  # (N,) e2m1 -> (N/8,) b32
    dst_words = cute.recast_tensor(fp32_reg, Int32)  # write fp32 bit patterns
    for w in cutlass.range_constexpr(cute.size(src_words)):
        res = llvm.inline_asm(
            llvm.StructType.get_literal([T.i32()] * 8),
            [src_words[w].ir_value()],
            "{\n"
            "  .reg .b32 ha, hb, la, lb, inh, wl, ih, il, hl, ll, hh, lh, sl, sh, p0, p1, p2, p3;\n"
            "  mov.b32 ha, 0x3F3F3F00;\n"  # hi byte LUT, magnitudes 0..3
            "  mov.b32 hb, 0x40404040;\n"  # hi byte LUT, magnitudes 4..7
            "  mov.b32 la, 0xC0800000;\n"  # lo byte LUT, magnitudes 0..3
            "  mov.b32 lb, 0xC0804000;\n"  # lo byte LUT, magnitudes 4..7
            "  shr.b32 inh, $8, 16;\n"  # high 4 elements -> low 16 bits
            "  and.b32 il, $8, 0x00007777;\n"  # low 4 magnitude indices (clear sign)
            "  and.b32 ih, inh, 0x00007777;\n"  # high 4 magnitude indices
            "  prmt.b32 hl, ha, hb, il;\n"  # hi bytes for e0..e3
            "  prmt.b32 ll, la, lb, il;\n"  # lo bytes for e0..e3
            "  prmt.b32 hh, ha, hb, ih;\n"  # hi bytes for e4..e7
            "  prmt.b32 lh, la, lb, ih;\n"  # lo bytes for e4..e7
            "  shl.b32 wl, $8, 4;\n"
            "  prmt.b32 sl, wl, $8, 0x5140;\n"  # gather s0..s3 to byte MSBs
            "  and.b32 sl, sl, 0x80808080;\n"
            "  or.b32  hl, hl, sl;\n"
            "  shl.b32 wl, inh, 4;\n"
            "  prmt.b32 sh, wl, inh, 0x5140;\n"  # gather s4..s7 to byte MSBs
            "  and.b32 sh, sh, 0x80808080;\n"
            "  or.b32  hh, hh, sh;\n"
            "  prmt.b32 p0, ll, hl, 0x5140;\n"  # {bf16(e0), bf16(e1)}
            "  prmt.b32 p1, ll, hl, 0x7362;\n"  # {bf16(e2), bf16(e3)}
            "  prmt.b32 p2, lh, hh, 0x5140;\n"  # {bf16(e4), bf16(e5)}
            "  prmt.b32 p3, lh, hh, 0x7362;\n"  # {bf16(e6), bf16(e7)}
            "  shl.b32 $0, p0, 16;\n"
            "  and.b32 $1, p0, 0xFFFF0000;\n"
            "  shl.b32 $2, p1, 16;\n"
            "  and.b32 $3, p1, 0xFFFF0000;\n"
            "  shl.b32 $4, p2, 16;\n"
            "  and.b32 $5, p2, 0xFFFF0000;\n"
            "  shl.b32 $6, p3, 16;\n"
            "  and.b32 $7, p3, 0xFFFF0000;\n"
            "}",
            "=r,=r,=r,=r,=r,=r,=r,=r,r",
            has_side_effects=False,
        )
        for i in cutlass.range_constexpr(8):
            dst_words[w * 8 + i] = Int32(llvm.extractvalue(T.i32(), res, [i]))


def _mixed_add_bf16_asm(n: int):
    """PTX + constraint string for ``add_bf16_into_f32_ptx`` (plain Python: the
    DSL stages ``for`` loops inside ``@cute.jit`` bodies, so text is built here).

    Operand numbering: ``$0..$n-1`` f32 outputs, ``$n..$2n-1`` f32 accumulator
    inputs, ``$2n..$2n+n/2-1`` packed bf16x2 words.
    """
    nw = n // 2
    body = ["{", "  .reg .b16 lo, hi;"]
    for w in range(nw):
        body.append(f"  mov.b32 {{lo, hi}}, ${2 * n + w};")
        body.append(f"  add.rn.f32.bf16 ${2 * w}, lo, ${n + 2 * w};")
        body.append(f"  add.rn.f32.bf16 ${2 * w + 1}, hi, ${n + 2 * w + 1};")
    body.append("}")
    return "\n".join(body), ",".join(["=f"] * n + ["f"] * n + ["r"] * nw)


@cute.jit
def add_bf16_into_f32_ptx(term: cute.Tensor, acc: cute.Tensor, n: int) -> None:
    # ``acc[i] += term[i]`` for N bf16 terms via ``add.rn.f32.bf16`` (sm_100+).
    words = cute.recast_tensor(term, Int32)  # (N,) bf16 -> (N/2,) b32
    asm, constraints = _mixed_add_bf16_asm(n)
    operands = []
    for i in cutlass.range_constexpr(n):
        operands.append(acc[i].ir_value())
    for w in cutlass.range_constexpr(n // 2):
        operands.append(words[w].ir_value())
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * n),
        operands,
        asm,
        constraints,
        has_side_effects=False,
    )
    for i in cutlass.range_constexpr(n):
        acc[i] = Float32(llvm.extractvalue(T.f32(), res, [i]))


class TopkReduce:
    """Combine reduce for a fixed ``(hidden, num_topk, combine_format)``.

    ``__init__`` pins the static shape and format (and the derived launch
    geometry); ``__call__`` (a ``@cute.jit`` launcher) sizes a 1D grid from the
    runtime token count and dispatches the format's kernel. The caller owns the
    torch->cute conversion and the ``cute.compile`` / ``aot_compile``.

    ``persistent=True`` (opt in; default off and the static path below is
    untouched) swaps the one-worker-per-thread grid for a fixed
    ``ctas_per_sm * num_sms`` grid that pulls work from an L2-resident int32
    counter; ``ctas_per_sm`` defaults to the launch bound (``min_blocks_per_mp``),
    i.e. exactly one guaranteed-resident wave. The static grid is ``ceil(tokens * hidden_tiles / 128)``, so it
    tracks whatever token extent the caller hands in -- which for a MegaMoE
    workspace is the CAPACITY, making a 256-token decode pay the 4096-token
    launch. The persistent form reads the token count from device memory
    instead, so one launch geometry -- and one captured CUDA graph -- covers
    every token count.
    """

    _threads: ClassVar[int] = 128
    # Persistent scheduler work-unit granularity: one warp's worth of workers.
    # Warp- (not CTA-) granular so the work-id broadcast is a shuffle instead of
    # SMEM + two __syncthreads per fetch, and so one slow warp cannot stall its
    # CTA siblings.
    _Lanes: ClassVar[int] = 32
    # Per-thread vector width in bytes for the data-plane load: ONE load per
    # (thread, topk) term, at most 128 bits. 16 B is the widest -- there is no
    # two-load emulation of a 256-bit slice. Elements per worker follow from
    # this and the wire format, capped at the scale block so every worker still
    # reads exactly one scale entry:
    #   16 B: bf16 8 elems (one 128-bit load / one 128-bit store)
    #         e4m3 16 elems (one 128-bit load / two 128-bit stores: the bf16 result is 32 B)
    #         e2m1 16 elems (capped by its 16-wide scale block -> 64-bit load / two 128-bit stores)
    #    8 B: bf16 4, e4m3 8, e2m1 16 (64-bit load)
    #
    # Default (vector_bytes=None): 8 B on the static path, 16 B on the
    # persistent path -- the measurements are in __init__ next to the choice.
    _vector_bytes_allowed: ClassVar[Tuple[int, ...]] = (8, 16)
    # bf16 plain-sum path on sm_100+: accumulate with add.rn.f32.bf16 (no
    # bf16->f32 cvt). Bit-identical to the convert-then-add form.
    _bf16_mixed_add: ClassVar[bool] = True
    # topk count at/below which the scale + score loads are hoisted ahead of the
    # topk loop (small enough to not bloat registers; a CTA-broadcast read).
    _prefetch_limit: ClassVar[int] = 16

    def __init__(
        self,
        hidden: int,
        num_topk: int,
        combine_format: CombineFormat,
        *,
        sm_arch: Optional[str] = None,
        num_experts: Optional[int] = None,
        vector_bytes: Optional[int] = None,
        min_blocks_per_mp: Optional[int] = None,
        persistent: bool = False,
        ctas_per_sm: Optional[int] = None,  # persistent grid per SM; None = min_blocks_per_mp
        num_sms: Optional[int] = None,
        max_fetch: int = 8,
        fetch_rounds: int = 4,
        batch_invariant: bool = False,
        num_remote_nodes: int = 0,
        ranks_per_node: int = 1,
        num_experts_per_rank: int = 1,
        combine_slot_indexed: bool = False,
        f4cvt_use_manual: bool = False,
        dprob_cols: int = 0,
        # "sequential" sums in top-k order. "four_chain" (SM90 static BF16
        # reduction of unweighted terms only) accumulates term k in chain
        # k % 4 and combines the chains once at the end, for ILP.
        sum_order: str = "sequential",
    ) -> None:
        if sum_order not in ("four_chain", "sequential"):
            raise ValueError("sum_order must be four_chain or sequential")
        self.sum_order = sum_order
        self.dprob_cols = dprob_cols
        self.hidden = int(hidden)
        self.num_remote_nodes = int(num_remote_nodes)
        self.ranks_per_node = int(ranks_per_node)
        self.num_experts_per_rank = int(num_experts_per_rank)
        self.combine_slot_indexed = bool(combine_slot_indexed)
        self.f4cvt_use_manual = bool(f4cvt_use_manual)
        if self.num_remote_nodes < 0:
            raise ValueError("num_remote_nodes must be non-negative")
        if persistent and self.num_remote_nodes:
            raise ValueError("Persistent reduction requires local combine.")
        if self.num_remote_nodes:
            if vector_bytes not in (None, 16):
                raise ValueError("Internode BF16 reduction requires vector_bytes=16.")
            vector_bytes = 16
        self.batch_invariant = batch_invariant
        self.num_topk = int(num_topk)
        self.num_experts = None if num_experts is None else int(num_experts)
        self.combine_format = combine_format
        # ``sm_arch=None`` means "Blackwell or newer", the greenfield default.
        # SM90 has no packed f32x2 math, so the Hopper MegaMoE kernel passes its
        # arch explicitly and gets the scalar form of _fma/_fmul below.
        self.sm_arch = sm_arch
        self.use_scalar_math = False
        if sm_arch is not None:
            arch_code = sm_arch.removeprefix("sm_")
            if arch_code[-1:] in ("a", "f"):
                arch_code = arch_code[:-1]
            if not sm_arch.startswith("sm_") or not arch_code.isdigit():
                raise ValueError(f"sm_arch must have the form 'sm_XX', got {sm_arch!r}.")
            arch_number = int(arch_code)
            if arch_number < 90:
                raise ValueError(f"sm_arch must target SM90 or newer, got {sm_arch!r}.")
            self.use_scalar_math = arch_number < 100
        # Preserve the Hopper static routines and their 128-bit loads.
        # Explicit narrow vectors and newer execution modes retain their workers.
        self._use_sm90_static = (
            self.use_scalar_math
            and not persistent
            and not self.num_remote_nodes
            and not batch_invariant
            and vector_bytes in (None, 16)
            and (vector_bytes is not None or self.hidden % (128 // combine_format.act_dtype.width) == 0)
        )
        if self.use_scalar_math and combine_format.name != "bf16":
            if not (
                self._use_sm90_static
                and combine_format.act_dtype in (cutlass.Float8E4M3FN, cutlass.Float8E5M2)
                and combine_format.scale_dtype is cutlass.Float8E8M0FNU
                and combine_format.scale_block == 32
            ):
                raise ValueError(
                    f"sm_arch={sm_arch!r} does not support {combine_format.name!r} "
                    "with this reduction mode."
                )
        if vector_bytes is None:
            # Measured on B200 (CUPTI kernel spans, cold L2; 4096/6 and 7168/8,
            # bf16 / e4m3 / e2m1, T = 1..4096), us:
            #   * static is width-insensitive at large T (4096/6 T=4096: 39.9 /
            #     39.9 for 8 / 16 B; 7168/8 bf16 86.3 / 87.1) and narrower is
            #     better at small T because the grid has more CTAs (4096/6 T=8:
            #     2.40 / 2.42). 8 B is 24 registers and 100% theoretical
            #     occupancy; under ncu at T=4096 it matches the flashinfer
            #     PR#4819 reducer's geometry and time (42.9 vs 43.0 us, 78% of
            #     DRAM peak). e4m3 trades: 8 B is 0.3-0.5 faster at T <= 1000
            #     and 5.6% slower at T >= 2048.
            #   * persistent wants the wider vector. Its overhead is per work
            #     unit (one atomic fetch + shuffle per 32 workers, once
            #     T * hidden_tiles / 32 exceeds the seed round) and halving the
            #     width doubles the unit count: 4096/6 T=512 16.8 / 11.6 us for
            #     8 / 16 B; e4m3 7168/8 T=512 16.4 / 12.7.
            #   * e2m1 is capped at 16 elems by its scale block (64-bit load) either way.
            vector_bytes = 16 if persistent or self._use_sm90_static else 8
        if vector_bytes not in self._vector_bytes_allowed:
            raise ValueError(f"vector_bytes must be one of {self._vector_bytes_allowed}, got {vector_bytes}.")
        self.vector_bytes = int(vector_bytes)
        self.hidden_per_thread = self.vector_bytes * 8 // combine_format.act_dtype.width
        if combine_format.scale_block:
            self.hidden_per_thread = min(self.hidden_per_thread, combine_format.scale_block)
        # Launch bound (__launch_bounds__ min blocks per SM). Left to itself
        # ptxas trades loads-in-flight for occupancy and sinks the last topk
        # loads below the first adds -- a second exposed DRAM round trip that
        # was ~44% of stall samples at T=4096. Source-order hoisting does not
        # change that; the register budget does. Size the budget from what a
        # cell actually needs to have every load in flight at once: the fp32
        # accumulators, num_topk vector loads, and ~16 for addressing/loop
        # state. Verified in the generated code on B200: 6/6 at 4096/6 and 8/8 at 7168/8 for
        # every format. Latency: nvfp4 static 49.5 -> 41.6 us at T=4096.
        if min_blocks_per_mp is None:
            load_regs = self.hidden_per_thread * combine_format.act_dtype.width // 32
            regs_needed = self.hidden_per_thread + self.num_topk * load_regs + 16
            min_blocks_per_mp = max(4, min(8, 65536 // (128 * regs_needed)))
        self.min_blocks_per_mp = int(min_blocks_per_mp)
        # hidden must tile cleanly both into worker slices and into scale blocks.
        align = max(combine_format.scale_block or self.hidden_per_thread, self.hidden_per_thread)
        if self.hidden % align != 0:
            raise ValueError(
                f"hidden ({self.hidden}) must be divisible by max(scale_block, "
                f"hidden_per_thread) = {align} for combine_format {combine_format}."
            )
        self.hidden_tiles = self.hidden // self.hidden_per_thread
        # tail guard only needed when the worker count per token is not a whole
        # number of CTAs; prefetch only when topk is small enough to hoist.
        self.require_predicate = self.hidden_tiles % self._threads != 0
        self.prefetch = self.num_topk <= self._prefetch_limit

        # --- optional persistent scheduler (see the class docstring) ---
        self.persistent = bool(persistent)
        # Grid = ctas_per_sm x SMs. The default is the launch bound: exactly the
        # CTAs the register budget guarantees co-resident, so the fixed grid is
        # one full wave with no tail CTA queuing behind a finished one (the old
        # flat 8 x SMs at 69 registers fit only 7 per SM: 1.14 waves in ncu).
        # An explicit value is for experiments; the mega kernels do not set it.
        self.ctas_per_sm = int(ctas_per_sm) if ctas_per_sm is not None else self.min_blocks_per_mp
        self.max_fetch = int(max_fetch)
        self.fetch_rounds = int(fetch_rounds)
        if self.persistent:
            if self.ctas_per_sm < 1:
                raise ValueError(f"ctas_per_sm must be >= 1, got {self.ctas_per_sm}.")
            if self.max_fetch < 1:
                raise ValueError(f"max_fetch must be >= 1, got {self.max_fetch}.")
            if self.fetch_rounds < 1:
                raise ValueError(f"fetch_rounds must be >= 1, got {self.fetch_rounds}.")
            # Queried once here rather than per launch; callers that compile
            # without a device (aot_compile) must pass num_sms explicitly.
            # 0 / None both mean "ask the driver".
            self.num_sms = int(
                num_sms if num_sms else cutlass_utils.HardwareInfo().get_device_multiprocessor_count()
            )
            self.num_ctas = self.ctas_per_sm * self.num_sms
            self.warps_per_cta = self._threads // self._Lanes
        if self.sum_order == "four_chain" and not (
            self.use_scalar_math and not combine_format.is_quantized
            and self.num_topk <= 32 and not self.persistent
            and not self.num_remote_nodes and not self.batch_invariant
        ):
            raise ValueError(
                "sum_order='four_chain' requires SM90 static BF16 reduction "
                "with num_topk <= 32."
            )

    # -- arch-dispatched packed math -------------------------------------------

    _Float32Value = Union[Tuple[Float32, Float32], Float32]

    @cute.jit
    def _fma(self, lhs: _Float32Value, rhs: Float32, acc: _Float32Value) -> _Float32Value:
        """FP32 FMA with a scalar multiplier; packed on SM100+, scalar on SM90."""
        if cutlass.const_expr(self.batch_invariant):
            from flashinfer.moe_ep.batch_invariant.device import PackedF32

            return PackedF32.fma(lhs, (rhs, rhs), acc)
        if cutlass.const_expr(self.use_scalar_math):
            if cutlass.const_expr(hasattr(cute.math, "fma")):
                return cute.math.fma(lhs, rhs, acc)
            return Float32(
                llvm.inline_asm(
                    T.f32(),
                    [lhs.ir_value(), rhs.ir_value(), acc.ir_value()],
                    "fma.rn.f32 $0, $1, $2, $3;",
                    "=f,f,f,f",
                    has_side_effects=False,
                )
            )
        return cute.arch.fma_packed_f32x2(lhs, (rhs, rhs), acc)

    @cute.jit
    def _fmul(self, lhs: _Float32Value, rhs: Float32) -> _Float32Value:
        """FP32 multiply with a scalar multiplier; packed on SM100+, scalar on SM90."""
        if cutlass.const_expr(self.batch_invariant):
            from flashinfer.moe_ep.batch_invariant.device import PackedF32

            return PackedF32.mul(lhs, (rhs, rhs))
        if cutlass.const_expr(self.use_scalar_math):
            if cutlass.const_expr(hasattr(cute.math, "mul")):
                return cute.math.mul(lhs, rhs)
            return Float32(
                llvm.inline_asm(
                    T.f32(),
                    [lhs.ir_value(), rhs.ir_value()],
                    "mul.rn.f32 $0, $1, $2;",
                    "=f,f,f",
                    has_side_effects=False,
                )
            )
        return cute.arch.mul_packed_f32x2(lhs, (rhs, rhs))

    # -- launcher -------------------------------------------------------------

    @cute.jit
    def __call__(
        self,
        combine_quant: cute.Tensor,  # (token, topk, hidden)
        combine_sf: Optional[cute.Tensor],  # (token, topk, hidden)
        reduced_output: cute.Tensor,  # (token, hidden)
        topk_score: Optional[cute.Tensor],  # (token, topk)
        stream: cuda.CUstream,
        internode_combine: Optional[cute.Tensor] = None,
        combine_phase_snapshot: Optional[cute.Tensor] = None,
        topk_idx: Optional[cute.Tensor] = None,
        local_rank: Optional[Int32] = None,
        token_node_slot: Optional[cute.Tensor] = None,
        counters: Optional[cute.Tensor] = None,  # persistent only: int32 x1 work cursor, caller-zeroed per launch
        num_tokens_dev: Optional[cute.Tensor] = None,  # persistent only: int32 x1 in gmem
        *,
        topk_indices: Optional[cute.Tensor] = None,  # (token, topk); BF16 only, masks invalid routes
        slot_mask: Optional[cute.Tensor] = None,  # SM90 static: live rank-slot bits
        shared_term: Optional[cute.Tensor] = None,  # (token, hidden) shared-expert output
        shared_gate: Optional[cute.Tensor] = None,  # (token,) gate of shared_term
        shared_extra: Optional[cute.Tensor] = None,  # (token, hidden) ungated extra term
    ):
        """Launch the reduce.

        Persistent path only: the token count comes from device memory and
        nowhere else. Kernel parameters are frozen into a CUDA graph at
        capture, so a host scalar could never follow a per-replay token count;
        ``num_tokens_dev`` is one int32 in gmem that the caller writes and the
        kernel never modifies. The kernel clamps it to the output extent, so a
        stale or garbage value can never index past the workspace.
        """
        shared = shared_term is not None or shared_extra is not None
        sm90_static = (
            (
                self._use_sm90_static
                or (
                    self.use_scalar_math
                    and not self.persistent
                    and not self.num_remote_nodes
                    and not self.batch_invariant
                    and (topk_idx is not None or shared)
                )
            )
            and internode_combine is None
            and topk_indices is None
        )
        if cutlass.const_expr(
            self.sum_order == "four_chain"
            and (topk_score is not None or not sm90_static)
        ):
            raise ValueError(
                "sum_order='four_chain' requires unweighted SM90 static reduction"
            )
        if cutlass.const_expr(shared_gate is not None and shared_term is None):
            raise ValueError("A shared gate requires a shared MLP output")
        if cutlass.const_expr(shared and self.combine_format.is_quantized):
            raise ValueError("Shared output reduction currently requires BF16 combine")
        if cutlass.const_expr(sm90_static):
            if cutlass.const_expr(num_tokens_dev is not None):
                raise ValueError("num_tokens_dev requires persistent=True.")
            self._launch_sm90(
                combine_quant, combine_sf, reduced_output, topk_score, stream,
                slot_mask=slot_mask, topk_idx=topk_idx, shared_term=shared_term,
                shared_gate=shared_gate, shared_extra=shared_extra,
            )
            return
        if cutlass.const_expr(shared):
            raise ValueError("Shared output reduction requires the SM90 static path.")
        if cutlass.const_expr(slot_mask is not None):
            raise ValueError("slot_mask requires SM90 static reduction.")
        if cutlass.const_expr(internode_combine is not None):
            if cutlass.const_expr(self.persistent):
                raise ValueError("Persistent reduction does not accept internode partials.")
            if cutlass.const_expr(num_tokens_dev is not None):
                raise ValueError("num_tokens_dev requires persistent=True.")
            threads = self._threads
            total_workers = reduced_output.shape[0] * self.hidden_tiles
            grid = [(total_workers + threads - 1) // threads, 1, 1]
            block = [threads, 1, 1]
            combine_quant = cute.make_tensor(
                combine_quant.iterator,
                cute.make_layout(
                    (2, combine_quant.shape[1], self.num_topk, self.hidden),
                    stride=combine_quant.stride,
                ),
            )
            internode_combine = cute.make_tensor(
                internode_combine.iterator,
                cute.make_layout(
                    (
                        2,
                        self.num_remote_nodes,
                        internode_combine.shape[2],
                        self.hidden,
                    ),
                    stride=internode_combine.stride,
                ),
            )
            topk_idx = cute.make_tensor(
                topk_idx.iterator,
                cute.make_layout(
                    (topk_idx.shape[0], self.num_topk),
                    stride=topk_idx.stride,
                ),
            )
            if cutlass.const_expr(self.combine_slot_indexed):
                if cutlass.const_expr(token_node_slot is None):
                    raise ValueError(
                        "combine_slot_indexed requires token_node_slot"
                    )
                token_node_slot = cute.make_tensor(
                    token_node_slot.iterator,
                    cute.make_layout(
                        (self.num_remote_nodes, token_node_slot.shape[1]),
                        stride=token_node_slot.stride,
                    ),
                )
            else:
                token_node_slot = None
            reduced_output = cute.make_tensor(
                reduced_output.iterator,
                cute.make_layout((reduced_output.shape[0], self.hidden), stride=reduced_output.stride))
            if cutlass.const_expr(topk_score is not None):
                topk_score = cute.make_tensor(
                    topk_score.iterator,
                    cute.make_layout((topk_score.shape[0], self.num_topk), stride=topk_score.stride))

            self._reduce_bf16_internode(
                combine_quant,
                internode_combine,
                combine_phase_snapshot,
                topk_idx,
                topk_score,
                reduced_output,
                local_rank,
                token_node_slot,
            ).launch(grid=grid, block=block, stream=stream)
            return

        if cutlass.const_expr(topk_indices is not None):
            if cutlass.const_expr(self.num_experts is None or (self.combine_format.is_quantized and not self.batch_invariant)):
                raise ValueError("Masked combine requires a static expert count and BF16 or BI storage.")
        threads = self._threads
        if cutlass.const_expr(self.persistent):
            if cutlass.const_expr(counters is None or num_tokens_dev is None):
                raise ValueError(
                    "persistent=True requires both `counters` (one int32 in gmem, zeroed by "
                    "the caller before every launch) and `num_tokens_dev` (one int32 in gmem "
                    "holding the valid token count)."
                )
            grid = [self.num_ctas, 1, 1]
        else:
            if cutlass.const_expr(num_tokens_dev is not None):
                raise ValueError(
                    "num_tokens_dev requires persistent=True: the static reduce takes "
                    "its token count from the launch grid, which is host-side."
                )
            total_workers = reduced_output.shape[0] * self.hidden_tiles
            grid = [(total_workers + threads - 1) // threads, 1, 1]
        block = [threads, 1, 1]

        combine_quant = cute.make_tensor(
            combine_quant.iterator,
            cute.make_layout((combine_quant.shape[0], self.num_topk, self.hidden), stride=combine_quant.stride),
        )
        reduced_output = cute.make_tensor(
            reduced_output.iterator,
            cute.make_layout((reduced_output.shape[0], self.hidden), stride=reduced_output.stride),
        )
        if cutlass.const_expr(topk_score is not None):
            topk_score = cute.make_tensor(
                topk_score.iterator, cute.make_layout((topk_score.shape[0], self.num_topk), stride=topk_score.stride)
            )

        # The mega kernel hands sf in already as the depth-2 broadcast layout; a
        # plain (torch) sf is depth-1 and gets its hidden mode split into
        # (sf_vec, hidden/sf_vec):(0, s_h) so logical hidden h reads block h//sf_vec.
        # Hoisted above the bf16 dispatch so the persistent path can share it;
        # `is_quantized` is a constexpr, so the bf16 form still emits nothing.
        sf = None
        if cutlass.const_expr(self.combine_format.is_quantized):
            sf_vec = self.combine_format.scale_block
            if cutlass.const_expr(cute.depth(combine_sf.layout) >= 2):
                sf = cute.make_tensor(
                    combine_sf.iterator,
                    cute.make_layout(
                        (combine_sf.shape[0], self.num_topk, (sf_vec, self.hidden // sf_vec)), stride=combine_sf.stride
                    ),
                )
            else:
                sf = cute.make_tensor(
                    combine_sf.iterator,
                    cute.make_layout(
                        (combine_sf.shape[0], self.num_topk, (sf_vec, self.hidden // sf_vec)),
                        stride=(combine_sf.stride[0], combine_sf.stride[1], (0, combine_sf.stride[2])),
                    ),
                )

        launch_kwargs = dict(grid=grid, block=block, stream=stream)
        if cutlass.const_expr(self.min_blocks_per_mp is not None):
            launch_kwargs["min_blocks_per_mp"] = self.min_blocks_per_mp
            # With a launch bound and no explicit carveout the DSL queries the
            # device's shared-memory size at COMPILE time (cuDeviceGet), which
            # an AOT compile worker without a CUDA context cannot do. The reduce
            # uses no shared memory, so state the carveout: 0 = prefer L1.
            launch_kwargs["preferred_smem_carveout"] = 0
        if cutlass.const_expr(self.persistent):
            self._reduce_persistent(
                combine_quant, sf, topk_score, reduced_output, counters, num_tokens_dev, topk_indices
            ).launch(**launch_kwargs)
        else:
            self._reduce_static(combine_quant, sf, topk_score, reduced_output, topk_indices).launch(
                **launch_kwargs
            )

    @cute.jit
    def _launch_sm90(
        self,
        combine_quant: cute.Tensor,         # (token, topk, hidden)
        combine_sf: Optional[cute.Tensor],  # (token, topk, hidden)
        reduced_output: cute.Tensor,        # (token, hidden)
        topk_score: Optional[cute.Tensor],  # (token, topk)
        stream: cuda.CUstream,
        slot_mask: Optional[cute.Tensor] = None,  # (token,) Int32 bitmask
        topk_idx: Optional[cute.Tensor] = None,  # (token, topk), -1 masks a route
        shared_term: Optional[cute.Tensor] = None,
        shared_gate: Optional[cute.Tensor] = None,
        shared_extra: Optional[cute.Tensor] = None,
    ):
        # slot_mask: bit k set <=> slot k of this token carries a live term.
        # Used by the grouped (rank-indexed) combine, where a token only
        # receives one row per CONTRIBUTING rank and the other slots hold
        # stale bytes that must not be accumulated.
        # topk_idx serves the same purpose for the ordinary top-k layout. The
        # two masks index different slot domains and are therefore exclusive.
        if cutlass.const_expr(slot_mask is not None and topk_idx is not None):
            raise ValueError("slot_mask and topk_idx are mutually exclusive.")
        if cutlass.const_expr(slot_mask is not None and self.num_topk > 32):
            raise ValueError(
                "slot_mask is Int32 and supports at most 32 slots; "
                f"got {self.num_topk}."
            )
        threads = self._threads
        total_workers = reduced_output.shape[0] * self.hidden_tiles
        grid = [(total_workers + threads - 1) // threads, 1, 1]
        block = [threads, 1, 1]

        combine_quant = cute.make_tensor(
            combine_quant.iterator,
            cute.make_layout((combine_quant.shape[0], self.num_topk, self.hidden), stride=combine_quant.stride))
        reduced_output = cute.make_tensor(
            reduced_output.iterator,
            cute.make_layout((reduced_output.shape[0], self.hidden), stride=reduced_output.stride))
        if cutlass.const_expr(topk_idx is not None):
            topk_idx = cute.make_tensor(
                topk_idx.iterator,
                cute.make_layout((topk_idx.shape[0], self.num_topk), stride=topk_idx.stride))
        if cutlass.const_expr(topk_score is not None):
            topk_score = cute.make_tensor(
                topk_score.iterator,
                cute.make_layout((topk_score.shape[0], self.num_topk), stride=topk_score.stride))

        if cutlass.const_expr(not self.combine_format.is_quantized):
            self._reduce_bf16_sm90(
                combine_quant, topk_score, reduced_output, slot_mask, topk_idx,
                shared_term, shared_gate, shared_extra,
            ).launch(
                grid=grid, block=block, stream=stream,
            )
            return

        # The mega kernel hands sf in already as the depth-2 broadcast layout; a
        # plain (torch) sf is depth-1 and gets its hidden mode split into
        # (sf_vec, hidden/sf_vec):(0, s_h) so logical hidden h reads block h//sf_vec.
        sf_vec = self.combine_format.scale_block
        if cutlass.const_expr(cute.depth(combine_sf.layout) >= 2):
            sf = cute.make_tensor(
                combine_sf.iterator,
                cute.make_layout((combine_sf.shape[0], self.num_topk, (sf_vec, self.hidden // sf_vec)), stride=combine_sf.stride))
        else:
            sf = cute.make_tensor(
                combine_sf.iterator,
                cute.make_layout(
                    (combine_sf.shape[0], self.num_topk, (sf_vec, self.hidden // sf_vec)),
                    stride=(combine_sf.stride[0], combine_sf.stride[1], (0, combine_sf.stride[2])),
                ),
            )

        if cutlass.const_expr(self.combine_format.act_dtype in (cutlass.Float8E4M3FN, cutlass.Float8E5M2)):
            self._reduce_mxfp8_sm90(
                combine_quant, sf, topk_score, reduced_output, slot_mask, topk_idx,
            ).launch(
                grid=grid, block=block, stream=stream,
            )
        else:
            raise ValueError("SM90 static reduction supports BF16 and MXFP8 combine.")


    @cute.jit
    def _e8m0_scale_to_f32(self, scale_reg: cute.Tensor, k: Int32) -> Float32:
        """Bit-math e8m0 -> f32 decode for SM90 (the ue8m0x2 cvt is SM100+).

        The e8m0 code byte IS the biased exponent, so the f32 value is just
        ``code << 23`` reinterpreted (code 0 decodes to 0 rather than
        2^-127, matching the SM90 encoder's zero-amax behaviour).
        """
        code = Int32(cute.recast_tensor(scale_reg, cutlass.Uint8)[k])
        fb = cute.make_rmem_tensor((1,), cutlass.Float32)
        ib = cute.recast_tensor(fb, Int32)
        ib[0] = code << Int32(23)
        return Float32(fb[0])


    @cute.kernel
    def _reduce_bf16_sm90(
        self,
        combine_output: cute.Tensor,
        topk_score: Optional[cute.Tensor],
        reduced_output: cute.Tensor,
        slot_mask: Optional[cute.Tensor] = None,
        topk_idx: Optional[cute.Tensor] = None,
        shared_term: Optional[cute.Tensor] = None,
        shared_gate: Optional[cute.Tensor] = None,
        shared_extra: Optional[cute.Tensor] = None,
    ):
        threads = self._threads
        hidden_per_thread = self.hidden_per_thread
        hidden_tiles = self.hidden_tiles
        num_topk: cutlass.Constexpr[int] = self.num_topk
        needs_guard = self.require_predicate
        prefetch = self.prefetch
        out_dtype = reduced_output.element_type
        four_chain = self.sum_order == "four_chain"

        worker_idx = cute.arch.block_idx()[0] * Int32(threads) + cute.arch.thread_idx()[0]
        token_idx = worker_idx // hidden_tiles
        hidden_tile_idx = worker_idx % hidden_tiles

        if (not needs_guard) or token_idx < reduced_output.shape[0]:
            # (token, topk, hidden) -> (topk, hidden_per_thread)
            terms = cute.zipped_divide(
                combine_output[token_idx, None, None], (num_topk, hidden_per_thread),
            )[(None, None), (0, hidden_tile_idx)]
            # (token, hidden) -> (hidden_per_thread)
            dst = cute.zipped_divide(
                reduced_output[token_idx, None], (hidden_per_thread,),
            )[(None,), (hidden_tile_idx,)]

            load_atom = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16,
                num_bits_per_copy=min(128, hidden_per_thread * cutlass.BFloat16.width),
            )
            acc = cute.make_rmem_tensor((hidden_per_thread,), cutlass.Float32)

            score_dtype = (
                topk_score.dtype
                if cutlass.const_expr(topk_score is not None)
                else cutlass.Float32
            )
            score_reg = cute.make_rmem_tensor((num_topk,), score_dtype)
            if cutlass.const_expr(topk_score is not None):
                if cutlass.const_expr(prefetch):
                    cute.autovec_copy(topk_score[token_idx, None], score_reg)
            else:
                for k in cutlass.range_constexpr(num_topk):
                    score_reg[k] = score_dtype(1)

            mask_bits = Int32(-1)
            if cutlass.const_expr(slot_mask is not None or topk_idx is not None):
                # Masked slots hold stale bytes; start the accumulator at zero
                # and skip their load + accumulate entirely.
                if cutlass.const_expr(slot_mask is not None):
                    mask_bits = Int32(slot_mask[token_idx])
                for i in cutlass.range_constexpr(hidden_per_thread):
                    acc[i] = Float32(0.0)

            if cutlass.const_expr(four_chain):
                # Four independent FMA chains (term k feeds chain k % 4).
                partial = cute.make_rmem_tensor((hidden_per_thread, 4), cutlass.Float32)
                partial.fill(0.0)
                for k in cutlass.range_constexpr(0, num_topk, 1):
                    slot_is_live = cutlass.Boolean(True)
                    if cutlass.const_expr(slot_mask is not None):
                        slot_is_live = (
                            ((mask_bits >> Int32(k)) & Int32(1)) == Int32(1)
                        )
                    elif cutlass.const_expr(topk_idx is not None):
                        slot_is_live = topk_idx[token_idx, Int32(k)] >= Int64(0)
                    if slot_is_live:
                        term = cute.make_rmem_tensor(
                            (hidden_per_thread,), cutlass.BFloat16,
                        )
                        cute.copy(load_atom, terms[k, None], term)
                        for i in cutlass.range_constexpr(hidden_per_thread):
                            partial[i, k % 4] = self._fma(
                                Float32(term[i]), Float32(1.0), partial[i, k % 4]
                            )
                for i in cutlass.range_constexpr(hidden_per_thread):
                    value = self._fma(partial[i, 1], Float32(1.0), partial[i, 0])
                    value = self._fma(partial[i, 2], Float32(1.0), value)
                    acc[i] = self._fma(partial[i, 3], Float32(1.0), value)
            for k in cutlass.range_constexpr(0, 0 if four_chain else num_topk, 1):
                if cutlass.const_expr(slot_mask is not None or topk_idx is not None):
                    if cutlass.const_expr(slot_mask is not None):
                        slot_is_live = (
                            ((mask_bits >> Int32(k)) & Int32(1)) == Int32(1)
                        )
                    else:
                        slot_is_live = topk_idx[token_idx, Int32(k)] >= Int64(0)
                    if slot_is_live:
                        term = cute.make_rmem_tensor(
                            (hidden_per_thread,), cutlass.BFloat16,
                        )
                        cute.copy(load_atom, terms[k, None], term)
                        if cutlass.const_expr(
                            topk_score is not None and not prefetch
                        ):
                            score_reg[k] = topk_score[token_idx, Int32(k)]
                        score = Float32(score_reg[k])
                        if cutlass.const_expr(self.use_scalar_math):
                            for i in cutlass.range_constexpr(hidden_per_thread):
                                acc[i] = self._fma(
                                    Float32(term[i]), score, acc[i],
                                )
                        else:
                            for i in cutlass.range_constexpr(
                                0, hidden_per_thread, 2
                            ):
                                acc[i], acc[i + 1] = self._fma(
                                    (Float32(term[i]), Float32(term[i + 1])),
                                    score,
                                    (acc[i], acc[i + 1]),
                                )
                else:
                    term = cute.make_rmem_tensor(
                        (hidden_per_thread,), cutlass.BFloat16,
                    )
                    cute.copy(load_atom, terms[k, None], term)
                    if cutlass.const_expr(topk_score is not None and not prefetch):
                        score_reg[k] = topk_score[token_idx, Int32(k)]
                    score = Float32(score_reg[k])

                    if cutlass.const_expr(self.use_scalar_math):
                        for i in cutlass.range_constexpr(hidden_per_thread):
                            value = Float32(term[i])
                            if cutlass.const_expr(k == 0):
                                if cutlass.const_expr(topk_score is not None):
                                    acc[i] = self._fmul(value, score)
                                else:
                                    acc[i] = value
                            else:
                                acc[i] = self._fma(value, score, acc[i])
                    else:
                        for i in cutlass.range_constexpr(0, hidden_per_thread, 2):
                            value_pair = (Float32(term[i]), Float32(term[i + 1]))
                            if cutlass.const_expr(k != 0):
                                acc[i], acc[i + 1] = self._fma(
                                    value_pair,
                                    score,
                                    (acc[i], acc[i + 1]),
                                )
                            else:
                                if cutlass.const_expr(topk_score is not None):
                                    acc[i], acc[i + 1] = self._fmul(
                                        value_pair, score,
                                    )
                                else:
                                    acc[i] = value_pair[0]
                                    acc[i + 1] = value_pair[1]

            if cutlass.const_expr(shared_term is not None):
                shared_slice = cute.zipped_divide(
                    shared_term[token_idx, None], (hidden_per_thread,)
                )[(None,), (hidden_tile_idx,)]
                shared_values = cute.make_rmem_tensor(
                    (hidden_per_thread,), shared_term.element_type
                )
                cute.copy(
                    cute.make_copy_atom(
                        cute.nvgpu.CopyUniversalOp(), shared_term.element_type,
                        num_bits_per_copy=128,
                    ),
                    self._mark_alignment(
                        shared_slice,
                        hidden_per_thread * shared_term.element_type.width // 8,
                    ),
                    shared_values,
                )
                for i in cutlass.range_constexpr(hidden_per_thread):
                    value = Float32(shared_values[i])
                    if cutlass.const_expr(shared_gate is not None):
                        # Match BF16 shared-output multiplication before summing.
                        value = (
                            value * Float32(shared_gate[token_idx])
                        ).to(cutlass.BFloat16).to(Float32)
                    acc[i] = acc[i] + value
            if cutlass.const_expr(shared_extra is not None):
                extra_slice = cute.zipped_divide(
                    shared_extra[token_idx, None], (hidden_per_thread,)
                )[(None,), (hidden_tile_idx,)]
                extra_values = cute.make_rmem_tensor(
                    (hidden_per_thread,), shared_extra.element_type
                )
                cute.copy(
                    cute.make_copy_atom(
                        cute.nvgpu.CopyUniversalOp(), shared_extra.element_type,
                        num_bits_per_copy=128,
                    ),
                    self._mark_alignment(
                        extra_slice,
                        hidden_per_thread * shared_extra.element_type.width // 8,
                    ),
                    extra_values,
                )
                for i in cutlass.range_constexpr(hidden_per_thread):
                    acc[i] = acc[i] + Float32(extra_values[i])
            out = cute.make_rmem_tensor((hidden_per_thread,), out_dtype)
            out.store(acc.load().to(out_dtype))
            cute.copy(
                cute.make_copy_atom(
                    cute.nvgpu.CopyUniversalOp(), out_dtype,
                    num_bits_per_copy=min(128, hidden_per_thread * out_dtype.width),
                ),
                out, self._mark_alignment(dst, hidden_per_thread * out_dtype.width // 8),
            )


    @cute.kernel
    def _reduce_mxfp8_sm90(
        self,
        combine_quant: cute.Tensor,
        combine_sf: cute.Tensor,            # depth-2 broadcast view: logical (token, topk, hidden) e8m0
        topk_score: Optional[cute.Tensor],
        reduced_output: cute.Tensor,
        slot_mask: Optional[cute.Tensor] = None,
        topk_idx: Optional[cute.Tensor] = None,
    ):
        threads = self._threads
        hidden_per_thread = self.hidden_per_thread
        hidden_tiles = self.hidden_tiles
        num_topk: cutlass.Constexpr[int] = self.num_topk
        needs_guard = self.require_predicate
        prefetch = self.prefetch
        out_dtype = reduced_output.element_type

        worker_idx = cute.arch.block_idx()[0] * Int32(threads) + cute.arch.thread_idx()[0]
        token_idx = worker_idx // hidden_tiles
        hidden_tile_idx = worker_idx % hidden_tiles

        score_dtype = topk_score.dtype if cutlass.const_expr(topk_score is not None) else cutlass.Float32
        score_reg = cute.make_rmem_tensor((num_topk,), score_dtype)
        scale_reg = cute.make_rmem_tensor((num_topk,), cutlass.Float8E8M0FNU)

        if (not needs_guard) or token_idx < reduced_output.shape[0]:
            # (token, topk, hidden) -> (topk, hidden_per_thread)
            codes = cute.zipped_divide(
                combine_quant[token_idx, None, None], (num_topk, hidden_per_thread),
            )[(None, None), (0, hidden_tile_idx)]
            # (token, topk, hidden) -> (topk, hidden_per_thread)
            sf = cute.zipped_divide(
                combine_sf[token_idx, None, None], (num_topk, hidden_per_thread),
            )[(None, None), (0, hidden_tile_idx)]
            # (token, hidden) -> (hidden_per_thread)
            dst = cute.zipped_divide(
                reduced_output[token_idx, None], (hidden_per_thread,),
            )[(None,), (hidden_tile_idx,)]

            if cutlass.const_expr(topk_score is not None):
                if cutlass.const_expr(prefetch):
                    cute.autovec_copy(topk_score[token_idx, None], score_reg)
            else:
                for k in cutlass.range_constexpr(num_topk):
                    score_reg[k] = score_dtype(1)
            if cutlass.const_expr(prefetch):
                cute.autovec_copy(sf[None, 0], scale_reg)       # one scale per topk slot (stride-0 broadcast)

            fp8_dtype = self.combine_format.act_dtype
            load_atom = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(), fp8_dtype, num_bits_per_copy=128,
            )
            acc = cute.make_rmem_tensor((hidden_per_thread,), cutlass.Float32)

            mask_bits = Int32(-1)
            if cutlass.const_expr(slot_mask is not None or topk_idx is not None):
                # Masked slots hold stale bytes; start the accumulator at zero
                # and skip their load + dequant + accumulate entirely.
                if cutlass.const_expr(slot_mask is not None):
                    mask_bits = Int32(slot_mask[token_idx])
                for i in cutlass.range_constexpr(hidden_per_thread):
                    acc[i] = Float32(0.0)

            for k in cutlass.range_constexpr(0, num_topk, 1):
                if cutlass.const_expr(slot_mask is not None or topk_idx is not None):
                    if cutlass.const_expr(slot_mask is not None):
                        slot_is_live = (
                            ((mask_bits >> Int32(k)) & Int32(1)) == Int32(1)
                        )
                    else:
                        slot_is_live = topk_idx[token_idx, Int32(k)] >= Int64(0)
                    if slot_is_live:
                        term = cute.make_rmem_tensor((hidden_per_thread,), fp8_dtype)
                        cute.copy(load_atom, codes[k, None], term)
                        value = cute.make_rmem_tensor(
                            (hidden_per_thread,), cutlass.Float32,
                        )
                        if cutlass.const_expr(self.use_scalar_math):
                            # SM90 has no fp8->f32 cvt; bounce through f16
                            # (e4m3x2/e5m2x2 -> f16x2 is SM89+).
                            value.store(
                                term.load()
                                .to(cutlass.Float16)
                                .to(cutlass.Float32)
                            )
                        else:
                            value.store(term.load().to(cutlass.Float32))
                        if cutlass.const_expr(not prefetch):
                            scale_reg[k] = sf[k, 0]
                            if cutlass.const_expr(topk_score is not None):
                                score_reg[k] = topk_score[token_idx, Int32(k)]
                        if cutlass.const_expr(self.use_scalar_math):
                            scale = self._e8m0_scale_to_f32(scale_reg, Int32(k))
                        else:
                            scale = Float32(scale_reg[k])       # e8m0 -> f32
                        score = Float32(score_reg[k])
                        if cutlass.const_expr(self.use_scalar_math):
                            for i in cutlass.range_constexpr(hidden_per_thread):
                                dequant = self._fmul(Float32(value[i]), scale)
                                acc[i] = self._fma(dequant, score, acc[i])
                        else:
                            for i in cutlass.range_constexpr(
                                0, hidden_per_thread, 2
                            ):
                                dequant_pair = self._fmul(
                                    (value[i], value[i + 1]), scale,
                                )
                                acc[i], acc[i + 1] = self._fma(
                                    dequant_pair, score, (acc[i], acc[i + 1]),
                                )
                else:
                    term = cute.make_rmem_tensor((hidden_per_thread,), fp8_dtype)
                    cute.copy(load_atom, codes[k, None], term)
                    value = cute.make_rmem_tensor((hidden_per_thread,), cutlass.Float32)
                    if cutlass.const_expr(self.use_scalar_math):
                        # SM90 has no fp8->f32 cvt; bounce through f16.
                        value.store(
                            term.load().to(cutlass.Float16).to(cutlass.Float32)
                        )
                    else:
                        value.store(term.load().to(cutlass.Float32))

                    if cutlass.const_expr(not prefetch):
                        scale_reg[k] = sf[k, 0]
                        if cutlass.const_expr(topk_score is not None):
                            score_reg[k] = topk_score[token_idx, Int32(k)]

                    if cutlass.const_expr(self.use_scalar_math):
                        scale = self._e8m0_scale_to_f32(scale_reg, Int32(k))
                    else:
                        scale = Float32(scale_reg[k])               # e8m0 -> f32
                    score = Float32(score_reg[k])

                    if cutlass.const_expr(self.use_scalar_math):
                        for i in cutlass.range_constexpr(hidden_per_thread):
                            dequant = self._fmul(Float32(value[i]), scale)
                            if cutlass.const_expr(k == 0):
                                if cutlass.const_expr(topk_score is not None):
                                    acc[i] = self._fmul(dequant, score)
                                else:
                                    acc[i] = dequant
                            else:
                                acc[i] = self._fma(dequant, score, acc[i])
                    else:
                        for i in cutlass.range_constexpr(0, hidden_per_thread, 2):
                            dequant_pair = self._fmul(
                                (value[i], value[i + 1]), scale,
                            )
                            if cutlass.const_expr(k != 0):
                                acc[i], acc[i + 1] = self._fma(
                                    dequant_pair, score, (acc[i], acc[i + 1]),
                                )
                            else:
                                if cutlass.const_expr(topk_score is not None):
                                    acc[i], acc[i + 1] = self._fmul(
                                        dequant_pair, score,
                                    )
                                else:
                                    acc[i] = dequant_pair[0]
                                    acc[i + 1] = dequant_pair[1]

            out = cute.make_rmem_tensor((hidden_per_thread,), out_dtype)
            out.store(acc.load().to(out_dtype))
            # SM90 has no 256-bit global store; split into 128-bit copies there.
            out_copy_bits: cutlass.Constexpr[int] = (
                128 if self.use_scalar_math else 256
            )
            cute.copy(
                cute.make_copy_atom(
                    cute.nvgpu.CopyUniversalOp(),
                    out_dtype,
                    num_bits_per_copy=out_copy_bits,
                ),
                out, self._mark_alignment(dst, hidden_per_thread * out_dtype.width // 8),
            )


    # -- kernels --------------------------------------------------------------

    @cute.kernel
    def _reduce_static(
        self,
        combine_quant: cute.Tensor,          # (token, topk, hidden)
        combine_sf: Optional[cute.Tensor],   # depth-2 broadcast view, or None
        topk_score: Optional[cute.Tensor],   # (token, topk)
        reduced_output: cute.Tensor,         # (token, hidden)
        topk_indices: Optional[cute.Tensor] = None,  # (token, topk)
    ):
        """One thread per (token, hidden_tile) worker; the grid carries the
        token count. This is the default path."""
        worker_idx = cute.arch.block_idx()[0] * Int32(self._threads) + cute.arch.thread_idx()[0]
        self._reduce_cell(
            worker_idx,
            combine_quant,
            combine_sf,
            topk_score,
            reduced_output,
            reduced_output.shape[0],
            self.require_predicate,
            topk_indices,
        )


    # -- persistent scheduler (opt in) ----------------------------------------

    @cute.kernel
    def _reduce_persistent(
        self,
        combine_quant: cute.Tensor,  # (token, topk, hidden)
        combine_sf: Optional[cute.Tensor],  # depth-2 broadcast view, or None
        topk_score: Optional[cute.Tensor],  # (token, topk)
        reduced_output: cute.Tensor,  # (token, hidden)
        counters: cute.Tensor,  # int32 x1: work cursor, zeroed by the caller before every launch
        num_tokens_dev: cute.Tensor,  # int32 x1: valid token count
        topk_indices: Optional[cute.Tensor] = None,  # (token, topk)
    ):
        """Fixed-grid form of the three ``_reduce_*`` kernels above.

        The static kernels map one thread to one ``(token, hidden_tile)`` worker
        and let the grid carry the token count. Here the grid is pinned at
        ``num_ctas`` and each warp pulls work-unit indices from ``counters[0]``
        with ``atom.global.add.s32``; a unit is ``_Lanes`` consecutive workers.

        The cursor is cleared by the caller before every launch: the mega
        kernels keep it in their counter prefix, which the kernel tail
        bulk-zeroes each launch before the reduce runs; standalone users
        memset it (a 4 B memset node in a CUDA graph). The reduce never
        resets it, so there is no done counter and no end-of-kernel barrier.
        """
        lanes = self._Lanes
        hidden_tiles = self.hidden_tiles

        tid = cute.arch.thread_idx()[0]
        lane = tid % Int32(lanes)
        warp = tid // Int32(lanes)
        bid = cute.arch.block_idx()[0]

        num_tokens = max(Int32(0), min(Int32(reduced_output.shape[0]), num_tokens_dev[0]))

        num_units = (num_tokens * Int32(hidden_tiles) + Int32(lanes - 1)) // Int32(lanes)

        counter_ptr = counters.iterator

        # Seed one unit per warp, STRIDED. Blocked seeding (warp w takes units
        # [w*fetch, (w+1)*fetch)) idles most warps when num_units is small --
        # exactly the decode case this path exists for.
        total_warps = Int32(self.num_ctas * self.warps_per_cta)
        unit = bid * Int32(self.warps_per_cta) + warp
        preclaimed = total_warps

        # Reservation held by this warp: [res_lo, res_hi). One atom.global.add
        # per `fetch` units rather than per unit. `fetch` is a RUNTIME value
        # because a fixed chunk loses at both ends: a large chunk with little
        # work leaves most warps idle (measured 3.5x at 256 tokens for chunk 16),
        # and a chunk of 1 with a full workspace is atomic-bound (2x at 4096
        # tokens -- 114688 units contending on one address). Sizing it so the
        # leftover after seeding takes ~fetch_rounds rounds yields 1 in decode
        # and ~6 in prefill out of the same compiled kernel.
        rounds = Int32(self.fetch_rounds)
        leftover = num_units - preclaimed
        fetch = (leftover + total_warps * rounds - Int32(1)) // (total_warps * rounds)
        fetch = max(Int32(1), min(Int32(self.max_fetch), fetch))

        res_lo = Int32(0)
        res_hi = Int32(0)

        # Every fetch is an atom.global.add on ONE address, and they serialise:
        # measured ~2.8 ns each. A warp's last fetch always comes back >=
        # num_units (that is how it learns to stop), so it is pure overhead --
        # and when the seed round already covers every unit (leftover <= 0, the
        # whole decode regime) it is the ONLY atomic traffic. Skip the counter
        # entirely in that case; the loop then runs exactly once per warp.
        # (A two-deep fetch queue to hide atomic latency was tried and lost
        # 20-35% everywhere: it doubled the same terminal atomics.)
        has_leftover = leftover > Int32(0)  # kernel-uniform

        while unit < num_units:
            # Issue the refill BEFORE this unit's work and consume it after, so
            # the atomic's L2 round trip overlaps the loads/FMAs.
            need_fetch = has_leftover and res_lo >= res_hi  # warp-uniform
            base = Int32(0)
            if need_fetch and lane == Int32(0):
                base = cute.arch.atomic_add(counter_ptr, fetch)

            self._reduce_cell(
                unit * Int32(lanes) + lane,
                combine_quant,
                combine_sf,
                topk_score,
                reduced_output,
                num_tokens,
                True,
                topk_indices,
            )

            if need_fetch:
                base = cute.arch.shuffle_sync(base, offset=0, mask=0xFFFFFFFF, mask_and_clamp=31)
                res_lo = preclaimed + base
                res_hi = res_lo + fetch
            if has_leftover:
                unit = res_lo
                res_lo = res_lo + Int32(1)
            else:
                unit = num_units  # seed unit was this warp's only unit


    @cute.jit
    def _reduce_cell(
        self,
        worker_idx: Int32,
        combine_quant: cute.Tensor,
        combine_sf: Optional[cute.Tensor],
        topk_score: Optional[cute.Tensor],
        reduced_output: cute.Tensor,
        num_tokens: Int32,
        needs_guard: cutlass.Constexpr[bool] = True,
        topk_indices: Optional[cute.Tensor] = None,
    ):
        """One ``(token, hidden_tile)`` cell, format-dispatched at compile time.

        The single copy of the reduce arithmetic: both ``_reduce_static`` and
        ``_reduce_persistent`` drive it, and the bf16 / mxfp8 / nvfp4 wire
        formats are ``const_expr`` branches rather than separate kernels.

        ``needs_guard=False`` elides the bounds check entirely, which is what
        the static path wants when ``hidden_tiles`` is a whole number of CTAs.
        """
        hidden_per_thread = self.hidden_per_thread
        hidden_tiles = self.hidden_tiles
        num_topk: cutlass.Constexpr[int] = self.num_topk
        prefetch = self.prefetch
        out_dtype = reduced_output.element_type
        fmt = self.combine_format

        token_idx = worker_idx // hidden_tiles
        hidden_tile_idx = worker_idx % hidden_tiles

        score_dtype = topk_score.dtype if cutlass.const_expr(topk_score is not None) else cutlass.Float32
        score_reg = cute.make_rmem_tensor((num_topk,), score_dtype)

        # Static path: the tail CTA may run past the token count. Persistent
        # path: the last work unit is ragged because num_tokens * hidden_tiles
        # need not be a multiple of _Lanes.
        if (not needs_guard) or token_idx < num_tokens:
            codes = cute.zipped_divide(combine_quant[token_idx, None, None], (num_topk, hidden_per_thread))[
                (None, None), (0, hidden_tile_idx)
            ]
            dst = cute.zipped_divide(reduced_output[token_idx, None], (hidden_per_thread,))[(None,), (hidden_tile_idx,)]

            if cutlass.const_expr(topk_score is not None):
                if cutlass.const_expr(prefetch):
                    cute.autovec_copy(topk_score[token_idx, None], score_reg)
            else:
                for k in cutlass.range_constexpr(num_topk):
                    score_reg[k] = score_dtype(1)

            acc = cute.make_rmem_tensor((hidden_per_thread,), cutlass.Float32)

            # One load per (thread, topk) term, at most 128 bits, on every arch.
            # Stores may tile to two 128-bit stores when the bf16 result is wider than
            # the quantized input (e4m3 / e2m1 at 16 elems); that is the layout
            # the kernel always had.
            load_bits = min(128, hidden_per_thread * fmt.act_dtype.width)
            store_bits = min(128, hidden_per_thread * out_dtype.width)

            if cutlass.const_expr(not fmt.is_quantized):
                load_atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16, num_bits_per_copy=load_bits)
                # Plain-sum path on sm_100+: the bf16 terms go straight into the
                # f32 adder (add.rn.f32.bf16), no cvt. Seed with +0.0 so k == 0
                # takes the same add and a -0.0 first term yields +0.0, exactly
                # like fma(v, score, +0.0) on the other paths (main's +0 seed).
                mixed_add = topk_score is None and not self.use_scalar_math and self._bf16_mixed_add and not self.batch_invariant
                if cutlass.const_expr(mixed_add or self.batch_invariant):
                    for i in cutlass.range_constexpr(hidden_per_thread):
                        acc[i] = Float32(0.0)
                # Note on load scheduling: ptxas sinks the last one or two of the
                # num_topk loads below the first adds (4 of 6 in flight,
                # a second exposed DRAM round trip worth ~44% of stall samples at
                # T=4096). Hoisting them in source does not change that -- the
                # emitted load positions were identical -- it is a register
                # budget decision, steerable only via min_blocks_per_mp.
                for k in cutlass.range_constexpr(0, num_topk, 1):
                    term = cute.make_rmem_tensor((hidden_per_thread,), cutlass.BFloat16)
                    if cutlass.const_expr(topk_indices is not None):
                        expert = topk_indices[token_idx, Int32(k)]
                        valid_route = (expert >= 0) & (expert < self.num_experts)
                        term.fill(0)
                        if valid_route:
                            cute.copy(
                                load_atom,
                                mark_alignment(codes[k, None], hidden_per_thread * cutlass.BFloat16.width // 8),
                                term,
                            )
                    else:
                        cute.copy(
                            load_atom,
                            mark_alignment(codes[k, None], hidden_per_thread * cutlass.BFloat16.width // 8),
                            term,
                        )
                    if cutlass.const_expr(topk_score is not None and not prefetch):
                        score_reg[k] = topk_score[token_idx, Int32(k)]
                    if cutlass.const_expr(topk_indices is not None):
                        # Zero both operands: a stale NaN score times zero is NaN.
                        if not valid_route:
                            score_reg[k] = score_dtype(0)
                    score = Float32(score_reg[k])

                    if cutlass.const_expr(self.batch_invariant):
                        from flashinfer.moe_ep.batch_invariant.device import PackedF32

                        for i in cutlass.range_constexpr(0, hidden_per_thread, 2):
                            values = (Float32(term[i]), Float32(term[i + 1]))
                            previous = (acc[i], acc[i + 1])
                            if cutlass.const_expr(topk_score is None):
                                acc[i], acc[i + 1] = PackedF32.add(previous, values)
                            else:
                                acc[i], acc[i + 1] = PackedF32.fma(values, (score, score), previous)
                    elif cutlass.const_expr(self.use_scalar_math):
                        for i in cutlass.range_constexpr(hidden_per_thread):
                            value = Float32(term[i])
                            if cutlass.const_expr(k != 0):
                                acc[i] = self._fma(value, score, acc[i])
                            else:
                                # +0 seed: a -0.0 first term yields +0.0 (main's semantics).
                                acc[i] = self._fma(value, score, Float32(0.0))
                    elif cutlass.const_expr(mixed_add):
                        add_bf16_into_f32_ptx(term, acc, hidden_per_thread)
                    else:
                        for i in cutlass.range_constexpr(0, hidden_per_thread, 2):
                            value_pair = (Float32(term[i]), Float32(term[i + 1]))
                            if cutlass.const_expr(k != 0):
                                acc[i], acc[i + 1] = self._fma(value_pair, score, (acc[i], acc[i + 1]))
                            else:
                                # +0 seed: a -0.0 first term yields +0.0 (main's semantics).
                                acc[i], acc[i + 1] = self._fma(value_pair, score, (Float32(0.0), Float32(0.0)))
            elif cutlass.const_expr(self.batch_invariant):
                from flashinfer.moe_ep.batch_invariant.quantized_combine_device import ordered_quantized_slot_fold

                sf = cute.zipped_divide(combine_sf[token_idx, None, None], (num_topk, hidden_per_thread))[
                    (None, None), (0, hidden_tile_idx)
                ]
                acc = ordered_quantized_slot_fold(
                    codes, sf, topk_score, topk_indices, token_idx,
                    num_experts=self.num_experts,
                    hidden_per_thread=hidden_per_thread, num_topk=num_topk,
                    act_dtype=fmt.act_dtype, decode_fp4=cvt_e2m1_to_fp32_cvt_ptx,
                )
            else:
                sf = cute.zipped_divide(combine_sf[token_idx, None, None], (num_topk, hidden_per_thread))[
                    (None, None), (0, hidden_tile_idx)
                ]
                is_fp8 = cutlass.const_expr(fmt.act_dtype in (cutlass.Float8E4M3FN, cutlass.Float8E5M2))
                scale_dtype = cutlass.Float8E8M0FNU if cutlass.const_expr(is_fp8) else cutlass.BFloat16
                scale_reg = cute.make_rmem_tensor((num_topk,), scale_dtype)
                if cutlass.const_expr(prefetch):
                    cute.autovec_copy(sf[None, 0], scale_reg)

                act_dtype = fmt.act_dtype
                load_atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), act_dtype, num_bits_per_copy=load_bits)
                for k in cutlass.range_constexpr(0, num_topk, 1):
                    term = cute.make_rmem_tensor((hidden_per_thread,), act_dtype)
                    cute.copy(
                        load_atom, mark_alignment(codes[k, None], hidden_per_thread * act_dtype.width // 8), term
                    )
                    value = cute.make_rmem_tensor((hidden_per_thread,), cutlass.Float32)
                    if cutlass.const_expr(is_fp8):
                        value.store(term.load().to(cutlass.Float32))
                    elif cutlass.const_expr(self.f4cvt_use_manual):
                        cvt_e2m1_to_fp32_optimal_ptx(term, value)
                    else:
                        cvt_e2m1_to_fp32_cvt_ptx(term, value)

                    if cutlass.const_expr(not prefetch):
                        scale_reg[k] = sf[k, 0]
                        if cutlass.const_expr(topk_score is not None):
                            score_reg[k] = topk_score[token_idx, Int32(k)]

                    if cutlass.const_expr(is_fp8):
                        scale = Float32(scale_reg[k])  # e8m0 -> f32
                    else:
                        # amax (bf16) -> per-element scale; (1/6) folds the fp4 grid max.
                        scale = Float32(scale_reg[k]) * Float32(Nvfp4E2M1RcpLimit)
                    score = Float32(score_reg[k])

                    for i in cutlass.range_constexpr(0, hidden_per_thread, 2):
                        dequant_pair = self._fmul((value[i], value[i + 1]), scale)
                        if cutlass.const_expr(k != 0):
                            acc[i], acc[i + 1] = self._fma(dequant_pair, score, (acc[i], acc[i + 1]))
                        else:
                            # +0 seed: a -0.0 first term yields +0.0 (main's semantics).
                            acc[i], acc[i + 1] = self._fma(dequant_pair, score, (Float32(0.0), Float32(0.0)))

            out = cute.make_rmem_tensor((hidden_per_thread,), out_dtype)
            out.store(acc.load().to(out_dtype))
            cute.copy(
                cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), out_dtype, num_bits_per_copy=store_bits),
                out,
                mark_alignment(dst, hidden_per_thread * out_dtype.width // 8),
            )

    @cute.jit
    def _mark_alignment(self, tensor: cute.Tensor, align_bytes: int) -> cute.Tensor:
        p = tensor.iterator
        return cute.make_tensor(
            cute.make_ptr(p.dtype, p.toint(), p.memspace, assumed_align=align_bytes),
            tensor.layout,
        )


    @cute.kernel
    def _reduce_bf16_internode(
        self,
        combine_output: cute.Tensor,
        internode_combine: cute.Tensor,
        combine_phase_snapshot: cute.Tensor,
        topk_idx: cute.Tensor,
        topk_score: Optional[cute.Tensor],
        reduced_output: cute.Tensor,
        local_rank,
        token_node_slot: Optional[cute.Tensor],
    ):
        worker_idx = (
            cute.arch.block_idx()[0] * Int32(self._threads)
            + cute.arch.thread_idx()[0]
        )
        self._reduce_bf16_internode_worker(
            combine_output, internode_combine, combine_phase_snapshot,
            topk_idx, topk_score, reduced_output, local_rank,
            token_node_slot, worker_idx,
        )


    @cute.jit
    def reduce_internode_tail(
        self,
        combine_output: cute.Tensor,
        internode_combine: cute.Tensor,
        combine_phase_snapshot: cute.Tensor,
        topk_idx: cute.Tensor,
        topk_score: Optional[cute.Tensor],
        reduced_output: cute.Tensor,
        local_rank,
        token_node_slot: Optional[cute.Tensor],
        worker_idx: Int32,
        worker_stride: Int32,
    ):
        """Same ordered worker, grid-strided by the tail's dispatch threads.

        The caller must have drained GIN arrivals and the first tail NVLink
        barrier. No phase advance or combine-buffer reuse may precede this call.
        Restore the same static modes as the standalone host launcher; this
        creates views only, with no additional allocations or data movement.
        """
        combine_output = cute.make_tensor(
            combine_output.iterator,
            cute.make_layout(
                (2, combine_output.shape[1], self.num_topk, self.hidden),
                stride=combine_output.stride,
            ),
        )
        internode_combine = cute.make_tensor(
            internode_combine.iterator,
            cute.make_layout(
                (2, self.num_remote_nodes, internode_combine.shape[2], self.hidden),
                stride=internode_combine.stride,
            ),
        )
        topk_idx = cute.make_tensor(
            topk_idx.iterator,
            cute.make_layout((topk_idx.shape[0], self.num_topk), stride=topk_idx.stride),
        )
        reduced_output = cute.make_tensor(
            reduced_output.iterator,
            cute.make_layout((reduced_output.shape[0], self.hidden), stride=reduced_output.stride),
        )
        if cutlass.const_expr(topk_score is not None):
            topk_score = cute.make_tensor(
                topk_score.iterator,
                cute.make_layout((topk_score.shape[0], self.num_topk), stride=topk_score.stride),
            )
        if cutlass.const_expr(self.combine_slot_indexed):
            if cutlass.const_expr(token_node_slot is None):
                raise ValueError("combine_slot_indexed requires token_node_slot")
            token_node_slot = cute.make_tensor(
                token_node_slot.iterator,
                cute.make_layout(
                    (self.num_remote_nodes, token_node_slot.shape[1]),
                    stride=token_node_slot.stride,
                ),
            )
        else:
            token_node_slot = None

        total_workers = Int32(reduced_output.shape[0] * self.hidden_tiles)
        while worker_idx < total_workers:
            self._reduce_bf16_internode_worker(
                combine_output, internode_combine, combine_phase_snapshot,
                topk_idx, topk_score, reduced_output, local_rank,
                token_node_slot, worker_idx,
            )
            worker_idx = worker_idx + worker_stride


    @cute.jit
    def _reduce_bf16_internode_worker(
        self,
        combine_output: cute.Tensor,          # (phase, token, topk, hidden)
        internode_combine: cute.Tensor,       # (phase, node, token, hidden)
        combine_phase_snapshot: cute.Tensor,  # (1,)
        topk_idx: cute.Tensor,                 # (token, topk)
        topk_score: Optional[cute.Tensor],
        reduced_output: cute.Tensor,
        local_rank,
        token_node_slot: Optional[cute.Tensor],
        worker_idx: Int32,
    ):
        """FP32 sum of local top-k cells plus one reduced partial per node."""
        hidden_per_thread = self.hidden_per_thread
        hidden_tiles = self.hidden_tiles
        num_topk: cutlass.Constexpr[int] = self.num_topk
        needs_guard = self.require_predicate
        out_dtype = reduced_output.element_type

        token_idx = worker_idx // hidden_tiles
        hidden_tile_idx = worker_idx % hidden_tiles

        if (not needs_guard) or token_idx < reduced_output.shape[0]:
            phase = Int32(
                cute.arch.load(
                    combine_phase_snapshot.iterator,
                    Int32,
                    sem="acquire",
                    scope="gpu",
                )
            ) & Int32(1)
            local_terms = cute.zipped_divide(
                combine_output[phase, token_idx, None, None],
                (num_topk, hidden_per_thread),
            )[(None, None), (0, hidden_tile_idx)]
            remote_terms = cute.zipped_divide(
                internode_combine[phase, None, token_idx, None],
                (self.num_remote_nodes, hidden_per_thread),
            )[(None, None), (0, hidden_tile_idx)]
            dst = cute.zipped_divide(
                reduced_output[token_idx, None], (hidden_per_thread,),
            )[(None,), (hidden_tile_idx,)]

            load_atom = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(),
                cutlass.BFloat16,
                num_bits_per_copy=128,
            )
            acc = cute.make_rmem_tensor(
                (hidden_per_thread,), cutlass.Float32,
            )
            for i in cutlass.range_constexpr(hidden_per_thread):
                acc[i] = Float32(0.0)

            my_node = Int32(local_rank) // Int32(self.ranks_per_node)
            for k in cutlass.range_constexpr(0, num_topk, 1):
                term = cute.make_rmem_tensor(
                    (hidden_per_thread,), cutlass.BFloat16,
                )
                cute.copy(load_atom, local_terms[k, None], term)
                expert_id = Int32(topk_idx[token_idx, Int32(k)])
                expert_node = Int32(-1)
                if expert_id >= Int32(0):
                    expert_node = (
                        expert_id
                        // Int32(self.num_experts_per_rank)
                        // Int32(self.ranks_per_node)
                    )
                if expert_node == my_node:
                    score = Float32(1.0)
                    if cutlass.const_expr(topk_score is not None):
                        score = Float32(topk_score[token_idx, Int32(k)])
                    if cutlass.const_expr(self.use_scalar_math):
                        for i in cutlass.range_constexpr(hidden_per_thread):
                            acc[i] = self._fma(
                                Float32(term[i]), score, acc[i],
                            )
                    else:
                        for i in cutlass.range_constexpr(
                            0, hidden_per_thread, 2
                        ):
                            acc[i], acc[i + 1] = self._fma(
                                (Float32(term[i]), Float32(term[i + 1])),
                                score,
                                (acc[i], acc[i + 1]),
                            )

            # Each remote node already reduced all of this token's hits in
            # FP32 and cast once to BF16. Add exactly one row for each distinct
            # node present in topk_idx; stale rows/cells in the selected phase
            # are therefore never consumed and need no cross-node clear race.
            for remote_slot_off in cutlass.range_constexpr(
                0, self.num_remote_nodes, 1
            ):
                remote_slot = Int32(remote_slot_off)
                remote_node = remote_slot
                if remote_slot >= my_node:
                    remote_node = remote_slot + Int32(1)
                has_remote = Int32(0)
                for k in cutlass.range_constexpr(0, num_topk, 1):
                    expert_id = Int32(topk_idx[token_idx, Int32(k)])
                    expert_node = Int32(-1)
                    if expert_id >= Int32(0):
                        expert_node = (
                            expert_id
                            // Int32(self.num_experts_per_rank)
                            // Int32(self.ranks_per_node)
                        )
                    if expert_node == remote_node:
                        has_remote = Int32(1)

                term = cute.make_rmem_tensor(
                    (hidden_per_thread,), cutlass.BFloat16,
                )
                if cutlass.const_expr(token_node_slot is not None):
                    # Slot-indexed landing plane: dispatch_prep recorded this
                    # token's message slot for each remote node it was sent to.
                    # A token without a hit on that node has no valid slot, so
                    # the row is loaded only under has_remote.
                    if has_remote != Int32(0):
                        landing_slot = Int32(
                            token_node_slot[remote_slot, token_idx]
                        )
                        remote_row = cute.zipped_divide(
                            internode_combine[
                                phase, remote_slot, landing_slot, None
                            ],
                            (hidden_per_thread,),
                        )[(None,), (hidden_tile_idx,)]
                        cute.copy(load_atom, remote_row, term)
                else:
                    cute.copy(load_atom, remote_terms[remote_slot, None], term)
                if has_remote != Int32(0):
                    if cutlass.const_expr(self.use_scalar_math):
                        for i in cutlass.range_constexpr(hidden_per_thread):
                            acc[i] = self._fma(
                                Float32(term[i]), Float32(1.0), acc[i],
                            )
                    else:
                        for i in cutlass.range_constexpr(
                            0, hidden_per_thread, 2
                        ):
                            acc[i], acc[i + 1] = self._fma(
                                (Float32(term[i]), Float32(term[i + 1])),
                                Float32(1.0),
                                (acc[i], acc[i + 1]),
                            )

            out = cute.make_rmem_tensor((hidden_per_thread,), out_dtype)
            out.store(acc.load().to(out_dtype))
            cute.copy(
                cute.make_copy_atom(
                    cute.nvgpu.CopyUniversalOp(),
                    out_dtype,
                    num_bits_per_copy=128,
                ),
                out,
                self._mark_alignment(
                    dst, hidden_per_thread * out_dtype.width // 8,
                ),
            )

