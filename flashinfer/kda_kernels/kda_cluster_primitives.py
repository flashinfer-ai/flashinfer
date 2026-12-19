# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CuTe DSL inline-PTX and host helpers for SM103 cluster-split KDA kernels."""

from __future__ import annotations

import math
from functools import partial, wraps

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import from_dlpack, make_fake_tensor
from cutlass.cutlass_dsl import T as mlir_T
from cutlass.cutlass_dsl import dsl_user_op

from ..cute_dsl.launch import CUTLASS_TYPES
from ..cute_dsl.utils import current_cuda_stream

_CUTLASS_DTYPES = {**CUTLASS_TYPES, torch.uint32: cutlass.Uint32}


class CUDAGraphCompatibleWrapper:
    """DLPack view that avoids producer-stream synchronization during CUDA graph capture."""

    def __init__(self, tensor: torch.Tensor):
        self.tensor = tensor

    def __dlpack__(self, stream=None):
        return self.tensor.__dlpack__(stream=-1)

    def __dlpack_device__(self):
        return self.tensor.__dlpack_device__()


def to_cute(tensor: torch.Tensor, assumed_align: int = 16) -> cute.Tensor:
    return from_dlpack(
        CUDAGraphCompatibleWrapper(tensor.detach()), assumed_align=assumed_align
    )


def tensor_layout(tensor: torch.Tensor):
    return tuple(tensor.shape), tuple(tensor.stride()), tensor.dtype


def current_stream(device=None) -> cuda.CUstream:
    if device is None:
        return current_cuda_stream()
    return cuda.CUstream(torch.cuda.current_stream(device).cuda_stream)


def make_fake_cute_tensor(shape, stride=None, dtype=torch.bfloat16, align: int = 16):
    """Row-major fake CuTe tensor unless explicit ``stride`` is provided."""
    stride = stride or tuple(math.prod(shape[i + 1 :]) for i in range(len(shape)))
    cutlass_dtype = _CUTLASS_DTYPES.get(dtype, dtype)
    return make_fake_tensor(cutlass_dtype, shape, stride, assumed_align=align)


def ptx(assembly, constraints, operands=(), result=None, *, effects, loc=None, ip=None):
    """Emit one verbatim inline-PTX block."""
    if isinstance(result, tuple) and len(result) == 1:
        return (
            ptx(
                assembly,
                constraints,
                operands,
                result[0],
                effects=effects,
                loc=loc,
                ip=ip,
            ),
        )
    if result is None:
        ir_type = None
    elif isinstance(result, tuple):
        ir_type = llvm.StructType.get_literal([dtype.mlir_type for dtype in result])
    else:
        ir_type = result.mlir_type
    value = llvm.inline_asm(
        ir_type,
        [operand.ir_value(loc=loc, ip=ip) for operand in operands],
        assembly,
        constraints,
        has_side_effects=effects,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    if result is None:
        return None
    if isinstance(result, tuple):
        return tuple(
            dtype(llvm.extractvalue(dtype.mlir_type, value, [i], loc=loc, ip=ip))
            for i, dtype in enumerate(result)
        )
    return result(value)


def asm(result=None, *, pure=False):
    """Wrap ``f(*args) -> (code, constraints, operands[, result, pure])`` as an inline-PTX op."""

    def wrap(fn):
        @dsl_user_op
        @wraps(fn)
        def op(*args, loc=None, ip=None, **kwargs):
            code, constraints, operands, *rest = fn(*args, **kwargs)
            res, fx = (*rest, pure)[:2] if rest else (result, pure)
            kinds = [c for c in constraints.split(",") if c[:1] not in ("=", "~", "")]
            values = []
            for kind, v in zip(kinds, operands, strict=True):
                if hasattr(v, "toint"):
                    v = v.toint(loc=loc, ip=ip)
                    v = Int32(v) if kind == "r" else v
                values.append(v)
            return ptx(code, constraints, values, res, effects=not fx, loc=loc, ip=ip)

        return op

    return wrap


def _vector(count: int, first: int = 0):
    names = ",".join(f"${first + i}" for i in range(count))
    return (f".v{count}", "{" + names + "}") if count > 1 else ("", names)


div_rn = partial(cute.math.div, rounding=cute.math.RoundingMode.NEAREST_EVEN)


@asm(Float32, pure=True)
def fma(a, b, c, *, ftz=False):
    return f"fma.rn{'.ftz' if ftz else ''}.f32 $0, $1, $2, $3;", "=f,f,f,f", (a, b, c)


def dot(a, b, acc=None, **kwargs):
    """``fma`` chain over ``zip(a, b)`` from ``acc``, or from ``a[0] * b[0]``."""
    for x, y in zip(a, b, strict=True):
        acc = x * y if acc is None else fma(x, y, acc, **kwargs)
    return acc


@asm(Float32, pure=True)
def sigmoid_reciprocal(denominator: Float32, *, fast_math: bool):
    """1 / (1 + exp(-x)) from its denominator."""
    if fast_math:
        return "div.approx.ftz.f32 $0, 0f3f800000, $1;", "=f,f", (denominator,)
    code = (
        "{\n.reg .f32 r,error,neg_error; .reg .b32 bits; .reg .pred regular;\n"
        "mov.b32 bits,$1; add.u32 bits,bits,0x01800000; and.b32 bits,bits,0x7f800000;\n"
        "setp.gt.u32 regular,bits,0x01ffffff; rcp.approx.ftz.f32 r,$1;\n"
        "fma.rn.f32 error,$1,r,0fbf800000; neg.f32 neg_error,error;\n"
        "fma.rn.f32 $0,r,neg_error,r; @!regular div.rn.f32 $0,0f3f800000,$1;\n}"
    )
    return code, "=f,f", (denominator,)


@cute.jit
def sigmoid(value: Float32, fast_math: cutlass.Constexpr = None):
    """1 / (1 + exp(-x)); correctly rounded when ``fast_math`` is None."""
    if cutlass.const_expr(fast_math is None):
        result = div_rn(Float32(1), Float32(1) + cute.math.exp(-value, fastmath=False))
    else:
        denominator = Float32(1) + cute.math.exp(-value, fastmath=True)
        result = sigmoid_reciprocal(denominator, fast_math=fast_math)
    return result


@asm((Float32, Int32), pure=True)
def reciprocal_guess(denominator):
    """Refined reciprocal fast path (IEEE mode) and predicate indicating validity."""
    code = "{ .reg .f32 r,error,neg_error; .reg .b32 bits; .reg .pred regular; "
    code += "mov.b32 bits,$2; add.u32 bits,bits,0x01800000; "
    code += "and.b32 bits,bits,0x7f800000; setp.gt.u32 regular,bits,0x01ffffff; "
    code += "rcp.approx.ftz.f32 r,$2; fma.rn.f32 error,$2,r,0fbf800000; "
    code += "neg.f32 neg_error,error; fma.rn.f32 $0,r,neg_error,r; "
    return code + "selp.u32 $1,1,0,regular; }", "=f,=r,f", (denominator,)


@asm(Float32, pure=True)
def reciprocal_rn(value):
    return "div.rn.f32 $0,0f3f800000,$1;", "=f,f", (value,)


@cute.jit
def sigmoids(values):
    """Batched ``sigmoid(v, False)`` keeping all fast paths ahead of div fallbacks."""
    count: cutlass.Constexpr = len(values)
    den = [Float32(1) + cute.math.exp(-Float32(v), fastmath=True) for v in values]
    result, regular = zeros(count, Float32), zeros(count, Int32)
    irregular = Int32(0)
    for i in cutlass.range_constexpr(count):
        result[i], regular[i] = reciprocal_guess(den[i])
        irregular |= regular[i] ^ 1
    if irregular != 0:
        for i in cutlass.range_constexpr(count):
            if regular[i] == 0:
                result[i] = reciprocal_rn(den[i])
    return result


def float_bits(value: Float32) -> Int32:
    return Int32(llvm.bitcast(mlir_T.i32(), value.ir_value()))


@asm((Float32, Float32), pure=True)
def unpack_bf16(word: Uint32):
    return "shl.b32 $0,$2,16; and.b32 $1,$2,0xffff0000;", "=f,=f,r", (word,)


@cute.jit
def warp_sum(value: Float32, lanes: cutlass.Constexpr[int] = 32):
    for shift in cutlass.range_constexpr(lanes.bit_length() - 2, -1, -1):
        value += cute.arch.shuffle_sync_bfly(value, 1 << shift)
    return value


@asm((Float32,) * 4, pure=True)
def mma(a, b, accumulator, *, fp8=False, bf16=False):
    """m16n8k16 (FP8: k32) mma.sync."""
    kind = "e4m3" if fp8 else "bf16" if bf16 else "f16"
    code = f"mma.sync.aligned.m16n8k{32 if fp8 else 16}.row.col.f32.{kind}.{kind}.f32 "
    code += "{$0,$1,$2,$3},{$4,$5,$6,$7},{$8,$9},{$10,$11,$12,$13};"
    return code, "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f", (*a, *b, *accumulator)


def mma_into(acc, a, b, **kwargs):
    """``acc += a @ b`` with one ``mma``; ``acc`` is a four-element register view."""
    result = mma(a, b, tuple(acc[k] for k in range(4)), **kwargs)
    for k in range(4):
        acc[k] = result[k]


def at(tensor, *coord):
    """Pointer to ``tensor[coord]``."""
    return tensor.iterator + cute.crd2idx(coord, tensor.layout)


def zeros(shape, dtype):
    tensor = cute.make_rmem_tensor(shape, dtype)
    tensor.fill(0)
    return tensor


def alloc(allocator, dtype, shape, align: int = 16):
    """Row-major ``shape`` tensor from a ``SmemAllocator``."""
    stride = None
    if isinstance(shape, tuple):
        stride = tuple(math.prod(shape[i + 1 :]) for i in range(len(shape)))
    layout_obj = cute.make_layout(shape, stride=stride)
    return allocator.allocate_tensor(dtype, layout_obj, align)


@asm()
def load_words(
    pointer,
    *,
    count: int = 2,
    shared: bool = False,
    evict_first: bool = False,
    mutable: bool = False,
    volatile: bool = False,
    scope=None,
    cache_policy: str = "cg",
    word_type: str = "b32",
    result_type=Uint32,
):
    space = "global" + (f".{cache_policy}" if cache_policy else "")
    if shared:
        space = "shared"
    if volatile:
        space = "volatile.global"
    if scope:
        space = f"relaxed.{scope}.global"
    policy = hint = tail = ""
    if evict_first:
        assert not shared
        space = "global.nc.L1::no_allocate"
        policy = ".reg .b64 pol; createpolicy.fractional.L2::evict_first.b64 pol, 1.0; "
        hint, tail = ".L2::cache_hint", ", pol"
    vector, registers = _vector(count)
    address = f"[${count}]{tail}"
    code = f"{{ {policy}ld.{space}{hint}{vector}.{word_type} {registers}, {address}; }}"
    constraints = ["=f" if result_type is Float32 else "=r"] * count
    constraints += ["r" if shared else "l"] + (["~{memory}"] if scope else [])
    pure = not (shared or mutable or volatile or scope)
    return code, ",".join(constraints), (pointer,), (result_type,) * count, pure


smem_words = partial(load_words, count=4, shared=True, mutable=True)
load_f32x4 = partial(load_words, count=4, result_type=Float32, word_type="f32")
load_bf16x4 = partial(load_words, count=2, cache_policy="nc", word_type="u32")
load_weight_bf16x8 = partial(load_words, count=4, cache_policy="nc", word_type="u32")
load_activation_bf16x4 = partial(load_words, count=2, word_type="u32", mutable=True)
load_activation_bf16x8 = partial(load_words, count=4, word_type="u32", mutable=True)
load_staged = partial(
    load_words, count=4, shared=True, mutable=True, result_type=Float32, word_type="f32"
)


@asm()
def store_f32x4(pointer, values, when=None):
    code = "st.global.v4.f32 [$0], {$1, $2, $3, $4};"
    if when is None:
        return code, "l,f,f,f,f", (pointer, *values)
    code = "{ .reg .pred p; setp.ne.b32 p,$5,0; @p " + code + " }"
    return code, "l,f,f,f,f,r", (pointer, *values, Int32(when))


@asm()
def store_evict_f32x4(pointer, values):
    code = "{ .reg .b64 pol; createpolicy.fractional.L2::evict_first.b64 pol,1.0; "
    code += "st.global.L2::cache_hint.v4.f32 [$0],{$1,$2,$3,$4},pol; }"
    return code, "l,f,f,f,f", (pointer, *values)


@asm()
def push_float(pointer, value, barrier, peer, when=None):
    values = tuple(map(Float32, value if isinstance(value, tuple) else (value,)))
    vector, registers = _vector(len(values), 1)
    b, p, w = (f"${len(values) + i}" for i in (1, 2, 3))
    code = f"{{ .reg .b32 dst,bar; mapa.shared::cluster.u32 dst,$0,{p}; "
    code += f"mapa.shared::cluster.u32 bar,{b},{p}; "
    guard = "" if when is None else f".reg .pred w; setp.ne.b32 w,{w},0; @w "
    code += (
        guard + f"st.async.shared::cluster.mbarrier::complete_tx::bytes{vector}.b32 "
    )
    code += f"[dst],{registers},[bar]; }}"
    constraints = "r" + ",f" * len(values) + ",r,r" + ",r" * (when is not None)
    operands = (pointer, *values, barrier, Int32(peer))
    operands += () if when is None else (Int32(when),)
    return code, constraints + ",~{memory}", operands


@asm()
def copy_g2s(dst, src, size=16, barrier=None, *, evict_first: bool = False):
    operands = [dst, src]
    policy = hint = tail = ""
    if evict_first:
        policy = ".reg .b64 pol; createpolicy.fractional.L2::evict_first.b64 pol, 1.0; "
        hint, tail = ".L2::cache_hint", ", pol"
    if barrier is None:
        assert size == 16
        code = f"cp.async.cg.shared.global{hint} [$0], [$1], 16{tail};"
    else:
        operands.append(barrier)
        if not isinstance(size, int):
            operands.append(size)
            size = "$3"
        code = (
            "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes"
            f"{hint} [$0], [$1], {size}, [$2]{tail};"
        )
    constraints = ",".join(["r", "l"] + ["r"] * (len(operands) - 2))
    return "{ " + policy + code + " }", constraints, operands


@asm(Int32)
def try_wait(barrier, phase=0, *, test: bool = False, scope: str = "cluster"):
    op, parity = ("test_wait", "0") if test else ("try_wait", "$2")
    code = f"{{ .reg .pred p; mbarrier.{op}.parity.acquire.{scope}.shared::cta.b64 "
    code += f"p,[$1],{parity}; selp.u32 $0,1,0,p; }}"
    if test:
        return code, "=r,r", (barrier,)
    return code, "=r,r,r,~{memory}", (barrier, Int32(phase))


@cute.jit
def wait(barrier, phase=0, test: cutlass.Constexpr[bool] = False, scope="cluster"):
    done = try_wait(barrier, phase, test=test, scope=scope)
    while done == 0:
        done = try_wait(barrier, phase, test=test, scope=scope)


def launch(kernel, args, grid, block, cluster=None, pdl: bool = True, **options):
    """Launch kernel(args[:-1]) on stream args[-1]."""
    dim = lambda d: d if isinstance(d, tuple) else (d, 1, 1)
    if cluster is not None:
        options["cluster"] = dim(cluster)
    kernel(args[:-1]).launch(
        grid=dim(grid), block=dim(block), stream=args[-1], use_pdl=pdl, **options
    )
