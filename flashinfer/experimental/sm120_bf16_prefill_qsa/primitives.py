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

Small helpers of the experimental SM120 BF16 prefill QSA kernels: CuTe DSL operations on
byte addresses, then inline PTX. HANDWRITTEN_PTX.md gives the reason for each use of PTX.
"""

import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op


# ---- CuTe DSL operations on byte addresses ------------------------------------------
# The kernels compute shared memory addresses as 32-bit integers.


def _shared(addr):
    return cute.make_ptr(cutlass.Int32, addr, cute.AddressSpace.smem)


def popc(x):
    """Number of set bits."""
    return cute.arch.popc(cutlass.Int32(x))


def nonfinite_bf16_pair(word):
    """Not 0 if either BF16 number in a 32-bit word is an infinity or a NaN: its 8
    exponent bits are all 1, so adding 1 to them carries into bit 8 or bit 24."""
    exponents = (word >> 7) & 0x00FF00FF
    return (exponents + 0x00010001) & 0x01000100


def or_shared(addr, val):
    """Atomic OR on shared memory. The result does not depend on the order."""
    cute.arch.atomic_or(_shared(addr), cutlass.Int32(val))


def min_shared(addr, val):
    """Atomic signed minimum on shared memory."""
    cute.arch.atomic_min(_shared(addr), cutlass.Int32(val))


def load_shared(addr):
    """32-bit load from shared memory."""
    return cute.arch.load(_shared(addr), cutlass.Int32)


def store_shared(addr, val):
    """32-bit store to shared memory."""
    cute.arch.store(_shared(addr), cutlass.Int32(val))


def barrier_init(addr, count: int):
    """A phase of the barrier completes after ``count`` arrivals."""
    cute.arch.mbarrier_init(_shared(addr), count)


def barrier_arrive(addr):
    """Arrive with release: this thread's earlier shared memory accesses come first."""
    cute.arch.mbarrier_arrive(_shared(addr))


def barrier_arrive_after_copies(addr):
    """The hardware arrives once all earlier cp.async of this thread have landed.

    All threads of a warp must call this with the same address. The broadcast keeps the compiler
    from folding an offset into the instruction's address, a form for which compute-sanitizer's
    racecheck reports races that are not there.
    """
    addr = cute.arch.shuffle_sync(cutlass.Int32(addr), 0)
    cute.arch.cp_async_mbarrier_arrive_noinc(_shared(addr))


def barrier_wait(addr, parity):
    """Wait, with acquire, until the phase of the given parity has completed."""
    cute.arch.mbarrier_wait(_shared(addr), parity)


# ---- Inline PTX ---------------------------------------------------------------------


def _asm(result, args, text, constraints, *, effects, loc, ip):
    return llvm.inline_asm(
        result,
        [a.ir_value(loc=loc, ip=ip) for a in args],
        text,
        constraints,
        has_side_effects=effects,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def permute_bytes(a, b, sel, *, loc=None, ip=None):
    """Byte k of the result is byte ``(sel >> 4k) & 7`` of {b, a} (a holds bytes 0-3)."""
    return cutlass.Int32(
        _asm(
            T.i32(),
            [cutlass.Int32(a), cutlass.Int32(b), cutlass.Int32(sel)],
            "prmt.b32 $0, $1, $2, $3;",
            "=r,r,r,r",
            effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def keep_in_register(x, *, loc=None, ip=None):
    """The same value, shuffled from the lane to itself.

    ptxas cannot recompute the result from the lane id, so it keeps the value in a
    register instead of rebuilding it at every use.
    """
    return cutlass.Int32(
        _asm(
            T.i32(),
            [cutlass.Int32(x)],
            "{\n\t.reg .u32 sl;\n\tmov.u32 sl, %laneid;\n\t"
            "shfl.sync.idx.b32 $0, $1, sl, 31, -1;\n\t}",
            "=r,r",
            effects=True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def sync_warp(*, loc=None, ip=None):
    """Warp barrier; also orders the memory accesses of the warp's lanes."""
    _asm(
        None,
        [],
        "bar.warp.sync -1;",
        "~{memory}",
        effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def no_speculate(*, loc=None, ip=None):
    """An empty statement with side effects. In a rarely taken branch it stops LLVM
    from running the branch body unconditionally."""
    _asm(None, [], "", "~{memory}", effects=True, loc=loc, ip=ip)


@dsl_user_op
def copy_shared_to_global(saddr, gaddr, *, loc=None, ip=None):
    """Copy 16 bytes from shared to global memory."""
    _asm(
        None,
        [cutlass.Int32(saddr), cutlass.Int64(gaddr)],
        "{\n\t.reg .b32 sv0, sv1, sv2, sv3;\n\t"
        "ld.shared.v4.b32 {sv0, sv1, sv2, sv3}, [$0];\n\t"
        "st.global.v4.b32 [$1], {sv0, sv1, sv2, sv3};\n\t}",
        "r,l,~{memory}",
        effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def copy_async(smem_addr, gmem_addr, src_bytes, size: int, *, loc=None, ip=None):
    """cp.async of ``size`` bytes, of which only the first ``src_bytes`` are read from
    global memory; the rest is written as zeros. With 0 the source is never read."""
    cache = "cg" if size == 16 else "ca"
    _asm(
        None,
        [cutlass.Int32(smem_addr), cutlass.Int64(gmem_addr), cutlass.Int32(src_bytes)],
        f"cp.async.{cache}.shared.global [$0], [$1], {size}, $2;",
        "r,l,r",
        effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def divide_candidate(a, b, *, loc=None, ip=None):
    """A candidate for the correctly rounded a / b, without a branch: a reciprocal
    estimate and one correction. ``divide_is_exact`` tells whether it can be used."""
    return cutlass.Float32(
        _asm(
            T.f32(),
            [cutlass.Float32(a), cutlass.Float32(b)],
            "{\n\t.reg .f32 fy, fq, fr, fnb;\n\trcp.approx.ftz.f32 fy, $2;\n\t"
            "neg.f32 fnb, $2;\n\tmul.rn.f32 fq, $1, fy;\n\t"
            "fma.rn.f32 fr, fnb, fq, $1;\n\tfma.rn.f32 $0, fy, fr, fq;\n\t}",
            "=f,f,f",
            effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def divide_is_exact(a, b, q, *, loc=None, ip=None):
    """1 only if ``q`` is proven to be the IEEE round-to-nearest quotient a / b.

    The test is |q| >= 2^-100 and |fma(-b, q, a)| < RZ(b h), where h is half the gap
    between |q| and the float just below it. h is at most half the gap on either side.

    Why this is enough: let R = |a - b q|, exact. The fma returns RN(R), and T = RZ(b h)
    is a float with T <= b h. If R >= T, then RN(R) >= T, because rounding is monotone
    and T is a float. So the test implies R < T <= b h, hence |a / b - q| < h, and q is
    the one float nearest to a / b. Zeros, subnormals, infinities and NaNs all fail the
    test, and the caller then divides normally.
    """
    return cutlass.Int32(
        _asm(
            T.i32(),
            [cutlass.Float32(a), cutlass.Float32(b), cutlass.Float32(q)],
            "{\n\t.reg .f32 fr, fh, ft, fnb, faq;\n\t.reg .b32 qb, eb;\n\t"
            ".reg .pred pq, pk;\n\t"
            "neg.f32 fnb, $2;\n\tfma.rn.f32 fr, fnb, $3, $1;\n\tabs.f32 fr, fr;\n\t"
            "mov.b32 qb, $3;\n\tadd.s32 eb, qb, -1;\n\t"
            "and.b32 eb, eb, 0x7f800000;\n\tsub.s32 eb, eb, 0x0C000000;\n\t"
            "mov.b32 fh, eb;\n\tmul.rz.f32 ft, $2, fh;\n\tabs.f32 faq, $3;\n\t"
            "setp.ge.f32 pq, faq, 0f0D800000;\n\t"
            "setp.lt.and.f32 pk, fr, ft, pq;\n\tselp.u32 $0, 1, 0, pk;\n\t}",
            "=r,f,f,f",
            effects=False,
            loc=loc,
            ip=ip,
        )
    )
