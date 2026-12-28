# SPDX-License-Identifier: Apache-2.0
"""Apply the original sequence of Householder reflectors to each column independently."""

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint16, Uint32
from cutlass.utils import SmemAllocator

from flashinfer.experimental.deco_bsa_q64._shared.common.expmath import (
    bf16x2,
    u2f,
    warp_sum,
)
from flashinfer.experimental.deco_bsa_q64._shared.common.mem import (
    cp_async16,
    gptr,
    load_invariant,
    load_vector,
    sptr,
    store_vector,
)
from flashinfer.experimental.deco_bsa_q64._shared.constants import INV_SQRT_HEAD_DIM
from flashinfer.experimental.deco_bsa_q64._shared.sm120.ptx.shared import (
    ld_shared_f32_v4_pred,
)

from .basis_stacked import SM_WORK, _uhh_off

FINISH_THREADS = 128
REFLECTOR_FLOATS = 8440
BASIS_FLOATS = 32 * 128
BASIS_STRIDE = SM_WORK + BASIS_FLOATS * 4


@cute.jit
def _apply_block(sm, z, lane, block, count: cutlass.Constexpr):
    start = 4 * block
    row = 4 * lane
    base = sm + (_uhh_off(start) + row - start) * 4
    pitch = (128 - start) * 4
    active = Int32(row >= start)
    vectors = [
        ld_shared_f32_v4_pred(base + (count - 1 - i) * pitch, active)
        for i in range(count)
    ]
    for i in cutlass.range_constexpr(count):
        u = vectors[i]
        dot = warp_sum(u[0] * z[0] + u[1] * z[1] + u[2] * z[2] + u[3] * z[3])
        for j in cutlass.range_constexpr(4):
            z[j] = z[j] - dot * u[j]


@cute.kernel
def finish_basis(had_p: Int64, basis_p: Int64, ut_p: Int64):
    cute.arch.griddepcontrol_launch_dependents()
    tid, _, _ = cute.arch.thread_idx()
    pid, _, _ = cute.arch.block_idx()
    bh, col = pid >> 5, pid & 31
    mem = SmemAllocator()
    sm = Int32(
        mem.allocate_array(Uint32, (SM_WORK + 1024) // 4, byte_alignment=128).toint()
    )
    basis = basis_p + Int64(bh) * BASIS_STRIDE
    for it in cutlass.range_constexpr(17):
        i = tid + it * FINISH_THREADS
        if i < REFLECTOR_FLOATS // 4:
            cp_async16(sm + i * 16, basis + Int64(i) * 16)
    cute.arch.cp_async_commit_group()
    zz = sm + SM_WORK
    signs = zz + 512
    sign = load_invariant(Uint16, had_p + Int64(tid) * 256).to(Uint32) << Uint32(16)
    cute.arch.store(sptr(Uint32, signs + tid * 4), sign)
    cute.arch.cp_async_wait_group(0)
    cute.arch.sync_threads()
    if tid < 32:
        z = cute.make_rmem_tensor((4,), Float32)
        vec = load_invariant(Float32, basis + SM_WORK + (col * 128 + tid * 4) * 4, 4)
        for j in cutlass.range_constexpr(4):
            z[j] = vec[j]
        _apply_block(sm, z, tid, Int32(31), 2)
        for block in cutlass.range(31, unroll=1):
            _apply_block(sm, z, tid, 30 - block, 4)
        store_vector(sptr(Float32, zz + tid * 16, 16), tuple(z[j] for j in range(4)))
    cute.arch.sync_threads()
    acc = Float32(0.0)
    p1 = Uint32(tid & 1) << Uint32(31)
    p2 = Uint32((tid >> 1) & 1) << Uint32(31)
    channel_signs = (Uint32(0), p1, p2, p1 ^ p2)
    for j4 in cutlass.range(32, unroll=4):
        z4 = load_vector(sptr(Float32, zz + j4 * 16, 16), 4)
        s4 = load_vector(sptr(Uint32, signs + j4 * 16, 16), 4)
        parity_sign = Uint32(cute.arch.popc(Uint32((tid >> 2) & j4)) & 1) << Uint32(31)
        for j in cutlass.range_constexpr(4):
            hv = u2f(s4[j] ^ (parity_sign ^ channel_signs[j]))
            acc = acc + hv * z4[j]
    packed = bf16x2(acc * Float32(INV_SQRT_HEAD_DIM), Float32(0.0))
    cute.arch.store(
        gptr(Uint16, ut_p + (Int64(pid) * 128 + tid) * 2), packed.to(Uint16)
    )
