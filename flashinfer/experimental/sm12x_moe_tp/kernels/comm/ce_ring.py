# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Pipelined Copy Engine ring collectives (ReduceScatter and AllReduce) for SM120 PCIe."""

import ctypes
import enum
from typing import Dict, List, Optional, Tuple, Type

import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
from cuda.bindings import driver as cuda_drv
import torch
import torch.distributed as dist

from .....comm.cuda_ipc import cudart
from .....comm.pcie_ipc_collectives._lifecycle import joint_check
from .....utils import ceil_div
from .ipc_primitives import add_bf16x2, gmem_to_rmem, rmem_to_gmem

_CUDART = ctypes.CDLL("libcudart.so")
_CUDART.cudaMemcpyAsync.argtypes = [
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_int,
    ctypes.c_void_p,
]
_CUDART.cudaMemcpyAsync.restype = ctypes.c_int
_CUDA_MEMCPY_D2D = 3

_WAIT_EQ = cuda_drv.CUstreamWaitValue_flags.CU_STREAM_WAIT_VALUE_EQ.value
_WAIT_GEQ = cuda_drv.CUstreamWaitValue_flags.CU_STREAM_WAIT_VALUE_GEQ.value
_WRITE_DEFAULT = cuda_drv.CUstreamWriteValue_flags.CU_STREAM_WRITE_VALUE_DEFAULT.value

CE_ADD_DEFAULT_CTAS = 8
CE_ADD_IDLE_CTAS = 64
CE_ADD_THREADS = 512
CE_RING_FLAG_STRIDE_BYTES = 128
CE_PIPED_MAX_BANDS = 4
CE_PIPED_MAX_DEPTH = 4


class RingAddMode(enum.Enum):
    ADD_CONTIG = enum.auto()
    ADD_STRIDED = enum.auto()
    ADD_DUAL = enum.auto()
    COPY_CONTIG = enum.auto()
    COPY_STRIDED = enum.auto()


def _chk(rc: int, msg: str):
    if rc != 0:
        raise RuntimeError(f"CUDA runtime error {rc} in {msg}")


def _drv_chk(res, msg: str):
    err = res[0] if isinstance(res, tuple) else res
    if err != cuda_drv.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"CUDA driver error {err} in {msg}")


def _d2d_async(dst_ptr: int, src_ptr: int, nbytes: int, stream: torch.cuda.Stream):
    _chk(
        _CUDART.cudaMemcpyAsync(
            ctypes.c_void_p(dst_ptr),
            ctypes.c_void_p(src_ptr),
            nbytes,
            _CUDA_MEMCPY_D2D,
            ctypes.c_void_p(stream.cuda_stream),
        ),
        "cudaMemcpyAsync D2D",
    )


def _wait_u32(stream: torch.cuda.Stream, addr: int, val: int, flags: int):
    _drv_chk(
        cuda_drv.cuStreamWaitValue32(
            cuda_drv.CUstream(stream.cuda_stream),
            cuda_drv.CUdeviceptr(addr),
            val,
            flags,
        ),
        f"cuStreamWaitValue32(val={val})",
    )


def _write_u32(stream: torch.cuda.Stream, addr: int, val: int):
    _drv_chk(
        cuda_drv.cuStreamWriteValue32(
            cuda_drv.CUstream(stream.cuda_stream),
            cuda_drv.CUdeviceptr(addr),
            val,
            _WRITE_DEFAULT,
        ),
        f"cuStreamWriteValue32(val={val})",
    )


class RingAddOp:
    """Vectorized 16B BF16 reduce/copy kernel (ILP=4) for Copy Engine ring hops."""

    def __init__(
        self,
        grid_x: int = CE_ADD_DEFAULT_CTAS,
        threads: int = CE_ADD_THREADS,
        *,
        mode: RingAddMode = RingAddMode.ADD_CONTIG,
    ):
        if not isinstance(mode, RingAddMode):
            raise TypeError(f"mode must be RingAddMode, got {mode!r}")
        self.grid_x = int(grid_x)
        self.threads = int(threads)
        self.mode = mode

    @cute.jit
    def _strided_ofs(
        self,
        idx: cutlass.Int32,
        row_begin: cutlass.Int32,
        band_packs_shift: cutlass.Int32,
        band_packs_mask: cutlass.Int32,
        band_col_pack_begin: cutlass.Int32,
        out_row_packs: cutlass.Int64,
    ) -> cutlass.Int64:
        i64 = cutlass.Int64
        r = row_begin + (idx >> band_packs_shift)
        c = band_col_pack_begin + (idx & band_packs_mask)
        return (r.to(i64) * out_row_packs + c.to(i64)) * i64(16)

    @cute.jit
    def _store_pack(
        self,
        idx: cutlass.Int32,
        in_ofs: cutlass.Int64,
        v0,
        v1,
        v2,
        v3,
        contig_dst_ptr: cutlass.Int64,
        out_ptr: cutlass.Int64,
        valid_packs: cutlass.Int32,
        row_begin: cutlass.Int32,
        band_packs_shift: cutlass.Int32,
        band_packs_mask: cutlass.Int32,
        band_col_pack_begin: cutlass.Int32,
        out_row_packs: cutlass.Int64,
    ):
        if cutlass.const_expr(self.mode is RingAddMode.COPY_CONTIG):
            rmem_to_gmem(out_ptr + in_ofs, v0, v1, v2, v3, volatile=False)
        elif cutlass.const_expr(
            self.mode in (RingAddMode.COPY_STRIDED, RingAddMode.ADD_STRIDED)
        ):
            ofs = self._strided_ofs(
                idx,
                row_begin,
                band_packs_shift,
                band_packs_mask,
                band_col_pack_begin,
                out_row_packs,
            )
            rmem_to_gmem(out_ptr + ofs, v0, v1, v2, v3, volatile=False)
        else:
            rmem_to_gmem(contig_dst_ptr + in_ofs, v0, v1, v2, v3, volatile=False)
            if cutlass.const_expr(self.mode is RingAddMode.ADD_DUAL):
                if idx < valid_packs:
                    ofs = self._strided_ofs(
                        idx,
                        row_begin,
                        band_packs_shift,
                        band_packs_mask,
                        band_col_pack_begin,
                        out_row_packs,
                    )
                    rmem_to_gmem(out_ptr + ofs, v0, v1, v2, v3, volatile=False)

    @cute.jit
    def __call__(
        self,
        a_ptr: cutlass.Int64,
        b_ptr: cutlass.Int64,
        contig_dst_ptr: cutlass.Int64,
        out_ptr: cutlass.Int64,
        total_packs: cutlass.Int32,
        valid_packs: cutlass.Int32,
        row_begin: cutlass.Int32,
        band_packs_shift: cutlass.Int32,
        band_packs_mask: cutlass.Int32,
        band_col_pack_begin: cutlass.Int32,
        out_row_packs: cutlass.Int32,
        stream,
    ):
        self.kernel(
            a_ptr,
            b_ptr,
            contig_dst_ptr,
            out_ptr,
            total_packs,
            valid_packs,
            row_begin,
            band_packs_shift,
            band_packs_mask,
            band_col_pack_begin,
            out_row_packs,
        ).launch(
            grid=[self.grid_x, 1, 1],
            block=[self.threads, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        a_ptr: cutlass.Int64,
        b_ptr: cutlass.Int64,
        contig_dst_ptr: cutlass.Int64,
        out_ptr: cutlass.Int64,
        total_packs: cutlass.Int32,
        valid_packs: cutlass.Int32,
        row_begin: cutlass.Int32,
        band_packs_shift: cutlass.Int32,
        band_packs_mask: cutlass.Int32,
        band_col_pack_begin: cutlass.Int32,
        out_row_packs: cutlass.Int32,
    ):
        i32, i64 = cutlass.Int32, cutlass.Int64
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        stride = i32(self.grid_x * self.threads)
        idx = bidx * i32(self.threads) + tidx
        orp64 = out_row_packs.to(i64)
        is_copy = self.mode in (RingAddMode.COPY_CONTIG, RingAddMode.COPY_STRIDED)
        n_loop = (
            valid_packs
            if cutlass.const_expr(
                self.mode
                in (
                    RingAddMode.ADD_STRIDED,
                    RingAddMode.COPY_CONTIG,
                    RingAddMode.COPY_STRIDED,
                )
            )
            else total_packs
        )
        limit4 = n_loop - stride * i32(3)

        # Issue 4 independent 16B loads per thread before arithmetic/stores to saturate HBM.
        while idx < limit4:
            ids = tuple(idx + stride * i32(u) for u in range(4))
            ofs = tuple(ids[u].to(i64) * i64(16) for u in range(4))
            va = tuple(gmem_to_rmem(a_ptr + ofs[u], volatile=False) for u in range(4))
            if cutlass.const_expr(is_copy):
                vs = va
            else:
                vb = tuple(
                    gmem_to_rmem(b_ptr + ofs[u], volatile=False) for u in range(4)
                )
                vs = tuple(
                    tuple(add_bf16x2(va[u][c], vb[u][c]) for c in range(4))
                    for u in range(4)
                )
            for u in cutlass.range_constexpr(4):
                self._store_pack(
                    ids[u],
                    ofs[u],
                    vs[u][0],
                    vs[u][1],
                    vs[u][2],
                    vs[u][3],
                    contig_dst_ptr,
                    out_ptr,
                    valid_packs,
                    row_begin,
                    band_packs_shift,
                    band_packs_mask,
                    band_col_pack_begin,
                    orp64,
                )
            idx = idx + stride * i32(4)

        while idx < n_loop:
            in_ofs = idx.to(i64) * i64(16)
            a0, a1, a2, a3 = gmem_to_rmem(a_ptr + in_ofs, volatile=False)
            if cutlass.const_expr(not is_copy):
                b0, b1, b2, b3 = gmem_to_rmem(b_ptr + in_ofs, volatile=False)
                a0, a1, a2, a3 = (
                    add_bf16x2(a0, b0),
                    add_bf16x2(a1, b1),
                    add_bf16x2(a2, b2),
                    add_bf16x2(a3, b3),
                )
            self._store_pack(
                idx,
                in_ofs,
                a0,
                a1,
                a2,
                a3,
                contig_dst_ptr,
                out_ptr,
                valid_packs,
                row_begin,
                band_packs_shift,
                band_packs_mask,
                band_col_pack_begin,
                orp64,
            )
            idx = idx + stride


_COMPILED_RING_ADD: Dict[Tuple[int, RingAddMode], object] = {}


def _get_ring_add_kernels(
    grid_x: int, device: torch.device, modes: Tuple[RingAddMode, ...]
):
    stream = cuda_drv.CUstream(torch.cuda.current_stream(device).cuda_stream)
    ops = {}
    for mode in modes:
        key = (grid_x, mode)
        if key not in _COMPILED_RING_ADD:
            _COMPILED_RING_ADD[key] = cute.compile(
                RingAddOp(grid_x=grid_x, threads=CE_ADD_THREADS, mode=mode),
                cutlass.Int64(0),
                cutlass.Int64(0),
                cutlass.Int64(0),
                cutlass.Int64(0),
                cutlass.Int32(1),
                cutlass.Int32(1),
                cutlass.Int32(0),
                cutlass.Int32(7),
                cutlass.Int32(127),
                cutlass.Int32(0),
                cutlass.Int32(512),
                stream,
            )
        ops[mode] = _COMPILED_RING_ADD[key]
    return ops


@dsl_user_op
def _ld_acquire_sys_u32(addr: cutlass.Int64, *, loc=None, ip=None) -> cutlass.Int32:
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [addr.ir_value(loc=loc, ip=ip)],
            "ld.acquire.sys.global.u32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_volatile_u32(addr: cutlass.Int64, val: cutlass.Int32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [addr.ir_value(loc=loc, ip=ip), val.ir_value(loc=loc, ip=ip)],
        "st.volatile.global.u32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _read_globaltimer_i64(*, loc=None, ip=None) -> cutlass.Int64:
    return cutlass.Int64(
        llvm.inline_asm(
            T.i64(),
            [],
            "mov.u64 $0, %globaltimer;",
            "=l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


CE_SPIN_TIMEOUT_NS = 10_000_000_000


class BinaryWaitClearOp:
    """Single-thread SM120 binary flag spin-wait with clean globaltimer exit and volatile clear."""

    def __init__(self, timeout_ns: int = CE_SPIN_TIMEOUT_NS):
        self.timeout_ns = int(timeout_ns)

    @cute.jit
    def __call__(self, flag_addr: cutlass.Int64, stream):
        self.kernel(flag_addr).launch(grid=[1, 1, 1], block=[32, 1, 1], stream=stream)

    @cute.kernel
    def kernel(self, flag_addr: cutlass.Int64):
        i32, i64 = cutlass.Int32, cutlass.Int64
        tidx, _, _ = cute.arch.thread_idx()
        if tidx == i32(0):
            val = _ld_acquire_sys_u32(flag_addr)
            timed_out = i32(0)
            if val < i32(1):
                start = _read_globaltimer_i64()
                iters = i32(0)
                while val < i32(1) and timed_out == i32(0):
                    iters = iters + i32(1)
                    if (iters & i32(4095)) == i32(0):
                        if _read_globaltimer_i64() - start > i64(self.timeout_ns):
                            timed_out = i32(1)
                    if timed_out == i32(0):
                        val = _ld_acquire_sys_u32(flag_addr)
            if timed_out == i32(0):
                _st_volatile_u32(flag_addr, i32(0))


_COMPILED_WAIT_CLEAR: Dict[int, object] = {}


def _get_binary_wait_clear_kernel(
    device: torch.device, timeout_ns: int = CE_SPIN_TIMEOUT_NS
):
    hit = _COMPILED_WAIT_CLEAR.get(timeout_ns)
    if hit is None:
        stream = cuda_drv.CUstream(torch.cuda.current_stream(device).cuda_stream)
        hit = cute.compile(BinaryWaitClearOp(timeout_ns), cutlass.Int64(0), stream)
        _COMPILED_WAIT_CLEAR[timeout_ns] = hit
    return hit


def _compute_piped_row_geometry(
    t_work: int, world: int, slow_hops: int, w_big: int, depth: int
) -> Tuple[List[int], List[int]]:
    """Derive uneven row chunk boundaries and piece counts matching fabric slow hops."""
    big = [False] * world
    for h in range(world):
        if (slow_hops >> h) & 1:
            big[(h + 1) % world] = True
            big[(h + 2) % world] = True
    num_big = sum(1 for flag in big if flag)
    even = num_big == 0 or num_big == world
    wb = w_big
    if not even and world > 2 * num_big:
        cap = 2 * (world - num_big) // (world - 2 * num_big)
        wb = min(wb, cap)
    weights = [1 if even else (wb if big[c] else 1) for c in range(world)]
    pieces = [depth if (even or big[c]) else 1 for c in range(world)]
    total_w = sum(weights)
    starts = [0] * (world + 1)
    acc = 0
    for c in range(world):
        starts[c] = (t_work * acc) // total_w
        acc += weights[c]
    starts[world] = t_work
    for c in range(world):
        rlen = starts[c + 1] - starts[c]
        if rlen < pieces[c]:
            pieces[c] = max(1, rlen)
    return starts, pieces


def _split_rows(total_rows: int, num_pieces: int) -> List[Tuple[int, int]]:
    base = total_rows // num_pieces
    rem = total_rows % num_pieces
    pieces = []
    cur = 0
    for i in range(num_pieces):
        ln = base + (1 if i < rem else 0)
        if ln > 0:
            pieces.append((cur, ln))
            cur += ln
    return pieces


class _RingSlotTracker:
    """Per-call circular IPC slot and event state shared across ring phases."""

    def __init__(
        self, ring_slots: int, total_transfers: int, ev_pool: List[torch.cuda.Event]
    ):
        self.ring_slots = ring_slots
        self.slot_total_u = [0] * ring_slots
        for x in range(total_transfers):
            self.slot_total_u[x % ring_slots] += 1
        self.slot_u = [0] * ring_slots
        self.xfer_id = 0
        self.ev_pool = ev_pool
        self.ev_idx = 0
        self.ev_add_done: Dict[Tuple[int, int], torch.cuda.Event] = {}
        self.ev_src_done: Dict[Tuple[int, int], torch.cuda.Event] = {}

    def next_event(self) -> torch.cuda.Event:
        if self.ev_idx >= len(self.ev_pool):
            self.ev_pool.append(torch.cuda.Event())
        ev = self.ev_pool[self.ev_idx]
        self.ev_idx += 1
        return ev

    def next_slot(self) -> Tuple[int, int, int]:
        slot = self.xfer_id % self.ring_slots
        self.xfer_id += 1
        self.slot_u[slot] += 1
        return slot, self.slot_u[slot], self.slot_total_u[slot]


class CuteDslSm120PcieCeRingBase:
    """Shared IPC ring storage, 0-SM MemOp handshake, and phase primitives."""

    REQUIRED_MODES: Tuple[RingAddMode, ...] = (
        RingAddMode.ADD_CONTIG,
        RingAddMode.ADD_STRIDED,
    )
    NEEDS_LOCAL_ACC: bool = True

    def __init__(
        self,
        group,
        device: torch.device,
        max_slot_bytes: int,
        ring_order: Tuple[int, ...],
        *,
        ring_slots: int = 4,
        ce_add_ctas: int = CE_ADD_DEFAULT_CTAS,
        max_pieces: int = 4,
        slow_hops: int = 0,
    ):
        self.group = group
        self.device = device
        self.rank = dist.get_rank(group)
        self.world = dist.get_world_size(group)
        assert self.world in (2, 4, 8)
        assert len(ring_order) == self.world and set(ring_order) == set(
            range(self.world)
        )
        self.order = tuple(ring_order)
        self.my_pos = self.order.index(self.rank)
        self.send_rank = self.order[(self.my_pos + 1) % self.world]
        self.recv_rank = self.order[(self.my_pos - 1) % self.world]

        self.ring_slots = int(ring_slots)
        self.ce_add_ctas = int(ce_add_ctas)
        self.max_pieces = int(max_pieces)
        self.slow_hops = int(slow_hops)
        self._init_slab_layout(int(max_slot_bytes))

        self._export = None
        self._opened: Dict[int, int] = {}
        self._closed = False
        self.peer_slab_ptrs: List[int] = [0] * self.world

        with torch.cuda.device(device):
            error, handle = None, None
            try:
                ptr_obj = cudart.cudaMalloc(self.ipc_slab_bytes)
                self._export = int(ptr_obj.value)
                _chk(
                    _CUDART.cudaMemset(
                        ctypes.c_void_p(self._export),
                        ctypes.c_int(0),
                        ctypes.c_size_t(self.ipc_slab_bytes),
                    ),
                    "cudaMemset ce_ring slab",
                )
                torch.cuda.synchronize(device)
                handle = cudart.cudaIpcGetMemHandle(ptr_obj)
            except Exception as exception:
                error = f"{type(exception).__name__}: {exception}"
            try:
                entries = joint_check(
                    group,
                    self.world,
                    dict(error=error, handle=handle),
                    "exporting CE ring IPC",
                    collective_name="SM120 TP MoE",
                    require_identical=False,
                )
            except Exception:
                self.destroy()
                raise

            error = None
            try:
                for peer, entry in enumerate(entries):
                    if peer == self.rank:
                        self.peer_slab_ptrs[peer] = self._export
                    else:
                        ptr = int(cudart.cudaIpcOpenMemHandle(entry["handle"]).value)
                        self._opened[peer] = ptr
                        self.peer_slab_ptrs[peer] = ptr
                self.local_acc = torch.empty(
                    self._local_acc_shape(),
                    dtype=torch.uint8,
                    device=device,
                )
                self.copy_stream = torch.cuda.Stream(device=device, priority=-1)
                self.comm_stream = torch.cuda.Stream(device=device, priority=-1)
                self.ops = _get_ring_add_kernels(
                    self.ce_add_ctas, device, self.REQUIRED_MODES
                )
                self._init_extra_kernels(device)
                self._ev_pool: List[torch.cuda.Event] = [
                    torch.cuda.Event() for _ in range(512)
                ]
                torch.cuda.synchronize(device)
            except Exception as exception:
                error = f"{type(exception).__name__}: {exception}"
            try:
                joint_check(
                    group,
                    self.world,
                    dict(error=error),
                    "binding CE ring IPC",
                    collective_name="SM120 TP MoE",
                )
            except Exception:
                self.destroy()
                raise

    def _init_slab_layout(self, max_slot_bytes: int):
        self.slot_bytes = ceil_div(max_slot_bytes, 256) * 256
        self.ring_buf_ofs = 0
        self.ring_ready_ofs = self.ring_slots * self.slot_bytes
        self.ring_ack_ofs = (
            self.ring_ready_ofs + self.ring_slots * CE_RING_FLAG_STRIDE_BYTES
        )
        self.ipc_slab_bytes = (
            ceil_div(
                self.ring_ack_ofs + self.ring_slots * CE_RING_FLAG_STRIDE_BYTES, 256
            )
            * 256
        )

    def _local_acc_shape(self) -> Tuple[int, ...]:
        acc_parities = 2 if (self.NEEDS_LOCAL_ACC and self.world > 2) else 0
        return (acc_parities, self.max_pieces, self.slot_bytes)

    def _init_extra_kernels(self, device: torch.device):
        del device

    def aliases_ipc(self, tensor: torch.Tensor) -> bool:
        if self._closed or not tensor.numel():
            return False
        start = tensor.data_ptr()
        end = start + tensor.numel() * tensor.element_size()
        nbytes = self.ipc_slab_bytes
        return any(
            p is not None and p < end and start < p + nbytes
            for p in (self._export, *self._opened.values())
        )

    def internal_tensors(self) -> List[torch.Tensor]:
        return (
            [self.local_acc]
            if isinstance(getattr(self, "local_acc", None), torch.Tensor)
            else []
        )

    def _recv_ptr(self, peer: int, slot: int) -> int:
        return self.peer_slab_ptrs[peer] + self.ring_buf_ofs + slot * self.slot_bytes

    def _ready_addr(self, peer: int, slot: int) -> int:
        return (
            self.peer_slab_ptrs[peer]
            + self.ring_ready_ofs
            + slot * CE_RING_FLAG_STRIDE_BYTES
        )

    def _ack_addr(self, peer: int, slot: int) -> int:
        return (
            self.peer_slab_ptrs[peer]
            + self.ring_ack_ofs
            + slot * CE_RING_FLAG_STRIDE_BYTES
        )

    def _acc_ptr(self, parity: int, k_idx: int) -> int:
        return (
            self.local_acc.data_ptr()
            + (parity * self.max_pieces + k_idx) * self.slot_bytes
        )

    def _emit_send(self, slot: int, u: int, src_ptr: int, nbytes: int):
        my_ack = self._ack_addr(self.rank, slot)
        peer_ready = self._ready_addr(self.send_rank, slot)
        if u == 1:
            _wait_u32(self.copy_stream, my_ack, 0, _WAIT_EQ)
            _write_u32(self.copy_stream, my_ack, 1)
        else:
            _wait_u32(self.copy_stream, my_ack, u, _WAIT_EQ)
        _d2d_async(
            self._recv_ptr(self.send_rank, slot), src_ptr, nbytes, self.copy_stream
        )
        _write_u32(self.copy_stream, peer_ready, u)

    def _emit_recv_ack(self, slot: int, u: int, total_u: int):
        prev_ack = self._ack_addr(self.recv_rank, slot)
        if u < total_u:
            _write_u32(self.comm_stream, prev_ack, u + 1)
        else:
            _write_u32(self.comm_stream, self._ready_addr(self.rank, slot), 0)
            _write_u32(self.comm_stream, prev_ack, 0)

    def _launch_op(
        self,
        mode: RingAddMode,
        a_ptr: int,
        b_ptr: int = 0,
        contig_dst_ptr: int = 0,
        out_ptr: int = 0,
        total_packs: int = 0,
        valid_packs: int = 0,
        row_begin: int = 0,
        band_packs_shift: int = 0,
        band_packs_mask: int = 0,
        band_col_pack_begin: int = 0,
        out_row_packs: int = 0,
    ):
        self.ops[mode](
            cutlass.Int64(a_ptr),
            cutlass.Int64(b_ptr),
            cutlass.Int64(contig_dst_ptr),
            cutlass.Int64(out_ptr),
            cutlass.Int32(total_packs),
            cutlass.Int32(valid_packs),
            cutlass.Int32(row_begin),
            cutlass.Int32(band_packs_shift),
            cutlass.Int32(band_packs_mask),
            cutlass.Int32(band_col_pack_begin),
            cutlass.Int32(out_row_packs),
            cuda_drv.CUstream(self.comm_stream.cuda_stream),
        )

    def _enter_streams(
        self,
        tracker: _RingSlotTracker,
        caller_stream: Optional[torch.cuda.Stream],
        fork_event: Optional[torch.cuda.Event],
    ) -> torch.cuda.Stream:
        stream = caller_stream or torch.cuda.current_stream(self.device)
        if fork_event is None:
            fork_event = tracker.next_event()
            fork_event.record(stream)
        self.copy_stream.wait_event(fork_event)
        self.comm_stream.wait_event(fork_event)
        return stream

    def _leave_streams(
        self,
        tracker: _RingSlotTracker,
        caller_stream: torch.cuda.Stream,
        local_in: torch.Tensor,
        out: torch.Tensor,
        join_caller: bool,
    ):
        if join_caller:
            ev_copy = tracker.next_event()
            ev_comm = tracker.next_event()
            ev_copy.record(self.copy_stream)
            ev_comm.record(self.comm_stream)
            caller_stream.wait_event(ev_copy)
            caller_stream.wait_event(ev_comm)
            local_in.record_stream(self.copy_stream)
            local_in.record_stream(self.comm_stream)
            out.record_stream(self.comm_stream)

    def _wait_band_ready(
        self, tracker: _RingSlotTracker, band_ready_ptr: Optional[int], band: int
    ):
        if band_ready_ptr is not None:
            _wait_u32(self.copy_stream, band_ready_ptr + band * 4, 1, _WAIT_GEQ)
            ev = tracker.next_event()
            ev.record(self.copy_stream)
            self.comm_stream.wait_event(ev)

    def _run_reduce_scatter_band(
        self,
        tracker: _RingSlotTracker,
        *,
        band_base: int,
        out_base: int,
        num_bands: int,
        shard_rows: int,
        row_bytes: int,
        band_packs: int,
        band_packs_shift: int,
        band_packs_mask: int,
        band_col_pack_begin: int,
        out_row_packs: int,
        pieces: List[Tuple[int, int]],
        emit_dual_for_all_gather: bool,
        t_valid: int = 0,
    ):
        """Execute P-1 ReduceScatter ring hops for one band (shared by RS and AllReduce)."""
        world = self.world
        hops = world - 1
        chunk_stride_bytes = shard_rows * row_bytes
        hidden_row_bytes = out_row_packs * 16

        for h in range(hops):
            send_chunk = self.order[(self.my_pos - 1 - h) % world]
            recv_chunk = self.order[(self.my_pos - 2 - h) % world]
            is_last_hop = h == (hops - 1)
            write_par = h & 1
            read_par = (h - 1) & 1

            for k_idx, (r_start, r_len) in enumerate(pieces):
                slot, u, tot_u = tracker.next_slot()
                nbytes = r_len * row_bytes
                piece_packs = r_len * band_packs

                if h == 0:
                    src_ptr = (
                        band_base
                        + send_chunk * chunk_stride_bytes
                        + r_start * row_bytes
                    )
                else:
                    self.copy_stream.wait_event(tracker.ev_add_done[(read_par, k_idx)])
                    src_ptr = self._acc_ptr(read_par, k_idx)

                self._emit_send(slot, u, src_ptr, nbytes)
                if h > 0:
                    ev_sd = tracker.next_event()
                    ev_sd.record(self.copy_stream)
                    tracker.ev_src_done[(read_par, k_idx)] = ev_sd

                _wait_u32(
                    self.comm_stream, self._ready_addr(self.rank, slot), u, _WAIT_EQ
                )
                recv_ptr = self._recv_ptr(self.rank, slot)
                local_ptr = (
                    band_base + recv_chunk * chunk_stride_bytes + r_start * row_bytes
                )

                if not is_last_hop:
                    prev_sd = tracker.ev_src_done.get((write_par, k_idx))
                    if prev_sd is not None:
                        self.comm_stream.wait_event(prev_sd)
                    self._launch_op(
                        RingAddMode.ADD_CONTIG,
                        local_ptr,
                        recv_ptr,
                        contig_dst_ptr=self._acc_ptr(write_par, k_idx),
                        total_packs=piece_packs,
                        valid_packs=piece_packs,
                    )
                    ev_ad = tracker.next_event()
                    ev_ad.record(self.comm_stream)
                    tracker.ev_add_done[(write_par, k_idx)] = ev_ad
                elif emit_dual_for_all_gather:
                    assert recv_chunk == self.rank
                    prev_sd = tracker.ev_src_done.get((write_par, k_idx))
                    if prev_sd is not None:
                        self.comm_stream.wait_event(prev_sd)
                    global_r0 = self.rank * shard_rows + r_start
                    v_rows = max(0, min(r_len, t_valid - global_r0))
                    self._launch_op(
                        RingAddMode.ADD_DUAL,
                        local_ptr,
                        recv_ptr,
                        contig_dst_ptr=self._acc_ptr(write_par, k_idx),
                        out_ptr=out_base,
                        total_packs=piece_packs,
                        valid_packs=v_rows * band_packs,
                        row_begin=global_r0,
                        band_packs_shift=band_packs_shift,
                        band_packs_mask=band_packs_mask,
                        band_col_pack_begin=band_col_pack_begin,
                        out_row_packs=out_row_packs,
                    )
                    ev_ad = tracker.next_event()
                    ev_ad.record(self.comm_stream)
                    tracker.ev_add_done[(write_par, k_idx)] = ev_ad
                else:
                    assert recv_chunk == self.rank
                    if num_bands == 1:
                        self._launch_op(
                            RingAddMode.ADD_CONTIG,
                            local_ptr,
                            recv_ptr,
                            contig_dst_ptr=out_base + r_start * hidden_row_bytes,
                            total_packs=piece_packs,
                            valid_packs=piece_packs,
                        )
                    else:
                        self._launch_op(
                            RingAddMode.ADD_STRIDED,
                            local_ptr,
                            recv_ptr,
                            out_ptr=out_base,
                            total_packs=piece_packs,
                            valid_packs=piece_packs,
                            row_begin=r_start,
                            band_packs_shift=band_packs_shift,
                            band_packs_mask=band_packs_mask,
                            band_col_pack_begin=band_col_pack_begin,
                            out_row_packs=out_row_packs,
                        )

                self._emit_recv_ack(slot, u, tot_u)

    def choose_num_pieces(self, transfer_bytes: int, num_bands: int) -> int:
        min_k = max(1, ceil_div(transfer_bytes, self.slot_bytes))
        k = max(2, min_k) if (num_bands == 1 and self.world == 2) else min_k
        if k > self.max_pieces:
            raise ValueError(
                f"CE ring piece bytes exceed workspace slot capacity ({transfer_bytes} B)"
            )
        return k

    def run(
        self,
        local_in: torch.Tensor,
        out: torch.Tensor,
        *,
        t_valid: Optional[int] = None,
        num_pieces: Optional[int] = None,
        caller_stream: Optional[torch.cuda.Stream] = None,
        band_ready_ptr: Optional[int] = None,
        fork_event: Optional[torch.cuda.Event] = None,
        join_caller: bool = True,
    ):
        raise NotImplementedError

    def destroy(self):
        if self._closed:
            return
        with torch.cuda.device(self.device):
            error = None
            try:
                torch.cuda.synchronize(self.device)
            except Exception as exception:
                error = f"{type(exception).__name__}: {exception}"
            joint_check(
                self.group,
                self.world,
                dict(error=error),
                "waiting for CE ring IPC users",
                collective_name="SM120 TP MoE",
            )
            errors = []
            for rank, ptr in list(self._opened.items()):
                try:
                    cudart.cudaIpcCloseMemHandle(ctypes.c_void_p(ptr))
                    del self._opened[rank]
                except Exception as exception:
                    errors.append(f"rank{rank}: {exception}")
            joint_check(
                self.group,
                self.world,
                dict(error=None if not errors else "; ".join(errors)),
                "closing CE ring IPC mappings",
                collective_name="SM120 TP MoE",
            )
            error = None
            try:
                if self._export is not None:
                    cudart.cudaFree(ctypes.c_void_p(self._export))
                    self._export = None
            except Exception as exception:
                error = f"{type(exception).__name__}: {exception}"
            joint_check(
                self.group,
                self.world,
                dict(error=error),
                "freeing CE ring IPC export",
                collective_name="SM120 TP MoE",
            )
            self.local_acc = None
            self._closed = True


class CuteDslSm120PcieCeReduceScatter(CuteDslSm120PcieCeRingBase):
    """Pipelined flat-ring Copy Engine ReduceScatter for TP2, TP4, and TP8."""

    def run(
        self,
        local_in: torch.Tensor,
        out: torch.Tensor,
        *,
        t_valid: Optional[int] = None,
        num_pieces: Optional[int] = None,
        caller_stream: Optional[torch.cuda.Stream] = None,
        band_ready_ptr: Optional[int] = None,
        fork_event: Optional[torch.cuda.Event] = None,
        join_caller: bool = True,
    ):
        del t_valid
        if local_in.ndim == 3:
            local_in = local_in.unsqueeze(0)
        num_bands, world, shard_rows, band_width = local_in.shape
        assert world == self.world and band_width % 8 == 0
        hidden = num_bands * band_width
        assert tuple(out.shape) == (shard_rows, hidden)

        row_bytes = band_width * 2
        if num_pieces is None:
            num_pieces = self.choose_num_pieces(shard_rows * row_bytes, num_bands)
        pieces = _split_rows(shard_rows, num_pieces)
        if max(ln for _, ln in pieces) * row_bytes > self.slot_bytes:
            raise ValueError("CE ring ReduceScatter piece exceeds slot_bytes")

        band_packs = band_width // 8
        assert band_packs > 0 and (band_packs & (band_packs - 1)) == 0
        tracker = _RingSlotTracker(
            self.ring_slots, num_bands * (world - 1) * len(pieces), self._ev_pool
        )
        stream = self._enter_streams(tracker, caller_stream, fork_event)
        band_stride = world * shard_rows * row_bytes

        for b in range(num_bands):
            self._wait_band_ready(tracker, band_ready_ptr, b)
            self._run_reduce_scatter_band(
                tracker,
                band_base=local_in.data_ptr() + b * band_stride,
                out_base=out.data_ptr(),
                num_bands=num_bands,
                shard_rows=shard_rows,
                row_bytes=row_bytes,
                band_packs=band_packs,
                band_packs_shift=band_packs.bit_length() - 1,
                band_packs_mask=band_packs - 1,
                band_col_pack_begin=b * band_packs,
                out_row_packs=hidden // 8,
                pieces=pieces,
                emit_dual_for_all_gather=False,
            )

        self._leave_streams(tracker, stream, local_in, out, join_caller)


class CuteDslSm120PcieCeAllReduceTp2Direct(CuteDslSm120PcieCeRingBase):
    """One-hop bidirectional Push-All Copy Engine AllReduce for TP2."""

    NEEDS_LOCAL_ACC = False

    def run(
        self,
        local_in: torch.Tensor,
        out: torch.Tensor,
        *,
        t_valid: Optional[int] = None,
        num_pieces: Optional[int] = None,
        caller_stream: Optional[torch.cuda.Stream] = None,
        band_ready_ptr: Optional[int] = None,
        fork_event: Optional[torch.cuda.Event] = None,
        join_caller: bool = True,
    ):
        assert self.world == 2 and t_valid is not None
        if local_in.ndim == 3:
            local_in = local_in.unsqueeze(0)
        num_bands, world, shard_rows, band_width = local_in.shape
        assert world == 2 and band_width % 8 == 0
        hidden = num_bands * band_width
        t_pad = world * shard_rows
        assert tuple(out.shape) == (t_valid, hidden)

        row_bytes = band_width * 2
        if num_pieces is None:
            num_pieces = self.choose_num_pieces(t_valid * row_bytes, num_bands)
        pieces = _split_rows(t_valid, num_pieces)
        if max(ln for _, ln in pieces) * row_bytes > self.slot_bytes:
            raise ValueError("CE ring TP2 AllReduce piece exceeds slot_bytes")

        band_packs = band_width // 8
        assert band_packs > 0 and (band_packs & (band_packs - 1)) == 0
        band_packs_shift = band_packs.bit_length() - 1
        band_packs_mask = band_packs - 1
        out_row_packs = hidden // 8
        tracker = _RingSlotTracker(
            self.ring_slots, num_bands * len(pieces), self._ev_pool
        )
        stream = self._enter_streams(tracker, caller_stream, fork_event)
        band_stride = t_pad * row_bytes

        for b in range(num_bands):
            self._wait_band_ready(tracker, band_ready_ptr, b)
            band_base = local_in.data_ptr() + b * band_stride
            for r_start, r_len in pieces:
                slot, u, tot_u = tracker.next_slot()
                src_ptr = band_base + r_start * row_bytes
                self._emit_send(slot, u, src_ptr, r_len * row_bytes)
                _wait_u32(
                    self.comm_stream, self._ready_addr(self.rank, slot), u, _WAIT_EQ
                )
                recv_ptr = self._recv_ptr(self.rank, slot)
                v_packs = r_len * band_packs
                if num_bands == 1:
                    self._launch_op(
                        RingAddMode.ADD_CONTIG,
                        src_ptr,
                        recv_ptr,
                        contig_dst_ptr=out.data_ptr() + r_start * hidden * 2,
                        total_packs=v_packs,
                        valid_packs=v_packs,
                    )
                else:
                    self._launch_op(
                        RingAddMode.ADD_STRIDED,
                        src_ptr,
                        recv_ptr,
                        out_ptr=out.data_ptr(),
                        total_packs=v_packs,
                        valid_packs=v_packs,
                        row_begin=r_start,
                        band_packs_shift=band_packs_shift,
                        band_packs_mask=band_packs_mask,
                        band_col_pack_begin=b * band_packs,
                        out_row_packs=out_row_packs,
                    )
                self._emit_recv_ack(slot, u, tot_u)

        self._leave_streams(tracker, stream, local_in, out, join_caller)


class CuteDslSm120PcieCeAllReduceRing(CuteDslSm120PcieCeRingBase):
    """Zero-ACK slow-hop-aware pipelined CE Ring AllReduce with step-outer band interleaving."""

    REQUIRED_MODES = tuple(RingAddMode)

    def _init_slab_layout(self, max_slot_bytes: int):
        self.steps = 2 * (self.world - 1)
        self.slot_bytes = ceil_div(max_slot_bytes, 4096) * 4096
        num_flags = CE_PIPED_MAX_BANDS * self.steps * CE_PIPED_MAX_DEPTH
        self.ring_ready_ofs = 0
        self.ring_buf_ofs = ceil_div(num_flags * CE_RING_FLAG_STRIDE_BYTES, 256) * 256
        self.ring_ack_ofs = 0
        self.ipc_slab_bytes = self.ring_buf_ofs + self.steps * self.slot_bytes

    def _local_acc_shape(self) -> Tuple[int, ...]:
        return (2, self.slot_bytes)

    def _init_extra_kernels(self, device: torch.device):
        self.ops_idle = _get_ring_add_kernels(
            CE_ADD_IDLE_CTAS, device, self.REQUIRED_MODES
        )
        self.wait_clear = _get_binary_wait_clear_kernel(device)

    def _piped_flag_addr(self, peer: int, band: int, step: int, piece: int) -> int:
        idx = (band * self.steps + step) * CE_PIPED_MAX_DEPTH + piece
        return self.peer_slab_ptrs[peer] + idx * CE_RING_FLAG_STRIDE_BYTES

    def _piped_slot_ptr(
        self, peer: int, num_bands: int, band: int, step: int, byte_ofs: int
    ) -> int:
        band_slot = self.slot_bytes // num_bands
        return (
            self.peer_slab_ptrs[peer]
            + self.ring_buf_ofs
            + step * self.slot_bytes
            + band * band_slot
            + byte_ofs
        )

    def _piped_acc_ptr(
        self, num_bands: int, band: int, parity: int, byte_ofs: int
    ) -> int:
        band_slot = self.slot_bytes // num_bands
        return (
            self.local_acc.data_ptr()
            + parity * self.slot_bytes
            + band * band_slot
            + byte_ofs
        )

    def _launch_with(
        self,
        ops: Dict[RingAddMode, object],
        stream: torch.cuda.Stream,
        mode: RingAddMode,
        a_ptr: int,
        b_ptr: int = 0,
        contig_dst_ptr: int = 0,
        out_ptr: int = 0,
        total_packs: int = 0,
        valid_packs: int = 0,
        row_begin: int = 0,
        band_packs_shift: int = 0,
        band_packs_mask: int = 0,
        band_col_pack_begin: int = 0,
        out_row_packs: int = 0,
    ):
        ops[mode](  # type: ignore[operator]
            cutlass.Int64(a_ptr),
            cutlass.Int64(b_ptr),
            cutlass.Int64(contig_dst_ptr),
            cutlass.Int64(out_ptr),
            cutlass.Int32(total_packs),
            cutlass.Int32(valid_packs),
            cutlass.Int32(row_begin),
            cutlass.Int32(band_packs_shift),
            cutlass.Int32(band_packs_mask),
            cutlass.Int32(band_col_pack_begin),
            cutlass.Int32(out_row_packs),
            cuda_drv.CUstream(stream.cuda_stream),
        )

    def run(
        self,
        local_in: torch.Tensor,
        out: torch.Tensor,
        *,
        t_valid: Optional[int] = None,
        num_pieces: Optional[int] = None,
        caller_stream: Optional[torch.cuda.Stream] = None,
        band_ready_ptr: Optional[int] = None,
        fork_event: Optional[torch.cuda.Event] = None,
        join_caller: bool = True,
    ):
        del num_pieces
        assert self.world > 2 and t_valid is not None
        if local_in.ndim == 3:
            local_in = local_in.unsqueeze(0)
        num_bands, world, shard_rows, band_width = local_in.shape
        assert world == self.world and band_width % 8 == 0
        hidden = num_bands * band_width
        assert tuple(out.shape) == (t_valid, hidden)
        assert num_bands <= CE_PIPED_MAX_BANDS

        row_bytes = band_width * 2
        t_pad = world * shard_rows
        band_stride = t_pad * row_bytes
        band_packs = band_width // 8
        assert band_packs > 0 and (band_packs & (band_packs - 1)) == 0
        band_packs_shift = band_packs.bit_length() - 1
        band_packs_mask = band_packs - 1
        out_row_packs = hidden // 8
        hidden_row_bytes = hidden * 2

        use_padded = t_valid < world
        t_work = t_pad if use_padded else t_valid
        w_big = 3 if (not use_padded and self.slow_hops and t_work >= 16) else 1
        depth = 3 if (num_bands == 1 and not use_padded and t_work >= world * 3) else 1
        starts, pieces_per_chunk = _compute_piped_row_geometry(
            t_work, world, 0 if use_padded else self.slow_hops, w_big, depth
        )
        max_chunk_rows = max(starts[c + 1] - starts[c] for c in range(world))
        if max_chunk_rows * row_bytes > self.slot_bytes // num_bands:
            raise ValueError("CE ring AllReduce chunk exceeds per-step slot_bytes")

        ev_idx = 0

        def next_event() -> torch.cuda.Event:
            nonlocal ev_idx
            if ev_idx >= len(self._ev_pool):
                self._ev_pool.append(torch.cuda.Event())
            ev = self._ev_pool[ev_idx]
            ev_idx += 1
            return ev

        stream = caller_stream or torch.cuda.current_stream(self.device)
        use_caller_for_comm = band_ready_ptr is None
        work_stream = stream if use_caller_for_comm else self.comm_stream
        use_out_as_acc = num_bands == 1 and not use_padded

        if fork_event is None:
            fork_event = next_event()
            fork_event.record(stream)
        self.copy_stream.wait_event(fork_event)
        if not use_caller_for_comm:
            self.comm_stream.wait_event(fork_event)

        steps = self.steps
        pos = self.my_pos
        send_rank = self.send_rank
        in_base_all = local_in.data_ptr()
        out_base = out.data_ptr()

        def chunk_at(step: int, is_send: bool) -> int:
            if step < world - 1:
                return (pos - step - (0 if is_send else 1)) % world
            kk = step - (world - 1)
            return (pos + (1 if is_send else 0) - kk) % world

        def piece_rows(chunk: int, piece: int) -> Tuple[int, int]:
            c0, c1 = starts[chunk], starts[chunk + 1]
            clen = c1 - c0
            np_ = pieces_per_chunk[chunk]
            return (clen * piece) // np_, (clen * (piece + 1)) // np_

        ev_ready_for_send: Dict[Tuple[int, int, int], torch.cuda.Event] = {}
        ev_acc_src_done: Dict[Tuple[int, int], List[torch.cuda.Event]] = {
            (b, par): [] for b in range(num_bands) for par in (0, 1)
        }
        band_waited = [False] * num_bands

        def wait_band(band: int):
            if band_ready_ptr is not None and not band_waited[band]:
                band_waited[band] = True
                _wait_u32(self.copy_stream, band_ready_ptr + band * 4, 1, _WAIT_GEQ)
                ev_br = next_event()
                ev_br.record(self.copy_stream)
                work_stream.wait_event(ev_br)

        def emit_send(band: int, step: int, piece: int):
            chunk = chunk_at(step, True)
            lo, hi = piece_rows(chunk, piece)
            rlen = hi - lo
            nbytes = rlen * row_bytes
            lo_bytes = lo * row_bytes
            band_in = in_base_all + band * band_stride
            used_acc_par = -1
            if step == 0:
                src = band_in + (starts[chunk] + lo) * row_bytes
            elif step >= world:
                src = self._piped_slot_ptr(
                    self.rank, num_bands, band, step - 1, lo_bytes
                )
            elif use_out_as_acc:
                src = out_base + (starts[chunk] + lo) * hidden_row_bytes
            else:
                used_acc_par = (step - 1) & 1
                src = self._piped_acc_ptr(num_bands, band, used_acc_par, lo_bytes)
            if step > 0:
                self.copy_stream.wait_event(ev_ready_for_send[(band, step - 1, piece)])
            dst = self._piped_slot_ptr(send_rank, num_bands, band, step, lo_bytes)
            _d2d_async(dst, src, nbytes, self.copy_stream)
            _write_u32(
                self.copy_stream,
                self._piped_flag_addr(send_rank, band, step, piece),
                1,
            )
            if used_acc_par >= 0:
                ev_sd = next_event()
                ev_sd.record(self.copy_stream)
                ev_acc_src_done[(band, used_acc_par)].append(ev_sd)

        def emit_recv_step(
            band: int,
            step: int,
            ops: Dict[RingAddMode, object],
            *,
            trigger_next_send: bool,
        ):
            reduce_phase = step < world - 1
            is_last_rs = step == world - 2
            chunk = chunk_at(step, False)
            band_in = in_base_all + band * band_stride
            col_begin = band * band_packs
            for piece in range(pieces_per_chunk[chunk]):
                lo, hi = piece_rows(chunk, piece)
                rlen = hi - lo
                lo_bytes = lo * row_bytes
                packs = rlen * band_packs
                global_r0 = starts[chunk] + lo
                v_rows = max(0, min(rlen, t_valid - global_r0))
                my_flag = self._piped_flag_addr(self.rank, band, step, piece)
                self.wait_clear(
                    cutlass.Int64(my_flag), cuda_drv.CUstream(work_stream.cuda_stream)
                )
                landed = self._piped_slot_ptr(
                    self.rank, num_bands, band, step, lo_bytes
                )
                if reduce_phase:
                    local_ptr = band_in + global_r0 * row_bytes
                    if use_out_as_acc:
                        self._launch_with(
                            ops,
                            work_stream,
                            RingAddMode.ADD_CONTIG,
                            local_ptr,
                            landed,
                            contig_dst_ptr=out_base + global_r0 * hidden_row_bytes,
                            total_packs=packs,
                            valid_packs=packs,
                        )
                    elif is_last_rs:
                        for prev_sd in ev_acc_src_done[(band, step & 1)]:
                            work_stream.wait_event(prev_sd)
                        ev_acc_src_done[(band, step & 1)].clear()
                        self._launch_with(
                            ops,
                            work_stream,
                            RingAddMode.ADD_DUAL,
                            local_ptr,
                            landed,
                            contig_dst_ptr=self._piped_acc_ptr(
                                num_bands, band, step & 1, lo_bytes
                            ),
                            out_ptr=out_base,
                            total_packs=packs,
                            valid_packs=v_rows * band_packs,
                            row_begin=global_r0,
                            band_packs_shift=band_packs_shift,
                            band_packs_mask=band_packs_mask,
                            band_col_pack_begin=col_begin,
                            out_row_packs=out_row_packs,
                        )
                    else:
                        for prev_sd in ev_acc_src_done[(band, step & 1)]:
                            work_stream.wait_event(prev_sd)
                        ev_acc_src_done[(band, step & 1)].clear()
                        self._launch_with(
                            ops,
                            work_stream,
                            RingAddMode.ADD_CONTIG,
                            local_ptr,
                            landed,
                            contig_dst_ptr=self._piped_acc_ptr(
                                num_bands, band, step & 1, lo_bytes
                            ),
                            total_packs=packs,
                            valid_packs=packs,
                        )
                    ev_ad = next_event()
                    ev_ad.record(work_stream)
                    ev_ready_for_send[(band, step, piece)] = ev_ad
                    if trigger_next_send and step + 1 < steps:
                        emit_send(band, step + 1, piece)
                else:
                    ev_arr = next_event()
                    ev_arr.record(work_stream)
                    ev_ready_for_send[(band, step, piece)] = ev_arr
                    if trigger_next_send and step + 1 < steps:
                        emit_send(band, step + 1, piece)
                    if v_rows > 0:
                        v_packs = v_rows * band_packs
                        if num_bands == 1:
                            self._launch_with(
                                ops,
                                work_stream,
                                RingAddMode.COPY_CONTIG,
                                landed,
                                out_ptr=out_base + global_r0 * hidden_row_bytes,
                                total_packs=v_packs,
                                valid_packs=v_packs,
                            )
                        else:
                            self._launch_with(
                                ops,
                                work_stream,
                                RingAddMode.COPY_STRIDED,
                                landed,
                                out_ptr=out_base,
                                total_packs=v_packs,
                                valid_packs=v_packs,
                                row_begin=global_r0,
                                band_packs_shift=band_packs_shift,
                                band_packs_mask=band_packs_mask,
                                band_col_pack_begin=col_begin,
                                out_row_packs=out_row_packs,
                            )

        c0 = chunk_at(0, True)
        if num_bands == 1:
            wait_band(0)
            for piece in range(pieces_per_chunk[c0]):
                emit_send(0, 0, piece)
            for step in range(steps):
                emit_recv_step(0, step, self.ops_idle, trigger_next_send=True)
        else:
            hs = min(2 if num_bands >= 4 else 1, steps)
            wait_band(0)
            for piece in range(pieces_per_chunk[c0]):
                emit_send(0, 0, piece)
            for step in range(hs):
                emit_recv_step(0, step, self.ops, trigger_next_send=(step + 1 < hs))
            for band in range(1, num_bands):
                wait_band(band)
                for piece in range(pieces_per_chunk[c0]):
                    emit_send(band, 0, piece)
            if hs < steps:
                c_hs = chunk_at(hs, True)
                for piece in range(pieces_per_chunk[c_hs]):
                    emit_send(0, hs, piece)
            for step in range(steps):
                for band in range(num_bands):
                    if band == 0 and step < hs:
                        continue
                    emit_recv_step(band, step, self.ops_idle, trigger_next_send=True)

        if join_caller:
            ev_c = next_event()
            ev_c.record(self.copy_stream)
            stream.wait_event(ev_c)
            if not use_caller_for_comm:
                ev_m = next_event()
                ev_m.record(self.comm_stream)
                stream.wait_event(ev_m)
            local_in.record_stream(self.copy_stream)
            if not use_caller_for_comm:
                local_in.record_stream(self.comm_stream)
                out.record_stream(self.comm_stream)

    def run_row_band_async(
        self,
        routed_2d: torch.Tensor,
        out_2d: torch.Tensor,
        *,
        caller_stream: torch.cuda.Stream,
        overlapped: bool,
    ) -> Optional[Tuple[torch.cuda.Event, torch.cuda.Event]]:
        """Launch contiguous 0-ACK slow-hop AR for one row micro-batch."""
        t_valid, hidden = routed_2d.shape
        world = self.world
        assert tuple(out_2d.shape) == (t_valid, hidden)
        assert t_valid >= world and hidden % 8 == 0
        row_bytes = hidden * 2
        band_packs = hidden // 8
        w_big = 3 if (self.slow_hops and t_valid >= 16) else 1
        depth = 3 if t_valid >= world * 3 else 1
        starts, pieces_per_chunk = _compute_piped_row_geometry(
            t_valid, world, self.slow_hops, w_big, depth
        )
        max_chunk_rows = max(starts[c + 1] - starts[c] for c in range(world))
        if max_chunk_rows * row_bytes > self.slot_bytes:
            raise ValueError("CE ring row-band chunk exceeds per-step slot_bytes")

        ev_idx = 0

        def next_event() -> torch.cuda.Event:
            nonlocal ev_idx
            if ev_idx >= len(self._ev_pool):
                self._ev_pool.append(torch.cuda.Event())
            ev = self._ev_pool[ev_idx]
            ev_idx += 1
            return ev

        work_stream = self.comm_stream if overlapped else caller_stream
        ops = self.ops if overlapped else self.ops_idle

        fork_ev = next_event()
        fork_ev.record(caller_stream)
        self.copy_stream.wait_event(fork_ev)
        if overlapped:
            self.comm_stream.wait_event(fork_ev)

        steps = self.steps
        pos = self.my_pos
        send_rank = self.send_rank
        in_base = routed_2d.data_ptr()
        out_base = out_2d.data_ptr()

        def chunk_at(step: int, is_send: bool) -> int:
            if step < world - 1:
                return (pos - step - (0 if is_send else 1)) % world
            kk = step - (world - 1)
            return (pos + (1 if is_send else 0) - kk) % world

        def piece_rows(chunk: int, piece: int) -> Tuple[int, int]:
            c0, c1 = starts[chunk], starts[chunk + 1]
            clen = c1 - c0
            np_ = pieces_per_chunk[chunk]
            return (clen * piece) // np_, (clen * (piece + 1)) // np_

        ev_ready: Dict[Tuple[int, int], torch.cuda.Event] = {}

        def emit_send(step: int, piece: int):
            chunk = chunk_at(step, True)
            lo, hi = piece_rows(chunk, piece)
            nbytes = (hi - lo) * row_bytes
            lo_bytes = lo * row_bytes
            if step == 0:
                src = in_base + (starts[chunk] + lo) * row_bytes
            elif step >= world:
                src = self._piped_slot_ptr(self.rank, 1, 0, step - 1, lo_bytes)
            else:
                src = out_base + (starts[chunk] + lo) * row_bytes
            if step > 0:
                self.copy_stream.wait_event(ev_ready[(step - 1, piece)])
            dst = self._piped_slot_ptr(send_rank, 1, 0, step, lo_bytes)
            _d2d_async(dst, src, nbytes, self.copy_stream)
            _write_u32(
                self.copy_stream, self._piped_flag_addr(send_rank, 0, step, piece), 1
            )

        c0 = chunk_at(0, True)
        for piece in range(pieces_per_chunk[c0]):
            emit_send(0, piece)

        for step in range(steps):
            reduce_phase = step < world - 1
            chunk = chunk_at(step, False)
            for piece in range(pieces_per_chunk[chunk]):
                lo, hi = piece_rows(chunk, piece)
                lo_bytes = lo * row_bytes
                packs = (hi - lo) * band_packs
                global_r0 = starts[chunk] + lo
                my_flag = self._piped_flag_addr(self.rank, 0, step, piece)
                self.wait_clear(
                    cutlass.Int64(my_flag), cuda_drv.CUstream(work_stream.cuda_stream)
                )
                landed = self._piped_slot_ptr(self.rank, 1, 0, step, lo_bytes)
                if reduce_phase:
                    self._launch_with(
                        ops,
                        work_stream,
                        RingAddMode.ADD_CONTIG,
                        in_base + global_r0 * row_bytes,
                        landed,
                        contig_dst_ptr=out_base + global_r0 * row_bytes,
                        total_packs=packs,
                        valid_packs=packs,
                    )
                    ev_ad = next_event()
                    ev_ad.record(work_stream)
                    ev_ready[(step, piece)] = ev_ad
                    if step + 1 < steps:
                        emit_send(step + 1, piece)
                else:
                    ev_arr = next_event()
                    ev_arr.record(work_stream)
                    ev_ready[(step, piece)] = ev_arr
                    if step + 1 < steps:
                        emit_send(step + 1, piece)
                    self._launch_with(
                        ops,
                        work_stream,
                        RingAddMode.COPY_CONTIG,
                        landed,
                        out_ptr=out_base + global_r0 * row_bytes,
                        total_packs=packs,
                        valid_packs=packs,
                    )

        ev_c = next_event()
        ev_c.record(self.copy_stream)
        routed_2d.record_stream(self.copy_stream)
        if overlapped:
            ev_m = next_event()
            ev_m.record(self.comm_stream)
            routed_2d.record_stream(self.comm_stream)
            out_2d.record_stream(self.comm_stream)
            return ev_c, ev_m
        caller_stream.wait_event(ev_c)
        return None


def make_pcie_ce_tp_comm(
    group,
    device: torch.device,
    max_slot_bytes: int,
    ring_order: Tuple[int, ...],
    *,
    collective,
    ring_slots: int = 4,
    ce_add_ctas: int = CE_ADD_DEFAULT_CTAS,
    max_pieces: int = 4,
    slow_hops: int = 0,
) -> CuteDslSm120PcieCeRingBase:
    """Select the concrete Copy Engine collective strategy by (world_size, collective)."""
    col_name = getattr(collective, "name", None)
    world = dist.get_world_size(group)
    cls: Type[CuteDslSm120PcieCeRingBase]
    if col_name == "REDUCE_SCATTER":
        cls = CuteDslSm120PcieCeReduceScatter
    elif col_name == "ALL_REDUCE":
        cls = (
            CuteDslSm120PcieCeAllReduceTp2Direct
            if world == 2
            else CuteDslSm120PcieCeAllReduceRing
        )
    else:
        raise ValueError(f"unsupported collective: {collective}")
    return cls(
        group,
        device,
        max_slot_bytes,
        ring_order,
        ring_slots=ring_slots,
        ce_add_ctas=ce_add_ctas,
        max_pieces=max_pieces,
        slow_hops=slow_hops,
    )
