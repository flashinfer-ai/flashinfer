# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Zero-SM Hardware Copy Engine NVLink5 P2P All-to-All for HP4/HP8 BF16 head exchanges."""

from __future__ import annotations

import logging  # noqa: I001
import os
from contextlib import contextmanager
from functools import cache
from time import perf_counter

import cutlass
import cutlass.cute as cute  # noqa: PLR0402
import cuda.bindings.driver as cuda
from cutlass import Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
import torch
import torch.distributed as dist

try:
    import torch.distributed._symmetric_memory as symm_mem
except ImportError:
    symm_mem = None  # type: ignore[assignment]

from ._primitives import _asm

_LOG = logging.getLogger(__name__)


def _cu_check(res, name):
    status = res[0] if isinstance(res, tuple) else res
    if status != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"{name} failed with {status}")


@contextmanager
def _short_tmpdir():
    """Keep TMPDIR short during symm_mem.rendezvous so UNIX socket paths stay under 108 bytes."""
    prev = os.environ.get("TMPDIR")
    if prev is not None and len(prev) > 64 and os.path.isdir("/tmp"):
        os.environ["TMPDIR"] = "/tmp"
        try:
            yield
        finally:
            os.environ["TMPDIR"] = prev
    else:
        yield


@dsl_user_op
def _sys_barrier_lane(dst_addr, src_addr, epoch, *, loc=None, ip=None):
    """Publish local epoch via .sys release store and spin-wait on peer epoch via .sys acquire load."""
    ptx = (
        "{ .reg .u32 v, diff; .reg .pred wait; "
        "st.release.sys.global.u32 [$0], $2; "
        "spin: ld.acquire.sys.global.u32 v, [$1]; "
        "sub.u32 diff, v, $2; "
        "setp.lt.s32 wait, diff, 0; "
        "@wait nanosleep.u32 64; "
        "@wait bra spin; }"
    )
    _asm(ptx, "l,l,r", dst_addr, src_addr, epoch, loc=loc, ip=ip)


class SysBarrier:
    """1-CTA monotone-epoch NVLink barrier (.sys release/acquire), CUDA Graph safe."""

    def __init__(self, world_size: int):
        if world_size not in (4, 8):
            raise ValueError("Expected HP4 (4) or HP8 (8) world size")
        self.world = world_size

    @cute.jit
    def __call__(
        self,
        mPeerSigPtrs: cute.Tensor,
        mEpoch: cute.Tensor,
        my_rank: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(mPeerSigPtrs, mEpoch, my_rank).launch(
            grid=[1, 1, 1], block=[32, 1, 1], stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        mPeerSigPtrs: cute.Tensor,
        mEpoch: cute.Tensor,
        my_rank: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        e = mEpoch[0] + Int32(1)
        if tid < self.world:
            dst = mPeerSigPtrs[tid] + Int64(my_rank) * Int64(4)
            src = mPeerSigPtrs[my_rank] + Int64(tid) * Int64(4)
            _sys_barrier_lane(dst, src, e)
        cute.arch.sync_warp()
        if tid == 0:
            mEpoch[0] = e


@cache
def _compile_barrier(arch, world_size):
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    ptrs = cute.runtime.make_fake_compact_tensor(
        cutlass.Int64, (world_size,), assumed_align=8
    )
    epoch = cute.runtime.make_fake_compact_tensor(cutlass.Int32, (1,), assumed_align=4)
    start = perf_counter()
    fn = cute.compile(
        SysBarrier(world_size),
        ptrs,
        epoch,
        Int32(0),
        stream,
        options=f"--enable-tvm-ffi --opt-level 2 --gpu-arch=sm_{arch[0]}{arch[1]}a",
    )
    _LOG.info(
        "compile p2p sys barrier world=%s sm%s%s %.3f s",
        world_size,
        *arch,
        perf_counter() - start,
    )
    return fn


class SymmMemUnavailableError(RuntimeError):
    """Raised collectively across all ranks before rendezvous when symmetric memory is unavailable."""


class P2PExchange:
    """Single-NVLink-domain 0-SM Copy Engine All-to-All using one shared symmetric BF16 buffer.

    The symmetric buffer is safely reused across a2a_in (shape [world, n, width]) and a2a_out
    (shape [n, world, width] when fused_2d=True, else [world, n, width]), separated by
    monotone-epoch .sys barriers that guarantee all peers have finished consuming prior data.
    """

    def __init__(
        self,
        group,
        tokens: int,
        *,
        fused_2d: bool = True,
        ce_streams: int | None = None,
    ):
        self.world = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        if self.world not in (4, 8):
            raise ValueError("Expected HP4 (4) or HP8 (8) process group")
        if tokens <= 0 or tokens % self.world:
            raise ValueError(
                "Expected positive global token count divisible by world size"
            )
        if ce_streams is None:
            n_ce = self.world - 1
        elif isinstance(ce_streams, bool) or not isinstance(ce_streams, int):
            raise TypeError(
                f"Expected integer ce_streams, got {type(ce_streams).__name__}"
            )
        else:
            n_ce = ce_streams
        if not (1 <= n_ce <= self.world - 1):
            raise ValueError(
                f"Expected 1 <= ce_streams <= {self.world - 1}, got {ce_streams}"
            )
        self.n = tokens // self.world
        self.width = (
            8192 // self.world
        )  # 2048 BF16 (4096 B) for HP4, 1024 BF16 (2048 B) for HP8
        self.fused_2d = bool(fused_2d)
        self.ce_streams = n_ce
        self.chunk_bytes = self.n * self.width * 2
        self.row_stride_bytes = self.width * 2
        self.full_stride_bytes = self.world * self.row_stride_bytes

        device = torch.device("cuda", torch.cuda.current_device())
        arch = torch.cuda.get_device_capability(device)
        if arch not in ((10, 0), (10, 3)):
            raise ValueError("Expected SM100 or SM103")
        self._barrier_fn = _compile_barrier(arch, self.world)

        # Preallocate the 4-byte collective consensus flag before symmetric allocation so
        # a rank-local OOM cannot block dist.all_reduce and so `ok` is excluded from `tracked`.
        ok = torch.zeros((1,), dtype=torch.int32, device=device)

        # Measure how much symmetric memory torch.cuda.memory_allocated() accounts for
        # so callers can report 100% honest workspace without under- or double-counting.
        # Reach collective consensus on local allocation BEFORE entering symm_mem.rendezvous,
        # and again AFTER rendezvous + peer buffer mapping, so any allocation/rendezvous/
        # mapping failure on any rank falls back to NCCL identically across all ranks
        # without stranding peers at dist.barrier(group).
        before = torch.cuda.memory_allocated(device)
        sig_t: torch.Tensor | None = None
        buf_t: torch.Tensor | None = None
        alloc_err: Exception | None = None
        if symm_mem is not None:
            try:
                with _short_tmpdir():
                    sig_t = symm_mem.empty(
                        (self.world,), dtype=torch.int32, device=device
                    )
                    sig_t.zero_()
                    buf_t = symm_mem.empty(
                        (self.world, self.n, self.width),
                        dtype=torch.bfloat16,
                        device=device,
                    )
                ok.fill_(1)
            except Exception as exc:
                alloc_err = exc
                sig_t = None
                buf_t = None
        dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=group)
        if int(ok.item()) == 0:
            del sig_t, buf_t, ok
            raise SymmMemUnavailableError(
                "torch.distributed._symmetric_memory allocation unavailable on one or more ranks"
            ) from alloc_err
        assert symm_mem is not None and sig_t is not None and buf_t is not None

        # Phase B1: rendezvous(_sig) with its own collective consensus before entering
        # rendezvous(_buf), so a rank failing the first rendezvous cannot enter all_reduce
        # while peers enter the second rendezvous.
        ok.zero_()
        sig_hdl = None
        rdv_err: Exception | None = None
        try:
            with _short_tmpdir():
                sig_hdl = symm_mem.rendezvous(sig_t, group=group)
            ok.fill_(1)
        except Exception as exc:
            rdv_err = exc
            sig_hdl = None
        dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=group)
        if int(ok.item()) == 0:
            del sig_hdl, sig_t, buf_t, ok
            raise SymmMemUnavailableError(
                "torch.distributed._symmetric_memory signal rendezvous unavailable on one or more ranks"
            ) from rdv_err
        assert sig_hdl is not None

        # Phase B2: rendezvous(_buf) + peer pointer mapping + epoch/stream setup + device sync,
        # gated by a final collective consensus before any rank exits __init__.
        ok.zero_()
        buf_hdl = None
        peer_sig_ptrs: torch.Tensor | None = None
        peer_buf_ptrs: tuple[int, ...] | None = None
        epoch_t: torch.Tensor | None = None
        comm_stream: torch.cuda.Stream | None = None
        ce_streams_t: tuple[torch.cuda.Stream, ...] | None = None
        tracked = 0
        try:
            with _short_tmpdir():
                buf_hdl = symm_mem.rendezvous(buf_t, group=group)
            tracked = torch.cuda.memory_allocated(device) - before
            peer_sig_ptrs = torch.tensor(
                [
                    sig_hdl.get_buffer(p, (self.world,), torch.int32).data_ptr()
                    for p in range(self.world)
                ],
                dtype=torch.int64,
                device=device,
            )
            peer_buf_ptrs = tuple(
                buf_hdl.get_buffer(
                    p, (self.world, self.n, self.width), torch.bfloat16
                ).data_ptr()
                for p in range(self.world)
            )
            epoch_t = torch.zeros((1,), dtype=torch.int32, device=device)
            # High-priority comm and Copy Engine streams minimize barrier launch latency.
            # ce_streams=1 serializes remote peer copies in ring order (rank+1+idx)%W after the
            # pre-exchange barrier to reduce W-1-to-1 NVLink5/HBM incast while overlapping self-copy on cur.
            comm_stream = torch.cuda.Stream(priority=-1)
            ce_streams_t = tuple(
                torch.cuda.Stream(priority=-1) for _ in range(self.ce_streams)
            )
            # Ensure every rank's async _sig/_epoch zeroing completes in HBM before the
            # collective consensus barrier below lets any peer enter SysBarrier.
            torch.cuda.synchronize(device)
            ok.fill_(1)
        except Exception as exc:
            rdv_err = exc
            buf_hdl = None
            peer_sig_ptrs = None
            peer_buf_ptrs = None
            epoch_t = None
            comm_stream = None
            ce_streams_t = None
        dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=group)
        if int(ok.item()) == 0:
            del (
                peer_sig_ptrs,
                peer_buf_ptrs,
                epoch_t,
                comm_stream,
                ce_streams_t,
                buf_hdl,
                sig_hdl,
                sig_t,
                buf_t,
                ok,
            )
            raise SymmMemUnavailableError(
                "torch.distributed._symmetric_memory rendezvous or peer mapping unavailable on one or more ranks"
            ) from rdv_err
        del ok
        assert (
            buf_hdl is not None
            and peer_sig_ptrs is not None
            and peer_buf_ptrs is not None
            and epoch_t is not None
            and comm_stream is not None
            and ce_streams_t is not None
        )
        self._sig = sig_t
        self._sig_hdl = sig_hdl
        self._buf = buf_t
        self._buf_hdl = buf_hdl
        actual_symm_bytes = self._sig.nbytes + self._buf.nbytes
        self.untracked_bytes = max(0, actual_symm_bytes - tracked)
        self._peer_sig_ptrs = peer_sig_ptrs
        self._peer_buf_ptrs = peer_buf_ptrs
        self._epoch = epoch_t
        self.comm_stream = comm_stream
        self._ce_streams = ce_streams_t

    def _barrier(self):
        self._barrier_fn(self._peer_sig_ptrs, self._epoch, self.rank)

    def _record_src(self, src: torch.Tensor, cur: torch.cuda.Stream):
        src.record_stream(cur)
        for cs in self._ce_streams:
            src.record_stream(cs)

    def exchange_1d(self, src: torch.Tensor) -> torch.Tensor:
        """All-to-all on contiguous [world, n, width] BF16 buffers using 0-SM 1D Copy Engines (n <= max_n).

        Precondition: all ranks in ``group`` must supply the exact same local row count ``n``
        (``0 < n <= self.n``); use ``MultiHeadLatentMoELayer.validate_inputs`` outside graph
        capture to verify cross-rank agreement when shapes change.
        """
        if (
            src.ndim != 3
            or src.shape[0] != self.world
            or src.shape[2] != self.width
            or not (0 < src.shape[1] <= self.n)
            or src.dtype != torch.bfloat16
            or not src.is_contiguous()
        ):
            raise ValueError(
                f"Expected contiguous ({self.world}, 1..{self.n}, {self.width}) BF16 tensor, got {tuple(src.shape)}"
            )
        rows = src.shape[1]
        chunk_bytes = rows * self.width * 2
        cur = torch.cuda.current_stream()
        self._record_src(src, cur)
        self._barrier()
        for cs in self._ce_streams:
            cs.wait_stream(cur)
        src_base = src.data_ptr()
        for idx in range(self.world - 1):
            peer = (self.rank + 1 + idx) % self.world
            cs = self._ce_streams[idx % self.ce_streams]
            _cu_check(
                cuda.cuMemcpyAsync(
                    self._peer_buf_ptrs[peer] + self.rank * chunk_bytes,
                    src_base + peer * chunk_bytes,
                    chunk_bytes,
                    cuda.CUstream(cs.cuda_stream),
                ),
                "cuMemcpyAsync",
            )
        _cu_check(
            cuda.cuMemcpyAsync(
                self._peer_buf_ptrs[self.rank] + self.rank * chunk_bytes,
                src_base + self.rank * chunk_bytes,
                chunk_bytes,
                cuda.CUstream(cur.cuda_stream),
            ),
            "cuMemcpyAsync_self",
        )
        for cs in self._ce_streams:
            cur.wait_stream(cs)
        self._barrier()
        if rows == self.n:
            return self._buf
        return self._buf.view(-1)[: self.world * rows * self.width].view(
            self.world, rows, self.width
        )

    def exchange_in_2d(self, projected: torch.Tensor) -> torch.Tensor:
        """Fused pack + a2a_in: [n, world, width] -> peer [world, n, width] via 0-SM 2D Copy Engines."""
        if (
            projected.shape != (self.n, self.world, self.width)
            or projected.dtype != torch.bfloat16
            or not projected.is_contiguous()
        ):
            raise ValueError(
                f"Expected contiguous {(self.n, self.world, self.width)} BF16 tensor"
            )
        cur = torch.cuda.current_stream()
        self._record_src(projected, cur)
        self._barrier()
        for cs in self._ce_streams:
            cs.wait_stream(cur)
        src_base = projected.data_ptr()
        for idx in range(self.world - 1):
            peer = (self.rank + 1 + idx) % self.world
            cs = self._ce_streams[idx % self.ce_streams]
            desc = cuda.CUDA_MEMCPY2D()
            desc.srcMemoryType = cuda.CUmemorytype.CU_MEMORYTYPE_DEVICE
            desc.srcDevice = src_base + peer * self.row_stride_bytes
            desc.srcPitch = self.full_stride_bytes
            desc.dstMemoryType = cuda.CUmemorytype.CU_MEMORYTYPE_DEVICE
            desc.dstDevice = self._peer_buf_ptrs[peer] + self.rank * self.chunk_bytes
            desc.dstPitch = self.row_stride_bytes
            desc.WidthInBytes = self.row_stride_bytes
            desc.Height = self.n
            _cu_check(
                cuda.cuMemcpy2DAsync(desc, cuda.CUstream(cs.cuda_stream)),
                "cuMemcpy2DAsync_in",
            )
        desc0 = cuda.CUDA_MEMCPY2D()
        desc0.srcMemoryType = cuda.CUmemorytype.CU_MEMORYTYPE_DEVICE
        desc0.srcDevice = src_base + self.rank * self.row_stride_bytes
        desc0.srcPitch = self.full_stride_bytes
        desc0.dstMemoryType = cuda.CUmemorytype.CU_MEMORYTYPE_DEVICE
        desc0.dstDevice = self._peer_buf_ptrs[self.rank] + self.rank * self.chunk_bytes
        desc0.dstPitch = self.row_stride_bytes
        desc0.WidthInBytes = self.row_stride_bytes
        desc0.Height = self.n
        _cu_check(
            cuda.cuMemcpy2DAsync(desc0, cuda.CUstream(cur.cuda_stream)),
            "cuMemcpy2DAsync_in_self",
        )
        for cs in self._ce_streams:
            cur.wait_stream(cs)
        self._barrier()
        return self._buf

    def exchange_out_2d(self, out: torch.Tensor) -> torch.Tensor:
        """Fused a2a_out + unpack: [world, n, width] -> peer [n, world, width] via 0-SM 2D Copy Engines."""
        if (
            out.shape != (self.world, self.n, self.width)
            or out.dtype != torch.bfloat16
            or not out.is_contiguous()
        ):
            raise ValueError(
                f"Expected contiguous {(self.world, self.n, self.width)} BF16 tensor"
            )
        cur = torch.cuda.current_stream()
        self._record_src(out, cur)
        self._barrier()
        for cs in self._ce_streams:
            cs.wait_stream(cur)
        src_base = out.data_ptr()
        for idx in range(self.world - 1):
            peer = (self.rank + 1 + idx) % self.world
            cs = self._ce_streams[idx % self.ce_streams]
            desc = cuda.CUDA_MEMCPY2D()
            desc.srcMemoryType = cuda.CUmemorytype.CU_MEMORYTYPE_DEVICE
            desc.srcDevice = src_base + peer * self.chunk_bytes
            desc.srcPitch = self.row_stride_bytes
            desc.dstMemoryType = cuda.CUmemorytype.CU_MEMORYTYPE_DEVICE
            desc.dstDevice = (
                self._peer_buf_ptrs[peer] + self.rank * self.row_stride_bytes
            )
            desc.dstPitch = self.full_stride_bytes
            desc.WidthInBytes = self.row_stride_bytes
            desc.Height = self.n
            _cu_check(
                cuda.cuMemcpy2DAsync(desc, cuda.CUstream(cs.cuda_stream)),
                "cuMemcpy2DAsync_out",
            )
        desc0 = cuda.CUDA_MEMCPY2D()
        desc0.srcMemoryType = cuda.CUmemorytype.CU_MEMORYTYPE_DEVICE
        desc0.srcDevice = src_base + self.rank * self.chunk_bytes
        desc0.srcPitch = self.row_stride_bytes
        desc0.dstMemoryType = cuda.CUmemorytype.CU_MEMORYTYPE_DEVICE
        desc0.dstDevice = (
            self._peer_buf_ptrs[self.rank] + self.rank * self.row_stride_bytes
        )
        desc0.dstPitch = self.full_stride_bytes
        desc0.WidthInBytes = self.row_stride_bytes
        desc0.Height = self.n
        _cu_check(
            cuda.cuMemcpy2DAsync(desc0, cuda.CUstream(cur.cuda_stream)),
            "cuMemcpy2DAsync_out_self",
        )
        for cs in self._ce_streams:
            cur.wait_stream(cs)
        self._barrier()
        return self._buf.view(self.n, self.world, self.width)


_VECTOR = 8  # One aligned 16-byte copy per thread (8 BF16 elements).
_SUM_THREADS = 256


class HeadTranspose:
    """Move one contiguous peer stripe per CTA without transposing its payload."""

    def __init__(self, peers: int, width: int, inverse: bool):
        if peers not in (4, 8) or peers * width != 8192 or width % _VECTOR:
            raise ValueError("Expected HP4 (4x2048) or HP8 (8x1024) head layout")
        self.peers = peers
        self.width = width
        self.threads = width // _VECTOR
        self.inverse = inverse

    @cute.jit
    def __call__(self, mX: cute.Tensor, mY: cute.Tensor, stream: cuda.CUstream):
        # The token extent can exceed the grid.y limit.
        rows = cutlass.Int32(cute.size(mX) // (self.peers * self.width))
        self.kernel(mX, mY).launch(
            grid=[rows, self.peers, 1], block=[self.threads, 1, 1], stream=stream
        )

    @cute.kernel
    def kernel(self, mX: cute.Tensor, mY: cute.Tensor):
        row, peer, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        rows, _, _ = cute.arch.grid_dim()
        # Byte offsets exceed 2 GiB at long sequence lengths.
        token_major = (cutlass.Int64(row) * self.peers + peer) * self.threads + tid
        peer_major = (cutlass.Int64(peer) * rows + row) * self.threads + tid
        if cutlass.const_expr(self.inverse):
            src, dst = peer_major, token_major
        else:
            src, dst = token_major, peer_major
        tPayload = cute.make_rmem_tensor((_VECTOR,), cutlass.BFloat16)
        cute.autovec_copy(cute.local_tile(mX, (_VECTOR,), (src,)), tPayload)
        cute.autovec_copy(tPayload, cute.local_tile(mY, (_VECTOR,), (dst,)))


@dsl_user_op
def _add_three_vec(m_words, s_words, p_words, *, loc=None, ip=None):
    """Compute merged + (shared + specific) in BF16 RN, bit-identical to PyTorch."""
    code = ["{ .reg .b32 t;"]
    for i in range(4):
        code.append(
            f"add.rn.bf16x2 t, ${8 + i}, ${12 + i}; add.rn.bf16x2 ${i}, ${4 + i}, t;"
        )
    code.append("}")
    ty = T.i32()
    result = llvm.inline_asm(
        llvm.StructType.get_literal([ty] * 4),
        [w.ir_value(loc=loc, ip=ip) for w in (*m_words, *s_words, *p_words)],
        " ".join(code),
        "=&r,=&r,=&r,=&r," + ",".join(["r"] * 12),
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        cutlass.Int32(llvm.extractvalue(ty, result, [i], loc=loc, ip=ip))
        for i in range(4)
    )


class AddThree:
    """Fused 3-input BF16 residual sum: out = merged + (shared + specific)."""

    @cute.jit
    def __call__(
        self,
        mMerged: cute.Tensor,
        mShared: cute.Tensor,
        mSpecific: cute.Tensor,
        mOut: cute.Tensor,
        stream: cuda.CUstream,
    ):
        vectors = cute.size(mMerged) // 4
        blocks = cutlass.Int32((vectors + _SUM_THREADS - 1) // _SUM_THREADS)
        self.kernel(mMerged, mShared, mSpecific, mOut, vectors).launch(
            grid=[blocks, 1, 1], block=[_SUM_THREADS, 1, 1], stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        mMerged: cute.Tensor,
        mShared: cute.Tensor,
        mSpecific: cute.Tensor,
        mOut: cute.Tensor,
        vectors: cutlass.Int64,
    ):
        bidx, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        idx = cutlass.Int64(bidx) * _SUM_THREADS + tid
        if idx < vectors:
            tM = cute.make_rmem_tensor((4,), cutlass.Int32)
            tS = cute.make_rmem_tensor((4,), cutlass.Int32)
            tP = cute.make_rmem_tensor((4,), cutlass.Int32)
            tO = cute.make_rmem_tensor((4,), cutlass.Int32)
            cute.autovec_copy(cute.local_tile(mMerged, (4,), (idx,)), tM)
            cute.autovec_copy(cute.local_tile(mShared, (4,), (idx,)), tS)
            cute.autovec_copy(cute.local_tile(mSpecific, (4,), (idx,)), tP)
            out_words = _add_three_vec(
                tuple(tM[i] for i in range(4)),
                tuple(tS[i] for i in range(4)),
                tuple(tP[i] for i in range(4)),
            )
            for i in cutlass.range_constexpr(4):
                tO[i] = out_words[i]
            cute.autovec_copy(tO, cute.local_tile(mOut, (4,), (idx,)))


@cache
def _compile_head_transpose(arch, peers, width, inverse):
    def tensor():
        return cute.runtime.make_fake_compact_tensor(
            cutlass.BFloat16, (cute.sym_int64(divisibility=_VECTOR),), assumed_align=16
        )

    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    start = perf_counter()
    fn = cute.compile(
        HeadTranspose(peers, width, inverse),
        tensor(),
        tensor(),
        stream,
        options=f"--enable-tvm-ffi --opt-level 2 --gpu-arch=sm_{arch[0]}{arch[1]}a",
    )
    _LOG.info(
        "compile head transpose peers=%s width=%s inverse=%s sm%s%s %.3f s",
        peers,
        width,
        inverse,
        *arch,
        perf_counter() - start,
    )
    return fn


@cache
def _compile_add_three(arch):
    def tensor():
        return cute.runtime.make_fake_compact_tensor(
            cutlass.Int32, (cute.sym_int64(divisibility=4),), assumed_align=16
        )

    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    start = perf_counter()
    fn = cute.compile(
        AddThree(),
        tensor(),
        tensor(),
        tensor(),
        tensor(),
        stream,
        options=f"--enable-tvm-ffi --opt-level 2 --gpu-arch=sm_{arch[0]}{arch[1]}a",
    )
    _LOG.info("compile add_three sm%s%s %.3f s", *arch, perf_counter() - start)
    return fn


def transpose_heads(x: torch.Tensor, *, inverse: bool) -> torch.Tensor:
    """Pack [n, peers, width] to [peers, n, width] or unpack in reverse on the current stream."""
    if not isinstance(inverse, bool):
        raise TypeError("inverse must be a bool")
    if not x.is_cuda or x.device.index != torch.cuda.current_device():
        raise ValueError("Expected input on the current CUDA device")
    if x.dtype != torch.bfloat16 or not x.is_contiguous() or x.data_ptr() % 16:
        raise ValueError("Expected a 16-byte aligned contiguous BF16 tensor")
    if x.ndim != 3:
        raise ValueError("Expected a three-dimensional BF16 head tensor")
    peers = x.size(0) if inverse else x.size(1)
    width = x.size(2)
    if (peers, width) not in ((4, 2048), (8, 1024)):
        raise ValueError("Expected HP4 (4x2048) or HP8 (8x1024) layout")
    rows = x.size(1) if inverse else x.size(0)
    if not 0 < rows < 2**31:
        raise ValueError("Expected a positive signed int32 row count")
    arch = torch.cuda.get_device_capability(x.device)
    if arch not in ((10, 0), (10, 3)):
        raise ValueError("Expected SM100 or SM103")
    out = x.new_empty((x.size(1), x.size(0), width))
    _compile_head_transpose(arch, peers, width, inverse)(x.view(-1), out.view(-1))
    return out


def add_three(
    merged: torch.Tensor, shared: torch.Tensor, specific: torch.Tensor
) -> torch.Tensor:
    """Return merged + (shared + specific) bit-identically in a single BF16 pass."""
    for t in (merged, shared, specific):
        if not t.is_cuda or t.device.index != torch.cuda.current_device():
            raise ValueError("Expected inputs on the current CUDA device")
        if t.dtype != torch.bfloat16 or not t.is_contiguous() or t.data_ptr() % 16:
            raise ValueError("Expected 16-byte aligned contiguous BF16 tensors")
    if merged.shape != shared.shape or merged.shape != specific.shape:
        raise ValueError("Expected matching tensor shapes")
    if merged.numel() == 0 or merged.numel() % _VECTOR:
        raise ValueError("Expected non-empty tensor with numel divisible by 8")
    arch = torch.cuda.get_device_capability(merged.device)
    if arch not in ((10, 0), (10, 3)):
        raise ValueError("Expected SM100 or SM103")
    out = torch.empty_like(merged)
    _compile_add_three(arch)(
        merged.view(torch.int32).view(-1),
        shared.view(torch.int32).view(-1),
        specific.view(torch.int32).view(-1),
        out.view(torch.int32).view(-1),
    )
    return out
