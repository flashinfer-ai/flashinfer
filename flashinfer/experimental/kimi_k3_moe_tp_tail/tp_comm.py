# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""CUDA-Python resources and ordered TP communication channels."""

import functools

import torch
import torch.distributed as dist
from cuda.bindings import driver as cuda

from flashinfer.comm.dlpack_utils import pack_strided_memory
from flashinfer.comm.pcie_ipc_collectives._lifecycle import bind_stream, joint_check
from flashinfer.utils import ceil_div
from .kernel_tp_comm import compiled_add, compiled_flag, pointer


def checked(result):
    status, *values = result
    if status != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"CUDA driver failure: {status}")
    return values[0] if len(values) == 1 else values


def agree(group, parameters, *, error=None):
    if not dist.is_initialized():
        raise ValueError("initialize the TP group before preparing the tail")
    joint_check(
        group,
        dist.get_world_size(group),
        dict(parameters, error=error),
        "preparing the tail",
        collective_name="Kimi-K3 TP tail",
    )


def _stream(device):
    return cuda.CUstream(torch.cuda.current_stream(device).cuda_stream)


def _peer_slot(owner, peer):
    return peer - (peer > owner)


def _pieces(elements):
    return 2 if elements % 16 == 0 and elements >= 512 * 1024 else 1


def _device_scope(function):
    @functools.wraps(function)
    def guarded(self, *args, **kwargs):
        with torch.cuda.device(self.device):
            return function(self, *args, **kwargs)

    return guarded


class _IpcSlab:
    def __init__(self, group, nbytes):
        self.group, self.rank = group, dist.get_rank(group)
        self.pointers = [None] * dist.get_world_size(group)
        self.local = None
        error = None
        try:
            self.local = checked(cuda.cuMemAlloc(nbytes))
            self.pointers[self.rank] = self.local
            checked(cuda.cuMemsetD8(self.local, 0, nbytes))
            checked(cuda.cuCtxSynchronize())
            handle = checked(cuda.cuIpcGetMemHandle(self.local)).reserved
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        try:
            agree(group, dict(phase="allocate IPC slab", nbytes=nbytes), error=error)
        except Exception:
            self.close()
            raise
        handles = [None] * len(self.pointers)
        dist.all_gather_object(handles, handle, group=group)
        error = None
        try:
            for peer, payload in enumerate(handles):
                if peer != self.rank:
                    handle = cuda.CUipcMemHandle()
                    handle.reserved = payload
                    self.pointers[peer] = checked(
                        cuda.cuIpcOpenMemHandle(
                            handle,
                            cuda.CUipcMem_flags.CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS,
                        )
                    )
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        try:
            agree(group, dict(phase="map IPC slab", nbytes=nbytes), error=error)
        except Exception:
            self.close()
            raise

    def close(self):
        error = None
        for peer, address in enumerate(self.pointers):
            if peer != self.rank and address is not None:
                try:
                    checked(cuda.cuIpcCloseMemHandle(address))
                    self.pointers[peer] = None
                except Exception as exc:
                    error = error or f"{type(exc).__name__}: {exc}"
        agree(self.group, dict(phase="close IPC peer mappings"), error=error)
        error = None
        if self.local is not None:
            try:
                checked(cuda.cuMemFree(self.local))
                self.local = self.pointers[self.rank] = None
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
        agree(self.group, dict(phase="free IPC local allocation"), error=error)


class _CeResources:
    def __init__(self, world, ring):
        self.streams, self.events = [], []
        try:
            for _ in range(2):
                self.streams.append(
                    checked(
                        cuda.cuStreamCreate(cuda.CUstream_flags.CU_STREAM_NON_BLOCKING)
                    )
                )
            self.copy, self.flags = self.streams
            copied_count = (4 if ring else 2) * (world - 1)
            for _ in range(3 + copied_count + (2 if ring else 0)):
                self.events.append(
                    checked(
                        cuda.cuEventCreate(cuda.CUevent_flags.CU_EVENT_DISABLE_TIMING)
                    )
                )
            self.input_ready, self.copy_done, self.flag_done = self.events[:3]
            self.copied = self.events[3 : 3 + copied_count]
            self.add_done = self.events[-2:] if ring else []
        except Exception:
            self.close()
            raise

    def close(self):
        for stream in self.streams:
            checked(cuda.cuStreamSynchronize(stream))
        while self.events:
            checked(cuda.cuEventDestroy(self.events[-1]))
            self.events.pop()
        while self.streams:
            checked(cuda.cuStreamDestroy(self.streams[-1]))
            self.streams.pop()


def _functions(compiled, executor):
    if executor.exec_context is not None:
        functions = executor.exec_context.kernel_functions
    else:
        libraries, names = executor.jit_module.cuda_library, tuple(compiled.kernel_info)
        if len(libraries) != 1 or len(names) != 1:
            raise RuntimeError(
                "expected one loaded communication kernel library and entry"
            )
        kernel = checked(
            cuda.cuLibraryGetKernel(
                cuda.CUlibrary(int(libraries[0])), names[0].encode()
            )
        )
        functions = [checked(cuda.cuKernelGetFunction(kernel))]
    if not functions:
        raise RuntimeError("communication kernel has no resolved CUDA function")
    return functions


@functools.cache
def _kernels(device, ring):
    with torch.cuda.device(device):
        carveout = 100 if ring else None
        prepared = []
        for operation in (0, 1, 3) if ring else (0, 1, 2):
            compiled = (
                compiled_add(carveout)
                if operation == 3
                else compiled_flag(operation, carveout)
            )
            executor = compiled.to(device)
            if ring:
                attribute = cuda.CUfunction_attribute.CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT
                for function in _functions(compiled, executor):
                    checked(cuda.cuFuncSetAttribute(function, attribute, 100))
                    if checked(cuda.cuFuncGetAttribute(attribute, function)) != 100:
                        raise RuntimeError(
                            "ring communication carveout was not applied"
                        )
            prepared.append(executor)
        return tuple(prepared)


class _CeChannel:
    def __init__(self, group, max_numel, *, device, ring):
        self.group, self.rank, self.world_size = (
            group,
            dist.get_rank(group),
            dist.get_world_size(group),
        )
        self.device = None
        self.max_numel = max_numel
        self._streams, self._views = {}, {}
        self._slab = self._ce = None
        self._closed = self._failed = False
        error = None
        try:
            self.device = torch.device(device)
            if self.device.type == "cuda" and self.device.index is None:
                self.device = torch.device("cuda", torch.cuda.current_device())
            if (
                self.device.type != "cuda"
                or self.device.index is None
                or torch.cuda.get_device_capability(self.device) != (12, 0)
                or self.world_size not in ((2, 4, 8) if ring else (2, 4))
                or type(max_numel) is not int
                or max_numel <= 0
                or max_numel % (64 * self.world_size)
            ):
                raise ValueError(
                    "TP communication requires aligned BF16 shards on SM120 with TP2/4/8"
                )
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        agree(
            group,
            dict(phase="channel shape", max_numel=max_numel, ring=ring),
            error=error,
        )
        self._slots = 8 * (self.world_size - 1) + 2
        self._hs = self._slots - 2
        self._stride = ceil_div(max_numel * 2 // self.world_size, 128) * 128
        self._counter_offset = self._slots * 128
        self._scratch_offset = (
            self._counter_offset + ceil_div(self._slots * 8, 128) * 128
        )
        nbytes = self._scratch_offset + 2 * (self.world_size - 1) * self._stride
        try:
            error = None
            try:
                with torch.cuda.device(self.device):
                    kernels = _kernels(self.device.index, ring)
                    self._publish_kernel, self._wait_kernel = kernels[:2]
                    self._reuse_kernel = None if ring else kernels[2]
                    self._add_kernel = kernels[2] if ring else None
                    self._ce = _CeResources(self.world_size, ring)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
            agree(group, dict(phase="channel programs", ring=ring), error=error)
            with torch.cuda.device(self.device):
                self._slab = _IpcSlab(group, nbytes)
            error = None
            try:
                self._flags = tuple(
                    tuple(int(p) + 128 * slot for slot in range(self._slots))
                    for p in self._slab.pointers
                )
                self._flag_ptrs = tuple(
                    tuple(pointer(p) for p in flags) for flags in self._flags
                )
                local = int(self._slab.local)
                self._send = tuple(
                    pointer(local + self._counter_offset + 4 * i)
                    for i in range(self._slots)
                )
                self._wait = tuple(
                    pointer(local + self._counter_offset + 4 * (self._slots + i))
                    for i in range(self._slots)
                )
                self._scratch = tuple(
                    int(p) + self._scratch_offset for p in self._slab.pointers
                )
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
            agree(group, dict(phase="channel addresses", ring=ring), error=error)
        except Exception:
            self.destroy()
            raise

    @property
    def closed(self):
        return self._closed or self._failed

    def _check(self, tensor, role):
        if self.closed:
            raise RuntimeError("TP communication channel is closed")
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.device != self.device
            or tensor.dtype != torch.bfloat16
            or tensor.ndim != 2
            or not tensor.is_contiguous()
            or tensor.data_ptr() % 16
            or not 0 < tensor.numel() <= self.max_numel
        ):
            raise ValueError(
                "TP communication requires a prepared aligned contiguous BF16 matrix"
            )
        self._streams[role] = bind_stream(
            self.device, self._streams.get(role), "TP " + role
        )

    def _publish(self, peer, slot, stream, counter_slot=None):
        self._publish_kernel(
            self._flag_ptrs[peer][slot],
            self._send[slot if counter_slot is None else counter_slot],
            stream,
        )

    def _wait_flag(self, slot, stream):
        self._wait_kernel(self._flag_ptrs[self.rank][slot], self._wait[slot], stream)

    def _reuse(self, slot, counter_slot, stream):
        self._reuse_kernel(
            self._flag_ptrs[self.rank][slot], self._send[counter_slot], stream
        )

    def _start(self, stream, *, flags=True):
        ce = self._ce
        checked(cuda.cuEventRecord(ce.input_ready, stream))
        checked(cuda.cuStreamWaitEvent(ce.copy, ce.input_ready, 0))
        if flags:
            checked(cuda.cuStreamWaitEvent(ce.flags, ce.input_ready, 0))

    def _finish(self, stream, *, join):
        ce = self._ce
        checked(cuda.cuEventRecord(ce.copy_done, ce.copy))
        checked(cuda.cuEventRecord(ce.flag_done, ce.flags))
        if join:
            checked(cuda.cuStreamWaitEvent(stream, ce.copy_done, 0))
            checked(cuda.cuStreamWaitEvent(stream, ce.flag_done, 0))

    def _clear_stream_bindings(self):
        self._streams.clear()

    @_device_scope
    def destroy(self):
        if self._closed:
            return
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("destroy TP communication outside CUDA Graph capture")
        self._failed = True
        error = None
        try:
            torch.cuda.synchronize(self.device)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        agree(self.group, dict(phase="drain CE channel"), error=error)
        error = None
        if self._ce is not None:
            try:
                self._ce.close()
                self._ce = None
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
        self._views.clear()
        try:
            if self._slab is not None:
                self._slab.close()
                self._slab = None
        finally:
            agree(self.group, dict(phase="destroy CE resources"), error=error)
        self._closed = True


class DirectChannel(_CeChannel):
    def __init__(self, group, max_numel, *, device):
        self._ready_chunks = 0
        super().__init__(group, max_numel, device=device, ring=False)

    @staticmethod
    def ready_capacity(world_size):
        if world_size not in (2, 4):
            raise ValueError("Direct Shared pieces require TP2 or TP4")
        return (8 * (world_size - 1) + 2) // (world_size - 1) - 1

    def peer(self, rows, width):
        if (
            self.closed
            or rows * width * self.world_size != self.max_numel
            or min(rows, width) <= 0
        ):
            raise ValueError("invalid Direct peer view")
        key = rows, width
        if key not in self._views:
            self._views[key] = pack_strided_memory(
                self._scratch[self.rank],
                width * 2,
                width * 2,
                (self.world_size - 1) * rows,
                torch.uint16,
                self.device.index,
                owner=self,
            ).view(torch.bfloat16)
        return self._views[key]

    def configure_pieces(self, chunks):
        if (
            self.closed
            or type(chunks) is not int
            or not 0 < chunks <= self.ready_capacity(self.world_size)
        ):
            raise ValueError("Shared ready count exceeds the channel capacity")
        self._ready_chunks = chunks

    def ready_tensor(self):
        if self.closed or not self._ready_chunks:
            raise RuntimeError("configure Shared pieces before obtaining ready flags")
        return pack_strided_memory(
            self._flags[self.rank][0],
            4,
            128,
            (self.world_size - 1) * self._ready_chunks,
            torch.int32,
            self.device.index,
            owner=self,
        )

    def _plane(self, owner, sender):
        return self._scratch[owner] + _peer_slot(owner, sender) * self._stride

    def _push(self, inp, *, scatter):
        if inp.numel() * (1 if scatter else self.world_size) != self.max_numel:
            raise ValueError("Direct payload disagrees with the prepared shard")
        ce, stream = self._ce, _stream(self.device)
        shard = inp.numel() // self.world_size if scatter else inp.numel()
        pieces = _pieces(shard)
        nbytes = shard * 2 // pieces
        self._start(stream)
        for step in range(1, self.world_size):
            peer = self.rank ^ step
            local, remote = _peer_slot(self.rank, peer), _peer_slot(peer, self.rank)
            self._reuse(2 * (self.world_size - 1) + local, 2 * local, ce.copy)
            source = inp.data_ptr() + (peer * shard * 2 if scatter else 0)
            for piece in range(pieces):
                slot = 2 * local + piece
                checked(
                    cuda.cuMemcpyDtoDAsync(
                        self._plane(peer, self.rank) + piece * nbytes,
                        source + piece * nbytes,
                        nbytes,
                        ce.copy,
                    )
                )
                checked(cuda.cuEventRecord(ce.copied[slot], ce.copy))
                checked(cuda.cuStreamWaitEvent(ce.flags, ce.copied[slot], 0))
                self._publish(peer, 2 * remote + piece, ce.flags, slot)
        self._finish(stream, join=False)

    @_device_scope
    def push_routed(self, inp):
        self._check(inp, "send")
        if inp.shape[0] % self.world_size:
            raise ValueError("Routed rows must divide the TP group")
        self._push(inp, scatter=True)

    def _receive(self, elements, stream):
        for peer in range(self.world_size):
            if peer != self.rank:
                for piece in range(_pieces(elements)):
                    self._wait_flag(2 * _peer_slot(self.rank, peer) + piece, stream)

    @_device_scope
    def wait_routed_ready(self, inp):
        self._check(inp, "receive")
        if inp.numel() != self.max_numel or inp.shape[0] % self.world_size:
            raise ValueError("Routed input disagrees with the prepared shard")
        self._receive(inp.numel() // self.world_size, _stream(self.device))

    @_device_scope
    def consumed(self, anchor):
        self._check(anchor, "consumed")
        self._consumed(_stream(self.device))

    def _consumed(self, stream):
        base = 2 * (self.world_size - 1)
        for peer in range(self.world_size):
            if peer != self.rank:
                self._publish(
                    peer,
                    base + _peer_slot(peer, self.rank),
                    stream,
                    base + _peer_slot(self.rank, peer),
                )

    @_device_scope
    def retire(self, anchor):
        self._check(anchor, "retire")
        self._retire(_stream(self.device))

    def _retire(self, stream):
        checked(cuda.cuStreamWaitEvent(stream, self._ce.copy_done, 0))
        checked(cuda.cuStreamWaitEvent(stream, self._ce.flag_done, 0))

    @_device_scope
    def push_shared(self, inp, chunk_rows):
        self._check(inp, "shared")
        if (
            inp.numel() != self.max_numel
            or inp.shape[0] % self.world_size
            or chunk_rows <= 0
            or ceil_div(inp.shape[0] // self.world_size, chunk_rows)
            != self._ready_chunks
        ):
            raise ValueError("Shared input disagrees with the prepared pieces")
        rows, width = inp.shape[0] // self.world_size, inp.shape[1]
        peers, pieces, stream, ce = (
            self.world_size - 1,
            self._ready_chunks,
            _stream(self.device),
            self._ce,
        )
        for slot in range(peers * pieces):
            checked(
                cuda.cuStreamWriteValue32(stream, self._flags[self.rank][slot], 0, 0)
            )
        for peer in range(self.world_size):
            if peer != self.rank:
                checked(
                    cuda.cuStreamWriteValue32(
                        stream,
                        self._flags[peer][peers * pieces + _peer_slot(peer, self.rank)],
                        1,
                        0,
                    )
                )
        self._start(stream, flags=False)
        for step in range(1, self.world_size):
            peer = self.rank ^ step
            local, remote = _peer_slot(self.rank, peer), _peer_slot(peer, self.rank)
            permit = self._flags[self.rank][peers * pieces + local]
            checked(
                cuda.cuStreamWaitValue32(
                    ce.copy,
                    permit,
                    1,
                    cuda.CUstreamWaitValue_flags.CU_STREAM_WAIT_VALUE_EQ,
                )
            )
            checked(cuda.cuStreamWriteValue32(ce.copy, permit, 0, 0))
            for piece in range(pieces):
                begin = piece * chunk_rows
                nbytes = min(chunk_rows, rows - begin) * width * 2
                checked(
                    cuda.cuMemcpyDtoDAsync(
                        self._plane(peer, self.rank) + begin * width * 2,
                        inp.data_ptr() + (peer * rows + begin) * width * 2,
                        nbytes,
                        ce.copy,
                    )
                )
                checked(
                    cuda.cuStreamWriteValue32(
                        ce.copy, self._flags[peer][remote * pieces + piece], 1, 0
                    )
                )
        checked(cuda.cuEventRecord(ce.copy_done, ce.copy))

    @_device_scope
    def wait_shared_ready(self, anchor, piece):
        self._check(anchor, "shared_consumer")
        if not 0 <= piece < self._ready_chunks:
            raise ValueError("Shared piece is outside the prepared region")
        for peer in range(self.world_size - 1):
            checked(
                cuda.cuStreamWaitValue32(
                    _stream(self.device),
                    self._flags[self.rank][peer * self._ready_chunks + piece],
                    1,
                    cuda.CUstreamWaitValue_flags.CU_STREAM_WAIT_VALUE_EQ,
                )
            )

    @_device_scope
    def retire_shared(self, anchor):
        self._check(anchor, "shared_retire")
        checked(cuda.cuStreamWaitEvent(_stream(self.device), self._ce.copy_done, 0))

    @_device_scope
    def all_gather(self, inp, out):
        self._check(inp, "all_gather")
        if (
            out.device != self.device
            or out.dtype != inp.dtype
            or not out.is_contiguous()
            or out.shape != (self.world_size * inp.shape[0], inp.shape[1])
            or out.data_ptr() % 16
            or out.numel() != self.max_numel
            or out.untyped_storage().data_ptr() == inp.untyped_storage().data_ptr()
        ):
            raise ValueError(
                "all-gather output must be distinct, aligned and rank-major"
            )
        nbytes, stream = inp.numel() * 2, _stream(self.device)
        checked(
            cuda.cuMemcpyDtoDAsync(
                out.data_ptr() + self.rank * nbytes, inp.data_ptr(), nbytes, stream
            )
        )
        self._push(inp, scatter=False)
        self._receive(inp.numel(), stream)
        for peer in range(self.world_size):
            if peer != self.rank:
                checked(
                    cuda.cuMemcpyDtoDAsync(
                        out.data_ptr() + peer * nbytes,
                        self._plane(self.rank, peer),
                        nbytes,
                        stream,
                    )
                )
        self._consumed(stream)
        self._retire(stream)
        for peer in range(self.world_size):
            if peer != self.rank:
                slot = _peer_slot(self.rank, peer)
                self._reuse(2 * (self.world_size - 1) + slot, 2 * slot, stream)


class RingChannel(_CeChannel):
    def __init__(self, group, max_numel, *, device):
        self._work = None
        super().__init__(group, max_numel, device=device, ring=True)

    def peer(self, rows, width):
        if (
            self.closed
            or rows * width * self.world_size != self.max_numel
            or min(rows, width) <= 0
        ):
            raise ValueError("invalid Ring peer view")
        key = rows, width
        if key not in self._views:
            if self.world_size > 2 and self._work is None:
                self._work = torch.empty(
                    self.max_numel, device=self.device, dtype=torch.bfloat16
                )
            address = self._scratch[self.rank] + (self.world_size - 2) * self._stride
            self._views[key] = pack_strided_memory(
                address,
                width * 2,
                width * 2,
                rows,
                torch.uint16,
                self.device.index,
                owner=self,
            ).view(torch.bfloat16)
        return self._views[key]

    @_device_scope
    def push_partial(self, inp):
        self._check(inp, "ring_partial_push")
        if (
            inp.numel() != self.max_numel
            or inp.shape[0] % self.world_size
            or not self._views
        ):
            raise ValueError("prepare a matching Ring peer view before sending")
        stream, ce = _stream(self.device), self._ce
        work = inp if self.world_size == 2 else self._work
        shard = self.max_numel // self.world_size
        pieces = _pieces(shard)
        piece_elems = shard // pieces
        nbytes, next_rank = piece_elems * 2, (self.rank + 1) % self.world_size
        self._start(stream)
        for step in range(self.world_size - 1):
            send, receive = (
                (self.rank - step) % self.world_size,
                (self.rank - step - 1) % self.world_size,
            )
            for piece in range(pieces):
                slot = step * pieces + piece
                if step:
                    checked(cuda.cuStreamWaitEvent(ce.copy, ce.add_done[piece], 0))
                source = inp if step == 0 else work
                checked(
                    cuda.cuMemcpyDtoDAsync(
                        self._scratch[next_rank] + step * self._stride + piece * nbytes,
                        source.data_ptr() + send * shard * 2 + piece * nbytes,
                        nbytes,
                        ce.copy,
                    )
                )
                checked(cuda.cuEventRecord(ce.copied[slot], ce.copy))
                checked(cuda.cuStreamWaitEvent(ce.flags, ce.copied[slot], 0))
                self._publish(next_rank, slot, ce.flags)
                self._wait_flag(slot, stream)
                if step < self.world_size - 2:
                    offset = receive * shard * 2 + piece * nbytes
                    packs = piece_elems // 8
                    self._add_kernel(
                        pointer(work.data_ptr() + offset, 16),
                        pointer(inp.data_ptr() + offset, 16),
                        pointer(
                            self._scratch[self.rank]
                            + step * self._stride
                            + piece * nbytes,
                            16,
                        ),
                        packs,
                        min(ceil_div(packs, 256), 64),
                        stream,
                    )
                    checked(cuda.cuEventRecord(ce.add_done[piece], stream))
        self._finish(stream, join=True)

    @_device_scope
    def retire(self, anchor):
        self._check(anchor, "ring_retire")
        self._handshake(_stream(self.device))

    def _handshake(self, stream):
        self._publish((self.rank - 1) % self.world_size, self._hs, stream)
        self._wait_flag(self._hs, stream)

    @_device_scope
    def all_gather(self, out):
        self._check(out, "ring_all_gather")
        if out.numel() != self.max_numel:
            raise ValueError(
                "Ring all-gather output disagrees with its prepared payload"
            )
        stream, ce = _stream(self.device), self._ce
        shard = self.max_numel // self.world_size
        pieces = _pieces(shard)
        nbytes = shard * 2 // pieces
        next_rank = (self.rank + 1) % self.world_size
        self._start(stream)
        for iteration in range(self.world_size - 1):
            step = self.world_size - 1 + iteration
            send, receive = (
                (self.rank + 1 - iteration) % self.world_size,
                (self.rank - iteration) % self.world_size,
            )
            for piece in range(pieces):
                slot = step * pieces + piece
                if iteration:
                    checked(cuda.cuStreamWaitEvent(ce.copy, ce.add_done[piece], 0))
                checked(
                    cuda.cuMemcpyDtoDAsync(
                        self._scratch[next_rank] + step * self._stride + piece * nbytes,
                        out.data_ptr() + send * shard * 2 + piece * nbytes,
                        nbytes,
                        ce.copy,
                    )
                )
                checked(cuda.cuEventRecord(ce.copied[slot], ce.copy))
                checked(cuda.cuStreamWaitEvent(ce.flags, ce.copied[slot], 0))
                self._publish(next_rank, slot, ce.flags)
                self._wait_flag(slot, stream)
                checked(
                    cuda.cuMemcpyDtoDAsync(
                        out.data_ptr() + receive * shard * 2 + piece * nbytes,
                        self._scratch[self.rank] + step * self._stride + piece * nbytes,
                        nbytes,
                        stream,
                    )
                )
                checked(cuda.cuEventRecord(ce.add_done[piece], stream))
        self._finish(stream, join=True)
        self._handshake(stream)

    @_device_scope
    def destroy(self):
        super().destroy()
        self._work = None


class AllReduceChannel:
    def __init__(self, group, shapes, *, device, sm_only=False):
        from flashinfer.autotuner import autotune
        from flashinfer.comm.pcie_ipc_ar import PcieIpcAllReduceWorkspace
        from flashinfer.comm.pcie_ipc_policy import (
            IpcVariant,
            get_pcie_ipc_launch_config,
        )
        from flashinfer.comm.pcie_ipc_tuning import PCIE_IPC_CUSTOM_OP

        self.device = None
        self._workspace = None
        with torch.cuda.device(device):
            self._workspace = PcieIpcAllReduceWorkspace(
                group, max(rows * width for rows, width in shapes)
            )
            self.device = self._workspace.device
            try:
                with autotune(False, skip_ops={PCIE_IPC_CUSTOM_OP}):
                    configurations = self._workspace.prepare(shapes)
                if any(value is None for value in configurations.values()):
                    raise ValueError(
                        "the AllReduce policy cannot serve a prepared tail shape"
                    )
                if sm_only:
                    sm_variants = (
                        IpcVariant.UNSTAGED,
                        IpcVariant.STAGED,
                        IpcVariant.STAGED_RING,
                        IpcVariant.FLAT_STAGED,
                    )
                    for shape, config in configurations.items():
                        if config.variant not in sm_variants:
                            config = get_pcie_ipc_launch_config(
                                self._workspace.world_size,
                                shape[0] * shape[1],
                                2,
                                self._workspace.max_blocks,
                            )
                            if config is None or config.variant not in sm_variants:
                                raise ValueError(
                                    "decode requires an available FI SM AllReduce configuration"
                                )
                            configurations[shape] = config
                self._configs = configurations
            except Exception:
                self.destroy()
                raise

    @property
    def closed(self):
        return self._workspace is None

    @_device_scope
    def all_reduce(self, inp, out):
        if self.closed:
            raise RuntimeError("tail AllReduce workspace is closed")
        for tensor in (inp, out):
            if (
                tensor.device != self.device
                or tensor.dtype != torch.bfloat16
                or not tensor.is_contiguous()
                or tensor.data_ptr() % 16
            ):
                raise ValueError(
                    "tail AllReduce requires aligned contiguous BF16 tensors"
                )
        if inp.shape != out.shape:
            raise ValueError("tail AllReduce input and output shapes must match")
        first, last = inp.data_ptr(), inp.data_ptr() + inp.numel() * inp.element_size()
        if (
            out.data_ptr() < last
            and first < out.data_ptr() + out.numel() * out.element_size()
        ):
            raise ValueError("tail AllReduce output must not alias input")
        try:
            config = self._configs[tuple(inp.shape)]
        except KeyError as exc:
            raise ValueError("AllReduce input shape was not prepared") from exc
        return self._workspace.all_reduce(inp, out=out, config=config, enable_pdl=False)

    def _clear_stream_bindings(self):
        if self._workspace is not None:
            self._workspace.rebind_stream()

    @_device_scope
    def destroy(self):
        if self._workspace is not None:
            self._workspace.destroy()
            self._workspace = None
