# Copyright (c) 2026 by FlashInfer team.
# Licensed under the Apache License, Version 2.0.
"""Request-queued decode ingress for the persistent recovery kernel."""

from threading import RLock

import cutlass
import cutlass.cute as cute
import cuda.bindings.driver as cuda

@cute.jit
def enqueue_request(row, next_n, marks, request_queue):
    request = row // next_n
    prior = cute.arch.atomic_cas(
        (marks.iterator + request).llvm_ptr,
        cmp=cutlass.Int32(0), val=cutlass.Int32(1), sem="relaxed", scope="gpu",
    )
    if prior == 0:
        slot = cute.arch.atomic_add(
            request_queue.iterator.llvm_ptr, cutlass.Int32(1),
            sem="relaxed", scope="gpu",
        )
        request_queue[slot + 1] = request


@cute.jit
def enqueue_failed_row(row, row_queue, request_queue, request_marks, next_n):
    """Publish a row and, when present, its deduplicated request."""
    position = cute.arch.atomic_add(
        row_queue.iterator.llvm_ptr,
        cutlass.Int32(1),
        sem="relaxed",
        scope="gpu",
    )
    row_queue[position + 1] = row
    if cutlass.const_expr(request_queue is not None):
        enqueue_request(row, next_n, request_marks, request_queue)


def request_recovery_arguments(row_queue):
    """Use independent request extents for the optional selector queue ABI."""
    def vector():
        return cute.runtime.make_fake_compact_tensor(
            cutlass.Int32, (cute.sym_int(),), stride_order=(0,), assumed_align=16,
        )
    return row_queue, vector(), vector(), cutlass.Int32(0)


def recovery_geometry(batch, next_n, heads, max_keys, top_k, sms, budget=64 << 20):
    """Bound dense/candidate storage by persistent slots, independent of batch."""
    if min(batch, next_n, heads, max_keys, top_k, sms) < 1:
        raise ValueError("recovery dimensions must be positive")
    # Origin's automatic weight cache needs at most one warp of query rows.
    umma_n = min(256, max(128, min(
        1 << (next_n * heads - 1).bit_length(), heads * cute.arch.WARP_SIZE,
    )))
    block_q = umma_n // heads
    columns = (max_keys + 255) // 256 * 256
    candidate_words = 32 * top_k + 8
    bytes_per_query = columns * 4 + candidate_words * 8
    scratch_budget = budget - (3 * batch + 2) * 4
    task_queries = min(next_n, block_q, scratch_budget // bytes_per_query)
    if task_queries < 1:
        raise ValueError("recovery budget cannot hold one query")
    slots = min(batch, max(1, sms // 16), scratch_budget // (task_queries * bytes_per_query))
    return umma_n, task_queries, slots, columns, candidate_words


class DecodeQueueRecovery:
    """Consume K3's failed-row queue with fixed-slot request recovery scratch.

    K3 may also provide one deduplicated request per entry. Prepare that
    ingress with request_recovery=True; run() defaults to the standalone
    failed-row ingress. Both entry points are compiled before graph capture.

    Serialize calls using this workspace. Each independently replayed caller
    graph needs its own queue, counters and scratch. Discard caller graphs
    before closing or dropping the workspace. Garbage collection queues its
    scratch for retirement. Workspace construction and explicit close drain
    retired scratch on the same device and must run outside graph capture.
    """

    # Buffers of collected workspaces, by device, until an eager drain.
    _retired = {}
    _retirement_lock = RLock()

    @classmethod
    def _retire(cls, device, owners):
        """Keep launch buffers alive without making CUDA calls from a finalizer."""
        with cls._retirement_lock:
            cls._retired.setdefault(device, []).append(owners)

    @classmethod
    def _drain_retired(cls, torch, device, *, synchronize=False):
        """Release retired buffers at an eager boundary on their device."""
        with cls._retirement_lock:
            pending = cls._retired.pop(device, ())
        if not pending and not synchronize:
            return
        try:
            torch.cuda.synchronize(device)
        except BaseException:
            # Launches may still read these buffers: keep them queued.
            if pending:
                with cls._retirement_lock:
                    cls._retired.setdefault(device, []).extend(pending)
            raise

    def __init__(
        self, *, operands, starts, ends,
        thresholds, counts, upper, row_queue, out, page_size, max_keys,
        next_n, top_k, math_mode, sms, request_recovery=False,
        recycle=False, reset_counts=None, uniform_query_weight=False,
        deterministic=False, sort=True, fp16_rescale=None,
    ):
        import torch
        import weakref
        from .fp8_queue_recovery import FP8PrefillMQALogitsKernel

        self._torch = torch
        self._closed = False
        # One list, shared by every binding of this scratch: one caller graph.
        self._capture_id = [0]
        inputs = operands.inputs
        q, weights, pages = inputs.q, inputs.weights, inputs.pages
        seq_lens, block_table = inputs.seq_lens, inputs.block_table
        batch, heads = seq_lens.numel(), q.shape[-2]
        umma_n, task_queries, slots, columns, candidate_words = recovery_geometry(
            batch, next_n, heads, max_keys, top_k, sms,
        )
        device = q.device
        # Construction is eager (new shapes are never planned during capture),
        # so free the buffers that collected workspaces left on this device.
        self._drain_retired(torch, device)
        self.dense = torch.empty(
            (slots * task_queries, columns), device=device, dtype=torch.float32,
        )
        self.candidates = torch.empty(
            (slots * task_queries, candidate_words), device=device, dtype=torch.int64,
        )
        self.marks = torch.zeros(batch, device=device, dtype=torch.int32)
        self.queue = torch.zeros(batch + 2, device=device, dtype=torch.int32)
        self.counters = torch.zeros_like(self.marks)
        pool = pages.view(torch.uint8).reshape(pages.shape[0], -1)
        page_bytes = page_size * 132
        keys = operands.view(pages, torch.as_strided(
            pool, (page_size, 128, pages.shape[0]), (128, 1, page_bytes),
        ))
        scales = operands.view(pages, pool[:, page_size * 128:].view(torch.float32).t())
        query = operands.view(q, q.view(torch.uint8).reshape(-1, 128))
        if uniform_query_weight:
            weight = weights if isinstance(weights, float) else 1.0
        else:
            weight = operands.view(weights, weights.reshape(-1))
        self._owners = (q, weights, pages, seq_lens, block_table, keys, scales)
        kernel_options = dict(
            num_heads=heads, umma_n=umma_n, num_sms=0,
            mode="recover", top_k=top_k, capacity=24 * top_k, splits=16,
            max_w_in_reg=0, num_epi_subtiles=1, math_registers=208,
            store_registers=88, max_umma_pipeline=True,
            use_relu_trick=math_mode == "relu_fast", pdl=True,
            paged_kv=True, page_size=page_size, next_n=next_n,
            deterministic=deterministic, sort=sort,
            # The recovery query tile is part of its resolved tactic. Keep
            # the base's partial-tile simplification with a runtime arena.
            task_queries=task_queries,
            uniform_query_weight=uniform_query_weight,
        )
        if fp16_rescale is not None:
            kernel_options.update(
                native_fp16=True, use_relu_trick=False, fp16_rescale=fp16_rescale
            )
        if fp16_rescale is not None and not uniform_query_weight:
            kernel_options["weight_dtype"] = cutlass.Float16
        self._args = (
            keys, scales, query, weight,
            self.dense, starts, ends, thresholds, counts, self.candidates, out,
            self.counters, row_queue, upper, batch * next_n, max_keys,
        )
        # Required metadata follows the stream in the separate paged entry ABI.
        metadata = (block_table, seq_lens, self.marks)
        from flashinfer.experimental.attn_scores.prims_ts.attn_score_compile_cache import (
            TensorSignature,
            compile_decode_stage,
            signature_arguments,
        )

        stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        launch_ctas = self._launch_ctas = slots * 16
        options = "--enable-tvm-ffi"
        major, minor = torch.cuda.get_device_capability(device)
        arch = f"sm_{major}{minor}a"

        def rows(tensor):
            if tensor is None:
                return None
            if isinstance(tensor, float):
                return 1.0
            return TensorSignature.bind(tensor, axes=(0,))

        def compile_ingress(use_requests, launch_args, metadata):
            kernel = FP8PrefillMQALogitsKernel(
                **kernel_options, request_recovery=use_requests,
            )
            signature = (
                TensorSignature.bind(launch_args[0], axes=(2,)),
                TensorSignature.bind(launch_args[1], axes=(1,)),
                *map(rows, launch_args[2:14]),
                *launch_args[14:],
            )
            metadata_spec = (rows(metadata[0]), rows(metadata[1]), rows(metadata[2]))
            if len(metadata) > 3:
                metadata_spec += (tuple(rows(tensor) for tensor in metadata[3]),)

            def compile_kernel():
                *operands, meta, sizes = signature_arguments(
                    (*signature, metadata_spec, launch_ctas)
                )
                return cute.compile(
                    kernel.paged, *operands, stream, meta, sizes, options=options,
                )

            return compile_decode_stage(
                kernel.paged, (*signature, metadata_spec, launch_ctas),
                options, arch, compile_kernel,
            )

        self._metadata = metadata
        self._row_args = self._args
        self._row_recover = compile_ingress(False, self._args, metadata)
        self._request_recovery = bool(request_recovery)
        self._standalone_recover = self._row_recover
        if request_recovery:
            self._args = (*self._args[:12], self.queue, *self._args[13:])
            self._standalone_recover = compile_ingress(True, self._args, metadata)
        self._recover = self._standalone_recover
        self._chain_metadata = metadata
        if recycle:
            self._chain_metadata = (*metadata, (row_queue, reset_counts))
            self._recover = compile_ingress(
                request_recovery, self._args, self._chain_metadata,
            )
        self.workspace_bytes = sum(
            t.numel() * t.element_size()
            for t in (self.dense, self.candidates, self.marks, self.queue, self.counters)
        )
        # GC may run this during another stream's graph capture, where CUDA
        # calls fail: queue the launch buffers instead of synchronizing. The
        # callback is bound to the class so it holds no reference to self.
        # Keep only workspace-owned buffers so detached templates release caller inputs.
        scratch = (
            self.dense, self.candidates, self.marks, self.queue, self.counters,
            starts, ends, thresholds, counts, row_queue, upper, reset_counts, out,
        )
        self._finalizer = weakref.finalize(
            self, type(self)._retire, device, scratch,
        )

    def run(self, *, reset_scratch=True, request_recovery=False):
        if self._closed:
            raise RuntimeError("paged recovery is closed")
        if request_recovery and reset_scratch:
            raise ValueError("request recovery requires reset_scratch=False to preserve the queue")
        with self._torch.cuda.device(self.dense.device):
            self._run_on_device(reset_scratch, request_recovery)

    def _run_on_device(self, reset_scratch, request_recovery=False):
        if self._torch.cuda.is_current_stream_capturing():
            capture = cuda.cuStreamGetCaptureInfo(
                cuda.CUstream(self._torch.cuda.current_stream().cuda_stream)
            )
            if capture[0] != cuda.CUresult.CUDA_SUCCESS:
                raise RuntimeError("cannot query paged recovery capture")
            capture_id = int(capture[2])
            if self._capture_id[0] and self._capture_id[0] != capture_id:
                raise RuntimeError(
                    "one input shape serves one caller graph: use another wrapper,"
                    " or clear_pools() before recapturing"
                )
            self._capture_id[0] = capture_id
        # Standalone ingress keeps its queue for inspection after recovery.
        if reset_scratch:
            self.marks.zero_()
            self.queue.zero_()
            self.counters.zero_()
        if not reset_scratch and request_recovery == self._request_recovery:
            self._recover(*self._args, self._chain_metadata, self._launch_ctas)
        elif request_recovery:
            if not self._request_recovery:
                raise ValueError("request recovery ingress was not prepared")
            self._standalone_recover(*self._args, self._metadata, self._launch_ctas)
        else:
            self._row_recover(*self._row_args, self._metadata, self._launch_ctas)

    def close(self):
        if not self._closed:
            # After this synchronize, this workspace's own buffers are idle and
            # can be freed with the object, so the finalizer is not needed.
            self._drain_retired(self._torch, self.dense.device, synchronize=True)
            self._finalizer.detach()
            self._closed = True
