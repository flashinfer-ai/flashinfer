# Copyright (c) 2026 by FlashInfer team.
# Licensed under the Apache License, Version 2.0.
"""Request-local K1–K4 scoring over packed continuous inputs."""

import torch
from cutlass.cute.runtime import from_dlpack

from ._topk_capacity import (
    _bind_metadata_module_lifetime,
    _drain_deferred_metadata_modules,
)
from ._topk_runtime import _compile_for_device, _current_stream
from .kernels.packed_request import PackedRequestCopy, PackedRequestGather
from .selective_prefill import _CapacitySelectiveTopKPlan


def _row_words(src, dst):
    width = src.stride(0) * src.element_size()
    if (
        not src.is_contiguous()
        or not dst.is_contiguous()
        or width != dst.stride(0) * dst.element_size()
        or width % 4
    ):
        raise ValueError(
            "packed copies require contiguous rows of equal word-aligned width"
        )
    return width // 4


def _words(tensor):
    return from_dlpack(
        tensor.view(torch.int32).view(-1), assumed_align=4
    ).mark_layout_dynamic(leading_dim=0)


class _BatchedSelectiveTopKPlan(_CapacitySelectiveTopKPlan):
    _supports_packed = True

    def __init__(self, **options):
        super().__init__(**options)
        capacity = self._capacity
        n = min(
            self._num_keys,
            max(1, capacity.max_context_length // capacity.compression_ratio),
        )
        if self._qkv_dtype != "fp8":
            n = (n + 255) // 256 * 256
        align = max(8 if capacity.num_heads == 32 else 1, 256 // capacity.num_heads)
        rows = self._state._refresh_kernel.max_query_rows
        local_rows = (rows + align - 1) // align * align
        parallel = (
            self.math_mode == "relu_strict"
            and self._logits_dtype == torch.float32
            and self._state.weights.dtype == torch.float32
            and not self._candidate_capacity
            and not self._publish_candidate_blocks
            and not self._qwen
            and self.top_k <= 1024
            and capacity.num_heads in (32, 64)
            and 16384 <= n <= 131072
            and n * capacity.compression_ratio >= 65536
            and local_rows <= 4096
        )
        worker_limit = 4
        if (
            parallel
            and capacity.num_heads == 32
            and self._qkv_dtype == "fp8"
            and self.top_k == 512
            and 64 * self.top_k <= n < 128 * self.top_k
        ):
            # The paired K2 tile scores eight queries in two KV partitions.
            filter_ctas = 2 * (local_rows // 8)
            sms = torch.cuda.get_device_properties(
                self._state.device
            ).multi_processor_count
            if filter_ctas <= sms:
                worker_limit = 8
        direct_sparse_kv = (
            self._candidate_capacity
            and self.math_mode == "native_bf16"
            and self._state.weights.dtype == torch.bfloat16
            and not (self._deterministic and self._logits_dtype == torch.float16)
            and n >= 65536
        )
        parallel_consumer = (
            direct_sparse_kv
            and local_rows <= 2048
            and (local_rows <= 1024 or n >= 131072)
        )
        workers = (
            min(capacity.max_batch_size, worker_limit, options.get("max_workers", 8))
            if parallel or parallel_consumer
            else 1
        )
        local_options = options | dict(
            max_batch_size=1,
            max_chunk_size=local_rows,
            num_keys=n,
            _candidate_chunk_size=capacity.max_chunk_size,
        )
        self._locals = tuple(
            _CapacitySelectiveTopKPlan(**local_options) for _ in range(workers)
        )
        for local in self._locals:
            if direct_sparse_kv:
                local._packed_kv_addresses = torch.zeros(
                    2, device=self._state.device, dtype=torch.int64
                )
            local._repair_error = self._repair_error
        self._worker_streams = tuple(
            torch.cuda.Stream(device=self._state.device) for _ in range(workers - 1)
        )
        self._direct_first = workers == 1 and local_rows <= capacity.max_chunk_size
        self._copies = {}
        self._gathers = {}
        self._validation_ctas = 0
        self._validate = None
        if self._qwen and self._qkv_dtype == "fp8":
            self._validation_ctas = min(
                32, (max(n, rows * capacity.num_heads) + 255) // 256
            )
            self._batch_flags = self._metadata_flags.new_empty(
                capacity.max_batch_size * self._validation_ctas
            )
        self._publish_bounds = self._validation_ctas > 0 or not (
            self._candidate_capacity or self._qwen or self._fast
        )
        self._published = self._published_lens = None
        if self._publish_candidate_blocks:
            self._published = torch.full(
                (capacity.max_chunk_size, 2048),
                2147483647,
                device=self._state.device,
                dtype=torch.int32,
            )
            self._published_lens = torch.zeros_like(self._starts)
        self._cache_protected_ranges()

    @property
    def num_workers(self):
        return len(self._locals)

    def prepare_pool(self, keys, *, k_scale=None):
        if k_scale is None:
            k_scale = self._k_scale
        _drain_deferred_metadata_modules()
        key = self._pool_key(keys, k_scale)
        with torch.cuda.device(self._state.device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("prepare_pool must run outside CUDA graph capture")
            self._k_scale = k_scale
            if key in self._pool_bindings:
                self._engine = self._engines[key]
                return
            self._state.prepare()
            self._state.refresh()
            arg = _words(self._starts)
            for width in (1, 4):
                if width not in self._copies:
                    self._copies[width] = _bind_metadata_module_lifetime(
                        _compile_for_device(
                            self._state.device,
                            PackedRequestCopy(width),
                            arg,
                            arg,
                            arg,
                            0,
                            1,
                            0,
                            0,
                            0,
                            _current_stream(self._state.device),
                        )
                    )
            bindings = tuple(
                self._prepare_worker(local, keys, k_scale, i == 0)
                for i, local in enumerate(self._locals)
            )
            self._engine = self._engines[key] = bindings[0][True][1]
            validation_args = (
                self._prepare_validation(k_scale) if self._validation_ctas else ()
            )
            self._pool_bindings[key] = (
                keys,
                bindings,
                validation_args,
            )
            self._scale_owners[key] = k_scale
            self._cache_protected_ranges()

    def _prepare_worker(self, local, keys, scales, handles_first):
        if local._engine is None:
            local._packed_k = keys.new_zeros((local._num_keys, keys.shape[1]))
            local._packed_scale = scales.new_full(
                (local._num_keys, *scales.shape[1:]),
                1 if self._qkv_dtype == "fp8" else 127,
            )
            local.prepare_pool(local._packed_k, k_scale=local._packed_scale)
        staged = local._pool_key(local._packed_k, local._packed_scale)
        routes = {}
        for first in (False, True) if handles_first else (False,):
            key = staged
            if first:
                first_k, first_scale = (
                    keys[: local._num_keys],
                    scales[: local._num_keys],
                )
                direct = (
                    ((local._state.q, self._state.q), (local._selected, self._selected))
                    if self._direct_first
                    else ()
                )
                local.prepare_pool(first_k, k_scale=first_scale, _bindings=direct)
                key = local._pool_key(first_k, first_scale)
            args = self._prepare_gather(local, keys, scales, first)
            routes[first] = (key, local._engines[key], args)
        return routes

    def _prepare_validation(self, scales):
        from .kernels.selective_prefill_metadata import PackedPrefillValidation

        state = self._state
        args = tuple(
            from_dlpack(t, assumed_align=4)
            for t in (
                state.weights.flatten(),
                scales.flatten(),
                self._starts,
                state.safe_qo_indptr,
                state.physical_kv_indptr,
                self._batch_flags,
            )
        )
        if self._validate is None:
            kernel = PackedPrefillValidation(
                self._capacity.num_heads,
                self._qwen,
                self._fast,
                False,
                self._validation_ctas,
                pdl=False,
            )
            self._validate = _bind_metadata_module_lifetime(
                _compile_for_device(
                    state.device, kernel, args, _current_stream(state.device)
                )
            )
        return args

    def clear_pools(self):
        super().clear_pools()
        for local in self._locals:
            local.clear_pools()
            local._packed_k = local._packed_scale = None
            local._cache_protected_ranges()
        self._cache_protected_ranges()

    def _overlaps_plan(self, bounds):
        return super()._overlaps_plan(bounds) or any(
            local._overlaps_plan(bounds) for local in self._locals
        )

    def _prepare_gather(self, local, keys, scales, first):
        state = self._state
        pairs = [(state.weights, local._state.weights, False)]
        if not (first and self._direct_first):
            pairs.append((state.q, local._state.q, False))
        if self._q_scale is not None:
            pairs.append((self._q_scale, local._q_scale, False))
        if not first:
            pairs.extend(
                ((keys, local._packed_k, True), (scales, local._packed_scale, True))
            )
        if self._candidate_capacity:
            pairs.append((self._candidate_input, local._candidate_input, False))
        row_words = [_row_words(src, dst) for src, dst, _ in pairs]
        sources = tuple(_words(src) for src, _, _ in pairs)
        targets = tuple(_words(dst) for _, dst, _ in pairs)
        bounds = tuple(
            _words(t)
            for t in (
                state.safe_qo_indptr,
                state.physical_kv_indptr,
                state.row_ends,
                local._state.active_shape,
                local._state.physical_kv_indptr,
                local._state.row_ends,
                local._starts,
                local._ends,
                local._score_ends,
                local._state.safe_qo_indptr,
                local._state.row_requests,
            )
        )
        if local._packed_kv_addresses is not None:
            bounds += (_words(local._packed_kv_addresses),)
        if self._validation_ctas:
            bounds += (
                _words(self._batch_flags),
                _words(self._repair_error),
            )
        if first not in self._gathers:
            fields = []
            for (_, dst, kv), words in zip(pairs, row_words, strict=True):
                width = 4 if words % 4 == 0 else 1
                fields.append((kv, words, width, dst.shape[0] * words))
            self._gathers[first] = _bind_metadata_module_lifetime(
                _compile_for_device(
                    state.device,
                    PackedRequestGather(
                        local._capacity.max_chunk_size,
                        fields,
                        self.top_k if self._publish_bounds else 0,
                        self._validation_ctas,
                        direct_sparse_kv=local._packed_kv_addresses is not None,
                    ),
                    bounds,
                    sources,
                    targets,
                    0,
                    _current_stream(state.device),
                )
            )
        return bounds, sources, targets

    def _move(self, src, dst, prefix, request, *, padding=None, last=False):
        words = _row_words(src, dst)
        width = (
            4 if words % 4 == 0 and (src.data_ptr() | dst.data_ptr()) % 16 == 0 else 1
        )
        scatter = padding is not None
        self._copies[width](
            _words(src),
            _words(dst),
            _words(prefix),
            request,
            words,
            int(scatter),
            dst.shape[0] if scatter and last else 0,
            padding if scatter else 0,
            _current_stream(self._state.device),
        )

    def _run_worker(self, worker, routes, candidate_words, kv_fused, stream, slots):
        local = self._locals[worker]
        qp = self._state.safe_qo_indptr
        for r in range(worker, slots, len(self._locals)):
            first = r == 0
            direct = first and self._direct_first
            local_key, engine, (bounds, sources, targets) = routes[first]
            if candidate_words is not None:
                sources = (*sources[:-1], candidate_words)
            self._gathers[first](bounds, sources, targets, r, stream)
            if not self._publish_bounds:
                local._prepare_layer_inputs(kv_fused, local_key)
            engine.run()
            last = r + 1 == slots
            if not direct or (last and slots < self._capacity.max_batch_size):
                src = self._selected if direct else local._selected
                self._move(src, self._selected, qp, r, padding=-1, last=last)
            if self._publish_candidate_blocks:
                self._move(
                    engine.candidate_blocks,
                    self._published,
                    qp,
                    r,
                    padding=2147483647,
                    last=last,
                )
                self._move(
                    engine.candidate_valid_lens,
                    self._published_lens,
                    qp,
                    r,
                    padding=0,
                    last=last,
                )

    def _run_layer(
        self,
        q,
        weights,
        kv_fused,
        copies,
        key,
        *,
        k_scale,
        out=None,
        candidate_blocks=None,
    ):
        selected = self._check_output(q, weights, kv_fused, out)
        with torch.cuda.device(self._state.device):
            if key not in self._pool_bindings:
                self.prepare_pool(kv_fused, k_scale=k_scale)
            state = self._state
            self._state.stage_payload(q, weights, copies)
            _, bindings, validation_args = self._pool_bindings[key]
            candidate_words = (
                _words(candidate_blocks) if candidate_blocks is not None else None
            )
            stream = _current_stream(state.device)
            if validation_args:
                self._validate(validation_args, stream)
            slots = self._capacity.max_batch_size
            # A captured plan can change B without writing the host shape cache.
            if (
                state._skip_repeated_step_shape
                and state._written_step_shape is not None
                and not torch.cuda.is_current_stream_capturing()
            ):
                slots = max(1, state._written_step_shape[1])
            others = self._worker_streams[: slots - 1]
            if others:
                caller = torch.cuda.current_stream(state.device)
                for other in others:
                    other.wait_stream(caller)
                try:
                    for i, other in enumerate((caller, *others)):
                        with torch.cuda.stream(other):
                            self._run_worker(
                                i,
                                bindings[i],
                                candidate_words,
                                kv_fused,
                                _current_stream(state.device),
                                slots,
                            )
                finally:
                    for other in others:
                        caller.wait_stream(other)
            else:
                self._run_worker(
                    0, bindings[0], candidate_words, kv_fused, stream, slots
                )
            if out is not None and out.data_ptr() != selected.data_ptr():
                out.copy_(selected)
        return selected if out is None else out

    @property
    def candidate_blocks(self):
        if (
            not self._publish_candidate_blocks
            or self._engine is None
            or not self._step_prepared
        ):
            raise RuntimeError("plan and prepare a candidate publisher pool first")
        return self._published[: self._supplied_rows]

    @property
    def candidate_valid_lens(self):
        if (
            not self._publish_candidate_blocks
            or self._engine is None
            or not self._step_prepared
        ):
            raise RuntimeError("plan and prepare a candidate publisher pool first")
        return self._published_lens[: self._supplied_rows]
