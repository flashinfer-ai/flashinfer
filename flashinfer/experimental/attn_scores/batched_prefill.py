# Copyright (c) 2026 by FlashInfer team.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Single-stream prefill plans for packed request windows and candidate blocks."""

import torch
from cutlass.cute.runtime import from_dlpack

from ._topk_capacity import _BoundPlanTensors, _bind_metadata_module_lifetime
from ._topk_runtime import _compile_for_device, _current_stream
from .kernels.packed_request import (
    AlignBlockKeys,
    ConsumerPoolLayout,
    LocalTokenIndices,
    PackedScoreWindows,
)
from .selective_prefill import _CapacitySelectiveTopKPlan


class _PackedPlan(_CapacitySelectiveTopKPlan):
    _supports_packed = True

    def __init__(self, **options):
        super().__init__(**options)
        self._rows_bindable = False
        self._align_blocks = self._publish_candidate_blocks or self._sparse_candidates
        self._aligned_keys = self._aligned_scales = self._align_kernel = None
        self._align_args = {}
        self._layout_kernel = None

    def _scoring_pool(self, keys, scale):
        if self._align_blocks:
            return self._aligned_keys, self._aligned_scales
        return keys, scale

    def _discard_pool_metadata(self, key):
        super()._discard_pool_metadata(key)
        self._align_args.pop(key, None)
        if not self._engines:
            self._aligned_keys = self._aligned_scales = None

    def clear_pools(self):
        super().clear_pools()
        self._align_args.clear()
        self._aligned_keys = self._aligned_scales = None
        self._cache_protected_ranges()

    def _prepare_alignment(self, keys):
        state = self._state
        stream = _current_stream(state.device)
        if not self._align_blocks:
            return
        if self._qkv_dtype != "mxfp4":
            raise ValueError("candidate block alignment requires MXFP4 keys")
        # The key-capacity guard empties steps whose live keys exceed K's rows.
        padded = (keys.shape[0] + 7 * self._capacity.max_batch_size + 255) // 256 * 256
        if padded >= 2**31:
            raise ValueError("aligned candidate-block pool exceeds int32 indexing")
        if self._aligned_keys is None or self._aligned_keys.shape[0] < padded:
            # Bindings prepared earlier keep the smaller pool their engines use.
            self._aligned_keys, self._aligned_scales = (
                keys.new_zeros((padded, 64)),
                self._scales.new_zeros((padded, 4)),
            )
        # The kernels address K and scales through their base pointers, so the
        # pool-sized layouts stay dynamic and one compile serves every K binding.
        pool = (
            keys.view(torch.int32),
            self._scales.view(torch.int32).flatten(),
            self._aligned_keys.view(torch.int32),
            self._aligned_scales.view(torch.int32).flatten(),
        )
        args = (
            from_dlpack(state.physical_kv_indptr),
            *(from_dlpack(t).mark_layout_dynamic() for t in pool),
            from_dlpack(
                self._packed_kv_addresses if self._candidate_capacity else self._starts
            ),
        )
        layout_args = None
        if self._candidate_capacity:
            layout_args = (
                *args[:3],
                from_dlpack(self._key_offsets),
                args[-1],
                from_dlpack(state.active_shape),
            )
            if self._layout_kernel is None:
                self._layout_kernel = _bind_metadata_module_lifetime(
                    _compile_for_device(
                        state.device, ConsumerPoolLayout(), layout_args, stream
                    )
                )
        self._align_args[self._pool_key(keys)] = (
            args,
            layout_args,
            (self._aligned_keys, self._aligned_scales),
        )
        if self._align_kernel is None:
            self._align_kernel = _bind_metadata_module_lifetime(
                _compile_for_device(
                    state.device,
                    # The request context bounds each request's keys for any bound K.
                    AlignBlockKeys(
                        self._capacity.max_context_length,
                        bool(self._candidate_capacity),
                    ),
                    args,
                    stream,
                )
            )

    def _align_pool(self, key):
        if self._align_blocks:
            args, layout_args, _ = self._align_args[key]
            stream = _current_stream(self._state.device)
            if layout_args is not None:
                self._layout_kernel(layout_args, stream)
            self._align_kernel(args, stream)


class _PackedCandidatePlan(_PackedPlan):
    """Schedule candidate scoring over all packed query rows on the caller stream."""

    def __init__(self, **options):
        super().__init__(**options)
        self._key_offsets = torch.empty_like(self._state.physical_kv_indptr)
        self._packed_kv_addresses = torch.zeros(
            2, device=self._state.device, dtype=torch.int64
        )
        self._request_kv = (
            self._state.row_requests,
            self._state.physical_kv_indptr,
            self._key_offsets,
        )
        self._cache_protected_ranges()

    def _prepare_metadata(self, keys):
        self._prepare_alignment(keys)
        super()._prepare_metadata(keys)

    def _prepare_layer_inputs(self, keys, key=None, *, warmup=False):
        self._align_pool(self._pool_key(keys) if key is None else key)
        super()._prepare_layer_inputs(keys, key, warmup=warmup)


class _PackedWindowPlan(_PackedPlan):
    """Share the Q grid across request-local windows in the packed K pool."""

    _packed_windows = True

    def __init__(self, **options):
        super().__init__(**options)
        self._check_ctas = (
            32 if self._qwen or (self._fast and not self._uniform_query_weight) else 0
        )
        self._window_flags = torch.empty(
            (max(1, self._check_ctas * self._capacity.max_batch_size),),
            device=self._state.device,
            dtype=torch.int32,
        )
        self._window_kernel = self._window_validate = None
        self._cache_protected_ranges()

    def _prepare_metadata(self, keys):
        from .kernels.selective_prefill_metadata import PackedPrefillValidation

        state = self._state
        stream = _current_stream(state.device)
        self._prepare_alignment(keys)
        if self._complete_candidates:
            super()._prepare_metadata(keys)
        elif self._window_kernel is None:
            self._window_args = tuple(
                from_dlpack(t)
                for t in (
                    state.row_requests,
                    state.physical_kv_indptr,
                    state.row_ends,
                    state.active_shape,
                    self._starts,
                    self._ends,
                    self._score_ends,
                    self._window_flags,
                    self._repair_error,
                )
            )
            self._window_kernel = _bind_metadata_module_lifetime(
                _compile_for_device(
                    state.device,
                    PackedScoreWindows(
                        self._check_ctas, self.top_k, self._publish_candidate_blocks
                    ),
                    self._window_args,
                    stream,
                )
            )
            self._window_args = _BoundPlanTensors(self._window_args)
        if not hasattr(self, "_local_indices"):
            self._local_args = tuple(
                from_dlpack(t) for t in (self._selected, self._starts, self._ends)
            )
            self._local_indices = _bind_metadata_module_lifetime(
                _compile_for_device(
                    state.device,
                    LocalTokenIndices(),
                    *self._local_args,
                    stream,
                )
            )
        if self._check_ctas:
            scales = (
                self._scales.view(torch.int32)
                if self._qkv_dtype != "fp8"
                else self._scales
            )
            args = tuple(
                from_dlpack(t)
                for t in (
                    self._starts
                    if self._uniform_query_weight
                    else state.weights.flatten(),
                    scales.flatten(),
                    self._q_scale.flatten()
                    if self._q_scale is not None
                    else self._starts,
                    state.safe_qo_indptr,
                    state.physical_kv_indptr,
                    self._window_flags,
                )
            )
            self._metadata_args[self._pool_key(keys)] = args
            if self._window_validate is None:
                check = PackedPrefillValidation(
                    self._capacity.num_heads,
                    self._qwen,
                    self._fast,
                    self._qkv_dtype != "fp8",
                    self._check_ctas,
                    pdl=False,
                    uniform_weights=self._uniform_query_weight,
                )
                self._window_validate = _bind_metadata_module_lifetime(
                    _compile_for_device(state.device, check, args, stream)
                )

    def _refresh_schedules(self):
        if self._window_kernel is not None and not self._check_ctas:
            self._window_kernel(self._window_args, _current_stream(self._state.device))

    def _prepare_layer_inputs(self, keys, key=None, *, warmup=False):
        key = self._pool_key(keys) if key is None else key
        if self._complete_candidates:
            return super()._prepare_layer_inputs(keys, key, warmup=warmup)
        self._engine = self._engines[key]
        stream = _current_stream(self._state.device)
        if self._check_ctas:
            self._window_validate(self._metadata_args[key], stream)
            self._window_kernel(self._window_args, stream)
        elif warmup:
            self._refresh_schedules()
        self._align_pool(key)

    def _localize_indices(self):
        self._local_indices(*self._local_args, _current_stream(self._state.device))
