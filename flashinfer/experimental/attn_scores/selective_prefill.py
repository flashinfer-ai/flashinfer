# Copyright (c) 2026 by FlashInfer team.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
"""Capacity-planned continuous K adapter for the selective kernels."""

from contextlib import nullcontext
from functools import partial
import warnings

import torch

from ...utils import get_compute_capability
from ._selective_math_policy import (
    acc_math_mode_resolved,
    resolve_acc_math_mode,
    resolve_prefill_backend,
    validate_acc_dtype,
)
from .indexer_config import (
    resolve_model_config,
    resolve_uniform_query_weight,
    validate_uniform_query_weight,
)
from .kernels.continuous_topk_metadata import SelectiveContinuousCapacityRefreshKernel

from ._topk_capacity import (
    _CapacityStepInputs,
    _TopKCapacity,
    _bind_metadata_module_lifetime,
    _drain_deferred_metadata_modules,
)


# NOTE: Do NOT add global constants here.


def prefill_row_alignment(num_heads):
    """Row multiple that ``max_chunk_size`` must satisfy for this head count."""
    return max(8 if num_heads == 32 else 1, 256 // num_heads)


def _compile_runtime_metadata(kernel, operands, device):
    import cutlass.cute as cute

    from flashinfer.experimental.attn_scores.prims_ts.attn_score_compile_cache import (
        TensorSignature,
        compile_decode_stage,
        signature_arguments,
    )
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_config import (
        attn_score_arch,
    )

    def bind(operand):
        if isinstance(operand, tuple):
            return tuple(bind(value) for value in operand)
        if isinstance(operand, torch.Tensor):
            return TensorSignature.bind(operand, axes=(0,), alignment=4)
        return operand

    signature = bind(operands)
    with torch.cuda.device(device):
        arch = attn_score_arch(torch.cuda.get_device_capability(device))
        options = f"--enable-tvm-ffi --gpu-arch {arch.name}"

        def compile_kernel():
            stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            return cute.compile(
                kernel, *signature_arguments(signature), stream, options=options
            )

        return compile_decode_stage(
            kernel, signature, options, arch.name, compile_kernel
        )


class _SelectiveStepInputs(_CapacityStepInputs):
    """Stage MXFP4 scales with the same cross-alias checks as Q and weights.

    The runtime refresh takes the prefix extent as an argument, so it reads
    the caller's prefixes of any extent in place.
    """

    def __init__(self, *args, runtime_refresh=False, **kwargs):
        super().__init__(*args, **kwargs)
        self._runtime_refresh = runtime_refresh and self._num_keys is None

    def reads_prefixes_in_place(self, qo_indptr):
        return self._runtime_refresh or super().reads_prefixes_in_place(qo_indptr)

    def _compile_refresh(self):
        if not self._runtime_refresh:
            return super()._compile_refresh()

        operands = (
            self.qo_indptr,
            self.kv_indptr,
            self.step_shape,
            self.safe_qo_indptr,
            self.physical_kv_indptr,
            self.active_shape,
            self.row_ends,
            self.row_requests,
            self.error,
            self.repair_error,
            *self.score_windows,
        )
        # _TopKCapacity validates the compression ratio as 1, 2 or 4.
        limits = (
            self.capacity.max_context_length,
            self.capacity.compression_ratio.bit_length() - 1,
        )
        self._runtime_operands = operands, limits
        kernel = SelectiveContinuousCapacityRefreshKernel(1, 1, 1, 1)
        kernel.score_top_k = self._refresh_kernel.score_top_k
        return _compile_runtime_metadata(
            kernel.runtime, (operands, 0, limits), self.device
        )

    def _launch_refresh(self):
        if not self._runtime_refresh:
            return super()._launch_refresh()
        operands, limits = self._runtime_operands
        self._compiled((*self.step_prefixes, *operands[2:]), self._next_n, limits)

    def input_buffers(self):
        result = super().input_buffers()
        if getattr(self, "q_scale", None) is not None:
            result["q_scale"] = self.q_scale
        if getattr(self, "candidate_blocks", None) is not None:
            result["candidate_blocks"] = self.candidate_blocks
        return result

    def stage_payload(self, q, weights, copies=None):
        if copies is None:
            copies = self._payload_copies(q, weights)
        if self.q_scale is not None and self.q_scale_input is not self.q_scale:
            copies += ((self.q_scale[: q.shape[0]], self.q_scale_input),)
        if copies:
            self._copy_inputs(copies)


def _complete_candidate_domain(options):
    capacity = options.get("candidate_capacity")
    if (
        capacity != 2048
        or options.get("deterministic")
        or options.get("sort")
        or (
            options.get("backend") == "primsts"
            and options.get("acc_dtype") == torch.float16
        )
    ):
        return False
    context = options["max_context_length"]
    chunk = options["max_chunk_size"]
    if type(context) is not int or type(chunk) is not int:
        return False
    keys = options.get("num_keys")
    if keys is not None and (type(keys) is not int or keys <= 0):
        return False
    limit = min(context, keys) if keys is not None else context
    if limit <= 0 or chunk <= 0 or context <= 0:
        return False
    device = torch.device(options["device"])
    # With at most 2048 eight-key blocks, every legal table spans the prefix.
    # K is bound per layer, so the request context bounds each prefix.
    return (
        limit <= 8 * capacity
        and device.type == "cuda"
        and get_compute_capability(device) == (10, 0)
        and chunk >= 4 * torch.cuda.get_device_properties(device).multi_processor_count
    )


def _rebase_output(arg, out, bounds):
    """Replace operands that alias the shared output with the caller's ``out``.

    Module level, so the recursion holds no closure cycle that would keep
    ``out`` alive until a cyclic collection.
    """
    if isinstance(arg, tuple):
        return tuple(_rebase_output(item, out, bounds) for item in arg)
    low, high = bounds
    if not isinstance(arg, torch.Tensor) or not low <= arg.data_ptr() < high:
        return arg
    if arg.data_ptr() != low or (arg.dtype, arg.shape, arg.stride()) != (
        out.dtype,
        out.shape,
        out.stride(),
    ):
        raise LookupError
    return out


class _CapacitySelectiveTopKPlan:
    """Reuse step validation and staging while owning an independent selective chain.

    Each layer binds caller-owned K and scales directly. Aligned row storage
    avoids constructor-created padded copies, so live payload updates reach
    all four scoring stages on graph replay.
    """

    _supports_packed = False
    _packed_kv_addresses = None
    _request_kv = None
    _packed_windows = False
    _max_pooled_keys = 1024 * 1024

    def __init__(
        self,
        *,
        max_context_length,
        max_chunk_size,
        max_batch_size,
        device=None,
        num_keys=None,
        num_heads=8,
        head_dim=128,
        top_k=512,
        compression_ratio=1,
        math_mode=None,
        acc_dtype=torch.float32,
        uniform_query_weight=None,
        qkv_dtype="fp8",
        logits_dtype=torch.float32,
        weights_dtype=torch.float32,
        model_config=None,
        publish_candidate_blocks=False,
        candidate_capacity=0,
        _candidate_chunk_size=None,
        _complete_candidates=False,
        deterministic=False,
        sort=False,
        backend="cutedsl",
        max_partitions=None,
        spec=None,
        return_topk_scores=False,
    ):
        if type(sort) is not bool:
            raise TypeError("sort must be bool")
        if type(deterministic) is not bool:
            raise TypeError("deterministic must be bool")
        if type(return_topk_scores) is not bool:
            raise TypeError("return_topk_scores must be bool")
        self._deterministic = deterministic
        self._sort = sort
        if type(publish_candidate_blocks) is not bool:
            raise TypeError("publish_candidate_blocks must be bool")
        self._sampler_tactic = None
        if backend == "primsts":
            from flashinfer.experimental.attn_scores.prims_ts.attn_score_tactics import (
                active_sampler_tactic,
                active_tactic,
            )

            if max_partitions is None:
                tactic = active_tactic()
                if tactic is not None:
                    max_partitions = tactic._max_partitions
            self._sampler_tactic = active_sampler_tactic()
        self._max_partitions = max_partitions
        if max_partitions is not None:
            from flashinfer.experimental.attn_scores.prims_ts.attn_score_tactics import (
                validate_max_partitions,
            )

            self._max_partitions = validate_max_partitions(max_partitions)
        if backend not in ("cutedsl", "primsts"):
            raise ValueError("unsupported selective prefill backend")
        if qkv_dtype not in ("fp8", "mxfp4", "mxfp8"):
            raise ValueError("qkv_dtype must be 'fp8', 'mxfp4' or 'mxfp8'")
        if logits_dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise ValueError("logits_dtype must be float16, bfloat16 or float32")
        if not acc_math_mode_resolved(
            acc_dtype, math_mode, weights_dtype, backend=backend
        ):
            math_mode = resolve_acc_math_mode(
                acc_dtype,
                math_mode,
                weights_dtype,
                default="relu_strict",
                backend=backend,
            )
        if acc_dtype != torch.float16 and weights_dtype not in (
            torch.float32,
            torch.bfloat16,
        ):
            raise ValueError("weights_dtype must be float32 or bfloat16")
        if top_k not in (512, 1024, 2048):
            raise ValueError("selective prefill supports top_k=512/1024/2048")
        if backend == "primsts" and acc_dtype == torch.float16:
            if publish_candidate_blocks:
                raise ValueError(
                    "backend='primsts' with acc_dtype=torch.float16 does not support "
                    "publish_candidate_blocks: PrimsTS has no candidate-block publication kernel"
                )
            if candidate_capacity:
                raise ValueError(
                    "backend='primsts' with acc_dtype=torch.float16 does not support "
                    "candidate_capacity: PrimsTS has no sparse candidate-block consumption kernel"
                )
        backend = resolve_prefill_backend(
            backend,
            num_heads=num_heads,
            head_dim=head_dim,
            qkv_dtype=qkv_dtype,
            weights_dtype=weights_dtype,
            logits_dtype=logits_dtype,
            math_mode=math_mode,
            acc_dtype=acc_dtype,
            fp16_filter=True,
        )
        if backend == "primsts" and (
            (self._supports_packed and not self._packed_windows)
            or (acc_dtype != torch.float32 and math_mode != "native_fp16")
        ):
            # PrimsTS serves token TopK over one request or packed request windows.
            backend = resolve_prefill_backend(
                "cutedsl",
                num_heads=num_heads,
                head_dim=head_dim,
                qkv_dtype=qkv_dtype,
                weights_dtype=weights_dtype,
                logits_dtype=logits_dtype,
                math_mode=math_mode,
                acc_dtype=acc_dtype,
            )
        if spec is not None and backend != "primsts":
            raise ValueError("spec requires PrimsTS FP8 scoring on this path")
        self._spec = spec
        if max_partitions is not None and backend != "primsts":
            raise ValueError("max_partitions requires backend='primsts'")
        model_config = resolve_model_config(
            num_heads, head_dim, top_k, compression_ratio, model_config
        )
        uniform_query_weight = resolve_uniform_query_weight(
            uniform_query_weight,
            backend=backend,
            model_config=model_config,
        )
        if uniform_query_weight and (publish_candidate_blocks or candidate_capacity):
            raise ValueError(
                "uniform_query_weight requires contiguous PrimsTS FP8 token selection"
            )
        self._uniform_query_weight = uniform_query_weight
        row_alignment = prefill_row_alignment(num_heads)
        if (
            type(max_chunk_size) is not int
            or max_chunk_size < row_alignment
            or max_chunk_size % row_alignment
        ):
            raise ValueError(
                f"max_chunk_size must be a positive multiple of {row_alignment}"
            )
        capacity = _TopKCapacity(
            num_heads,
            head_dim,
            compression_ratio,
            max_context_length,
            max_chunk_size,
            max_batch_size,
        )
        if max_batch_size > 1 and not self._supports_packed:
            raise ValueError("multiple requests require a packed prefill plan")
        if publish_candidate_blocks and max_batch_size == 1 and max_chunk_size > 65528:
            raise ValueError("candidate publication supports at most 65528 query rows")
        if type(candidate_capacity) is not int:
            raise TypeError("candidate_capacity must be an int")
        if candidate_capacity not in (0, 2048):
            raise ValueError("candidate_capacity must be 0 or 2048")
        self._candidate_capacity = candidate_capacity
        # Consumer pools include both history and the current query chunk.
        self._candidate_chunk_size = (
            max_chunk_size if _candidate_chunk_size is None else _candidate_chunk_size
        )
        key_limit = self._max_pooled_keys + (
            self._candidate_chunk_size if candidate_capacity else 0
        )
        physical = capacity.max_context_length // compression_ratio
        if backend == "primsts":
            from flashinfer.experimental.attn_scores.prims_ts.attn_score_config import (
                AttnScoreBindingEnvelope,
            )

            AttnScoreBindingEnvelope.validate_context(physical)
            if max_chunk_size > AttnScoreBindingEnvelope.prefill_query_rows:
                raise ValueError(
                    f"PrimsTS prefill shortlist supports at most {AttnScoreBindingEnvelope.prefill_query_rows} query rows"
                )
        if physical > key_limit:
            raise ValueError(
                f"selective prefill supports at most {key_limit} keys after pooling"
            )
        self._qkv_dtype = qkv_dtype
        self._backend = backend
        self._logits_dtype = logits_dtype
        self._model_config = model_config
        self._top_k = top_k
        if (
            publish_candidate_blocks or candidate_capacity
        ) and math_mode == "relu_fast":
            raise ValueError(
                "candidate publication and consumption require relu_strict, native_bf16 or native_fp16"
            )
        self._math_mode = math_mode
        self._acc_dtype = validate_acc_dtype(
            acc_dtype,
            self._math_mode,
            qkv_dtype=qkv_dtype,
            num_heads=num_heads,
            logits_dtype=logits_dtype,
            weights_dtype=weights_dtype,
            top_k=top_k,
            backend=backend,
        )
        if publish_candidate_blocks and not (
            model_config == "DS-V4.1-Flash"
            and compression_ratio == 1
            and qkv_dtype == "mxfp4"
        ):
            raise ValueError(
                "candidate publication requires DS-V4.1-Flash, ratio 1, MXFP4"
            )
        if candidate_capacity and not (
            model_config == "DS-V4.1-Flash"
            and compression_ratio == 1
            and qkv_dtype == "mxfp4"
            and not publish_candidate_blocks
        ):
            raise ValueError(
                "candidate consumption requires DS-V4.1-Flash MXFP4, ratio 1, without publication"
            )
        self._publish_candidate_blocks = publish_candidate_blocks
        from ._topk_runtime import _validate_topk_device

        self._pool_limit = min(2**31 - 1, key_limit * max_batch_size)
        if num_keys is not None:
            if type(num_keys) is not int or not 0 < num_keys <= self._pool_limit:
                raise ValueError(f"{backend} num_keys must be in 1..{self._pool_limit}")
            if qkv_dtype in ("mxfp4", "mxfp8") and num_keys % 256:
                raise ValueError(
                    "Block-scaled K storage must have a multiple of 256 rows; plan describes the live extent"
                )
        self._num_keys = num_keys
        # A layer with a shorter pool needs a guard when no fixed extent was supplied.
        self._capacity_keys = (
            physical * max_batch_size if num_keys is None else num_keys
        )
        capability = _validate_topk_device(
            torch.device(device), allow_sm107=backend == "primsts"
        )
        if backend == "primsts":
            from flashinfer.experimental.attn_scores.prims_ts.attn_score_config import (
                warn_untuned_attn_score,
            )

            warn_untuned_attn_score(capability)
        self._complete_candidates = _complete_candidates
        self._sparse_candidates = bool(
            candidate_capacity and not self._complete_candidates
        )
        self._capacity = capacity
        self._pool_bindings = {}
        self._engine = None
        # Rows K1-K3 are launched for in this step, and whether the engines of this wrapper follow the step
        # (see _bind_supplied_rows).
        self._step_rows = max_chunk_size
        self._rows_bindable = None
        self._step_prepared = False
        self._state = _SelectiveStepInputs(
            capacity,
            device=device,
            qkv_dtype=qkv_dtype,
            weights_dtype=weights_dtype,
            refresh_type=SelectiveContinuousCapacityRefreshKernel,
            num_keys=num_keys,
            max_query_rows=min(max_chunk_size, 65528)
            if publish_candidate_blocks
            else max_chunk_size,
            runtime_refresh=backend == "primsts",
            uniform_weights=uniform_query_weight,
        )
        self._engines = {}
        self._templates = {}
        self._warned_template_growth = False
        self._scale_owners = {}
        self._k_scale = None
        self._state.q.zero_()
        if not uniform_query_weight:
            self._state.weights.fill_(128**-0.5)
        self._q_scale = (
            torch.full(
                (max_chunk_size, num_heads),
                0x7F7F7F7F,
                device=device,
                dtype=torch.int32,
            )
            if qkv_dtype in ("mxfp4", "mxfp8")
            else None
        )
        self._state.q_scale = self._q_scale
        self._state.q_scale_input = self._q_scale
        self._selected = torch.full(
            (max_chunk_size, top_k), -1, device=device, dtype=torch.int32
        )
        self._scores = (
            torch.empty_like(self._selected, dtype=logits_dtype)
            if return_topk_scores
            else None
        )
        if return_topk_scores and sort and not deterministic:
            # Sorting may permute a recovery row before its final scores are filled.
            self._scores.fill_(-torch.inf)
        self._score_ready = (
            torch.zeros(max_chunk_size, dtype=torch.int32, device=device)
            if return_topk_scores
            else None
        )
        self._score_bindings = {}
        self._repair_error = self._state.repair_error
        self._starts = torch.zeros(max_chunk_size, device=device, dtype=torch.int32)
        self._ends = torch.zeros_like(self._starts)
        self._score_ends = torch.zeros_like(self._starts)
        if candidate_capacity:
            self._candidate_input = torch.full(
                (max_chunk_size, candidate_capacity),
                2147483647,
                device=device,
                dtype=torch.int32,
            )
            self._state.candidate_blocks = self._candidate_input
        if self._sparse_candidates:
            self._candidate_ends = torch.zeros_like(self._starts)
            self._candidate_lens = torch.zeros_like(self._starts)
            self._candidate_starts = torch.zeros_like(self._starts)
        self._keys = None
        self._scales = None
        qwen = model_config == "Qwen3.8-Flash-Next"
        self._qwen = qwen and (backend != "primsts" or self._acc_dtype == torch.float16)
        self._fast = math_mode == "relu_fast"
        # Publish layer-independent score windows once during plan refresh.
        # A layer bound to a shorter K pool still runs the capacity guard.
        self._step_only_bounds = not (
            self._supports_packed or candidate_capacity or self._fast or qwen
        )
        if self._step_only_bounds:
            self._state.bind_score_windows(
                top_k, self._starts, self._ends, self._score_ends
            )
        self._metadata_flags = torch.empty(256, device=device, dtype=torch.int32)
        self._metadata_compiled = None
        self._metadata_args = {}
        self._guard_compiled = None
        self._guard_args = {}
        self._cache_protected_ranges()

    def _refresh_schedules(self):
        pass

    def input_buffers(self):
        return self._state.input_buffers()

    def _cache_protected_ranges(self):
        from ._topk_runtime import _merge_byte_ranges

        # The metadata and bounds buffers also belong to the plan.
        owners = list(self.__dict__.values())
        owners.extend(v for k, v in vars(self._state).items() if k != "q_scale_input")
        if self._engine is not None:
            owners.extend(self._engine.__dict__.values())
            if isinstance(getattr(self._engine, "workspace", None), dict):
                owners.extend(self._engine.workspace.values())
        for template, _, _ in self._templates.values():
            if isinstance(getattr(template, "workspace", None), dict):
                owners.extend(template.workspace.values())
        owners.extend(binding[0] for binding in self._pool_bindings.values())
        owners.extend(self._scale_owners.values())
        self._protected_ranges = _merge_byte_ranges(owners)

    def _overlaps_plan(self, bounds):
        from ._topk_runtime import _overlaps_ranges

        return _overlaps_ranges(bounds, self._protected_ranges)

    @staticmethod
    def _layout(tensor):
        return (
            tuple(tensor.shape),
            tuple(tensor.stride()),
            tensor.dtype,
            tensor.device,
        )

    def _pool_key(self, keys, scale=None):
        if scale is None:
            scale = self._k_scale
        fp4 = self._qkv_dtype == "mxfp4"
        mxfp8 = self._qkv_dtype == "mxfp8"
        width = self._capacity.head_dim // (2 if fp4 else 1)
        if (
            not isinstance(keys, torch.Tensor)
            or keys.ndim != 2
            or keys.shape[1] != width
            or keys.dtype != (torch.uint8 if fp4 else torch.float8_e4m3fn)
            or keys.device != self._state.device
            or not keys.is_contiguous()
            or keys.data_ptr() % 16
        ):
            message = (
                "MXFP8 K requires aligned contiguous E4M3FN CUDA [N,128]"
                if mxfp8
                else "K must be aligned contiguous CUDA storage [N, D] (D/2 for MXFP4)"
            )
            raise ValueError(message)
        rows = keys.shape[0]
        if self._num_keys is not None and rows != self._num_keys:
            raise ValueError(f"K must have exactly num_keys={self._num_keys} rows")
        if not 0 < rows <= self._pool_limit:
            raise ValueError(f"K rows must be in 1..{self._pool_limit}")
        if (fp4 or mxfp8) and rows % 256:
            raise ValueError(
                "Block-scaled K storage must have a multiple of 256 rows; plan describes the live extent"
            )
        block_scaled = fp4 or mxfp8
        if (
            not isinstance(scale, torch.Tensor)
            or scale.device != keys.device
            or not scale.is_contiguous()
            or scale.data_ptr() % 16
            or scale.shape != ((rows, 4) if block_scaled else (rows,))
            or scale.dtype != (torch.uint8 if block_scaled else torch.float32)
        ):
            message = (
                "MXFP8 k_scale requires aligned contiguous UE8M0 uint8[N,4]"
                if mxfp8
                else "k_scale must be contiguous FP32[N] or MXFP4 UE8M0 uint8[N,4]"
            )
            raise ValueError(message)
        return (
            keys.data_ptr(),
            scale.data_ptr(),
            self._layout(keys),
            self._layout(scale),
        )

    def _scoring_pool(self, keys, scale):
        return keys, scale

    def _discard_pool_metadata(self, key):
        self._metadata_args.pop(key, None)
        self._guard_args.pop(key, None)
        self._score_bindings.pop(key, None)

    def _capacity_guard_tensors(self):
        """Published step and window tensors the capacity guard can invalidate."""
        state = self._state
        step = (
            state.safe_qo_indptr,
            state.physical_kv_indptr,
            state.active_shape,
            state.row_ends,
            state.row_requests,
            state.error,
        )
        return step, (self._starts, self._ends, self._score_ends)

    def _prepare_key_capacity_guard(self, keys, key):
        """Empty the step on a layer whose K is shorter than its live keys.

        Plan refresh bounds the live keys by the capacity-sized pool. Per-layer
        metadata checks a shorter K before its first read, except in step-only
        bounds, complete candidates and packed plans, which run this guard.
        """
        if keys.shape[0] >= self._capacity_keys or not (
            self._supports_packed or self._step_only_bounds or self._complete_candidates
        ):
            return
        import cutlass
        from cutlass.cute.runtime import from_dlpack
        from .kernels.continuous_topk_metadata import KeyCapacityGuard
        from ._topk_runtime import _compile_for_device, _current_stream

        state = self._state
        step, windows = self._capacity_guard_tensors()

        def bind(tensors):
            return tuple(from_dlpack(t, assumed_align=4) for t in tensors)

        args = (bind(step), bind(windows), cutlass.Int32(keys.shape[0]))
        if self._guard_compiled is None:
            self._guard_compiled = _bind_metadata_module_lifetime(
                _compile_for_device(
                    state.device,
                    KeyCapacityGuard(),
                    *args,
                    _current_stream(state.device),
                )
            )
        self._guard_args[key] = args

    def _guard_key_capacity(self, key):
        args = self._guard_args.get(key)
        if args is not None:
            from ._topk_runtime import _current_stream

            self._guard_compiled(*args, _current_stream(self._state.device))

    def prepare_pool(self, keys, *, k_scale):
        """Bind a K/scale pool as its first eager run would; bound pools are kept."""
        key = self._pool_key(keys, k_scale)
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("prepare_pool must run outside CUDA graph capture")
        if key in self._pool_bindings:
            return
        if not self._step_prepared or keys.shape[0] >= self._capacity_keys:
            return self._prepare_pool(keys, k_scale, key)

        # A short pool may empty the current step during warmup. Graph replay
        # can change device metadata without updating the last eager plan.
        step, windows = self._capacity_guard_tensors()
        saved = [(t, t.clone()) for t in (*step, *windows)]
        try:
            self._prepare_pool(keys, k_scale, key)
        finally:
            for tensor, original in saved:
                tensor.copy_(original)

    def _prepare_pool(self, keys, scale, key, *, uniform_weight=None):
        """Bind a K/scale pool at its first eager run; CUDA graphs belong to the caller.

        The first run of each K binding compiles and warms its engine, and a
        packed plan allocates its alignment pool; later runs reuse them.
        """
        if self._uniform_query_weight and uniform_weight is None:
            uniform_weight = 1.0
        _drain_deferred_metadata_modules()
        with torch.cuda.device(self._state.device):
            previous_k_scale = self._k_scale
            self._k_scale = scale
            try:
                # A replay may have published a different step than the last eager plan.
                if not self._state.is_prepared:
                    self._state.refresh()
            except BaseException:
                self._k_scale = previous_k_scale
                raise
            previous_engine = self._engine
            previous_keys, previous_scales = self._keys, self._scales
            # A failure before the layout lookup leaves no template to discard.
            layout = template = None
            self._keys, self._scales = keys, self._k_scale
            try:
                primsts_bounds = (
                    self._backend == "primsts" and not self._candidate_capacity
                )
                if not primsts_bounds:
                    self._prepare_metadata(keys)
                score_keys, score_scale = self._scoring_pool(keys, scale)
                # One template engine and scratch arena per scored K/scale layout;
                # bindings of the same layout rebind its stages.
                layout = (self._layout(score_keys), self._layout(score_scale))
                template = self._templates.get(layout)
                if template is None:
                    from .kernels.selective_topk.api import ThrowawayTopK

                    scope = nullcontext()
                    if self._backend == "primsts":
                        from flashinfer.experimental.attn_scores.prims_ts.attn_score_tactics import (
                            active_tactic,
                            use_tactic,
                        )

                        requested = active_tactic()
                        scope = use_tactic(
                            requested.kernel_override()
                            if requested is not None
                            else ...,
                            sampler=self._sampler_tactic,
                        )

                    with scope:
                        engine = ThrowawayTopK(
                            self._state.q,
                            score_keys,
                            uniform_weight
                            if self._uniform_query_weight
                            else self._state.weights,
                            self._candidate_starts
                            if self._sparse_candidates
                            else self._starts,
                            self._candidate_ends
                            if self._sparse_candidates
                            else self._ends,
                            k_scale=score_scale,
                            q_scale=self._q_scale,
                            top_k=self.top_k,
                            logits_dtype=self._logits_dtype,
                            deterministic=self._deterministic,
                            sort=self._sort,
                            model_config=self._model_config,
                            candidate_k_block_ids=self._candidate_input
                            if self._sparse_candidates
                            else None,
                            candidate_valid_lens=self._candidate_lens
                            if self._sparse_candidates
                            else None,
                            _candidate_error=self._repair_error
                            if self._sparse_candidates
                            else None,
                            compression_ratio=self._capacity.compression_ratio,
                            math_mode=self.math_mode,
                            acc_dtype=self._acc_dtype,
                            uniform_query_weight=self._uniform_query_weight,
                            out=self._selected,
                            # Publishers score short rows too, to select candidate blocks.
                            _token_score_buffers=(self._scores, self._score_ready)
                            if self._score_ready is not None
                            else None,
                            _score_ends=(
                                self._ends
                                if self._publish_candidate_blocks
                                else self._score_ends
                            ),
                            backend=self._backend,
                            max_partitions=self._max_partitions,
                            spec=self._spec,
                            _capacity_staged=True,
                            # Validate live rows/scales on replay; capacity padding is inactive.
                            _validate_numerics=False,
                            _kv_base_pointers=self._packed_kv_addresses,
                            _request_kv=self._request_kv,
                            _local_ends=self._state.row_ends
                            if self._packed_windows and self._publish_candidate_blocks
                            else None,
                            _filter_config=(
                                dict(
                                    publish_blocks=True,
                                    prepare_kv_scales=True,
                                    shared_kv_queries=False,
                                    packed_windows=self._packed_windows,
                                    window_capacity=self._capacity.max_context_length
                                    // self._capacity.compression_ratio,
                                )
                                if self._publish_candidate_blocks
                                else dict(
                                    candidate_chunk_size=self._candidate_chunk_size,
                                    # plan_ranges validates each start against its request prefix on replay.
                                    monotone_starts=True,
                                    packed_windows=self._packed_windows,
                                    window_capacity=self._capacity.max_context_length
                                    // self._capacity.compression_ratio,
                                )
                            ),
                        )
                    if self._sparse_candidates:
                        engine.prepare_live_bounds(
                            self._state.row_ends,
                            self._state.active_shape,
                            self._starts,
                            self._ends,
                            self._score_ends,
                            self._state.physical_kv_indptr,
                            self._state.error,
                            keys.shape[0],
                        )
                    # K3 owns score_ready when the engine emits scores.
                    # Other selectors may need a lookup before K4 reuses the arena.
                    if (
                        self._score_ready is not None
                        and not engine.emits_scores
                        and self._backend != "primsts"
                    ):
                        from .kernels.selective_topk.prefill.selected_scores import (
                            attach_candidate_scores,
                        )

                        attach_candidate_scores(
                            engine,
                            self._starts,
                            self._ends,
                            self._scores,
                            self._score_ready,
                        )
                    self._templates[layout] = (engine, score_keys, score_scale)
                    if (
                        self._num_keys is None
                        and not self._warned_template_growth
                        and len(self._templates) > 4
                    ):
                        self._warned_template_growth = True
                        warnings.warn(
                            f"FP8MQATopKWrapper with num_keys=None has cached "
                            f"{len(self._templates)} distinct K/scale layouts; "
                            "each distinct layout keeps its own template engine "
                            "and scratch workspace until clear_pools(). Pass "
                            "num_keys, reuse a fixed-capacity K buffer, or call "
                            "clear_pools() to bound memory.",
                            UserWarning,
                            stacklevel=3,
                        )
                    template = None
                else:
                    engine = self._bind_engine(
                        score_keys, score_scale, template=template
                    )
                    if self._uniform_query_weight:
                        self._rebind_engine_uniform_query_weight(
                            engine, key, uniform_weight
                        )
                self._engines[key] = self._engine = engine
                if primsts_bounds:
                    # The sampler and the publisher must agree on PDL before
                    # the first layer binds its validation and bounds kernels.
                    self._prepare_metadata(keys)
                self._prepare_key_capacity_guard(keys, key)
                self._guard_key_capacity(key)
                self._prepare_layer_inputs(keys, warmup=True)
                self._engine.run(_lookup_only=True)
                if self._scores is not None and not engine.scores_complete:
                    from .kernels.selective_topk.prefill.selected_scores import (
                        bind_scores,
                    )

                    launch, args = bind_scores(
                        self._state,
                        keys,
                        scale,
                        self._q_scale,
                        self._selected,
                        self._scores,
                        self._qkv_dtype,
                        self._math_mode,
                        self._score_ready,
                        engine.pdl,
                        uniform_weight=uniform_weight,
                        fp16_rescale=(
                            not engine._unit_scale
                            if getattr(engine, "fp16_acc", False)
                            and engine.resolved_backend == "primsts"
                            else None
                        ),
                    )
                    rows = self._step_rows
                    launch(*args, self._selected[:rows], self._scores[:rows])
                    self._score_bindings[key] = launch, args
            except BaseException:
                self._k_scale = previous_k_scale
                self._engine = previous_engine
                self._keys, self._scales = previous_keys, previous_scales
                if template is None and layout is not None:
                    self._templates.pop(layout, None)
                self._engines.pop(key, None)
                self._discard_pool_metadata(key)
                raise
            self._scale_owners[key] = self._k_scale
            self._pool_bindings[key] = (keys, ())
            self._cache_protected_ranges()

    def _bind_engine(self, keys, scales, *, template):
        """Rebind K/scale views while sharing the template's scratch workspace.

        ``template`` is the ``(engine, keys, scales)`` built for this layout.
        """
        import copy
        from dataclasses import replace
        from cutlass import testing

        from ._topk_runtime import _byte_range

        regions = [
            (*_byte_range(src), dst)
            for src, dst in (
                (template[1], keys),
                (template[2], scales),
            )
        ]

        def rebind(arg):
            if isinstance(arg, tuple):
                return tuple(rebind(item) for item in arg)
            if not isinstance(arg, torch.Tensor):
                return arg
            if not arg.numel():
                return arg
            begin, end = _byte_range(arg)
            for lo, hi, target in regions:
                if lo < end and begin < hi:
                    if not lo <= begin < end <= hi:
                        raise ValueError("stage argument spans multiple pool bindings")
                    offset, remainder = divmod(begin - lo, arg.element_size())
                    if remainder:
                        raise ValueError("misaligned stage argument in pool binding")
                    view = target.view(arg.dtype)
                    return view.as_strided(
                        arg.shape, arg.stride(), view.storage_offset() + offset
                    )
            return arg

        def bind_stage(stage):
            args = [rebind(arg) for arg in stage.arguments.args]
            kwargs = {key: rebind(arg) for key, arg in stage.arguments.kwargs.items()}
            return replace(stage, arguments=testing.JitArguments(*args, **kwargs))

        engine = copy.copy(template[0])
        engine.output = rebind(engine.output)
        # Rebind from the full-capacity stages even when the template uses fewer rows.
        capacity_stages = engine.__dict__.pop("_row_stages", {}).get(
            self._capacity.max_chunk_size, engine.stages
        )
        engine.__dict__.pop("_bound_rows", None)
        engine.stages = [(name, bind_stage(stage)) for name, stage in capacity_stages]
        if self._sparse_candidates:
            if engine.sample_bounds is not None:
                engine.sample_bounds = tuple(
                    bind_stage(stage) for stage in engine.sample_bounds
                )
            engine._candidate_inputs = dict(
                engine._candidate_inputs, k=keys, k_scale=scales
            )

        engine._candidate_chains = {}
        engine.__dict__.pop("_candidate_offer_selected", None)
        engine.__dict__.pop("_bind_candidate_rows", None)
        engine._candidate_rebind = bind_stage
        if hasattr(engine, "_capacity_profile"):
            engine._capacity_profile = partial(
                engine._capacity_profile, k=keys, k_scale=scales
            )
        return engine

    def clear_pools(self):
        """Synchronize and release pool bindings and their scratch workspace.

        Discard caller-owned graphs using these pools before this call and
        recapture them before reuse. Pool bindings retain their tensors until
        cleared or wrapper destruction.
        """
        _drain_deferred_metadata_modules()
        with torch.cuda.device(self._state.device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("clear_pools must run outside CUDA graph capture")
            torch.cuda.synchronize(self._state.device)
            self._pool_bindings.clear()
            self._scale_owners.clear()
            self._k_scale = None
            self._engines.clear()
            self._score_bindings.clear()
            self._metadata_args.clear()
            self._guard_args.clear()
            self._engine = None
            self._keys = self._scales = None
            self._templates.clear()
            self._warned_template_growth = False
            self._cache_protected_ranges()

    def _bind_supplied_rows(self, engine):
        """Bind K1–K3 to the supplied output prefix. K4 reads the recovery queue.
        PrimsTS K1 keeps its compiled output operand and takes the query extent and
        live row bounds as arguments. Candidate publishers and consumers use all rows
        in the prepared capacity.
        """
        capacity, rows = self._capacity.max_chunk_size, self._step_rows
        bound = engine.__dict__.get("_bound_rows", capacity)
        engine._bound_rows = rows
        if self._rows_bindable is None:
            self._rows_bindable = not (
                self._candidate_capacity
                or getattr(engine, "block_scores", None) is not None
                or [
                    name
                    for name, _ in engine.stages
                    if name not in ("sort", "K3.scores")
                ]
                != ["K1", "K2", "K3", "K4"]
            )
        if not self._rows_bindable:
            return

        def rebind_candidate_rows():
            engine.__dict__.pop("_row_stages", None)
            engine._bound_rows = capacity
            self._bind_supplied_rows(engine)

        engine._bind_candidate_rows = rebind_candidate_rows
        if bound == rows:
            return
        from dataclasses import replace
        from cutlass import testing

        cache = engine.__dict__.setdefault("_row_stages", {})
        if not cache:
            cache[capacity] = engine.stages
        stages = cache.get(rows)
        if stages is None:
            output = engine.output
            view = output[:rows]

            def bind_stage(name, stage):
                if name == "K4" or (
                    name == "K1"
                    and getattr(engine, "_sampler_variant", None) is not None
                ):
                    return stage
                args = tuple(
                    view if arg is output else arg for arg in stage.arguments.args
                )
                return replace(
                    stage,
                    arguments=testing.JitArguments(*args, **stage.arguments.kwargs),
                )

            stages = [
                (name, bind_stage(name, stage)) for name, stage in cache[capacity]
            ]
            if len(cache) > 8:
                # A step shape is planned once and reused by every layer; keep a few and rebuild the rest.
                cache.pop(next(key for key in cache if key != capacity))
            cache[rows] = stages
        engine.stages = stages

    def _reset_rows_past(self, rows):
        """Reset the unused output rows and counts on every short plan.
        Replaying a graph captured for a longer step can overwrite the tail.
        """
        if rows >= self._capacity.max_chunk_size or self._rows_bindable is False:
            return
        self._selected[rows:].fill_(-1)
        # Rebound layers share their layout template's candidate counts.
        for engine, _, _ in self._templates.values():
            engine.counts[rows:].zero_()

    def _prepare_layer_inputs(self, keys, key=None, *, warmup=False):
        from ._topk_runtime import _current_stream

        if key is None:
            key = self._pool_key(keys)
        self._engine = engine = self._engines[key]
        if getattr(engine, "_bound_rows", None) != self._step_rows:
            self._bind_supplied_rows(engine)
        if self._step_only_bounds:
            return
        supplied = not warmup
        if self._sparse_candidates and self._engine.sample_bounds is not None:
            self._engine.stages[0] = (
                "K1",
                self._engine.sample_bounds[int(supplied)],
            )
            return
        args = self._metadata_args[key]
        if self._candidate_capacity:
            import cutlass

            args = (*args, cutlass.Int32(supplied))
        if self._backend == "primsts" and not self._candidate_capacity:
            self._metadata_compiled(*args)
        else:
            self._metadata_compiled(*args, _current_stream(self._state.device))

    def _prepare_metadata(self, keys):
        if self._step_only_bounds:
            return
        from cutlass.cute.runtime import from_dlpack
        from .kernels.selective_prefill_metadata import SelectivePrefillMetadata
        from ._topk_runtime import _compile_for_device, _current_stream

        state = self._state
        scales = (
            self._scales.view(torch.int32)
            if self._qkv_dtype in ("mxfp4", "mxfp8")
            else self._scales
        )
        key_scales = scales.flatten()
        tensors = (
            None if self._uniform_query_weight else state.weights.flatten(),
            key_scales,
            self._q_scale.flatten() if self._q_scale is not None else self._starts,
            state.active_shape,
            state.physical_kv_indptr,
            state.row_ends,
            self._starts,
            self._ends,
            self._score_ends,
            self._metadata_flags,
            self._repair_error,
            state.error,
        )
        if self._backend == "primsts" and not self._candidate_capacity:
            arguments = (*tensors, keys.shape[0])
            self._metadata_args[self._pool_key(keys)] = arguments
            if self._metadata_compiled is None:
                kernel = SelectivePrefillMetadata(
                    self._capacity.num_heads,
                    self._qwen,
                    self._fast,
                    False,
                    self._metadata_flags.numel(),
                    top_k=self.top_k,
                    uniform_weights=self._uniform_query_weight,
                    early_sampler=self._engine._candidate_config.pdl,
                )
                self._metadata_compiled = _bind_metadata_module_lifetime(
                    _compile_runtime_metadata(kernel, arguments, state.device)
                )
            return

        metadata_class = SelectivePrefillMetadata
        if self._complete_candidates:
            from .kernels.selective_topk.prefill.sparse.bounds import (
                CompleteCandidateBounds,
            )

            kernel = CompleteCandidateBounds(self.top_k)
            tensors = (
                state.active_shape,
                state.row_requests,
                state.physical_kv_indptr,
                state.row_ends,
                self._starts,
                self._ends,
                self._score_ends,
                self._candidate_input,
                self._repair_error,
            )
        else:
            if self._sparse_candidates:
                from .kernels.selective_topk.prefill.sparse.bounds import (
                    SparseSelectivePrefillMetadata,
                )

                metadata_class = SparseSelectivePrefillMetadata
                tensors = (*tensors, self._candidate_ends, self._candidate_lens)
            kernel = metadata_class(
                self._capacity.num_heads,
                self._qwen,
                self._fast,
                self._qkv_dtype in ("mxfp4", "mxfp8"),
                self._metadata_flags.numel(),
                top_k=self.top_k,
            )
        # K scales follow the pool's extent; a dynamic layout keeps that extent
        # out of the compiled kernel and its cache key.
        args = tuple(
            from_dlpack(tensor, assumed_align=4).mark_layout_dynamic()
            if tensor is key_scales
            else from_dlpack(tensor, assumed_align=4)
            for tensor in tensors
        )
        if not self._complete_candidates:
            import cutlass

            args = (*args, cutlass.Int32(keys.shape[0]))
        self._metadata_args[self._pool_key(keys)] = args
        if self._candidate_capacity:
            import cutlass

            args = (*args, cutlass.Int32(1))
        if self._metadata_compiled is None:
            self._metadata_compiled = _bind_metadata_module_lifetime(
                _compile_for_device(
                    state.device,
                    kernel,
                    *args,
                    _current_stream(state.device),
                )
            )

    def _rebind_engine_uniform_query_weight(self, engine, key, uniform_weight):
        """Update the runtime scalar uniform weight across compiled stages without recompiling."""
        if engine._uniform_query_weight == uniform_weight:
            return
        from .prims_ts.attn_score_prefill import bind_uniform_stages

        if cache := getattr(engine, "_row_stages", None):
            # K1 and K4 launches are shared across row extents.
            rebound = {}
            engine._row_stages = {
                rows: bind_uniform_stages(stages, uniform_weight, rebound)
                for rows, stages in cache.items()
            }
            engine.stages = engine._row_stages[engine._bound_rows]
        else:
            engine.stages = bind_uniform_stages(engine.stages, uniform_weight)
        engine._sampler_args = engine.stages[0][1].arguments.args
        if key in self._score_bindings:
            launch, args = self._score_bindings[key]
            self._score_bindings[key] = launch, (*args[:4], uniform_weight, *args[5:])
        engine._uniform_query_weight = uniform_weight

    def run(
        self,
        q,
        weights,
        kv_fused,
        *,
        k_scale,
        out=None,
        q_scale=None,
        candidate_blocks=None,
    ):
        weights = validate_uniform_query_weight(
            weights,
            uniform_query_weight=self._uniform_query_weight,
            math_mode=self.math_mode,
        )
        uniform_weight = None
        if self._uniform_query_weight:
            uniform_weight, weights = weights, None
        elif (
            self._backend == "primsts"
            and self._acc_dtype == torch.float16
            and getattr(weights, "dtype", None) != torch.float16
        ):
            raise ValueError(
                "acc_dtype=torch.float16 requires weights_dtype=torch.float16; "
                f"got weights.dtype={getattr(weights, 'dtype', None)!r}"
            )
        copies = self._state._payload_copies(q, weights)
        direct_candidates = None
        key = self._pool_key(kv_fused, k_scale)
        if out is not None:
            if (
                not isinstance(out, torch.Tensor)
                or out.device != self._state.device
                or out.dtype != torch.int32
                or out.shape != (q.shape[0], self.top_k)
                or not out.is_contiguous()
            ):
                raise ValueError("out must be contiguous CUDA int32 [Q, top_k]")
            from ._topk_runtime import _byte_range, _overlap

            if _overlap(_byte_range(out), _byte_range(k_scale)):
                raise ValueError("out must not overlap k_scale")
        if not self._step_prepared:
            raise RuntimeError("plan must be called before run")
        if q.shape[0] != self._supplied_rows:
            raise ValueError("Q rows must match plan num_query_rows")
        if self._qkv_dtype == "fp8":
            if q_scale is not None:
                raise TypeError("q_scale requires MXFP4 or MXFP8")
        else:
            if (
                not isinstance(q_scale, torch.Tensor)
                or q_scale.device != self._state.device
                or not q_scale.is_contiguous()
            ):
                raise ValueError("Block-scaled inputs require contiguous CUDA q_scale")
            if q_scale.dtype == torch.uint8 and q_scale.shape == (*q.shape[:2], 4):
                q_scale = q_scale.view(torch.int32).reshape(q.shape[:2])
            if q_scale.dtype != torch.int32 or q_scale.shape != q.shape[:2]:
                raise ValueError("q_scale must be int32 [R,H] or UE8M0 bytes [R,H,4]")
            if out is not None:
                from ._topk_runtime import _byte_range, _overlap

                if isinstance(out, torch.Tensor) and _overlap(
                    _byte_range(out), _byte_range(q_scale)
                ):
                    raise ValueError("out must not overlap q_scale")
            self._state.q_scale_input = q_scale
        if self._candidate_capacity:
            if (
                not isinstance(candidate_blocks, torch.Tensor)
                or candidate_blocks.device != self._state.device
                or candidate_blocks.dtype != torch.int32
                or candidate_blocks.shape != (q.shape[0], self._candidate_capacity)
                or not candidate_blocks.is_contiguous()
            ):
                raise ValueError(
                    "candidate_blocks must be contiguous CUDA int32 [Q, 2048]"
                )
            if out is not None:
                from ._topk_runtime import _byte_range, _overlap

                if _overlap(_byte_range(out), _byte_range(candidate_blocks)):
                    raise ValueError("out must not overlap candidate_blocks")
            from ._topk_runtime import _byte_range, _overlap

            if candidate_blocks.numel() and (
                candidate_blocks.data_ptr() != self._candidate_input.data_ptr()
            ):
                region = _byte_range(candidate_blocks)
                if (
                    self._overlaps_plan(region)
                    or _overlap(region, _byte_range(kv_fused))
                    or _overlap(region, _byte_range(k_scale))
                ):
                    raise ValueError(
                        "candidate_blocks must not overlap plan storage or bound inputs"
                    )
            if (
                key in self._engines
                and getattr(self._engines[key], "direct_candidates", False)
                and candidate_blocks.shape == self._candidate_input.shape
                and candidate_blocks.data_ptr() % 16 == 0
            ):
                direct_candidates = candidate_blocks
            elif candidate_blocks.data_ptr() != self._candidate_input.data_ptr():
                copies += ((self._candidate_input[: q.shape[0]], candidate_blocks),)
        elif candidate_blocks is not None:
            raise ValueError("candidate_blocks requires candidate_capacity=2048")
        return self._run_layer(
            q,
            weights,
            kv_fused,
            copies,
            key,
            k_scale=k_scale,
            out=out,
            candidate_blocks=direct_candidates,
            uniform_weight=uniform_weight,
        )

    @property
    def top_k(self) -> int:
        return self._top_k

    @property
    def candidate_blocks(self):
        if (
            not self._publish_candidate_blocks
            or self._engine is None
            or not self._step_prepared
        ):
            raise RuntimeError("plan and run a candidate publisher first")
        return self._engine.candidate_blocks[: self._supplied_rows]

    @property
    def candidate_valid_lens(self):
        if (
            not self._publish_candidate_blocks
            or self._engine is None
            or not self._step_prepared
        ):
            raise RuntimeError("plan and run a candidate publisher first")
        return self._engine.candidate_valid_lens[: self._supplied_rows]

    @property
    def math_mode(self) -> str:
        return self._math_mode

    @property
    def acc_dtype(self) -> torch.dtype:
        return self._acc_dtype

    def plan_ranges(self, starts, ends, *, qo_indptr, physical_kv_indptr):
        state = self._state
        if (
            not all(
                isinstance(t, torch.Tensor)
                and t.dtype == torch.int32
                and t.device == state.device
                and t.ndim == 1
                and t.is_contiguous()
                for t in (starts, ends)
            )
            or starts.shape != ends.shape
        ):
            raise ValueError(
                "starts and ends must be matching contiguous CUDA int32 [Q]"
            )
        if (qo_indptr is None) != (physical_kv_indptr is None):
            raise ValueError("supply both query and physical KV prefixes or neither")
        return self.plan(
            qo_indptr,
            physical_kv_indptr,
            num_query_rows=ends.numel(),
            _ranges=(starts, ends),
        )

    def plan(
        self,
        qo_indptr,
        kv_indptr,
        *,
        num_query_rows=None,
        next_n=None,
        host_length_hints=None,
        _ranges=None,
    ):
        """Refresh device bounds and reset status for the step's layers.

        Each layer supplies ``num_query_rows`` rows. The live device prefix
        may be shorter than this storage extent. Refresh reads the prefixes
        in place, except prefixes shorter than the capacity extent on the
        static (cutedsl) refresh, which are staged; keep them alive and
        unchanged until the step's last run.
        """
        _drain_deferred_metadata_modules()
        if num_query_rows is None:
            num_query_rows = self._capacity.max_chunk_size
        if _ranges is not None and qo_indptr is None:
            prefix_copies = ()
        else:
            prefix_copies = self._state._prefix_copies(
                qo_indptr, kv_indptr, full_destination=_ranges is not None
            )
            if host_length_hints is not None:
                from ._topk_host_hints import _validate_host_length_hints

                _validate_host_length_hints(
                    host_length_hints,
                    qo_indptr.numel() - 1,
                    self._capacity,
                    num_query_rows,
                )
            if _ranges is None and self._state.reads_prefixes_in_place(qo_indptr):
                self._check_prefixes_in_place(qo_indptr, kv_indptr)
        with torch.cuda.device(self._state.device):
            capturing = torch.cuda.is_current_stream_capturing()
            if capturing and (
                self._layout_needs_engine()
                or not self._state.prepared_for(_ranges is not None)
            ):
                if _ranges is not None:
                    raise RuntimeError(
                        "run each K binding once eagerly and call plan_ranges "
                        "before capture"
                    )
                raise RuntimeError("run each K binding once eagerly before capture")
            new_range_buffers = _ranges is not None and self._state._range_args is None
            if _ranges is None:
                self._state.stage_step(
                    qo_indptr,
                    kv_indptr,
                    num_query_rows=num_query_rows,
                    next_n=next_n,
                    prefix_copies=prefix_copies,
                )
            else:
                self._state.refresh_ranges(_ranges, prefix_copies, capturing)
            self._step_prepared = False
            self._state._host_hint_validation.stage(host_length_hints)
            if new_range_buffers:
                self._cache_protected_ranges()
            self._check_caller_capture(capturing, "plan input copies")
            if _ranges is None:
                self._state.refresh()
            self._check_caller_capture(capturing, "plan metadata refresh")
            self._refresh_schedules()
            self._check_caller_capture(capturing, "plan schedule refresh")
            # A step without rows keeps the launch of max_chunk_size.
            self._step_rows = num_query_rows or self._capacity.max_chunk_size
            self._reset_rows_past(self._step_rows)
            self._check_caller_capture(capturing, "plan row reset")
        self._supplied_rows = num_query_rows
        self._step_prepared = True

    def _check_prefixes_in_place(self, qo_indptr, kv_indptr):
        """Refresh reads these prefixes in place and writes plan storage."""
        from ._topk_runtime import _byte_range

        state = self._state
        for prefix, staged in (
            (qo_indptr, state.qo_indptr),
            (kv_indptr, state.kv_indptr),
        ):
            if prefix.data_ptr() != staged.data_ptr() and self._overlaps_plan(
                _byte_range(prefix)
            ):
                raise ValueError(
                    "qo_indptr and kv_indptr must not overlap plan storage"
                )

    def _check_caller_capture(self, capturing, step):
        """Name the first invalid host boundary without synchronizing the GPU."""
        if capturing:
            from ._capture_status import _check_capture_status

            _check_capture_status(torch.cuda.current_stream(self._state.device), step)

    def _layout_needs_engine(self) -> bool:
        """Whether scoring this layout still needs its first engine build."""
        return (
            self._engine is None
            and self._capacity.max_context_length // self._capacity.compression_ratio
            > 0
        )

    @property
    def error(self) -> torch.Tensor:
        """Step errors; bound-K capacity bit 4 is set at layer run and stays set."""
        return self._state.error

    @property
    def repair_error(self) -> torch.Tensor:
        return self._repair_error

    @property
    def active_shape(self) -> torch.Tensor:
        return self._state.active_shape

    def _localize_indices(self):
        pass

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
        uniform_weight=None,
    ):
        """Score a layer; consume/copy the shared output before the next layer."""
        selected = self._check_output(q, weights, kv_fused, out)
        with torch.cuda.device(self._state.device):
            capturing = torch.cuda.is_current_stream_capturing()
            new_binding = key not in self._pool_bindings
            if capturing and new_binding:
                raise RuntimeError("run each K binding once eagerly before capture")
            # A first binding warms the engine with this layer's inputs and step status.
            self._state.stage_payload(q, weights, copies)
            self._check_caller_capture(capturing, "layer payload copies")
            if new_binding:
                self._prepare_pool(
                    kv_fused, k_scale, key, uniform_weight=uniform_weight
                )
            self._k_scale = k_scale
            self._engine = self._engines[key]
            if not new_binding and self._uniform_query_weight:
                self._rebind_engine_uniform_query_weight(
                    self._engine, key, uniform_weight
                )
            self._guard_key_capacity(key)
            self._prepare_layer_inputs(kv_fused, key)
            engine = self._engine
            workspace = getattr(engine, "workspace", None)
            prev_raster = (
                workspace.get("raster_arena") if isinstance(workspace, dict) else None
            )
            stages = engine.stages
            direct = None
            if out is not None and out.data_ptr() != selected.data_ptr():
                direct = self._output_stages(out)
            if direct is not None:
                engine.stages = direct
            try:
                if candidate_blocks is None:
                    engine.run()
                else:
                    engine.run(candidate_blocks)
            finally:
                # An offer selected during the run replaces the stages, and
                # its stages write the shared output.
                wrote_out = direct is not None and engine.stages is direct
                if wrote_out:
                    engine.stages = stages
            if (
                not capturing
                and isinstance(workspace, dict)
                and workspace.get("raster_arena") is not prev_raster
            ):
                self._cache_protected_ranges()
            self._localize_indices()
            if self._scores is not None:
                scores = self._scores[: q.shape[0]]
                if q.shape[0] and key in self._score_bindings:
                    launch, args = self._score_bindings[key]
                    # Direct output stages leave the indices in out, not selected.
                    launch(*args, out if wrote_out else selected, scores)
            self._check_caller_capture(capturing, "layer execution")
            if (
                out is not None
                and out.data_ptr() != selected.data_ptr()
                and not wrote_out
            ):
                out.copy_(selected)
                self._check_caller_capture(capturing, "layer output copy")
        indices = selected if out is None else out
        return indices if self._scores is None else (indices, scores)

    def _output_stages(self, out):
        """Return the bound stages with ``out`` as their output, or None.

        Only a step whose Q fills the capacity binds the full shared output,
        so only then may every stage write ``out`` instead. The stages are
        compiled for 16-byte aligned tensors, so an output at another
        alignment keeps the copy. Plans that do not rebind rows (packed,
        candidate publishers and consumers) and stages that read the output
        under another layout keep the copy.
        """
        engine = self._engine
        if (
            not self._rows_bindable
            or out.shape[0] != self._capacity.max_chunk_size
            or out.data_ptr() % 16
            or out.is_neg()
        ):
            return None
        from dataclasses import replace
        from cutlass import testing

        # Bind per call: cached stages would keep the caller's out alive after
        # the caller drops it. A captured graph keeps only the launch addresses.
        output = engine.output
        low = output.data_ptr()
        bounds = (low, low + output.numel() * output.element_size())

        def rebase(arg):
            return _rebase_output(arg, out, bounds)

        try:
            stages = [
                (
                    name,
                    replace(
                        stage,
                        arguments=testing.JitArguments(
                            *rebase(stage.arguments.args),
                            **{
                                field: rebase(value)
                                for field, value in stage.arguments.kwargs.items()
                            },
                        ),
                    ),
                )
                for name, stage in engine.stages
            ]
        except LookupError:
            stages = None
        return stages

    def _check_output(self, q, weights, kv_fused, out):
        from ._topk_runtime import _byte_range, _overlap

        selected = self._selected[: q.shape[0]]
        if out is not None:
            if out.is_neg() and out.data_ptr() == selected.data_ptr():
                raise ValueError("a negative view cannot alias the shared output")
            if out.data_ptr() != selected.data_ptr():
                bounds = _byte_range(out)
                static_overlap = self._overlaps_plan(bounds)
                inputs = tuple(
                    _byte_range(tensor)
                    for tensor in (q, weights, kv_fused, *self._state.step_prefixes)
                    if isinstance(tensor, torch.Tensor)
                )
                if static_overlap or any(_overlap(bounds, other) for other in inputs):
                    raise ValueError(
                        "out must not overlap inputs or plan-owned storage"
                    )
        return selected
