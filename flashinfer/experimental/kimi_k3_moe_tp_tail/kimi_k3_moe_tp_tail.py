# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Prepared Kimi-K3 TP tail resources, input bindings and chunk selection."""

from ctypes import c_float
from dataclasses import dataclass, replace
import json
import math
import statistics
from numbers import Real

import torch
import torch.distributed as dist
from cuda.bindings import driver as cuda
from flashinfer.comm.pcie_ipc_collectives._lifecycle import bind_stream
from flashinfer.utils import ceil_div

from .tp_comm import agree


_PREFILL_MIN_TOKENS = 1024


def _tensor_binding(tensor):
    return (
        tensor.data_ptr(),
        tuple(tensor.shape),
        tuple(tensor.stride()),
        tensor.dtype,
        tensor.device,
    )


@dataclass(frozen=True)
class _Inputs:
    routed_partial: torch.Tensor
    shared_partial: torch.Tensor
    norm_weight: torch.Tensor
    up_weight: torch.Tensor
    out: torch.Tensor
    eps: float
    routed_input_ready: torch.cuda.Event | None
    bindings: tuple = ()
    record_inputs: tuple = ()

    def tensors(self):
        return (
            self.routed_partial,
            self.shared_partial,
            self.norm_weight,
            self.up_weight,
            self.out,
        )


def _validate_inputs(workspace, inputs):
    error, prepared, eps = None, None, inputs.eps
    try:
        if (
            isinstance(eps, bool)
            or not isinstance(eps, Real)
            or not math.isfinite(eps)
            or eps <= 0
        ):
            raise ValueError("eps must be positive and finite")
        eps = float(eps)
        fp32_eps = c_float(eps).value
        if not math.isfinite(fp32_eps) or fp32_eps < torch.finfo(torch.float32).tiny:
            raise ValueError("eps must round to a positive finite normal FP32 value")
        tokens, latent, hidden = workspace._shape
        shapes = (
            (tokens, latent),
            (tokens, hidden),
            (latent,),
            (hidden, latent),
            (tokens, hidden),
        )
        tensors = inputs.tensors()
        for tensor, shape in zip(tensors, shapes, strict=True):
            if (
                not isinstance(tensor, torch.Tensor)
                or tensor.device != workspace.device
                or tensor.dtype != torch.bfloat16
                or tuple(tensor.shape) != shape
                or not tensor.is_contiguous()
                or tensor.data_ptr() % 16
            ):
                raise ValueError(
                    "tail tensors must match prepared BF16 shapes, device and 16-byte alignment"
                )
        if inputs.routed_input_ready is not None and not isinstance(
            inputs.routed_input_ready, torch.cuda.Event
        ):
            raise TypeError("routed_input_ready must be a CUDA event or None")
        if workspace._fallback:
            first = inputs.shared_partial.data_ptr()
            last = (
                first
                + inputs.shared_partial.numel() * inputs.shared_partial.element_size()
            )
            if any(
                first < tensor.data_ptr() + tensor.numel() * tensor.element_size()
                and tensor.data_ptr() < last
                for tensor in (
                    inputs.routed_partial,
                    inputs.norm_weight,
                    inputs.up_weight,
                )
            ):
                raise ValueError(
                    "writable Shared partial must not overlap Routed or weights"
                )
        first = inputs.out.data_ptr()
        last = first + inputs.out.numel() * inputs.out.element_size()
        if any(
            first < tensor.data_ptr() + tensor.numel() * tensor.element_size()
            and tensor.data_ptr() < last
            for tensor in tensors[:-1]
        ):
            raise ValueError("tail output must not overlap input tensors")
        record, seen = [], set()
        for tensor in tensors:
            storage = tensor.untyped_storage().data_ptr()
            if storage not in seen:
                seen.add(storage)
                record.append(tensor)
        prepared = replace(
            inputs,
            eps=eps,
            bindings=tuple(_tensor_binding(t) for t in tensors),
            record_inputs=tuple(record),
        )
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    agree(workspace.group, dict(phase="bind tail inputs", eps=eps), error=error)
    return prepared


def _execute(state, binding, *, record_inputs=True):
    if (
        state.closed
        or state._failed
        or any(channel.closed for channel in state._channels)
    ):
        raise RuntimeError("tail communication workspace is closed or failed")
    inputs = binding.inputs
    if tuple(_tensor_binding(tensor) for tensor in inputs.tensors()) != inputs.bindings:
        raise ValueError("tail tensor bindings changed; build a new runner")
    with torch.cuda.device(state.device):
        state._bound_stream = bind_stream(
            state.device, state._bound_stream, "Kimi-K3 TP tail"
        )
        caller = torch.cuda.current_stream(state.device)
        if record_inputs:
            for tensor in inputs.record_inputs:
                tensor.record_stream(caller)
        try:
            state.run(binding)
        except Exception:
            state._failed = True
            state._failed_inputs = inputs
            raise
    return inputs.out


@dataclass(frozen=True)
class _TuningCandidate:
    state: object
    binding: object

    def __call__(self):
        # The tuning owner retains bindings until its private stream is drained.
        return _execute(self.state, self.binding, record_inputs=False)


class KimiK3MoETPTailWorkspace:
    def __init__(
        self,
        group,
        tokens,
        latent_size,
        hidden_size,
        *,
        enable_chunking=False,
        chunk_tokens=None,
        device=None,
    ):
        if group is None or not dist.is_initialized():
            raise ValueError("Kimi-K3 TP tail requires an explicit initialized group")
        self.group, self.rank, self.world_size = (
            group,
            dist.get_rank(group),
            dist.get_world_size(group),
        )
        self._shape = tokens, latent_size, hidden_size
        self._state = None
        self._states = {}
        self._timing_handle = self._timing_stream = None
        self._timing_pending = False
        self._closed = self._failed = False
        error = None
        try:
            self.device = (
                torch.device("cuda", torch.cuda.current_device())
                if device is None
                else torch.device(device)
            )
            if self.device.type != "cuda":
                raise ValueError("Kimi-K3 TP tail requires CUDA")
            if self.device.index is None:
                self.device = torch.device("cuda", torch.cuda.current_device())
            with torch.cuda.device(self.device):
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError(
                        "create the tail workspace outside CUDA Graph capture"
                    )
            if self.world_size not in (2, 4, 8) or torch.cuda.get_device_capability(
                self.device
            ) != (12, 0):
                raise ValueError("Kimi-K3 TP tail supports TP2/4/8 on SM120")
            if any(type(value) is not int or value <= 0 for value in self._shape):
                raise ValueError(
                    "token and feature dimensions must be positive integers"
                )
            if latent_size % 64 or hidden_size % 128:
                raise ValueError("L must be a multiple of 64 and H a multiple of 128")
            if (
                type(enable_chunking) is not bool
                or chunk_tokens is not None
                and (type(chunk_tokens) is not int or chunk_tokens <= 0)
            ):
                raise ValueError(
                    "chunking must be boolean and chunk_tokens positive or None"
                )
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        agree(
            group,
            dict(
                tokens=tokens,
                latent_size=latent_size,
                hidden_size=hidden_size,
                enable_chunking=enable_chunking,
                chunk_tokens=chunk_tokens,
            ),
            error=error,
        )
        self._decode = tokens < _PREFILL_MIN_TOKENS
        self._resolved = not (
            enable_chunking
            and chunk_tokens is None
            and not self._decode
            and tokens % self.world_size == 0
        )
        self._chunk_tokens = (
            tokens
            if self._decode or not enable_chunking or chunk_tokens is None
            else min(tokens, chunk_tokens)
        )
        self._update_parts()
        if self._resolved:
            self._state = self._new_state(self._chunk_tokens)

    def _update_parts(self):
        tokens = self._shape[0]
        self._parts = tuple(
            min(self._chunk_tokens, tokens - begin)
            for begin in range(0, tokens, self._chunk_tokens)
        )
        self._fallback = not self._decode and any(
            part % self.world_size for part in self._parts
        )

    def _new_state(self, chunk_tokens):
        with torch.cuda.device(self.device):
            if self._decode:
                from .decode import DecodeState

                state = DecodeState(self.group, self._shape, self.device)
            else:
                from .prefill import PrefillState

                state = PrefillState(self.group, self._shape, self.device, chunk_tokens)
        self._states[chunk_tokens] = state
        return state

    @property
    def closed(self):
        return self._closed or self._state is not None and self._state.closed

    @property
    def parts(self):
        return self._parts

    @property
    def chunk_tokens(self):
        return self._chunk_tokens

    @property
    def enable_chunking(self):
        return len(self._parts) > 1

    @property
    def communication_mode(self):
        if self._decode or self._fallback:
            return "allreduce"
        return (
            "ring"
            if self.world_size == 8 or self.world_size == 4 and not self.enable_chunking
            else "direct"
        )

    def require_live(self):
        if (
            self.closed
            or self._failed
            or any(state._failed for state in self._states.values())
        ):
            raise RuntimeError("tail workspace is closed or failed")

    def _candidate(self, inputs, chunk_tokens):
        state = self._states.get(chunk_tokens)
        if state is None:
            state = self._new_state(chunk_tokens)
        return _TuningCandidate(state, state.prepare_binding(inputs))

    def bind(self, inputs):
        with torch.cuda.device(self.device):
            self.require_live()
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("prepare the tail outside CUDA Graph capture")
            inputs = _validate_inputs(self, inputs)
            try:
                if self._resolved:
                    return self._state.prepare_binding(inputs)
                from flashinfer.autotuner import AutoTuner

                selected = AutoTuner.get().choose_with_protocol(
                    "kimi_k3_moe_tp_tail.chunk_size",
                    _ChunkSizeTuningProtocol(self, inputs),
                )
                self._state = selected.state
                self._chunk_tokens = self._state._chunk_tokens
                self._update_parts()
                for size in reversed(tuple(self._states)):
                    if self._states[size] is not self._state:
                        self._states[size].destroy()
                        del self._states[size]
                self._resolved = True
                return selected.binding
            except Exception:
                self._failed = True
                raise

    def _release_timing_stream(self, error=None):
        try:
            if self._timing_handle is not None:
                (result,) = cuda.cuStreamDestroy(self._timing_handle)
                if result != cuda.CUresult.CUDA_SUCCESS:
                    raise RuntimeError(
                        f"could not destroy tail tuning stream: {result}"
                    )
                self._timing_handle = self._timing_stream = None
        except Exception as exc:
            error = error or f"{type(exc).__name__}: {exc}"
        agree(self.group, dict(phase="release chunk timing stream"), error=error)
        self._timing_pending = False

    def destroy(self):
        with torch.cuda.device(self.device):
            if self._closed:
                return
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "destroy the tail workspace outside CUDA Graph capture"
                )
            if self._timing_pending:
                error = None
                try:
                    if self._timing_stream is not None:
                        self._timing_stream.synchronize()
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                self._release_timing_stream(error)
            for size in reversed(tuple(self._states)):
                self._states[size].destroy()
                del self._states[size]
            self._closed = True


class KimiK3MoETPTailRunner:
    __slots__ = ("_workspace", "_inputs", "_binding")

    def __init__(
        self,
        routed_partial,
        shared_partial,
        norm_weight,
        up_weight,
        out,
        *,
        workspace,
        eps=1e-5,
        routed_input_ready=None,
    ):
        self._workspace = workspace
        self._inputs = _Inputs(
            routed_partial,
            shared_partial,
            norm_weight,
            up_weight,
            out,
            eps,
            routed_input_ready,
        )
        self._binding = None

    @property
    def workspace(self):
        return self._workspace

    @property
    def routed_partial(self):
        return self._inputs.routed_partial

    @property
    def shared_partial(self):
        return self._inputs.shared_partial

    @property
    def norm_weight(self):
        return self._inputs.norm_weight

    @property
    def up_weight(self):
        return self._inputs.up_weight

    @property
    def out(self):
        return self._inputs.out

    @property
    def eps(self):
        return self._inputs.eps if self._binding is None else self._binding.inputs.eps

    @property
    def output(self):
        return self.out

    def build(self):
        if not isinstance(self.workspace, KimiK3MoETPTailWorkspace):
            raise TypeError("workspace must be a KimiK3MoETPTailWorkspace")
        self.workspace.require_live()
        if self._binding is None:
            self._binding = self.workspace.bind(self._inputs)

    def forward(self):
        if self._binding is None:
            raise RuntimeError(
                "KimiK3MoETPTailRunner.build() must be called before execution"
            )
        self.workspace.require_live()
        return _execute(self.workspace._state, self._binding)

    __call__ = forward


def kimi_k3_moe_tp_tail(
    routed_partial,
    shared_partial,
    norm_weight,
    up_weight,
    out,
    *,
    workspace,
    eps=1e-5,
    routed_input_ready=None,
):
    runner = KimiK3MoETPTailRunner(
        routed_partial,
        shared_partial,
        norm_weight,
        up_weight,
        out,
        workspace=workspace,
        eps=eps,
        routed_input_ready=routed_input_ready,
    )
    runner.build()
    return runner()


class _ChunkSizeTuningProtocol:
    """Select chunk size using FI cache controls and whole-tail slowest-rank P90."""

    def __init__(self, workspace, inputs):
        self.workspace, self.inputs = workspace, inputs

    def run(self, context):
        from flashinfer.autotuner import TuningResult

        owner = self.workspace
        tokens = owner._shape[0]
        candidates = tuple(
            dict.fromkeys(
                [tokens]
                + [
                    ceil_div(tokens, count * owner.world_size) * owner.world_size
                    for count in (2, 3, 4)
                ]
            )
        )
        candidates = tuple(value for value in candidates if 0 < value <= tokens)
        error, local = None, None
        try:
            if owner.world_size == 2:
                from .latent_up_add import CuteDslSm120LatentUpAddConfig
                from .prefill import shared_ready_fits
                from .tp_comm import DirectChannel

                piece_rows = CuteDslSm120LatentUpAddConfig(
                    peer_count=1
                ).shared_piece_rows
                candidates = tuple(
                    value
                    for value in candidates
                    if shared_ready_fits(
                        value // owner.world_size, owner.world_size, piece_rows
                    )
                )
                if not candidates:
                    candidates = (
                        DirectChannel.ready_capacity(owner.world_size)
                        * piece_rows
                        * owner.world_size,
                    )
            props = torch.cuda.get_device_properties(owner.device)
            local = (
                str(props.uuid),
                props.major,
                props.minor,
                props.multi_processor_count,
                props.total_memory,
            )
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        agree(owner.group, dict(phase="chunk tuning device identity"), error=error)
        devices = [None] * owner.world_size
        dist.all_gather_object(devices, local, group=owner.group)
        policy = context.measurement_policy
        mode = (
            "eager"
            if policy is not None and policy.execution_mode == "eager"
            else "cuda_graph"
        )
        key = json.dumps(
            dict(
                version=1,
                implementation=__package__,
                shape=owner._shape,
                tp=owner.world_size,
                dtype=str(torch.bfloat16),
                devices=devices,
                mode=mode,
                objective="max-rank-p90",
                candidates=candidates,
            ),
            sort_keys=True,
        )
        cached, error, record = None, None, None
        legacy_cache = context.disk_cache_enabled and context.cache_identity[0] is None
        try:
            if owner.rank == 0 and not context.skipped:
                if legacy_cache:
                    record = context.tuner.get_namespaced_records(
                        context.namespace
                    ).get(key)
                else:
                    record = context.lookup(key)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        agree(
            owner.group,
            dict(
                phase="chunk cache lookup",
                key=key,
                legacy=legacy_cache,
                skipped=context.skipped,
            ),
            error=error,
        )
        records = [None] * owner.world_size
        dist.all_gather_object(records, record, group=owner.group)
        record = records[0]
        error = None
        try:
            if record is not None:
                cached = record["chunk_tokens"]
                if type(cached) is not int or cached not in candidates:
                    raise ValueError(
                        "cached tail chunk size is not legal for the prepared shape"
                    )
            if context.tuning_enabled:
                if context.tuning_buckets is not None or context.round_up:
                    raise ValueError(
                        "tail chunk tuning uses exact shapes; token bucket overrides are unsupported"
                    )
                if policy is not None and (
                    policy.cold_l2
                    or policy.timer == "cupti"
                    or policy.graph_timing == "amortized"
                ):
                    raise ValueError(
                        "tail chunk tuning supports warm per-call events or eager timing"
                    )
                samples = context.cuda_graph_profile_replays or 10
                if type(samples) is not int or samples <= 0:
                    raise ValueError("tail tuning requires a positive sample count")
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        agree(
            owner.group,
            dict(
                phase="chunk tuning selection",
                key=key,
                enabled=context.tuning_enabled,
                forced=context.force_tune,
                skipped=context.skipped,
                cached=cached,
                policy=repr(policy),
                replays=context.cuda_graph_profile_replays,
            ),
            error=error,
        )
        if context.skipped:
            return TuningResult(owner._candidate(self.inputs, candidates[0]))
        if cached is not None and not context.force_tune:
            return TuningResult(owner._candidate(self.inputs, cached), cache_hit=True)
        if not context.tuning_enabled:
            return TuningResult(owner._candidate(self.inputs, candidates[0]))
        candidates = {size: owner._candidate(self.inputs, size) for size in candidates}
        scores = self._measure(candidates, mode, samples)
        selected = min(candidates, key=lambda size: (scores[size], -size))
        record = dict(chunk_tokens=selected, p90_ms=scores[selected])
        error = None
        try:
            if owner.rank == 0:
                if legacy_cache and context.tuner.is_tuning_mode:
                    records = context.tuner.get_namespaced_records(context.namespace)
                    records[key] = record
                    context.tuner.publish_namespaced_records(context.namespace, records)
                else:
                    context.publish(key, record)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        agree(
            owner.group,
            dict(phase="chunk cache publication", selected=selected),
            error=error,
        )
        return TuningResult(
            candidates[selected],
            candidates=len(candidates),
            successful_candidates=len(candidates),
        )

    def _measure(self, candidates, mode, samples):
        import time
        from flashinfer.comm.pcie_ipc_tuning import reduce_timings

        owner = self.workspace
        if owner._timing_pending:
            raise RuntimeError(
                "release the previous tail tuning stream before measuring"
            )
        owner._timing_pending = True
        handle, stream, ready = None, None, None
        captures, times = {}, {size: [] for size in candidates}

        def warmup(size, function, repetitions):
            for iteration in range(repetitions):
                error = None
                try:
                    function()
                    stream.synchronize()
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                agree(
                    owner.group,
                    dict(phase="chunk warmup", chunk_tokens=size, iteration=iteration),
                    error=error,
                )

        error = None
        try:
            result, created = cuda.cuStreamCreate(
                cuda.CUstream_flags.CU_STREAM_NON_BLOCKING
            )
            if result != cuda.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f"could not create tail tuning stream: {result}")
            handle = owner._timing_handle = created
            stream = owner._timing_stream = torch.cuda.ExternalStream(
                int(handle), device=owner.device
            )
            ready = torch.cuda.Event()
            ready.record(stream)
            if mode == "cuda_graph":
                for size in candidates:
                    start = torch.cuda.Event(enable_timing=True, external=True)
                    end = torch.cuda.Event(enable_timing=True, external=True)
                    start.record(stream)
                    end.record(stream)
                    captures[size] = dict(
                        graph=torch.cuda.CUDAGraph(), start=start, end=end
                    )
            else:
                captures = {size: None for size in candidates}
            stream.synchronize()
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        try:
            agree(
                owner.group,
                dict(
                    phase="chunk timing resources",
                    mode=mode,
                    samples=samples,
                    candidates=tuple(candidates),
                ),
                error=error,
            )
            error = None
            try:
                ready.record(torch.cuda.current_stream(owner.device))
                stream.wait_event(ready)
                if self.inputs.routed_input_ready is not None:
                    stream.wait_event(self.inputs.routed_input_ready)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
            agree(owner.group, dict(phase="chunk timing input handoff"), error=error)
            with torch.cuda.stream(stream):
                for size, candidate in candidates.items():
                    warmup(size, candidate, 1)
                    if mode == "cuda_graph":
                        error = None
                        try:
                            capture = captures[size]
                            with torch.cuda.graph(capture["graph"], stream=stream):
                                capture["start"].record()
                                candidate()
                                capture["end"].record()
                        except Exception as exc:
                            error = f"{type(exc).__name__}: {exc}"
                        agree(
                            owner.group,
                            dict(phase="chunk graph capture", chunk_tokens=size),
                            error=error,
                        )
                sizes = tuple(candidates)
                for round_index in range(3):
                    order = (
                        sizes[round_index % len(sizes) :]
                        + sizes[: round_index % len(sizes)]
                    )
                    for size in order:
                        candidate, capture = candidates[size], captures[size]
                        warmup(
                            size,
                            candidate if capture is None else capture["graph"].replay,
                            3,
                        )
                        for _ in range(samples):
                            dist.barrier(group=owner.group)
                            error, elapsed = None, None
                            try:
                                if capture is None:
                                    begin = time.perf_counter_ns()
                                    candidate()
                                    stream.synchronize()
                                    elapsed = (time.perf_counter_ns() - begin) * 1e-6
                                else:
                                    capture["graph"].replay()
                                    capture["end"].synchronize()
                                    elapsed = capture["start"].elapsed_time(
                                        capture["end"]
                                    )
                            except Exception as exc:
                                error = f"{type(exc).__name__}: {exc}"
                            agree(
                                owner.group,
                                dict(phase="chunk timed sample", chunk_tokens=size),
                                error=error,
                            )
                            times[size].append(elapsed)
            backend = str(dist.get_backend(owner.group)).lower()
            error, values = None, None
            try:
                values = torch.tensor(
                    [times[size] for size in sizes],
                    dtype=torch.float64,
                    device=owner.device if backend == "nccl" else "cpu",
                )
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
            agree(
                owner.group, dict(phase="chunk timing result allocation"), error=error
            )
            reduce_timings(values, owner.group)
            error, scores = None, None
            try:
                rows = values.tolist()
                if any(
                    not math.isfinite(value) or value <= 0
                    for row in rows
                    for value in row
                ):
                    raise RuntimeError("tail tuning produced an invalid elapsed time")
                scores = {
                    size: statistics.quantiles(row, n=10, method="inclusive")[8]
                    for size, row in zip(sizes, rows, strict=True)
                }
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
            agree(
                owner.group, dict(phase="chunk timing result validation"), error=error
            )
            return scores
        finally:
            cleanup_error = None
            try:
                if stream is not None:
                    stream.synchronize()
            except Exception as exc:
                cleanup_error = f"{type(exc).__name__}: {exc}"
            finally:
                if mode == "cuda_graph":
                    for capture in captures.values():
                        capture["graph"] = None
                    captures.clear()
                    start = end = capture = None
                for candidate in candidates.values():
                    candidate.state.clear_stream_bindings()
                owner._release_timing_stream(cleanup_error)
