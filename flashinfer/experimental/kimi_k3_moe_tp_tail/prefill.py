# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Token-sharded and fallback Kimi-K3 TP prefill execution."""

from dataclasses import dataclass

import torch
import torch.distributed as dist
from cuda.bindings import driver as cuda
from flashinfer.utils import ceil_div

from .tp_comm import AllReduceChannel, DirectChannel, RingChannel, agree, checked
from .add_rmsnorm_triton import (
    add_rmsnorm_triton,
    compiled_kernel as _compiled_add_rmsnorm,
)
from .shared_add_triton import (
    shared_add_triton,
    compiled_kernel as _compiled_shared_add,
)
from .latent_up import prepare_up_algos, run_up_projection


@dataclass
class _PrefillChunk:
    token_begin: int
    num_tokens: int
    local_num_tokens: int
    normalized_routed: torch.Tensor


@dataclass
class _AllReduceChunk(_PrefillChunk):
    reduced_routed: torch.Tensor


@dataclass
class _TokenChunk(_PrefillChunk):
    routed_comm: object
    routed_peer_partial: torch.Tensor
    shared_comm: object
    all_gather_comm: object
    shared_peer_partial: torch.Tensor
    shared_ready: torch.Tensor | None
    local_output: torch.Tensor | None
    projected_routed: torch.Tensor | None


@dataclass(frozen=True)
class PrefillBinding:
    inputs: object
    owned_outputs: tuple
    chunk_inputs: dict
    projection_weight: torch.Tensor


def shared_ready_fits(local_rows, world_size, piece_rows):
    return ceil_div(local_rows, piece_rows) <= DirectChannel.ready_capacity(world_size)


class PrefillState:
    def __init__(self, group, shape, device, chunk_tokens):
        self.group, self._shape, self.device = group, shape, device
        self.rank, self.world_size = dist.get_rank(group), dist.get_world_size(group)
        tokens, latent, hidden = shape
        self._chunk_tokens = min(tokens, chunk_tokens)
        self._parts = tuple(
            min(self._chunk_tokens, tokens - begin)
            for begin in range(0, tokens, self._chunk_tokens)
        )
        self._enable_chunking = len(self._parts) > 1
        self._allreduce = any(part % self.world_size for part in self._parts)
        self._ring = (
            self.world_size == 8 or self.world_size == 4 and not self._enable_chunking
        ) and not self._allreduce
        self._separate_up_add = self._allreduce or self.world_size != 2
        self._token_owner = (
            None
            if self._allreduce
            else (self.rank + 1) % self.world_size
            if self._ring
            else self.rank
        )
        self._num_sms = None
        self._channels, self._token_chunks, self._owned_streams = [], [], []
        self._closed = self._failed = False
        self._bound_stream = self._failed_inputs = None
        self._normalized_routed = self._local_output = self._projected_routed = (
            self._reduced_routed
        ) = None
        self._up_workspace = self._up_module = self._norm = None
        self._up_algos = {}
        self._chunk_events, self._gather_streams = {}, []
        self._routed_push_stream = self._shared_push_stream = (
            self._shared_retire_stream
        ) = self._add_stream = None
        self._inputs_ready = self._routed_ready = self._shared_done = (
            self._routed_pushed
        ) = self._shared_retired = None
        self._shared_piece_rows = 512
        self._tile = self._up_add = self._compiled_up_add = None
        try:
            error = None
            try:
                if not self._separate_up_add:
                    self._num_sms = torch.cuda.get_device_properties(
                        device
                    ).multi_processor_count
                    from .latent_up_add import (
                        CuteDslSm120LatentUpAddConfig,
                        latent_up_add,
                        compiled_kernel,
                    )

                    config = CuteDslSm120LatentUpAddConfig(peer_count=1)
                    self._shared_piece_rows, self._tile = (
                        config.shared_piece_rows,
                        config.tile,
                    )
                    self._up_add, self._compiled_up_add = latent_up_add, compiled_kernel
                if not self._ring and not self._allreduce:
                    capacity = DirectChannel.ready_capacity(self.world_size)
                    if self._separate_up_add:
                        self._shared_piece_rows = max(
                            self._shared_piece_rows,
                            ceil_div(max(self._parts) // self.world_size, capacity),
                        )
                    if not shared_ready_fits(
                        max(self._parts) // self.world_size,
                        self.world_size,
                        self._shared_piece_rows,
                    ):
                        maximum = capacity * self._shared_piece_rows * self.world_size
                        raise ValueError(
                            "token chunks exceed the Shared ready capacity; "
                            f"maximum chunk_tokens is {maximum}"
                        )
                maximum_rows = (
                    max(self._parts)
                    if self._allreduce
                    else max(self._parts) // self.world_size
                )
                total_rows = tokens if self._allreduce else tokens // self.world_size
                with torch.cuda.device(device):
                    self._normalized_routed = torch.empty(
                        (maximum_rows, latent), dtype=torch.bfloat16, device=device
                    )
                    if not self._ring and not self._allreduce:
                        self._local_output = torch.empty(
                            (total_rows, hidden), dtype=torch.bfloat16, device=device
                        )
                    if self._separate_up_add and not self._allreduce:
                        from flashinfer.gemm.gemm_base import DEFAULT_WORKSPACE_SIZE

                        self._projected_routed = torch.empty(
                            (total_rows, hidden), dtype=torch.float32, device=device
                        )
                        self._up_workspace = torch.empty(
                            DEFAULT_WORKSPACE_SIZE, dtype=torch.uint8, device=device
                        )
                    if self._allreduce:
                        self._reduced_routed = torch.empty(
                            (tokens, latent), dtype=torch.bfloat16, device=device
                        )
                    self._routed_push_stream = self._new_stream()
                    self._inputs_ready = torch.cuda.Event()
                    if not self._allreduce:
                        self._shared_push_stream = self._new_stream()
                    if self._ring:
                        if self._enable_chunking:
                            self._gather_streams = [self._new_stream()]
                            counts = {
                                name: len(self._parts)
                                for name in (
                                    "routed_ready",
                                    "shared_done",
                                    "output_ready",
                                )
                            }
                            counts["gather_done"] = 1
                            self._chunk_events = {
                                name: [torch.cuda.Event() for _ in range(count)]
                                for name, count in counts.items()
                            }
                        else:
                            self._routed_ready, self._shared_done = (
                                torch.cuda.Event(),
                                torch.cuda.Event(),
                            )
                    else:
                        if not self._allreduce:
                            self._routed_pushed, self._shared_retired = (
                                torch.cuda.Event(),
                                torch.cuda.Event(),
                            )
                            self._shared_retire_stream = self._new_stream()
                        self._gather_streams = [
                            self._new_stream()
                            for _ in ((0,) if self._allreduce else self._parts)
                        ]
                        counts = (
                            {
                                "routed_ready": len(self._parts),
                                "output_ready": len(self._parts),
                                "gather_done": 1,
                            }
                            if self._allreduce
                            else {
                                name: len(self._parts)
                                for name in (
                                    "shared_armed",
                                    "output_ready",
                                    "gather_done",
                                )
                            }
                        )
                        if self._separate_up_add and not self._allreduce:
                            counts["up_done"] = len(self._parts)
                            self._add_stream = self._new_stream()
                        self._chunk_events = {
                            name: [torch.cuda.Event() for _ in range(count)]
                            for name, count in counts.items()
                        }
                    events = (
                        self._inputs_ready,
                        self._routed_ready,
                        self._shared_done,
                        self._routed_pushed,
                        self._shared_retired,
                        *(
                            event
                            for event_group in self._chunk_events.values()
                            for event in event_group
                        ),
                    )
                    for event in events:
                        if event is not None:
                            event.record()
                    torch.cuda.current_stream(device).synchronize()
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
            agree(group, dict(phase="prefill buffers", parts=self._parts), error=error)
            if self._allreduce:
                for width in (latent, hidden):
                    self._channels.append(
                        AllReduceChannel(
                            group,
                            [(part, width) for part in dict.fromkeys(self._parts)],
                            device=device,
                        )
                    )
                self._routed_allreduce, self._output_allreduce = self._channels
            token_begin = local_begin = 0
            for num_tokens in self._parts:
                if self._allreduce:
                    self._token_chunks.append(
                        _AllReduceChunk(
                            token_begin,
                            num_tokens,
                            num_tokens,
                            self._normalized_routed[:num_tokens],
                            self._reduced_routed.narrow(0, token_begin, num_tokens),
                        )
                    )
                else:
                    channels = []
                    for width in (latent, hidden, hidden):
                        channel = (RingChannel if self._ring else DirectChannel)(
                            group, num_tokens * width, device=device
                        )
                        self._channels.append(channel)
                        channels.append(channel)
                    routed, shared, gather = channels
                    rows, ready, error = num_tokens // self.world_size, None, None
                    try:
                        if not self._ring:
                            shared.configure_pieces(
                                ceil_div(rows, self._shared_piece_rows)
                            )
                            if not self._separate_up_add:
                                ready = shared.ready_tensor()
                        routed_peer, shared_peer = (
                            routed.peer(rows, latent),
                            shared.peer(rows, hidden),
                        )
                    except Exception as exc:
                        error = f"{type(exc).__name__}: {exc}"
                    agree(
                        group,
                        dict(phase="prefill peer views", token_begin=token_begin),
                        error=error,
                    )
                    self._token_chunks.append(
                        _TokenChunk(
                            token_begin,
                            num_tokens,
                            rows,
                            self._normalized_routed[:rows],
                            routed,
                            routed_peer,
                            shared,
                            gather,
                            shared_peer,
                            ready,
                            None
                            if self._ring
                            else self._local_output.narrow(0, local_begin, rows),
                            self._projected_routed.narrow(0, local_begin, rows)
                            if self._separate_up_add
                            else None,
                        )
                    )
                    local_begin += rows
                token_begin += num_tokens
        except Exception:
            self.destroy()
            raise

    @property
    def closed(self):
        return self._closed

    @property
    def enable_chunking(self):
        return self._enable_chunking

    def _new_stream(self):
        handle = checked(
            cuda.cuStreamCreate(cuda.CUstream_flags.CU_STREAM_NON_BLOCKING)
        )
        self._owned_streams.append(handle)
        return torch.cuda.ExternalStream(int(handle), device=self.device)

    def _launch_grid(self, rows):
        return min(
            self._num_sms,
            ceil_div(rows, self._tile[0]) * ceil_div(self._shape[2], self._tile[1]),
        )

    def _prepare_up(self):
        if self._up_module is not None or self._norm is not None:
            return
        maximum_rows, latent = self._normalized_routed.shape
        hidden = self._shape[2]
        if self._allreduce:
            from flashinfer.norm import rmsnorm

            columns = hidden // self.world_size
            a = torch.zeros(
                (maximum_rows, latent), dtype=torch.bfloat16, device=self.device
            )
            normalized = torch.empty_like(a)
            gamma = torch.ones(latent, dtype=torch.bfloat16, device=self.device)
            weight = torch.zeros(
                (columns, latent), dtype=torch.bfloat16, device=self.device
            )
            shared = torch.zeros(
                (maximum_rows, hidden), dtype=torch.bfloat16, device=self.device
            )
            rmsnorm(a, gamma, out=normalized, eps=1e-5, enable_pdl=False)
            for rows in dict.fromkeys(
                chunk.local_num_tokens for chunk in self._token_chunks
            ):
                _local_up_add(
                    normalized[:rows], weight, shared[:rows], self.rank * columns
                )
            torch.cuda.current_stream(self.device).synchronize()
            self._norm = rmsnorm
        else:
            self._up_module, self._up_algos = prepare_up_algos(
                self.device,
                tuple(chunk.local_num_tokens for chunk in self._token_chunks),
                latent,
                hidden,
                torch.float32,
                self._up_workspace,
            )

    def prepare_binding(self, inputs):
        outputs, chunks, projection, error = (), {}, inputs.up_weight, None
        try:
            with torch.cuda.device(self.device):
                if self._allreduce:
                    columns = self._shape[2] // self.world_size
                    projection = inputs.up_weight.narrow(
                        0, self.rank * columns, columns
                    )
                if self._separate_up_add:
                    self._prepare_up()
                if self._ring:
                    outputs = tuple(
                        inputs.out.narrow(
                            0,
                            chunk.token_begin
                            + self._token_owner * chunk.local_num_tokens,
                            chunk.local_num_tokens,
                        )
                        for chunk in self._token_chunks
                    )
                for index, chunk in enumerate(self._token_chunks):
                    if self._allreduce:
                        continue
                    routed = inputs.routed_partial.narrow(
                        0, chunk.token_begin, chunk.num_tokens
                    )
                    shared = inputs.shared_partial.narrow(
                        0, chunk.token_begin, chunk.num_tokens
                    )
                    local_routed = routed.narrow(
                        0,
                        self._token_owner * chunk.local_num_tokens,
                        chunk.local_num_tokens,
                    )
                    local_shared = shared.narrow(
                        0,
                        self._token_owner * chunk.local_num_tokens,
                        chunk.local_num_tokens,
                    )
                    chunks[chunk.token_begin] = (
                        (routed, local_routed),
                        (shared, local_shared),
                    )
                    _compiled_add_rmsnorm(
                        local_routed,
                        chunk.routed_peer_partial,
                        inputs.norm_weight,
                        chunk.normalized_routed,
                        eps=inputs.eps,
                    )
                    target = outputs[index] if self._ring else chunk.local_output
                    if self._separate_up_add:
                        _compiled_shared_add(
                            chunk.projected_routed,
                            local_shared,
                            chunk.shared_peer_partial,
                            target,
                        )
                    else:
                        self._compiled_up_add(
                            chunk.normalized_routed,
                            inputs.up_weight,
                            local_shared,
                            chunk.shared_peer_partial,
                            chunk.shared_ready,
                            target,
                            grid=self._launch_grid(chunk.local_num_tokens),
                        )
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        agree(self.group, dict(phase="prepare prefill", eps=inputs.eps), error=error)
        return PrefillBinding(inputs, outputs, chunks, projection)

    def run(self, binding):
        _run_prefill(self, binding)

    def clear_stream_bindings(self):
        self._bound_stream = None
        for channel in self._channels:
            channel._clear_stream_bindings()

    def destroy(self):
        with torch.cuda.device(self.device):
            if self.closed:
                return
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "destroy prefill resources outside CUDA Graph capture"
                )
            self._failed = True
            error = None
            try:
                torch.cuda.synchronize(self.device)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
            agree(self.group, dict(phase="drain prefill"), error=error)
            while self._channels:
                self._channels[-1].destroy()
                self._channels.pop()
            error = None
            try:
                while self._owned_streams:
                    checked(cuda.cuStreamDestroy(self._owned_streams[-1]))
                    self._owned_streams.pop()
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
            agree(self.group, dict(phase="release prefill streams"), error=error)
            self._token_chunks.clear()
            self._chunk_events.clear()
            self._gather_streams.clear()
            self._up_algos.clear()
            self._normalized_routed = self._local_output = self._projected_routed = (
                self._reduced_routed
            ) = None
            self._up_module = self._up_workspace = self._norm = None
            self._routed_push_stream = self._shared_push_stream = (
                self._shared_retire_stream
            ) = self._add_stream = None
            self._inputs_ready = self._routed_ready = self._shared_done = (
                self._routed_pushed
            ) = self._shared_retired = None
            self._failed_inputs = self._bound_stream = None
            self._closed = True


@torch.no_grad()
def _local_up_add(normalized, weight, shared, column_offset):
    shared[:, column_offset : column_offset + weight.shape[0]].addmm_(
        normalized, weight.t()
    )


def _run_up(state, binding, chunk):
    run_up_projection(
        state._up_module,
        state._up_algos,
        chunk.normalized_routed,
        binding.projection_weight,
        chunk.projected_routed,
        state._up_workspace,
    )


def _routed_views(state, binding, chunk):
    return binding.chunk_inputs[chunk.token_begin][0]


def _shared_views(state, binding, chunk):
    return binding.chunk_inputs[chunk.token_begin][1]


def _run_separate_ring_tail(state, binding):
    ws = state
    chunk = ws._token_chunks[0]
    routed_input, local_routed = _routed_views(state, binding, chunk)
    shared_input, local_shared = _shared_views(state, binding, chunk)
    caller = torch.cuda.current_stream(ws.device)
    ws._inputs_ready.record(caller)
    with torch.cuda.stream(ws._routed_push_stream):
        ws._routed_push_stream.wait_event(ws._inputs_ready)
        if binding.inputs.routed_input_ready is not None:
            ws._routed_push_stream.wait_event(binding.inputs.routed_input_ready)
        chunk.routed_comm.push_partial(routed_input)
        ws._routed_ready.record()
    with torch.cuda.stream(ws._shared_push_stream):
        ws._shared_push_stream.wait_event(ws._inputs_ready)
        chunk.shared_comm.push_partial(shared_input)
        ws._shared_done.record()
    caller.wait_event(ws._routed_ready)
    add_rmsnorm_triton(
        local_routed,
        chunk.routed_peer_partial,
        binding.inputs.norm_weight,
        chunk.normalized_routed,
        eps=binding.inputs.eps,
    )
    _run_up(state, binding, chunk)
    caller.wait_event(ws._shared_done)
    shared_add_triton(
        chunk.projected_routed,
        local_shared,
        chunk.shared_peer_partial,
        binding.owned_outputs[0],
    )
    chunk.all_gather_comm.all_gather(binding.inputs.out)
    chunk.routed_comm.retire(routed_input)
    chunk.shared_comm.retire(shared_input)


def _run_ring_chunk_pipeline(state, binding):
    ws = state
    caller = torch.cuda.current_stream(ws.device)
    ws._inputs_ready.record(caller)
    with torch.cuda.stream(ws._routed_push_stream):
        ws._routed_push_stream.wait_event(ws._inputs_ready)
        if binding.inputs.routed_input_ready is not None:
            ws._routed_push_stream.wait_event(binding.inputs.routed_input_ready)
        for index, chunk in enumerate(ws._token_chunks):
            routed_input, _ = _routed_views(state, binding, chunk)
            chunk.routed_comm.push_partial(routed_input)
            ws._chunk_events["routed_ready"][index].record()
    with torch.cuda.stream(ws._shared_push_stream):
        ws._shared_push_stream.wait_event(ws._inputs_ready)
        for index, chunk in enumerate(ws._token_chunks):
            shared_input, _ = _shared_views(state, binding, chunk)
            chunk.shared_comm.push_partial(shared_input)
            ws._chunk_events["shared_done"][index].record()
    for index, chunk in enumerate(ws._token_chunks):
        routed_input, local_routed = _routed_views(state, binding, chunk)
        shared_input, local_shared = _shared_views(state, binding, chunk)
        output = binding.owned_outputs[index]
        caller.wait_event(ws._chunk_events["routed_ready"][index])
        add_rmsnorm_triton(
            local_routed,
            chunk.routed_peer_partial,
            binding.inputs.norm_weight,
            chunk.normalized_routed,
            eps=binding.inputs.eps,
        )
        _run_up(state, binding, chunk)
        caller.wait_event(ws._chunk_events["shared_done"][index])
        shared_add_triton(
            chunk.projected_routed, local_shared, chunk.shared_peer_partial, output
        )
        ws._chunk_events["output_ready"][index].record(caller)
        stream = ws._gather_streams[0]
        with torch.cuda.stream(stream):
            stream.wait_event(ws._chunk_events["output_ready"][index])
            chunk.all_gather_comm.all_gather(
                binding.inputs.out.narrow(0, chunk.token_begin, chunk.num_tokens)
            )
            stream.wait_event(ws._chunk_events["shared_done"][index])
            chunk.routed_comm.retire(routed_input)
            chunk.shared_comm.retire(shared_input)
    ws._chunk_events["gather_done"][0].record(ws._gather_streams[0])
    caller.wait_event(ws._chunk_events["gather_done"][0])


def _push_shared_chunks(state, binding):
    ws = state
    with torch.cuda.stream(ws._shared_push_stream):
        ws._shared_push_stream.wait_event(ws._inputs_ready)
        for index, chunk in enumerate(ws._token_chunks):
            shared_input, _ = _shared_views(state, binding, chunk)
            chunk.shared_comm.push_shared(shared_input, ws._shared_piece_rows)
            ws._chunk_events["shared_armed"][index].record()


def _finish_direct_chunk(state, binding, index, chunk):
    ws = state
    with torch.cuda.stream(ws._gather_streams[index]):
        ws._gather_streams[index].wait_event(ws._chunk_events["output_ready"][index])
        chunk.all_gather_comm.all_gather(
            chunk.local_output,
            binding.inputs.out.narrow(0, chunk.token_begin, chunk.num_tokens),
        )
        ws._chunk_events["gather_done"][index].record()
    with torch.cuda.stream(ws._shared_retire_stream):
        ws._shared_retire_stream.wait_event(ws._chunk_events["output_ready"][index])
        shared_input, _ = _shared_views(state, binding, chunk)
        chunk.shared_comm.retire_shared(shared_input)


def _join_direct_pipeline(state, binding):
    ws = state
    ws._shared_retired.record(ws._shared_retire_stream)
    caller = torch.cuda.current_stream(ws.device)
    for event in (*ws._chunk_events["gather_done"], ws._shared_retired):
        caller.wait_event(event)


def _run_chunk_pipeline(state, binding):
    ws = state
    caller = torch.cuda.current_stream(ws.device)
    _push_shared_chunks(state, binding)
    if binding.inputs.routed_input_ready is not None:
        caller.wait_event(binding.inputs.routed_input_ready)
    for index, chunk in enumerate(ws._token_chunks):
        routed_input, local_routed = _routed_views(state, binding, chunk)
        _, local_shared = _shared_views(state, binding, chunk)
        chunk.routed_comm.wait_routed_ready(routed_input)
        add_rmsnorm_triton(
            local_routed,
            chunk.routed_peer_partial,
            binding.inputs.norm_weight,
            chunk.normalized_routed,
            eps=binding.inputs.eps,
        )
        chunk.routed_comm.consumed(routed_input)
        caller.wait_event(ws._chunk_events["shared_armed"][index])
        ws._up_add(
            chunk.normalized_routed,
            binding.inputs.up_weight,
            local_shared,
            chunk.shared_peer_partial,
            chunk.shared_ready,
            chunk.local_output,
            grid=ws._launch_grid(chunk.local_num_tokens),
        )
        ws._chunk_events["output_ready"][index].record()
        _finish_direct_chunk(state, binding, index, chunk)
    _join_direct_pipeline(state, binding)


def _run_separate_direct_tail(state, binding):
    ws = state
    caller = torch.cuda.current_stream(ws.device)
    _push_shared_chunks(state, binding)
    if binding.inputs.routed_input_ready is not None:
        caller.wait_event(binding.inputs.routed_input_ready)
    for index, chunk in enumerate(ws._token_chunks):
        routed_input, local_routed = _routed_views(state, binding, chunk)
        shared_input, local_shared = _shared_views(state, binding, chunk)
        chunk.routed_comm.wait_routed_ready(routed_input)
        add_rmsnorm_triton(
            local_routed,
            chunk.routed_peer_partial,
            binding.inputs.norm_weight,
            chunk.normalized_routed,
            eps=binding.inputs.eps,
        )
        chunk.routed_comm.consumed(routed_input)
        _run_up(state, binding, chunk)
        ws._chunk_events["up_done"][index].record()
        with torch.cuda.stream(ws._add_stream):
            ws._add_stream.wait_event(ws._chunk_events["up_done"][index])
            ws._add_stream.wait_event(ws._chunk_events["shared_armed"][index])
            for piece in range(ceil_div(chunk.local_num_tokens, ws._shared_piece_rows)):
                chunk.shared_comm.wait_shared_ready(shared_input, piece)
            shared_add_triton(
                chunk.projected_routed,
                local_shared,
                chunk.shared_peer_partial,
                chunk.local_output,
            )
            ws._chunk_events["output_ready"][index].record()
        _finish_direct_chunk(state, binding, index, chunk)
    _join_direct_pipeline(state, binding)


def _run_allreduce_tail(state, binding):
    ws = state
    caller = torch.cuda.current_stream(ws.device)
    ws._inputs_ready.record(caller)
    with torch.cuda.stream(ws._routed_push_stream):
        ws._routed_push_stream.wait_event(ws._inputs_ready)
        if binding.inputs.routed_input_ready is not None:
            ws._routed_push_stream.wait_event(binding.inputs.routed_input_ready)
        for index, chunk in enumerate(ws._token_chunks):
            routed_input = binding.inputs.routed_partial.narrow(
                0, chunk.token_begin, chunk.num_tokens
            )
            ws._routed_allreduce.all_reduce(routed_input, chunk.reduced_routed)
            ws._chunk_events["routed_ready"][index].record()
    for index, chunk in enumerate(ws._token_chunks):
        caller.wait_event(ws._chunk_events["routed_ready"][index])
        ws._norm(
            chunk.reduced_routed,
            binding.inputs.norm_weight,
            eps=binding.inputs.eps,
            out=chunk.normalized_routed,
            enable_pdl=False,
        )
        _local_up_add(
            chunk.normalized_routed,
            binding.projection_weight,
            binding.inputs.shared_partial.narrow(
                0, chunk.token_begin, chunk.num_tokens
            ),
            ws.rank * binding.projection_weight.shape[0],
        )
        ws._chunk_events["output_ready"][index].record()
        stream = ws._gather_streams[0]
        with torch.cuda.stream(stream):
            stream.wait_event(ws._chunk_events["output_ready"][index])
            ws._output_allreduce.all_reduce(
                binding.inputs.shared_partial.narrow(
                    0, chunk.token_begin, chunk.num_tokens
                ),
                binding.inputs.out.narrow(0, chunk.token_begin, chunk.num_tokens),
            )
    ws._chunk_events["gather_done"][0].record(ws._gather_streams[0])
    caller.wait_event(ws._chunk_events["gather_done"][0])


def _run_prefill(state, binding):
    ws = state
    caller = torch.cuda.current_stream(ws.device)
    if ws._allreduce:
        _run_allreduce_tail(state, binding)
    elif ws._ring:
        if ws.enable_chunking:
            _run_ring_chunk_pipeline(state, binding)
        else:
            _run_separate_ring_tail(state, binding)
    else:
        ws._inputs_ready.record(caller)
        with torch.cuda.stream(ws._routed_push_stream):
            ws._routed_push_stream.wait_event(ws._inputs_ready)
            if binding.inputs.routed_input_ready is not None:
                ws._routed_push_stream.wait_event(binding.inputs.routed_input_ready)
            for chunk in ws._token_chunks:
                routed_input, _ = _routed_views(state, binding, chunk)
                chunk.routed_comm.push_routed(routed_input)
            ws._routed_pushed.record()
        if ws._separate_up_add:
            _run_separate_direct_tail(state, binding)
        else:
            _run_chunk_pipeline(state, binding)
        caller.wait_event(ws._routed_pushed)
        for chunk in ws._token_chunks:
            routed_input, _ = _routed_views(state, binding, chunk)
            chunk.routed_comm.retire(routed_input)
