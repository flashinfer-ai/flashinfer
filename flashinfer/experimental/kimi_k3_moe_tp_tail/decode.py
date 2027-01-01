# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Whole-batch small-token Kimi-K3 TP tail execution."""

from dataclasses import dataclass

import torch
from flashinfer.gemm.gemm_base import DEFAULT_WORKSPACE_SIZE
from flashinfer.norm import rmsnorm
from cuda.bindings import driver as cuda

from .latent_up import prepare_up_algos, run_up_projection
from .tp_comm import AllReduceChannel, agree, checked


@dataclass(frozen=True)
class DecodeBinding:
    inputs: object


class DecodeState:
    def __init__(self, group, shape, device):
        self.group, self._shape, self.device = group, shape, device
        self._closed = self._failed = False
        self._bound_stream = self._failed_inputs = None
        self._channels = []
        self._up_module = None
        self._shared_stream = self._shared_handle = None
        self._up_algos = {}
        tokens, latent, hidden = shape
        try:
            error = None
            try:
                with torch.cuda.device(device):
                    self._reduced_routed = torch.empty(
                        (tokens, latent), dtype=torch.bfloat16, device=device
                    )
                    self._normalized_routed = torch.empty_like(self._reduced_routed)
                    self._shared_reduced = torch.empty(
                        (tokens, hidden), dtype=torch.bfloat16, device=device
                    )
                    self._up_workspace = torch.empty(
                        DEFAULT_WORKSPACE_SIZE, dtype=torch.uint8, device=device
                    )
                    self._shared_handle = checked(
                        cuda.cuStreamCreate(cuda.CUstream_flags.CU_STREAM_NON_BLOCKING)
                    )
                    self._shared_stream = torch.cuda.ExternalStream(
                        int(self._shared_handle), device=device
                    )
                    self._norm_done, self._shared_done = (
                        torch.cuda.Event(),
                        torch.cuda.Event(),
                    )
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
            agree(group, dict(phase="decode buffers"), error=error)
            for width in (latent, hidden):
                channel = AllReduceChannel(
                    group, [(tokens, width)], device=device, sm_only=True
                )
                self._channels.append(channel)
            self._routed_ar, self._shared_ar = self._channels
        except Exception:
            self.destroy()
            raise

    @property
    def closed(self):
        return self._closed

    def prepare_binding(self, inputs):
        if self._up_module is None:
            error = None
            try:
                with torch.cuda.device(self.device):
                    self._prepare_up()
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
            agree(self.group, dict(phase="prepare decode"), error=error)
        return DecodeBinding(inputs)

    def _prepare_up(self):
        tokens, latent, hidden = self._shape
        self._up_module, self._up_algos = prepare_up_algos(
            self.device, (tokens,), latent, hidden, torch.bfloat16, self._up_workspace
        )
        rmsnorm(
            torch.zeros_like(self._reduced_routed),
            torch.ones(latent, dtype=torch.bfloat16, device=self.device),
            out=self._normalized_routed,
            eps=1e-5,
            enable_pdl=False,
        )
        self._norm_done.record()
        self._shared_done.record()
        torch.cuda.current_stream(self.device).synchronize()

    @torch.no_grad()
    def run(self, binding):
        inputs = binding.inputs
        caller = torch.cuda.current_stream(self.device)
        if inputs.routed_input_ready is not None:
            caller.wait_event(inputs.routed_input_ready)
        self._routed_ar.all_reduce(inputs.routed_partial, self._reduced_routed)
        rmsnorm(
            self._reduced_routed,
            inputs.norm_weight,
            eps=inputs.eps,
            out=self._normalized_routed,
            enable_pdl=False,
        )
        self._norm_done.record(caller)
        with torch.cuda.stream(self._shared_stream):
            self._shared_stream.wait_event(self._norm_done)
            self._shared_ar.all_reduce(inputs.shared_partial, self._shared_reduced)
            self._shared_done.record()
        try:
            run_up_projection(
                self._up_module,
                self._up_algos,
                self._normalized_routed,
                inputs.up_weight,
                inputs.out,
                self._up_workspace,
            )
        finally:
            caller.wait_event(self._shared_done)
        inputs.out.add_(self._shared_reduced)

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
                    "destroy decode resources outside CUDA Graph capture"
                )
            self._failed = True
            error = None
            try:
                torch.cuda.synchronize(self.device)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
            agree(self.group, dict(phase="drain decode"), error=error)
            while self._channels:
                self._channels[-1].destroy()
                self._channels.pop()
            error = None
            try:
                if self._shared_handle is not None:
                    checked(cuda.cuStreamDestroy(self._shared_handle))
                    self._shared_stream = self._shared_handle = None
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
            agree(self.group, dict(phase="release decode stream"), error=error)
            self._up_algos.clear()
            self._up_module = self._up_workspace = None
            self._norm_done = self._shared_done = None
            self._reduced_routed = self._normalized_routed = self._shared_reduced = None
            self._bound_stream = self._failed_inputs = None
            self._closed = True
