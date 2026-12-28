# SPDX-License-Identifier: Apache-2.0
"""SM120 Q64 preparation that writes the validated compact K64 format directly."""

from collections.abc import Callable

import torch

from flashinfer.experimental.deco_bsa_q64._shared.constants import TENSOR_ALIGNMENT
from flashinfer.experimental.deco_bsa_q64._shared.constants import HEAD_DIM
from flashinfer.experimental.deco_bsa_q64._shared.inputs import sample_rows
from flashinfer.experimental.deco_bsa_q64._shared.runtime import (
    carve,
    num_sms,
    workspace_bytes,
)
from .layout import K_BYTES, V_PAYLOAD_BYTES, fp8_layout
from .layout import HOST_BUFFERS, MIN_SCORE_LOG2

from .v_pass import V_THREADS, basis_kernel, v_kernel
from . import v_pass_t800

from . import chain
from .finish_basis import BASIS_STRIDE

_host = chain.make_host(basis_kernel, v_kernel, V_THREADS, 4, compact_k64=True)
_compiled: dict[tuple[int | None, bool, bool], Callable[..., object]] = {}
_uncentered_host = chain.make_host(
    v_pass_t800.basis_kernel,
    v_pass_t800.v_kernel,
    v_pass_t800.V_THREADS,
    4,
    compact_k64=True,
)
_uncentered_compiled: dict[tuple[int | None, bool, bool], Callable[..., object]] = {}


def input_view(tensor):
    """Accept BF16 QKV rows with aligned, nonoverlapping token and head pitches."""
    if (
        tensor.ndim != 4
        or tensor.dtype != torch.bfloat16
        or tensor.shape[-1] != HEAD_DIM
    ):
        return False
    batch, tokens, heads, _ = tensor.shape
    batch_pitch, token_pitch, head_pitch, channels = tensor.stride()
    alignment = TENSOR_ALIGNMENT // tensor.element_size()
    return (
        channels == 1
        and head_pitch >= HEAD_DIM
        and token_pitch >= (heads - 1) * head_pitch + HEAD_DIM
        and token_pitch % alignment == 0
        and head_pitch % alignment == 0
        and (batch == 1 or batch_pitch == tokens * token_pitch)
        and tensor.data_ptr() % TENSOR_ALIGNMENT == 0
    )


class CompactPrep:
    """Allocate a reusable workspace for one finite, full-length SM120 MHA shape."""

    def __init__(self, q, k, v, *, valid_tokens=None, skip_v_mean_compensation=False):
        shape, device = q.shape, q.device
        if not all(
            t.shape == shape and t.device == device and input_view(t) for t in (q, k, v)
        ):
            raise ValueError("DeCo requires aligned BF16 MHA views on one device")
        b, s, h, _ = shape
        if s < 128 or s % 128:
            raise ValueError("compact Q64 requires a sequence length divisible by 128")
        layout = fp8_layout(b, s, h, num_sms(device))
        layout["k4"] = (torch.uint8, (b, h, s // 64, K_BYTES))
        layout["v8"] = (torch.uint8, (b, h, s // 64, V_PAYLOAD_BYTES))
        layout["basis_scratch"] = (torch.uint8, (b * h * BASIS_STRIDE,))
        layout["gram_scratch"] = (torch.float32, (b * h, 2, HEAD_DIM, HEAD_DIM))
        del layout["k_sf"]
        del layout["v_mean"]
        workspace = torch.empty(
            workspace_bytes(layout), dtype=torch.uint8, device=device
        )
        self.buffers = carve(workspace, layout)
        self._basis_scratch = self.buffers.pop("basis_scratch")
        self._gram_scratch = self.buffers.pop("gram_scratch")
        # Both preparation launches write disjoint regions of the same compact tile.
        # The frozen Q64 launch ABI still accepts this pointer although it only reads k4.
        self.buffers["k_sf"] = self.buffers["k4"]
        self.buffers["v_mean"] = self.buffers["v8"]
        if valid_tokens is None:
            valid_tokens = s
        if not 0 < valid_tokens <= s:
            raise ValueError("valid_tokens must be in (0, padded length]")
        self.lens = (
            None
            if valid_tokens == s
            else torch.full((b,), valid_tokens, device=device, dtype=torch.int32)
        )
        self.rows = sample_rows(valid_tokens, device)
        self.qkv = q, k, v
        self._host = _uncentered_host if skip_v_mean_compensation else _host
        self._compiled = _uncentered_compiled if skip_v_mean_compensation else _compiled

    def run(self):
        buffers = self.buffers
        chain.run(
            self._host,
            self._compiled,
            HOST_BUFFERS,
            MIN_SCORE_LOG2,
            *self.qkv,
            self.rows,
            buffers,
            lens=self.lens,
            basis_scratch=self._basis_scratch,
            gram_scratch=self._gram_scratch,
        )
        return buffers
