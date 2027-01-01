# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""The cutedsl runner: a plan's checked inputs bound to ``gdn.CuteDslGdn`` (the BA-projection kernel) or, for a
``ba_input`` plan, ``gdn.CuteDslGdnBaInput`` (b and a precomputed).

Both compile per binding (conv / SSM pool strides, parameter dtypes, the output dtype: BF16 or FP8) and launch with the
batch size as a runtime value; plans of one device, epsilon, output gate, geometry and input form share one instance
and its compiled kernels. Each runner (each plan) owns its q / k history tickets, so runs of different plans may
overlap on different streams.
"""

from __future__ import annotations

import threading
from typing import Dict

import torch

from ...api import Qwen35GdnInputs, Qwen35GdnPlanSpec
from . import admission
from .gdn import (
    HEAD_DIM,
    MAX_TOKENS,
    NUM_HEADS_QK,
    CONV_WIDTH,
    BA_STEP_ELEMENTS,
    TICKETS,
    CONV_STATE_LEN,
    CuteDslGdn,
    CuteDslGdnBaInput,
)

_KERNELS: Dict[tuple, CuteDslGdn] = {}
_KERNELS_LOCK = threading.Lock()


def _kernel(spec: Qwen35GdnPlanSpec) -> CuteDslGdn:
    g = spec.geometry
    sigmoid_gate = g.output_gate == "sigmoid"
    if spec.ba_input:
        key: tuple = (spec.device, g.norm_eps, sigmoid_gate, g.num_v_heads, "ba_input")
    else:
        key = (spec.device, g.norm_eps, sigmoid_gate, g.num_v_heads, g.d_model)
    with _KERNELS_LOCK:
        if key not in _KERNELS:
            if spec.ba_input:
                _KERNELS[key] = CuteDslGdnBaInput(
                    spec.device, g.norm_eps, g.num_v_heads, sigmoid_gate=sigmoid_gate
                )
            else:
                _KERNELS[key] = CuteDslGdn(
                    spec.device,
                    g.norm_eps,
                    g.num_v_heads,
                    g.d_model,
                    sigmoid_gate=sigmoid_gate,
                )
        return _KERNELS[key]


class CuteDslDecodeRunner:
    def __init__(self, spec: Qwen35GdnPlanSpec):
        self.spec = spec
        self.kernel = _kernel(spec)
        # this plan's q / k history tickets: 0 between its runs (each run takes exactly R per live (token, qk_head))
        self.tickets = torch.zeros(TICKETS, dtype=torch.int32, device=spec.device)

    def _args(self, x: Qwen35GdnInputs) -> tuple:
        if x.out_bf16 is not None:
            raise NotImplementedError(
                "cutedsl writes one output: pass a BF16 out for the normed value instead of out_bf16"
            )
        ba_operands = (x.ba,) if self.spec.ba_input else (x.hidden, x.ba_weight)
        for name, operand in (("qkv", x.qkv), ("z", x.z), ("ba", x.ba)):
            # a broadcast row (stride 0) would compile under the key of a dense binding
            if operand is not None and operand.stride(0) == 0:
                raise NotImplementedError(
                    f"cutedsl: {name} needs a nonzero row stride, got strides {list(operand.stride())}"
                )
        return (
            x.qkv,
            x.z,
            *ba_operands,
            x.conv_state,
            x.conv_weight,
            x.ssm_state,
            x.state_indices,
            x.A_log,
            x.dt_bias,
            x.norm_weight,
            x.out_scale,
            x.out,
            self.tickets,
        )

    def prepare(self, inputs: Qwen35GdnInputs) -> None:
        self.kernel.compile(*self._args(inputs))

    def run(self, inputs: Qwen35GdnInputs) -> None:
        self.kernel(*self._args(inputs))


def _check_mirrored() -> None:
    """The rules ``admission`` mirrors, re-read from the kernel module: a drift fails the plan, loudly."""
    mirrored = {
        "MAX_TOKENS": (MAX_TOKENS, admission.DECODE_MAX_BATCH_SIZE),
        "NUM_HEADS_QK": (NUM_HEADS_QK, admission.FIXED_GEOMETRY["num_k_heads"]),
        "HEAD_DIM": (HEAD_DIM, admission.FIXED_GEOMETRY["head_k_dim"]),
        "CONV_WIDTH": (CONV_WIDTH, admission.FIXED_GEOMETRY["conv_kernel"]),
        "BA_STEP_ELEMENTS": (BA_STEP_ELEMENTS, admission.D_MODEL_MULTIPLE),
        "CONV_STATE_LEN": (CONV_STATE_LEN, admission.CONV_STATE_LEN),
    }
    for name, (kernel_value, admission_value) in mirrored.items():
        if kernel_value != admission_value:
            raise RuntimeError(
                f"cutedsl admission mirrors {name}={admission_value}, the kernel has {kernel_value}"
            )


def build(spec: Qwen35GdnPlanSpec):
    """The cutedsl ``build_fn``."""
    if spec.device.type != "cuda":
        raise NotImplementedError("cutedsl runs on CUDA devices")
    if spec.form != "decode":
        raise NotImplementedError("cutedsl serves the decode form only")
    _check_mirrored()
    with torch.cuda.device(spec.device):
        return CuteDslDecodeRunner(spec)
