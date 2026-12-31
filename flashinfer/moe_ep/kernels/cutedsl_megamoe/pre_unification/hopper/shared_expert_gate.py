# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Reference/framework wiring for a sigmoid-gated shared expert.

These are explicit public tensor operations, not fused device kernels. The
persistent MLP consumes dS; its final reducer accepts the gate's dX separately.
"""
import torch
import torch.nn.functional as F


def shared_gate_forward(x, weight):
    """Return one sigmoid gate per token, preserving the linear output dtype."""
    if weight.shape != (1, x.shape[-1]):
        raise ValueError('The shared gate weight must have shape (1, hidden)')
    return torch.sigmoid(F.linear(x, weight)).reshape(-1)


def shared_gate_backward(grad_output, shared_mlp_output, gate, weight, *, x=None):
    """Exact PyTorch dtype boundaries for dS, gate dX and optional gate dW.

    The broadcast-multiply backward rounds its elementwise products to the
    operand dtype before sum-to-size. sigmoid_backward uses ATen opmath, and
    the linear backward is a separate GEMM. This does not change routed dY.
    """
    gate_column = gate.reshape(-1, 1)
    grad_mlp = grad_output * gate_column
    grad_gate = (grad_output * shared_mlp_output).sum(-1, keepdim=True)
    grad_logit = torch.ops.aten.sigmoid_backward(grad_gate, gate_column)
    grad_input = grad_logit @ weight
    grad_weight = grad_logit.t() @ x if x is not None else None
    return grad_mlp, grad_input, grad_weight
