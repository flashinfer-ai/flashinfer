# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Gate/up weight layouts of the multi-head latent MoE expert kernels.

The checkpoint stores, for every flattened (head, expert) group, ``W_gate``/``W_up`` as ``[D, I]`` and ``W_down`` as
``[I, D]`` (``y = x @ W``). The kernels want the gate and up columns of one intermediate unit in the same thread:

- chunked (SM120): the ``I`` units are cut into chunks of ``chunk`` units, every chunk ``[gate chunk | up chunk]``, so that
  the SwiGLU output keeps the accumulator-fragment layout the FC2 MMA consumes (:func:`chunk_gate_up`);
- interleaved (SM100): column ``2j`` is gate unit ``j`` and ``2j + 1`` up unit ``j``, so one thread's TMEM load holds both
  (:func:`interleave_gate_up`).

Both return ``[G, D, 2*I]`` with the same dtype; they are pure permutations of columns.
"""

import torch


def _check(w_gate: torch.Tensor, w_up: torch.Tensor) -> None:
    if w_gate.shape != w_up.shape or w_gate.ndim != 3:
        raise ValueError("w_gate and w_up must both be [G, D, I]")


def interleave_gate_up(w_gate: torch.Tensor, w_up: torch.Tensor) -> torch.Tensor:
    _check(w_gate, w_up)
    g, d, i = w_gate.shape
    return torch.stack((w_gate, w_up), dim=-1).reshape(g, d, 2 * i)


def deinterleave_gate_up(w13: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    g, d, two_i = w13.shape
    pairs = w13.reshape(g, d, two_i // 2, 2)
    return pairs[..., 0].contiguous(), pairs[..., 1].contiguous()


def chunk_gate_up(w_gate: torch.Tensor, w_up: torch.Tensor, chunk: int) -> torch.Tensor:
    _check(w_gate, w_up)
    g, d, i = w_gate.shape
    if i % chunk:
        raise ValueError(f"intermediate size {i} must be a multiple of chunk {chunk}")
    gate = w_gate.reshape(g, d, i // chunk, chunk)
    up = w_up.reshape(g, d, i // chunk, chunk)
    return torch.cat((gate, up), dim=-1).reshape(g, d, 2 * i)


def unchunk_gate_up(w13: torch.Tensor, chunk: int) -> tuple[torch.Tensor, torch.Tensor]:
    g, d, two_i = w13.shape
    if (two_i // 2) % chunk:
        raise ValueError("2*I must be a multiple of 2*chunk")
    blocks = w13.reshape(g, d, two_i // (2 * chunk), 2 * chunk)
    gate = blocks[..., :chunk].reshape(g, d, two_i // 2)
    up = blocks[..., chunk:].reshape(g, d, two_i // 2)
    return gate.contiguous(), up.contiguous()


# Both the trace schema and runtime validation consume these physical layouts.
# Scaled dot products group 128 rows of scales into 32 x 4 x 4 byte tiles.
def quantized_layout(backend, precision, *, gate_bound=False, heads=2):
    """Yield (name, physical shape, dtype) in prepared tensor order."""
    if isinstance(heads, bool) or not isinstance(heads, int) or heads < 1:
        raise ValueError(f"heads must be a positive int, got {heads!r}")
    groups, dim, inter = heads * 256, 512, 2048
    projections = (("gate_up", 2 * inter, dim), ("down", dim, inter))
    if precision == "fp8":
        for name, rows, width in projections:
            yield name, (groups, rows, width), torch.float8_e4m3fn
        for name, rows, _ in projections:
            shape = (groups,) if backend == "sm100" else (groups, rows)
            yield name + "_scales", shape, torch.float32
        if backend == "sm120" and gate_bound:
            yield "gate_bound", (groups,), torch.float32
        return
    if precision == "nvfp4":
        pack, block, code, scale = 2, 16, torch.uint8, torch.float8_e4m3fn
    elif precision == "mxfp8":
        pack, block, code, scale = 1, 32, torch.float8_e4m3fn, torch.uint8
    else:
        raise ValueError(f"unsupported quantized layout {precision!r}")
    for name, rows, width in projections:
        yield name + "_codes", (groups * rows, width // pack), code
        yield (
            name + "_scales",
            (groups * rows // 128, width // (block * 4), 32, 4, 4),
            scale,
        )
    if precision == "nvfp4":
        yield "gate_bound", (1,), torch.float32
