# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""``rmsnorm(..., batch_invariant=True)``: the cuDNN Frontend's batch-invariant RMSNorm.

The class is the frontend's ``batch_invariant_rmsnorm`` engine, which serves RMSNorm forward graphs that select the
``BATCH_INVARIANT`` numerical note on SM100 / SM103 / SM107. A row's output depends only on the row, the weight,
epsilon, the hidden size and the dtypes: FP32 arithmetic with round-to-nearest-even and no flush to zero, with the sum
of squares in an order fixed by the hidden size and the input dtype. :func:`class_name` names the class of a row
(``rmsnorm.bi.v1[bf16,H=4096,V=8,L=128]``).

One graph serves every row count of an operand layout: it is built with ``is_override_shape_enabled=True``, so its plan
compiles every placement the engine may pick for the class, and each call passes its row axes as shape overrides. A new
batch size neither builds a graph nor compiles a kernel, inside a CUDA-graph capture too. Graphs are keyed by the
device, the dtypes, the rank, the hidden size, the compiled head count and the launch with PDL, and live for the
process, so a captured launch never outlives its plan.

What the installed frontend serves (probed, not read from its version):

- ``nvidia-cudnn-frontend >= 1.34``: rows at one row stride (2-D rows, slices of wider rows, and ``[tokens, heads,
  hidden]`` views whose heads continue the token), into an ``out`` disjoint from ``input``.
- ``>= 1.35``: also the per-head views of a fused QKV projection (rows at a token stride and a head stride), and
  ``out`` being ``input`` (in place).
- A frontend whose ``rmsnorm`` takes ``enable_pdl`` launches with programmatic dependent launch as ``enable_pdl``
  asks; an older one launches plainly. The bits are the same either way.
"""

from __future__ import annotations

import functools
import importlib.util
from typing import Any, NamedTuple, Optional

import torch

from ..batch_invariant.support import check_device, unsupported

#: The class family, as the errors and the registry name it.
CLASS = "rmsnorm.bi"
#: The compute capabilities the cuDNN Frontend engine serves.
ARCHS = ((10, 0), (10, 3), (10, 7))
_ENGINE = "batch_invariant_rmsnorm"
_MIN_FRONTEND = "nvidia-cudnn-frontend >= 1.34 (the batch_invariant_rmsnorm engine)"
_TAGS = {torch.bfloat16: "bf16", torch.float16: "fp16", torch.float32: "fp32"}

# Operand uids, in the order a call binds them.
_X, _W, _EPS, _Y = range(1, 5)
#: What a declined call adds to the frontend's reason, for the layouts a newer frontend serves.
_HEADS_HINT = "; nvidia-cudnn-frontend >= 1.35 serves the per-head views of a fused projection (rows at a token and a head stride)"
_IN_PLACE_HINT = "; nvidia-cudnn-frontend >= 1.35 serves out being input (in place)"


def _declined(reason: object, hint: str = "") -> Exception:
    return unsupported(
        CLASS,
        f"this call (the cuDNN Frontend's {_ENGINE} engine declined it: {reason}){hint}",
        f"the inputs {_ENGINE} serves",
    )


class _Frontend(NamedTuple):
    """The cuDNN Frontend module and what its graph API takes."""

    cudnn: Any  # the cudnn module
    pdl: bool  # its rmsnorm node takes enable_pdl


def _takes_pdl(cudnn) -> bool:
    """Whether the frontend's ``rmsnorm`` takes ``enable_pdl``: a frontend that does not raises ``TypeError`` naming
    it when the node is declared (no build, no device)."""
    g = cudnn.pygraph()
    t = functools.partial(
        g.tensor, dim=[1, 1], stride=[1, 1], data_type=cudnn.data_type.FLOAT
    )
    try:
        g.rmsnorm(
            norm_forward_phase=cudnn.norm_forward_phase.INFERENCE,
            input=t(),
            scale=t(),
            bias=None,
            epsilon=t(is_pass_by_value=True),
            enable_pdl=True,
        )
    except TypeError as exc:
        if "enable_pdl" in str(exc):
            return False
        raise
    return True


@functools.cache
def _frontend() -> _Frontend:
    """The cuDNN Frontend, once it is known to ship the engine (a failed check is not cached)."""
    try:
        import cudnn
    except (ImportError, OSError) as exc:
        raise unsupported(
            CLASS, "an environment without the cuDNN Frontend", _MIN_FRONTEND
        ) from exc
    if not hasattr(
        getattr(cudnn, "numerical_note", None), "BATCH_INVARIANT"
    ) or not importlib.util.find_spec("cudnn.norm.batch_invariant"):
        raise unsupported(
            CLASS,
            f"cuDNN Frontend {getattr(cudnn, '__version__', '?')}, which lacks the {_ENGINE} engine",
            _MIN_FRONTEND,
        )
    return _Frontend(cudnn, _takes_pdl(cudnn))


def class_name(hidden: int, dtype: torch.dtype) -> str:
    """The cuDNN Frontend's name of the class of a row of ``hidden`` elements of the input ``dtype`` (bf16, fp16 or
    fp32), e.g. ``rmsnorm.bi.v1[bf16,H=4096,V=8,L=128]``. The name fixes the granule ``V`` and the lane count ``L`` of
    the sum of squares, hence every bit of the row's output for given values."""
    if dtype not in _TAGS:
        raise unsupported(CLASS, f"input dtype {dtype}", " or ".join(map(str, _TAGS)))
    _frontend()
    from cudnn.norm.batch_invariant import class_for

    try:
        return class_for(int(hidden), _TAGS[dtype]).name
    except NotImplementedError as exc:
        raise _declined(exc) from exc


# ---------------------------------------------------------------------------
# Graphs
# ---------------------------------------------------------------------------


class _Spec(NamedTuple):
    """Everything a graph is built for; one graph per spec, for the process."""

    device: torch.device
    x_dtype: torch.dtype
    w_dtype: torch.dtype
    y_dtype: torch.dtype
    rank: int
    hidden: int
    heads: int  # rows per token the engine compiles (1: rows at one stride)
    pdl: bool


def _cudnn_type(cudnn, dtype: torch.dtype):
    dt = cudnn.data_type
    return {
        torch.bfloat16: dt.BFLOAT16,
        torch.float16: dt.HALF,
        torch.float32: dt.FLOAT,
    }[dtype]


@functools.lru_cache(maxsize=None)
def _graph(spec: _Spec):
    """The override-shape graph of ``spec``, declared for one token. With ``heads > 1`` the declared token stride does
    not continue the heads, so the engine compiles that head count; every call overrides the row axes."""
    fe = _frontend()
    cudnn = fe.cudnn
    fp32 = cudnn.data_type.FLOAT
    hidden, heads = spec.hidden, spec.heads
    if spec.rank == 2:
        dims, strides = [1, hidden], [hidden, 1]
    else:
        dims, strides = [1, heads, hidden], [(heads + 1) * hidden, hidden, 1]
    ones = [1] * spec.rank
    g = cudnn.pygraph(
        intermediate_data_type=fp32,
        compute_data_type=fp32,
        is_override_shape_enabled=True,
    )
    x = g.tensor(
        dim=dims,
        stride=strides,
        data_type=_cudnn_type(cudnn, spec.x_dtype),
        uid=_X,
        name="input",
    )
    w = g.tensor(
        dim=ones[:-1] + [hidden],
        stride=[hidden] * (spec.rank - 1) + [1],
        data_type=_cudnn_type(cudnn, spec.w_dtype),
        uid=_W,
        name="weight",
    )
    eps = g.tensor(
        dim=ones,
        stride=ones,
        data_type=fp32,
        is_pass_by_value=True,
        uid=_EPS,
        name="eps",
    )
    pdl = dict(enable_pdl=True) if spec.pdl else {}
    y, _ = g.rmsnorm(
        norm_forward_phase=cudnn.norm_forward_phase.INFERENCE,
        input=x,
        scale=w,
        bias=None,
        epsilon=eps,
        **pdl,
    )
    y.set_output(True).set_data_type(_cudnn_type(cudnn, spec.y_dtype)).set_dim(
        dims
    ).set_stride(strides).set_uid(_Y)
    g.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    try:
        with torch.cuda.device(spec.device):
            g.build([cudnn.heur_mode.A])
    except (cudnn.cudnnGraphNotSupportedError, NotImplementedError) as exc:
        raise _declined(exc, _HEADS_HINT if heads > 1 else "") from exc
    engine = g.selected_engine
    if engine is None or engine.name != _ENGINE:
        raise _declined(
            f"the BATCH_INVARIANT note selected {engine and engine.name!r}, not {_ENGINE}"
        )
    return g


@functools.lru_cache(maxsize=64)
def _epsilon(eps: float) -> torch.Tensor:
    # The engine reads the host scalar at every launch; a captured launch keeps the value it read.
    return torch.full((1,), eps, dtype=torch.float32)


def _row_heads(t: torch.Tensor) -> int:
    """The rows per token the engine cuts a ``[tokens, heads, hidden]`` operand into: its heads when its rows do not lie
    at one stride (the query or key heads of a fused QKV projection), else 1 (rows at one stride take any cut)."""
    if t.dim() != 3:
        return 1
    heads = t.shape[1]
    return heads if heads > 1 and t.stride(0) != heads * t.stride(1) else 1


def _pdl(enable_pdl: Optional[bool], device: torch.device, fe: _Frontend) -> bool:
    """FlashInfer's ``enable_pdl`` (None or True: with PDL where the device supports it), where the frontend takes it."""
    if not fe.pdl or enable_pdl is False:
        return False
    from ..utils import device_support_pdl

    return bool(device_support_pdl(device))


# ---------------------------------------------------------------------------
# Prepared calls
# ---------------------------------------------------------------------------


class _Call(NamedTuple):
    """A prepared execute: the graph, the uids of its buffers in call order, its override lists, and what a decline at
    execute adds to the frontend's reason."""

    graph: Any  # a built cudnn.pygraph
    uids: tuple
    override_uids: list
    override_shapes: list
    override_strides: list
    hint: str = ""


#: A call with no rows: nothing to launch.
_NO_ROWS = _Call(None, (), [], [], [])
#: Prepared calls by everything their checks and graph read from the arguments; bounded like the plans' own caches.
_CALLS: dict = {}
_MAX_CALLS = 4096


def _facts(t: torch.Tensor):
    """What a call's checks and graph read from a tensor argument."""
    return (t.shape, t.stride(), t.dtype, t.device)


def _prepared(key, prepare, *args) -> _Call:
    """The prepared call of ``key``: made by ``prepare(*args)`` (which checks the arguments and raises for what the
    class does not serve) the first time, remembered after."""
    call = _CALLS.get(key)
    if call is None:
        call = prepare(*args)
        if len(_CALLS) >= _MAX_CALLS:
            _CALLS.clear()
        _CALLS[key] = call
    return call


def _run(call: _Call, buffers: tuple) -> None:
    """Execute ``call`` on ``buffers``, one per uid: X first, Y last."""
    try:
        call.graph.execute(
            buffers,
            None,
            tensor_uids=call.uids,
            override_uids=call.override_uids,
            override_shapes=call.override_shapes,
            override_strides=call.override_strides,
        )
    except ValueError as exc:
        # Layouts, alignment and overlaps of the actual operands are checked by the engine at execute.
        in_place = buffers[-1].data_ptr() == buffers[0].data_ptr()
        raise _declined(exc, call.hint + (_IN_PLACE_HINT if in_place else "")) from exc


def _check_operands(
    input: torch.Tensor, weight: torch.Tensor, out: torch.Tensor
) -> None:
    _frontend()
    if not input.is_cuda:
        raise unsupported(CLASS, f"an input on {input.device}", "CUDA tensors")
    check_device(input.device, CLASS, ARCHS)
    if input.dim() not in (2, 3):
        raise unsupported(CLASS, f"a {input.dim()}-D input", "inputs of rank 2 or 3")
    dtypes = " or ".join(map(str, _TAGS))
    for name, t in (("input", input), ("weight", weight), ("out", out)):
        if t.dtype not in _TAGS:
            raise unsupported(CLASS, f"{name} dtype {t.dtype}", dtypes)
    hidden = input.shape[-1]
    if (
        weight.device != input.device
        or weight.shape != (hidden,)
        or not weight.is_contiguous()
    ):
        raise unsupported(
            CLASS,
            f"a weight of shape {tuple(weight.shape)} and strides {weight.stride()} on {weight.device}",
            f"a contiguous ({hidden},) tensor on {input.device}",
        )
    if out.device != input.device or out.shape != input.shape:
        raise unsupported(
            CLASS,
            f"out of shape {tuple(out.shape)} on {out.device}",
            f"a tensor of the input's shape {tuple(input.shape)} on {input.device}",
        )


def _prepare_rmsnorm(
    input: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    enable_pdl: Optional[bool],
) -> _Call:
    _check_operands(input, weight, out)
    if input.numel() == 0:
        return _NO_ROWS
    heads = max(_row_heads(input), _row_heads(out))
    spec = _Spec(
        input.device,
        input.dtype,
        weight.dtype,
        out.dtype,
        input.dim(),
        input.shape[-1],
        heads,
        _pdl(enable_pdl, input.device, _frontend()),
    )
    return _Call(
        _graph(spec),
        (_X, _W, _EPS, _Y),
        [_X, _Y],
        [list(input.shape), list(out.shape)],
        [list(input.stride()), list(out.stride())],
        _HEADS_HINT if heads > 1 else "",
    )


# ---------------------------------------------------------------------------
# The FlashInfer entry point
# ---------------------------------------------------------------------------


def rmsnorm(
    input: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    out: torch.Tensor,
    enable_pdl: Optional[bool],
) -> None:
    """``out = input / RMS(input) * weight`` for ``input`` of shape ``(rows, hidden)`` or ``(tokens, heads, hidden)``.

    The rows may be slices of wider rows (any row stride of whole granules). ``out`` has the shape of ``input`` and any
    of the three dtypes; it may be ``input`` itself (in place) where the frontend serves that (module docstring). The
    engine checks the layouts, the alignment and the overlaps at every call; what the class does not serve raises
    :class:`~flashinfer.batch_invariant.BatchInvariantUnsupportedError`."""
    key = (_facts(input), _facts(weight), _facts(out), enable_pdl)
    call = _prepared(key, _prepare_rmsnorm, input, weight, out, enable_pdl)
    if call is not _NO_ROWS:
        _run(call, (input, weight, _epsilon(eps), out))
