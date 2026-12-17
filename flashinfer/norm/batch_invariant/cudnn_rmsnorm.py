# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""cuDNN graphs for batch-invariant RMSNorm.

One graph serves every row count of an operand layout: it is built with ``is_override_shape_enabled=True``, so its plan
compiles every placement the engine may pick for the class, and each call passes its row axes as shape overrides. A new
batch size neither builds a graph nor compiles a kernel, inside a CUDA-graph capture too; only a layout seen for the
first time builds one, which is refused while capturing (warm the layout up first, as for the cuDNN GEMMs). Graphs are
keyed by the device, the dtypes, the rank, the hidden size, the compiled head count and the launch with PDL, and kept for
the process: there are few (a key is a layout family, never a row count), and a graph a captured CUDA graph launches is
never freed, so a call needs no capture check.
"""

from __future__ import annotations

import functools
import importlib.util
import threading
from collections import OrderedDict
from typing import Any, NamedTuple, Optional

import torch

from ...batch_invariant.support import BatchInvariantUnsupportedError, unsupported
from ...gemm import gemm_base
from ...utils import _configure_cudnn_compiled_cache
from .api import CLASS, DTYPES, check_operands

#: The cuDNN Frontend engine behind the class.
ENGINE = "batch_invariant_rmsnorm"
_MIN_FRONTEND = "nvidia-cudnn-frontend >= 1.34 (the batch_invariant_rmsnorm engine)"

# Operand uids, in the order a call binds them.
_X, _W, _EPS, _Y = range(1, 5)
#: What a declined call adds to the frontend's reason, for the layouts a newer frontend serves.
_HEADS_HINT = "; nvidia-cudnn-frontend >= 1.35 serves the per-head views of a fused projection (rows at a token and a head stride)"
_IN_PLACE_HINT = "; nvidia-cudnn-frontend >= 1.35 serves out being input (in place)"


def _plan_error(reason: object, hint: str = "") -> BatchInvariantUnsupportedError:
    return BatchInvariantUnsupportedError(
        f"batch_invariant=True for {CLASS} requires a supported cuDNN batch-invariant RMSNorm plan: {reason}{hint}"
    )


@functools.cache
def frontend():
    """The cuDNN Frontend module, once it is known to ship the engine (a failed check is not cached)."""
    if not gemm_base.CUDNN_AVAILABLE:
        raise unsupported(
            CLASS, "an environment without the cuDNN Frontend", _MIN_FRONTEND
        )
    cudnn = gemm_base.cudnn
    if not hasattr(
        getattr(cudnn, "numerical_note", None), "BATCH_INVARIANT"
    ) or not importlib.util.find_spec("cudnn.norm.batch_invariant"):
        raise unsupported(
            CLASS,
            f"cuDNN Frontend {getattr(cudnn, '__version__', '?')}, which lacks the {ENGINE} engine",
            _MIN_FRONTEND,
        )
    return cudnn


@functools.cache
def _takes_pdl() -> bool:
    """Whether the frontend's ``rmsnorm`` takes ``enable_pdl``: a frontend that does not raises ``TypeError`` naming
    it when the node is declared (no build, no device)."""
    cudnn = frontend()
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


def class_name(hidden: int, dtype: torch.dtype) -> str:
    """The cuDNN Frontend's name of the class of a row of ``hidden`` elements of the input ``dtype`` (bf16, fp16 or
    fp32), e.g. ``rmsnorm.bi.v1[bf16,H=4096,V=8,L=128]``. The name fixes the granule ``V`` and the lane count ``L`` of
    the sum of squares, hence every bit of the row's output for given values."""
    if dtype not in DTYPES:
        raise unsupported(CLASS, f"input dtype {dtype}", " or ".join(map(str, DTYPES)))
    frontend()
    from cudnn.norm.batch_invariant import class_for

    try:
        return class_for(int(hidden), DTYPES[dtype]).name
    except NotImplementedError as exc:
        raise _plan_error(exc) from exc


# ---------------------------------------------------------------------------
# Graphs
# ---------------------------------------------------------------------------


class _Spec(NamedTuple):
    """Everything a graph is built for."""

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


@functools.cache
def _graph(spec: _Spec):
    """The override-shape graph of ``spec``, declared for one token. With ``heads > 1`` the declared token stride does
    not continue the heads, so the engine compiles that head count; every call overrides the row axes."""
    cudnn = frontend()
    gemm_base._check_cudnn_plan_build_not_capturing("RMSNorm")
    _configure_cudnn_compiled_cache()
    fp32 = cudnn.data_type.FLOAT
    hidden, heads = spec.hidden, spec.heads
    if spec.rank == 2:
        dims, strides = [1, hidden], [hidden, 1]
    else:
        dims, strides = [1, heads, hidden], [(heads + 1) * hidden, hidden, 1]
    ones = [1] * spec.rank
    # A handle-less graph runs on the caller's current stream on its build device, as the cuDNN GEMMs' graphs do.
    with (
        gemm_base._batch_invariant_device(spec.device),
        cudnn.graph(
            None,
            intermediate_data_type=fp32,
            compute_data_type=fp32,
            is_override_shape_enabled=True,
        ) as (graph, _),
    ):
        x = graph.tensor(
            dim=dims,
            stride=strides,
            data_type=_cudnn_type(cudnn, spec.x_dtype),
            uid=_X,
            name="input",
        )
        w = graph.tensor(
            dim=ones[:-1] + [hidden],
            stride=[hidden] * (spec.rank - 1) + [1],
            data_type=_cudnn_type(cudnn, spec.w_dtype),
            uid=_W,
            name="weight",
        )
        eps = graph.tensor(
            dim=ones,
            stride=ones,
            data_type=fp32,
            is_pass_by_value=True,
            uid=_EPS,
            name="eps",
        )
        pdl = dict(enable_pdl=True) if spec.pdl else {}
        y, _ = graph.rmsnorm(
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
        graph.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
        try:
            graph.build([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
        except (cudnn.cudnnGraphNotSupportedError, NotImplementedError) as exc:
            raise _plan_error(exc, _HEADS_HINT if heads > 1 else "") from exc
    engine = graph.selected_engine
    if engine is None or engine.name != ENGINE:
        raise _plan_error(
            f"the BATCH_INVARIANT note selected {engine and engine.name!r}, not {ENGINE}"
        )
    return graph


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


def _pdl(enable_pdl: Optional[bool], device: torch.device) -> bool:
    """FlashInfer's ``enable_pdl`` (None or True: with PDL where the device supports it), where the frontend takes it."""
    if enable_pdl is False or not _takes_pdl():
        return False
    from ...utils import device_support_pdl

    return bool(device_support_pdl(device))


# ---------------------------------------------------------------------------
# Validated layouts and the launch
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
# Validated metadata only (shapes, strides, dtypes, devices) and the graph it selects; pointers, alignment and overlaps
# are checked by the engine at every execute.
_LAYOUTS: OrderedDict[tuple, _Call] = OrderedDict()
_LAYOUT_LOCK = threading.Lock()
_MAX_LAYOUTS = 512


def clear_layouts() -> None:
    with _LAYOUT_LOCK:
        _LAYOUTS.clear()


def _layout(t: torch.Tensor) -> tuple:
    return (t.shape, t.stride(), t.dtype, t.device)


def _prepare(
    input: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    enable_pdl: Optional[bool],
) -> _Call:
    check_operands(input, weight, out)
    frontend()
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
        _pdl(enable_pdl, input.device),
    )
    return _Call(
        _graph(spec),
        (_X, _W, _EPS, _Y),
        [_X, _Y],
        [list(input.shape), list(out.shape)],
        [list(input.stride()), list(out.stride())],
        _HEADS_HINT if heads > 1 else "",
    )


def rmsnorm(
    input: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    out: torch.Tensor,
    enable_pdl: Optional[bool],
) -> None:
    """Run the class on ``input`` into ``out`` (the operands of :func:`.api.rmsnorm_batch_invariant`)."""
    key = (_layout(input), _layout(weight), _layout(out), enable_pdl)
    call = _LAYOUTS.get(key)
    if call is None:
        call = _prepare(input, weight, out, enable_pdl)
        with _LAYOUT_LOCK:
            _LAYOUTS[key] = call
            if len(_LAYOUTS) > _MAX_LAYOUTS:
                _LAYOUTS.popitem(last=False)
    if call is _NO_ROWS:
        return
    buffers = (input, weight, _epsilon(eps), out)
    with gemm_base._batch_invariant_device(input.device):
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
            in_place = out.data_ptr() == input.data_ptr()
            raise _plan_error(
                exc, call.hint + (_IN_PLACE_HINT if in_place else "")
            ) from exc
