# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Dense BF16 gated FC1: ``silu(x @ W_gate^T + b_gate) * (x @ W_up^T + b_up)``.

Implementations are registered in ``_IMPLS`` by name. Each entry gives the
``@backend_requirement`` checker that decides whether it takes a call and a
factory for the :class:`TunableRunner` that plans (``get_valid_tactics``) and
runs (``forward``) it, so ``backend="auto"`` and ``autotune()`` pick up a new
entry without caller changes. Workspace comes from FlashInfer's shared GEMM
buffer, sized per selected cuDNN plan.
"""

import dataclasses
import functools
import logging
import threading
import warnings
from enum import Enum
from typing import Callable, Dict, List, Literal, Optional

import torch
import torch.nn.functional as F

from ..api_logging import flashinfer_api
from ..autotuner import (
    AutoTuner,
    ConstraintSpec,
    DynamicTensorSpec,
    OptimizationProfile,
    TunableRunner,
    TuningConfig,
    is_in_profile_measurement,
)
from ..fused_moe.utils import (
    get_hybrid_num_tokens_buckets,
    map_to_hybrid_bucket_uncapped,
)
from ..trace.templates.gemm import linear_swiglu_trace
from ..utils import (
    _configure_cudnn_compiled_cache,
    _get_stream_cache_buf,
    backend_requirement,
    get_compute_capability,
    supported_compute_capability,
)
from .gemm_base import (
    CUDNN_AVAILABLE,
    DEFAULT_WORKSPACE_SIZE,
    CudnnCaptureUnsafeError,
    _cudnn_available_or_raise_for_backend,
    _effective_cache_m,
    _finalize_cudnn_graph_for_tactic,
    _gemm_workspace_at_least,
    _get_cudnn_override_graph,
    _get_cudnn_override_shape_workspace_size,
    _get_cudnn_plan_index_for_tactic,
    _get_cudnn_workspace_size,
    _cudnn_graph_engine_knob_tactics,
    _is_cudnn_override_shape_available,
    _retain_cudnn_graph_if_capturing,
    _torch_data_type_to_cudnn_data_type,
)

if CUDNN_AVAILABLE:
    import cudnn

logger = logging.getLogger(__name__)

# Lowest cuDNN backend that builds the fused dual-matmul + SwiGLU graph on SM100
# (9.10 and 9.12 decline it).
_CUDNN_MIN_BACKEND_VERSION = 91400

_OUT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)

# Untuned "auto" puts cuBLAS + silu_and_mul first below this many tokens: the
# default cuDNN plan trails it there on B200 (PR #10986 has the table).
_UNTUNED_CUDNN_MIN_TOKENS = 1024

# inputs: x, w_gate_up, bias, out, workspace
_LINEAR_SWIGLU_TUNING_CONFIG = TuningConfig(
    use_cuda_graph=True,
    use_cold_l2_graph_replay=True,
    use_cold_l2_cache=True,
    cold_chain_launches=8,
    profile_arena_input_indices=(1,),
    dynamic_tensor_specs=(
        DynamicTensorSpec(
            (0,),
            (-2,),
            get_hybrid_num_tokens_buckets,
            map_to_hybrid_bucket_uncapped,
        ),
    ),
    constraint_specs=(
        ConstraintSpec(3, -2, lambda shapes: shapes[0][-2]),
        # The shared workspace's current size is allocation history, not part
        # of the problem (#3868).
        ConstraintSpec(4, 0, lambda shapes: shapes[4][0]),
    ),
)


# --- implementation "cudnn": one fused cuDNN graph ------------------------------


class _UID(Enum):
    X = 0
    W_GATE = 1
    W_UP = 2
    B_GATE = 3
    B_UP = 4
    OUT = 5


def _io_shapes_strides(m: int, h: int, i: int, has_bias: bool):
    """[1, ...] shapes and strides of every graph tensor for contiguous operands.

    The gate and up weights are the two halves of the row-major ``[2I, H]``
    ``w_gate_up``, read through ``.t()`` views (column-major ``[H, I]``), so no
    copy is made.
    """
    w = ([1, h, i], [2 * i * h, 1, h])
    io = {
        _UID.X: ([1, m, h], [m * h, h, 1]),
        _UID.W_GATE: w,
        _UID.W_UP: w,
        _UID.OUT: ([1, m, i], [m * i, i, 1]),
    }
    if has_bias:
        b = ([1, 1, i], [2 * i, 2 * i, 1])
        io[_UID.B_GATE] = b
        io[_UID.B_UP] = b
    return io


# Graphs are built on a per-device handle of their own that is never bound to
# a stream: binding the shared GEMM handle would move a concurrent mm_bf16
# launch onto this caller's stream. Cached graphs keep referring to it, so it
# lives for the process; the lock keeps builds from sharing it concurrently.
_BUILD_HANDLES: Dict[int, int] = {}
_BUILD_LOCK = threading.Lock()


@functools.lru_cache(maxsize=2048)
def _build_cudnn_linear_swiglu_graph(**kwargs):
    device = kwargs["device"]
    with _BUILD_LOCK, torch.cuda.device(device):
        handle = _BUILD_HANDLES.get(device.index)
        if handle is None:
            _configure_cudnn_compiled_cache()
            handle = _BUILD_HANDLES[device.index] = cudnn.create_handle()
        return _new_cudnn_linear_swiglu_graph(handle, **kwargs)


def _new_cudnn_linear_swiglu_graph(
    handle,
    *,
    m: int,
    h: int,
    i: int,
    o_type,
    device: torch.device,
    has_bias: bool,
    override_shape: bool,
    tactic=-1,
):
    """Build the fused graph. With ``override_shape`` ``m`` is the bucket the
    graph is built for, and each call passes its actual M."""
    bf16, fp32 = cudnn.data_type.BFLOAT16, cudnn.data_type.FLOAT
    kwargs = dict(handle=handle, compute_data_type=fp32)
    if override_shape:
        kwargs["is_override_shape_enabled"] = True
    graph = cudnn.pygraph(**kwargs)
    io = _io_shapes_strides(m, h, i, has_bias)

    def tensor(uid):
        dim, stride = io[uid]
        t = graph.tensor(dim=dim, stride=stride, data_type=bf16)
        t.set_uid(uid.value)
        return t

    x = tensor(_UID.X)
    gate = graph.matmul(name="gate", A=x, B=tensor(_UID.W_GATE), compute_data_type=fp32)
    up = graph.matmul(name="up", A=x, B=tensor(_UID.W_UP), compute_data_type=fp32)
    gate.set_data_type(fp32)
    up.set_data_type(fp32)
    if has_bias:
        gate = graph.add(a=gate, b=tensor(_UID.B_GATE))
        up = graph.add(a=up, b=tensor(_UID.B_UP))
        gate.set_data_type(fp32)
        up.set_data_type(fp32)
    # FP32 intermediates: same fused kernel time as BF16 ones, and only the
    # output is rounded.
    out = graph.mul(a=graph.mul(a=gate, b=graph.sigmoid(input=gate)), b=up)
    out.set_output(True).set_data_type(o_type).set_uid(_UID.OUT.value)

    _finalize_cudnn_graph_for_tactic(
        graph, tactic, [cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK]
    )
    return graph


def _execute_cudnn_linear_swiglu_graph(
    graph, x, w_gate_up, bias, out, workspace, tactic, override_shape: bool
):
    _retain_cudnn_graph_if_capturing(graph)
    m, h = x.shape
    i = out.shape[1]
    wt = w_gate_up.t()
    variant_pack = {
        _UID.X.value: x,
        _UID.W_GATE.value: wt[:, :i],
        _UID.W_UP.value: wt[:, i:],
        _UID.OUT.value: out,
    }
    if bias is not None:
        variant_pack[_UID.B_GATE.value] = bias[:i]
        variant_pack[_UID.B_UP.value] = bias[i:]

    from ..cudnn.utils import get_cudnn_attention_handle

    # The handle is owned by this thread (and device): the shared per-device
    # GEMM handle can be rebound to another thread's stream between the plan
    # lookup and the launch.
    with torch.cuda.device(x.device):
        handle = get_cudnn_attention_handle(cudnn, device=x.device)
        plan_index = _get_cudnn_plan_index_for_tactic(graph, tactic)
        override = {}
        if override_shape:
            io = _io_shapes_strides(m, h, i, bias is not None)
            override = dict(
                override_uids=[uid.value for uid in io],
                override_shapes=[dim for dim, _ in io.values()],
                override_strides=[stride for _, stride in io.values()],
            )
            workspace_size = _get_cudnn_override_shape_workspace_size(
                graph,
                plan_index,
                handle,
                override["override_uids"],
                override["override_shapes"],
                override["override_strides"],
            )
        else:
            workspace_size = _get_cudnn_workspace_size(graph, plan_index)
        workspace = _gemm_workspace_at_least(workspace, workspace_size)

        if plan_index < 0:
            graph.execute(variant_pack, workspace, handle=handle, **override)
        else:
            graph.execute_plan_at_index(
                variant_pack, workspace, plan_index, handle=handle, **override
            )


class _CudnnLinearSwigluRunner(TunableRunner):
    def __init__(self):
        super().__init__()
        self._override_shape = _is_cudnn_override_shape_available()

    def _graph(self, x, bias, out, tactic):
        m, h = x.shape
        if self._override_shape:
            # The graph's M must be the bucket the AutoTuner keys the tactic on.
            m = _effective_cache_m(_LINEAR_SWIGLU_TUNING_CONFIG, m)
        return _get_cudnn_override_graph(
            _build_cudnn_linear_swiglu_graph,
            tactic,
            m=m,
            h=h,
            i=out.shape[1],
            o_type=_torch_data_type_to_cudnn_data_type(out.dtype),
            device=x.device,
            has_bias=bias is not None,
            override_shape=self._override_shape,
        )

    def get_cache_key_extras(self, inputs: List[torch.Tensor]) -> tuple:
        _, _, bias, out, _ = inputs
        return (out.dtype, bias is not None)

    def get_valid_tactics(
        self, inputs: List[torch.Tensor], profile: OptimizationProfile
    ) -> List[tuple]:
        x, _, bias, out, _ = inputs
        try:
            graph = self._graph(x, bias, out, tactic=0)
        except CudnnCaptureUnsafeError:
            raise
        except (RuntimeError, cudnn.cudnnGraphNotSupportedError) as exc:
            logger.debug("cuDNN linear_swiglu graph declined: %s", exc)
            return []
        return _cudnn_graph_engine_knob_tactics(graph)

    def forward(
        self,
        inputs: List[torch.Tensor],
        tactic=-1,
        do_preparation: bool = False,
        **kwargs,
    ) -> torch.Tensor:
        x, w_gate_up, bias, out, workspace = inputs

        def run(t):
            graph = self._graph(x, bias, out, t)
            _execute_cudnn_linear_swiglu_graph(
                graph, x, w_gate_up, bias, out, workspace, t, self._override_shape
            )

        try:
            run(tactic)
        except CudnnCaptureUnsafeError:
            raise
        except Exception as exc:
            # A failed tactic is reported to the profiler instead of timing the
            # default under its name (#3707); serving falls back to the default.
            if is_in_profile_measurement() or tactic == -1:
                raise
            warnings.warn(
                f"cuDNN linear_swiglu tactic failed; falling back to the default plan. ({exc})",
                stacklevel=2,
            )
            run(-1)
        return out


@supported_compute_capability([100, 103])
def _cudnn_linear_swiglu_requirement(
    x,
    w_gate_up,
    bias=None,
    *,
    out=None,
    out_dtype=torch.bfloat16,
    backend="auto",
    pdl=False,
):
    if not _cudnn_available_or_raise_for_backend(backend):
        return False
    if cudnn.backend_version() < _CUDNN_MIN_BACKEND_VERSION:
        raise ValueError(
            f"The cuDNN linear_swiglu backend needs cuDNN >= 9.14 "
            f"(backend version {_CUDNN_MIN_BACKEND_VERSION}), found {cudnn.backend_version()}."
        )
    if x.shape[1] == 0:
        raise ValueError("The cuDNN linear_swiglu backend needs H > 0.")
    tensors = (("x", x), ("w_gate_up", w_gate_up), ("bias", bias), ("out", out))
    for name, t in tensors:
        if t is not None and not t.is_contiguous():
            raise ValueError(
                f"The cuDNN linear_swiglu backend needs a contiguous {name}."
            )
    # The graph binds the gate and up halves of w_gate_up and bias separately.
    up = w_gate_up.shape[0] // 2 * w_gate_up.stride(0) * w_gate_up.element_size()
    pointers = [(name, t.data_ptr()) for name, t in tensors if t is not None]
    pointers.append(("up half of w_gate_up", w_gate_up.data_ptr() + up))
    if bias is not None:
        pointers.append(
            (
                "up half of bias",
                bias.data_ptr() + bias.numel() // 2 * bias.element_size(),
            )
        )
    for name, ptr in pointers:
        if ptr % 16:
            raise ValueError(
                f"The cuDNN linear_swiglu backend needs a 16-byte-aligned {name}."
            )
    return True


@functools.cache
def _cudnn_runner(pdl: bool) -> TunableRunner:
    # cuDNN has no PDL launch: pdl does not change what runs.
    return _CudnnLinearSwigluRunner()


# --- implementation "torch": cuBLAS GEMM + FlashInfer silu_and_mul (unfused) ------


class _TorchLinearSwigluRunner(TunableRunner):
    def __init__(self, pdl: bool):
        super().__init__()
        self._pdl = pdl

    def get_cache_key_extras(self, inputs: List[torch.Tensor]) -> tuple:
        _, _, bias, out, _ = inputs
        return (out.dtype, bias is not None)

    def get_valid_tactics(
        self, inputs: List[torch.Tensor], profile: OptimizationProfile
    ) -> List[int]:
        return [-1]

    def forward(
        self,
        inputs: List[torch.Tensor],
        tactic=-1,
        do_preparation: bool = False,
        **kwargs,
    ) -> torch.Tensor:
        # flashinfer.activation imports flashinfer.gemm.
        from ..activation import silu_and_mul

        x, w_gate_up, bias, out, _ = inputs
        y = F.linear(x, w_gate_up, bias)
        if out.dtype == y.dtype:
            # silu_and_mul writes a dense [M, I] with 16-byte vector stores.
            if out.is_contiguous() and out.data_ptr() % 16 == 0:
                silu_and_mul(y, out=out, enable_pdl=self._pdl)
            else:
                out.copy_(silu_and_mul(y, enable_pdl=self._pdl))
        else:
            i = out.shape[1]
            torch.mul(F.silu(y[:, :i].float()), y[:, i:].float(), out=out)
        return out


@supported_compute_capability([75, 80, 86, 87, 89, 90, 100, 103, 107, 110, 120, 121])
def _torch_linear_swiglu_requirement(
    x,
    w_gate_up,
    bias=None,
    *,
    out=None,
    out_dtype=torch.bfloat16,
    backend="auto",
    pdl=False,
):
    return True


@functools.cache
def _torch_runner(pdl: bool) -> TunableRunner:
    return _TorchLinearSwigluRunner(pdl)


# --- registry ---------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class _Impl:
    # @backend_requirement checker: True to take the call, False or a
    # ValueError naming the reason to decline it.
    requirement: Callable[..., bool]
    # pdl -> runner; the runner plans (get_valid_tactics) and runs (forward).
    runner: Callable[[bool], TunableRunner]


# Order is the untuned "auto" preference from _UNTUNED_CUDNN_MIN_TOKENS up.
_IMPLS: Dict[str, _Impl] = {
    "cudnn": _Impl(_cudnn_linear_swiglu_requirement, _cudnn_runner),
    "torch": _Impl(_torch_linear_swiglu_requirement, _torch_runner),
}


def _check_linear_swiglu_problem(
    x,
    w_gate_up,
    bias=None,
    *,
    out=None,
    out_dtype=torch.bfloat16,
    backend="auto",
    pdl=False,
):
    if x.dim() != 2 or w_gate_up.dim() != 2:
        raise ValueError(
            f"x must be [M, H] and w_gate_up [2I, H]; got {tuple(x.shape)} and {tuple(w_gate_up.shape)}."
        )
    if x.dtype != torch.bfloat16 or w_gate_up.dtype != torch.bfloat16:
        raise ValueError(
            f"x and w_gate_up must be bfloat16; got {x.dtype} and {w_gate_up.dtype}."
        )
    if w_gate_up.shape[1] != x.shape[1] or w_gate_up.shape[0] % 2:
        raise ValueError(
            f"w_gate_up must be [2I, H] with H = x.shape[1] = {x.shape[1]}; got {tuple(w_gate_up.shape)}."
        )
    if w_gate_up.device != x.device:
        raise ValueError(f"w_gate_up is on {w_gate_up.device}, x on {x.device}.")
    if bias is not None and (
        bias.dtype != torch.bfloat16
        or bias.shape != (w_gate_up.shape[0],)
        or bias.device != x.device
    ):
        raise ValueError(
            f"bias must be a bfloat16 [2I] = [{w_gate_up.shape[0]}] tensor on {x.device}."
        )
    if out_dtype not in _OUT_DTYPES:
        raise ValueError(f"out_dtype must be one of {_OUT_DTYPES}; got {out_dtype}.")
    if out is not None:
        expected = (x.shape[0], w_gate_up.shape[0] // 2)
        if out.shape != expected or out.dtype != out_dtype or out.device != x.device:
            raise ValueError(
                f"out must be a {out_dtype} {expected} tensor on {x.device}; got "
                f"{out.dtype} {tuple(out.shape)} on {out.device}."
            )
    return True


def _heuristic_linear_swiglu(suitable_backends, x, *args, **kwargs):
    names = [name for name in _IMPLS if name in suitable_backends]
    if x.shape[0] < _UNTUNED_CUDNN_MIN_TOKENS and "torch" in names:
        names.remove("torch")
        names.insert(0, "torch")
    return names


# Graph signatures cuDNN declined at run time under "auto", so a later call
# (e.g. under CUDA graph capture, where no plan can be built) skips cuDNN.
_CUDNN_DECLINED: set = set()


def _cudnn_signature(x, w_gate_up, bias, out_dtype) -> tuple:
    m = x.shape[0]
    if _is_cudnn_override_shape_available():
        m = _effective_cache_m(_LINEAR_SWIGLU_TUNING_CONFIG, m)
    return (x.device, m, x.shape[1], w_gate_up.shape[0], out_dtype, bias is not None)


def _auto_backend_names(x, w_gate_up, bias, out, out_dtype, pdl) -> List[str]:
    # Derived from this call's operands: @backend_requirement keeps its list on
    # the shared wrapper, where a concurrent call can replace it.
    major, minor = get_compute_capability(x.device)
    names = []
    for name, impl in _IMPLS.items():
        if not linear_swiglu.is_backend_supported(name, major * 10 + minor):
            continue
        try:
            if impl.requirement(
                x, w_gate_up, bias, out=out, out_dtype=out_dtype, pdl=pdl
            ):
                names.append(name)
        except ValueError:
            continue
    names = _heuristic_linear_swiglu(names, x)
    if (
        len(names) > 1
        and "cudnn" in names
        and _CUDNN_DECLINED
        and _cudnn_signature(x, w_gate_up, bias, out_dtype) in _CUDNN_DECLINED
    ):
        names.remove("cudnn")
    return names


@backend_requirement(
    {name: impl.requirement for name, impl in _IMPLS.items()},
    common_check=_check_linear_swiglu_problem,
    heuristic_func=_heuristic_linear_swiglu,
)
@flashinfer_api(trace=linear_swiglu_trace)
def linear_swiglu(
    x: torch.Tensor,
    w_gate_up: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    out: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.bfloat16,
    backend: Literal["cudnn", "torch", "auto"] = "auto",
    pdl: bool = False,
) -> torch.Tensor:
    r"""Gated FC1 of a SwiGLU MLP: ``silu(x @ W_gate^T + b_gate) * (x @ W_up^T + b_up)``.

    Parameters
    ----------
    x: torch.Tensor
        ``[M, H]`` bfloat16 activations.

    w_gate_up: torch.Tensor
        ``[2I, H]`` bfloat16 weight in ``nn.Linear`` layout: rows ``[0, I)`` are the
        gate projection, rows ``[I, 2I)`` the up projection (the order of
        :func:`flashinfer.activation.silu_and_mul` and of merged ``gate_up_proj``
        weights).

    bias: Optional[torch.Tensor]
        Optional ``[2I]`` bfloat16 bias, gate half first, added before the activation.

    out: Optional[torch.Tensor]
        ``[M, I]`` output of dtype ``out_dtype``; allocated when not given. It
        may be a strided or unaligned view: ``"cudnn"`` then declines the call
        and ``"torch"`` writes through a temporary.

    out_dtype: torch.dtype
        ``torch.bfloat16`` (default), ``torch.float16`` or ``torch.float32``.

    backend: Literal["cudnn", "torch", "auto"]
        ``"cudnn"`` runs both GEMMs and the activation as one cuDNN kernel
        (SM100/SM103, cuDNN >= 9.14, contiguous 16-byte-aligned operands).
        The gate and up accumulators stay in fp32 and only the output is
        rounded.
        ``"torch"`` runs the unfused reference: one cuBLAS GEMM to a bfloat16
        ``[M, 2I]`` tensor, then :func:`~flashinfer.activation.silu_and_mul`
        (any architecture).
        ``"auto"`` (default) runs ``cudnn`` from 1024 tokens up and ``torch``
        below, falling back to the other when the first declines the call;
        under :func:`flashinfer.autotune` the accepting backends and cuDNN's
        plans compete per M bucket. If the cuDNN graph is declined at
        run time, ``"auto"`` runs ``"torch"`` instead and keeps doing so for
        that shape (and M bucket), so warm-up then CUDA graph capture works,
        while ``"cudnn"`` raises.

    pdl: bool
        Programmatic Dependent Launch for the ``"torch"`` backend's activation
        kernel. cuDNN has no PDL launch and ignores it. Defaults to ``False``.

    Returns
    -------
    torch.Tensor
        ``[M, I]`` tensor of dtype ``out_dtype``.

    Notes
    -----
    CUDA graphs: the cuDNN backend builds its plan on the first call of each
    shape (each M bucket when the cuDNN backend supports dynamic shapes, 9.23.1
    and later), which cannot happen under capture. Run each shape once eagerly
    before capturing it.

    Examples
    --------
    >>> import torch, flashinfer
    >>> x = torch.randn(16, 4096, device="cuda", dtype=torch.bfloat16)
    >>> w_gate_up = torch.randn(2 * 11008, 4096, device="cuda", dtype=torch.bfloat16)
    >>> flashinfer.gemm.linear_swiglu(x, w_gate_up).shape
    torch.Size([16, 11008])
    """
    if backend == "auto":
        names = _auto_backend_names(x, w_gate_up, bias, out, out_dtype, pdl)
    else:
        names = [backend]
    if out is None:
        out = torch.empty(
            (x.shape[0], w_gate_up.shape[0] // 2), device=x.device, dtype=out_dtype
        )
    if out.numel() == 0:
        return out
    runners = [_IMPLS[name].runner(bool(pdl)) for name in names]
    # Stateless cuDNN scratch, stream-ordered: share mm_bf16's buffer rather
    # than holding another one per stream.
    workspace = _get_stream_cache_buf(
        "mm_bf16_workspace", DEFAULT_WORKSPACE_SIZE, x.device
    )
    inputs = [x, w_gate_up, bias, out, workspace]
    runner, tactic = AutoTuner.get().choose_one(
        "linear_swiglu", runners, _LINEAR_SWIGLU_TUNING_CONFIG, inputs
    )
    try:
        return runner(inputs=inputs, tactic=tactic)
    except CudnnCaptureUnsafeError:
        raise
    except Exception as exc:
        if backend != "auto" or not isinstance(runner, _CudnnLinearSwigluRunner):
            raise
        fallback = [name for name in names if name != "cudnn"]
        if not fallback:
            raise
        if isinstance(exc, cudnn.cudnnGraphNotSupportedError):
            _CUDNN_DECLINED.add(_cudnn_signature(x, w_gate_up, bias, out.dtype))
        logger.debug(
            "linear_swiglu: cuDNN declined %s; running %s (%s)",
            tuple(x.shape),
            fallback[0],
            exc,
        )
        return _IMPLS[fallback[0]].runner(bool(pdl))(inputs=inputs, tactic=-1)
