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

"""DeCo attention: dense non-causal attention ``softmax(q k^T / sqrt(128)) v`` for BF16 ``q``, ``k``, ``v`` of shape
``[B, S, H, 128]``, computed with an NVFP4 QK whose quantization error is compensated by low-rank channels, and an FP8
or NVFP4 PV. Output is BF16 ``[B, S, H, 128]``.

The method and the kernels are DeCo-Attention from TensorRT-LLM (arXiv 2611.32035), vendored unchanged under
``flashinfer/cute_dsl/attention/deco_attention`` (see its PROVENANCE.md).

Implementations are registered internally by name; ``backend="auto"`` picks the first one that accepts the call, so
further implementations can be added without changing callers. ``"auto"`` is the only public value for now.
"""

import dataclasses
import functools
from typing import Any, Callable, Dict, Optional, Tuple

import torch

from .api_logging import flashinfer_api
from .trace.templates.deco import deco_attention_trace

# Lowest nvidia-cutlass-dsl the vendored kernels import with; they are validated on 4.8.0 and 4.8.1.
_DECO_MIN_DSL = "4.8.0"


@dataclasses.dataclass(frozen=True)
class _Impl:
    # (device, pv_format, backend_options) -> None if the implementation takes the call, else the reason it does not
    supports: Callable[[torch.device, Optional[str], Dict[str, Any]], Optional[str]]
    workspace_size: Callable[..., int]
    prepare: Callable[..., Any]
    run: Callable[[Any, torch.Tensor, Dict[str, Any]], torch.Tensor]


_IMPLS: Dict[str, _Impl] = {}
_PUBLIC_BACKENDS = ("auto",)


@dataclasses.dataclass(frozen=True)
class DecoAttentionOperands:
    """Result of :func:`deco_attention_prepare`: the implementation that prepared the call, its operands (views into
    the caller's workspace that hold until the workspace is written again) and the call's ``backend_options``."""

    impl: str
    operands: Any
    options: Dict[str, Any] = dataclasses.field(default_factory=dict)


# --- implementation "cute_dsl": the TensorRT-LLM DeCo-Attention CuTe DSL kernels -------------------------------------

# Options of the vendored api.py by the step that takes them; any other key is declined.
_CUTE_DSL_SIZE_OPTIONS = ("rank", "bases")
_CUTE_DSL_PREPARE_OPTIONS = ("rank", "bases", "rows", "grams", "basis")
_CUTE_DSL_RUN_OPTIONS = ("rescale_threshold",)
_CUTE_DSL_OPTIONS = _CUTE_DSL_PREPARE_OPTIONS + _CUTE_DSL_RUN_OPTIONS


@functools.cache
def _cute_dsl_module() -> Tuple[Optional[Any], Optional[str]]:
    """Import the vendored kernels once; return (module, None) or (None, reason)."""
    try:
        import cutlass
        from packaging.version import Version
    except ImportError as e:
        return None, f"nvidia-cutlass-dsl is not installed ({e})"
    version = getattr(cutlass, "__version__", "0")
    if Version(version) < Version(_DECO_MIN_DSL):
        return None, f"needs nvidia-cutlass-dsl >= {_DECO_MIN_DSL}, found {version}"
    try:
        from .cute_dsl.attention import deco_attention as mod
    except ImportError as e:
        return None, f"the kernels do not import with nvidia-cutlass-dsl {version}: {e}"
    return mod, None


def _cute_dsl_supports(
    device: torch.device, pv_format: Optional[str], options: Dict[str, Any]
) -> Optional[str]:
    unknown = sorted(set(options) - set(_CUTE_DSL_OPTIONS))
    if unknown:
        return f"unknown backend_options {unknown}; accepted: {list(_CUTE_DSL_OPTIONS)}"
    if device.type != "cuda":
        return f"needs a CUDA device, got {device}"
    mod, reason = _cute_dsl_module()
    if mod is None:
        return reason
    from .cute_dsl.attention.deco_attention import target

    try:
        arch = target.arch()
    except NotImplementedError as e:
        return str(e)
    # The kernel target is fixed per process (CUDA device 0, or CUTE_DSL_ARCH); a device of another arch is declined.
    cc = torch.cuda.get_device_capability(device)
    if cc != (arch.major, arch.minor):
        return f"kernels target {arch.name} in this process, but {device} is sm_{cc[0]}{cc[1]}"
    if pv_format is not None and pv_format not in mod.pv_formats():
        return f"pv_format {pv_format!r} is not offered on {arch.name}; offered: {mod.pv_formats()}"
    return None


def _pick(options: Dict[str, Any], keys: Tuple[str, ...]) -> Dict[str, Any]:
    return {k: options[k] for k in keys if k in options}


def _cute_dsl_workspace_size(batch, seq_len, heads, device, pv_format, options) -> int:
    kw = _pick(options, _CUTE_DSL_SIZE_OPTIONS)
    return _cute_dsl_module()[0].workspace_size(
        batch, seq_len, heads, device, pv_format, **kw
    )


def _token_pitch_strides(x):
    """Give a contiguous ``[B, S, H, D]`` tensor its canonical strides (the same addresses, no copy).

    ``is_contiguous()`` ignores the strides of size-1 dimensions, but the kernels take the token pitch from
    ``stride(1)`` and step batch elements by ``S`` pitches: with ``S == 1`` a contiguous tensor can carry any
    ``stride(1)``. Views of a fused projection are not contiguous and keep their pitch.
    """
    if not torch.is_tensor(x) or x.dim() != 4 or not x.is_contiguous():
        return x
    _, S, H, D = x.shape
    canonical = (S * H * D, H * D, D, 1)
    if x.stride() == canonical:
        return x
    return x.as_strided(x.shape, canonical, x.storage_offset())


def _cute_dsl_prepare(q, k, v, workspace, pv_format, valid_seq_lens, options):
    q, k, v = (_token_pitch_strides(x) for x in (q, k, v))
    kw = _pick(options, _CUTE_DSL_PREPARE_OPTIONS)
    return _cute_dsl_module()[0].prepare(
        q, k, v, workspace, pv_format, valid_seq_lens=valid_seq_lens, **kw
    )


def _cute_dsl_run(operands, out, options):
    kw = _pick(options, _CUTE_DSL_RUN_OPTIONS)
    return _cute_dsl_module()[0].attention(operands, out, **kw)


_IMPLS["cute_dsl"] = _Impl(
    _cute_dsl_supports, _cute_dsl_workspace_size, _cute_dsl_prepare, _cute_dsl_run
)


# --- public API --------------------------------------------------------------------------------------------------------


def _select(
    backend: str,
    device: torch.device,
    pv_format: Optional[str],
    options: Optional[Dict[str, Any]],
):
    if backend not in _PUBLIC_BACKENDS:
        raise ValueError(
            f"backend {backend!r} is not supported; accepted: {list(_PUBLIC_BACKENDS)}"
        )
    options = dict(options or {})
    key = tuple(sorted((k, _key_value(v)) for k, v in options.items()))
    name = _select_impl(device, pv_format, key)
    return name, _IMPLS[name], options


def _key_value(v: Any) -> Any:
    """The part of an option value that supports() may read: tensors (alone or in a pair) drop out, lists become
    tuples."""
    if torch.is_tensor(v):
        return None
    if isinstance(v, (tuple, list)):
        return None if any(torch.is_tensor(x) for x in v) else tuple(v)
    return v


# supports() decides from the option names and non-tensor values only, so the verdict is cached per call signature.
@functools.lru_cache(maxsize=256)
def _select_impl(
    device: torch.device, pv_format: Optional[str], option_key: Tuple[Any, ...]
) -> str:
    reasons = []
    for name, impl in _IMPLS.items():
        reason = impl.supports(device, pv_format, dict(option_key))
        if reason is None:
            return name
        reasons.append(f"{name}: {reason}")
    raise NotImplementedError(
        "deco_attention has no implementation for this call: " + "; ".join(reasons)
    )


@flashinfer_api
def deco_attention_workspace_size(
    batch: int,
    seq_len: int,
    heads: int,
    device: torch.device | str = "cuda",
    pv_format: Optional[str] = None,
    backend: str = "auto",
    backend_options: Optional[Dict[str, Any]] = None,
) -> int:
    """Return the bytes of ``uint8`` workspace one call of shape ``[batch, seq_len, heads, 128]`` needs on ``device``.

    Args:
        batch: batch size ``B``.
        seq_len: tokens per batch element ``S``; with ``valid_seq_lens`` the padded length.
        heads: heads ``H``.
        device: the CUDA device of the call; ``"cuda"`` is the current device.
        pv_format: ``"fp8"`` (every supported GPU; the default, ``None``) or ``"nvfp4"`` (SM120). On SM120 the FP8
            kernel takes sequences of at least 128 tokens and the NVFP4 kernel any length.
        backend: ``"auto"``.
        backend_options: options of the implementation. The current one (TensorRT-LLM DeCo-Attention) takes:

            * ``rank``: compensation channels ``(r_q, r_k)`` of the Q- and K-residual terms, multiples of 16 from 0
              with ``r_q + r_k`` at most 64 (128 on SM107); an int ``r`` is ``(r, r)`` and a ``None`` count is the
              default, 32 each (64 on SM107).
            * ``bases``: ``"shared"`` (default) or ``"separate"`` eigenbases for the two terms.
            * in :func:`deco_attention_prepare` also one of ``rows`` (int32 tokens the Gram matrices are estimated on,
              one tensor or a pair for Q and K), ``grams`` (FP32 ``[2, B, H, 128, 128]`` Gram matrices of Q and K) or
              ``basis`` (``operands.operands.basis`` of an earlier call, which skips the eigensolver). With none of
              them, 1/256 of the tokens (at least twice the larger term's channels and at least 64) are drawn and
              mapped into each valid prefix. TensorRT-LLM VisualGen draws 1/64 of the tokens, at least 1024: pass
              ``rows=sample_rows(seq_len, device, rank, tokens, rate=1 / 64, min_rows=1024)`` from the vendored
              module for that.
            * in :func:`deco_attention_run` also ``rescale_threshold`` (binades a key tile may exceed a row's anchor
              before the output is rescaled; one of the vendored ``rescale_thresholds(pv_format)``).

            The vendored ``README.md`` and ``api.py`` document each in full.
    """
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    _, impl, options = _select(backend, device, pv_format, backend_options)
    return impl.workspace_size(batch, seq_len, heads, device, pv_format, options)


@flashinfer_api
def deco_attention_prepare(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    workspace: torch.Tensor,
    pv_format: Optional[str] = None,
    valid_seq_lens: Optional[torch.Tensor] = None,
    backend: str = "auto",
    backend_options: Optional[Dict[str, Any]] = None,
) -> DecoAttentionOperands:
    """Quantize and compensate ``q``, ``k``, ``v`` into ``workspace``; return the operands of
    :func:`deco_attention_run`. Enqueued on the current stream.

    CUDA graphs: a call is capturable once the same variant (device, shape, ``pv_format``, ``backend_options`` and
    whether ``valid_seq_lens`` is given) has run eagerly; that first call compiles the kernels and builds per-device
    constants, which a capture refuses.

    A workspace holds one call at a time: do not prepare into it, or run its operands, while a run that uses it may
    still execute (on another stream, for example); give concurrent calls their own workspaces.

    Args:
        q, k, v: BF16 ``[B, S, H, 128]`` on one device at 256-byte aligned addresses: contiguous, or slices of a fused
            ``[B, S, Hq + 2 Hkv, 128]`` projection.
        workspace: contiguous 1-D ``uint8`` of at least :func:`deco_attention_workspace_size` bytes on that device.
        valid_seq_lens: optional int32 ``[B]``: batch element ``b`` attends its first ``valid_seq_lens[b]`` tokens and
            its output rows past them are zero. Read in place on the device by both the preparation and the run: keep
            the values unchanged until the run finishes.
        pv_format, backend, backend_options: as in :func:`deco_attention_workspace_size`.
    """
    name, impl, options = _select(backend, q.device, pv_format, backend_options)
    with torch.cuda.device(q.device):
        return DecoAttentionOperands(
            name,
            impl.prepare(q, k, v, workspace, pv_format, valid_seq_lens, options),
            options,
        )


@flashinfer_api
def deco_attention_run(
    operands: DecoAttentionOperands, out: torch.Tensor
) -> torch.Tensor:
    """Run the attention on the result of :func:`deco_attention_prepare`, with the ``backend_options`` given there;
    fill and return ``out``. Enqueued on the current stream.

    Args:
        operands: the result of :func:`deco_attention_prepare`; its workspace must not be prepared into again before
            this run finishes.
        out: contiguous BF16 ``[B, S, H, 128]`` of the prepared shape, on the prepared device.
    """
    if not isinstance(operands, DecoAttentionOperands):
        raise ValueError("operands is not a result of deco_attention_prepare")
    with torch.cuda.device(out.device):
        return _IMPLS[operands.impl].run(operands.operands, out, operands.options)


@flashinfer_api(trace=deco_attention_trace)
def deco_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    workspace: Optional[torch.Tensor] = None,
    pv_format: Optional[str] = None,
    valid_seq_lens: Optional[torch.Tensor] = None,
    backend: str = "auto",
    backend_options: Optional[Dict[str, Any]] = None,
) -> torch.Tensor:
    """DeCo attention ``softmax(q k^T / sqrt(128)) v`` per head in one call: :func:`deco_attention_prepare` then
    :func:`deco_attention_run`.

    ``out`` and ``workspace`` are allocated when not given; pass both to capture the call in a CUDA graph.
    See :func:`deco_attention_prepare` for the arguments.
    """
    if workspace is None:
        if not torch.is_tensor(q) or q.dim() != 4:
            raise ValueError("q must be a BF16 tensor [B, S, H, 128]")
        B, S, H, _ = q.shape
        size = deco_attention_workspace_size(
            B, S, H, q.device, pv_format, backend, backend_options
        )
        workspace = torch.empty(size, dtype=torch.uint8, device=q.device)
    if out is None:
        out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    operands = deco_attention_prepare(
        q, k, v, workspace, pv_format, valid_seq_lens, backend, backend_options
    )
    return deco_attention_run(operands, out)
