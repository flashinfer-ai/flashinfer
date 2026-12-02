# Copyright (c) 2025 by FlashInfer team.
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

"""
TraceTemplate and associated classes for the fi_trace system.

Design
------
A :class:`TraceTemplate` describes the schema of a FlashInfer operation
independently from any specific Python function.  Templates live in
``flashinfer/trace/templates/`` and are referenced by the
``@flashinfer_api(trace=<template>)`` decorator.

Axis extraction is **automatic**: the extraction logic is derived from the
``dim_names`` of the ``Tensor`` inputs — no lambda functions required.

Example::

    from flashinfer.trace.template import TraceTemplate, Var, Const, Tensor, Scalar

    rmsnorm_trace = TraceTemplate(
        op_type="rmsnorm",
        axes={"num_tokens": Var(), "hidden_size": Const()},
        inputs={
            "input":  Tensor(["num_tokens", "hidden_size"]),
            "weight": Tensor(["hidden_size"]),
            "eps":    Scalar("float32"),
        },
        outputs={"output": Tensor(["num_tokens", "hidden_size"])},
    )
"""

from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import torch

# These are read lazily at each call so that the caller can set them after
# importing flashinfer (e.g. in scripts run with ``python -m``).


def _get_trace_dump_dir() -> Optional[str]:
    """Return the current FLASHINFER_TRACE_DUMP_DIR value (may be None)."""
    return os.environ.get("FLASHINFER_TRACE_DUMP_DIR")


def _is_trace_dump_enabled() -> bool:
    """Return True if auto-dump is currently enabled via FLASHINFER_TRACE_DUMP."""
    return os.environ.get("FLASHINFER_TRACE_DUMP", "0") not in ("0", "")


# Keep these module-level names for backwards compatibility with any code that
# imports them directly; they reflect the value at module-load time and are
# NOT updated if the env var changes later.
_TRACE_DUMP_DIR: Optional[str] = os.environ.get("FLASHINFER_TRACE_DUMP_DIR")
_TRACE_DUMP_ENABLED: bool = _is_trace_dump_enabled()

# In-memory deduplication: names of traces already written this process.
_DUMPED_NAMES: set = set()

# ---------------------------------------------------------------------------
# Dtype helpers
# ---------------------------------------------------------------------------

_DTYPE_MAP: Dict[torch.dtype, str] = {
    torch.float32: "float32",
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float8_e4m3fn: "float8_e4m3fn",
    torch.float8_e5m2: "float8_e5m2",
    torch.int32: "int32",
    torch.int64: "int64",
    torch.int8: "int8",
    torch.uint8: "uint8",
    torch.uint32: "uint32",
}


def _dtype_str(dtype: torch.dtype) -> str:
    return _DTYPE_MAP.get(dtype, str(dtype).replace("torch.", ""))


def default_tolerances(dtype: Union[torch.dtype, str]) -> Tuple[float, float]:
    """Return ``(rtol, atol)`` defaults for a trace correctness check.

    These defaults are intentionally conservative for low-precision inference
    data types. Template-specific ``check`` functions can override them by
    passing explicit ``rtol`` and ``atol`` to :func:`default_check`.
    """
    dtype_name = str(dtype).replace("torch.", "")
    if dtype_name in ("float64", "double"):
        return 1e-7, 1e-7
    if dtype_name in ("float32", "float"):
        return 1e-5, 1e-5
    if dtype_name in ("float16", "half"):
        return 1e-3, 1e-3
    if dtype_name == "bfloat16":
        return 1e-2, 1e-2
    if dtype_name.startswith("float8"):
        return 1e-1, 1e-1
    if dtype_name.startswith("float4") or "fp4" in dtype_name:
        return 1.0, 1.0
    return 0.0, 0.0


def _as_output_list(outputs: Any) -> List[Any]:
    if isinstance(outputs, list):
        return outputs
    if isinstance(outputs, tuple):
        return list(outputs)
    return [outputs]


def _cosine_similarity(actual: torch.Tensor, expected: torch.Tensor) -> float:
    actual = actual.reshape(-1).to(torch.float32)
    expected = expected.reshape(-1).to(torch.float32)
    finite = torch.isfinite(actual) & torch.isfinite(expected)
    if not finite.any():
        return 1.0
    actual = actual[finite]
    expected = expected[finite]
    actual_norm = torch.linalg.vector_norm(actual)
    expected_norm = torch.linalg.vector_norm(expected)
    if actual_norm.item() == 0 or expected_norm.item() == 0:
        return 1.0 if torch.equal(actual, expected) else 0.0
    return ((actual * expected).sum() / (actual_norm * expected_norm)).item()


def default_check(
    reference_outputs: Any,
    actual_outputs: Any,
    *,
    rtol: Optional[float] = None,
    atol: Optional[float] = None,
    max_mismatch_pct: float = 0.0,
    min_cos_sim: Optional[float] = 1.0 - 1e-3,
) -> bool:
    """Validate actual outputs against reference outputs.

    ``reference_outputs`` and ``actual_outputs`` may be lists/tuples,
    dictionaries with matching keys, or single output values. Tensor outputs
    are checked for shape equality, closeness, mismatch percentage, and cosine
    similarity. Non-floating tensors are checked exactly unless
    ``max_mismatch_pct`` allows mismatches. Non-tensor outputs use Python
    equality.
    """
    if isinstance(reference_outputs, dict) or isinstance(actual_outputs, dict):
        if not isinstance(reference_outputs, dict) or not isinstance(
            actual_outputs, dict
        ):
            return False
        if reference_outputs.keys() != actual_outputs.keys():
            return False
        refs = [reference_outputs[key] for key in reference_outputs]
        actuals = [actual_outputs[key] for key in reference_outputs]
    else:
        refs = _as_output_list(reference_outputs)
        actuals = _as_output_list(actual_outputs)

    if len(refs) != len(actuals):
        return False

    for ref, actual in zip(refs, actuals, strict=True):
        if isinstance(ref, torch.Tensor) != isinstance(actual, torch.Tensor):
            return False
        if not isinstance(ref, torch.Tensor):
            if ref != actual:
                return False
            continue

        if ref.shape != actual.shape:
            return False
        if ref.numel() == 0:
            continue

        ref_is_float = torch.is_floating_point(ref)
        actual_is_float = torch.is_floating_point(actual)
        if ref_is_float or actual_is_float:
            tolerance_dtype = actual.dtype if actual_is_float else ref.dtype
            default_rtol, default_atol = default_tolerances(tolerance_dtype)
            rtol_value = default_rtol if rtol is None else rtol
            atol_value = default_atol if atol is None else atol
            close = torch.isclose(
                actual.to(torch.float32),
                ref.to(torch.float32),
                rtol=rtol_value,
                atol=atol_value,
            )
            mismatch_pct = 100.0 * (1.0 - close.to(torch.float32).mean().item())
            if mismatch_pct > max_mismatch_pct:
                return False
            if min_cos_sim is not None:
                cos_sim = _cosine_similarity(actual, ref)
                if cos_sim < min_cos_sim:
                    return False
        else:
            matches = actual == ref
            mismatch_pct = 100.0 * (1.0 - matches.to(torch.float32).mean().item())
            if mismatch_pct > max_mismatch_pct:
                return False

    return True


def standard_check(
    reference_outputs: Any,
    actual_outputs: Any,
    *,
    rtol: Optional[float] = None,
    atol: Optional[float] = None,
    max_mismatch_pct: float = 0.0,
    min_cos_sim: Optional[float] = 1.0 - 1e-3,
) -> bool:
    """Default trace correctness check used when a template does not override it."""
    from flashinfer.trace import default_check

    return default_check(
        reference_outputs,
        actual_outputs,
        rtol=rtol,
        atol=atol,
        max_mismatch_pct=max_mismatch_pct,
        min_cos_sim=min_cos_sim,
    )


def _get_tensor(
    kwargs: Dict[str, Any],
    param: str,
    tuple_idx: Optional[int] = None,
    tensor_ok: bool = False,
) -> Optional[torch.Tensor]:
    """One declared tensor input, from the argument the API was called with.

    Some APIs take one parameter in more than one shape while their template
    describes only one. ``topk_ids`` is one packed int32 tensor or an
    ``(ids, weights)`` tuple depending on the caller; ``paged_kv_cache`` is one
    combined tensor or a ``(k, v)`` pair. When the caller passes the tensor
    form, the argument *is* the declared input rather than a tuple holding it.

    ``tensor_ok`` says the API whose template this is accepts that tensor form
    for this parameter, and is set on the descriptor rather than inferred.
    Dimensionality cannot decide it: a combined ``[pages, 2, ...]`` KV cache
    has the same rank as the ``k_cache`` a paged-KV template declares, so a
    rank test would bind it as one half and read the K/V selector as a real
    axis. Only a template that knows its API takes the single-tensor form sets
    this, and only its ``tuple_idx == 0`` declaration: the packed ``topk_ids``
    is not also the weights. Everything else stays absent, as before.
    """
    val = kwargs.get(param)
    if val is None:
        return None
    if tuple_idx is not None:
        if isinstance(val, (tuple, list)) and len(val) > tuple_idx:
            val = val[tuple_idx]
        elif isinstance(val, torch.Tensor) and tensor_ok and tuple_idx == 0:
            pass
        else:
            return None
    return val if isinstance(val, torch.Tensor) else None


# ---------------------------------------------------------------------------
# Init source rendering
# ---------------------------------------------------------------------------
# When a template provides an `init` callable, we embed its source in the
# dumped JSON so an external benchmark can extract and re-run it. Init
# bodies often call shared helpers (defined in
# ``flashinfer/trace/templates/_init_helpers.py``); to keep the embedded
# snippet self-contained, we inline the helper module's source ahead of the
# init function's source. Imports the snippet needs (`torch`, `math`) are
# prepended too.

_INIT_PREAMBLE = "from __future__ import annotations\nimport math\nimport torch\n\n"
_REFERENCE_PREAMBLE = (
    "from __future__ import annotations\n"
    "import math\n"
    "import torch\n"
    "import torch.nn.functional as F\n\n"
)


def _strip_future_imports(src: str) -> str:
    """Remove module-level future imports before inlining source into a snippet."""
    lines = [
        line
        for line in src.splitlines()
        if not line.strip().startswith("from __future__ import ")
    ]
    return "\n".join(lines) + ("\n" if src.endswith("\n") else "")


def _render_init_source(
    fn: Callable, const_axes: Optional[Dict[str, int]] = None
) -> str:
    """Return self-contained source code for *fn* suitable for embedding in JSON.

    Names in ``fn._trace_init_const_axes`` opt into replacing keyword-only
    defaults with the resolved Const values of this definition. Other init
    functions retain their original source.

    Layout::

        from __future__ import annotations
        import math
        import torch

        # ----- helpers -----
        <inlined contents of templates/_init_helpers.py, if importable>

        # ----- init dependencies -----
        <optional dependency functions>

        # ----- init -----
        <inspect.getsource(fn)>
    """
    import inspect  # noqa: PLC0415

    init_src = inspect.getsource(fn)
    bindings = {
        name: const_axes[name]
        for name in getattr(fn, "_trace_init_const_axes", ())
        if const_axes is not None and name in const_axes
    }
    if bindings:
        import ast  # noqa: PLC0415

        tree = ast.parse(init_src)
        definition = next(
            node for node in tree.body if isinstance(node, ast.FunctionDef)
        )
        for index, arg in enumerate(definition.args.kwonlyargs):
            if arg.arg in bindings:
                definition.args.kw_defaults[index] = ast.Constant(bindings[arg.arg])
        init_src = ast.unparse(tree) + "\n"

    helpers_src = ""
    try:
        from flashinfer.trace.templates import _init_helpers  # noqa: PLC0415

        helpers_src = _strip_future_imports(inspect.getsource(_init_helpers))
        # Strip the helper module's own copyright header / docstring? Keep it
        # — it's small, and stripping is fragile. The downstream consumer can
        # see exactly what helpers are available.
    except (ImportError, OSError, TypeError):
        helpers_src = ""

    parts = [_INIT_PREAMBLE]
    if helpers_src:
        parts.append("# ----- shared init helpers -----\n")
        parts.append(helpers_src)
        if not helpers_src.endswith("\n"):
            parts.append("\n")
        parts.append("\n")
    dependencies = tuple(getattr(fn, "_trace_init_dependencies", ()))
    if dependencies:
        parts.append("# ----- init dependencies -----\n")
        for dep in dependencies:
            dep_src = inspect.getsource(dep)
            parts.append(dep_src)
            if not dep_src.endswith("\n"):
                parts.append("\n")
            parts.append("\n")
    parts.append("# ----- init -----\n")
    parts.append(init_src)
    return "".join(parts)


def _render_reference_source(fn: Callable) -> str:
    """Return reference source with imports needed for standalone exec().

    Module-level helper functions the reference calls must be listed in a
    ``_trace_reference_dependencies`` attribute on *fn* (mirroring
    ``_trace_init_dependencies`` for init functions); their sources are
    inlined ahead of the reference so the rendered string is runnable
    standalone.
    """
    import inspect  # noqa: PLC0415

    parts = [_REFERENCE_PREAMBLE]
    dependencies = tuple(getattr(fn, "_trace_reference_dependencies", ()))
    if dependencies:
        parts.append("# ----- reference dependencies -----\n")
        for dep in dependencies:
            dep_src = inspect.getsource(dep)
            parts.append(dep_src)
            if not dep_src.endswith("\n"):
                parts.append("\n")
            parts.append("\n")
        parts.append("# ----- reference -----\n")
    parts.append(inspect.getsource(fn))
    return "".join(parts)


# ---------------------------------------------------------------------------
# Axis markers
# ---------------------------------------------------------------------------


class Var:
    """Runtime-variable axis (e.g., ``batch_size``, ``seq_len``)."""

    def __init__(self, description: str = "") -> None:
        self.description = description


class Const:
    """Compile-time-constant axis (e.g., ``hidden_size``, ``num_heads``).

    Parameters
    ----------
    description:
        Human-readable description included in the JSON.
    abbrev:
        Short prefix used in the auto-generated file name.

        * ``None`` (default) — use the axis name as-is (backwards compatible).
        * ``""`` — omit this axis from the file name entirely.
        * Any other string — use that as the prefix, e.g. ``"h"`` produces
          ``h32`` for ``num_qo_heads=32``.
    value:
        Optional fixed integer value. When provided, tracing resolves this
        axis without requiring a tensor or scalar argument to carry it.
    extract:
        Optional callable ``(kwargs) -> Optional[int]`` that derives the value
        from the call's arguments. ``None`` means "not in this call": the axis
        is then left out of the definition (name and ``axes``), so adding a
        derived axis does not change existing definitions.
    """

    def __init__(
        self,
        description: str = "",
        abbrev: Optional[str] = None,
        value: Optional[int] = None,
        extract: Optional[Callable[[Dict[str, Any]], Optional[int]]] = None,
    ) -> None:
        if value is not None and type(value) is not int:
            raise TypeError("Const value must be an integer or None")
        if value is not None and extract is not None:
            raise TypeError("Const takes either value or extract, not both")
        self.description = description
        self.abbrev = abbrev
        self.value = value
        self.extract = extract


# ---------------------------------------------------------------------------
# Input / Output descriptors
# ---------------------------------------------------------------------------


class Tensor:
    """Descriptor for a tensor input or output.

    Parameters
    ----------
    dim_names:
        Ordered list of axis names for each tensor dimension.
    param:
        Python parameter name to look up in ``kwargs``.  Defaults to the
        key name in the ``inputs``/``outputs`` dict.
    tuple_idx:
        When the parameter is a tuple (e.g. ``paged_kv_cache=(k, v)``),
        the index into that tuple.
    tensor_ok:
        Whether the API also accepts this parameter as one plain tensor in
        place of that tuple. Only an API whose call form allows a single
        combined tensor sets it (the routed MoE's packed ``topk_ids``); a
        paged-KV parameter whose combined form is a distinct layout does not,
        because the combined tensor would otherwise be read as one half.
    dtype:
        For *outputs*: explicit dtype string such as ``"float32"``.
        For *inputs*: ignored — dtype is read from the actual tensor.
    dtype_from:
        For *outputs*: name of an input ``param`` whose dtype to copy.
        Takes precedence over ``dtype`` when both are set.
    dtype_from_scalar:
        For *outputs*: name of an optional dtype-valued scalar to use when the
        tensor named by ``dtype_from`` is absent. Takes precedence over
        ``dtype`` but not over ``dtype_from``.
    optional:
        Whether the tensor may be absent.
    description:
        Human-readable description (included in the JSON).
    """

    def __init__(
        self,
        dim_names: List[str],
        *,
        param: Optional[str] = None,
        tuple_idx: Optional[int] = None,
        tensor_ok: bool = False,
        dtype: Optional[str] = None,
        dtype_from: Optional[str] = None,
        dtype_from_scalar: Optional[str] = None,
        optional: bool = False,
        description: str = "",
    ) -> None:
        self.dim_names = dim_names
        self.param = param
        self.tuple_idx = tuple_idx
        self.tensor_ok = tensor_ok
        self.dtype = dtype
        self.dtype_from = dtype_from
        self.dtype_from_scalar = dtype_from_scalar
        self.optional = optional
        self.description = description


class Scalar:
    """Descriptor for a scalar (non-tensor) input.

    Parameters
    ----------
    dtype:
        Fixed dtype string (e.g. ``"float32"``).
    param:
        Python parameter name. Defaults to the key name in the dict.
    optional:
        Whether the scalar may be absent.
    description:
        Human-readable description.
    """

    def __init__(
        self,
        dtype: str = "float32",
        *,
        param: Optional[str] = None,
        optional: bool = False,
        description: str = "",
    ) -> None:
        self.dtype = dtype
        self.param = param
        self.optional = optional
        self.description = description


# ---------------------------------------------------------------------------
# TraceTemplate
# ---------------------------------------------------------------------------


class TraceTemplate:
    """Complete schema for generating a flashinfer-bench definition JSON.

    Parameters
    ----------
    op_type:
        Operation type string (e.g. ``"rmsnorm"``, ``"gqa_paged"``).
    name_prefix:
        Short, human-readable prefix used in the generated file name and the
        ``name`` field of the JSON.  When *None* (default) the prefix falls
        back to ``op_type``.  Set this explicitly when two templates share the
        same ``op_type`` and would otherwise produce identical file names
        (e.g. ``"gqa_paged_decode"`` vs ``"gqa_paged_prefill"`` both have
        ``op_type="gqa_paged"``).
    axes:
        Ordered ``dict`` of ``axis_name → Var() | Const()``.
    inputs:
        Ordered ``dict`` of ``json_name → Tensor | Scalar``.
    outputs:
        Ordered ``dict`` of ``json_name → Tensor | Scalar``.
    reference:
        Optional Python callable that implements the reference computation.
    check:
        Optional Python callable that validates reference output lists against
        actual output lists and returns ``True`` when they pass. When omitted,
        ``standard_check`` is used. The recommended signature is
        ``check(reference_outputs, actual_outputs, **thresholds)``.
    init:
        Optional Python callable that returns a dict of valid inputs for the
        API, given the template's ``Var`` axes as keyword-only arguments.

        Convention::

            def _<name>_init(*, <var_axis_1>, <var_axis_2>=..., ...,
                             device="cuda", seed=0):
                ...
                return {<param_name>: tensor_or_scalar, ...}

        Var axes are required keyword-only arguments; Const axes are baked
        into the function body. Per-tensor dtypes are also baked in — the
        init has no global ``dtype`` knob because inputs to most APIs are
        heterogeneous (e.g. FP8 GEMM mixes fp8 matrices, fp32 scales, int
        indices). Callers who want to sweep dtypes should cast the
        returned tensors. The returned dict's keys are the API's Python
        parameter names so ``api(**init(...))`` works directly.

        For wrapper-class APIs (paged decode/prefill, MLA), the init returns
        ``{"plan": {...}, "run": {...}}`` so the caller can call
        ``wrapper.plan(**inputs["plan"])`` then ``wrapper.run(**inputs["run"])``.

        The function's source is embedded in the dumped JSON (under the
        ``"init"`` key) so an external benchmark can extract and re-run it.
        An init may list keyword-only parameters in ``_trace_init_const_axes``
        to specialize their defaults from each definition's resolved Const axes.
    constraints:
        Optional list of Python-expression strings (flashinfer-bench schema).
    tags:
        Additional tags (beyond the mandatory ``fi_api:...`` tag).
    description:
        Description field for the output JSON.
    """

    def __init__(
        self,
        op_type: str,
        axes: Dict[str, Union[Var, Const]],
        inputs: Dict[str, Union[Tensor, Scalar]],
        outputs: Dict[str, Union[Tensor, Scalar]],
        *,
        name_prefix: Optional[str] = None,
        reference: Optional[Callable] = None,
        check: Optional[Callable] = None,
        init: Optional[Callable] = None,
        constraints: Optional[List[str]] = None,
        tags: Optional[List[str]] = None,
        description: str = "",
    ) -> None:
        self.op_type = op_type
        self.name_prefix = name_prefix
        self.axes = axes
        self.inputs = inputs
        self.outputs = outputs
        self.reference = reference
        self.check = standard_check if check is None else check
        self.init = init
        self.constraints = constraints or []
        self.tags = tags or []
        self.description = description

    # ------------------------------------------------------------------
    # Axis extraction (automatic)
    # ------------------------------------------------------------------

    def _build_axis_extractors(
        self,
    ) -> Dict[str, Callable[[Dict[str, Any]], Optional[int]]]:
        """Build per-axis extraction callables from tensor dim_names or scalars.

        For each axis, pick a source that is *always present* in a generated
        trace sample, in priority order:

          0. an explicit ``Const(value=...)`` or ``Const(extract=...)``;
          1. a required (non-optional) ``Tensor`` whose ``dim_names`` include
             the axis — read ``shape[dim_idx]``;
          2. a ``Scalar`` input named after the axis — read the kwarg value;
          3. an *optional* ``Tensor`` as a last resort;
          4. a scalar kwarg matching the axis name.

        Optional tensors are deprioritized because trace samples omit optional
        inputs: reading their shape would return ``None`` and leave a ``Const``
        axis without a value (e.g. ``top_k``, whose only tensor source is the
        optional ``pre_idx`` but which is always passed as a scalar).
        """
        extractors: Dict[str, Callable[[Dict[str, Any]], Optional[int]]] = {}

        def _make_tensor_extractor(
            p: str, ti: Optional[int], di: int, tensor_ok: bool
        ) -> Callable[[Dict[str, Any]], Optional[int]]:
            def extractor(kw: Dict[str, Any]) -> Optional[int]:
                t = _get_tensor(kw, p, ti, tensor_ok)
                if t is None or di >= t.ndim:
                    return None
                return int(t.shape[di])

            return extractor

        def _make_scalar_extractor(
            name: str,
        ) -> Callable[[Dict[str, Any]], Optional[int]]:
            def extractor(kw: Dict[str, Any]) -> Optional[int]:
                val = kw.get(name)
                if val is None:
                    return None
                try:
                    return int(val)
                except (TypeError, ValueError):
                    return None

            return extractor

        def _make_fixed_extractor(
            value: int,
        ) -> Callable[[Dict[str, Any]], Optional[int]]:
            def extractor(_kw: Dict[str, Any]) -> Optional[int]:
                return value

            return extractor

        def _tensor_source(
            axis_name: str, allow_optional: bool
        ) -> Optional[Callable[[Dict[str, Any]], Optional[int]]]:
            for json_key, descriptor in self.inputs.items():
                if not isinstance(descriptor, Tensor):
                    continue
                if descriptor.optional and not allow_optional:
                    continue
                if axis_name not in descriptor.dim_names:
                    continue
                param = descriptor.param if descriptor.param is not None else json_key
                return _make_tensor_extractor(
                    param,
                    descriptor.tuple_idx,
                    descriptor.dim_names.index(axis_name),
                    descriptor.tensor_ok,
                )
            return None

        for axis_name in self.axes:
            marker = self.axes[axis_name]
            extractor: Optional[Callable[[Dict[str, Any]], Optional[int]]]
            # 0. Explicitly fixed or derived Const.
            if isinstance(marker, Const) and marker.value is not None:
                extractor = _make_fixed_extractor(marker.value)
            elif isinstance(marker, Const) and marker.extract is not None:
                extractor = marker.extract
            else:
                extractor = None
            # 1. Required tensor whose shape carries the axis.
            if extractor is None:
                extractor = _tensor_source(axis_name, allow_optional=False)
            # 2. Scalar input named after the axis (always present).
            if extractor is None:
                scalar_desc = self.inputs.get(axis_name)
                if isinstance(scalar_desc, Scalar):
                    param = (
                        scalar_desc.param
                        if scalar_desc.param is not None
                        else axis_name
                    )
                    extractor = _make_scalar_extractor(param)
            # 3. Optional tensor, best-effort (None when the sample omits it).
            if extractor is None:
                extractor = _tensor_source(axis_name, allow_optional=True)
            # 4. Fallback: scalar kwarg by axis name (undeclared integer args).
            if extractor is None:
                extractor = _make_scalar_extractor(axis_name)
            extractors[axis_name] = extractor

        return extractors

    def definition_name(self, axis_values: Dict[str, int]) -> str:
        """Definition name for a concrete const-axis vector.

        ``name_prefix`` (or ``op_type`` fallback) followed by each const axis's
        ``abbrev`` + value (``abbrev=""`` omits the axis; ``abbrev=None`` uses the
        axis name). This is the single source of truth for the naming convention,
        shared by :meth:`build_fi_trace_fn` (trace time) and ``trace_apply``'s
        name-routing (apply time), so the two always agree.
        """
        prefix = self.name_prefix if self.name_prefix is not None else self.op_type
        parts = []
        for n, marker in self.axes.items():
            if not isinstance(marker, Const) or n not in axis_values:
                continue
            pfx = marker.abbrev if marker.abbrev is not None else n
            if pfx == "":
                continue
            parts.append(f"{pfx}{axis_values[n]}")
        return prefix + ("_" + "_".join(parts) if parts else "")

    # ------------------------------------------------------------------
    # fi_trace callable factory
    # ------------------------------------------------------------------

    def build_fi_trace_fn(self, fi_api: str) -> Callable[..., Dict[str, Any]]:
        """Return a ``fi_trace(save_dir=None, **kwargs)`` callable.

        Parameters
        ----------
        fi_api:
            Fully qualified Python name of the decorated function
            (e.g. ``"flashinfer.norm.rmsnorm"``).
        """
        axis_extractors = self._build_axis_extractors()
        template = self  # capture in closure

        def fi_trace(
            save_dir: Optional[Union[str, Path]] = None,
            name: Optional[str] = None,
            **kwargs: Any,
        ) -> Dict[str, Any]:
            # ── 1. Extract axis values ─────────────────────────────────────
            axis_values: Dict[str, int] = {}
            for axis_name, extractor in axis_extractors.items():
                try:
                    val = extractor(kwargs)
                    if val is not None:
                        axis_values[axis_name] = val
                except Exception:
                    pass

            # ── 3. Build "axes" section ────────────────────────────────────
            axes_json: Dict[str, Any] = {}
            for axis_name, marker in template.axes.items():
                is_var = isinstance(marker, Var)
                if (
                    isinstance(marker, Const)
                    and marker.extract is not None
                    and axis_name not in axis_values
                ):
                    continue  # derived axis not present in this call
                entry: Dict[str, Any] = {"type": "var" if is_var else "const"}
                if not is_var and axis_name in axis_values:
                    entry["value"] = axis_values[axis_name]
                if marker.description:
                    entry["description"] = marker.description
                axes_json[axis_name] = entry

            # ── 4. Build "inputs" section ──────────────────────────────────
            inputs_json: Dict[str, Any] = {}
            for json_key, descriptor in template.inputs.items():
                if isinstance(descriptor, Scalar):
                    entry = {"shape": None, "dtype": descriptor.dtype}
                else:
                    param = (
                        descriptor.param if descriptor.param is not None else json_key
                    )
                    t = _get_tensor(
                        kwargs,
                        param,
                        descriptor.tuple_idx,
                        descriptor.tensor_ok,
                    )
                    if t is not None:
                        input_dtype = _dtype_str(t.dtype)
                    elif descriptor.optional and descriptor.dtype is not None:
                        input_dtype = descriptor.dtype
                    else:
                        input_dtype = "unknown"
                    entry = {
                        "shape": descriptor.dim_names,
                        "dtype": input_dtype,
                    }
                if descriptor.optional:
                    entry["optional"] = True
                if descriptor.description:
                    entry["description"] = descriptor.description
                inputs_json[json_key] = entry

            # ── 5. Build "outputs" section ─────────────────────────────────
            outputs_json: Dict[str, Any] = {}
            for json_key, descriptor in template.outputs.items():
                if isinstance(descriptor, Scalar):
                    entry = {"shape": None, "dtype": descriptor.dtype}
                else:
                    # Resolve dtype for outputs
                    dtype: str
                    if descriptor.dtype_from is not None:
                        ref_param = descriptor.dtype_from
                        ref_t = _get_tensor(kwargs, ref_param)
                        if ref_t is not None:
                            dtype = _dtype_str(ref_t.dtype)
                        elif (
                            descriptor.dtype_from_scalar is not None
                            and kwargs.get(descriptor.dtype_from_scalar) is not None
                        ):
                            dtype = _dtype_str(kwargs[descriptor.dtype_from_scalar])
                        else:
                            # dtype_from may reference an output param that is
                            # absent when tracing symbolically; fall back to the
                            # explicit dtype if one is declared.
                            dtype = (
                                descriptor.dtype
                                if descriptor.dtype is not None
                                else "unknown"
                            )
                    elif descriptor.dtype is not None:
                        dtype = descriptor.dtype
                    else:
                        # Auto-infer: find first input tensor with overlapping dims
                        dtype = "unknown"
                        for in_key, in_desc in template.inputs.items():
                            if not isinstance(in_desc, Tensor):
                                continue
                            if any(
                                d in in_desc.dim_names for d in descriptor.dim_names
                            ):
                                in_param = (
                                    in_desc.param
                                    if in_desc.param is not None
                                    else in_key
                                )
                                ref_t = _get_tensor(
                                    kwargs,
                                    in_param,
                                    in_desc.tuple_idx,
                                    in_desc.tensor_ok,
                                )
                                if ref_t is not None:
                                    dtype = _dtype_str(ref_t.dtype)
                                    break
                    entry = {"shape": descriptor.dim_names, "dtype": dtype}
                if descriptor.optional:
                    entry["optional"] = True
                # The API parameter this output is written into (out= buffer or,
                # for in-place APIs, an input buffer); consumed by trace_apply.
                if getattr(descriptor, "param", None) is not None:
                    entry["param"] = descriptor.param
                if descriptor.description:
                    entry["description"] = descriptor.description
                outputs_json[json_key] = entry

            # ── 6. Resolve name (explicit override or auto-generate) ──────
            if name is None:
                name = template.definition_name(axis_values)

            # ── 7. Assemble definition ─────────────────────────────────────
            all_tags = [f"fi_api:{fi_api}"] + template.tags
            result: Dict[str, Any] = {
                "name": name,
                "description": template.description,
                "op_type": template.op_type,
                "tags": all_tags,
                "axes": axes_json,
            }
            if template.constraints:
                result["constraints"] = template.constraints
            result["inputs"] = inputs_json
            result["outputs"] = outputs_json
            if template.reference is not None:
                with contextlib.suppress(OSError, TypeError):
                    result["reference"] = _render_reference_source(template.reference)
            if template.check is not None:
                with contextlib.suppress(OSError, TypeError):
                    import inspect  # noqa: PLC0415

                    result["check"] = inspect.getsource(template.check)
            if template.init is not None:
                with contextlib.suppress(OSError, TypeError):
                    result["init"] = _render_init_source(
                        template.init,
                        {
                            axis: entry["value"]
                            for axis, entry in axes_json.items()
                            if entry["type"] == "const" and "value" in entry
                        },
                    )

            # ── 8. Write JSON file if requested ───────────────────────────
            # Deduplication only applies to auto-dump (save_dir=None): once a
            # named trace has been auto-dumped this process, skip re-writing it.
            # Explicit save_dir= calls always write (no dedup).
            effective_dir = save_dir if save_dir is not None else _get_trace_dump_dir()
            _is_auto_dump = save_dir is None
            if effective_dir is not None and (
                not _is_auto_dump or name not in _DUMPED_NAMES
            ):
                out_dir = Path(effective_dir)
                out_dir.mkdir(parents=True, exist_ok=True)
                out_path = out_dir / f"{name}.json"
                out_path.write_text(json.dumps(result, indent=2))
                if _is_auto_dump:
                    _DUMPED_NAMES.add(name)

            return result

        fi_trace.__doc__ = (
            f"Generate a flashinfer-bench definition JSON for op_type='{self.op_type}'.\n\n"
            f"FlashInfer API: {fi_api}\n"
        )
        return fi_trace
