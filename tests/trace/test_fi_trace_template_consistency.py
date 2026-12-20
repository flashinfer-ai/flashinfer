# Copyright (c) 2025-2026 by FlashInfer team.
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
TraceTemplate consistency tests.

These tests act as "linters" for trace templates. They catch mistakes like:
  - Wrong parameter names in the template (param= mismatch with the API)
  - Const axes that can never get a value (not in any tensor's dim_names)
  - fi_trace() returning "unknown" dtypes or missing Const-axis values

Two levels of checking
----------------------
1. **Structural** (no GPU, no real tensors): verify that every ``param=``
   reference in the template exists in the decorated function's signature,
   and that every ``Const`` axis has at least one tensor source.

2. **End-to-end** (CPU tensors, no GPU): call ``fi_trace`` with minimal
   auto-generated tensors and assert the returned dict is complete.

How to add a new template
--------------------------
When you add ``@flashinfer_api(trace=my_trace)`` to the first traced function
in a module, add that module to ``_TRACE_REGISTRATION_MODULES`` in
``tests.trace.template_registry``.  Add a targeted end-to-end test when the
generic checks are insufficient.  See the docstring in
``flashinfer/trace/templates/__init__.py`` for the full how-to guide.
"""

import ast
import inspect
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Tuple

import pytest
import torch

from flashinfer.trace.template import Const, Scalar, Tensor, TraceTemplate, Var
from tests.trace.template_registry import collect_registered_trace_templates

# ---------------------------------------------------------------------------
# Structural checker utilities
# ---------------------------------------------------------------------------


_DSV41_WRITER_BYTES = {"fp4": 288, "fp8": 528}


def _dsv41_writers(fmt):
    from flashinfer.mla import (
        dsv41_fp4_quantize_append_sparse_mla_cache,
        dsv41_fp4_quantize_pack_sparse_mla_cache,
        dsv41_fp8_quantize_append_sparse_mla_cache,
        dsv41_fp8_quantize_pack_sparse_mla_cache,
    )

    return {
        "fp4": (
            dsv41_fp4_quantize_pack_sparse_mla_cache,
            dsv41_fp4_quantize_append_sparse_mla_cache,
        ),
        "fp8": (
            dsv41_fp8_quantize_pack_sparse_mla_cache,
            dsv41_fp8_quantize_append_sparse_mla_cache,
        ),
    }[fmt]


@pytest.mark.parametrize("fmt", ["fp4", "fp8"])
@pytest.mark.parametrize("input_layout", ["3d", "hnd", "nhd"])
@pytest.mark.parametrize("kv_layout", [None, "HND", "NHD"])
def test_dsv41_pack_trace(fmt, input_layout, kv_layout, tmp_path):
    import json

    pack, _ = _dsv41_writers(fmt)
    bpt = _DSV41_WRITER_BYTES[fmt]
    shapes = {"3d": (2, 8, 512), "hnd": (2, 1, 8, 512), "nhd": (2, 8, 1, 512)}
    latent = torch.empty(shapes[input_layout], dtype=torch.float16)
    kwargs = {} if kv_layout is None else {"kv_layout": kv_layout}
    definition = pack.fi_trace(latent_kv=latent, save_dir=tmp_path, **kwargs)
    axes = {
        key: value["value"]
        for key, value in definition["axes"].items()
        if value["type"] == "const"
    }
    axes["num_pages"] = 2
    assert (
        tuple(axes[d] for d in definition["inputs"]["latent_kv"]["shape"])
        == latent.shape
    )
    output = definition["outputs"]["cache"]
    expected = (2, 8, 1, bpt) if kv_layout == "NHD" else (2, 1, 8, bpt)
    assert tuple(axes[d] for d in output["shape"]) == expected
    assert definition["tags"][1] == f"quantization:{fmt}"
    assert output["dtype"] == "uint8"
    assert definition["inputs"]["latent_kv"]["dtype"] == "float16"
    assert definition["inputs"]["kv_layout"]["dtype"] == "string"
    assert "per-token" in output["description"]
    assert (
        json.loads((tmp_path / f"{definition['name']}.json").read_text()) == definition
    )


@pytest.mark.parametrize("fmt", ["fp4", "fp8"])
@pytest.mark.parametrize("latent_shape", [(6, 512), (2, 3, 512), (2, 1, 3, 512)])
@pytest.mark.parametrize("cache_form", ["flat", "3d", "hnd", "nhd"])
def test_dsv41_append_trace(fmt, latent_shape, cache_form):
    _, append = _dsv41_writers(fmt)
    bpt = _DSV41_WRITER_BYTES[fmt]
    cache_shape = {
        "flat": (2, 8 * bpt),
        "3d": (2, 8, bpt),
        "hnd": (2, 1, 8, bpt),
        "nhd": (2, 8, 1, bpt),
    }[cache_form]
    latent = torch.empty(latent_shape, dtype=torch.bfloat16)
    cache = torch.empty((4, *cache_shape[1:]), dtype=torch.uint8)[::2]
    definition = append.fi_trace(
        latent_kv=latent, slot_mapping=torch.empty(6, dtype=torch.int64), cache=cache
    )
    axes = {
        key: value["value"]
        for key, value in definition["axes"].items()
        if value["type"] == "const"
    }
    inputs = definition["inputs"]
    for name, tensor in (
        ("latent_kv", latent),
        ("slot_mapping", torch.empty(6)),
        ("cache", cache),
    ):
        assert len(inputs[name]["shape"]) == tensor.ndim
        for dim, size in zip(inputs[name]["shape"], tensor.shape, strict=True):
            if dim in axes:
                assert axes[dim] == size
            axes[dim] = size
    assert all(eval(constraint, {}, axes) for constraint in definition["constraints"])
    assert inputs["slot_mapping"]["dtype"] == "int64"
    assert inputs["latent_kv"]["dtype"] == "bfloat16"
    assert definition["outputs"]["cache"]["shape"] == inputs["cache"]["shape"]
    assert definition["outputs"]["cache"]["dtype"] == "uint8"
    assert "None" in definition["description"]
    assert "lowest-index" in inputs["slot_mapping"]["description"]
    assert "Page-strided" in inputs["cache"]["description"]


@pytest.mark.parametrize("fmt", ["fp4", "fp8"])
def test_dsv41_cache_autodump(fmt, tmp_path, monkeypatch):
    import json

    pack, append = _dsv41_writers(fmt)
    from flashinfer.trace import template
    from flashinfer.utils import get_compute_capability

    if not torch.cuda.is_available() or get_compute_capability(
        torch.device("cuda")
    ) not in ((12, 0), (12, 1)):
        pytest.skip("Requires SM120/SM121")
    monkeypatch.setenv("FLASHINFER_TRACE_DUMP", "1")
    monkeypatch.setenv("FLASHINFER_TRACE_DUMP_DIR", str(tmp_path))
    monkeypatch.setattr(template, "_DUMPED_NAMES", set())
    latent = torch.randn(2, 8, 512, dtype=torch.bfloat16, device="cuda")
    for layout in ("HND", "NHD"):
        cache = pack(latent, kv_layout=layout)
        full = cache.clone()
        slots = torch.tensor([0, 0, -1, 16], dtype=torch.int32, device="cuda")
        assert append(latent.reshape(-1, 512)[:4], slots, cache) is None
        torch.testing.assert_close(cache, full, rtol=0, atol=0)
        for api, kwargs in (
            (pack, {"latent_kv": latent, "kv_layout": layout}),
            (
                append,
                {
                    "latent_kv": latent.reshape(-1, 512)[:4],
                    "slot_mapping": slots,
                    "cache": cache,
                },
            ),
        ):
            definition = api.fi_trace(**kwargs)
            assert (
                json.loads((tmp_path / f"{definition['name']}.json").read_text())
                == definition
            )
    assert len(list(tmp_path.glob("*.json"))) == 4


def test_svdquant_trace_activation_scale_tracks_variable_m():
    from flashinfer.trace.templates.gemm import mm_nvfp4_svdquant_trace

    assert isinstance(mm_nvfp4_svdquant_trace.axes["M"], Var)
    assert isinstance(mm_nvfp4_svdquant_trace.axes["SF_A"], Var)
    assert any(
        constraint.startswith("SF_A ==")
        and "M" in constraint
        and "K_packed" in constraint
        for constraint in mm_nvfp4_svdquant_trace.constraints
    )


def test_trtllm_ragged_attention_deepseek_trace_row_check_is_optional_bool():
    from flashinfer.prefill import trtllm_ragged_attention_deepseek
    from flashinfer.trace.templates.gemm import (
        trtllm_ragged_attention_deepseek_trace,
    )

    row_check = trtllm_ragged_attention_deepseek_trace.inputs[
        "skip_all_rows_active_check"
    ]
    assert isinstance(row_check, Scalar)
    assert row_check.dtype == "bool"
    assert row_check.optional is True
    assert (
        inspect.signature(trtllm_ragged_attention_deepseek)
        .parameters["skip_all_rows_active_check"]
        .default
        is True
    )


def _resolved_param(json_key: str, descriptor) -> str:
    """Return the function-parameter name that descriptor maps to."""
    p = getattr(descriptor, "param", None)
    return p if p is not None else json_key


def _get_sig_params(func: Callable) -> Optional[set]:
    """
    Return the set of parameter names for *func*, stripping ``self``/``cls``.
    Returns None if the signature cannot be inspected.
    """
    # Unwrap decorators to reach the original signature
    original = func
    for attr in ("__wrapped__", "__func__"):
        if hasattr(original, attr):
            original = getattr(original, attr)
    try:
        sig = inspect.signature(original)
    except (ValueError, TypeError):
        return None
    return {name for name, p in sig.parameters.items() if name not in ("self", "cls")}


def assert_template_signature_consistency(
    func: Callable,
    template: TraceTemplate,
    *,
    label: str = "",
) -> None:
    """
    Assert that every non-optional ``param=`` reference in *template* resolves
    to a valid parameter name of *func*.

    Optional inputs are skipped: they may reference plan-phase metadata (e.g.
    ``kv_indptr``) that lives in the wrapper's ``plan()`` method rather than
    ``run()``, and is intentionally absent from the run-time signature.

    This catches mistakes like renaming a function parameter without
    updating the corresponding ``param=`` in the template.
    """
    param_names = _get_sig_params(func)
    if param_names is None:
        return  # Cannot inspect — skip

    errors: List[str] = []
    for json_key, descriptor in template.inputs.items():
        if not isinstance(descriptor, (Tensor, Scalar)):
            continue
        if getattr(descriptor, "optional", False):
            continue  # Plan-phase or truly optional inputs may not be in run() sig
        p = _resolved_param(json_key, descriptor)
        if p not in param_names:
            errors.append(
                f"  Input '{json_key}' → param='{p}' not found in "
                f"{func.__qualname__}({sorted(param_names)})"
            )

    pfx = f"[{label}] " if label else ""
    assert not errors, (
        f"{pfx}Template '{template.name_prefix or template.op_type}' "
        f"has param mismatches:\n" + "\n".join(errors)
    )


def assert_template_axes_covered(
    template: TraceTemplate,
    *,
    label: str = "",
    func: Optional[Callable] = None,
) -> None:
    """
    Assert that every ``Const`` axis in *template* has at least one source:

    1. The ``Const`` carries its own fixed ``value`` or an ``extract`` callable, OR
    2. A tensor input whose ``dim_names`` contain the axis name, OR
    3. A scalar input whose key matches the axis name (scalar-kwarg fallback), OR
    4. A parameter of *func* matching the axis name (scalar-kwarg fallback for
       integer function arguments like ``top_k``, ``n_group``, ``block_size``).
    5. A custom ``TraceTemplate`` axis extractor declares the name in
       ``derived_axes``.
    """
    tensor_dim_names: set = set()
    scalar_keys: set = set()
    for json_key, descriptor in template.inputs.items():
        if isinstance(descriptor, Tensor):
            tensor_dim_names.update(descriptor.dim_names)
        elif isinstance(descriptor, Scalar):
            scalar_keys.add(json_key)

    func_param_names: set = set()
    if func is not None:
        sig_params = _get_sig_params(func)
        if sig_params is not None:
            func_param_names = sig_params

    uncovered = [
        name
        for name, marker in template.axes.items()
        if isinstance(marker, Const)
        and marker.value is None
        and marker.extract is None
        and name not in getattr(template, "derived_axes", ())
        and name not in tensor_dim_names
        and name not in scalar_keys
        and name not in func_param_names
    ]

    pfx = f"[{label}] " if label else ""
    assert not uncovered, (
        f"{pfx}Template '{template.name_prefix or template.op_type}' "
        f"has Const axes with no tensor/scalar source: {uncovered}"
    )


_ALLOWED_CONSTRAINT_BUILTINS = {"max", "min"}


def assert_template_constraints_valid(
    template: TraceTemplate,
    *,
    label: str = "",
) -> None:
    """Assert constraints are expressions over declared axes and inputs."""
    allowed_names = (
        set(template.axes) | set(template.inputs) | _ALLOWED_CONSTRAINT_BUILTINS
    )
    for constraint in template.constraints:
        expression = ast.parse(constraint, mode="eval")
        referenced_names = {
            node.id for node in ast.walk(expression) if isinstance(node, ast.Name)
        }
        unknown_names = referenced_names - allowed_names
        pfx = f"[{label}] " if label else ""
        assert not unknown_names, (
            f"{pfx}Template '{template.name_prefix or template.op_type}' "
            f"constraint {constraint!r} references undeclared names: "
            f"{sorted(unknown_names)}"
        )


# ---------------------------------------------------------------------------
# Auto-tensor generation for end-to-end checks
# ---------------------------------------------------------------------------

_DTYPE_MAP: Dict[str, torch.dtype] = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "int32": torch.int32,
    "int64": torch.int64,
    "float8_e4m3fn": torch.float8_e4m3fn,
    "uint8": torch.uint8,
    "uint32": torch.uint32,
}


# Per-key sample values for integer scalars. A plain 0 is a valid int32 value
# but makes no semantic sense for block_size/top_k/etc. — using small positive
# defaults produces definitions that could actually be run.
_INT_SAMPLE_DEFAULTS: Dict[str, int] = {
    "block_size": 16,
    "top_k": 1,
    "n_group": 1,
    "topk_group": 1,
    "num_experts": 1,
    "intermediate_size": 1,
    "hidden_size": 1,
}


def _make_sample_kwargs(template: TraceTemplate, axis_size: int = 4) -> Dict[str, Any]:
    """
    Build minimal CPU tensors/scalars for every non-optional input in *template*.

    Each axis defaults to *axis_size*. Tuple inputs (``tuple_idx`` set) are
    collected into a tuple and stored under the shared ``param`` key.
    """
    sizes = {
        name: (1 if name == "global_scale_size" else axis_size)
        for name in template.axes
    }

    # Accumulate tuple parts: param → list indexed by tuple_idx
    tuple_parts: Dict[str, list] = {}
    kwargs: Dict[str, Any] = {}

    for json_key, descriptor in template.inputs.items():
        if isinstance(descriptor, Scalar):
            if descriptor.optional:
                continue
            p = _resolved_param(json_key, descriptor)
            if descriptor.dtype == "int32":
                kwargs[p] = _INT_SAMPLE_DEFAULTS.get(p, 1)
            else:
                kwargs[p] = 1.0

        elif isinstance(descriptor, Tensor):
            if descriptor.optional:
                continue
            p = _resolved_param(json_key, descriptor)
            shape = [sizes.get(d, axis_size) for d in descriptor.dim_names]
            if not shape:
                continue
            # Prefer the descriptor's own dtype hint; fall back to bfloat16
            dtype = _DTYPE_MAP.get(descriptor.dtype or "", torch.bfloat16)
            t = torch.zeros(shape, dtype=dtype)

            if descriptor.tuple_idx is not None:
                parts = tuple_parts.setdefault(p, [None, None])
                # Grow the list if needed
                while len(parts) <= descriptor.tuple_idx:
                    parts.append(None)
                parts[descriptor.tuple_idx] = t
            else:
                kwargs[p] = t

    # Finalise tuple inputs
    for p, parts in tuple_parts.items():
        kwargs[p] = tuple(parts)

    if template.name_prefix and template.name_prefix.startswith("ulysses_scatter_qkv_"):
        # The real workspace is collectively prepared. Schema-only tests read
        # its metadata without allocating GPU storage or initializing a group.
        head_dim = template.axes["head_dim"].value
        if head_dim is None:  # Inferred Const axes need a valid sample input.
            head_dim = 64
        q = torch.empty(1, 65, 8, head_dim, dtype=torch.bfloat16)
        kwargs.update(
            q=q,
            k=q,
            v=q,
            workspace=SimpleNamespace(world_size=8, used_sequence=513),
        )

    if template.name_prefix == "ulysses_exchange_chunks":
        kwargs.update(
            self=SimpleNamespace(world_size=1),
            x=torch.empty(1, 1, 1, axis_size, dtype=torch.uint8),
        )

    return kwargs


def assert_fi_trace_complete(
    func: Callable,
    template: TraceTemplate,
    *,
    label: str = "",
    axis_size: int = 4,
) -> Dict[str, Any]:
    """
    Call ``fi_trace`` with auto-generated sample tensors and verify:
    - No exception is raised
    - All ``Const`` axes have a ``value`` in the returned dict
    - No input or output has ``dtype == "unknown"``
    """
    sample_kwargs = _make_sample_kwargs(template, axis_size=axis_size)
    fi_api = f"{getattr(func, '__module__', '')}.{func.__qualname__}"
    fi_trace_fn = template.build_fi_trace_fn(fi_api)

    try:
        defn = fi_trace_fn(**sample_kwargs)
    except Exception as exc:  # noqa: BLE001
        pfx = f"[{label}] " if label else ""
        pytest.fail(
            f"{pfx}fi_trace raised an exception for template "
            f"'{template.name_prefix or template.op_type}': {exc}"
        )

    pfx = f"[{label}] " if label else ""
    name_tag = f"'{template.name_prefix or template.op_type}'"

    # Const axes must have resolved values
    missing_values = [
        name
        for name, entry in defn.get("axes", {}).items()
        if entry["type"] == "const" and "value" not in entry
    ]
    assert not missing_values, (
        f"{pfx}Template {name_tag}: Const axes missing values: {missing_values}"
    )

    # No "unknown" dtypes in non-optional inputs (optional inputs may be absent at run time)
    unknown_inputs = [
        k
        for k, v in defn.get("inputs", {}).items()
        if isinstance(v, dict)
        and v.get("dtype") == "unknown"
        and not v.get("optional", False)
    ]
    assert not unknown_inputs, (
        f"{pfx}Template {name_tag}: inputs with unknown dtype: {unknown_inputs}"
    )

    # No "unknown" dtypes in outputs
    unknown_outputs = [
        k
        for k, v in defn.get("outputs", {}).items()
        if isinstance(v, dict) and v.get("dtype") == "unknown"
    ]
    assert not unknown_outputs, (
        f"{pfx}Template {name_tag}: outputs with unknown dtype: {unknown_outputs}"
    )

    return defn


# ---------------------------------------------------------------------------
# Deterministic auto-discovery via _TRACE_REGISTRY
#
# @flashinfer_api(trace=...) automatically registers every (func, template)
# pair in flashinfer.api_logging._TRACE_REGISTRY at decoration time.  The
# shared collector imports the complete module inventory and returns a stable
# snapshot, independent of modules imported by earlier pytest files.
#
# To add a new kernel, add @flashinfer_api(trace=my_template) to the function.
# If it lives in a new registration module, add that module to
# tests.trace.template_registry._TRACE_REGISTRATION_MODULES; the inventory
# regression test reports omissions.
# ---------------------------------------------------------------------------


def _collect_template_func_pairs() -> List[Tuple[Callable, TraceTemplate, str]]:
    """Return all available (func, template, label) triples."""

    return collect_registered_trace_templates()


_ALL_PAIRS = _collect_template_func_pairs()
_PAIR_IDS = [label for _, _, label in _ALL_PAIRS]


# ---------------------------------------------------------------------------
# Parameterized structural tests (no GPU required)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("func,template,label", _ALL_PAIRS, ids=_PAIR_IDS)
def test_template_signature_consistency(func, template, label):
    """Every param= reference in the template must exist in the function's signature."""
    assert_template_signature_consistency(func, template, label=label)


@pytest.mark.parametrize("func,template,label", _ALL_PAIRS, ids=_PAIR_IDS)
def test_template_axes_covered(func, template, label):
    """Every Const axis must be reachable from at least one input tensor, scalar, or function param."""
    assert_template_axes_covered(template, label=label, func=func)


def test_attention_ts_trace_constraints_match_cache_axes():
    """Live PrimTS trace schemas are wired to APIs and use valid constraints."""
    from flashinfer.api_logging import _TRACE_DISPATCHERS
    from flashinfer.attention.prims_ts.variants.decode import (
        BatchDecodePagedTSWrapper,
        batch_decode_with_paged_kv_cache,
    )
    from flashinfer.attention.prims_ts.variants.mla_decode import (
        BatchMLADecodePagedTSWrapper,
        batch_mla_decode_with_paged_kv_cache,
    )
    from flashinfer.attention.prims_ts.variants.q_token_kv_block_sparse_metadata import (
        QTokenKvBlockSparsePagedTSWrapper,
        q_token_kv_block_sparse_attention_with_paged_kv_cache,
    )
    from flashinfer.trace.templates.attention import (
        attention_ts_decode_trace_dispatch,
        prims_ts_block_sparse_trace_dispatch,
        prims_ts_block_sparse_wrapper_trace_dispatch,
        prims_ts_decode_mla_one_shot_trace_dispatch,
        prims_ts_decode_mla_wrapper_trace_dispatch,
        prims_ts_decode_wrapper_trace_dispatch,
        prims_ts_paged_block_sparse_trace_dispatch,
        prims_ts_paged_block_sparse_wrapper_trace_dispatch,
        prims_ts_q_token_kv_block_sparse_trace_dispatch,
        prims_ts_q_token_kv_block_sparse_wrapper_trace_dispatch,
    )

    fmha_dispatches = (
        attention_ts_decode_trace_dispatch,
        prims_ts_decode_wrapper_trace_dispatch,
    )
    mla_dispatches = (
        prims_ts_decode_mla_one_shot_trace_dispatch,
        prims_ts_decode_mla_wrapper_trace_dispatch,
    )
    qtoken_dispatches = (
        prims_ts_q_token_kv_block_sparse_trace_dispatch,
        prims_ts_q_token_kv_block_sparse_wrapper_trace_dispatch,
    )
    for func, dispatch in (
        (batch_decode_with_paged_kv_cache, attention_ts_decode_trace_dispatch),
        (BatchDecodePagedTSWrapper.run, prims_ts_decode_wrapper_trace_dispatch),
        (
            batch_mla_decode_with_paged_kv_cache,
            prims_ts_decode_mla_one_shot_trace_dispatch,
        ),
        (BatchMLADecodePagedTSWrapper.run, prims_ts_decode_mla_wrapper_trace_dispatch),
        (
            q_token_kv_block_sparse_attention_with_paged_kv_cache,
            prims_ts_q_token_kv_block_sparse_trace_dispatch,
        ),
        (
            QTokenKvBlockSparsePagedTSWrapper.run,
            prims_ts_q_token_kv_block_sparse_wrapper_trace_dispatch,
        ),
    ):
        assert _TRACE_DISPATCHERS[inspect.unwrap(func)] is dispatch
    block_sparse_templates = (
        *prims_ts_block_sparse_trace_dispatch.templates,
        *prims_ts_paged_block_sparse_trace_dispatch.templates,
        *prims_ts_block_sparse_wrapper_trace_dispatch.templates,
        *prims_ts_paged_block_sparse_wrapper_trace_dispatch.templates,
    )
    for dispatch in (*fmha_dispatches, *mla_dispatches, *qtoken_dispatches):
        for template in dispatch.templates:
            assert_template_constraints_valid(template, label=dispatch.__name__)
    for dispatch in qtoken_dispatches:
        for template in dispatch.templates:
            assert "status:experimental" not in template.tags
    for template in block_sparse_templates:
        assert_template_constraints_valid(template, label="prims_ts_block_sparse")

    for dispatch in fmha_dispatches:
        for template in dispatch.templates:
            if "kv_layout" in template.inputs:
                assert "kv_layout == 'HND'" in template.constraints
            assert ("kv_planes == 2" in template.constraints) == (
                "kv_planes" in template.axes
            )
            if "_multi_q" in template.name_prefix:
                assert "seq_len_q >= 2" in template.constraints
            assert "seq_len_q in (2, 4, 8)" not in template.constraints
            assert "max_kv_len <= 16384" not in template.constraints
    for template in prims_ts_decode_wrapper_trace_dispatch.templates:
        assert (
            "max_pages_per_seq * page_size >= max(seq_lens_kv)" in template.constraints
        )
        assert "min(seq_lens_kv) >= 1" in template.constraints
        assert "max(seq_lens_kv) <= max_kv_len" in template.constraints
        plan_owns_seq_lens = bool(template.axes["plan_owns_seq_lens"].value)
        assert template.inputs["seq_lens_kv"].optional is plan_owns_seq_lens
        assert (
            f"seq-lens-source:{'plan' if plan_owns_seq_lens else 'run'}"
            in template.tags
        )
    for template in attention_ts_decode_trace_dispatch.templates:
        assert {"block_tables", "seq_lens_kv"} <= template.inputs.keys()
        assert {
            "paged_kv_indptr",
            "paged_kv_indices",
            "paged_kv_last_page_len",
        }.isdisjoint(template.inputs)
        assert (
            "max_pages_per_seq * page_size >= max(seq_lens_kv)" in template.constraints
        )
        assert "min(seq_lens_kv) >= 1" in template.constraints
    for dispatch in mla_dispatches:
        for template in dispatch.templates:
            assert ("kv_pad_dim == 1" in template.constraints) == (
                "kv_pad_dim" in template.axes
            )


def test_prims_ts_block_sparse_trace_describes_gqa_contract():
    from flashinfer.api_logging import _TRACE_DISPATCHERS
    from flashinfer.attention.prims_ts.variants.block_sparse import (
        BlockSparseTSWrapper,
        block_sparse_attention,
    )
    from flashinfer.trace.templates.attention import (
        prims_ts_block_sparse_trace_dispatch,
        prims_ts_block_sparse_wrapper_trace_dispatch,
        prims_ts_paged_block_sparse_trace_dispatch,
        prims_ts_paged_block_sparse_wrapper_trace_dispatch,
    )

    assert (
        _TRACE_DISPATCHERS[inspect.unwrap(block_sparse_attention)]
        is prims_ts_block_sparse_trace_dispatch
    )
    assert (
        _TRACE_DISPATCHERS[inspect.unwrap(BlockSparseTSWrapper.run)]
        is prims_ts_block_sparse_wrapper_trace_dispatch
    )

    one_shot_traces = {
        template.name_prefix: template
        for template in prims_ts_block_sparse_trace_dispatch.templates
    }
    assert set(one_shot_traces) == {
        name + suffix
        for name in {
            "prims_ts_block_sparse",
            "prims_ts_block_sparse_bitmask",
            "prims_ts_block_sparse_bsr_proxy",
            "prims_ts_block_sparse_bitmask_proxy",
            "prims_ts_block_sparse_shared",
            "prims_ts_block_sparse_bitmask_shared",
            "prims_ts_block_sparse_bsr_proxy_shared",
            "prims_ts_block_sparse_bitmask_proxy_shared",
            "prims_ts_block_sparse_dense",
        }
        for suffix in ("", "_scales_ft", "_scales_tf", "_scales_tt")
    }
    contiguous_wrapper_traces = {
        template.name_prefix: template
        for template in prims_ts_block_sparse_wrapper_trace_dispatch.templates
    }
    assert set(contiguous_wrapper_traces) == {
        name + suffix
        for name in {
            "prims_ts_block_sparse_wrapper",
            "prims_ts_block_sparse_wrapper_bitmask",
            "prims_ts_block_sparse_wrapper_bsr_proxy",
            "prims_ts_block_sparse_wrapper_bitmask_proxy",
            "prims_ts_block_sparse_wrapper_shared",
            "prims_ts_block_sparse_wrapper_bitmask_shared",
            "prims_ts_block_sparse_wrapper_bsr_proxy_shared",
            "prims_ts_block_sparse_wrapper_bitmask_proxy_shared",
            "prims_ts_block_sparse_wrapper_dense",
        }
        for suffix in ("", "_scales_ft", "_scales_tf", "_scales_tt")
    }
    route_modes = {
        ("bsr", False): ("", {"block_indptr", "block_indices"}),
        ("bitmask", False): ("_bitmask", {"exact_block_bits"}),
        ("bsr", True): (
            "_bsr_proxy",
            {"block_indptr", "block_indices", "k_summary", "v_summary"},
        ),
        ("bitmask", True): (
            "_bitmask_proxy",
            {"exact_block_bits", "k_summary", "v_summary"},
        ),
    }
    all_route_inputs = {
        "block_indptr",
        "block_indices",
        "exact_block_bits",
        "k_summary",
        "v_summary",
    }
    assert (
        prims_ts_block_sparse_trace_dispatch()
        is one_shot_traces["prims_ts_block_sparse"]
    )
    dense_trace = prims_ts_block_sparse_trace_dispatch(use_block_sparse=False)
    assert dense_trace is one_shot_traces["prims_ts_block_sparse_dense"]
    dense_wrapper = SimpleNamespace(
        plan_state=SimpleNamespace(
            use_block_sparse=False, sparse_format="bsr", use_proxy_routes=False
        )
    )
    dense_wrapper_trace = contiguous_wrapper_traces[
        "prims_ts_block_sparse_wrapper_dense"
    ]
    assert (
        prims_ts_block_sparse_wrapper_trace_dispatch(self=dense_wrapper)
        is dense_wrapper_trace
    )
    for template in (dense_trace, dense_wrapper_trace):
        assert not (set(template.inputs) & all_route_inputs)
        assert "kv_valid_bits" not in template.inputs
    for (sparse_format, use_proxy_routes), (
        suffix,
        expected_inputs,
    ) in route_modes.items():
        shared_trace = prims_ts_block_sparse_trace_dispatch(
            sparse_format=sparse_format,
            use_proxy_routes=use_proxy_routes,
            share_pattern_across_kv_heads=True,
        )
        assert shared_trace.axes["num_pattern_heads"].value == 1
        pattern_name = "block_indptr" if sparse_format == "bsr" else "exact_block_bits"
        assert shared_trace.inputs[pattern_name].dim_names[1] == "num_pattern_heads"
        one_shot_template = one_shot_traces[f"prims_ts_block_sparse{suffix}"]
        wrapper_template = contiguous_wrapper_traces[
            f"prims_ts_block_sparse_wrapper{suffix}"
        ]
        assert (
            prims_ts_block_sparse_trace_dispatch(
                sparse_format=sparse_format,
                use_proxy_routes=use_proxy_routes,
            )
            is one_shot_template
        )
        wrapper = SimpleNamespace(
            plan_state=SimpleNamespace(
                sparse_format=sparse_format,
                use_proxy_routes=use_proxy_routes,
            )
        )
        assert (
            prims_ts_block_sparse_wrapper_trace_dispatch(self=wrapper)
            is wrapper_template
        )
        for template in (one_shot_template, wrapper_template):
            assert set(template.inputs) & all_route_inputs == expected_inputs
            proxy_constraint = "mask_type is None or mask_type == 'dense'"
            assert (proxy_constraint in template.constraints) == suffix.endswith(
                "proxy"
            )
        for name in ("q_block_size", "kv_block_size"):
            assert not one_shot_template.inputs[name].optional
            assert wrapper_template.inputs[name].optional

    prims_ts_block_sparse_trace = one_shot_traces["prims_ts_block_sparse"]
    constraints = set(prims_ts_block_sparse_trace.constraints)
    assert "num_qo_heads % num_kv_heads == 0" in constraints
    assert "num_qo_heads // num_kv_heads in (1, 2, 4, 8, 16, 32)" in constraints
    assert "num_qo_heads == num_kv_heads" not in constraints
    assert "q_block_size > 0" in constraints
    assert "(q_block_size * (num_qo_heads // num_kv_heads)) % 8 == 0" in constraints
    assert "kv_block_size >= 64 or q_block_size in (8, 16, 32)" not in constraints
    assert "MHA/GQA/MQA" in prims_ts_block_sparse_trace.description
    assert "per-KV-head BSR" in prims_ts_block_sparse_trace.description

    paged_templates = {
        template.name_prefix: template
        for template in prims_ts_paged_block_sparse_trace_dispatch.templates
    }
    tuple_trace = paged_templates["prims_ts_paged_block_sparse_tuple"]
    combined_trace = paged_templates["prims_ts_paged_block_sparse_combined"]
    common_inputs = {
        "q",
        "block_tables",
        "max_seq_len_kv",
        "seq_lens_kv",
        "block_indptr",
        "block_indices",
        "q_block_size",
        "kv_block_size",
        "kv_valid_bits",
        "mask_type",
        "sm_scale",
    }
    for template in (tuple_trace, combined_trace):
        assert common_inputs <= template.inputs.keys()
        assert {
            "exact_block_bits",
            "k_summary",
            "v_summary",
        }.isdisjoint(template.inputs)
        assert "paged KV" in template.description
        assert "max_seq_len_kv" in template.axes
        assert "max_pages_per_seq" in template.axes
        assert "seq_len_kv" not in template.axes
        assert template.inputs["max_seq_len_kv"].param is None
        for name in ("max_seq_len_kv", "seq_lens_kv", "q_block_size", "kv_block_size"):
            assert not template.inputs[name].optional
        assert "max_pages_per_seq * page_size >= max_seq_len_kv" in template.constraints
        assert (
            "max_seq_len_kv >= (seq_len_q if mask_type == 'causal' else 1)"
            in template.constraints
        )
        assert (
            "min(seq_lens_kv) >= (seq_len_q if mask_type == 'causal' else 1)"
            in template.constraints
        )
        assert "max(seq_lens_kv) <= max_seq_len_kv" in template.constraints

    assert tuple_trace.inputs["k_cache"].param == "paged_kv_cache"
    assert tuple_trace.inputs["k_cache"].tuple_idx == 0
    assert tuple_trace.inputs["v_cache"].param == "paged_kv_cache"
    assert tuple_trace.inputs["v_cache"].tuple_idx == 1
    assert combined_trace.inputs["paged_kv_cache"].dim_names == [
        "num_pages",
        "kv_planes",
        "num_kv_heads",
        "page_size",
        "head_dim",
    ]
    assert "kv_planes == 2" in combined_trace.constraints

    tuple_cache = (torch.empty(1), torch.empty(1))
    combined_cache = torch.empty(1)
    assert (
        prims_ts_paged_block_sparse_trace_dispatch(paged_kv_cache=tuple_cache)
        is tuple_trace
    )
    assert (
        prims_ts_paged_block_sparse_trace_dispatch(paged_kv_cache=combined_cache)
        is combined_trace
    )

    contiguous_wrapper_trace = contiguous_wrapper_traces[
        "prims_ts_block_sparse_wrapper"
    ]
    wrapper_paged_templates = {
        template.name_prefix: template
        for template in prims_ts_paged_block_sparse_wrapper_trace_dispatch.templates
    }
    assert set(wrapper_paged_templates) == {
        name + suffix
        for name in {
            "prims_ts_paged_block_sparse_wrapper_tuple",
            "prims_ts_paged_block_sparse_wrapper_combined",
            "prims_ts_paged_block_sparse_wrapper_tuple_shared",
            "prims_ts_paged_block_sparse_wrapper_combined_shared",
        }
        for suffix in ("", "_scales_ft", "_scales_tf", "_scales_tt")
    }
    for template in (
        contiguous_wrapper_trace,
        *wrapper_paged_templates.values(),
    ):
        assert "Reusable" in template.description
        for name in ("q_block_size", "kv_block_size", "mask_type"):
            assert template.inputs[name].optional
    for template in wrapper_paged_templates.values():
        assert template.inputs["max_seq_len_kv"].optional
        assert template.tags == [
            "backend:prims-ts",
            "sparse:block",
            "sparse-format:bsr",
            "routes:exact",
            "status:experimental",
            "kv-cache:paged",
        ]


@pytest.mark.parametrize(
    "golden_name, dispatch_name, name_prefix, fi_api",
    [
        (
            "prims_ts_block_sparse_h8_kv8_d128_qb64_kb64",
            "prims_ts_block_sparse_trace_dispatch",
            "prims_ts_block_sparse",
            "block_sparse_attention",
        ),
        (
            "prims_ts_block_sparse_wrapper_h8_kv8_d128",
            "prims_ts_block_sparse_wrapper_trace_dispatch",
            "prims_ts_block_sparse_wrapper",
            "BlockSparseTSWrapper.run",
        ),
        (
            "prims_ts_paged_block_sparse_tuple_h8_kv8_d128_qb64_kb64_ps64",
            "prims_ts_paged_block_sparse_trace_dispatch",
            "prims_ts_paged_block_sparse_tuple",
            "block_sparse_attention_with_paged_kv_cache",
        ),
        (
            "prims_ts_paged_block_sparse_combined_h8_kv8_d128_qb64_kb64_ps64",
            "prims_ts_paged_block_sparse_trace_dispatch",
            "prims_ts_paged_block_sparse_combined",
            "block_sparse_attention_with_paged_kv_cache",
        ),
        (
            "prims_ts_paged_block_sparse_wrapper_tuple_h8_kv8_d128_ps64",
            "prims_ts_paged_block_sparse_wrapper_trace_dispatch",
            "prims_ts_paged_block_sparse_wrapper_tuple",
            "BlockSparsePagedTSWrapper.run",
        ),
        (
            "prims_ts_paged_block_sparse_wrapper_combined_h8_kv8_d128_ps64",
            "prims_ts_paged_block_sparse_wrapper_trace_dispatch",
            "prims_ts_paged_block_sparse_wrapper_combined",
            "BlockSparsePagedTSWrapper.run",
        ),
    ],
)
def test_prims_ts_block_sparse_goldens_match_templates(
    golden_name, dispatch_name, name_prefix, fi_api
):
    from flashinfer.trace.templates import attention

    dispatch = getattr(attention, dispatch_name)
    template = next(t for t in dispatch.templates if t.name_prefix == name_prefix)
    golden = json.loads(
        (Path(__file__).parent / "fi_trace_out" / f"{golden_name}.json").read_text()
    )

    assert golden["description"] == template.description
    assert golden["tags"] == [
        f"fi_api:flashinfer.attention.prims_ts.block_sparse.{fi_api}",
        *template.tags,
    ]
    assert list(golden["axes"]) == list(template.axes)
    assert golden["constraints"] == list(template.constraints)
    assert list(golden["inputs"]) == list(template.inputs)
    for name, descriptor in template.inputs.items():
        entry = golden["inputs"][name]
        if isinstance(descriptor, Scalar):
            assert entry["shape"] is None
            assert entry["dtype"] == descriptor.dtype
        else:
            assert entry["shape"] == descriptor.dim_names
        assert bool(entry.get("optional")) == descriptor.optional
        assert entry.get("description", "") == descriptor.description
    assert list(golden["outputs"]) == list(template.outputs)
    for name, descriptor in template.outputs.items():
        entry = golden["outputs"][name]
        if isinstance(descriptor, Scalar):
            assert entry["shape"] is None
            assert entry["dtype"] == descriptor.dtype
        else:
            assert entry["shape"] == descriptor.dim_names
        assert entry.get("param") == descriptor.param
        assert bool(entry.get("optional")) == descriptor.optional
        assert entry.get("description", "") == descriptor.description


def test_attention_ts_sq4_trace_dispatch_covers_all_public_decode_apis():
    """Trace allocating and caller-workspace calls plus both reusable wrappers."""
    from flashinfer.attention.prims_ts.variants.decode import (
        BatchDecodePagedTSWrapper,
        batch_decode_with_paged_kv_cache,
    )
    from flashinfer.attention.prims_ts.variants.mla_decode import (
        BatchMLADecodePagedTSWrapper,
        batch_mla_decode_with_paged_kv_cache,
    )
    from flashinfer.fi_trace import fi_trace

    batch_size, seq_len_q, seq_len_k = 4, 4, 2048
    page_size, num_q_heads, num_kv_heads, head_dim = 32, 32, 4, 128
    pages_per_request = seq_len_k // page_size
    num_pages = batch_size * pages_per_request
    q = torch.empty(batch_size, seq_len_q, num_q_heads, head_dim, dtype=torch.bfloat16)
    k_cache = torch.empty(
        num_pages, num_kv_heads, page_size, head_dim, dtype=torch.bfloat16
    )
    v_cache = torch.empty_like(k_cache)
    kv_indices = torch.arange(num_pages, dtype=torch.int32)
    fmha_block_tables = kv_indices.reshape(batch_size, pages_per_request)
    seq_lens_kv = torch.full((batch_size,), seq_len_k, dtype=torch.int32)
    workspace = torch.empty(4096, dtype=torch.uint8)

    fmha_kwargs = {
        "q": q,
        "paged_kv_cache": (k_cache, v_cache),
        "block_tables": fmha_block_tables,
        "seq_lens_kv": seq_lens_kv,
        "seq_len_q": seq_len_q,
        "mask_type": "causal",
    }
    fmha_standalone_kwargs = {
        "q": q,
        "paged_kv_cache": (k_cache, v_cache),
        "workspace_buffer": workspace,
        "block_tables": fmha_block_tables,
        "seq_lens_kv": seq_lens_kv,
        "max_kv_len": seq_len_k,
        "seq_len_q": seq_len_q,
        "mask_type": "causal",
        "kv_layout": "HND",
    }

    fmha_wrapper = BatchDecodePagedTSWrapper()
    fmha_wrapper.plan_state = SimpleNamespace(
        page_size=page_size,
        storage_page_size=page_size,
        packed_query=False,
        seq_len_q=seq_len_q,
        out_dtype=torch.bfloat16,
        mask_type="causal",
        window_left=-1,
        max_kv_len=seq_len_k,
        kv_prefix_mode="dynamic",
        kv_lengths_mode="dynamic",
        planned_seq_lens_kv_device=None,
    )
    fmha_definitions = (
        batch_decode_with_paged_kv_cache.fi_trace(**fmha_kwargs),
        batch_decode_with_paged_kv_cache.fi_trace(**fmha_standalone_kwargs),
        fi_trace(
            fmha_wrapper.run,
            q=q,
            paged_kv_cache=(k_cache, v_cache),
            seq_lens_kv=seq_lens_kv,
            block_tables=fmha_block_tables,
            validate=False,
        ),
    )

    mla_heads, mla_head_dim, kv_lora_rank, rope_dim = 128, 576, 512, 64
    mla_q = torch.empty(
        batch_size, seq_len_q, mla_heads, mla_head_dim, dtype=torch.bfloat16
    )
    mla_cache = torch.empty(num_pages, page_size, mla_head_dim, dtype=torch.bfloat16)
    block_tables = torch.arange(num_pages, dtype=torch.int32).reshape(
        batch_size, pages_per_request
    )
    mla_common = {
        "query": mla_q,
        "kv_cache": mla_cache,
        "kv_lora_rank": kv_lora_rank,
        "qk_rope_head_dim": rope_dim,
        "block_tables": block_tables,
        "seq_lens_kv": seq_lens_kv,
        "mask_type": "causal",
    }
    mla_wrapper = BatchMLADecodePagedTSWrapper()
    mla_wrapper.plan_state = SimpleNamespace(
        packed_query=False,
        mask_type="causal",
        max_q_len=seq_len_q,
        max_kv_len=seq_len_k,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=rope_dim,
    )
    mla_definitions = (
        batch_mla_decode_with_paged_kv_cache.fi_trace(**mla_common),
        batch_mla_decode_with_paged_kv_cache.fi_trace(
            **mla_common,
            workspace_buffer=workspace,
            max_kv_len=seq_len_k,
        ),
        fi_trace(
            mla_wrapper.run,
            query=mla_q,
            kv_cache=mla_cache,
            block_tables=block_tables,
            seq_lens_kv=seq_lens_kv,
            validate=False,
        ),
    )

    expected_names = (
        "attention_ts_decode_tuple_multi_q_sq4_h32_kv4_d128_ps32",
        "attention_ts_decode_tuple_multi_q_sq4_h32_kv4_d128_ps32",
        "prims_ts_decode_wrapper_tuple_multi_q_causal_sq4_maxq4_maxk2048_"
        "wl-1_pf0_um0_h32_kv4_d128_ps32",
        "prims_ts_decode_mla_one_shot_h128_d_qk576_ckv512_kpe64_ps32_sq4",
        "prims_ts_decode_mla_one_shot_h128_d_qk576_ckv512_kpe64_ps32_sq4",
        "prims_ts_decode_mla_wrapper_causal_maxq4_maxk2048_h128_d_qk576_"
        "ckv512_kpe64_ps32_sq4",
    )
    definitions = (*fmha_definitions, *mla_definitions)
    assert tuple(definition["name"] for definition in definitions) == expected_names
    for definition in definitions:
        golden = Path(__file__).parent / "fi_trace_out" / f"{definition['name']}.json"
        assert definition == json.loads(golden.read_text())
    assert {"block_tables", "seq_lens_kv"} <= fmha_definitions[0]["inputs"].keys()
    for input_name in ("block_tables", "seq_lens_kv"):
        assert "optional" not in fmha_definitions[0]["inputs"][input_name]
    assert {"block_tables", "seq_lens_kv"} <= fmha_definitions[2]["inputs"].keys()
    assert {"block_tables", "seq_lens_kv"} <= mla_definitions[2]["inputs"].keys()
    for definition, required_metadata in (
        (
            fmha_definitions[2],
            ("block_tables", "seq_lens_kv"),
        ),
        (mla_definitions[2], ("block_tables", "seq_lens_kv")),
    ):
        for input_name in required_metadata:
            assert "optional" not in definition["inputs"][input_name]
        assert definition["inputs"]["validate"] == {
            "shape": None,
            "dtype": "bool",
            "optional": True,
            "description": "Whether to validate per-run tensors and metadata values.",
        }
        assert definition["inputs"]["softmax_scale"]["optional"] is True
        assert definition["inputs"]["output_scale"]["optional"] is True
        assert definition["outputs"]["output"].get("optional") is None
    for definition in definitions:
        assert definition["axes"].get("seq_len_q", {}).get("value") == seq_len_q
        assert "unknown" not in str(definition["outputs"])
    for definition in (
        fmha_definitions[0],
        fmha_definitions[1],
        mla_definitions[0],
        mla_definitions[1],
    ):
        assert definition["inputs"]["mask_type"]["optional"] is True
    for definition in (fmha_definitions[2], mla_definitions[2]):
        assert "mask_type" not in definition["inputs"]
        assert "max_q_len" not in definition["inputs"]
    assert "window_left" not in fmha_definitions[2]["inputs"]


@pytest.mark.parametrize(
    "semantic_page_size,storage_page_size,combined",
    (
        (4, 32, False),
        (8, 24, False),
        (8, 24, True),
        (16, 64, False),
        (32, 128, True),
        (64, 128, False),
        (128, 256, True),
        (8, 8, False),
        (32, 32, True),
    ),
)
def test_attention_ts_trace_semantic_and_storage_pages(
    semantic_page_size, storage_page_size, combined
):
    """Each FMHA surface retains native or encoded page geometry in its trace."""
    from flashinfer.attention.prims_ts.variants.decode import (
        BatchDecodePagedTSWrapper,
        batch_decode_with_paged_kv_cache,
    )
    from flashinfer.fi_trace import fi_trace
    from flashinfer.trace.templates.attention import (
        attention_ts_decode_trace_dispatch,
    )

    batch_size, seq_len_q, max_kv_len = 2, 4, 2 * storage_page_size
    encoded = semantic_page_size != storage_page_size
    num_qo_heads, num_kv_heads, head_dim = 8, 2, 64
    num_physical_pages = batch_size * max_kv_len // storage_page_size
    max_num_semantic_pages = max_kv_len // semantic_page_size
    q = torch.empty(batch_size, seq_len_q, num_qo_heads, head_dim, dtype=torch.bfloat16)
    k_cache = torch.empty(
        num_physical_pages,
        num_kv_heads,
        storage_page_size,
        head_dim,
        dtype=torch.bfloat16,
    )
    v_cache = torch.empty_like(k_cache)
    cache = torch.stack((k_cache, v_cache), dim=1) if combined else (k_cache, v_cache)
    block_table = torch.arange(
        batch_size * max_num_semantic_pages, dtype=torch.int32
    ).reshape(batch_size, max_num_semantic_pages)
    seq_lens_kv = torch.full((batch_size,), max_kv_len, dtype=torch.int32)
    workspace = torch.empty(4096, dtype=torch.uint8)

    one_shot_kwargs = {
        "q": q,
        "paged_kv_cache": cache,
        "block_tables": block_table,
        "seq_lens_kv": seq_lens_kv,
        "seq_len_q": seq_len_q,
        "page_size": semantic_page_size,
    }
    standalone_kwargs = {
        "q": q,
        "paged_kv_cache": cache,
        "workspace_buffer": workspace,
        "block_tables": block_table,
        "seq_lens_kv": seq_lens_kv,
        "max_kv_len": max_kv_len,
        "seq_len_q": seq_len_q,
        "page_size": semantic_page_size,
    }

    direct_templates = (
        attention_ts_decode_trace_dispatch(**one_shot_kwargs),
        attention_ts_decode_trace_dispatch(**standalone_kwargs),
    )
    for template in direct_templates:
        # The registry samples native pages and encoded page size 4; other
        # encoded sizes are generated dynamically by the same factory.
        if not encoded or semantic_page_size == 4:
            assert any(
                template is registered
                for registered in attention_ts_decode_trace_dispatch.templates
            )
        assert ("_encoded_page" in template.name_prefix) == encoded
        if encoded:
            assert f"_encoded_page{semantic_page_size}" in template.name_prefix
            assert template.axes["page_size"].value == semantic_page_size
            assert template.inputs["semantic_page_size"].param == "page_size"
            assert template.inputs["semantic_page_size"].optional is False
        else:
            assert "storage_page_size" not in template.axes
            assert "semantic_page_size" not in template.inputs

    definitions = (
        batch_decode_with_paged_kv_cache.fi_trace(**one_shot_kwargs),
        batch_decode_with_paged_kv_cache.fi_trace(**standalone_kwargs),
    )
    for definition in definitions:
        assert ("_encoded_page" in definition["name"]) == encoded
        assert definition["axes"]["page_size"]["value"] == semantic_page_size
        assert definition["axes"]["kv_storage_head_dim"]["value"] == head_dim
        if encoded:
            assert definition["axes"]["storage_page_size"]["value"] == storage_page_size
            assert "optional" not in definition["inputs"]["semantic_page_size"]
            assert "storage_page_size > page_size" in definition["constraints"]
            assert "storage_page_size % page_size == 0" in definition["constraints"]
        shape = [
            "num_pages",
            *(["kv_planes"] if combined else []),
            "num_kv_heads",
            "storage_page_size" if encoded else "page_size",
            "kv_storage_head_dim",
        ]
        cache_names = (
            ("paged_kv_cache", "kv_cache") if combined else ("k_cache", "v_cache")
        )
        for name in cache_names:
            if name in definition["inputs"]:
                assert definition["inputs"][name]["shape"] == shape

    wrapper = BatchDecodePagedTSWrapper()
    wrapper.plan_state = SimpleNamespace(
        page_size=semantic_page_size,
        storage_page_size=storage_page_size,
        packed_query=False,
        seq_len_q=seq_len_q,
        out_dtype=torch.bfloat16,
        mask_type="causal",
        window_left=-1,
        max_kv_len=max_kv_len,
        kv_prefix_mode="dynamic",
        kv_lengths_mode="dynamic",
        planned_seq_lens_kv_device=None,
    )
    wrapper_kwargs = dict(
        q=q,
        paged_kv_cache=cache,
        seq_lens_kv=seq_lens_kv,
        block_tables=block_table,
    )
    wrapper_definition = fi_trace(wrapper.run, **wrapper_kwargs)
    assert ("_encoded_page" in wrapper_definition["name"]) == encoded
    if encoded:
        assert (
            wrapper_definition["axes"]["storage_page_size"]["value"]
            == storage_page_size
        )
    assert wrapper_definition["axes"]["page_size"]["value"] == semantic_page_size
    assert "semantic_page_size" not in wrapper_definition["inputs"]

    for definition in (*definitions, wrapper_definition):
        page_constraint = next(
            c for c in definition["constraints"] if c.startswith("page_size in ")
        )
        assert eval(page_constraint, {}, {"page_size": semantic_page_size})

    wrapper.plan_state.storage_page_size += semantic_page_size
    with pytest.raises(ValueError, match="does not match the wrapper plan"):
        fi_trace(wrapper.run, **wrapper_kwargs)


@pytest.mark.parametrize(
    "semantic_page_size,storage_page_size", ((4, 2), (4, 6), (8, 4), (8, 20))
)
def test_attention_ts_encoded_pages_trace_rejects_incompatible_storage(
    semantic_page_size,
    storage_page_size,
):
    """Trace selection must reject invalid extents before dumping a definition."""
    from flashinfer.attention.prims_ts.variants.decode import (
        batch_decode_with_paged_kv_cache,
    )

    q = torch.empty(1, 8, 64, dtype=torch.bfloat16)
    k = torch.empty(1, 2, storage_page_size, 64, dtype=torch.bfloat16)
    v = torch.empty_like(k)
    block_tables = torch.zeros(1, 1, dtype=torch.int32)
    seq_lens_kv = torch.ones(1, dtype=torch.int32)

    with pytest.raises(ValueError, match="larger than and divisible"):
        batch_decode_with_paged_kv_cache.fi_trace(
            q=q,
            paged_kv_cache=(k, v),
            block_tables=block_tables,
            seq_lens_kv=seq_lens_kv,
            page_size=semantic_page_size,
        )
    with pytest.raises(ValueError, match="larger than and divisible"):
        batch_decode_with_paged_kv_cache.fi_trace(
            q=q,
            paged_kv_cache=(k, v),
            workspace_buffer=torch.empty(4096, dtype=torch.uint8),
            block_tables=block_tables,
            seq_lens_kv=seq_lens_kv,
            max_kv_len=semantic_page_size,
            page_size=semantic_page_size,
        )


@pytest.mark.parametrize("out_dtype", [torch.float16, torch.bfloat16])
def test_prims_ts_decode_wrapper_trace_reads_output_dtype_from_plan_state(out_dtype):
    """An omitted out override must retain the wrapper plan's output dtype."""
    from flashinfer.attention.prims_ts.variants.decode import BatchDecodePagedTSWrapper
    from flashinfer.fi_trace import fi_trace

    batch_size, num_qo_heads, num_kv_heads = 2, 8, 2
    head_dim, page_size, num_pages = 128, 32, 4
    q = torch.empty(batch_size, num_qo_heads, head_dim, dtype=torch.float8_e4m3fn)
    k_cache = torch.empty(
        num_pages,
        num_kv_heads,
        page_size,
        head_dim,
        dtype=torch.float8_e4m3fn,
    )
    v_cache = torch.empty_like(k_cache)
    seq_lens_kv = torch.full((batch_size,), page_size, dtype=torch.int32)
    block_tables = torch.arange(num_pages, dtype=torch.int32).reshape(batch_size, -1)

    wrapper = BatchDecodePagedTSWrapper()
    wrapper.plan_state = SimpleNamespace(
        page_size=page_size,
        storage_page_size=page_size,
        packed_query=False,
        seq_len_q=1,
        out_dtype=out_dtype,
        mask_type="dense",
        window_left=-1,
        max_kv_len=page_size,
        kv_prefix_mode="dynamic",
        kv_lengths_mode="dynamic",
        planned_seq_lens_kv_device=None,
    )
    definition = fi_trace(
        wrapper.run,
        q=q,
        paged_kv_cache=(k_cache, v_cache),
        seq_lens_kv=seq_lens_kv,
        block_tables=block_tables,
    )

    assert definition["name"] == (
        f"prims_ts_decode_wrapper_tuple_{'fp16' if out_dtype == torch.float16 else 'bf16'}_output_dense_maxq1_maxk32_"
        "wl-1_pf0_um0_h8_kv2_d128_ps32"
    )
    assert definition["outputs"]["output"]["dtype"] == str(out_dtype).removeprefix(
        "torch."
    )


def test_prims_ts_bound_wrapper_traces_require_every_per_run_metadata_tensor():
    """Bound traces enforce required metadata for each length owner."""
    from flashinfer.attention.prims_ts.variants.decode import BatchDecodePagedTSWrapper
    from flashinfer.attention.prims_ts.variants.mla_decode import (
        BatchMLADecodePagedTSWrapper,
    )
    from flashinfer.fi_trace import fi_trace

    total_q, page_size = 5, 32
    qo_indptr = torch.tensor((0, 2, total_q), dtype=torch.int32)
    seq_lens_kv = torch.tensor((page_size, 2 * page_size), dtype=torch.int32)

    fmha_wrapper = BatchDecodePagedTSWrapper()
    fmha_wrapper.plan_state = SimpleNamespace(
        page_size=page_size,
        storage_page_size=page_size,
        packed_query=True,
        seq_len_q=3,
        out_dtype=torch.bfloat16,
        mask_type="causal",
        window_left=-1,
        max_kv_len=2 * page_size,
        kv_prefix_mode="dynamic",
        kv_lengths_mode="dynamic",
        planned_seq_lens_kv_device=None,
    )
    fmha_kwargs = {
        "q": torch.empty(total_q, 8, 128, dtype=torch.bfloat16),
        "paged_kv_cache": (
            torch.empty(4, 2, page_size, 128, dtype=torch.bfloat16),
            torch.empty(4, 2, page_size, 128, dtype=torch.bfloat16),
        ),
        "seq_lens_kv": seq_lens_kv,
        "block_tables": torch.tensor(((0, -1), (1, 2)), dtype=torch.int32),
        "qo_indptr": qo_indptr,
    }
    for missing_name in (
        "seq_lens_kv",
        "block_tables",
        "qo_indptr",
    ):
        incomplete_kwargs = dict(fmha_kwargs)
        incomplete_kwargs.pop(missing_name)
        with pytest.raises(ValueError, match=missing_name):
            fi_trace(fmha_wrapper.run, **incomplete_kwargs)
    fmha_definition = fi_trace(fmha_wrapper.run, **fmha_kwargs)

    fmha_wrapper.plan_state = SimpleNamespace(
        **{
            **vars(fmha_wrapper.plan_state),
            "planned_seq_lens_kv_device": seq_lens_kv,
        }
    )
    plan_owned_kwargs = {**fmha_kwargs, "seq_lens_kv": None}
    with pytest.raises(ValueError, match=r"plan-owned.*seq_lens_kv=None"):
        fi_trace(fmha_wrapper.run, **fmha_kwargs)
    for missing_name in ("block_tables", "qo_indptr"):
        incomplete_kwargs = dict(plan_owned_kwargs)
        incomplete_kwargs.pop(missing_name)
        with pytest.raises(ValueError, match=missing_name):
            fi_trace(fmha_wrapper.run, **incomplete_kwargs)
    plan_owned_definition = fi_trace(fmha_wrapper.run, **plan_owned_kwargs)
    assert plan_owned_definition["inputs"]["seq_lens_kv"]["optional"] is True
    assert plan_owned_definition["inputs"]["seq_lens_kv"]["dtype"] == "int32"
    assert "seq-lens-source:plan" in plan_owned_definition["tags"]
    assert "_plan_seq_lens_" in plan_owned_definition["name"]

    mla_wrapper = BatchMLADecodePagedTSWrapper()
    mla_wrapper.plan_state = SimpleNamespace(
        packed_query=True,
        mask_type="causal",
        max_q_len=3,
        max_kv_len=2 * page_size,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
    )
    mla_kwargs = {
        "query": torch.empty(total_q, 8, 576, dtype=torch.bfloat16),
        "kv_cache": torch.empty(4, page_size, 576, dtype=torch.bfloat16),
        "block_tables": torch.tensor(((0, 1), (2, 3)), dtype=torch.int32),
        "seq_lens_kv": seq_lens_kv,
        "qo_indptr": qo_indptr,
    }
    for missing_name in ("block_tables", "seq_lens_kv", "qo_indptr"):
        incomplete_kwargs = dict(mla_kwargs)
        incomplete_kwargs.pop(missing_name)
        with pytest.raises(ValueError, match=missing_name):
            fi_trace(mla_wrapper.run, **incomplete_kwargs)
    mla_definition = fi_trace(mla_wrapper.run, **mla_kwargs)

    for definition in (fmha_definition, plan_owned_definition, mla_definition):
        assert "unknown" not in str(definition["inputs"])


def test_prims_ts_bound_wrapper_trace_names_preserve_plan_identity():
    """Same-shaped plans must not collide in name-based auto-dump deduplication."""
    from flashinfer.attention.prims_ts.variants.decode import BatchDecodePagedTSWrapper
    from flashinfer.attention.prims_ts.variants.mla_decode import (
        BatchMLADecodePagedTSWrapper,
    )
    from flashinfer.fi_trace import fi_trace

    total_q, page_size = 5, 32
    qo_indptr = torch.tensor((0, 2, total_q), dtype=torch.int32)
    seq_lens_kv = torch.tensor((page_size, 2 * page_size), dtype=torch.int32)
    fmha_kwargs = {
        "q": torch.empty(total_q, 8, 128, dtype=torch.bfloat16),
        "paged_kv_cache": (
            torch.empty(4, 2, page_size, 128, dtype=torch.bfloat16),
            torch.empty(4, 2, page_size, 128, dtype=torch.bfloat16),
        ),
        "seq_lens_kv": seq_lens_kv,
        "block_tables": torch.tensor(((0, -1), (1, 2)), dtype=torch.int32),
        "qo_indptr": qo_indptr,
    }
    fmha_base = {
        "page_size": page_size,
        "storage_page_size": page_size,
        "packed_query": True,
        "seq_len_q": 3,
        "out_dtype": torch.bfloat16,
        "mask_type": "dense",
        "window_left": -1,
        "max_kv_len": 2 * page_size,
        "kv_prefix_mode": "dynamic",
        "kv_lengths_mode": "dynamic",
        "planned_seq_lens_kv_device": None,
    }
    fmha_variants = (
        (fmha_base, seq_lens_kv),
        ({**fmha_base, "mask_type": "causal"}, seq_lens_kv),
        ({**fmha_base, "seq_len_q": 8}, seq_lens_kv),
        ({**fmha_base, "max_kv_len": 4 * page_size}, seq_lens_kv),
        ({**fmha_base, "planned_seq_lens_kv_device": seq_lens_kv}, None),
        (
            {
                **fmha_base,
                "kv_prefix_mode": "planned_full",
                "planned_seq_lens_kv_device": seq_lens_kv,
            },
            None,
        ),
        (
            {
                **fmha_base,
                "kv_lengths_mode": "planned_uniform_max",
                "planned_seq_lens_kv_device": seq_lens_kv,
            },
            None,
        ),
        ({**fmha_base, "mask_type": "causal", "window_left": 16}, seq_lens_kv),
        ({**fmha_base, "policy": (("split_kv_allowed", False),)}, seq_lens_kv),
    )
    fmha_wrapper = BatchDecodePagedTSWrapper()
    fmha_definitions = []
    for state, run_seq_lens in fmha_variants:
        fmha_wrapper.plan_state = SimpleNamespace(**state)
        fmha_definitions.append(
            fi_trace(
                fmha_wrapper.run,
                **{**fmha_kwargs, "seq_lens_kv": run_seq_lens},
            )
        )
    assert len({definition["name"] for definition in fmha_definitions}) == len(
        fmha_definitions
    )
    assert [
        definition["axes"]["max_q_len"]["value"] for definition in fmha_definitions[:4]
    ] == [3, 3, 8, 3]
    assert [
        definition["axes"]["max_kv_len"]["value"] for definition in fmha_definitions[:4]
    ] == [64, 64, 64, 128]
    assert "mask:dense" in fmha_definitions[0]["tags"]
    assert "mask:causal" in fmha_definitions[1]["tags"]
    assert "seq-lens-source:run" in fmha_definitions[0]["tags"]
    assert "seq-lens-source:plan" in fmha_definitions[4]["tags"]
    assert fmha_definitions[0]["axes"]["split_kv_allowed"]["value"] == 1
    assert fmha_definitions[-1]["axes"]["split_kv_allowed"]["value"] == 0

    mla_kwargs = {
        "query": torch.empty(total_q, 8, 576, dtype=torch.bfloat16),
        "kv_cache": torch.empty(4, page_size, 576, dtype=torch.bfloat16),
        "block_tables": torch.tensor(((0, 1), (2, 3)), dtype=torch.int32),
        "seq_lens_kv": seq_lens_kv,
        "qo_indptr": qo_indptr,
    }
    mla_base = {
        "packed_query": True,
        "mask_type": "causal",
        "max_q_len": 3,
        "max_kv_len": 2 * page_size,
        "kv_lora_rank": 512,
        "qk_rope_head_dim": 64,
    }
    mla_variants = (
        mla_base,
        {**mla_base, "mask_type": "dense"},
        {**mla_base, "max_q_len": 8},
        {**mla_base, "max_kv_len": 4 * page_size},
    )
    mla_wrapper = BatchMLADecodePagedTSWrapper()
    mla_definitions = []
    for state in mla_variants:
        mla_wrapper.plan_state = SimpleNamespace(**state)
        mla_definitions.append(fi_trace(mla_wrapper.run, **mla_kwargs))
    assert len({definition["name"] for definition in mla_definitions}) == len(
        mla_definitions
    )
    assert [
        definition["axes"]["max_q_len"]["value"] for definition in mla_definitions
    ] == [3, 3, 8, 3]
    assert [
        definition["axes"]["max_kv_len"]["value"] for definition in mla_definitions
    ] == [64, 64, 64, 128]
    assert "mask:causal" in mla_definitions[0]["tags"]
    assert "mask:dense" in mla_definitions[1]["tags"]


def test_prims_ts_mla_cp_trace_contract() -> None:
    """CP traces retain causal semantics and distinguish static/runtime metadata."""
    from flashinfer.attention.prims_ts.variants.mla_decode import (
        BatchMLADecodePagedTSWrapper,
        batch_mla_decode_with_paged_kv_cache,
    )
    from flashinfer.fi_trace import fi_trace
    from flashinfer.trace.templates.attention import (
        prims_ts_decode_mla_one_shot_trace_dispatch,
        prims_ts_decode_mla_wrapper_trace_dispatch,
    )

    query = torch.empty((2, 8, 96, 576), dtype=torch.float8_e4m3fn)
    kwargs = {
        "query": query,
        "kv_cache": torch.empty((2, 1, 128, 576), dtype=torch.float8_e4m3fn),
        "block_tables": torch.tensor(((-1, -1), (0, 1)), dtype=torch.int32),
        "seq_lens_kv": torch.tensor((0, 65), dtype=torch.int32),
    }
    default_template = prims_ts_decode_mla_one_shot_trace_dispatch(**kwargs)
    assert any(
        default_template is registered
        for registered in prims_ts_decode_mla_one_shot_trace_dispatch.templates
    )
    wrapper = BatchMLADecodePagedTSWrapper()
    wrapper.plan_state = SimpleNamespace(
        packed_query=False,
        mask_type="causal",
        max_q_len=8,
        max_kv_len=128,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        cp_world=1,
        cp_interleave_size=1,
    )
    ordinary = fi_trace(wrapper.run, **kwargs)
    wrapper.plan_state.cp_world = 8
    wrapper.plan_state.cp_interleave_size = 128
    bounded = fi_trace(wrapper.run, **kwargs, cp_rank=7)
    assert ordinary["name"] != bounded["name"]
    assert bounded["axes"]["causal"]["value"] == 1
    assert ordinary["axes"]["causal"]["value"] == 1
    assert "min(seq_lens_kv) >= 0" in bounded["constraints"]
    assert "min(seq_lens_kv) >= 1" not in bounded["constraints"]
    assert "min(seq_lens_kv) >= 1" in ordinary["constraints"]
    assert "context_parallel" in bounded["tags"]
    assert "mask:causal" in bounded["tags"]
    assert "kv_bounds" not in ordinary["inputs"]

    one_shot_kwargs = dict(kwargs)
    ordinary_one_shot = batch_mla_decode_with_paged_kv_cache.fi_trace(**one_shot_kwargs)
    bounded_one_shot = batch_mla_decode_with_paged_kv_cache.fi_trace(
        **one_shot_kwargs, cp_world=8, cp_interleave_size=128, cp_rank=7
    )
    assert ordinary_one_shot["name"] != bounded_one_shot["name"]
    assert "kv_bounds" not in ordinary_one_shot["inputs"]
    for definition in (bounded, bounded_one_shot):
        assert "_cp8_i128" in definition["name"]
        assert definition["axes"]["cp_world"]["value"] == 8
        assert definition["axes"]["cp_interleave_size"]["value"] == 128
        assert definition["axes"]["zero_empty_rows"]["value"] == 1
        assert "cp_rank" not in definition["axes"]
        assert definition["inputs"]["cp_rank"]["dtype"] == "int32"
        assert "max(seq_lens_kv) <= max_kv_len" not in definition["constraints"]
        assert "Global logical" in definition["inputs"]["seq_lens_kv"]["description"]
        assert "unknown" not in str(definition["inputs"])
    for template in (
        prims_ts_decode_mla_wrapper_trace_dispatch(self=wrapper, **kwargs, cp_rank=7),
        prims_ts_decode_mla_one_shot_trace_dispatch(
            **one_shot_kwargs, cp_world=8, cp_interleave_size=128, cp_rank=7
        ),
    ):
        assert_template_constraints_valid(template, label=template.name_prefix)

    wrapper.plan_state.zero_empty_rows = False
    opt_out = fi_trace(wrapper.run, **kwargs, cp_rank=7)
    opt_out_one_shot = batch_mla_decode_with_paged_kv_cache.fi_trace(
        **one_shot_kwargs,
        cp_world=8,
        cp_interleave_size=128,
        cp_rank=7,
        zero_empty_rows=False,
    )
    for definition in (opt_out, opt_out_one_shot):
        assert "_no_zero_empty_rows" in definition["name"]
        assert definition["axes"]["zero_empty_rows"]["value"] == 0
        assert "unspecified" in definition["description"]
    assert opt_out["name"] != bounded["name"]
    assert opt_out_one_shot["name"] != bounded_one_shot["name"]
    assert "zero_empty_rows" in opt_out_one_shot["inputs"]
    # Ignored flags must not break canonical template identity without CP.
    assert (
        prims_ts_decode_mla_one_shot_trace_dispatch(
            **kwargs,
            zero_empty_rows=False,
        )
        is default_template
    )


# ---------------------------------------------------------------------------
# End-to-end checks: fi_trace with auto-generated CPU tensors
#
# The simpler ops (no tuple inputs, standard dtypes) are checked
# automatically. Wrappers with complex inputs (tuple paged_kv_cache, fp8
# scale tensors) are skipped here — their correctness is covered by the
# targeted tests in tests/test_fi_trace.py.
# ---------------------------------------------------------------------------

_E2E_SKIP = {
    # Tuple inputs (paged_kv_cache) need manual construction:
    "gqa_paged_decode",
    "gqa_paged_prefill",
    # MoE fp8: top_k / intermediate_size are scalar kwargs (not tensor dims) and
    # hidden_states_scale is optional — covered by test_fi_trace_complete_moe_routing.
    "moe_fp8_block_scale_ds_routing",
    "moe_fp8_block_scale_default_routing",
    "moe_fp8_block_scale_renormalize_routing",
    "moe_fp8_block_scale_llama4_routing",
    "moe_fp8_block_scale_renormalize_naive_routing",
    "moe_fp8_block_scale_topk_routing",
    # MoE fp4: same reason — covered by test_fi_trace_complete_moe_fp4_routing.
    "moe_fp4_block_scale_ds_routing",
    "moe_fp4_block_scale_default_routing",
    "moe_fp4_block_scale_renormalize_routing",
    "moe_fp4_block_scale_llama4_routing",
    "moe_fp4_block_scale_renormalize_naive_routing",
    "moe_fp4_block_scale_topk_routing",
    # Packed dimensions and the capacity-sized in-place output contract are
    # covered by the targeted AlphaMoE trace test below.
    "alphamoe_nvfp4_aligned_moe",
    # Shared FP4 requires explicit routed/physical expert geometry and scalar
    # routing args; covered by test_fi_trace_emits_fp4_shared_expert_definition.
    "moe_fp4_block_scale_ds_shared_experts",
    # Method receiver supplies the real process-group size. The generic sample
    # builder has no communicator; test_ulysses_trace covers both ws=1 schema
    # generation and the multi-rank trace-apply routing miss.
    "ulysses_scatter_heads",
    "ulysses_gather_heads",
    "ulysses_exchange_chunks",
    # Takes packed NVFP4 operands with 128x4-padded E4M3 scales, which the
    # generic sampler does not build; tests/cpu/trace/test_mm_fp4_reference.py
    # traces such inputs.
    "gemm_fp4_v2",
}

_E2E_PAIRS = [(f, t, l) for f, t, l in _ALL_PAIRS if l not in _E2E_SKIP]
_E2E_IDS = [label for _, _, label in _E2E_PAIRS]


@pytest.mark.parametrize("func,template,label", _E2E_PAIRS, ids=_E2E_IDS)
def test_fi_trace_complete(func, template, label):
    """fi_trace with auto-generated CPU tensors must return a complete definition."""
    assert_fi_trace_complete(func, template, label=label)


def test_prims_ts_q_token_kv_block_sparse_trace_and_root_exports():
    """Graduated QToken APIs export from package root and support bound/one-shot fi_trace."""
    import flashinfer
    from flashinfer.attention.prims_ts.variants.q_token_kv_block_sparse_metadata.metadata import (
        PlanConfig,
    )

    for name in (
        "QTokenKvBlockSparsePagedTSWrapper",
        "q_token_kv_block_sparse_attention_with_paged_kv_cache",
        "get_q_token_kv_block_sparse_workspace_size",
        "get_q_token_kv_block_sparse_max_workspace_size",
        "suggest_q_token_kv_block_sparse_group_size",
        "validate_q_token_kv_block_sparse_group_size",
        "make_q_token_kv_block_sparse_qo_indptr",
    ):
        assert name in dir(flashinfer)
        obj = getattr(flashinfer, name)
        assert not getattr(obj, "is_experimental", False)
    for method in (
        flashinfer.QTokenKvBlockSparsePagedTSWrapper.__init__,
        flashinfer.QTokenKvBlockSparsePagedTSWrapper.plan,
        flashinfer.QTokenKvBlockSparsePagedTSWrapper.run,
    ):
        assert not getattr(method, "is_experimental", False)

    B, total_q, Hq, Hkv, D, PS, topk, max_kv = 2, 8, 32, 4, 128, 32, 16, 2048
    pages_per_req = max_kv // PS
    num_pages = B * pages_per_req
    q = torch.randn(total_q, Hq, D, dtype=torch.bfloat16)
    k_cache = torch.zeros(num_pages, Hkv, PS, D, dtype=torch.bfloat16)
    v_cache = torch.zeros_like(k_cache)
    block_table = torch.arange(num_pages, dtype=torch.int32).view(B, pages_per_req)
    indexer_block_ids = torch.zeros(total_q, topk, dtype=torch.int32)
    token_to_request = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.int32)
    query_positions = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3], dtype=torch.int32)
    qo_indptr = torch.tensor([0, 4, 8], dtype=torch.int32)
    workspace = torch.zeros(64, dtype=torch.int8)

    one_shot = (
        flashinfer.q_token_kv_block_sparse_attention_with_paged_kv_cache.fi_trace(
            q=q,
            paged_kv_cache=(k_cache, v_cache),
            block_table=block_table,
            indexer_block_ids=indexer_block_ids,
            token_to_request=token_to_request,
            query_positions=query_positions,
            workspace_buffer=workspace,
            max_seq_len_kv=max_kv,
            group_size=4,
            kv_block_size=4,
            qo_indptr=qo_indptr,
        )
    )
    assert one_shot["op_type"] == "q_token_kv_block_sparse"
    assert one_shot["outputs"]["output"]["dtype"] == "bfloat16"
    assert "status:experimental" not in one_shot["tags"]

    # Populate wrapper.config using the real PlanConfig dataclass (same field plan() sets).
    wrapper = flashinfer.QTokenKvBlockSparsePagedTSWrapper()
    wrapper.config = PlanConfig(
        device=torch.device("cpu"),
        batch_size=2,
        num_qo_heads=Hq,
        num_kv_heads=Hkv,
        head_dim=D,
        kv_block_size=4,
        page_size=PS,
        block_topk=topk,
        max_seq_len_kv=max_kv,
        group_size=4,
        packed_query=True,
        split_kv=True,
        share_pattern_across_kv_heads=True,
        count_current_block_in_topk=True,
        balanced_scheduler=None,
        q_dtype=torch.bfloat16,
        kv_dtype=torch.bfloat16,
        out_dtype=torch.bfloat16,
        sm_scale=D**-0.5,
        v_scale=1.0,
        workspace_buffer=workspace,
        enable_pdl=False,
    )
    bound = flashinfer.fi_trace(
        wrapper.run,
        q=q,
        paged_kv_cache=(k_cache, v_cache),
        block_table=block_table,
        indexer_block_ids=indexer_block_ids,
        token_to_request=token_to_request,
        query_positions=query_positions,
        qo_indptr=qo_indptr,
    )
    assert bound["op_type"] == "q_token_kv_block_sparse"
    assert bound["outputs"]["output"]["dtype"] == "bfloat16"
    assert "status:experimental" not in bound["tags"]

    # Golden JSON files stay synchronized with both live templates.
    out_dir = Path(__file__).parent / "fi_trace_out"
    for defn in (one_shot, bound):
        golden = out_dir / f"{defn['name']}.json"
        assert golden.is_file(), f"Missing golden trace JSON: {golden}"
        assert json.loads(golden.read_text(encoding="utf-8")) == defn

    # Plan-inherited device tensor scale updates the scale suffix and schema.
    wrapper.config = PlanConfig(
        **{
            **wrapper.config.__dict__,
            "v_scale": torch.full((1,), 0.5, dtype=torch.float32),
        }
    )
    bound_tensor_scale = flashinfer.fi_trace(
        wrapper.run,
        q=q,
        paged_kv_cache=(k_cache, v_cache),
        block_table=block_table,
        indexer_block_ids=indexer_block_ids,
        token_to_request=token_to_request,
        query_positions=query_positions,
        qo_indptr=qo_indptr,
    )
    assert "_scales_ft" in bound_tensor_scale["name"]
    assert bound_tensor_scale["inputs"]["v_scale"]["shape"] == ["global_scale_size"]

    # Fixed-Q (5D Q) with flattened (B*Nq*G, topk) indexer and seq_lens route.
    q_fixed = torch.randn(B, 1, 4, Hq, D, dtype=torch.bfloat16)
    seq_lens = torch.full((B,), 64, dtype=torch.int64)
    wrapper.config = PlanConfig(
        **{**wrapper.config.__dict__, "packed_query": False, "v_scale": 1.0}
    )
    fixed_defn = flashinfer.fi_trace(
        wrapper.run,
        q=q_fixed,
        paged_kv_cache=(k_cache, v_cache),
        block_table=block_table,
        indexer_block_ids=indexer_block_ids,
        seq_lens=seq_lens,
    )
    assert fixed_defn["axes"]["block_topk"]["value"] == topk
    assert fixed_defn["axes"]["group_size"]["value"] == 4
    assert fixed_defn["inputs"]["indexer_block_ids"]["shape"] == [
        "total_q",
        "block_topk",
    ]
    assert fixed_defn["inputs"]["seq_lens"]["dtype"] == "int64"
    assert "_i64_" in fixed_defn["name"]
    fixed_i32_defn = flashinfer.fi_trace(
        wrapper.run,
        q=q_fixed,
        paged_kv_cache=(k_cache, v_cache),
        block_table=block_table,
        indexer_block_ids=indexer_block_ids,
        seq_lens=seq_lens.to(torch.int32),
    )
    assert fixed_i32_defn["inputs"]["seq_lens"]["dtype"] == "int32"
    assert fixed_i32_defn["name"] != fixed_defn["name"]
    assert "_i64_" not in fixed_i32_defn["name"]

    # Int64 vs Int32 query_positions must also yield distinct packed trace names.
    one_shot_i64 = (
        flashinfer.q_token_kv_block_sparse_attention_with_paged_kv_cache.fi_trace(
            q=q,
            paged_kv_cache=(k_cache, v_cache),
            block_table=block_table,
            indexer_block_ids=indexer_block_ids,
            token_to_request=token_to_request,
            query_positions=query_positions.to(torch.int64),
            workspace_buffer=workspace,
            max_seq_len_kv=max_kv,
            group_size=4,
            kv_block_size=4,
            qo_indptr=qo_indptr,
        )
    )
    assert one_shot_i64["inputs"]["query_positions"]["dtype"] == "int64"
    assert "_i64_" in one_shot_i64["name"]
    assert one_shot_i64["name"] != one_shot["name"]

    # Distinct KV storage ABIs (native BF16 vs separate-scale NVFP4 vs
    # interleaved NVFP4) must produce distinct trace names without collision.
    D256 = 256
    q256 = torch.randn(total_q, Hq, D256, dtype=torch.bfloat16)
    k_bf16 = torch.zeros(num_pages, Hkv, PS, D256, dtype=torch.bfloat16)
    k_sep = torch.zeros(num_pages, Hkv, PS, D256 // 2, dtype=torch.uint8)
    k_sf = torch.zeros(num_pages, Hkv, PS, D256 // 16, dtype=torch.float8_e4m3fn)
    k_int = torch.zeros(num_pages, Hkv, PS, D256 // 2 + D256 // 16, dtype=torch.uint8)
    names = {
        flashinfer.q_token_kv_block_sparse_attention_with_paged_kv_cache.fi_trace(
            q=q256,
            paged_kv_cache=(k_bf16, k_bf16),
            block_table=block_table,
            indexer_block_ids=indexer_block_ids,
            token_to_request=token_to_request,
            query_positions=query_positions,
            workspace_buffer=workspace,
            max_seq_len_kv=max_kv,
            group_size=4,
            kv_block_size=4,
            qo_indptr=qo_indptr,
        )["name"],
        flashinfer.q_token_kv_block_sparse_attention_with_paged_kv_cache.fi_trace(
            q=q256,
            paged_kv_cache=(k_sep, k_sep),
            block_table=block_table,
            indexer_block_ids=indexer_block_ids,
            token_to_request=token_to_request,
            query_positions=query_positions,
            workspace_buffer=workspace,
            max_seq_len_kv=max_kv,
            group_size=4,
            kv_block_size=4,
            qo_indptr=qo_indptr,
            kv_scale_factors=(k_sf, k_sf),
        )["name"],
        flashinfer.q_token_kv_block_sparse_attention_with_paged_kv_cache.fi_trace(
            q=q256,
            paged_kv_cache=(k_int, k_int),
            block_table=block_table,
            indexer_block_ids=indexer_block_ids,
            token_to_request=token_to_request,
            query_positions=query_positions,
            workspace_buffer=workspace,
            max_seq_len_kv=max_kv,
            group_size=4,
            kv_block_size=4,
            qo_indptr=qo_indptr,
        )["name"],
    }
    assert len(names) == 3, f"Expected 3 distinct KV ABI trace names, got {names}"

    # Invalid routing / NVFP4 scale-factor contracts must fail before emitting traces.
    with pytest.raises(ValueError, match="query_positions"):
        flashinfer.q_token_kv_block_sparse_attention_with_paged_kv_cache.fi_trace(
            q=q,
            paged_kv_cache=(k_cache, v_cache),
            block_table=block_table,
            indexer_block_ids=indexer_block_ids,
            token_to_request=token_to_request,
            query_positions=None,
            workspace_buffer=workspace,
            max_seq_len_kv=max_kv,
            qo_indptr=qo_indptr,
        )
    with pytest.raises(ValueError, match="seq_lens"):
        flashinfer.q_token_kv_block_sparse_attention_with_paged_kv_cache.fi_trace(
            q=q,
            paged_kv_cache=(k_cache, v_cache),
            block_table=block_table,
            indexer_block_ids=indexer_block_ids,
            token_to_request=token_to_request,
            query_positions=query_positions,
            workspace_buffer=workspace,
            max_seq_len_kv=max_kv,
            qo_indptr=qo_indptr,
            seq_lens=seq_lens,
        )
    with pytest.raises(ValueError, match="float8_e4m3fn"):
        flashinfer.q_token_kv_block_sparse_attention_with_paged_kv_cache.fi_trace(
            q=q256,
            paged_kv_cache=(k_sep, k_sep),
            block_table=block_table,
            indexer_block_ids=indexer_block_ids,
            token_to_request=token_to_request,
            query_positions=query_positions,
            workspace_buffer=workspace,
            max_seq_len_kv=max_kv,
            qo_indptr=qo_indptr,
            kv_scale_factors=(k_sf, k_sf.to(torch.bfloat16)),
        )
    # Mismatched NVFP4 row widths and non-int32 packed qo_indptr must be rejected.
    with pytest.raises(ValueError, match="row width"):
        flashinfer.q_token_kv_block_sparse_attention_with_paged_kv_cache.fi_trace(
            q=q256,
            paged_kv_cache=(k_int, k_int),
            block_table=block_table,
            indexer_block_ids=indexer_block_ids,
            token_to_request=token_to_request,
            query_positions=query_positions,
            workspace_buffer=workspace,
            max_seq_len_kv=max_kv,
            qo_indptr=qo_indptr,
            kv_scale_factors=(k_sf, k_sf),
        )
    with pytest.raises(ValueError, match="qo_indptr"):
        flashinfer.q_token_kv_block_sparse_attention_with_paged_kv_cache.fi_trace(
            q=q,
            paged_kv_cache=(k_cache, v_cache),
            block_table=block_table,
            indexer_block_ids=indexer_block_ids,
            token_to_request=token_to_request,
            query_positions=query_positions,
            workspace_buffer=workspace,
            max_seq_len_kv=max_kv,
            qo_indptr=qo_indptr.to(torch.int64),
        )
    # Unsupported query dtype must be rejected instead of falling back to BF16.
    with pytest.raises(ValueError, match="Unsupported QToken query dtype"):
        flashinfer.q_token_kv_block_sparse_attention_with_paged_kv_cache.fi_trace(
            q=q.to(torch.float32),
            paged_kv_cache=(k_cache, v_cache),
            block_table=block_table,
            indexer_block_ids=indexer_block_ids,
            token_to_request=token_to_request,
            query_positions=query_positions,
            workspace_buffer=workspace,
            max_seq_len_kv=max_kv,
            qo_indptr=qo_indptr,
        )
    # Live dispatch must return the exact cached template objects published in
    # .templates for both int32 and int64 routing (Trace Apply identity match).
    from flashinfer.trace.templates.attention import (
        prims_ts_q_token_kv_block_sparse_trace_dispatch,
    )

    published_ids = {
        id(t) for t in prims_ts_q_token_kv_block_sparse_trace_dispatch.templates
    }
    for pos_dtype in (torch.int32, torch.int64):
        dispatched = prims_ts_q_token_kv_block_sparse_trace_dispatch(
            q=q,
            paged_kv_cache=(k_cache, v_cache),
            block_table=block_table,
            indexer_block_ids=indexer_block_ids,
            token_to_request=token_to_request,
            query_positions=query_positions.to(pos_dtype),
            workspace_buffer=workspace,
            max_seq_len_kv=max_kv,
            group_size=4,
            kv_block_size=4,
            qo_indptr=qo_indptr,
        )
        assert id(dispatched) in published_ids, (
            f"Live dispatched template for {pos_dtype} not identical to published template"
        )


@pytest.mark.parametrize("layout", ["sage2_sm90", "sage2_sm89_sm120"])
@pytest.mark.parametrize(
    "declared_head_dim,expected_head_dim", [(None, 64), (64, 64), (128, 128)]
)
def test_ulysses_qkv_sample_head_dim(layout, declared_head_dim, expected_head_dim):
    from copy import copy

    from flashinfer.trace.templates.comm import ulysses_scatter_qkv_trace_dispatch

    template = copy(
        ulysses_scatter_qkv_trace_dispatch(workspace=SimpleNamespace(layout=layout))
    )
    template.axes = {
        **template.axes,
        "head_dim": Const(value=declared_head_dim, abbrev="d"),
    }
    kwargs = _make_sample_kwargs(template)
    for name in ("q", "k", "v"):
        assert kwargs[name].shape == (1, 65, 8, expected_head_dim)
    definition = template.build_fi_trace_fn(
        "flashinfer.comm.ulysses.UlyssesCommunicator.scatter_qkv"
    )(**kwargs)
    assert definition["axes"]["head_dim"]["value"] == expected_head_dim


# ---------------------------------------------------------------------------
# Targeted end-to-end checks for templates skipped above
# ---------------------------------------------------------------------------


def test_fi_trace_complete_gqa_paged_decode():
    """GQA paged decode: tuple paged_kv_cache input handled correctly."""
    from flashinfer.decode import BatchDecodeWithPagedKVCacheWrapper
    from flashinfer.trace.templates.attention import (
        gqa_paged_decode_trace,  # noqa: F401
    )

    B, H, KV, D, P, NP = 4, 8, 4, 64, 16, 8
    q = torch.zeros(B, H, D, dtype=torch.bfloat16)
    k = torch.zeros(NP, P, KV, D, dtype=torch.bfloat16)
    v = torch.zeros(NP, P, KV, D, dtype=torch.bfloat16)

    defn = BatchDecodeWithPagedKVCacheWrapper.run.fi_trace(q=q, paged_kv_cache=(k, v))
    assert defn["axes"]["num_qo_heads"]["value"] == H
    assert defn["axes"]["page_size"]["value"] == P
    # Optional plan-phase inputs (kv_indptr, kv_indices, sm_scale) may have "unknown" dtype
    # when not passed to run(); only check non-optional inputs.
    non_optional_unknown = [
        k
        for k, v in defn["inputs"].items()
        if isinstance(v, dict)
        and v.get("dtype") == "unknown"
        and not v.get("optional", False)
    ]
    assert not non_optional_unknown, (
        f"Non-optional inputs with unknown dtype: {non_optional_unknown}"
    )
    assert "unknown" not in str(defn["outputs"])


def test_fi_trace_complete_alphamoe_nvfp4_aligned_moe():
    """AlphaMoE trace preserves packed NVFP4 and in-place output semantics."""

    from flashinfer.fused_moe import alphamoe_nvfp4_aligned_moe

    kwargs = {
        "hidden_states": torch.zeros(8, 128, dtype=torch.uint8),
        "hidden_states_scale": torch.ones(8, 16, dtype=torch.float8_e4m3fn),
        "gemm1_weights": torch.zeros(4, 256, 128, dtype=torch.uint8),
        "gemm1_weights_scale": torch.ones(4, 256, 16, dtype=torch.float8_e4m3fn),
        "gemm2_weights": torch.zeros(4, 256, 64, dtype=torch.uint8),
        "gemm2_weights_scale": torch.ones(4, 256, 8, dtype=torch.float8_e4m3fn),
        "output1_scale_gate_scalar": torch.ones(4, dtype=torch.float32),
        "output1_scale_scalar": torch.ones(4, dtype=torch.float32),
        "output2_scale_scalar": torch.ones(4, dtype=torch.float32),
        "sorted_token_ids": torch.zeros(48, dtype=torch.int32),
        "expert_ids": torch.zeros(6, dtype=torch.int32),
        "num_tokens_post_padded": torch.zeros(1, dtype=torch.int32),
        "topk_weights": torch.zeros(8, 2, dtype=torch.float32),
        "out": torch.zeros(8, 256, dtype=torch.bfloat16),
        "top_k": 2,
        "block_m": 8,
        "routed_scaling_factor": 2.5,
    }
    defn = alphamoe_nvfp4_aligned_moe.fi_trace(**kwargs)
    assert defn["name"] == ("alphamoe_nvfp4_aligned_moe_topk2_e4_h256_n256_bm8")
    assert defn["axes"]["hidden_size"]["value"] == 256
    assert defn["axes"]["gemm1_out_size"]["value"] == 256
    assert defn["axes"]["num_packed_hidden"]["value"] == 128
    assert defn["axes"]["num_hidden_scale_blocks"]["value"] == 16
    assert defn["axes"]["num_packed_intermediate"]["value"] == 64
    assert defn["axes"]["num_intermediate_scale_blocks"]["value"] == 8
    assert defn["axes"]["one"]["value"] == 1
    assert defn["inputs"]["hidden_states"]["dtype"] == "uint8"
    assert defn["inputs"]["hidden_states_scale"]["dtype"] == "float8_e4m3fn"
    assert defn["inputs"]["output1_scale_gate_scalar"]["shape"] == ["num_experts"]
    assert defn["inputs"]["output1_scale_scalar"]["dtype"] == "float32"
    assert defn["inputs"]["output2_scale_scalar"]["dtype"] == "float32"
    assert defn["inputs"]["topk_weights"]["dtype"] == "float32"
    assert defn["inputs"]["out"]["dtype"] == "bfloat16"
    assert "optional" not in defn["inputs"]["out"]
    assert defn["outputs"]["out"]["dtype"] == "bfloat16"
    assert defn["outputs"]["out"]["param"] == "out"
    assert "unknown" not in str(defn)


def test_fi_trace_cudnn_batch_decode_multi_token_rows_have_their_own_axis():
    """q_len_per_req > 1: q / output carry batch_size * q_len_per_req rows
    while block_tables keeps batch_size rows. One shared axis could not
    describe both (B=4, q_len 2: q is (8, H, D), the table (4, pages)); the
    decode template gives the rows ``num_q_rows`` and the extractors read the
    two counts from their own tensors."""
    from flashinfer.cudnn.decode import cudnn_batch_decode_with_kv_cache
    from flashinfer.trace.templates.attention import (
        _CUDNN_PAGED_AXES,
        cudnn_batch_decode_trace,
    )

    B, QL, H, KV, D, P, NPPS = 4, 2, 8, 4, 128, 16, 4
    kwargs = dict(
        q=torch.zeros(B * QL, H, D, dtype=torch.bfloat16),
        k_cache=torch.zeros(B * NPPS, KV, P, D, dtype=torch.bfloat16),
        v_cache=torch.zeros(B * NPPS, KV, P, D, dtype=torch.bfloat16),
        scale=1.0 / D**0.5,
        workspace_buffer=torch.zeros(1, dtype=torch.uint8),
        max_sequence_kv=NPPS * P,
        block_tables=torch.zeros(B, NPPS, dtype=torch.int32),
        q_len_per_req=QL,
    )
    extractors = cudnn_batch_decode_trace._build_axis_extractors()
    assert extractors["num_q_rows"](kwargs) == B * QL
    assert extractors["batch_size"](kwargs) == B
    assert extractors["num_pages_per_seq"](kwargs) == NPPS

    defn = cudnn_batch_decode_with_kv_cache.fi_trace(**kwargs)
    assert defn["inputs"]["q"]["shape"] == ["num_q_rows", "num_heads_qo", "head_dim"]
    assert defn["outputs"]["output"]["shape"][0] == "num_q_rows"
    assert defn["inputs"]["block_tables"]["shape"] == [
        "batch_size",
        "num_pages_per_seq",
    ]
    assert defn["axes"]["num_q_rows"]["type"] == "var"
    assert defn["axes"]["batch_size"]["type"] == "var"
    assert defn["axes"]["num_heads_qo"]["value"] == H
    assert defn["axes"]["head_dim"]["value"] == D
    assert defn["axes"]["page_size"]["value"] == P
    # The prefill template keeps the shared axis map untouched.
    assert "num_q_rows" not in _CUDNN_PAGED_AXES


@pytest.mark.parametrize(
    "routing_method_type,top_k,extra_kwargs,expected_name_prefix",
    [
        # routing_method_type 0 — Default (softmax top-k)
        (0, 4, {}, "moe_fp8_block_scale_default_routing"),
        # routing_method_type 1 — Renormalize (top-k then softmax)
        (1, 4, {}, "moe_fp8_block_scale_renormalize_routing"),
        # routing_method_type 2 — DeepSeekV3 (group routing; needs n_group / topk_group)
        (2, 4, {"n_group": 4, "topk_group": 2}, "moe_fp8_block_scale_ds_routing"),
        # routing_method_type 3 — Llama4 (top-1 sigmoid)
        (3, 1, {}, "moe_fp8_block_scale_llama4_routing"),
        # routing_method_type 4 — RenormalizeNaive (softmax → top-k → renorm)
        (4, 4, {}, "moe_fp8_block_scale_renormalize_naive_routing"),
        # routing_method_type 5 — TopK (uniform weights, no score normalisation)
        (5, 4, {}, "moe_fp8_block_scale_topk_routing"),
    ],
    ids=["default", "renormalize", "ds", "llama4", "renormalize_naive", "topk"],
)
def test_fi_trace_complete_moe_routing(
    routing_method_type, top_k, extra_kwargs, expected_name_prefix
):
    """MoE routing variants: fp8 + scale tensor shapes handled correctly for each routing type."""
    from flashinfer.fused_moe import trtllm_fp8_block_scale_moe

    T, E, EL, H, I, BS = 4, 16, 2, 256, 64, 128
    defn = trtllm_fp8_block_scale_moe.fi_trace(
        routing_logits=torch.zeros(T, E, dtype=torch.float32),
        routing_bias=torch.zeros(E, dtype=torch.bfloat16),
        hidden_states=torch.zeros(T, H, dtype=torch.float8_e4m3fn),
        hidden_states_scale=torch.ones(H // BS, T, dtype=torch.float32),
        gemm1_weights=torch.zeros(EL, 2 * I, H, dtype=torch.float8_e4m3fn),
        gemm1_weights_scale=torch.ones(EL, (2 * I) // BS, H // BS, dtype=torch.float32),
        gemm2_weights=torch.zeros(EL, H, I, dtype=torch.float8_e4m3fn),
        gemm2_weights_scale=torch.ones(EL, H // BS, I // BS, dtype=torch.float32),
        num_experts=E,
        top_k=top_k,
        intermediate_size=I,
        local_expert_offset=0,
        local_num_experts=EL,
        routed_scaling_factor=1.0,
        routing_method_type=routing_method_type,
        **extra_kwargs,
    )
    assert defn["op_type"] == "moe"
    assert defn["axes"]["num_local_experts"]["value"] == EL
    assert defn["axes"]["hidden_size"]["value"] == H
    assert defn["axes"]["top_k"]["value"] == top_k
    assert defn["name"].startswith(expected_name_prefix)
    assert "unknown" not in str(defn["inputs"])


@pytest.mark.parametrize(
    "routing_method_type,top_k,extra_kwargs,expected_name_prefix",
    [
        (0, 4, {}, "moe_fp4_block_scale_default_routing"),
        (1, 4, {}, "moe_fp4_block_scale_renormalize_routing"),
        (2, 4, {"n_group": 4, "topk_group": 2}, "moe_fp4_block_scale_ds_routing"),
        (3, 1, {}, "moe_fp4_block_scale_llama4_routing"),
        (4, 4, {}, "moe_fp4_block_scale_renormalize_naive_routing"),
        (5, 4, {}, "moe_fp4_block_scale_topk_routing"),
        (1, 4, {"activation_type": 10}, "moe_fp4_block_scale_renormalize_routing"),
    ],
    ids=[
        "default",
        "renormalize",
        "ds",
        "llama4",
        "renormalize_naive",
        "topk",
        "situ",
    ],
)
def test_fi_trace_complete_moe_fp4_routing(
    routing_method_type, top_k, extra_kwargs, expected_name_prefix
):
    """MoE routing variants: fp4 + scale tensor shapes handled correctly for each routing type."""
    from flashinfer.fused_moe import trtllm_fp4_block_scale_moe

    # NvFP4: block_size=16, packed hidden → [T, H//2], scale → [T, H//16]
    T, E, EL, H, I, BS = 4, 16, 2, 256, 64, 16
    defn = trtllm_fp4_block_scale_moe.fi_trace(
        routing_logits=torch.zeros(T, E, dtype=torch.float32),
        routing_bias=None,
        hidden_states=torch.zeros(T, H // 2, dtype=torch.uint8),
        hidden_states_scale=torch.zeros(T, H // BS, dtype=torch.float8_e4m3fn),
        gemm1_weights=torch.zeros(EL, 2 * I, H // 2, dtype=torch.uint8),
        gemm1_weights_scale=torch.zeros(EL, 2 * I, H // BS, dtype=torch.float8_e4m3fn),
        gemm1_bias=None,
        gemm1_alpha=None,
        gemm1_beta=None,
        gemm1_clamp_limit=None,
        gemm2_weights=torch.zeros(EL, H, I // 2, dtype=torch.uint8),
        gemm2_weights_scale=torch.zeros(EL, H, I // BS, dtype=torch.float8_e4m3fn),
        gemm2_bias=None,
        output1_scale_scalar=torch.ones(EL, dtype=torch.float32),
        output1_scale_gate_scalar=torch.ones(EL, dtype=torch.float32),
        output2_scale_scalar=torch.ones(EL, dtype=torch.float32),
        num_experts=E,
        top_k=top_k,
        intermediate_size=I,
        local_expert_offset=0,
        local_num_experts=EL,
        routed_scaling_factor=None,
        routing_method_type=routing_method_type,
        **extra_kwargs,
    )
    assert defn["op_type"] == "moe"
    assert defn["axes"]["num_local_experts"]["value"] == EL
    assert defn["axes"]["hidden_size"]["value"] == H
    assert defn["axes"]["top_k"]["value"] == top_k
    if "activation_type" in extra_kwargs:
        assert (
            defn["axes"]["activation_type"]["value"] == extra_kwargs["activation_type"]
        )
    assert defn["name"].startswith(expected_name_prefix)
    non_optional_unknown = [
        k
        for k, v in defn["inputs"].items()
        if isinstance(v, dict) and v.get("dtype") == "unknown" and not v.get("optional")
    ]
    assert not non_optional_unknown, (
        f"Non-optional inputs with unknown dtype: {non_optional_unknown}"
    )


# ---------------------------------------------------------------------------
# Meta-tests: verify the checkers themselves catch broken templates
#
# These create intentionally wrong templates inline and assert that the
# checker utilities raise AssertionError.  If a checker ever silently
# ignores a bug, these tests will fail.
# ---------------------------------------------------------------------------


def _make_gdn_decode_func():
    """Return the real gated_delta_rule_decode for use in meta-tests."""
    import flashinfer.gdn_decode

    return flashinfer.gdn_decode.gated_delta_rule_decode


def test_checker_rejects_wrong_param():
    """Signature checker must catch a param= that doesn't exist in the function."""
    # 'state' in gated_delta_rule_decode is a required positional arg.
    # Deliberately map it to a non-existent param name 'hidden_state'.
    broken = TraceTemplate(
        op_type="gdn",
        name_prefix="gdn_decode_broken_param",
        axes={"batch_size": Var(), "head_size": Const(abbrev="d")},
        inputs={
            "q": Tensor(["batch_size", "head_size"]),
            # 'state' exists in the real function; 'hidden_state' does not.
            "state": Tensor(["batch_size", "head_size"], param="hidden_state"),
        },
        outputs={"output": Tensor(["batch_size", "head_size"], dtype_from="q")},
    )
    func = _make_gdn_decode_func()
    with pytest.raises(AssertionError, match="param=.*hidden_state.*not found"):
        assert_template_signature_consistency(func, broken, label="meta-test")


def test_checker_rejects_uncovered_const_axis():
    """Axes checker must catch a Const axis that has no tensor or function-param source."""
    broken = TraceTemplate(
        op_type="gdn",
        name_prefix="gdn_decode_broken_axis",
        axes={
            "batch_size": Var(),
            "head_size": Const(abbrev="d"),
            # 'mystery_dim' is a Const axis but appears in no tensor dim_names,
            # no Scalar input key, and no parameter of gated_delta_rule_decode.
            "mystery_dim": Const(abbrev="m"),
        },
        inputs={"q": Tensor(["batch_size", "head_size"])},
        outputs={"output": Tensor(["batch_size", "head_size"], dtype_from="q")},
    )
    func = _make_gdn_decode_func()
    with pytest.raises(AssertionError, match="mystery_dim"):
        assert_template_axes_covered(broken, label="meta-test", func=func)


def test_checker_rejects_unknown_dtype_in_e2e():
    """End-to-end checker must catch a template whose output dtype resolves to 'unknown'."""
    # dtype_from="nonexistent_input" refers to an input key that doesn't exist,
    # so the output dtype will be "unknown" at fi_trace time.
    broken = TraceTemplate(
        op_type="gdn",
        name_prefix="gdn_decode_broken_dtype",
        axes={"batch_size": Var(), "head_size": Const(abbrev="d")},
        inputs={"q": Tensor(["batch_size", "head_size"])},
        outputs={
            "output": Tensor(
                ["batch_size", "head_size"], dtype_from="nonexistent_input"
            )
        },
    )
    func = _make_gdn_decode_func()
    with pytest.raises(AssertionError, match="unknown dtype"):
        assert_fi_trace_complete(func, broken, label="meta-test")
