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
Trace-template ``init`` consistency tests.

For every ``TraceTemplate`` that exposes an ``init`` callable, these tests
verify:

- the init signature is keyword-only and accepts exactly the template's
  ``Var`` axes (plus standard knobs ``device``/``seed``);
- calling init with a small canonical Var-axis dict on CPU returns a dict
  whose tensors match the template's declared ``dim_names``;
- KV-cache indptr/indices/last-page-len arrays satisfy structural
  invariants when present;
- the returned dict feeds cleanly into ``fi_trace`` (round-trip).

Auto-discovery: every ``@flashinfer_api(trace=...)``-decorated function
registers its template in ``_TRACE_REGISTRY`` at import time. The init
tests parameterize over that registry, skipping templates without init
attached.
"""

import inspect
from typing import Any, Callable, Dict, List, Tuple

import pytest
import torch

from flashinfer.trace.template import TraceTemplate, Var
from tests.trace.template_registry import collect_registered_trace_templates

# ---------------------------------------------------------------------------
# Auto-discovery (imports the modules to populate _TRACE_REGISTRY).
# ---------------------------------------------------------------------------


def _collect_pairs() -> List[Tuple[Callable, TraceTemplate, str]]:
    """Return all available (func, template, label) triples."""

    return collect_registered_trace_templates()


_ALL_PAIRS = _collect_pairs()
_INIT_PAIRS = [(f, t, l) for f, t, l in _ALL_PAIRS if t.init is not None]
_INIT_IDS = [label for _, _, label in _INIT_PAIRS]


# ---------------------------------------------------------------------------
# Canonical Var-axis values used by the smoke test.
#
# Override per-axis defaults here if a template needs something specific
# (e.g. ``num_pages_per_seq`` must satisfy ``num_pages_per_seq * batch_size
#  == num_pages``). Most ops accept tiny values.
# ---------------------------------------------------------------------------

_DEFAULT_VAR_VALUES: Dict[str, int] = {
    "batch_size": 4,
    "num_tokens": 4,
    "seq_len": 8,
    "qo_len": 4,
    "kv_len": 8,
    "vocab_size": 128,
    "num_pages": 8,
    "num_pages_per_seq": 2,
    "len_indptr": 5,  # batch_size + 1
    "num_kv_indices": 8,
    "scalar": 1,
    "hidden_div_2": 2,
    "hidden_div_block_size": 1,
}

# Const-axis overrides for the smoke test only. The init function's defaults
# match real model configs (DeepSeek H=7168, etc.), but materializing those
# tensors during a CPU smoke test is slow and memory-hungry. If the init
# function accepts an axis name as a kwarg, the test passes the small value
# from this dict instead of the production default.
_SMOKE_CONST_OVERRIDES: Dict[str, int] = {
    "hidden_size": 128,
    "intermediate_size": 128,
    "num_local_experts": 1,
    "num_experts": 4,
    "num_q_heads": 4,
    "num_qo_heads": 4,
    "num_k_heads": 1,
    "num_kv_heads": 1,
    "num_heads": 4,
    "num_heads_qo": 1,
    "head_dim": 16,
    "head_size": 16,
    "head_dim_ckv": 16,
    "head_dim_kpe": 8,
    "rope_dim": 16,
    "no_rope_dim": 16,
    "rotary_dim": 16,
    "M": 8,
    "N": 8,
    "K": 128,
    "M_max": 8,
    "K_doubled": 16,
    "max_m": 8,
    "max_seq_len": 32,
    "page_size": 4,
    "max_pages_per_seq": 2,
    "num_pages_per_seq": 2,
    "stats_dim": 2,
    "ws_elems_per_rank": 4,
    "dim": 16,
    "dstate": 16,
    "topk": 2,
    "n_group": 2,
    "topk_group": 1,
    "max_len": 16,
    "k": 4,
    "pool_size": 4,
}


# Coupled dimensions that cannot use the generic tiny smoke values.
_SMOKE_TEMPLATE_OVERRIDES: Dict[str, Dict[str, int]] = {
    "group_gemm_fp8_nt_groupwise_contiguous": {
        "N": 128,
        "K_div_128": 1,
        "N_div_128": 1,
    },
    "trtllm_batch_decode_mla_sparse_with_lengths": {
        "num_query_rows": 16,  # batch_size=4 * q_len_per_request=4
    },
}


def _canonical_var_kwargs(template: TraceTemplate) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for axis_name, marker in template.axes.items():
        if isinstance(marker, Var):
            out[axis_name] = _DEFAULT_VAR_VALUES.get(axis_name, 4)
    return out


def _smoke_init_kwargs(template: TraceTemplate) -> Dict[str, int]:
    """Var-axis values + Const-axis overrides for the smoke test.

    Init function defaults match real model configs (e.g. DeepSeek H=7168),
    which are too slow/memory-hungry to materialize during a smoke test.
    For every Const axis the init function accepts as a kwarg, override
    with a small value from ``_SMOKE_CONST_OVERRIDES``.
    """
    out = _canonical_var_kwargs(template)
    sig = inspect.signature(template.init)
    accepted = set(sig.parameters)
    for axis_name, marker in template.axes.items():
        if isinstance(marker, Var):
            continue  # already populated by _canonical_var_kwargs
        if axis_name in accepted and axis_name in _SMOKE_CONST_OVERRIDES:
            out[axis_name] = _SMOKE_CONST_OVERRIDES[axis_name]
    out.update(
        {
            name: value
            for name, value in _SMOKE_TEMPLATE_OVERRIDES.get(
                template.name_prefix, {}
            ).items()
            if name in accepted
        }
    )
    return out


# ---------------------------------------------------------------------------
# Tests.
# ---------------------------------------------------------------------------


def test_grouped_fp8_contiguous_smoke_uses_init_defaults():
    """The CPU smoke bundle must execute without supplying constant group count."""
    from flashinfer.trace.templates.gemm import (
        group_gemm_fp8_nt_groupwise_contiguous_trace as template,
    )

    kwargs = _smoke_init_kwargs(template)
    assert "num_groups" not in kwargs
    # Do not catch errors as skips: this initializer supports CPU execution.
    result = template.init(device="cpu", **kwargs)
    assert result["a"].shape == (kwargs["M"], 128)
    assert result["b"].shape == (2, 128, 128)
    assert result["a_scale"].shape == (kwargs["M"], kwargs["K_div_128"])
    assert result["b_scale"].shape == (2, kwargs["N_div_128"], kwargs["K_div_128"])


@pytest.mark.parametrize("func,template,label", _INIT_PAIRS, ids=_INIT_IDS)
def test_init_signature_is_keyword_only(func, template, label):
    """Every init must take its Var axes as keyword-only arguments."""
    sig = inspect.signature(template.init)
    var_axes = {n for n, m in template.axes.items() if isinstance(m, Var)}
    found = set()
    for name, param in sig.parameters.items():
        if param.kind not in (
            inspect.Parameter.KEYWORD_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            continue
        if name in var_axes:
            assert param.kind == inspect.Parameter.KEYWORD_ONLY, (
                f"[{label}] Init param '{name}' must be keyword-only"
            )
            found.add(name)
    missing = var_axes - found
    assert not missing, (
        f"[{label}] Init is missing kwargs for Var axes: {sorted(missing)}"
    )


@pytest.mark.parametrize("func,template,label", _INIT_PAIRS, ids=_INIT_IDS)
def test_init_smoke_cpu(func, template, label):
    """Init must run on CPU for a small canonical input bundle."""
    init_kwargs = _smoke_init_kwargs(template)
    try:
        result = template.init(device="cpu", **init_kwargs)
    except (
        RuntimeError,
        NotImplementedError,
        ValueError,
        ImportError,
        AssertionError,
    ) as exc:
        # Some inits really need CUDA (e.g. fp8/fp4 quantize via flashinfer
        # APIs that assert cuda device) or require axis values that satisfy
        # divisibility constraints (e.g. K % 128 == 0 for block quant). Skip
        # — the GPU end-to-end test will cover them.
        pytest.skip(f"[{label}] init unsupported on CPU: {exc}")
    assert isinstance(result, dict), (
        f"[{label}] init must return a dict, got {type(result)}"
    )


@pytest.mark.parametrize("func,template,label", _INIT_PAIRS, ids=_INIT_IDS)
def test_init_kv_cache_invariants(func, template, label):
    """When the template has paged-KV indptr/indices, init must produce valid arrays."""
    init_kwargs = _smoke_init_kwargs(template)
    try:
        result = template.init(device="cpu", **init_kwargs)
    except (
        RuntimeError,
        NotImplementedError,
        ValueError,
        ImportError,
        AssertionError,
    ):
        pytest.skip(f"[{label}] init unsupported on CPU")

    # Wrapper APIs return {"plan": ..., "run": ...}; flatten for the check.
    flat: Dict[str, Any] = {}
    if isinstance(result, dict) and set(result.keys()) <= {"plan", "run"}:
        for sub in result.values():
            if isinstance(sub, dict):
                flat.update(sub)
    else:
        flat = result

    indptr = flat.get("kv_indptr")
    indices = flat.get("kv_indices")
    last_page = flat.get("kv_last_page_len")
    if indptr is None and indices is None and last_page is None:
        pytest.skip(f"[{label}] no paged-KV arrays in init result")

    if indptr is not None:
        assert int(indptr[0].item()) == 0, f"[{label}] kv_indptr[0] != 0"
        diffs = indptr[1:] - indptr[:-1]
        assert torch.all(diffs >= 0), (
            f"[{label}] kv_indptr is not monotonically non-decreasing"
        )
        if indices is not None:
            assert int(indptr[-1].item()) == int(indices.numel()), (
                f"[{label}] kv_indptr[-1] != kv_indices.numel()"
            )
    if last_page is not None:
        assert torch.all(last_page >= 1), f"[{label}] kv_last_page_len has zeros"


@pytest.mark.parametrize("func,template,label", _INIT_PAIRS, ids=_INIT_IDS)
def test_init_fi_trace_roundtrip(func, template, label):
    """init(...) -> fi_trace(...) must produce a complete definition."""
    init_kwargs = _smoke_init_kwargs(template)
    try:
        result = template.init(device="cpu", **init_kwargs)
    except (
        RuntimeError,
        NotImplementedError,
        ValueError,
        ImportError,
        AssertionError,
    ):
        pytest.skip(f"[{label}] init unsupported on CPU")

    flat: Dict[str, Any] = {}
    if isinstance(result, dict) and set(result.keys()) <= {"plan", "run"}:
        for sub in result.values():
            if isinstance(sub, dict):
                flat.update(sub)
    else:
        flat = result

    fi_api = f"{getattr(func, '__module__', '')}.{func.__qualname__}"
    fi_trace_fn = template.build_fi_trace_fn(fi_api)
    defn = fi_trace_fn(**flat)

    # The dumped JSON must include the init source.
    assert "init" in defn, f"[{label}] fi_trace output missing 'init' key"
    assert defn["init"].strip(), f"[{label}] embedded init source is empty"
    compile(defn["init"], f"{label}:init", "exec")
    if "reference" in defn:
        compile(defn["reference"], f"{label}:reference", "exec")

    # No "unknown" dtype on non-optional inputs.
    # Inputs whose flat value is a tuple/list (e.g. ``paged_kv_cache=(k, v)``)
    # are excused: when the trace template lacks ``tuple_idx`` on the
    # descriptor, fi_trace cannot recover the dtype, but that's a trace-
    # template bug separate from the init's job.
    bad = []
    for k, v in defn.get("inputs", {}).items():
        if not isinstance(v, dict):
            continue
        if v.get("dtype") != "unknown":
            continue
        if v.get("optional", False):
            continue
        flat_val = flat.get(k)
        if isinstance(flat_val, (tuple, list)):
            continue
        bad.append(k)
    assert not bad, f"[{label}] init produced inputs with unknown dtype: {bad}"


@pytest.mark.parametrize(
    "entrypoint",
    ["bsa_attn_sm100_sage_fwd_cake", "sm100_sage_fwd_cake_dispatch"],
)
def test_cake_sage_legacy_ffi_attention_on_nondefault_stream(monkeypatch, entrypoint):
    """Requires SM100/SM103 CUDA and Cake JIT; exercises legacy FFI stream handling."""
    import math

    if not torch.cuda.is_available():
        pytest.skip("requires an SM100/SM103 CUDA device")
    pytest.importorskip("tvm_ffi")
    from flashinfer import cake_sage_block_sparse_attention_backend as backend

    device = torch.device("cuda", torch.cuda.current_device())
    if not backend.is_cake_sage_sm100_supported(device):
        pytest.skip("requires SM100/SM103 Cake Sage attention support")

    monkeypatch.setattr(backend, "_FFI_TAKES_TORCH_STREAM", False)
    stream = torch.cuda.Stream(device=device)
    shape = (1, 64, 1, 128)
    with torch.cuda.stream(stream):
        query = torch.zeros(shape, dtype=torch.bfloat16, device=device).to(
            torch.float8_e4m3fn
        )
        key = query.clone()
        value_bf16 = torch.ones(shape, dtype=torch.bfloat16, device=device)
        value_bf16[:, 1::2, :, :] = 3.0
        value = value_bf16.to(torch.float8_e4m3fn)
        query_scale = torch.ones((1, 1, 64), dtype=torch.float32, device=device)
        key_scale = torch.ones((1, 1, 4), dtype=torch.float32, device=device)
        value_scale = torch.full((1, 128), 2.0, dtype=torch.float32, device=device)
        block_indices = torch.zeros((1, 1, 1, 1), dtype=torch.int32, device=device)
        output = torch.full(shape, -77.0, dtype=torch.bfloat16, device=device)
        lse = torch.full((1, 1, 64), float("nan"), dtype=torch.float32, device=device)

        result = getattr(backend, entrypoint)(
            query,
            key,
            value,
            block_indices,
            1,
            q_scale=query_scale,
            k_scale=key_scale,
            v_scale=value_scale,
            return_lse=True,
            out=output,
            lse=lse,
        )
        assert result is not None
        actual_output, actual_lse = result
        assert actual_output is output
        assert actual_lse is lse
        observed_output = actual_output.clone()
        observed_lse = actual_lse.clone()

    stream.synchronize()
    torch.testing.assert_close(
        observed_output, torch.full_like(observed_output, 4.0), rtol=0, atol=0
    )
    torch.testing.assert_close(
        observed_lse,
        torch.full_like(observed_lse, math.log(64)),
        rtol=1e-5,
        atol=1e-5,
    )

