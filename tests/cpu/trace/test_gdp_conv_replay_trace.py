"""CPU checks of the GDP conv + replay and gated RMSNorm trace templates.

The committed JSONs' ``init`` / ``reference`` strings must run standalone (a fresh
namespace, no flashinfer), and the templates must pick the definition of the call's
layout, state dtype and result rank.
"""

import inspect
import json
import re
from pathlib import Path

import pytest
import torch

from flashinfer.trace.templates.gdp import (
    _gdp_conv_replay_canonical_init,
    _gdp_conv_replay_init,
    _gdp_gated_rmsnorm_flat_init,
    _gdp_gated_rmsnorm_init,
    _gdp_gated_rmsnorm_reference,
    gdp_conv_replay_trace,
    gdp_gated_rmsnorm_trace,
)

FI_TRACE_OUT = Path(__file__).resolve().parents[2] / "trace/fi_trace_out"
GDP_JSONS = sorted(
    p.name
    for pattern in ("gdp_conv_replay_*.json", "gdp_gated_rmsnorm*.json")
    for p in FI_TRACE_OUT.glob(pattern)
)
_VAR_VALUES = {"batch_size": 2, "num_tokens": 3, "pool_size": 4, "conv_lines": 3}


def _exec_in_fresh_namespace(source: str) -> dict:
    namespace: dict = {}
    exec(source, namespace)  # noqa: S102
    return namespace


def _defined_function(source: str, suffix: str) -> str:
    names = re.findall(r"^def (\w+)\(", source, flags=re.M)
    matches = [n for n in names if n.endswith(suffix)]
    assert matches, f"no top-level function ending in {suffix!r}"
    return matches[-1]


def _check_shapes(doc: dict, tensors: dict) -> None:
    """Every tensor input the init built has the definition's rank and Const sizes."""
    consts = {k: v["value"] for k, v in doc["axes"].items() if v["type"] == "const"}
    for name, spec in doc["inputs"].items():
        t = tensors.get(name)
        if not isinstance(t, torch.Tensor) or spec.get("shape") is None:
            continue
        assert t.dim() == len(spec["shape"]), name
        for size, axis in zip(t.shape, spec["shape"], strict=True):
            if axis in consts:
                assert size == consts[axis], (name, axis)


@pytest.mark.cpu_only
def test_gdp_jsons_exist():
    assert len(GDP_JSONS) >= 4, GDP_JSONS


@pytest.mark.cpu_only
@pytest.mark.parametrize("json_name", GDP_JSONS)
def test_gdp_json_init_and_reference_standalone(json_name):
    doc = json.loads((FI_TRACE_OUT / json_name).read_text())
    init_fn = _exec_in_fresh_namespace(doc["init"])[
        _defined_function(doc["init"], "_init")
    ]
    params = inspect.signature(init_fn).parameters
    var_kwargs = {
        axis: value
        for axis, value in _VAR_VALUES.items()
        if doc["axes"].get(axis, {}).get("type") == "var" and axis in params
    }
    inputs = init_fn(**var_kwargs, device="cpu")
    _check_shapes(doc, inputs)
    if doc.get("reference"):
        ref_fn = _exec_in_fresh_namespace(doc["reference"])[
            _defined_function(doc["reference"], "_reference")
        ]
        out = ref_fn(**inputs)
        assert out.dim() == len(doc["outputs"]["output"]["shape"])
        assert torch.isfinite(out.float()).all()


@pytest.mark.cpu_only
@pytest.mark.parametrize("x_flat", [False, True])
@pytest.mark.parametrize("out_flat", [None, False, True])
def test_gated_rmsnorm_mixed_ranks(x_flat, out_flat):
    """The definition, the recorded views and the reference follow the API's result rank: out's, else x's."""
    init = _gdp_gated_rmsnorm_flat_init if x_flat else _gdp_gated_rmsnorm_init
    inputs = init(num_tokens=5, device="cpu")
    if out_flat is not None:
        shape = (5, 512) if out_flat else (5, 8, 64)
        inputs["out"] = torch.empty(shape, dtype=torch.bfloat16)
    result_flat = x_flat if out_flat is None else out_flat
    template = gdp_gated_rmsnorm_trace(**inputs)
    assert template.name_prefix == (
        "gdp_gated_rmsnorm_2d" if result_flat else "gdp_gated_rmsnorm"
    )
    canon = template.canonical_inputs(inputs)
    for name in ("x", "z") + (("out",) if out_flat is not None else ()):
        assert canon[name].dim() == (2 if result_flat else 3), name
        assert canon[name].data_ptr() == inputs[name].data_ptr(), name
    ref = _gdp_gated_rmsnorm_reference(**inputs)
    assert ref.dim() == (2 if result_flat else 3)
    same = _gdp_gated_rmsnorm_reference(**canon)
    assert torch.equal(ref, same)


def _conv_replay_args(state_dtype=torch.float16, batch=2, heads=8, x_extra=0):
    t, pool = 4, 4
    return {
        "x": torch.zeros(batch * t, 704 * heads + x_extra, dtype=torch.bfloat16),
        "gate_params": torch.zeros(2, heads),
        "state": torch.zeros(pool, heads, 64, 128, dtype=state_dtype),
        "state_indices": torch.zeros(batch, dtype=torch.int32),
        "hist_layout": "banked",
    }


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "state_dtype, key",
    [
        (torch.float16, "f16"),
        (torch.bfloat16, "bf16"),
        (torch.float32, "f32"),
        (torch.float8_e4m3fn, "e4m3"),
    ],
)
@pytest.mark.parametrize("layout", ["banked", "canonical"])
def test_conv_replay_dispatch(state_dtype, key, layout):
    args = dict(_conv_replay_args(state_dtype), hist_layout=layout)
    template = gdp_conv_replay_trace(**args)
    assert template.name_prefix == f"gdp_conv_replay_{layout}_{key}"
    assert template.return_outputs == ("output",)
    assert (template.init is not None) == (key == "f16")
    for name, spec in template.outputs.items():
        if name != "output":
            assert name.endswith("_out") and spec.param == name[: -len("_out")]


@pytest.mark.cpu_only
@pytest.mark.parametrize("layout", ["banked", "canonical"])
def test_conv_replay_fp8_scales(layout):
    """The float8_e4m3fn definition records state_scale, u_scale (pools, updated in place) and fp8_scale_fit in the
    API's order; the 16-bit definitions have none of them."""
    template = gdp_conv_replay_trace(
        **dict(_conv_replay_args(torch.float8_e4m3fn), hist_layout=layout)
    )
    names = list(template.inputs)
    assert names[-3:] == ["state_scale", "u_scale", "fp8_scale_fit"]
    hist = template.inputs["g_hist"].dim_names
    assert template.inputs["u_scale"].dim_names == hist + ["num_householder"]
    assert template.inputs["state_scale"].dim_names == [
        "pool_size",
        "num_heads",
        "head_v_dim",
    ]
    assert {"state_scale_out", "u_scale_out"} <= set(template.outputs)
    for key in (torch.float16, torch.bfloat16, torch.float32):
        other = gdp_conv_replay_trace(
            **dict(_conv_replay_args(key), hist_layout=layout)
        )
        assert not {"state_scale", "u_scale", "fp8_scale_fit"} & set(other.inputs)


@pytest.mark.cpu_only
@pytest.mark.parametrize("layout", ["banked", "canonical"])
def test_conv_replay_fp8_fi_trace(layout):
    """fi_trace of a float8_e4m3fn call's arguments: the E4M3 pools and FP32 scales with their dtypes, every Const
    axis resolved."""
    heads, batch, t, pool, slots = 8, 2, 4, 4, 12
    hist = (pool, heads, 2, slots) if layout == "banked" else (pool, heads, 2 * slots)
    e4m3 = torch.float8_e4m3fn
    kwargs = dict(
        _conv_replay_args(e4m3, batch=batch, heads=heads),
        ab=torch.zeros(batch * t, 4 * heads, dtype=torch.bfloat16),
        conv_weight=torch.zeros(704 * heads, 4, dtype=torch.bfloat16),
        conv_state=torch.zeros(batch, 8, 704 * heads, dtype=torch.bfloat16),
        conv_state_indices=torch.zeros(batch, dtype=torch.int32),
        k_hist=torch.zeros(*hist, 3, 128, dtype=e4m3),
        u_hist=torch.zeros(*hist, 3, 64, dtype=e4m3),
        g_hist=torch.zeros(*hist),
        ring_start=torch.zeros(batch, dtype=torch.int32),
        hist_len=torch.zeros(batch, dtype=torch.int32),
        valid_len=torch.ones(batch, dtype=torch.int32),
        scale=128**-0.5,
        hist_layout=layout,
        state_scale=torch.ones(pool, heads, 64),
        u_scale=torch.ones(*hist, 3),
        fp8_scale_fit="norm",
    )
    if layout == "banked":
        kwargs["hist_bank"] = torch.zeros(batch, dtype=torch.int32)
    template = gdp_conv_replay_trace(**kwargs)
    defn = template.build_fi_trace_fn(
        "flashinfer.gdp_conv_replay_decode.gdp_conv_replay"
    )(**kwargs)
    assert defn["name"].startswith(f"gdp_conv_replay_{layout}_e4m3_")
    dtypes = {k: v.get("dtype") for k, v in defn["inputs"].items()}
    for name in ("state", "k_hist", "u_hist"):
        assert dtypes[name] == "float8_e4m3fn", name
    assert dtypes["state_scale"] == dtypes["u_scale"] == "float32"
    assert defn["outputs"]["state_scale_out"]["dtype"] == "float32"
    assert all("value" in a for a in defn["axes"].values() if a["type"] == "const"), (
        defn["axes"]
    )


@pytest.mark.cpu_only
def test_conv_replay_dispatch_rejects():
    assert gdp_conv_replay_trace(**_conv_replay_args(batch=0)) is None
    assert gdp_conv_replay_trace(**_conv_replay_args(torch.float64)) is None
    assert (
        gdp_conv_replay_trace(**dict(_conv_replay_args(), hist_layout="other")) is None
    )


@pytest.mark.cpu_only
def test_conv_replay_conv_dim_from_heads():
    """conv_dim comes from H, not x's width (x may be the whole in_proj row)."""
    args = _conv_replay_args(x_extra=96)
    template = gdp_conv_replay_trace(**args)
    assert template.axes["conv_dim"].extract(args) == 704 * 8


@pytest.mark.cpu_only
def test_conv_replay_canonical_inputs_gated_norm_eps():
    template = gdp_conv_replay_trace(**_conv_replay_args())
    weight = torch.ones(512, dtype=torch.bfloat16)
    z = torch.zeros(8, 512, dtype=torch.bfloat16)
    with_norm = template.canonical_inputs(dict(gated_norm=(weight, z, 1e-5)))
    assert with_norm["gated_norm_eps"] == 1e-5
    assert template.canonical_inputs({}).get("gated_norm_eps") is None


@pytest.mark.cpu_only
@pytest.mark.parametrize("layout", ["banked", "canonical"])
@pytest.mark.parametrize("x_width", [0, 5632, 5633, 5639, 5640])
def test_conv_replay_init_aligns_rows(layout, x_width):
    """The init's in_proj rows give the op 16-B aligned x rows and ab for any x_width."""
    init = (
        _gdp_conv_replay_init if layout == "banked" else _gdp_conv_replay_canonical_init
    )
    inputs = init(batch_size=2, x_width=x_width, hist_layout=layout, device="cpu")
    x, ab = inputs["x"], inputs["ab"]
    heads = 8
    assert x.shape == (8, max(x_width, 704 * heads))
    assert ab.shape == (8, 4 * heads)
    assert ab.stride() == x.stride()
    assert (x.stride(0) * x.element_size()) % 16 == 0
    assert (ab.data_ptr() - x.data_ptr()) % 16 == 0
    assert ab.data_ptr() - x.data_ptr() >= x.shape[1] * x.element_size()
    assert ab.data_ptr() + ab.shape[1] * 2 <= x.data_ptr() + x.stride(0) * 2
