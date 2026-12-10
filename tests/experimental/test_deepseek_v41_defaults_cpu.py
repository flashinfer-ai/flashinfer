# Copyright (c) 2026 by FlashInfer team.
# Licensed under the Apache License, Version 2.0.
"""Cache, benchmark and example contracts without accelerator imports.

Run with --confcutdir=tests/experimental to exclude root CUDA collection probes.
AST extraction executes validation/parser/fixture/gate helpers with stdlib mocks
and checks common-unit arithmetic with a small stdlib-only numerical tensor.
These host contracts are not GPU/JIT or full decode numerical qualification.
"""

import argparse
import ast
import builtins
import hashlib
import math
from pathlib import Path
import struct
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call

import pytest


_ROOT = Path(__file__).resolve().parents[2]
_BENCHMARK = _ROOT / "benchmarks/bench_deepseek_v41_decode.py"
_EXAMPLE = _ROOT / "examples/deepseek_v41/decode.py"
_GPU_TEST = Path(__file__).with_name("test_deepseek_v41_decode.py")
_CACHE_FORMATS = (
    ("main_kv_fp4", 288, "uint8"),
    ("swa_mxfp8", 528, "uint8"),
    ("swa_fp8", 512, "float8_e4m3fn"),
)


@pytest.fixture(autouse=True)
def no_accelerator_imports(monkeypatch):
    original_import = builtins.__import__
    attempts = []

    def guarded_import(name, *args, **kwargs):
        if name.split(".")[0] in {
            "torch",
            "cuda",
            "cutlass",
            "flashinfer",
            "triton",
            "nvidia",
        }:
            attempts.append(name)
            raise AssertionError(f"accelerator import attempted: {name}")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    yield
    assert not attempts


def definition(path, name):
    return next(
        node
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )


def extract(path, name, **bindings):
    namespace = {"__doc__": ast.get_docstring(ast.parse(path.read_text())), **bindings}
    function = definition(path, name)
    function.decorator_list = []
    exec(
        compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"),
        namespace,
    )
    return namespace[name]


def float32(value):
    return struct.unpack("f", struct.pack("f", value))[0]


def e4m3_value(code):
    exponent, mantissa = (code >> 3) & 15, code & 7
    assert (code & 127) != 127
    magnitude = (
        mantissa * 2**-9 if exponent == 0 else (8 + mantissa) * 2 ** (exponent - 10)
    )
    return math.copysign(magnitude, -1 if code & 128 else 1)


def e4m3_rn_satfinite(value):
    # Independent finite code enumeration; the code's low bit implements RTNE.
    code = min(
        range(127),
        key=lambda code: (abs(e4m3_value(code) - abs(value)), code & 1),
    )
    return math.copysign(e4m3_value(code), value)


class CommonUnitTensor:
    """Only independent FP32/clamp/E4M3/FP64 staging; no reductions or divides.

    Samples have shape [B,K,1]. A larger value in another row or request must
    never change a sample's represented cache units.
    """

    def __init__(self, rows, dtype="float64", staged=None):
        self.rows = tuple(tuple(row) for row in rows)
        assert self.rows and all(len(row) == len(self.rows[0]) for row in self.rows)
        self.shape = (len(self.rows), len(self.rows[0]), 1)
        self.dtype = dtype
        self.staged = [] if staged is None else staged

    def map(self, operation, dtype=None):
        return CommonUnitTensor(
            [[operation(value) for value in row] for row in self.rows],
            dtype or self.dtype,
            self.staged,
        )

    def float(self):
        return self.map(float32, "float32")

    def double(self):
        return self.map(float, "float64")

    def clamp(self, low, high):
        assert (low, high) == (-448, 448)
        return self.map(lambda value: min(max(value, low), high))

    def to(self, dtype):
        assert dtype == "float8_e4m3fn" and self.dtype == "float32"
        self.staged.append((self.dtype, self.rows))
        return self.map(e4m3_rn_satfinite, dtype)


def numeric_common_unit_main(rows):
    decoded = CommonUnitTensor(rows)
    stage = extract(
        _BENCHMARK,
        "common_unit_main",
        torch=SimpleNamespace(float8_e4m3fn="float8_e4m3fn"),
    )
    represented = stage(decoded)
    assert len(decoded.staged) == 1
    return represented, decoded.staged[0]


@pytest.mark.parametrize("backend", [None, "cute-dsl", "prims-ts"])
def test_benchmark_parser_defaults_and_explicit_backend(backend):
    parser = extract(_BENCHMARK, "build_parser", argparse=argparse, Path=Path)()
    argv = ["--output", "results.json"]
    if backend:
        argv += ["--backends", backend]
    opts = parser.parse_args(argv)
    assert opts.backends == [backend or "cute-dsl"]
    assert opts.output == Path("results.json")
    assert opts.context == 32768 and opts.seed == 7003
    assert opts.batches == "1,4,16,32,64,128,256" and not opts.flashmla
    assert not hasattr(opts, "prims_ts_mode")


def test_benchmark_parser_multiple_arms_and_required_output():
    parser = extract(_BENCHMARK, "build_parser", argparse=argparse, Path=Path)()
    opts = parser.parse_args(
        ["--output", "results.json", "--backends", "cute-dsl", "prims-ts", "--flashmla"]
    )
    assert opts.backends == ["cute-dsl", "prims-ts"] and opts.flashmla
    with pytest.raises(SystemExit) as error:
        parser.parse_args([])
    assert error.value.code == 2


@pytest.mark.parametrize("path", [_BENCHMARK, _EXAMPLE])
@pytest.mark.parametrize("backend", [None, "cute-dsl", "prims-ts"])
def test_removed_prims_ts_mode_flag_is_rejected(path, backend):
    parser = extract(path, "build_parser", argparse=argparse, Path=Path)()
    argv = ["--output", "results.json"] if path == _BENCHMARK else []
    if backend:
        argv += ["--backends" if path == _BENCHMARK else "--backend", backend]
    for removed_args in (
        ["--prims-ts-mode", "fp8"],
        ["--prims-ts-mode", "mxfp8"],
        ["--prims-ts-mode=fp8"],
    ):
        with pytest.raises(SystemExit) as error:
            parser.parse_args(argv + removed_args)
        assert error.value.code == 2


def test_prims_ts_decode_enable_pdl_reaches_the_attention_kernel():
    """``enable_pdl`` is keyword-only, defaults to device support (``None``), is
    resolved before compilation and decides the attention kernel's PDL."""
    native = _ROOT / "flashinfer/experimental/deepseek_v41/prims_ts/__init__.py"
    for name in ("decode_mixed", "decode_window"):
        args = definition(native, name).args
        assert [a.arg for a in args.kwonlyargs] == ["enable_pdl"], name
        assert ast.literal_eval(args.kw_defaults[0]) is None, name
    compiles = [
        node
        for node in ast.walk(definition(native, "decode_mixed"))
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "compile"
    ]
    assert [
        ast.unparse(keyword.value)
        for node in compiles
        for keyword in node.keywords
        if keyword.arg == "enable_pdl"
    ] == ["enable_pdl"]
    builder = definition(
        _ROOT / "flashinfer/experimental/deepseek_v41/prims_ts/kernel.py",
        "make_fp8_attention",
    )
    assigned = {
        ast.unparse(target): ast.unparse(node.value)
        for node in ast.walk(builder)
        if isinstance(node, ast.Assign)
        for target in node.targets
    }
    assert assigned["attention.enable_pdl"] == "enable_pdl"
    assert "attention.use_pdl" not in assigned
    # The default cute-dsl backend has no such parameter and rejects it.
    dispatcher = ast.parse((_ROOT / "flashinfer/deepseek_v41.py").read_text())
    (keywords,) = [
        node.value
        for node in dispatcher.body
        if isinstance(node, ast.Assign)
        and ast.unparse(node.targets[0]) == "_PRIMS_TS_ONLY_KEYWORDS"
    ]
    assert "enable_pdl" in ast.literal_eval(keywords.args[0])


@pytest.mark.parametrize("backend", [None, "cute-dsl", "prims-ts"])
def test_example_parser_defaults_and_explicit_backend(backend):
    parser = extract(_EXAMPLE, "build_parser", argparse=argparse)()
    opts = parser.parse_args(["--backend", backend] if backend else [])
    assert opts.backend == (backend or "cute-dsl")
    assert not hasattr(opts, "prims_ts_mode")


@pytest.mark.parametrize("backend", ["cute-dsl", "prims-ts"])
@pytest.mark.parametrize(
    "capability,available,backends",
    [
        ((10, 0), True, ("cute-dsl", "prims-ts")),
        ((10, 3), True, ("prims-ts",)),
        ((10, 7), True, ("prims-ts",)),
        ((9, 0), True, ()),
        ((10, 1), True, ()),
        ((11, 0), True, ()),
        ((12, 0), True, ()),
        (None, False, ()),
    ],
)
def test_example_architecture_gate_routes_by_backend(
    backend, capability, available, backends
):
    cuda = SimpleNamespace(
        is_available=Mock(return_value=available),
        get_device_capability=Mock(return_value=capability),
    )
    parser = SimpleNamespace(
        parse_args=Mock(return_value=SimpleNamespace(backend=backend))
    )
    native, legacy = Mock(), Mock()
    main = extract(
        _EXAMPLE,
        "main",
        build_parser=Mock(return_value=parser),
        torch=SimpleNamespace(cuda=cuda),
        fp8_case=native,
        legacy_case=legacy,
    )
    if backend in backends:
        main()
        selected, other = (
            (native, legacy) if backend == "prims-ts" else (legacy, native)
        )
        selected.assert_called_once_with()
        other.assert_not_called()
    else:
        with pytest.raises(RuntimeError, match=f"DS4.1 {backend} decode requires"):
            main()
        native.assert_not_called()
        legacy.assert_not_called()
    parser.parse_args.assert_called_once_with()
    cuda.is_available.assert_called_once_with()
    if available:
        cuda.get_device_capability.assert_called_once_with()
    else:
        cuda.get_device_capability.assert_not_called()


@pytest.mark.parametrize("format,width,dtype", _CACHE_FORMATS)
@pytest.mark.parametrize(
    "device_type,capability,accepted",
    [
        ("cuda", (10, 0), True),
        ("cuda", (10, 3), True),
        ("cuda", (10, 7), True),
        ("cuda", (9, 0), False),
        ("cuda", (10, 1), False),
        ("cuda", (11, 0), False),
        ("cuda", (12, 0), False),
        ("cpu", None, False),
    ],
)
def test_cache_writer_common_architecture_gate(
    format, width, dtype, device_type, capability, accepted
):
    """Empty caller-owned pools exercise the gate without launching kernels."""
    torch = SimpleNamespace(
        bfloat16="bfloat16",
        float32="float32",
        float8_e4m3fn="float8_e4m3fn",
        uint8="uint8",
        empty=Mock(),
        cuda=SimpleNamespace(get_device_capability=Mock(return_value=capability)),
    )
    device = SimpleNamespace(type=device_type)
    x = SimpleNamespace(
        ndim=2,
        shape=(0, 512),
        dtype=torch.bfloat16,
        device=device,
        requires_grad=False,
        is_contiguous=Mock(return_value=True),
    )
    out = SimpleNamespace(
        ndim=4,
        shape=(1, 64, 1, width),
        dtype=dtype,
        device=device,
        requires_grad=False,
        is_contiguous=Mock(return_value=True),
    )
    quantize = extract(
        _ROOT / "flashinfer/experimental/deepseek_v41/cache.py",
        "quantize_cache",
        torch=torch,
    )
    if accepted:
        assert quantize(x, format=format, out=out) is out
    else:
        with pytest.raises(ValueError, match="SM100, SM103 or SM107"):
            quantize(x, format=format, out=out)
    if device_type == "cuda":
        torch.cuda.get_device_capability.assert_called_once_with(device)
    else:
        torch.cuda.get_device_capability.assert_not_called()
    torch.empty.assert_not_called()


@pytest.mark.parametrize("kv_layout", ["HND", "NHD"])
@pytest.mark.parametrize("format,width,dtype", _CACHE_FORMATS)
@pytest.mark.parametrize("invalid", ["rank", "shape", "dtype", "device", "strides"])
def test_cache_invalid_output_names_format(kv_layout, format, width, dtype, invalid):
    torch = SimpleNamespace(
        bfloat16="bfloat16",
        float32="float32",
        float8_e4m3fn="float8_e4m3fn",
        uint8="uint8",
        cuda=SimpleNamespace(get_device_capability=Mock(return_value=(10, 0))),
    )
    device = SimpleNamespace(type="cuda")
    x = SimpleNamespace(
        ndim=2,
        shape=(64, 512),
        dtype=torch.bfloat16,
        device=device,
        requires_grad=False,
        is_contiguous=Mock(return_value=True),
    )
    tail = (1, 64, width) if kv_layout == "HND" else (64, 1, width)
    out = SimpleNamespace(
        ndim=4,
        shape=(1, *tail),
        dtype=dtype,
        device=device,
        is_contiguous=Mock(return_value=True),
    )
    if invalid == "rank":
        out.ndim, out.shape = 3, out.shape[1:]
    elif invalid == "shape":
        out.shape = (*out.shape[:-1], width + 16)
    elif invalid == "dtype":
        out.dtype = torch.float32
    elif invalid == "device":
        out.device = SimpleNamespace(type="cpu")
    else:
        out.is_contiguous.return_value = False
    quantize = extract(
        _ROOT / "flashinfer/experimental/deepseek_v41/cache.py",
        "quantize_cache",
        torch=torch,
    )
    with pytest.raises(ValueError, match=f"{format} output") as error:
        quantize(x, format=format, out=out, kv_layout=kv_layout)
    assert str(error.value) == (
        f"{format} output must be a contiguous {dtype} {kv_layout} decode cache "
        "on the input device"
    )
    torch.cuda.get_device_capability.assert_called_once_with(device)


def test_benchmark_native_fixture_source_and_packed_global_pool():
    torch = MagicMock(name="torch_stub")
    q_source, w_source, values, sink = (
        MagicMock(name=name) for name in ("q_source", "w_source", "values", "sink")
    )
    main, ci = MagicMock(name="shared_main"), MagicMock(name="shared_ci")
    torch.randn.side_effect = [q_source, w_source, values, sink]
    torch.empty.side_effect = [main, ci]
    caches = {format: object() for format in ("main_kv_fp4", "swa_fp8")}
    quantize = Mock(
        side_effect=lambda source, *, format, kv_layout: caches[format]
        if kv_layout == "NHD"
        else None
    )
    fixture = extract(
        _BENCHMARK,
        "fixture",
        torch=torch,
        deepseek_v41_quantize_cache=quantize,
    )
    arms = fixture(1, 512, 7003, ["prims-ts"])
    assert set(arms) == {"prims-ts"}
    torch.manual_seed.assert_called_once_with(7004)
    assert torch.randn.call_args_list == [
        call(1, 1, 64, 512, device="cuda", dtype=torch.bfloat16),
        call(128, 512, device="cuda", dtype=torch.bfloat16),
        call(512, 512, device="cuda", dtype=torch.bfloat16),
        call(64, device="cuda"),
    ]
    quantize.assert_any_call(values, format="main_kv_fp4", kv_layout="NHD")
    assert torch.empty.call_count == 2
    global_calls = [
        c for c in quantize.call_args_list if c.kwargs["format"] == "main_kv_fp4"
    ]
    assert len(global_calls) == 1
    assert arms["prims-ts"][2] is main and arms["prims-ts"][4] is ci
    q_source.to.assert_called_once_with(torch.float8_e4m3fn)
    assert arms["prims-ts"][0] is q_source.to.return_value
    assert arms["prims-ts"][1] is caches["swa_fp8"]
    quantize.assert_any_call(w_source, format="swa_fp8", kv_layout="NHD")
    formats = [c.kwargs["format"] for c in quantize.call_args_list]
    assert set(formats) == {"main_kv_fp4", "swa_fp8"}
    assert len(formats) == len(set(formats))


def test_native_oracle_attention_and_bound_match_independent_gpu_reference():
    def core(function):
        start = next(
            i
            for i, node in enumerate(function.body)
            if isinstance(node, ast.Assign)
            and ast.unparse(node.targets[0]) == "(kv, valid)"
        )
        return [ast.dump(node) for node in function.body[start:]]

    assert core(definition(_BENCHMARK, "fp8_oracle")) == core(
        definition(_GPU_TEST, "fp8_oracle")
    )
    assert [ast.dump(node) for node in definition(_BENCHMARK, "check_fp8").body] == [
        ast.dump(node) for node in definition(_GPU_TEST, "check_fp8").body
    ]


def test_native_oracle_uses_stored_values_and_only_selected_global_rows():
    oracle = definition(_BENCHMARK, "fp8_oracle")
    assignments = [node for node in ast.walk(oracle) if isinstance(node, ast.Assign)]
    gathered = [
        ast.unparse(node.value)
        for node in assignments
        if ast.unparse(node.targets[0]) == "gathered"
    ]
    assert gathered == [
        "pool.double().reshape(-1, 512)[safe]",
        "selected_main_fp8(pool, safe, valid)",
    ]
    valid = next(
        node for node in assignments if ast.unparse(node.targets[0]) == "valid"
    )
    assert ast.unparse(valid.value) == (
        "(index >= 0) & (index < pool.shape[0] * 64) & (index != 2147483647)"
    )


def test_native_main_conversion_precedes_shared_qk_and_v_inputs():
    oracle = definition(_BENCHMARK, "fp8_oracle")
    loop = next(node for node in oracle.body if isinstance(node, ast.For))
    branch = next(
        node
        for node in loop.body
        if isinstance(node, ast.If) and ast.unparse(node.test) == "not fp4"
    )
    assert [ast.unparse(node) for node in branch.orelse] == [
        "gathered = selected_main_fp8(pool, safe, valid)",
    ]
    assert ast.unparse(loop.body[-2]) == (
        "values.append(torch.where(valid[..., None], gathered, 0))"
    )
    # Duplicate and all-zero valid rows keep their attention multiplicity.
    assert ast.unparse(loop.body[-1]) == "masks.append(valid)"
    assert not any(
        isinstance(node, ast.Attribute) and node.attr == "bfloat16"
        for function in (
            oracle,
            definition(_BENCHMARK, "selected_main_fp8"),
            definition(_BENCHMARK, "common_unit_main"),
        )
        for node in ast.walk(function)
    )


def test_selected_main_masks_packed_payload_and_scales_before_decode():
    pool, safe, valid, payload, raw_scale, masked_payload, masked_scale, data = (
        MagicMock(name=name)
        for name in (
            "pool",
            "safe",
            "valid",
            "payload",
            "raw_scale",
            "masked_payload",
            "masked_scale",
            "data",
        )
    )
    pool.shape = (4, 64, 1, 288)
    pages = pool.view.return_value
    pages.__getitem__.side_effect = [payload, raw_scale]
    torch = MagicMock(name="torch_stub")
    torch.where.side_effect = [masked_payload, masked_scale]
    torch.tensor.return_value.__getitem__.return_value = data
    represented = object()
    normalize = Mock(return_value=represented)
    gather = extract(
        _BENCHMARK, "selected_main_fp8", torch=torch, common_unit_main=normalize
    )
    assert gather(pool, safe, valid) is represented
    assert torch.where.call_args_list == [
        call(valid[..., None], payload, 0),
        call(valid[..., None], raw_scale, 0),
    ]
    # Invalid safe-row poison is zeroed as bytes, before any floating decode.
    payload.__rshift__.assert_not_called()
    raw_scale.contiguous.assert_not_called()
    masked_payload.__rshift__.assert_called_once()
    masked_scale.contiguous.return_value.view.assert_called_once_with(
        torch.float8_e4m3fn
    )
    scale = masked_scale.contiguous.return_value.view.return_value.float.return_value
    normalize.assert_called_once_with(data * scale)
    pool.double.assert_not_called()
    pool.view.assert_called_once_with(4, -1)
    assert pages.__getitem__.call_count == 2
    lut = torch.tensor.call_args.args[0]
    assert lut == [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6]
    assert math.copysign(1, lut[8]) == -1
    assert torch.tensor.call_args.kwargs["dtype"] is torch.float32
    assignments = {
        ast.unparse(node.targets[0]): ast.unparse(node.value)
        for node in definition(_BENCHMARK, "selected_main_fp8").body
        if isinstance(node, ast.Assign)
    }
    assert assignments["(page, row)"] == "(safe // 64, safe % 64)"
    gathers = [
        ast.unparse(node.value)
        for node in definition(_BENCHMARK, "selected_main_fp8").body
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Subscript)
        and ast.unparse(node.value.value) == "pages"
    ]
    assert gathers == [
        "pages[page[..., None], row[..., None] * 256 + column // 2]",
        "pages[page[..., None], 64 * 256 + row[..., None] * 32 + column // 16]",
    ]


def test_common_unit_main_uses_decoded_payload_not_group_maximum():
    payloads = (0, 1, 1)
    scales = tuple(e4m3_value(code) for code in (0x7E, 0x40, 0xC0))
    decoded = [payload * scale for payload, scale in zip(payloads, scales, strict=True)]
    assert decoded == [0.0, 2.0, -2.0]
    represented, staged = numeric_common_unit_main([decoded])
    assert represented.dtype == "float64" and represented.rows == ((0.0, 2.0, -2.0),)
    assert staged == ("float32", ((0.0, 2.0, -2.0),))


def test_common_unit_main_materializes_fp32_then_direct_rounding_and_saturation():
    function = definition(_BENCHMARK, "common_unit_main")
    result = next(node.value for node in function.body if isinstance(node, ast.Return))
    assert (
        ast.unparse(result)
        == "decoded.float().clamp(-448, 448).to(torch.float8_e4m3fn).double()"
    )
    represented, staged = numeric_common_unit_main([[2688.0, 1.0, -1.0, 3.375]])
    assert represented.rows == ((448.0, 1.0, -1.0, 3.5),)
    assert staged == ("float32", ((448.0, 1.0, -1.0, 3.375),))
    assert not any(
        isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div)
        for node in ast.walk(function)
    )


@pytest.mark.parametrize(
    "value,expected", [(1.0, 1.0), (2**-10, 0.0), (3 * 2**-10, 2**-8), (224.0, 224.0)]
)
def test_common_unit_main_preserves_tiny_values_without_renormalization(
    value, expected
):
    represented, staged = numeric_common_unit_main([[value, -value]])
    assert represented.rows == ((expected, -expected),)
    assert math.copysign(1, represented.rows[0][1]) == -1
    assert staged == ("float32", ((float32(value), float32(-value)),))


@pytest.mark.parametrize("rows", [[[]], [[0.0, -0.0]]])
def test_common_unit_main_keeps_empty_or_zero_rows_without_scale_state(rows):
    represented, staged = numeric_common_unit_main(rows)
    assert represented.rows == tuple(tuple(row) for row in rows)
    assert represented.shape == (1, len(rows[0]), 1) and staged[0] == "float32"
    if rows[0]:
        assert math.copysign(1, represented.rows[0][1]) == -1


def test_common_unit_main_keeps_duplicates_zero_rows_and_request_independence():
    represented, _ = numeric_common_unit_main(
        [[0.0, -0.0], [7.0, 7.0], [3.375, 9.0], [2688.0, -2688.0]]
    )
    assert represented.rows == ((0.0, -0.0), (7.0, 7.0), (3.5, 9.0), (448.0, -448.0))
    changed, _ = numeric_common_unit_main(
        [[0.0, -0.0], [7.0, 7.0], [3.375, 9.0], [0.0, 0.0]]
    )
    assert changed.rows[:3] == represented.rows[:3] and represented.shape == (4, 2, 1)


@pytest.mark.parametrize(
    "value,expected",
    [(1.0625, 1.0), (1.1875, 1.25), (-1.0625, -1.0), (2**-10, 0.0), (2688, 448)],
)
def test_stdlib_e4m3_rn_satfinite_ties_subnormal_and_saturation(value, expected):
    assert e4m3_rn_satfinite(value) == expected


@pytest.mark.parametrize(
    "failure",
    [
        None,
        "out_dtype",
        "lse_dtype",
        "finite",
        "bound",
        "mask",
        "lse",
        "empty_out",
        "empty_bound",
    ],
)
def test_native_gate_rejects_each_contract_violation(failure):
    out, lse, expected, expected_lse, bound = (
        MagicMock(name=name)
        for name in ("out", "lse", "expected", "expected_lse", "bound")
    )
    torch = SimpleNamespace(
        bfloat16="bf16",
        float32="fp32",
        isfinite=Mock(return_value=SimpleNamespace(all=lambda: failure != "finite")),
        isneginf=Mock(return_value=MagicMock(name="empty")),
        equal=Mock(
            side_effect=[
                failure != "mask",
                failure != "empty_out",
                failure != "empty_bound",
            ]
        ),
        zeros_like=Mock(),
        testing=SimpleNamespace(assert_close=Mock()),
    )
    out.dtype = "wrong" if failure == "out_dtype" else "bf16"
    lse.dtype = "wrong" if failure == "lse_dtype" else "fp32"
    error = (out[:, 0].double() - expected).abs()
    error.__le__.return_value = SimpleNamespace(all=lambda: failure != "bound")
    if failure == "lse":
        torch.testing.assert_close.side_effect = AssertionError("LSE mismatch")
    check = extract(_BENCHMARK, "check_fp8", torch=torch)
    if failure:
        with pytest.raises(AssertionError):
            check(out, lse, (expected, expected_lse, bound))
    else:
        check(out, lse, (expected, expected_lse, bound))
        assert torch.testing.assert_close.call_args.kwargs == {"rtol": 0, "atol": 1e-5}
        assert torch.equal.call_count == 3


def test_native_arm_selects_independent_oracle_and_gate():
    args = tuple(object() for _ in range(6))
    out, lse, expected, expected_lse, bound = (
        MagicMock(name=value)
        for value in ("out", "lse", "expected", "expected_lse", "bound")
    )
    native_reference = (expected, expected_lse, bound)
    native_oracle, legacy_oracle = Mock(return_value=native_reference), Mock()
    native_gate, legacy_gate = Mock(), Mock()
    check = extract(
        _BENCHMARK,
        "check_arm",
        torch=MagicMock(name="torch_stub"),
        fp8_oracle=native_oracle,
        legacy_reference=legacy_oracle,
        check_fp8=native_gate,
        check_legacy=legacy_gate,
    )
    stats = check(
        "prims-ts", args, Mock(return_value=(out, lse)), 1, Path("unused.json")
    )
    native_oracle.assert_called_once_with(*args)
    native_gate.assert_called_once_with(out, lse, native_reference)
    legacy_oracle.assert_not_called()
    legacy_gate.assert_not_called()
    assert "max_bound_fraction" in stats


def test_benchmark_times_canonical_public_replay_with_caller_storage():
    backend = "prims-ts"
    q, swa, main, wi, ci, sink = (
        MagicMock(name=name) for name in ("q", "swa", "main", "wi", "ci", "sink")
    )
    q.shape = (2, 1, 64, 512)
    ci.shape = (2, 1, 192)
    indices, topk, seq, workspace, out, lse = (
        MagicMock(name=name)
        for name in ("indices", "topk", "seq", "workspace", "out", "lse")
    )
    workspace.numel.return_value = 4096
    torch = MagicMock(name="torch_stub")
    torch.cat.return_value = indices
    torch.full.side_effect = [topk, seq]
    torch.empty.side_effect = [workspace, out]
    decode = Mock(return_value=out)
    size = Mock(return_value=4096)
    views = Mock(return_value=SimpleNamespace(lse=lse))
    partition = Mock(return_value=(3, 1))
    function = definition(_BENCHMARK, "prepare_decode")
    function.body = [
        node for node in function.body if not isinstance(node, ast.ImportFrom)
    ]
    namespace = {
        "torch": torch,
        "deepseek_v41_decode": decode,
        "deepseek_v41_decode_workspace_size": size,
        "workspace_views": views,
        "partition": partition,
    }
    exec(
        compile(ast.Module(body=[function], type_ignores=[]), str(_BENCHMARK), "exec"),
        namespace,
    )
    fn, info = namespace["prepare_decode"]((q, swa, main, wi, ci, sink), backend)
    assert not decode.called
    torch.cat.assert_called_once_with((wi[:, 0], ci[:, 0]), dim=1)
    assert torch.full.call_args_list == [
        call((2,), 320, device=q.device, dtype=torch.int32),
        call((2,), 128, device=q.device, dtype=torch.int32),
    ]
    assert torch.empty.call_args_list == [
        call(4096, device=q.device, dtype=torch.uint8),
        call(q.shape, device=q.device, dtype=torch.bfloat16),
    ]
    size.assert_called_once_with(2, 192, backend=backend)
    views.assert_called_once_with(workspace, 2, 192, backend=backend)
    partition.assert_called_once_with(2, 192, q.device.index)
    assert info == {"workspace_bytes": 4096, "split": 3, "head_dim_ctas": 1}
    for _ in range(2):
        result, private_lse = fn()
        assert result is out and private_lse is lse
    assert (
        decode.call_args_list
        == [
            call(
                q,
                swa,
                workspace,
                indices,
                main,
                topk,
                seq,
                out,
                bmm1_scale=512**-0.5,
                bmm2_scale=1.0,
                sinks=sink,
                kv_layout="NHD",
                backend=backend,
            )
        ]
        * 2
    )
    assert (
        torch.empty.call_count == torch.full.call_count == 2
        and torch.cat.call_count == 1
    )
    main_function = definition(_BENCHMARK, "main")
    prepared = next(
        node.value
        for node in ast.walk(main_function)
        if isinstance(node, ast.Assign)
        and ast.unparse(node.targets[0]) == "(fns[backend], buffers[backend])"
    )
    assert ast.unparse(prepared) == "prepare_decode(arm_args[backend], backend)"
    graphs = next(
        node.value
        for node in ast.walk(main_function)
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "graphs"
    )
    # Compare structure: Python 3.10's unparse parenthesizes the tuple target.
    assert ast.dump(graphs) == ast.dump(
        ast.parse("{name: graph(fn) for name, fn in fns.items()}", mode="eval").body
    )
    report = next(
        node.value
        for node in main_function.body
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "report"
    )
    metadata = {
        ast.literal_eval(key): ast.literal_eval(value)
        for key, value in zip(report.keys, report.values, strict=True)
        if ast.literal_eval(key) in {"scope", "comparison"}
    }
    assert "native inline live-metadata masking" in metadata["scope"]
    assert "selected-tile staging and joint finalization" in metadata["scope"]
    assert (
        "common-unit E4M3" in metadata["comparison"]
        and "without amax or division" in metadata["comparison"]
    )


def test_native_arm_json_labels_representation_shape_and_accuracy():
    q = SimpleNamespace(dtype="torch.float8_e4m3fn")
    swa = SimpleNamespace(shape=(2, 64, 1, 512))
    main = SimpleNamespace(shape=(8, 64, 1, 288))
    metadata = extract(_BENCHMARK, "arm_metadata")(
        "prims-ts", (q, swa, main, None, None, None)
    )
    assert "prims_ts_mode" not in metadata
    assert metadata["q_dtype"] == q.dtype
    assert metadata["swa_encoding"] == "swa_fp8"
    assert metadata["global_encoding"] == "main_kv_fp4"
    assert metadata["cache_shape"] == {
        "swa": [2, 64, 1, 512],
        "global_fp4": [8, 64, 1, 288],
    }
    assert metadata["kv_layout"] == "NHD"
    assert metadata["bmm1_scale"] == 512**-0.5 and metadata["bmm2_scale"] == 1.0
    assert "E4M3 Q/K/V/P" in metadata["arithmetic"]
    assert metadata["global_precision"] == "shared_pertensor_e4m3"
    assert metadata["compile_marker"] == (
        "dsv41_shared_pertensor_joint_e4m3_swa512_fp4_inline_metadata_v2"
    )
    contract = metadata["accuracy_contract"]
    assert "independent FP64" in contract["reference"]
    assert "componentwise" in contract["output"]
    assert contract["lse"] == "sink-exclusive; rtol=0, atol=1e-5"
    assert "exact zero" in contract["empty"]
    assert "rel_l2_lt" not in contract


def test_native_source_hashes_without_importing_modules():
    bindings = {
        node.targets[0].id: ast.literal_eval(node.value)
        for node in ast.parse(_BENCHMARK.read_text()).body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id.startswith("PRIMS_TS_")
    }
    assert set(bindings) == {"PRIMS_TS_SOURCES"}
    sources = bindings["PRIMS_TS_SOURCES"]
    assert {
        "experimental/deepseek_v41/prims_ts/sparse_views.py",
        "experimental/deepseek_v41/prims_ts/workspace.py",
        "experimental/deepseek_v41/prims_ts/__init__.py",
        "experimental/deepseek_v41/prims_ts/kernel.py",
        "experimental/deepseek_v41/prims_ts/resources.py",
        "cute_dsl/fp4_common.py",
        "attention/prims_ts/variants/mla_decode/kernel/device/ops.py",
        "attention/prims_ts/variants/mla_decode/kernel/device/sparse_indices.py",
        "attention/prims_ts/device/task.py",
    }.issubset(sources)
    assert not {
        "experimental/deepseek_v41/prims_ts/_metadata.py",
        "attention/prims_ts/variants/mla_decode/kernel/sparse_views.py",
    }.intersection(sources)
    assert not any("mxfp8" in source for source in sources)
    main = definition(_BENCHMARK, "main")
    declarations = [
        node
        for node in main.body
        if isinstance(node, ast.Assign)
        and ast.unparse(node.targets[0])
        in {"package_root", "relative_sources", "source_paths"}
    ]
    native_sources = next(
        node
        for node in main.body
        if isinstance(node, ast.If)
        and ast.unparse(node.test) == "'prims-ts' in opts.backends"
    )
    namespace = {
        "opts": SimpleNamespace(backends=["prims-ts"]),
        "Path": Path,
        "deepseek_v41": SimpleNamespace(
            __file__=str(_ROOT / "flashinfer/deepseek_v41.py")
        ),
        **bindings,
    }
    exec(
        compile(
            ast.Module(
                body=[*declarations[:2], native_sources, declarations[2]],
                type_ignores=[],
            ),
            str(_BENCHMARK),
            "exec",
        ),
        namespace,
    )
    sources = (
        "deepseek_v41.py",
        "experimental/deepseek_v41/cache.py",
        "experimental/deepseek_v41/_utils.py",
        *bindings["PRIMS_TS_SOURCES"],
    )
    paths = namespace["source_paths"]
    assert paths == {
        f"flashinfer.{relative[:-3].replace('/', '.')}": _ROOT / "flashinfer" / relative
        for relative in sources
    }
    assert all(path.is_file() for path in paths.values())


def test_prims_ts_compile_keys_shared_packing_source():
    flashinfer = _ROOT / "flashinfer"
    prims_ts = flashinfer / "attention/prims_ts"
    deepseek = flashinfer / "experimental/deepseek_v41"
    adapter = deepseek / "prims_ts"
    adapter_path = adapter / "__init__.py"
    cache_path = prims_ts / "compile_cache.py"
    build_and_load = Mock()
    cutlass = Mock(__version__="4.8.0", CUDA_VERSION=SimpleNamespace(major=13, minor=2))

    def source(path):
        assert path.is_file()
        return SimpleNamespace(__file__=str(path))

    imports = {
        (0, "cutlass"): cutlass,
        (0, "cutlass.cute"): cutlass,
        (4, "cute_dsl.availability"): SimpleNamespace(require_cute_dsl_arch=Mock()),
        (4, "attention.prims_ts.compile_cache"): SimpleNamespace(
            kernel_source_files=extract(
                cache_path, "kernel_source_files", Path=Path, __file__=str(cache_path)
            )
        ),
        (4, "jit.cute_dsl_core"): SimpleNamespace(
            build_and_load_cute_dsl_kernel=build_and_load
        ),
        (4, "cute_dsl"): SimpleNamespace(
            fp4_common=source(flashinfer / "cute_dsl/fp4_common.py")
        ),
        (2, ""): SimpleNamespace(
            hca_v41_primitives=source(deepseek / "hca_v41_primitives.py")
        ),
        (1, ""): SimpleNamespace(
            kernel=Mock(__file__=str(adapter / "kernel.py")),
            resources=source(adapter / "resources.py"),
            sparse_views=source(adapter / "sparse_views.py"),
            workspace=source(adapter / "workspace.py"),
        ),
    }

    def stub_import(name, globals=None, locals=None, fromlist=(), level=0):
        if (level, name) in imports:
            return imports[level, name]
        return builtins.__import__(name, globals, locals, fromlist, level)

    compile_decode = extract(
        adapter_path,
        "compile",
        __file__=str(adapter_path),
        __builtins__={**vars(builtins), "__import__": stub_import},
        hashlib=hashlib,
        torch=SimpleNamespace(
            cuda=SimpleNamespace(is_current_stream_capturing=lambda: False)
        ),
        device_sm_count=lambda _: 148,
    )
    compile_decode(0, 128)

    keyed_files = {
        Path(path) for path in build_and_load.call_args.kwargs["extra_key_files"]
    }
    assert prims_ts / "device/packing.py" in keyed_files
    assert adapter / "resources.py" in keyed_files


def test_example_uses_common_descale_hnd_and_output_only_caller_buffers():
    native = definition(_EXAMPLE, "fp8_case")
    assignments = {
        ast.unparse(node.targets[0]): node.value
        for node in native.body
        if isinstance(node, ast.Assign)
    }
    assert ast.unparse(assignments["q"]) == "q_source.to(torch.float8_e4m3fn)"
    assert ast.literal_eval(assignments["kv_descale"]) == 2.0
    assert (
        ast.unparse(assignments["cache_units"])
        == "(x.float() / kv_descale).contiguous()"
    )
    for name, encoding in (("swa", "swa_fp8"), ("main_cache", "main_kv_fp4")):
        writer = assignments[name]
        assert ast.unparse(writer.func) == "ds.deepseek_v41_quantize_cache"
        assert [ast.unparse(arg) for arg in writer.args] == ["cache_units"]
        options = {kw.arg: ast.literal_eval(kw.value) for kw in writer.keywords}
        assert options["kv_layout"] == "HND" and options["format"] == encoding
    nested = next(
        node
        for node in native.body
        if isinstance(node, ast.FunctionDef) and node.name == "mixed_decode"
    )
    decode = next(node.value for node in nested.body if isinstance(node, ast.Return))
    assert ast.unparse(decode.func) == "ds.deepseek_v41_decode"
    assert [ast.unparse(arg) for arg in decode.args] == [
        "q",
        "swa",
        "workspace",
        "indices",
        "main_cache",
        "topk_lens",
        "seq_lens",
        "out",
    ]
    scales = {kw.arg: ast.unparse(kw.value) for kw in decode.keywords}
    assert (
        scales["bmm1_scale"] == "512 ** (-0.5) * kv_descale"
        and scales["bmm2_scale"] == "kv_descale"
    )
    assert scales["kv_layout"] == "'HND'" and "plan" not in scales
    assert scales["backend"] == "'prims-ts'"
    window = assignments["result"]
    assert ast.unparse(window.func) == "ds.deepseek_v41_window_decode"
    window_keywords = {kw.arg: ast.unparse(kw.value) for kw in window.keywords}
    assert window_keywords["out"] == "window_out"
    assert window_keywords["backend"] == "'prims-ts'"
    checks = [
        ast.unparse(node.test) for node in native.body if isinstance(node, ast.Assert)
    ]
    assert checks == ["mixed_decode() is out"] * 2 + ["result is window_out"]


@pytest.mark.parametrize("use_defaults", [False, True])
def test_single_kv_pipe_task_scales(use_defaults):
    """Check setup plumbing with host mocks, not actual CuTe loop lowering."""
    kernel = (
        _ROOT
        / "flashinfer/attention/prims_ts/variants/mla_decode/kernel/latency_1cta/kernel.py"
    )

    class HostFloat32:
        def __init__(self, value):
            self.value = value

    function = definition(kernel, "make_single_kv_pipe_task_graph")
    setup_end = next(
        index
        for index, node in enumerate(function.body)
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and ast.unparse(node.value.func) == "validate_persistent_scheduler_modes"
    )
    supplied_scale, supplied_output = object(), object()
    namespace = {
        "scale_softmax_log2": None if use_defaults else supplied_scale,
        "output_scale": None if use_defaults else supplied_output,
        "default_scales": extract(kernel, "default_scales", Float32=HostFloat32),
    }
    exec(
        compile(
            ast.Module(body=function.body[:setup_end], type_ignores=[]),
            str(kernel),
            "exec",
        ),
        namespace,
    )
    scale = namespace["scale_softmax_log2"]
    output = namespace["output_scale"]
    if use_defaults:
        assert isinstance(scale, HostFloat32) and scale.value == 1.0
        assert isinstance(output, HostFloat32) and output.value == 1.0
    else:
        assert scale is supplied_scale
        assert output is supplied_output


@pytest.fixture
def native_task():
    """Execute task state/control plumbing, without a CuTe import or lowering."""
    prims_ts = _ROOT / "flashinfer/attention/prims_ts"
    path = prims_ts / "variants/mla_decode/kernel/latency_1cta/tasks/common.py"
    task = next(
        node
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.ClassDef) and node.name == "MlaDecodeTask"
    )
    for method in task.body:
        if isinstance(method, ast.FunctionDef):
            if method.name in {"init_variables", "make_task_cache", "get_domain"}:
                assert not method.decorator_list
            # Drop the DSL decorators. A property stays one, since its bound
            # method would read as always true.
            method.decorator_list = [
                decorator
                for decorator in method.decorator_list
                if isinstance(decorator, ast.Name) and decorator.id == "property"
            ]

    class HostTask:
        def __init__(self, *, warp_idx=0, domain=0):
            self.warp_idx, self.domain = warp_idx, domain
            self.initialized = False
            self.body_calls = []

        def init_variables(self, context):
            self.initialized = True

        def run_body(self, **kwargs):
            assert self.initialized
            self.body_calls.append(kwargs)

    class TaskCacheStageInfoMixin:
        """Host stand-in for device/task.py's mixin, which adds no host state."""

    context_kwargs = extract(
        prims_ts / "device/task.py",
        "task_context_kwargs",
        ResourceContext=object,
        TASK_ACCEPTS_CONTEXT=True,
    )
    namespace = dict(
        Task=HostTask,
        TaskCacheStageInfoMixin=TaskCacheStageInfoMixin,
        Int32=int,
        cutlass=SimpleNamespace(const_expr=bool),
        cute=SimpleNamespace(
            math=SimpleNamespace(max=max),
            arch=SimpleNamespace(thread_idx=lambda: (147, 0, 0)),
        ),
        task_context_kwargs=context_kwargs,
        # Every query row of a tile sees the same K prefix.
        cta_rows_have_distinct_kv_prefix=lambda config: False,
        WARPGROUP_WARPS=4,
        WARP_LANES=32,
        WARP_LANE_SHIFT=5,
        WARP_LANE_MASK=31,
    )
    exec(
        compile(ast.Module(body=[task], type_ignores=[]), str(path), "exec"),
        namespace,
    )
    return SimpleNamespace(
        task=namespace["MlaDecodeTask"],
        namespace=namespace,
        context_kwargs=context_kwargs,
    )


@pytest.mark.parametrize("accepts_context", [False, True])
@pytest.mark.parametrize("active", [None, False, True])
def test_native_task_body_guard_preserves_initialization_and_context(
    native_task, accepts_context, active
):
    native_task.context_kwargs.__globals__["TASK_ACCEPTS_CONTEXT"] = accepts_context
    task = native_task.task(warp_idx=4)
    task.runtime_body_active = active
    context = SimpleNamespace(tmem_ptr_i32=None)
    task.init_variables(context)
    assert task.initialized
    assert task.make_task_cache()[:4] == (0, 19, 0, 19)
    task.run_body(context)
    expected = {"context": context} if accepts_context else {}
    assert task.body_calls == ([] if active is False else [expected])


@pytest.mark.parametrize("persistent", [False, True])
@pytest.mark.parametrize("runtime_coordinate", [False, True])
@pytest.mark.parametrize("fixed_tiles", [0, 4])
def test_native_task_cache_refreshes_for_each_work_tile(
    native_task, persistent, runtime_coordinate, fixed_tiles
):
    cfg = SimpleNamespace(
        use_persistent_scheduler=int(persistent),
        num_ctas_for_all_heads=2,
        num_ctas_per_seq_kv=2,
        num_ctas_per_seq_q=4,
        num_insts_kv=1,
        fixed_sparse_kv_tiles=fixed_tiles,
        # The DS4.1 adapter compiles static KV capacities.
        fixed_seqlen=True,
    )
    lengths, snapshots = [31, 57, 768], []
    query_offsets = object()

    def visible_length(config, cache, query_tile, offsets, batch, *, cp_rank):
        assert config is cfg and offsets is query_offsets and cp_rank == 0
        snapshots.append((cache, query_tile, batch))
        return cache[4]

    native_task.namespace.update(
        runtime_base_seq_len_kv=lambda config, values, batch: values[batch],
        runtime_seq_len_kv_from_task_cache=visible_length,
        runtime_local_kv_tiles=lambda config, length, requested_splits=None: (
            (length + 63) // 64
        ),
    )
    task = native_task.task(
        cfg=cfg, seqlens_kv=lengths, cu_seqlens_q=query_offsets, domain_bias=1
    )
    batch_coordinate = 5 if persistent else 2
    if runtime_coordinate:

        class RuntimeCoordinate:
            def __int__(self):
                return 5 if persistent else 2

        batch_coordinate = RuntimeCoordinate()
    tile = (2 if persistent else 5, 0, batch_coordinate)
    assert task.make_task_cache()[4] == 0
    for length in (768, 128):
        lengths[2] = length
        domain = task.get_domain(tile)
        assert domain == (1 if fixed_tiles else (length + 63) // 64)
        cache, query_tile, batch = snapshots[-1]
        assert cache[4] == task.make_task_cache()[4] == length
        assert (query_tile, batch) == (2, 2)
    assert len(snapshots) == 2
