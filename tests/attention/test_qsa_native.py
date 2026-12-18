# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the native QSA sparse attention and MQA indexer.

The tests follow the structure of FlashInfer's attention tests: helper
builders for inputs and float32 references, parametrized numerical checks, a
changed-selection CUDA graph replay test, and invalid-input validation.  Input
distributions deliberately include random, uniform, discrete palettes, zeros,
constants, deterministic ramps/alternating signs, one-hot queries, and all
finite e4m3fn codes so a layout bug cannot hide behind Gaussian data.
"""

import ctypes
import math
import os

import pytest
import torch
from packaging.version import Version

import flashinfer
import flashinfer.aot as flashinfer_aot
import flashinfer.qsa_native as qsa_native_mod
import flashinfer.sparse as sparse_mod
from flashinfer.jit.qsa_native import qsa_native_arch_supported
from flashinfer.qsa_native import (
    get_qsa_native_module,
    qsa_paged_mqa_logits,
    qsa_paged_mqa_prefill_logits,
    qsa_sparse_paged_attention,
)

_DEVICE = torch.device("cuda")
_SENTINEL = -77.0
_FP8_CODES = torch.cat(
    [
        torch.arange(0, 127, dtype=torch.uint8),  # +0..+448
        torch.arange(128, 255, dtype=torch.uint8),  # -0..-448
    ]
)
_FP8_NAN_CODES = torch.cat(
    [
        _FP8_CODES,
        torch.tensor([0x7F, 0xFF], dtype=torch.uint8),  # e4m3fn NaN encodings
    ]
)


class _DLPackVersion(ctypes.Structure):
    _fields_ = [("major", ctypes.c_uint32), ("minor", ctypes.c_uint32)]


class _DLPackExchangeAPIHeader(ctypes.Structure):
    _fields_ = [("version", _DLPackVersion), ("prev_api", ctypes.c_void_p)]


class _DLPackExchangeAPI(ctypes.Structure):
    _fields_ = [
        ("header", _DLPackExchangeAPIHeader),
        ("managed_tensor_allocator", ctypes.c_void_p),
    ]


def _dlpack_managed_tensor_allocator_available():
    if os.environ.get("TVM_FFI_SKIP_DLPACK_C_EXCHANGE_API", "0") == "1":
        return False
    capsule = getattr(torch.Tensor, "__dlpack_c_exchange_api__", None)
    if capsule is None:
        return False
    get_pointer = ctypes.pythonapi.PyCapsule_GetPointer
    get_pointer.restype = ctypes.c_void_p
    get_pointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
    pointer = get_pointer(capsule, b"dlpack_exchange_api")
    if not pointer:
        return False
    api = ctypes.cast(pointer, ctypes.POINTER(_DLPackExchangeAPI)).contents
    return bool(api.managed_tensor_allocator)


def _require_splitk_allocator():
    assert _dlpack_managed_tensor_allocator_available(), (
        "split-K merge tests require an enabled DLPack managed tensor allocator"
    )


@pytest.fixture(autouse=True)
def _require_native_qsa_gpu(request):
    if request.node.get_closest_marker("cpu_only") is not None:
        return
    if not torch.cuda.is_available():
        pytest.skip("native QSA requires CUDA")
    if not qsa_native_arch_supported(*torch.cuda.get_device_capability()):
        pytest.skip("native QSA requires a supported compute capability")


def _pattern(role, kind, shape, dtype, device=_DEVICE):
    """Build a deterministic input tensor for the requested distribution."""
    numel = math.prod(shape)
    if kind == "random":
        x = torch.randn(shape, device=device) * 0.5
    elif kind == "uniform":
        x = torch.rand(shape, device=device) * 2.0 - 1.0
    elif kind == "discrete":
        palette = torch.tensor(
            [-4.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 4.0], device=device
        )
        idx = torch.randint(0, palette.numel(), shape, device=device)
        x = palette[idx]
    elif kind == "ramp":
        palette = torch.tensor([-3.0, -1.5, -0.5, 0.0, 0.5, 1.5, 3.0], device=device)
        role_off = {"q": 0, "k": 2, "v": 5, "gate": 1}.get(role, 0)
        flat = torch.arange(numel, device=device)
        d = shape[-1]
        coords = ((flat % d) * 5 + (flat // d) * 3 + role_off) % palette.numel()
        x = palette[coords].reshape(shape)
    elif kind == "alternating":
        role_off = {"q": 0, "k": 1, "v": 1, "gate": 0}.get(role, 0)
        flat = torch.arange(numel, device=device)
        d = shape[-1]
        parity = (flat // d) + (flat % d) + role_off
        x = ((parity % 2).float() * 2.0 - 1.0) * 1.25
        x = x.reshape(shape)
    elif kind == "onehot_q":
        if role != "q":
            return _pattern(role, "ramp", shape, dtype, device)
        x = torch.zeros(shape, device=device)
        rows, heads, d = shape
        for r in range(rows):
            for h in range(heads):
                # Spread nonzeros across all quadrants/lane dims.
                dims = [
                    (r * 31 + h * 17) % d,
                    (r * 13 + h * 47 + 64) % d,
                    (r * 7 + h * 29 + 128) % d,
                    (r * 23 + h * 37 + 192) % d,
                ]
                for j, dd in enumerate(dims):
                    x[r, h, dd] = 1.0 if j % 2 == 0 else -0.5
    elif kind == "zero":
        x = torch.zeros(shape, device=device)
    elif kind == "constant":
        x = torch.full(shape, 0.75, device=device)
    elif kind == "gate":
        palette = torch.tensor(
            [-20.0, -8.0, -2.0, -0.25, 0.0, 0.25, 2.0, 8.0, 20.0], device=device
        )
        idx = torch.randint(0, palette.numel(), shape, device=device)
        x = palette[idx]
    elif kind in ("fp8_codes", "fp8_nan_codes"):
        codes = _FP8_CODES if kind == "fp8_codes" else _FP8_NAN_CODES
        role_off = {"q": 0, "k": 17, "v": 43, "gate": 0}.get(role, 0)
        idx = (torch.arange(numel) * 37 + role_off) % codes.numel()
        vals = codes[idx].view(torch.float8_e4m3fn).reshape(shape)
        x = vals.to(device)
        if dtype != torch.float8_e4m3fn:
            return x.float().to(dtype)
        return x
    else:
        raise ValueError(f"unknown pattern {kind!r}")
    return x.to(dtype)


def _make_attention_case(
    q_dtype,
    kv_dtype,
    out_dtype,
    kind="random",
    *,
    layout="vllm",
    strided_q_out=False,
    rows=2,
    q_heads=8,
    kv_heads=1,
    topk=137,
    page_size=64,
    table_width=8,
    num_blocks=16,
    head_dim=256,
    num_requests=None,
    token_to_req=None,
    valid_counts=None,
    invalid_fraction=0.0,
    k_scale=None,
    v_scale=None,
    seed=0,
):
    torch.manual_seed(seed)
    device = _DEVICE
    if num_requests is None:
        num_requests = rows
    if token_to_req is None:
        token_to_req = [r % num_requests for r in range(rows)]

    kv_shape = (num_blocks, page_size, kv_heads, head_dim)
    k_vals = _pattern("k", kind, kv_shape, kv_dtype, device)
    v_vals = _pattern("v", kind, kv_shape, kv_dtype, device)
    if layout == "contiguous":
        k_cache = k_vals.contiguous()
        v_cache = v_vals.contiguous()
    elif layout == "vllm":
        # [blocks, page_size, kv_heads, 2*D] storage split into k/v views
        # with the token/head strides used by vLLM's KV cache.
        raw = torch.empty(
            num_blocks,
            page_size,
            kv_heads,
            2 * head_dim,
            dtype=kv_dtype,
            device=device,
        )
        raw[..., :head_dim].copy_(k_vals)
        raw[..., head_dim:].copy_(v_vals)
        k_cache, v_cache = raw.split(head_dim, dim=-1)
    elif layout == "hnd":
        # HND storage [blocks, kv_heads, page_size, D] exposed as the
        # contract shape [blocks, page_size, kv_heads, D].
        k_cache = k_vals.permute(0, 2, 1, 3).contiguous().transpose(1, 2)
        v_cache = v_vals.permute(0, 2, 1, 3).contiguous().transpose(1, 2)
    else:
        raise ValueError(f"unknown layout {layout!r}")

    q_shape = (rows, q_heads, head_dim)
    q_vals = _pattern("q", kind, q_shape, q_dtype, device)
    if strided_q_out:
        q_storage = torch.empty(
            rows, q_heads, head_dim + 8, dtype=q_dtype, device=device
        )
        q_storage[..., :head_dim].copy_(q_vals)
        q = q_storage[..., :head_dim]
    else:
        q = q_vals.contiguous()

    if valid_counts is None:
        valid_counts = torch.randint(
            0, topk + 1, (rows,), device=device, dtype=torch.int32
        )
    else:
        valid_counts = torch.tensor(valid_counts, dtype=torch.int32, device=device)
    logical_indices = torch.empty((rows, topk + 1), dtype=torch.int32, device=device)
    max_col = table_width * page_size
    logical_indices[:, :topk] = torch.randint(
        0, max_col, (rows, topk), device=device, dtype=torch.int32
    )
    logical_indices[:, topk] = valid_counts
    if invalid_fraction > 0.0:
        bad = torch.rand((rows, topk), device=device) < invalid_fraction
        logical_indices[:, :topk][bad] = -1

    block_table = torch.randint(
        0, num_blocks, (num_requests, table_width), device=device, dtype=torch.int32
    )
    token_to_req_t = torch.tensor(token_to_req, dtype=torch.int32, device=device)

    gate = _pattern("gate", "gate", q_shape, out_dtype, device)
    if strided_q_out:
        out_storage = torch.empty(
            rows, q_heads, head_dim + 8, dtype=out_dtype, device=device
        )
        out = out_storage[..., :head_dim]
        out.zero_()
    else:
        out = torch.zeros(q_shape, dtype=out_dtype, device=device)

    if kv_dtype in (torch.float16, torch.bfloat16):
        k_scale = v_scale = 1.0
    else:
        k_scale = 1.0 if k_scale is None else float(k_scale)
        v_scale = 1.0 if v_scale is None else float(v_scale)

    return {
        "q": q,
        "k_cache": k_cache,
        "v_cache": v_cache,
        "logical_indices": logical_indices,
        "block_table": block_table,
        "token_to_req": token_to_req_t,
        "gate": gate,
        "out": out,
        "out_dtype": out_dtype,
        "k_scale": k_scale,
        "v_scale": v_scale,
        "rows": rows,
        "q_heads": q_heads,
        "kv_heads": kv_heads,
        "head_dim": head_dim,
        "topk": topk,
        "page_size": page_size,
        "table_width": table_width,
        "num_blocks": num_blocks,
        "num_requests": num_requests,
    }


def _attention_reference(case):
    q_f = case["q"].float().cpu()
    k_f = case["k_cache"].float().cpu()
    v_f = case["v_cache"].float().cpu()
    gate_f = case["gate"].float().cpu()
    bt = case["block_table"].cpu()
    t2r = case["token_to_req"].cpu()
    li = case["logical_indices"].cpu()
    rows, q_heads, head_dim = q_f.shape
    kv_heads = k_f.shape[2]
    group = q_heads // kv_heads
    topk = case["topk"]
    page_size = case["page_size"]
    table_width = case["table_width"]
    num_blocks = case["num_blocks"]
    out_dtype = case["out_dtype"]
    k_scale = case["k_scale"]
    v_scale = case["v_scale"]
    head_kv = torch.arange(q_heads) // group

    ref = torch.zeros(rows, q_heads, head_dim, dtype=torch.float32)
    for r in range(rows):
        req = int(t2r[r])
        req_valid = 0 <= req < bt.shape[0]
        safe_req = min(max(req, 0), max(bt.shape[0] - 1, 0))
        n = min(max(int(li[r, topk]), 0), topk)
        if req_valid and bt.numel() > 0 and n > 0:
            sel = li[r, :n].long()
            mask = sel >= 0
            pages = torch.where(mask, sel // page_size, torch.zeros_like(sel))
            offs = torch.where(mask, sel % page_size, torch.zeros_like(sel))
            mask &= pages < table_width
            pages_c = pages.clamp(max=table_width - 1)
            phys = bt[safe_req, pages_c]
            mask &= (phys >= 0) & (phys < num_blocks)
            if mask.any():
                p = phys[mask]
                o = offs[mask]
                keys = k_f[p, o, :, :]  # [nv, kv, D]
                vals = v_f[p, o, :, :]
                keys_h = keys[:, head_kv, :]
                vals_h = vals[:, head_kv, :]
                scores = torch.einsum("hd,nhd->hn", q_f[r], keys_h)
                scores = scores * (k_scale / math.sqrt(head_dim))
                probs = torch.softmax(scores, dim=-1)
                o_h = torch.einsum("hn,nhd->hd", probs, vals_h) * v_scale
                rounded = o_h.to(out_dtype).float()
                y = (rounded * torch.sigmoid(gate_f[r])).to(out_dtype).float()
                ref[r] = y
    return ref


def _attention_close(actual, expected, out_dtype):
    if out_dtype == torch.float16:
        atol, rtol = 5e-3, 5e-3
    else:
        atol, rtol = 4e-2, 3e-2
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)


def _call_attention(case, out=None, gate_override=None):
    if out is None:
        out = case["out"]
    return qsa_sparse_paged_attention(
        case["q"],
        case["k_cache"],
        case["v_cache"],
        case["logical_indices"],
        case["block_table"],
        case["token_to_req"],
        out=out,
        k_scale=case["k_scale"],
        v_scale=case["v_scale"],
        output_gate=case["gate"] if gate_override is None else gate_override,
    )


def _run_attention_into(case, entry, out, *, v_cache=None, num_splits=1):
    if v_cache is None:
        v_cache = case["v_cache"]
    getattr(get_qsa_native_module(), entry)(
        case["q"],
        case["k_cache"],
        v_cache,
        case["logical_indices"],
        case["block_table"],
        case["token_to_req"],
        case["gate"],
        out,
        case["k_scale"] * math.log2(math.e) / math.sqrt(case["head_dim"]),
        case["v_scale"],
        qsa_native_mod._q_format(case["q"].dtype),
        qsa_native_mod._kv_format(case["k_cache"].dtype),
        qsa_native_mod._out_format(out.dtype),
        num_splits,
    )


def _direct_attention_call(case, entry, *, v_cache=None, num_splits=1):
    if num_splits > 1:
        _require_splitk_allocator()
    out = torch.zeros(
        case["out"].shape, dtype=case["out"].dtype, device=case["out"].device
    )
    _run_attention_into(case, entry, out, v_cache=v_cache, num_splits=num_splits)
    return out


def _make_indexer_case(
    q_dtype,
    kind="random",
    *,
    kv_dtype=torch.float16,
    layout="contiguous",
    q_strided=False,
    page_table_slice=False,
    logits_padding=0,
    num_requests=2,
    decode_query_len=3,
    heads=4,
    head_dim=128,
    page_size=16,
    table_width=8,
    num_blocks=16,
    visible=None,
    k_kind=None,
    seed=1,
):
    torch.manual_seed(seed)
    device = _DEVICE
    rows = num_requests * decode_query_len
    columns = table_width * page_size
    q_shape = (rows, heads, head_dim)
    q_vals = _pattern("q", kind, q_shape, q_dtype, device)
    if q_strided:
        q_storage = torch.empty(rows, heads, head_dim + 8, dtype=q_dtype, device=device)
        q_storage[..., :head_dim].copy_(q_vals)
        q = q_storage[..., :head_dim]
    else:
        q = q_vals.contiguous()

    k_shape = (num_blocks, page_size, 1, head_dim)
    k_vals = _pattern("k", k_kind or kind, k_shape, kv_dtype, device)
    if layout == "contiguous":
        k_cache = k_vals.contiguous()
    elif layout == "padded_dim":
        k_storage = torch.empty(
            num_blocks, page_size, 1, head_dim + 8, dtype=kv_dtype, device=device
        )
        k_storage[..., :head_dim].copy_(k_vals)
        k_cache = k_storage[..., :head_dim]
    else:
        raise ValueError(f"unknown layout {layout!r}")

    if page_table_slice:
        pt_full = torch.randint(
            0,
            num_blocks,
            (num_requests + 1, table_width + 4),
            device=device,
            dtype=torch.int32,
        )
        page_table = pt_full[1:, 2 : 2 + table_width]
    else:
        page_table = torch.randint(
            0,
            num_blocks,
            (num_requests, table_width),
            device=device,
            dtype=torch.int32,
        )

    if visible is None:
        visible = torch.randint(
            0, columns + 1, (rows,), device=device, dtype=torch.int32
        )
    else:
        visible = torch.tensor(visible, dtype=torch.int32, device=device)

    logits_full = torch.full(
        (rows, columns + logits_padding),
        _SENTINEL,
        device=device,
        dtype=torch.float32,
    )
    logits = logits_full[:, :columns]
    return {
        "q": q,
        "k_cache": k_cache,
        "page_table": page_table,
        "visible": visible,
        "logits_full": logits_full,
        "logits": logits,
        "decode_query_len": decode_query_len,
        "num_requests": num_requests,
        "heads": heads,
        "head_dim": head_dim,
        "page_size": page_size,
        "table_width": table_width,
        "columns": columns,
        "num_blocks": num_blocks,
    }


def _indexer_reference(case):
    q_f = case["q"].float().cpu()
    k_f = case["k_cache"].float().cpu()
    pt = case["page_table"].cpu()
    vis = case["visible"].cpu()
    rows, heads, dim = q_f.shape
    dql = case["decode_query_len"]
    _, page_size, _, _ = k_f.shape
    page_table_len = pt.shape[1]
    columns = page_table_len * page_size
    num_blocks = k_f.shape[0]
    ref = torch.full(tuple(case["logits_full"].shape), _SENTINEL, dtype=torch.float32)
    for r in range(rows):
        req = r // dql
        width = max(0, min(int(vis[r]), columns))
        if width == 0:
            continue
        cols = torch.arange(width, dtype=torch.long)
        pages = cols // page_size
        offs = cols % page_size
        phys = pt[req, pages]
        valid = (phys >= 0) & (phys < num_blocks)
        scores = torch.zeros(width, dtype=torch.float32)
        if valid.any():
            keys = k_f[phys[valid], offs[valid], 0, :]
            scores[valid] = torch.relu(q_f[r] @ keys.T).sum(dim=0)
        ref[r, :width] = scores
    return ref


def _call_indexer(case):
    return qsa_paged_mqa_logits(
        case["q"],
        case["k_cache"],
        case["page_table"],
        case["visible"],
        case["logits"],
        case["decode_query_len"],
    )


def _direct_indexer_call(case, entry):
    getattr(get_qsa_native_module(), entry)(
        case["q"],
        case["k_cache"],
        case["page_table"],
        case["visible"],
        case["logits"],
        case["decode_query_len"],
        qsa_native_mod._q_format(case["q"].dtype),
        qsa_native_mod._kv_format(case["k_cache"].dtype),
    )
    torch.cuda.synchronize()
    return case["logits_full"]


# ---------------------------------------------------------------------------
# Sparse paged attention tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kind",
    [
        "random",
        "uniform",
        "discrete",
        "zero",
        "constant",
        "ramp",
        "alternating",
        "onehot_q",
    ],
)
def test_attention_distributions(kind):
    case = _make_attention_case(
        torch.float8_e4m3fn,
        torch.float8_e4m3fn,
        torch.float16,
        kind,
        layout="vllm",
        rows=2,
        q_heads=8,
        kv_heads=1,
        topk=137,
        valid_counts=[137, 64],
        invalid_fraction=0.05,
        seed=100,
    )
    _call_attention(case)
    torch.cuda.synchronize()
    ref = _attention_reference(case)
    _attention_close(case["out"].float().cpu(), ref, torch.float16)


@pytest.mark.parametrize(
    "kind",
    [
        "random",
        "uniform",
        "discrete",
        "zero",
        "constant",
        "ramp",
        "alternating",
        "onehot_q",
    ],
)
def test_attention_bfloat16_distributions(kind):
    case = _make_attention_case(
        torch.bfloat16,
        torch.bfloat16,
        torch.bfloat16,
        kind,
        layout="vllm",
        rows=2,
        q_heads=8,
        kv_heads=1,
        topk=137,
        valid_counts=[137, 64],
        invalid_fraction=0.05,
        seed=100,
    )
    _call_attention(case)
    torch.cuda.synchronize()
    ref = _attention_reference(case)
    _attention_close(case["out"].float().cpu(), ref, torch.bfloat16)


@pytest.mark.parametrize(
    "q_dtype,kv_dtype,out_dtype",
    [
        (torch.float8_e4m3fn, torch.float8_e4m3fn, torch.float16),
        (torch.float8_e4m3fn, torch.float8_e4m3fn, torch.bfloat16),
        (torch.float16, torch.float16, torch.float16),
        (torch.float16, torch.float8_e4m3fn, torch.float16),
        (torch.float8_e4m3fn, torch.float16, torch.float16),
        (torch.bfloat16, torch.bfloat16, torch.bfloat16),
        (torch.bfloat16, torch.float8_e4m3fn, torch.bfloat16),
        (torch.float8_e4m3fn, torch.bfloat16, torch.bfloat16),
    ],
)
@pytest.mark.parametrize("layout", ["contiguous", "vllm"])
def test_attention_dtype_layout_matrix(q_dtype, kv_dtype, out_dtype, layout):
    case = _make_attention_case(
        q_dtype,
        kv_dtype,
        out_dtype,
        "discrete",
        layout=layout,
        rows=2,
        q_heads=8,
        kv_heads=1,
        topk=65,
        valid_counts=[65, 33],
        seed=7,
    )
    _call_attention(case)
    torch.cuda.synchronize()
    ref = _attention_reference(case)
    _attention_close(case["out"].float().cpu(), ref, out_dtype)


@pytest.mark.parametrize(
    "q_dtype,kv_dtype,out_dtype",
    [
        (torch.float8_e4m3fn, torch.float8_e4m3fn, torch.float16),
        (torch.float16, torch.float16, torch.float16),
        (torch.bfloat16, torch.bfloat16, torch.bfloat16),
    ],
)
def test_attention_hnd_kv_layout(q_dtype, kv_dtype, out_dtype):
    case = _make_attention_case(
        q_dtype,
        kv_dtype,
        out_dtype,
        "discrete",
        layout="hnd",
        rows=2,
        q_heads=8,
        kv_heads=2,
        topk=65,
        valid_counts=[65, 33],
        seed=9,
    )
    _call_attention(case)
    torch.cuda.synchronize()
    ref = _attention_reference(case)
    _attention_close(case["out"].float().cpu(), ref, out_dtype)


def test_attention_zero_rows_is_noop():
    case = _make_attention_case(
        torch.float16,
        torch.float16,
        torch.float16,
        "discrete",
        rows=0,
        q_heads=8,
        kv_heads=1,
        num_requests=1,
        topk=17,
        valid_counts=[],
        seed=11,
    )
    out = _call_attention(case)
    torch.cuda.synchronize()
    assert out is case["out"]
    assert out.shape == (0, 8, 256)


@pytest.mark.parametrize(
    "kv_heads,group_size",
    [(1, 1), (1, 3), (1, 8), (1, 16), (2, 4), (2, 12), (4, 1)],
)
def test_attention_group_sizes(kv_heads, group_size):
    q_heads = kv_heads * group_size
    case = _make_attention_case(
        torch.float8_e4m3fn,
        torch.float8_e4m3fn,
        torch.float16,
        "ramp",
        layout="vllm",
        rows=2,
        q_heads=q_heads,
        kv_heads=kv_heads,
        topk=65,
        valid_counts=[65, 31],
        seed=11,
    )
    _call_attention(case)
    torch.cuda.synchronize()
    ref = _attention_reference(case)
    _attention_close(case["out"].float().cpu(), ref, torch.float16)


@pytest.mark.parametrize(
    "kv_heads,group_size",
    [(1, 1), (1, 3), (1, 16), (2, 4), (4, 1)],
)
def test_attention_bfloat16_group_sizes(kv_heads, group_size):
    q_heads = kv_heads * group_size
    case = _make_attention_case(
        torch.bfloat16,
        torch.bfloat16,
        torch.bfloat16,
        "ramp",
        layout="vllm",
        rows=2,
        q_heads=q_heads,
        kv_heads=kv_heads,
        topk=65,
        valid_counts=[65, 31],
        seed=11,
    )
    _call_attention(case)
    torch.cuda.synchronize()
    ref = _attention_reference(case)
    _attention_close(case["out"].float().cpu(), ref, torch.bfloat16)


@pytest.mark.parametrize("topk", [1, 7, 16, 17, 31, 32, 33, 65, 137])
def test_attention_topk_boundaries(topk):
    valid = [topk, max(topk - 1, 0)]
    case = _make_attention_case(
        torch.float8_e4m3fn,
        torch.float8_e4m3fn,
        torch.float16,
        "discrete",
        layout="vllm",
        rows=2,
        q_heads=8,
        kv_heads=1,
        topk=topk,
        valid_counts=valid,
        seed=13,
    )
    _call_attention(case)
    torch.cuda.synchronize()
    ref = _attention_reference(case)
    _attention_close(case["out"].float().cpu(), ref, torch.float16)


@pytest.mark.parametrize(
    "dtype",
    [torch.float8_e4m3fn, torch.bfloat16],
)
def test_attention_valid_count_clamping_and_masking(dtype):
    out_dtype = torch.float16 if dtype == torch.float8_e4m3fn else torch.bfloat16
    case = _make_attention_case(
        dtype,
        dtype,
        out_dtype,
        "ramp",
        layout="vllm",
        rows=4,
        q_heads=8,
        kv_heads=1,
        topk=65,
        page_size=64,
        table_width=4,
        num_requests=2,
        token_to_req=[0, 1, 0, 9],
        valid_counts=[65, 0, 200, -5],
        seed=17,
    )
    li = case["logical_indices"]
    page_size = case["page_size"]
    table_width = case["table_width"]
    num_blocks = case["num_blocks"]
    # Logical index -1, logical page outside the table, and invalid physical
    # block table entries must all be treated as masked positions.
    li[0, 0] = -1
    li[0, 1] = table_width * page_size
    li[0, 2] = table_width * page_size + 5
    bt = case["block_table"]
    req0 = int(case["token_to_req"][0].item())
    bt[req0, 0] = -1
    bt[req0, 1] = num_blocks
    ref = _attention_reference(case)
    _call_attention(case)
    torch.cuda.synchronize()
    _attention_close(case["out"].float().cpu(), ref, out_dtype)
    # Row 1 has zero valid count, row 3 has an out-of-range request id.
    assert torch.count_nonzero(case["out"][1]) == 0
    assert torch.count_nonzero(case["out"][3]) == 0


def test_attention_strided_q_and_out():
    case = _make_attention_case(
        torch.float8_e4m3fn,
        torch.float8_e4m3fn,
        torch.float16,
        "discrete",
        layout="vllm",
        strided_q_out=True,
        rows=2,
        q_heads=8,
        kv_heads=1,
        topk=65,
        valid_counts=[65, 40],
        seed=19,
    )
    assert not case["q"].is_contiguous()
    assert not case["out"].is_contiguous()
    _call_attention(case)
    torch.cuda.synchronize()
    ref = _attention_reference(case)
    _attention_close(case["out"].float().cpu(), ref, torch.float16)


def test_attention_bfloat16_strided_q_and_out():
    case = _make_attention_case(
        torch.bfloat16,
        torch.bfloat16,
        torch.bfloat16,
        "discrete",
        layout="vllm",
        strided_q_out=True,
        rows=2,
        q_heads=8,
        kv_heads=1,
        topk=65,
        valid_counts=[65, 40],
        seed=19,
    )
    assert not case["q"].is_contiguous()
    assert not case["out"].is_contiguous()
    _call_attention(case)
    torch.cuda.synchronize()
    ref = _attention_reference(case)
    _attention_close(case["out"].float().cpu(), ref, torch.bfloat16)


def test_attention_kv_scales():
    case = _make_attention_case(
        torch.float8_e4m3fn,
        torch.float8_e4m3fn,
        torch.float16,
        "random",
        layout="vllm",
        rows=2,
        q_heads=8,
        kv_heads=1,
        topk=65,
        valid_counts=[65, 33],
        k_scale=0.37,
        v_scale=2.25,
        seed=23,
    )
    _call_attention(case)
    torch.cuda.synchronize()
    ref = _attention_reference(case)
    _attention_close(case["out"].float().cpu(), ref, torch.float16)


def test_attention_fp8_all_finite_codes():
    case = _make_attention_case(
        torch.float8_e4m3fn,
        torch.float8_e4m3fn,
        torch.float16,
        "fp8_codes",
        layout="vllm",
        rows=2,
        q_heads=8,
        kv_heads=1,
        topk=137,
        valid_counts=[137, 95],
        k_scale=0.01,
        v_scale=0.01,
        seed=29,
    )
    _call_attention(case)
    torch.cuda.synchronize()
    ref = _attention_reference(case)
    torch.testing.assert_close(case["out"].float().cpu(), ref, atol=1.5e-2, rtol=2e-2)


@pytest.mark.parametrize("num_splits", [1, 3])
def test_attention_fp8_nan_codes_matches_scalar(num_splits):
    case = _make_attention_case(
        torch.float8_e4m3fn,
        torch.float8_e4m3fn,
        torch.float16,
        "fp8_nan_codes",
        layout="vllm",
        rows=2,
        q_heads=8,
        kv_heads=1,
        topk=137,
        valid_counts=[137, 95],
        k_scale=0.01,
        v_scale=0.01,
        seed=30,
    )
    tensor_out = _direct_attention_call(case, "run", num_splits=num_splits)
    scalar_out = _direct_attention_call(case, "run_scalar", num_splits=num_splits)
    torch.testing.assert_close(
        tensor_out.float().cpu(),
        scalar_out.float().cpu(),
        atol=1.5e-2,
        rtol=2e-2,
        equal_nan=True,
    )


@pytest.mark.parametrize("entry", ["run", "run_scalar"])
@pytest.mark.parametrize("num_splits", [1, 3])
@pytest.mark.parametrize("role", ["q", "k_cache", "v_cache"])
def test_attention_fp8_nan_codes_role_matches_reference(entry, num_splits, role):
    case = _make_attention_case(
        torch.float8_e4m3fn,
        torch.float8_e4m3fn,
        torch.float16,
        "fp8_codes",
        layout="vllm",
        rows=2,
        q_heads=8,
        kv_heads=1,
        topk=137,
        valid_counts=[137, 95],
        k_scale=0.01,
        v_scale=0.01,
        seed=31,
    )
    tensor_bytes = case[role].view(torch.uint8)
    tensor_bytes[..., 0::2].fill_(0x7F)
    tensor_bytes[..., 1::2].fill_(0xFF)
    out = _direct_attention_call(case, entry, num_splits=num_splits)
    ref = _attention_reference(case)
    torch.testing.assert_close(
        out.float().cpu(), ref, atol=1.5e-2, rtol=2e-2, equal_nan=True
    )


@pytest.mark.parametrize("entry", ["run", "run_scalar"])
@pytest.mark.parametrize("role", ["k_cache", "v_cache"])
def test_attention_splitk_single_token_nan_matches_reference(entry, role):
    case = _make_attention_case(
        torch.float16,
        torch.float16,
        torch.float16,
        "random",
        layout="vllm",
        rows=2,
        q_heads=8,
        kv_heads=1,
        topk=137,
        valid_counts=[137, 95],
        seed=33,
    )
    req = int(case["token_to_req"][0].item())
    selected = case["logical_indices"][0, : case["topk"]]
    selected = selected[selected >= 0]
    col = int(selected[0].item())
    page = col // case["page_size"]
    off = col % case["page_size"]
    phys = int(case["block_table"][req, page].item())
    case[role][phys, off, 0, 0] = float("nan")
    out = _direct_attention_call(case, entry, num_splits=3)
    ref = _attention_reference(case)
    torch.testing.assert_close(
        out.float().cpu(), ref, atol=5e-3, rtol=5e-3, equal_nan=True
    )


@pytest.mark.parametrize("entry", ["run", "run_scalar"])
@pytest.mark.parametrize("num_splits", [1, 3])
def test_attention_zero_prob_nan_v_matches_reference(entry, num_splits):
    case = _make_attention_case(
        torch.float16,
        torch.float16,
        torch.float16,
        "random",
        layout="vllm",
        rows=1,
        q_heads=8,
        kv_heads=1,
        topk=2,
        valid_counts=[2],
        seed=34,
    )
    case["q"].fill_(1.0)
    case["k_cache"].zero_()
    case["v_cache"].zero_()
    case["block_table"].zero_()
    case["logical_indices"][0, 0] = 0
    case["logical_indices"][0, 1] = 1
    case["logical_indices"][0, 2] = 2
    case["k_cache"][0, 0, 0, :] = 1000.0
    case["k_cache"][0, 1, 0, :] = 1.0
    case["v_cache"][0, 1, 0, 0] = float("nan")
    out = _direct_attention_call(case, entry, num_splits=num_splits)
    ref = _attention_reference(case)
    assert not torch.isfinite(ref)[..., 0].all()
    torch.testing.assert_close(
        out.float().cpu(), ref, atol=5e-3, rtol=5e-3, equal_nan=True
    )


@pytest.mark.parametrize("entry", ["run", "run_scalar"])
@pytest.mark.parametrize("num_splits", [1, 3])
def test_attention_extreme_negative_scores_match_reference(entry, num_splits):
    case = _make_attention_case(
        torch.bfloat16,
        torch.bfloat16,
        torch.bfloat16,
        "random",
        layout="vllm",
        rows=1,
        q_heads=8,
        kv_heads=1,
        topk=1,
        valid_counts=[1],
        seed=41,
    )
    case["q"].fill_(1.0e10)
    case["k_cache"].fill_(-1.0e10)
    case["v_cache"].fill_(2.0)
    case["gate"].zero_()
    case["block_table"].zero_()
    case["logical_indices"][0, 0] = 0
    out = _direct_attention_call(case, entry, num_splits=num_splits)
    ref = _attention_reference(case)
    assert torch.isfinite(ref).all() and ref.abs().max() > 0.5
    torch.testing.assert_close(out.float().cpu(), ref, atol=4e-2, rtol=3e-2)


@pytest.mark.parametrize("entry", ["run", "run_scalar"])
@pytest.mark.parametrize("num_splits", [1, 3])
def test_attention_all_neg_inf_scores_match_reference(entry, num_splits):
    case = _make_attention_case(
        torch.bfloat16,
        torch.bfloat16,
        torch.bfloat16,
        "random",
        layout="vllm",
        rows=1,
        q_heads=8,
        kv_heads=1,
        topk=1,
        valid_counts=[1],
        seed=42,
    )
    case["q"].fill_(1.0e20)
    case["k_cache"].fill_(-1.0e20)
    case["v_cache"].fill_(2.0)
    case["gate"].zero_()
    case["block_table"].zero_()
    case["logical_indices"][0, 0] = 0
    out = _direct_attention_call(case, entry, num_splits=num_splits)
    ref = _attention_reference(case)
    assert torch.isnan(ref).all() and torch.isnan(out).all()


@pytest.mark.parametrize("entry", ["run", "run_scalar"])
@pytest.mark.parametrize("neg_inf_split", [0, 1])
def test_attention_splitk_neg_inf_split_does_not_mask_finite_split(
    entry, neg_inf_split
):
    case = _make_attention_case(
        torch.bfloat16,
        torch.bfloat16,
        torch.bfloat16,
        "random",
        layout="vllm",
        rows=1,
        q_heads=8,
        kv_heads=1,
        topk=33,
        valid_counts=[33],
        seed=43,
    )
    case["q"].zero_()
    case["k_cache"].zero_()
    case["v_cache"].zero_()
    case["gate"].zero_()
    case["block_table"].zero_()
    case["q"][..., 0] = 1.0e20
    case["v_cache"].fill_(2.0)
    # Tile 0 selects only token 0 and tile 1 selects only token 32; split 0
    # takes tile 0 and split 1 takes tile 1 at num_splits=2.
    case["logical_indices"][0, :33] = -1
    case["logical_indices"][0, 0] = 0
    case["logical_indices"][0, 32] = 32
    if neg_inf_split == 0:
        case["k_cache"][0, 0, 0, 0] = -1.0e20
    else:
        case["k_cache"][0, 32, 0, 0] = -1.0e20
    out = _direct_attention_call(case, entry, num_splits=2)
    ref = _attention_reference(case)
    assert torch.isfinite(ref).all() and ref.abs().max() > 0.5
    torch.testing.assert_close(out.float().cpu(), ref, atol=4e-2, rtol=3e-2)


@pytest.mark.parametrize("entry", ["run", "run_scalar"])
def test_attention_splitk_preserves_weight_with_large_score_offset(entry):
    case = _make_attention_case(
        torch.bfloat16,
        torch.bfloat16,
        torch.bfloat16,
        "zero",
        layout="vllm",
        rows=1,
        q_heads=1,
        kv_heads=1,
        topk=33,
        valid_counts=[33],
        seed=44,
    )
    case["q"].zero_()
    case["k_cache"].zero_()
    case["v_cache"].zero_()
    case["gate"].zero_()
    case["block_table"].zero_()
    case["q"][..., 0] = 65536.0
    case["k_cache"][0, :33, 0, 0] = 65536.0
    case["v_cache"][0, 32, 0, 0] = 2.0
    case["logical_indices"].zero_()
    case["logical_indices"][0, :33] = torch.arange(
        33, dtype=torch.int32, device=_DEVICE
    )
    case["logical_indices"][0, 33] = 33

    out_single = _direct_attention_call(case, entry, num_splits=1)
    out_split = _direct_attention_call(case, entry, num_splits=2)
    expected = torch.zeros_like(out_split.float().cpu())
    # Uniform softmax over 33 tokens, only the last V is 2, and the zero gate
    # contributes sigmoid(0) = 0.5.
    expected[0, 0, 0] = (2.0 / 33.0) * 0.5
    torch.testing.assert_close(out_split.float().cpu(), expected, atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(
        out_split.float().cpu(),
        out_single.float().cpu(),
        atol=2e-3,
        rtol=2e-3,
    )


@pytest.mark.parametrize("entry", ["run", "run_scalar"])
@pytest.mark.parametrize("num_splits", [1, 2])
@pytest.mark.parametrize("q_dtype", [torch.float16, torch.bfloat16])
def test_attention_large_magnitude_inputs_accumulate_in_float32(
    entry, num_splits, q_dtype
):
    case = _make_attention_case(
        q_dtype,
        q_dtype,
        q_dtype,
        "zero",
        layout="vllm",
        rows=1,
        q_heads=1,
        kv_heads=1,
        topk=33,
        page_size=64,
        table_width=1,
        num_blocks=1,
        valid_counts=[33],
        seed=121,
    )
    case["q"].fill_(128.0)
    case["k_cache"].fill_(128.0)
    case["v_cache"].zero_()
    # Vary one K dimension so the softmax is non-uniform and give each
    # selected V a distinct value.
    case["k_cache"][0, :33, 0, 0] = torch.linspace(
        127.0, 129.0, 33, dtype=q_dtype, device=_DEVICE
    )
    case["v_cache"][0, :33, 0, 0] = torch.linspace(
        -1.0, 1.0, 33, dtype=q_dtype, device=_DEVICE
    )
    case["gate"].fill_(1.0)
    case["block_table"].zero_()
    case["logical_indices"].zero_()
    case["logical_indices"][0, :33] = torch.arange(
        33, dtype=torch.int32, device=_DEVICE
    )
    case["logical_indices"][0, 33] = 33

    # A float16 accumulator would overflow: 128 * 128 * 256 > 65504.
    raw_dot = 128.0 * 128.0 * case["head_dim"]
    assert raw_dot > torch.finfo(torch.float16).max
    ref = _attention_reference(case)
    assert torch.isfinite(ref).all()
    out = _direct_attention_call(case, entry, num_splits=num_splits)
    torch.cuda.synchronize()
    assert torch.isfinite(out).all()
    _attention_close(out.float().cpu(), ref, q_dtype)


@pytest.mark.parametrize("entry", ["run", "run_scalar"])
def test_attention_fp8_value_scale_applied_after_split_merge(entry):
    case = _make_attention_case(
        torch.float8_e4m3fn,
        torch.float8_e4m3fn,
        torch.bfloat16,
        "zero",
        layout="vllm",
        rows=1,
        q_heads=1,
        kv_heads=1,
        topk=33,
        valid_counts=[33],
        k_scale=1.0,
        v_scale=1.0e36,
        seed=45,
    )
    case["gate"].zero_()
    case["block_table"].zero_()
    case["logical_indices"].zero_()
    case["logical_indices"][0, :33] = torch.arange(
        33, dtype=torch.int32, device=_DEVICE
    )
    case["logical_indices"][0, 33] = 33
    case["v_cache"][0, 32, 0, 0] = torch.tensor(
        448.0, dtype=torch.float8_e4m3fn, device=_DEVICE
    )
    ref = _attention_reference(case)
    out_single = _direct_attention_call(case, entry, num_splits=1)
    out_split = _direct_attention_call(case, entry, num_splits=2)
    assert torch.isfinite(out_single).all()
    assert torch.isfinite(out_split).all()
    _attention_close(out_split.float().cpu(), ref, torch.bfloat16)
    torch.testing.assert_close(
        out_split.float().cpu(),
        out_single.float().cpu(),
        atol=1e-2,
        rtol=3e-2,
    )


@pytest.mark.parametrize("num_splits", [1, 2, 3, 5, 7, 65, 128])
def test_attention_explicit_split_k(num_splits):
    case = _make_attention_case(
        torch.float8_e4m3fn,
        torch.float8_e4m3fn,
        torch.float16,
        "random",
        layout="vllm",
        rows=2,
        q_heads=8,
        kv_heads=1,
        topk=137,
        valid_counts=[137, 64],
        k_scale=0.75,
        v_scale=1.75,
        seed=31,
    )
    if num_splits > 1:
        _require_splitk_allocator()
    case["out"].zero_()
    ref = _attention_reference(case)
    mod = get_qsa_native_module()
    mod.run(
        case["q"],
        case["k_cache"],
        case["v_cache"],
        case["logical_indices"],
        case["block_table"],
        case["token_to_req"],
        case["gate"],
        case["out"],
        case["k_scale"] * math.log2(math.e) / math.sqrt(case["head_dim"]),
        case["v_scale"],
        1,
        1,
        0,
        num_splits,
    )
    torch.cuda.synchronize()
    _attention_close(case["out"].float().cpu(), ref, torch.float16)


@pytest.mark.parametrize("num_splits", [1, 2, 3, 5, 7, 65, 128])
def test_attention_bfloat16_explicit_split_k(num_splits):
    case = _make_attention_case(
        torch.bfloat16,
        torch.bfloat16,
        torch.bfloat16,
        "random",
        layout="vllm",
        rows=2,
        q_heads=8,
        kv_heads=1,
        topk=137,
        valid_counts=[137, 64],
        seed=31,
    )
    if num_splits > 1:
        _require_splitk_allocator()
    case["out"].zero_()
    ref = _attention_reference(case)
    mod = get_qsa_native_module()
    mod.run(
        case["q"],
        case["k_cache"],
        case["v_cache"],
        case["logical_indices"],
        case["block_table"],
        case["token_to_req"],
        case["gate"],
        case["out"],
        math.log2(math.e) / math.sqrt(case["head_dim"]),
        1.0,
        2,
        2,
        1,
        num_splits,
    )
    torch.cuda.synchronize()
    _attention_close(case["out"].float().cpu(), ref, torch.bfloat16)


@pytest.mark.parametrize(
    "q_dtype,kv_dtype,out_dtype",
    [
        (torch.float8_e4m3fn, torch.float8_e4m3fn, torch.float16),
        (torch.bfloat16, torch.bfloat16, torch.bfloat16),
        (torch.float8_e4m3fn, torch.bfloat16, torch.bfloat16),
    ],
)
def test_attention_cuda_graph_replay(q_dtype, kv_dtype, out_dtype):
    case = _make_attention_case(
        q_dtype,
        kv_dtype,
        out_dtype,
        "discrete",
        layout="vllm",
        rows=2,
        q_heads=8,
        kv_heads=1,
        topk=137,
        valid_counts=[137, 90],
        seed=37,
    )

    def run():
        return _call_attention(case)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        expected = run().clone()
    torch.cuda.current_stream().wait_stream(stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = run()
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(captured, expected)

    li = case["logical_indices"]
    saved = li.clone()
    li.fill_(-1)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.count_nonzero(captured) == 0

    li.copy_(saved)
    li[:, case["topk"]] = torch.tensor([33, 17], dtype=torch.int32, device=_DEVICE)
    ref = _attention_reference(case)
    graph.replay()
    torch.cuda.synchronize()
    _attention_close(captured.float().cpu(), ref, out_dtype)


def test_attention_invalid_inputs():
    case = _make_attention_case(
        torch.float8_e4m3fn,
        torch.float8_e4m3fn,
        torch.float16,
        "discrete",
        rows=1,
        q_heads=8,
        kv_heads=1,
        topk=17,
        valid_counts=[17],
        seed=43,
    )
    with pytest.raises(ValueError, match="head_dim"):
        bad = dict(case)
        bad["q"] = torch.zeros(1, 8, 128, dtype=torch.float8_e4m3fn, device=_DEVICE)
        _call_attention(bad)
    with pytest.raises(ValueError, match="float16, bfloat16 or float8_e4m3fn"):
        bad = dict(case)
        bad["q"] = torch.zeros(1, 8, 256, dtype=torch.float32, device=_DEVICE)
        _call_attention(bad)
    with pytest.raises(ValueError, match="stride"):
        bad = dict(case)
        bad["v_cache"] = torch.zeros_like(case["v_cache"])
        _call_attention(bad)
    with pytest.raises(ValueError, match="output_gate"):
        bad = dict(case)
        bad["gate"] = torch.zeros(1, 8, 256, dtype=torch.float32, device=_DEVICE)
        _call_attention(bad)
    with pytest.raises(ValueError, match="at least one KV head"):
        bad = dict(case)
        bad["k_cache"] = torch.empty(
            case["num_blocks"],
            case["page_size"],
            0,
            256,
            dtype=torch.float8_e4m3fn,
            device=_DEVICE,
        )
        bad["v_cache"] = torch.empty_like(bad["k_cache"])
        _call_attention(bad)
    with pytest.raises(ValueError, match="must not be empty"):
        bad = dict(case)
        bad["k_cache"] = torch.empty(
            0,
            case["page_size"],
            1,
            256,
            dtype=torch.float8_e4m3fn,
            device=_DEVICE,
        )
        bad["v_cache"] = torch.empty_like(bad["k_cache"])
        _call_attention(bad)
    with pytest.raises(ValueError, match="must not be empty"):
        bad = dict(case)
        bad["k_cache"] = torch.empty(
            case["num_blocks"],
            0,
            1,
            256,
            dtype=torch.float8_e4m3fn,
            device=_DEVICE,
        )
        bad["v_cache"] = torch.empty_like(bad["k_cache"])
        _call_attention(bad)


@pytest.mark.parametrize("entry", ["run", "run_scalar"])
@pytest.mark.parametrize(
    "q_dtype,kv_dtype,out_dtype",
    [
        (torch.float16, torch.float16, torch.float16),
        (torch.float8_e4m3fn, torch.float8_e4m3fn, torch.float16),
        (torch.bfloat16, torch.bfloat16, torch.bfloat16),
    ],
)
def test_attention_distinct_k_and_v_strides(entry, q_dtype, kv_dtype, out_dtype):
    case = _make_attention_case(
        q_dtype,
        kv_dtype,
        out_dtype,
        "discrete",
        layout="vllm",
        rows=2,
        q_heads=8,
        kv_heads=1,
        topk=65,
        valid_counts=[65, 32],
        seed=116,
    )
    v_cache = case["v_cache"].contiguous()
    assert v_cache.stride() != case["k_cache"].stride()
    out = _direct_attention_call(
        case, entry, v_cache=v_cache, num_splits=1 if entry == "run" else 2
    )
    torch.cuda.synchronize()
    _attention_close(out.float().cpu(), _attention_reference(case), out_dtype)


@pytest.mark.parametrize("num_splits", [1, 3])
@pytest.mark.parametrize(
    "q_dtype,kv_dtype,out_dtype",
    [
        (torch.float16, torch.float16, torch.float16),
        (torch.float8_e4m3fn, torch.float8_e4m3fn, torch.float16),
        (torch.bfloat16, torch.bfloat16, torch.bfloat16),
    ],
)
def test_attention_forced_scalar_matches_reference(
    q_dtype, kv_dtype, out_dtype, num_splits
):
    case = _make_attention_case(
        q_dtype,
        kv_dtype,
        out_dtype,
        "discrete",
        layout="vllm",
        rows=2,
        q_heads=8,
        kv_heads=1,
        topk=137,
        valid_counts=[137, 64],
        seed=117,
    )
    out = _direct_attention_call(case, "run_scalar", num_splits=num_splits)
    torch.cuda.synchronize()
    _attention_close(out.float().cpu(), _attention_reference(case), out_dtype)


# ---------------------------------------------------------------------------
# Paged MQA indexer tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kind",
    [
        "random",
        "uniform",
        "discrete",
        "zero",
        "constant",
        "ramp",
        "alternating",
        "onehot_q",
    ],
)
@pytest.mark.parametrize(
    "q_dtype", [torch.float16, torch.float8_e4m3fn, torch.bfloat16]
)
def test_indexer_distributions(kind, q_dtype):
    visible = [0, 17, 128, 200, 1, 15]
    case = _make_indexer_case(
        q_dtype,
        kind,
        kv_dtype=(torch.float16 if q_dtype == torch.float8_e4m3fn else q_dtype),
        num_requests=2,
        decode_query_len=3,
        heads=4,
        visible=visible,
        seed=53,
    )
    qsa_paged_mqa_logits(
        case["q"],
        case["k_cache"],
        case["page_table"],
        case["visible"],
        case["logits"],
        case["decode_query_len"],
    )
    torch.cuda.synchronize()
    ref = _indexer_reference(case)
    torch.testing.assert_close(case["logits_full"].cpu(), ref, atol=2e-4, rtol=1e-4)


@pytest.mark.parametrize(
    "q_dtype,kv_dtype",
    [
        (torch.float16, torch.float16),
        (torch.bfloat16, torch.bfloat16),
        (torch.float8_e4m3fn, torch.float16),
        (torch.float8_e4m3fn, torch.bfloat16),
    ],
)
def test_indexer_dtype_matrix(q_dtype, kv_dtype):
    case = _make_indexer_case(
        q_dtype,
        "discrete",
        kv_dtype=kv_dtype,
        num_requests=2,
        decode_query_len=3,
        heads=4,
        visible=[0, 17, 128, 200, 1, 15],
        seed=55,
    )
    _call_indexer(case)
    torch.cuda.synchronize()
    ref = _indexer_reference(case)
    torch.testing.assert_close(case["logits_full"].cpu(), ref, atol=2e-4, rtol=1e-4)


@pytest.mark.parametrize(
    "q_dtype,kv_dtype",
    [
        (torch.float16, torch.float16),
        (torch.bfloat16, torch.bfloat16),
        (torch.float8_e4m3fn, torch.float16),
    ],
)
def test_indexer_forced_scalar_matches_reference(q_dtype, kv_dtype):
    case = _make_indexer_case(
        q_dtype,
        "discrete",
        kv_dtype=kv_dtype,
        page_table_slice=True,
        logits_padding=3,
        num_requests=2,
        decode_query_len=3,
        heads=4,
        visible=[0, 17, 128, 200, 1, 15],
        seed=56,
    )
    _direct_indexer_call(case, "logits_scalar")
    ref = _indexer_reference(case)
    torch.testing.assert_close(case["logits_full"].cpu(), ref, atol=2e-4, rtol=1e-4)


@pytest.mark.parametrize("entry", ["logits", "logits_scalar"])
@pytest.mark.parametrize("q_dtype", [torch.float16, torch.bfloat16])
def test_indexer_large_magnitude_inputs_accumulate_in_float32(entry, q_dtype):
    case = _make_indexer_case(
        q_dtype,
        "zero",
        kv_dtype=q_dtype,
        logits_padding=3,
        num_requests=1,
        decode_query_len=2,
        heads=4,
        page_size=16,
        table_width=2,
        num_blocks=2,
        visible=[32, 17],
        seed=122,
    )
    case["q"].fill_(128.0)
    case["k_cache"].fill_(128.0)

    # A float16 accumulator would overflow: 128 * 128 * 128 > 65504.
    raw_dot = 128.0 * 128.0 * case["head_dim"]
    assert raw_dot > torch.finfo(torch.float16).max
    ref = _indexer_reference(case)
    assert torch.isfinite(ref[0, :32]).all()
    assert ref[0, :32].abs().max() > torch.finfo(torch.float16).max
    out = _direct_indexer_call(case, entry)
    torch.testing.assert_close(out.cpu(), ref, atol=2e-4, rtol=1e-4)


def test_indexer_fp8_all_finite_codes():
    case = _make_indexer_case(
        torch.float8_e4m3fn,
        "fp8_codes",
        num_requests=2,
        decode_query_len=2,
        heads=4,
        k_kind="random",
        seed=59,
    )
    qsa_paged_mqa_logits(
        case["q"],
        case["k_cache"],
        case["page_table"],
        case["visible"],
        case["logits"],
        case["decode_query_len"],
    )
    torch.cuda.synchronize()
    ref = _indexer_reference(case)
    torch.testing.assert_close(case["logits_full"].cpu(), ref, atol=1e-2, rtol=1e-4)


def test_indexer_fp8_nan_codes_matches_scalar():
    case = _make_indexer_case(
        torch.float8_e4m3fn,
        "fp8_nan_codes",
        kv_dtype=torch.float16,
        num_requests=2,
        decode_query_len=2,
        heads=4,
        k_kind="random",
        logits_padding=3,
        seed=60,
    )
    tensor_out = _direct_indexer_call(case, "logits").clone()
    scalar_out = _direct_indexer_call(case, "logits_scalar").clone()
    torch.testing.assert_close(
        tensor_out.cpu(), scalar_out.cpu(), atol=1e-2, rtol=1e-4, equal_nan=True
    )


@pytest.mark.parametrize("heads", [1, 2, 4, 7, 8])
@pytest.mark.parametrize("decode_query_len", [1, 2, 3])
def test_indexer_heads_and_decode_query_len(heads, decode_query_len):
    case = _make_indexer_case(
        torch.float16,
        "discrete",
        num_requests=2,
        decode_query_len=decode_query_len,
        heads=heads,
        seed=61,
    )
    _call_indexer(case)
    torch.cuda.synchronize()
    ref = _indexer_reference(case)
    torch.testing.assert_close(case["logits_full"].cpu(), ref, atol=2e-4, rtol=1e-4)


@pytest.mark.parametrize("heads", [1, 4, 8])
@pytest.mark.parametrize("decode_query_len", [1, 3])
def test_indexer_bfloat16_heads_and_decode_query_len(heads, decode_query_len):
    case = _make_indexer_case(
        torch.bfloat16,
        "discrete",
        kv_dtype=torch.bfloat16,
        num_requests=2,
        decode_query_len=decode_query_len,
        heads=heads,
        seed=61,
    )
    _call_indexer(case)
    torch.cuda.synchronize()
    ref = _indexer_reference(case)
    torch.testing.assert_close(case["logits_full"].cpu(), ref, atol=2e-4, rtol=1e-4)


@pytest.mark.parametrize(
    "q_dtype,kv_dtype",
    [
        (torch.float8_e4m3fn, torch.float16),
        (torch.bfloat16, torch.bfloat16),
        (torch.float8_e4m3fn, torch.bfloat16),
    ],
)
def test_indexer_strided_layouts(q_dtype, kv_dtype):
    case = _make_indexer_case(
        q_dtype,
        "discrete",
        kv_dtype=kv_dtype,
        layout="padded_dim",
        q_strided=True,
        page_table_slice=True,
        logits_padding=7,
        num_requests=2,
        decode_query_len=3,
        heads=4,
        page_size=16,
        table_width=8,
        visible=[0, 17, 128, 65, 1, 33],
        seed=67,
    )
    assert not case["q"].is_contiguous()
    assert not case["k_cache"].is_contiguous()
    assert not case["page_table"].is_contiguous()
    assert not case["logits"].is_contiguous()
    _call_indexer(case)
    torch.cuda.synchronize()
    ref = _indexer_reference(case)
    torch.testing.assert_close(case["logits_full"].cpu(), ref, atol=2e-4, rtol=1e-4)


@pytest.mark.parametrize("page_size", [16, 32, 64])
@pytest.mark.parametrize(
    "q_dtype,kv_dtype",
    [(torch.float16, torch.float16), (torch.bfloat16, torch.bfloat16)],
)
def test_indexer_page_sizes_and_visible_boundaries(page_size, q_dtype, kv_dtype):
    visible = [0, 1, page_size - 1, page_size, page_size + 1, 2 * page_size]
    case = _make_indexer_case(
        q_dtype,
        "ramp",
        kv_dtype=kv_dtype,
        num_requests=2,
        decode_query_len=3,
        heads=4,
        page_size=page_size,
        table_width=4,
        visible=visible,
        seed=71,
    )
    _call_indexer(case)
    torch.cuda.synchronize()
    ref = _indexer_reference(case)
    torch.testing.assert_close(case["logits_full"].cpu(), ref, atol=2e-4, rtol=1e-4)
    # The last columns stay untouched for the shorter visible ranges.
    assert torch.all(case["logits_full"][:, -1] == _SENTINEL)


@pytest.mark.parametrize(
    "q_dtype,kv_dtype",
    [(torch.float16, torch.float16), (torch.bfloat16, torch.bfloat16)],
)
def test_indexer_invalid_page_table_entries(q_dtype, kv_dtype):
    case = _make_indexer_case(
        q_dtype,
        "discrete",
        kv_dtype=kv_dtype,
        num_requests=2,
        decode_query_len=2,
        heads=4,
        visible=[128, 100, 64, 33],
        seed=73,
    )
    pt = case["page_table"]
    pt[0, 0] = -1
    pt[0, 1] = case["num_blocks"]
    pt[1, 3] = -5
    _call_indexer(case)
    torch.cuda.synchronize()
    ref = _indexer_reference(case)
    torch.testing.assert_close(case["logits_full"].cpu(), ref, atol=2e-4, rtol=1e-4)


@pytest.mark.parametrize("entry", ["logits", "logits_scalar"])
@pytest.mark.parametrize("role", ["q", "k_cache"])
@pytest.mark.parametrize(
    "q_dtype,kv_dtype",
    [
        (torch.float16, torch.float16),
        (torch.bfloat16, torch.bfloat16),
        (torch.float8_e4m3fn, torch.float16),
    ],
)
def test_indexer_nan_propagates_to_reference(entry, role, q_dtype, kv_dtype):
    case = _make_indexer_case(
        q_dtype,
        "discrete",
        kv_dtype=kv_dtype,
        num_requests=2,
        decode_query_len=2,
        heads=4,
        visible=[128, 100, 64, 33],
        seed=85,
    )
    case["page_table"][0, 0] = -1
    tensor = case[role]
    if tensor.dtype == torch.float8_e4m3fn:
        tensor.view(torch.uint8).fill_(0x7F)
    else:
        tensor.fill_(float("nan"))
    _direct_indexer_call(case, entry)
    ref = _indexer_reference(case)
    torch.testing.assert_close(
        case["logits_full"].cpu(), ref, atol=1e-2, rtol=1e-4, equal_nan=True
    )


@pytest.mark.parametrize(
    "q_dtype,kv_dtype",
    [
        (torch.float16, torch.float16),
        (torch.bfloat16, torch.bfloat16),
        (torch.float8_e4m3fn, torch.bfloat16),
    ],
)
def test_indexer_cuda_graph_replay(q_dtype, kv_dtype):
    case = _make_indexer_case(
        q_dtype,
        "discrete",
        kv_dtype=kv_dtype,
        num_requests=2,
        decode_query_len=2,
        heads=4,
        visible=[128, 70, 128, 40],
        seed=79,
    )
    qsa_paged_mqa_logits(
        case["q"],
        case["k_cache"],
        case["page_table"],
        case["visible"],
        case["logits"],
        case["decode_query_len"],
    )
    torch.cuda.synchronize()
    expected = case["logits_full"].clone()

    def run():
        return qsa_paged_mqa_logits(
            case["q"],
            case["k_cache"],
            case["page_table"],
            case["visible"],
            case["logits"],
            case["decode_query_len"],
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = run()
    torch.cuda.current_stream().wait_stream(stream)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(captured, expected)

    saved_pt = case["page_table"].clone()
    case["page_table"].copy_(saved_pt.flip(0))
    case["visible"].copy_(
        torch.tensor([55, 128, 3, 90], dtype=torch.int32, device=_DEVICE)
    )
    case["logits_full"].fill_(_SENTINEL)
    ref = _indexer_reference(case)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(case["logits_full"].cpu(), ref, atol=2e-4, rtol=1e-4)


@pytest.mark.parametrize(
    "q_dtype,kv_dtype",
    [(torch.float16, torch.float16), (torch.bfloat16, torch.bfloat16)],
)
@pytest.mark.parametrize("entry", ["logits", "logits_scalar"])
def test_decode_indexer_masks_padded_heads_for_infinite_keys(q_dtype, kv_dtype, entry):
    case = _make_indexer_case(
        q_dtype,
        "zero",
        kv_dtype=kv_dtype,
        num_requests=1,
        decode_query_len=1,
        heads=1,
        page_size=16,
        table_width=1,
        num_blocks=1,
        visible=[16],
        seed=84,
    )
    case["q"].zero_()
    case["k_cache"].zero_()
    case["q"][..., 0] = 1.0
    case["k_cache"][0, 0, 0, 0] = float("-inf")
    _direct_indexer_call(case, entry)
    ref = _indexer_reference(case)
    torch.testing.assert_close(case["logits_full"].cpu(), ref, atol=2e-4, rtol=1e-4)


def test_indexer_invalid_inputs():
    case = _make_indexer_case(
        torch.float16,
        "discrete",
        num_requests=1,
        decode_query_len=1,
        heads=4,
        seed=83,
    )
    with pytest.raises(ValueError, match="float16, bfloat16 or float8_e4m3fn"):
        bad = dict(case)
        bad["q"] = torch.zeros_like(case["q"], dtype=torch.float32)
        qsa_paged_mqa_logits(
            bad["q"],
            bad["k_cache"],
            bad["page_table"],
            bad["visible"],
            bad["logits"],
            bad["decode_query_len"],
        )
    with pytest.raises(ValueError, match="k_cache must be float16 or bfloat16"):
        bad = dict(case)
        bad["k_cache"] = torch.zeros_like(case["k_cache"], dtype=torch.float8_e4m3fn)
        qsa_paged_mqa_logits(
            bad["q"],
            bad["k_cache"],
            bad["page_table"],
            bad["visible"],
            bad["logits"],
            bad["decode_query_len"],
        )
    with pytest.raises(ValueError, match="num_heads"):
        bad = dict(case)
        bad["q"] = torch.zeros(1, 9, 128, dtype=torch.float16, device=_DEVICE)
        qsa_paged_mqa_logits(
            bad["q"],
            bad["k_cache"],
            bad["page_table"],
            bad["visible"],
            bad["logits"],
            bad["decode_query_len"],
        )
    with pytest.raises(ValueError, match="decode_query_len"):
        qsa_paged_mqa_logits(
            case["q"],
            case["k_cache"],
            case["page_table"],
            case["visible"],
            case["logits"],
            2,
        )
    for bad_len in (1.0, True):
        with pytest.raises(ValueError, match="decode_query_len must be an integer"):
            qsa_paged_mqa_logits(
                case["q"],
                case["k_cache"],
                case["page_table"],
                case["visible"],
                case["logits"],
                bad_len,
            )
    with pytest.raises(ValueError, match="page_table"):
        qsa_paged_mqa_logits(
            case["q"],
            case["k_cache"],
            torch.empty(1, 0, dtype=torch.int32, device=_DEVICE),
            case["visible"],
            case["logits"],
            case["decode_query_len"],
        )
    for bad_cache in (
        torch.empty(0, 16, 1, 128, dtype=torch.float16, device=_DEVICE),
        torch.empty(16, 0, 1, 128, dtype=torch.float16, device=_DEVICE),
    ):
        with pytest.raises(ValueError, match="must not be empty"):
            qsa_paged_mqa_logits(
                case["q"],
                bad_cache,
                case["page_table"],
                case["visible"],
                case["logits"],
                case["decode_query_len"],
            )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_decode_indexer_handles_grid_y_overflow(dtype):
    page_size = 16
    table_width = 262_141
    columns = table_width * page_size
    assert math.ceil(columns / 64) > 65535
    q = torch.ones(1, 1, 128, dtype=dtype, device=_DEVICE)
    k_cache = torch.zeros(1, page_size, 1, 128, dtype=dtype, device=_DEVICE)
    page_table = torch.zeros(1, table_width, dtype=torch.int32, device=_DEVICE)
    visible = torch.full((1,), columns, dtype=torch.int32, device=_DEVICE)
    logits = torch.full((1, columns), _SENTINEL, dtype=torch.float32, device=_DEVICE)
    qsa_paged_mqa_logits(q, k_cache, page_table, visible, logits, 1)
    torch.cuda.synchronize()
    assert torch.all(logits == 0.0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_prefill_indexer_handles_grid_z_overflow(dtype):
    page_size = 16
    table_width = 262_145
    columns = table_width * page_size
    assert math.ceil(columns / 64) > 65535
    q = torch.ones(1, 1, 128, dtype=dtype, device=_DEVICE)
    k_cache = torch.zeros(1, page_size, 1, 128, dtype=dtype, device=_DEVICE)
    page_table = torch.zeros(1, table_width, dtype=torch.int32, device=_DEVICE)
    query_start_loc = torch.tensor([0, 1], dtype=torch.int32, device=_DEVICE)
    visible = torch.full((1,), columns, dtype=torch.int32, device=_DEVICE)
    logits = torch.full((1, columns), _SENTINEL, dtype=torch.float32, device=_DEVICE)
    qsa_paged_mqa_prefill_logits(
        q, k_cache, page_table, query_start_loc, visible, logits, 1, 0, 1
    )
    torch.cuda.synchronize()
    assert torch.all(logits == 0.0)


# ---------------------------------------------------------------------------
# FlashInfer public entry points
# ---------------------------------------------------------------------------


def test_public_flashinfer_sparse_attention_route():
    case = _make_attention_case(
        torch.float8_e4m3fn,
        torch.float8_e4m3fn,
        torch.float16,
        "discrete",
        layout="vllm",
        rows=2,
        q_heads=8,
        kv_heads=1,
        topk=65,
        valid_counts=[65, 41],
        seed=89,
    )
    out = flashinfer.qsa_sparse_paged_attention(
        case["q"],
        case["k_cache"],
        case["v_cache"],
        case["logical_indices"],
        case["block_table"],
        case["token_to_req"],
        False,
        k_scale=case["k_scale"],
        v_scale=case["v_scale"],
        output_gate=case["gate"],
    )
    torch.cuda.synchronize()
    assert out.shape == case["q"].shape and out.dtype == torch.float16
    ref = _attention_reference(case)
    _attention_close(out.float().cpu(), ref, torch.float16)


def test_public_flashinfer_indexer_export():
    case = _make_indexer_case(
        torch.float16,
        "discrete",
        num_requests=2,
        decode_query_len=2,
        heads=4,
        seed=97,
    )
    out = flashinfer.qsa_paged_mqa_logits(
        case["q"],
        case["k_cache"],
        case["page_table"],
        case["visible"],
        case["logits"].clone(),
        case["decode_query_len"],
    )
    torch.cuda.synchronize()
    ref = _indexer_reference(case)
    torch.testing.assert_close(out.cpu(), ref, atol=2e-4, rtol=1e-4)


# ---------------------------------------------------------------------------
# API contract, routing, capability and AOT tests added for upstream
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "q_dtype,kv_dtype,out_dtype",
    [
        (torch.float16, torch.float16, torch.float16),
        (torch.bfloat16, torch.bfloat16, torch.bfloat16),
        (torch.float8_e4m3fn, torch.float8_e4m3fn, torch.bfloat16),
        (torch.float8_e4m3fn, torch.float8_e4m3fn, torch.float16),
    ],
)
def test_attention_default_out_dtype_follows_gate(q_dtype, kv_dtype, out_dtype):
    case = _make_attention_case(
        q_dtype,
        kv_dtype,
        out_dtype,
        "discrete",
        layout="vllm",
        rows=2,
        q_heads=8,
        kv_heads=1,
        topk=65,
        valid_counts=[65, 41],
        seed=101,
    )
    out = qsa_sparse_paged_attention(
        case["q"],
        case["k_cache"],
        case["v_cache"],
        case["logical_indices"],
        case["block_table"],
        case["token_to_req"],
        k_scale=case["k_scale"],
        v_scale=case["v_scale"],
        output_gate=case["gate"],
    )
    torch.cuda.synchronize()
    assert out.shape == case["q"].shape
    assert out.dtype == out_dtype
    ref = _attention_reference(case)
    _attention_close(out.float().cpu(), ref, out_dtype)


@pytest.mark.parametrize(
    "gate_dtype,bad_out_dtype",
    [
        (torch.float16, torch.float32),
        (torch.bfloat16, torch.float32),
        (torch.float16, torch.bfloat16),
        (torch.bfloat16, torch.float16),
    ],
)
def test_attention_out_must_match_gate_dtype(gate_dtype, bad_out_dtype):
    case = _make_attention_case(
        gate_dtype,
        gate_dtype,
        gate_dtype,
        "discrete",
        rows=2,
        q_heads=8,
        kv_heads=1,
        topk=17,
        valid_counts=[17, 17],
        seed=103,
    )
    bad_out = torch.empty_like(case["out"], dtype=bad_out_dtype)
    with pytest.raises(ValueError, match="out must match"):
        _call_attention(case, out=bad_out)


def test_attention_rejects_invalid_gate_dtype():
    case = _make_attention_case(
        torch.float16,
        torch.float16,
        torch.float16,
        "discrete",
        rows=2,
        q_heads=8,
        kv_heads=1,
        topk=17,
        valid_counts=[17, 17],
        seed=105,
    )
    with pytest.raises(ValueError, match="output_gate"):
        _call_attention(case, out=case["out"], gate_override=case["gate"].float())


@pytest.mark.parametrize(
    "q_dtype,kv_dtype",
    [(torch.float16, torch.bfloat16), (torch.bfloat16, torch.float16)],
)
def test_mixed_float16_bfloat16_inputs_are_rejected(q_dtype, kv_dtype):
    attn = _make_attention_case(
        q_dtype,
        kv_dtype,
        q_dtype,
        "discrete",
        rows=1,
        q_heads=8,
        kv_heads=1,
        topk=17,
        valid_counts=[17],
        seed=104,
    )
    with pytest.raises(ValueError, match="unsupported input dtype combination"):
        _call_attention(attn)
    idx = _make_indexer_case(
        q_dtype,
        "discrete",
        kv_dtype=kv_dtype,
        num_requests=1,
        decode_query_len=1,
        seed=104,
    )
    with pytest.raises(ValueError, match="unsupported input dtype combination"):
        _call_indexer(idx)
    pf = _make_prefill_case(
        q_dtype,
        "discrete",
        kv_dtype=kv_dtype,
        query_lens=(1,),
        seed=104,
    )
    with pytest.raises(ValueError, match="unsupported input dtype combination"):
        _call_prefill(pf)


def test_attention_rejects_misaligned_q_and_cache():
    case = _make_attention_case(
        torch.float16,
        torch.float16,
        torch.float16,
        "discrete",
        rows=2,
        q_heads=8,
        kv_heads=1,
        topk=17,
        valid_counts=[17, 17],
        seed=107,
    )
    q_flat = torch.empty(case["q"].numel() + 1, dtype=torch.float16, device=_DEVICE)
    bad_q = q_flat[1:].view(case["q"].shape)
    with pytest.raises(ValueError, match="aligned"):
        qsa_sparse_paged_attention(
            bad_q,
            case["k_cache"],
            case["v_cache"],
            case["logical_indices"],
            case["block_table"],
            case["token_to_req"],
            k_scale=case["k_scale"],
            v_scale=case["v_scale"],
            output_gate=case["gate"],
        )
    kv_flat = torch.empty(
        case["k_cache"].numel() + 1, dtype=torch.float16, device=_DEVICE
    )
    bad_k = kv_flat[1:].view(case["k_cache"].shape)
    bad_v = kv_flat[1 : 1 + case["v_cache"].numel()].view(case["v_cache"].shape)
    with pytest.raises(ValueError, match="aligned"):
        qsa_sparse_paged_attention(
            case["q"],
            bad_k,
            bad_v,
            case["logical_indices"],
            case["block_table"],
            case["token_to_req"],
            k_scale=case["k_scale"],
            v_scale=case["v_scale"],
            output_gate=case["gate"],
        )


def test_native_layout_constants_are_single_sourced():
    module = get_qsa_native_module()
    assert int(module.attn_tile_tokens()) == 32
    assert int(module.attn_smem_bytes(0)) == 26656
    assert int(module.attn_smem_bytes(1)) == 18464
    assert int(module.attn_smem_bytes(2)) == 26656
    assert int(module.attn_smem_bytes(3)) == 0
    props = torch.cuda.get_device_properties(_DEVICE)
    for kv_format, smem_bytes in ((0, 26656), (1, 18464), (2, 26656)):
        ctas_per_sm = max(
            1, min(4, props.shared_memory_per_multiprocessor // smem_bytes)
        )
        for rows, kv_heads, num_tiles in ((1, 1, 5), (4, 2, 64), (1024, 8, 64)):
            work = max(1, rows * kv_heads)
            splits = min(
                num_tiles,
                max(1, ctas_per_sm * props.multi_processor_count // work),
            )
            splits = min(splits, qsa_native_mod._MAX_SPLITS)
            expected = math.ceil(num_tiles / math.ceil(num_tiles / splits))
            assert (
                qsa_native_mod._native_num_splits(
                    rows, kv_heads, num_tiles, kv_format, _DEVICE
                )
                == expected
            )


@pytest.mark.parametrize(
    "capability,q_dtype,kv_dtype,gate_dtype,expected",
    [
        ((7, 5), torch.bfloat16, torch.uint8, torch.bfloat16, False),
        ((7, 5), torch.float16, torch.uint8, torch.float16, False),
        ((7, 5), torch.bfloat16, torch.bfloat16, torch.bfloat16, True),
        ((7, 5), torch.float16, torch.float16, torch.float16, True),
        ((7, 5), torch.float8_e4m3fn, torch.float8_e4m3fn, torch.float16, True),
        ((8, 0), torch.bfloat16, torch.uint8, torch.bfloat16, False),
        ((8, 0), torch.bfloat16, torch.bfloat16, torch.bfloat16, False),
        ((8, 0), torch.float8_e4m3fn, torch.float8_e4m3fn, torch.bfloat16, True),
        ((8, 6), torch.float16, torch.float16, torch.float16, True),
        ((8, 0), torch.float32, torch.float16, torch.bfloat16, False),
        ((8, 0), torch.bfloat16, torch.float16, torch.float32, False),
        ((9, 0), torch.float8_e4m3fn, torch.bfloat16, torch.bfloat16, True),
        ((8, 9), torch.float8_e4m3fn, torch.float8_e4m3fn, torch.float16, True),
        ((9, 0), torch.bfloat16, torch.float8_e4m3fn, torch.bfloat16, False),
        ((9, 0), torch.float16, torch.float8_e4m3fn, torch.float16, True),
        ((10, 0), torch.float16, torch.float16, torch.float16, False),
        ((10, 0), torch.bfloat16, torch.bfloat16, torch.bfloat16, False),
        ((10, 0), torch.bfloat16, torch.uint8, torch.bfloat16, False),
        ((10, 7), torch.float8_e4m3fn, torch.float8_e4m3fn, torch.float16, False),
        ((10, 0), torch.float32, torch.float16, torch.bfloat16, False),
        ((11, 0), torch.float16, torch.float16, torch.float16, False),
        ((11, 0), torch.bfloat16, torch.float8_e4m3fn, torch.bfloat16, False),
        ((12, 0), torch.float16, torch.float16, torch.float16, False),
        ((12, 0), torch.bfloat16, torch.uint8, torch.bfloat16, False),
        ((12, 0), torch.bfloat16, torch.bfloat16, torch.bfloat16, False),
        ((12, 0), torch.float8_e4m3fn, torch.float8_e4m3fn, torch.bfloat16, False),
        ((12, 1), torch.float8_e4m3fn, torch.float16, torch.float16, False),
        ((13, 0), torch.float16, torch.float16, torch.float16, False),
        ((7, 0), torch.float16, torch.float16, torch.float16, False),
        ((7, 2), torch.float16, torch.float16, torch.float16, False),
    ],
)
def test_native_eligibility_matrix(
    monkeypatch, capability, q_dtype, kv_dtype, gate_dtype, expected
):
    monkeypatch.setattr(sparse_mod, "get_compute_capability", lambda device: capability)
    q = torch.empty(1, dtype=q_dtype, device=_DEVICE)
    k_cache = torch.empty(1, dtype=kv_dtype, device=_DEVICE)
    gate = torch.empty(1, dtype=gate_dtype, device=_DEVICE)
    assert sparse_mod._qsa_native_eligible(q, k_cache, gate) is expected


def test_auto_route_sends_float16_cache_to_default_backend(monkeypatch):
    calls = []

    def record(*args, **kwargs):
        calls.append((args, kwargs))
        return "default"

    monkeypatch.setattr(sparse_mod, "_qsa_sparse_paged_attention_default", record)
    t = torch.empty(0, device=_DEVICE)
    k_cache = torch.empty(0, dtype=torch.float16, device=_DEVICE)
    result = sparse_mod.qsa_sparse_paged_attention(
        t, k_cache, k_cache, t, t, t, False, output_gate=t
    )
    assert result == "default"
    assert len(calls) == 1


@pytest.mark.parametrize(
    "q_dtype,kv_dtype,gate_dtype",
    [
        (torch.float16, torch.float8_e4m3fn, torch.float16),
        (torch.float8_e4m3fn, torch.float8_e4m3fn, torch.bfloat16),
        (torch.float8_e4m3fn, torch.float8_e4m3fn, torch.float16),
        (torch.float16, torch.float16, torch.float16),
    ],
)
def test_auto_route_sends_native_only_formats_to_native_backend(
    monkeypatch, q_dtype, kv_dtype, gate_dtype
):
    monkeypatch.setattr(sparse_mod, "get_compute_capability", lambda device: (8, 0))
    calls = []

    def record(*args, **kwargs):
        calls.append((args, kwargs))
        return "native"

    monkeypatch.setattr(qsa_native_mod, "qsa_sparse_paged_attention", record)
    q = torch.empty(1, 6, 256, dtype=q_dtype, device=_DEVICE)
    k_cache = torch.empty(1, 64, 1, 256, dtype=kv_dtype, device=_DEVICE)
    v_cache = torch.empty_like(k_cache)
    logical_indices = torch.full((1, 2052), -1, dtype=torch.int32, device=_DEVICE)
    block_table = torch.zeros(1, 1, dtype=torch.int32, device=_DEVICE)
    token_to_req = torch.zeros(1, dtype=torch.int32, device=_DEVICE)
    output_gate = torch.empty(1, 6, 256, dtype=gate_dtype, device=_DEVICE)
    stats = sparse_mod.qsa_sparse_paged_attention_dispatch_stats
    before = dict(stats)
    result = sparse_mod.qsa_sparse_paged_attention(
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        False,
        output_gate=output_gate,
    )
    assert result == "native"
    assert len(calls) == 1
    assert stats["native"] == before["native"] + 1
    assert stats["specialized"] == before["specialized"]


@pytest.mark.parametrize("capability", [(10, 0), (10, 7), (12, 0), (13, 0)])
def test_auto_route_keeps_native_only_formats_on_default_for_newer_capabilities(
    monkeypatch, capability
):
    monkeypatch.setattr(sparse_mod, "get_compute_capability", lambda device: capability)
    default_calls = []
    native_calls = []

    def record_default(*args, **kwargs):
        default_calls.append((args, kwargs))
        return "default"

    def record_native(*args, **kwargs):
        native_calls.append((args, kwargs))
        return "native"

    monkeypatch.setattr(
        sparse_mod, "_qsa_sparse_paged_attention_default", record_default
    )
    monkeypatch.setattr(qsa_native_mod, "qsa_sparse_paged_attention", record_native)
    q = torch.empty(1, 6, 256, dtype=torch.float16, device=_DEVICE)
    k_cache = torch.empty(1, 64, 1, 256, dtype=torch.float16, device=_DEVICE)
    v_cache = torch.empty_like(k_cache)
    logical_indices = torch.full((1, 2052), -1, dtype=torch.int32, device=_DEVICE)
    block_table = torch.zeros(1, 1, dtype=torch.int32, device=_DEVICE)
    token_to_req = torch.zeros(1, dtype=torch.int32, device=_DEVICE)
    output_gate = torch.empty(1, 6, 256, dtype=torch.float16, device=_DEVICE)
    result = sparse_mod.qsa_sparse_paged_attention(
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        False,
        output_gate=output_gate,
    )
    assert result == "default"
    assert len(default_calls) == 1
    assert not native_calls


def test_native_dispatch_stats_increment_only_on_success():
    case = _make_attention_case(
        torch.float16,
        torch.float16,
        torch.float16,
        "discrete",
        rows=1,
        q_heads=8,
        kv_heads=1,
        topk=17,
        valid_counts=[17],
        seed=115,
    )
    before = sparse_mod.qsa_sparse_paged_attention_dispatch_stats["native"]
    bad_out = torch.empty_like(case["out"], dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="out must match"):
        sparse_mod.qsa_sparse_paged_attention(
            case["q"],
            case["k_cache"],
            case["v_cache"],
            case["logical_indices"],
            case["block_table"],
            case["token_to_req"],
            False,
            out=bad_out,
            k_scale=case["k_scale"],
            v_scale=case["v_scale"],
            output_gate=case["gate"],
            backend="default",
        )
    assert sparse_mod.qsa_sparse_paged_attention_dispatch_stats["native"] == before


@pytest.mark.cpu_only
def test_alignment_ignores_unused_singleton_strides():
    base = torch.empty(256, dtype=torch.float16)
    q = torch.as_strided(base, (1, 1, 256), (3, 13, 1))
    sparse_mod._qsa_check_aligned(q, "q", 8, q.stride())
    qsa_native_mod._check_aligned(q, "q", 8)
    table = torch.as_strided(torch.empty(32, dtype=torch.int32), (2, 1), (4, 3))
    sparse_mod._qsa_check_aligned(table, "block_table", 16, table.stride())
    qsa_native_mod._check_aligned(table, "block_table", 16)
    bad = torch.as_strided(
        torch.empty(600, dtype=torch.float16), (3, 1, 256), (17, 13, 1)
    )
    with pytest.raises(ValueError, match="aligned"):
        sparse_mod._qsa_check_aligned(bad, "q", 8, bad.stride())
    with pytest.raises(ValueError, match="aligned"):
        qsa_native_mod._check_aligned(bad, "q", 8)
    readonly_zero_stride = torch.as_strided(
        torch.empty(2 * 8 * 256, dtype=torch.float16), (3, 8, 256), (0, 256, 1)
    )
    qsa_native_mod._check_aligned(readonly_zero_stride, "q", 8)
    ignored_zero_stride = torch.as_strided(
        torch.empty(8, dtype=torch.float32), (1, 1), (0, 0)
    )
    qsa_native_mod._check_no_aliased_rows(ignored_zero_stride, "out")
    aliased_zero_stride = torch.as_strided(
        torch.empty(8, dtype=torch.float32), (2, 1), (0, 1)
    )
    with pytest.raises(ValueError, match="zero stride"):
        qsa_native_mod._check_no_aliased_rows(aliased_zero_stride, "out")


@pytest.mark.cpu_only
def test_writable_layout_overlap_validation():
    storage = torch.empty(8192, dtype=torch.float32)
    qsa_native_mod._check_no_aliased_rows(
        torch.as_strided(storage, (2, 16), (20, 1)), "logits"
    )
    qsa_native_mod._check_no_aliased_rows(
        torch.as_strided(storage, (2, 2, 256), (640, 320, 1)), "out"
    )
    for shape, strides in (
        ((2, 16), (8, 1)),
        ((2, 1, 256), (128, 256, 1)),
        ((2, 2, 256), (640, 480, 1)),
    ):
        with pytest.raises(ValueError, match="overlap"):
            qsa_native_mod._check_no_aliased_rows(
                torch.as_strided(storage, shape, strides), "output"
            )


def test_public_apis_accept_singleton_last_dim_with_non_unit_stride():
    attn = _make_attention_case(
        torch.float16,
        torch.float16,
        torch.float16,
        "discrete",
        layout="vllm",
        rows=1,
        q_heads=8,
        kv_heads=1,
        topk=17,
        valid_counts=[17],
        seed=106,
    )
    bt_storage = torch.zeros(8, dtype=torch.int32, device=_DEVICE)
    bt_storage[0] = 0
    attn["block_table"] = torch.as_strided(bt_storage, (1, 1), (4, 3))
    attn["table_width"] = 1
    attn["logical_indices"][0, :17] = torch.arange(
        17, dtype=torch.int32, device=_DEVICE
    )
    attn["gate"].zero_()
    _call_attention(attn)
    torch.cuda.synchronize()
    _attention_close(
        attn["out"].float().cpu(), _attention_reference(attn), torch.float16
    )

    idx = _make_indexer_case(
        torch.float16,
        "discrete",
        num_requests=2,
        decode_query_len=1,
        heads=4,
        page_size=1,
        table_width=1,
        num_blocks=1,
        visible=[1, 1],
        seed=107,
    )
    pt_storage = torch.zeros(8, dtype=torch.int32, device=_DEVICE)
    idx["page_table"] = torch.as_strided(pt_storage, (2, 1), (4, 3))
    lg_storage = torch.full((16,), _SENTINEL, dtype=torch.float32, device=_DEVICE)
    idx["logits_full"] = torch.as_strided(lg_storage, (2, 1), (7, 3))
    idx["logits"] = idx["logits_full"]
    idx["columns"] = 1
    _call_indexer(idx)
    torch.cuda.synchronize()
    torch.testing.assert_close(
        idx["logits_full"].cpu(), _indexer_reference(idx), atol=2e-4, rtol=1e-4
    )

    pf = _make_prefill_case(
        torch.float16,
        "discrete",
        query_lens=(2,),
        heads=4,
        page_size=1,
        table_width=1,
        num_blocks=1,
        visible=[1, 1],
        seed=108,
    )
    pt_storage = torch.zeros(8, dtype=torch.int32, device=_DEVICE)
    pf["page_table"] = torch.as_strided(pt_storage, (1, 1), (4, 3))
    lg_storage = torch.full((16,), _SENTINEL, dtype=torch.float32, device=_DEVICE)
    pf["logits_full"] = torch.as_strided(lg_storage, (2, 1), (7, 3))
    pf["logits"] = pf["logits_full"]
    _call_prefill(pf)
    torch.cuda.synchronize()
    torch.testing.assert_close(
        pf["logits_full"].cpu(), _prefill_reference(pf), atol=2e-4, rtol=1e-4
    )


def test_writable_outputs_reject_zero_stride_aliasing():
    mod = get_qsa_native_module()

    attn = _make_attention_case(
        torch.float16,
        torch.float16,
        torch.float16,
        "discrete",
        layout="vllm",
        rows=2,
        q_heads=8,
        kv_heads=1,
        topk=17,
        valid_counts=[17, 17],
        seed=110,
    )
    aliased_out = torch.as_strided(attn["out"][:1], attn["out"].shape, (0, 256, 1))
    with pytest.raises(ValueError, match="zero stride"):
        _call_attention(attn, out=aliased_out)
    with pytest.raises(ValueError, match="zero stride"):
        mod.run(
            attn["q"],
            attn["k_cache"],
            attn["v_cache"],
            attn["logical_indices"],
            attn["block_table"],
            attn["token_to_req"],
            attn["gate"],
            aliased_out,
            attn["k_scale"] * math.log2(math.e) / math.sqrt(attn["head_dim"]),
            attn["v_scale"],
            0,
            0,
            0,
            1,
        )

    idx = _make_indexer_case(
        torch.float16,
        "discrete",
        num_requests=2,
        decode_query_len=1,
        heads=4,
        seed=111,
    )
    columns = idx["columns"]
    aliased_logits = torch.as_strided(idx["logits"][:1], (2, columns), (0, 1))
    with pytest.raises(ValueError, match="zero stride"):
        qsa_paged_mqa_logits(
            idx["q"],
            idx["k_cache"],
            idx["page_table"],
            idx["visible"],
            aliased_logits,
            idx["decode_query_len"],
        )
    with pytest.raises(ValueError, match="zero stride"):
        mod.logits(
            idx["q"],
            idx["k_cache"],
            idx["page_table"],
            idx["visible"],
            aliased_logits,
            idx["decode_query_len"],
            0,
            0,
        )

    pf = _make_prefill_case(torch.float16, "discrete", query_lens=(2,), seed=112)
    pf_columns = pf["logits"].shape[1]
    aliased_pf_logits = torch.as_strided(pf["logits"][:1], (2, pf_columns), (0, 1))
    with pytest.raises(ValueError, match="zero stride"):
        qsa_paged_mqa_prefill_logits(
            pf["q"],
            pf["k_cache"],
            pf["page_table"],
            pf["query_start_loc"],
            pf["visible"],
            aliased_pf_logits,
            pf["max_query_len"],
            pf["query_offset"],
            pf["num_queries"],
        )
    with pytest.raises(ValueError, match="zero stride"):
        mod.prefill_logits(
            pf["q"],
            pf["k_cache"],
            pf["page_table"],
            pf["query_start_loc"],
            pf["visible"],
            aliased_pf_logits,
            pf["max_query_len"],
            pf["query_offset"],
            pf["num_queries"],
            0,
            0,
        )


def test_writable_outputs_reject_nonzero_stride_overlap():
    mod = get_qsa_native_module()

    attn = _make_attention_case(
        torch.float16,
        torch.float16,
        torch.float16,
        "discrete",
        layout="vllm",
        rows=2,
        q_heads=8,
        kv_heads=1,
        topk=17,
        valid_counts=[17, 17],
        seed=120,
    )
    overlap_out = torch.as_strided(
        torch.empty(8192, dtype=torch.float16, device=_DEVICE),
        attn["out"].shape,
        (640, 512, 1),
    )
    with pytest.raises(ValueError, match="overlap"):
        _call_attention(attn, out=overlap_out)
    with pytest.raises(ValueError, match="overlap"):
        mod.run(
            attn["q"],
            attn["k_cache"],
            attn["v_cache"],
            attn["logical_indices"],
            attn["block_table"],
            attn["token_to_req"],
            attn["gate"],
            overlap_out,
            attn["k_scale"] * math.log2(math.e) / math.sqrt(attn["head_dim"]),
            attn["v_scale"],
            0,
            0,
            0,
            1,
        )

    idx = _make_indexer_case(
        torch.float16,
        "discrete",
        num_requests=2,
        decode_query_len=3,
        heads=4,
        seed=121,
    )
    rows, columns = idx["logits"].shape
    overlap_logits = torch.as_strided(
        torch.empty(rows * columns, dtype=torch.float32, device=_DEVICE),
        (rows, columns),
        (columns // 2, 1),
    )
    with pytest.raises(ValueError, match="overlap"):
        qsa_paged_mqa_logits(
            idx["q"],
            idx["k_cache"],
            idx["page_table"],
            idx["visible"],
            overlap_logits,
            idx["decode_query_len"],
        )
    with pytest.raises(ValueError, match="overlap"):
        mod.logits(
            idx["q"],
            idx["k_cache"],
            idx["page_table"],
            idx["visible"],
            overlap_logits,
            idx["decode_query_len"],
            0,
            0,
        )

    pf = _make_prefill_case(torch.float16, "discrete", query_lens=(2,), seed=122)
    pf_rows, pf_columns = pf["logits"].shape
    overlap_pf_logits = torch.as_strided(
        torch.empty(pf_rows * pf_columns, dtype=torch.float32, device=_DEVICE),
        (pf_rows, pf_columns),
        (pf_columns // 2, 1),
    )
    with pytest.raises(ValueError, match="overlap"):
        qsa_paged_mqa_prefill_logits(
            pf["q"],
            pf["k_cache"],
            pf["page_table"],
            pf["query_start_loc"],
            pf["visible"],
            overlap_pf_logits,
            pf["max_query_len"],
            pf["query_offset"],
            pf["num_queries"],
        )
    with pytest.raises(ValueError, match="overlap"):
        mod.prefill_logits(
            pf["q"],
            pf["k_cache"],
            pf["page_table"],
            pf["query_start_loc"],
            pf["visible"],
            overlap_pf_logits,
            pf["max_query_len"],
            pf["query_offset"],
            pf["num_queries"],
            0,
            0,
        )


@pytest.mark.parametrize("entry", ["run", "run_scalar"])
def test_attention_no_allocator_fallback_non_default_stream_and_graph(
    monkeypatch, entry
):
    case = _make_attention_case(
        torch.float16,
        torch.float16,
        torch.float16,
        "discrete",
        layout="vllm",
        rows=2,
        q_heads=8,
        kv_heads=1,
        topk=137,
        valid_counts=[137, 90],
        seed=119,
    )
    monkeypatch.delattr(torch.Tensor, "__dlpack_c_exchange_api__")
    assert not _dlpack_managed_tensor_allocator_available()

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        eager_out = torch.zeros_like(case["out"])
        _run_attention_into(case, entry, eager_out, num_splits=2)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    ref = _attention_reference(case)
    _attention_close(eager_out.float().cpu(), ref, torch.float16)

    captured = torch.zeros_like(case["out"])
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        _run_attention_into(case, entry, captured, num_splits=2)
    graph.replay()
    torch.cuda.synchronize()
    _attention_close(captured.float().cpu(), ref, torch.float16)

    case["logical_indices"][:, case["topk"]] = torch.tensor(
        [33, 17], dtype=torch.int32, device=_DEVICE
    )
    graph.replay()
    torch.cuda.synchronize()
    updated_ref = _attention_reference(case)
    _attention_close(captured.float().cpu(), updated_ref, torch.float16)


@pytest.mark.parametrize(
    "capability", [(7, 0), (7, 2), (10, 0), (10, 7), (12, 0), (13, 0)]
)
def test_native_rejects_unsupported_architectures(monkeypatch, capability):
    monkeypatch.setattr(
        qsa_native_mod, "get_compute_capability", lambda device: capability
    )
    attn_case = _make_attention_case(
        torch.float16,
        torch.float16,
        torch.float16,
        "discrete",
        rows=2,
        q_heads=8,
        kv_heads=1,
        topk=17,
        valid_counts=[17, 17],
        seed=109,
    )
    with pytest.raises(RuntimeError, match="requires a supported CUDA device"):
        _call_attention(attn_case)
    idx_case = _make_indexer_case(
        torch.float16,
        "discrete",
        num_requests=1,
        decode_query_len=1,
        heads=4,
        seed=111,
    )
    with pytest.raises(RuntimeError, match="requires a supported CUDA device"):
        _call_indexer(idx_case)
    pf_case = _make_prefill_case(torch.float16, "discrete", query_lens=(2,), seed=113)
    with pytest.raises(RuntimeError, match="requires a supported CUDA device"):
        _call_prefill(pf_case)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "capability,expected",
    [
        ((7, 0), False),
        ((7, 2), False),
        ((7, 4), False),
        ((7, 5), True),
        ((7, "5"), True),
        ((7, "4"), False),
        ((8, 0), True),
        ((8, 6), True),
        ((8, 9), True),
        ((9, 0), True),
        ((9, "0a"), True),
        ((10, 0), False),
        ((10, 3), False),
        ((10, 7), False),
        ((11, 0), False),
        ((12, 0), False),
        ((12, 1), False),
        ((13, 0), False),
    ],
)
def test_qsa_native_arch_supported_matrix(capability, expected):
    assert qsa_native_arch_supported(*capability) is expected


@pytest.mark.cpu_only
def test_warmup_qsa_native_skips_without_cuda(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        qsa_native_mod, "get_qsa_native_module", lambda: calls.append("load")
    )
    qsa_native_mod.warmup_qsa_native()
    assert calls == []


@pytest.mark.cpu_only
@pytest.mark.parametrize("capability", [(7, 0), (10, 0), (12, 0), (13, 0)])
def test_warmup_qsa_native_rejects_unsupported_device(monkeypatch, capability):
    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        qsa_native_mod, "get_compute_capability", lambda device: capability
    )
    monkeypatch.setattr(
        qsa_native_mod, "get_qsa_native_module", lambda: calls.append("load")
    )
    with pytest.raises(RuntimeError, match="requires a supported CUDA device"):
        qsa_native_mod.warmup_qsa_native()
    assert calls == []


@pytest.mark.cpu_only
@pytest.mark.parametrize("capability", [(7, 5), (8, 0), (9, 0)])
def test_warmup_qsa_native_loads_on_supported_device(monkeypatch, capability):
    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        qsa_native_mod, "get_compute_capability", lambda device: capability
    )
    monkeypatch.setattr(
        qsa_native_mod, "get_qsa_native_module", lambda: calls.append("load")
    )
    qsa_native_mod.warmup_qsa_native()
    assert calls == ["load"]


@pytest.mark.cpu_only
def test_warmup_qsa_native_resolves_heterogeneous_module(monkeypatch):
    events = []
    resolved = object()

    class FakeDevice:
        def __init__(self, index):
            self.index = index

        def __enter__(self):
            events.append(("enter", self.index))
            return self

        def __exit__(self, *exc):
            events.append(("exit", self.index))

    class FakeModule:
        def _resolve_for_current_device(self):
            events.append(("resolve",))
            return resolved

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    monkeypatch.setattr(torch.cuda, "device", FakeDevice)
    monkeypatch.setattr(qsa_native_mod, "get_compute_capability", lambda d: (7, 5))
    monkeypatch.setattr(qsa_native_mod, "get_qsa_native_module", lambda: FakeModule())
    monkeypatch.setattr(qsa_native_mod, "_RESOLVED_QSA_NATIVE_MODULES", {})
    qsa_native_mod.warmup_qsa_native()
    assert events == [("enter", 1), ("resolve",), ("exit", 1)]


@pytest.mark.cpu_only
def test_resolve_qsa_native_module_uses_device_context_and_cache(monkeypatch):
    entered = []

    class FakeDevice:
        def __init__(self, index):
            self.index = index

        def __enter__(self):
            entered.append(self.index)
            return self

        def __exit__(self, *exc):
            pass

    resolutions = []

    class HeterogeneousModule:
        def _resolve_for_current_device(self):
            resolutions.append(entered[-1])
            return f"module-{entered[-1]}"

    module = HeterogeneousModule()
    monkeypatch.setattr(torch.cuda, "device", FakeDevice)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    monkeypatch.setattr(qsa_native_mod, "get_qsa_native_module", lambda: module)
    monkeypatch.setattr(qsa_native_mod, "_RESOLVED_QSA_NATIVE_MODULES", {})

    assert (
        qsa_native_mod._resolve_qsa_native_module(torch.device("cuda", 2)) == "module-2"
    )
    assert (
        qsa_native_mod._resolve_qsa_native_module(torch.device("cuda", 2)) == "module-2"
    )
    assert (
        qsa_native_mod._resolve_qsa_native_module(torch.device("cuda", 1)) == "module-1"
    )
    assert qsa_native_mod._resolve_qsa_native_module(torch.device("cuda")) == "module-1"
    assert entered == [2, 1]
    assert resolutions == [2, 1]

    concrete = object()

    def fail_device(index):
        raise AssertionError("concrete modules must not enter a device context")

    monkeypatch.setattr(torch.cuda, "device", fail_device)
    monkeypatch.setattr(qsa_native_mod, "get_qsa_native_module", lambda: concrete)
    assert (
        qsa_native_mod._resolve_qsa_native_module(torch.device("cuda", 3)) is concrete
    )


@pytest.mark.cpu_only
def test_qsa_sparse_paged_attention_trace_supports_float16_cache():
    from flashinfer.trace.templates.qsa import qsa_sparse_paged_attention_trace

    trace = qsa_sparse_paged_attention_trace(
        k_cache=torch.empty(0, dtype=torch.float16)
    )
    assert trace is not None
    assert trace.name_prefix == "qsa_sparse_paged_attention_fp16"
    assert trace.outputs["out"].dtype_from == "output_gate"
    assert "k_sf" not in trace.inputs
    assert "v_sf" not in trace.inputs
    assert "num_scales" not in trace.axes
    nvfp4 = qsa_sparse_paged_attention_trace(k_cache=torch.empty(0, dtype=torch.uint8))
    assert nvfp4 is not None
    assert nvfp4.name_prefix == "qsa_sparse_paged_attention_nvfp4"
    assert "k_sf" in nvfp4.inputs
    assert "v_sf" in nvfp4.inputs
    assert "num_scales" in nvfp4.axes
    for cache_dtype, prefix in (
        (torch.float8_e4m3fn, "qsa_sparse_paged_attention_fp8"),
        (torch.bfloat16, "qsa_sparse_paged_attention_bf16"),
    ):
        other = qsa_sparse_paged_attention_trace(
            k_cache=torch.empty(0, dtype=cache_dtype)
        )
        assert other is not None
        assert other.name_prefix == prefix
        assert "k_sf" not in other.inputs
        assert "v_sf" not in other.inputs
        assert "num_scales" not in other.axes
    fi_trace = trace.build_fi_trace_fn("flashinfer.sparse.qsa_sparse_paged_attention")
    definition = fi_trace(
        q=torch.empty(2, 8, 256, dtype=torch.float16),
        k_cache=torch.empty(4, 16, 1, 256, dtype=torch.float16),
        v_cache=torch.empty(4, 16, 1, 256, dtype=torch.float16),
        logical_indices=torch.empty(2, 129, dtype=torch.int32),
        block_table=torch.empty(2, 8, dtype=torch.int32),
        token_to_req=torch.empty(2, dtype=torch.int32),
        output_gate=torch.empty(2, 8, 256, dtype=torch.float16),
        use_prefill_config=False,
    )
    assert definition["name"].startswith("qsa_sparse_paged_attention_fp16_")
    assert definition["inputs"]["k_cache"]["dtype"] == "float16"
    assert definition["inputs"]["output_gate"]["dtype"] == "float16"
    assert definition["outputs"]["out"]["dtype"] == "float16"
    assert "k_sf" not in definition["inputs"]
    assert "v_sf" not in definition["inputs"]
    assert "num_scales" not in definition["axes"]


@pytest.mark.cpu_only
def test_qsa_native_sparse_paged_attention_trace_definitions():
    from flashinfer.trace.templates.qsa import (
        qsa_native_sparse_paged_attention_trace,
    )

    assert hasattr(flashinfer.qsa_sparse_paged_attention, "fi_trace")
    for cache_dtype, prefix in (
        (torch.float8_e4m3fn, "qsa_native_sparse_paged_attention_fp8"),
        (torch.bfloat16, "qsa_native_sparse_paged_attention_bf16"),
        (torch.float16, "qsa_native_sparse_paged_attention_fp16"),
    ):
        trace = qsa_native_sparse_paged_attention_trace(
            k_cache=torch.empty(0, dtype=cache_dtype)
        )
        assert trace is not None
        assert trace.name_prefix == prefix
        assert trace.outputs["out"].dtype_from == "output_gate"
        assert "backend" not in trace.inputs
        assert "k_sf" not in trace.inputs
        assert "v_sf" not in trace.inputs
        assert "num_scales" not in trace.axes
    assert (
        qsa_native_sparse_paged_attention_trace(
            k_cache=torch.empty(0, dtype=torch.uint8)
        )
        is None
    )
    fi_trace = qsa_native_sparse_paged_attention_trace(
        k_cache=torch.empty(0, dtype=torch.float8_e4m3fn)
    ).build_fi_trace_fn("flashinfer.qsa_native.qsa_sparse_paged_attention")
    definition = fi_trace(
        q=torch.empty(2, 8, 256, dtype=torch.float8_e4m3fn),
        k_cache=torch.empty(4, 16, 1, 256, dtype=torch.float8_e4m3fn),
        v_cache=torch.empty(4, 16, 1, 256, dtype=torch.float8_e4m3fn),
        logical_indices=torch.empty(2, 129, dtype=torch.int32),
        block_table=torch.empty(2, 8, dtype=torch.int32),
        token_to_req=torch.empty(2, dtype=torch.int32),
        use_prefill_config=False,
        k_scale=0.5,
        v_scale=1.5,
        output_gate=torch.empty(2, 8, 256, dtype=torch.float16),
    )
    assert definition["name"].startswith("qsa_native_sparse_paged_attention_fp8_")
    assert definition["inputs"]["k_cache"]["dtype"] == "float8_e4m3fn"
    assert "backend" not in definition["inputs"]
    assert "k_sf" not in definition["inputs"]
    assert "v_sf" not in definition["inputs"]


@pytest.mark.cpu_only
def test_qsa_native_fp16_trace_fixture_matches_example():
    import json
    from pathlib import Path

    definition = qsa_native_mod.qsa_sparse_paged_attention.fi_trace(
        q=torch.empty(4, 12, 256, dtype=torch.float16),
        k_cache=torch.empty(8, 16, 1, 256, dtype=torch.float16),
        v_cache=torch.empty(8, 16, 1, 256, dtype=torch.float16),
        logical_indices=torch.empty(4, 65, dtype=torch.int32),
        block_table=torch.empty(1, 8, dtype=torch.int32),
        token_to_req=torch.empty(4, dtype=torch.int32),
        use_prefill_config=False,
        output_gate=torch.empty(4, 12, 256, dtype=torch.float16),
    )
    fixture = (
        Path(__file__).resolve().parents[1]
        / "trace"
        / "fi_trace_out"
        / "qsa_native_sparse_paged_attention_fp16_h12_kv1_d256_ps16.json"
    )
    assert json.loads(fixture.read_text()) == definition


@pytest.mark.cpu_only
def test_qsa_indexer_logits_trace_definitions():
    import json
    from pathlib import Path

    assert hasattr(flashinfer.qsa_paged_mqa_logits, "fi_trace")
    assert hasattr(flashinfer.qsa_paged_mqa_prefill_logits, "fi_trace")
    logits = flashinfer.qsa_paged_mqa_logits.fi_trace(
        q=torch.empty(4, 4, 128, dtype=torch.float16),
        k_cache=torch.empty(8, 16, 1, 128, dtype=torch.float16),
        page_table=torch.empty(2, 8, dtype=torch.int32),
        visible_blocks=torch.empty(4, dtype=torch.int32),
        logits=torch.empty(4, 128, dtype=torch.float32),
        decode_query_len=2,
    )
    assert logits["name"] == "qsa_paged_mqa_logits_h4_d128_ps16_kv1"
    assert logits["inputs"]["k_cache"]["dtype"] == "float16"
    assert logits["inputs"]["visible_blocks"]["dtype"] == "int32"
    assert logits["outputs"]["logits_out"]["dtype"] == "float32"
    assert logits["outputs"]["logits_out"]["param"] == "logits"
    assert "decode_query_len >= 1" in logits["constraints"]
    prefill = flashinfer.qsa_paged_mqa_prefill_logits.fi_trace(
        q=torch.empty(6, 4, 128, dtype=torch.bfloat16),
        k_cache=torch.empty(8, 16, 1, 128, dtype=torch.bfloat16),
        page_table=torch.empty(2, 8, dtype=torch.int32),
        query_start_loc=torch.empty(3, dtype=torch.int32),
        visible_blocks=torch.empty(6, dtype=torch.int32),
        logits=torch.empty(6, 128, dtype=torch.float32),
        max_query_len=4,
        query_offset=0,
        num_queries=6,
    )
    assert prefill["name"] == "qsa_paged_mqa_prefill_logits_h4_d128_ps16_kv1"
    assert prefill["inputs"]["q"]["dtype"] == "bfloat16"
    assert prefill["inputs"]["query_start_loc"]["dtype"] == "int32"
    assert prefill["outputs"]["logits_out"]["dtype"] == "float32"
    assert prefill["outputs"]["logits_out"]["param"] == "logits"
    assert "max_query_len >= 1" in prefill["constraints"]
    fixture_dir = Path(__file__).resolve().parents[1] / "trace" / "fi_trace_out"
    for definition in (logits, prefill):
        path = fixture_dir / f"{definition['name']}.json"
        assert json.loads(path.read_text()) == definition


def test_native_rejects_cpu_tensors():
    q = torch.empty(1, 1, 128, dtype=torch.float16)
    k_cache = torch.empty(1, 16, 1, 128, dtype=torch.float16)
    page_table = torch.ones(1, 1, dtype=torch.int32)
    visible = torch.zeros(1, dtype=torch.int32)
    logits = torch.empty(1, 16, dtype=torch.float32)
    with pytest.raises(ValueError, match="requires CUDA tensors"):
        qsa_paged_mqa_logits(q, k_cache, page_table, visible, logits, 1)


def test_native_ffi_validation():
    mod = get_qsa_native_module()

    def misaligned_copy(tensor):
        storage = torch.empty(
            tensor.numel() + 1, dtype=tensor.dtype, device=tensor.device
        )
        view = storage[1:].view(tensor.shape)
        view.copy_(tensor)
        return view

    attn = _make_attention_case(
        torch.float16,
        torch.float16,
        torch.float16,
        "discrete",
        rows=1,
        q_heads=8,
        kv_heads=1,
        topk=17,
        valid_counts=[17],
        seed=117,
    )

    def run_attn(**overrides):
        values = {
            "q": attn["q"],
            "k_cache": attn["k_cache"],
            "v_cache": attn["v_cache"],
            "logical_indices": attn["logical_indices"],
            "block_table": attn["block_table"],
            "token_to_req": attn["token_to_req"],
            "gate": attn["gate"],
            "out": attn["out"],
            "q_format": 0,
            "kv_format": 0,
            "out_format": 0,
            "num_splits": 1,
        }
        values.update(overrides)
        mod.run(
            values["q"],
            values["k_cache"],
            values["v_cache"],
            values["logical_indices"],
            values["block_table"],
            values["token_to_req"],
            values["gate"],
            values["out"],
            1.0,
            1.0,
            values["q_format"],
            values["kv_format"],
            values["out_format"],
            values["num_splits"],
        )

    for bad_splits in (0, 129, -1):
        with pytest.raises(ValueError, match="num_splits"):
            run_attn(num_splits=bad_splits)
    for field, bad_value, match in (
        ("q_format", 3, "q_format"),
        ("kv_format", 3, "kv_format"),
        ("out_format", 2, "out_format"),
    ):
        with pytest.raises(ValueError, match=match):
            run_attn(**{field: bad_value})
    with pytest.raises(ValueError, match="unexpected dtype"):
        run_attn(q=attn["q"].float())
    with pytest.raises(ValueError, match="must be 3D"):
        run_attn(q=attn["q"].reshape(8, 256))
    with pytest.raises(ValueError, match="last dim"):
        run_attn(q=torch.empty(1, 8, 128, dtype=torch.float16, device=_DEVICE))

    for field in ("q", "gate", "out"):
        with pytest.raises(ValueError, match="aligned"):
            run_attn(**{field: misaligned_copy(attn[field])})
    bad_k = misaligned_copy(attn["k_cache"])
    bad_v = misaligned_copy(attn["v_cache"])
    with pytest.raises(ValueError, match="aligned"):
        run_attn(k_cache=bad_k, v_cache=bad_v)

    strided_q = torch.empty(1, 8, 257, dtype=torch.float16, device=_DEVICE)[..., :256]
    strided_gate = torch.empty(1, 8, 257, dtype=torch.float16, device=_DEVICE)[
        ..., :256
    ]
    strided_out = torch.empty(1, 8, 257, dtype=torch.float16, device=_DEVICE)[..., :256]
    for field, tensor in (
        ("q", strided_q),
        ("gate", strided_gate),
        ("out", strided_out),
    ):
        with pytest.raises(ValueError, match="aligned"):
            run_attn(**{field: tensor})
    strided_k = torch.empty(16, 64, 1, 257, dtype=torch.float16, device=_DEVICE)[
        ..., :256
    ]
    strided_v = torch.empty(16, 64, 1, 257, dtype=torch.float16, device=_DEVICE)[
        ..., :256
    ]
    with pytest.raises(ValueError, match="aligned"):
        run_attn(k_cache=strided_k, v_cache=strided_v)

    # Size-1 dimensions never step, so their strides do not constrain alignment.
    ignored_stride_q = torch.as_strided(attn["q"], attn["q"].shape, (1, 256, 1))
    run_attn(q=ignored_stride_q)

    zero_q = torch.empty(0, 8, 256, dtype=torch.float16, device=_DEVICE)
    run_attn(
        q=zero_q,
        gate=torch.empty(0, 8, 256, dtype=torch.float16, device=_DEVICE),
        out=torch.empty(0, 8, 256, dtype=torch.float16, device=_DEVICE),
        logical_indices=torch.empty(0, 18, dtype=torch.int32, device=_DEVICE),
        token_to_req=torch.empty(0, dtype=torch.int32, device=_DEVICE),
    )

    idx = _make_indexer_case(
        torch.float16,
        "discrete",
        num_requests=1,
        decode_query_len=1,
        heads=4,
        seed=118,
    )

    def run_logits(**overrides):
        values = {
            "q": idx["q"],
            "k_cache": idx["k_cache"],
            "page_table": idx["page_table"],
            "visible": idx["visible"],
            "logits": idx["logits"],
            "decode_query_len": idx["decode_query_len"],
            "q_format": 0,
            "kv_format": 0,
        }
        values.update(overrides)
        mod.logits(
            values["q"],
            values["k_cache"],
            values["page_table"],
            values["visible"],
            values["logits"],
            values["decode_query_len"],
            values["q_format"],
            values["kv_format"],
        )

    with pytest.raises(ValueError, match="q_format"):
        run_logits(q_format=3)
    with pytest.raises(ValueError, match="kv_format"):
        run_logits(kv_format=1)
    with pytest.raises(ValueError, match="decode_query_len"):
        run_logits(decode_query_len=2**31)
    with pytest.raises(ValueError, match="decode_query_len"):
        run_logits(decode_query_len=0)
    with pytest.raises(ValueError, match="unexpected dtype"):
        run_logits(k_cache=idx["k_cache"].to(torch.float8_e4m3fn))
    with pytest.raises(ValueError, match="logits must be"):
        run_logits(
            logits=torch.empty(
                1, idx["columns"] - 1, dtype=torch.float32, device=_DEVICE
            )
        )
    with pytest.raises(ValueError, match="must be 3D"):
        run_logits(q=idx["q"].reshape(4, 128))
    with pytest.raises(ValueError, match="aligned"):
        run_logits(q=misaligned_copy(idx["q"]))
    with pytest.raises(ValueError, match="aligned"):
        run_logits(k_cache=misaligned_copy(idx["k_cache"]))
    with pytest.raises(ValueError, match="aligned"):
        run_logits(
            q=torch.empty(1, 4, 129, dtype=torch.float16, device=_DEVICE)[..., :128]
        )
    with pytest.raises(ValueError, match="aligned"):
        run_logits(
            k_cache=torch.empty(16, 16, 1, 129, dtype=torch.float16, device=_DEVICE)[
                ..., :128
            ]
        )

    pf = _make_prefill_case(torch.float16, "discrete", query_lens=(2,), seed=119)

    def run_prefill(**overrides):
        values = {
            "q": pf["q"],
            "k_cache": pf["k_cache"],
            "page_table": pf["page_table"],
            "query_start_loc": pf["query_start_loc"],
            "visible": pf["visible"],
            "logits": pf["logits"],
            "max_query_len": pf["max_query_len"],
            "query_offset": pf["query_offset"],
            "num_queries": pf["num_queries"],
            "q_format": 0,
            "kv_format": 0,
        }
        values.update(overrides)
        mod.prefill_logits(
            values["q"],
            values["k_cache"],
            values["page_table"],
            values["query_start_loc"],
            values["visible"],
            values["logits"],
            values["max_query_len"],
            values["query_offset"],
            values["num_queries"],
            values["q_format"],
            values["kv_format"],
        )

    with pytest.raises(ValueError, match="max_query_len"):
        run_prefill(max_query_len=0)
    with pytest.raises(ValueError, match="query_offset"):
        run_prefill(query_offset=-1)
    with pytest.raises(ValueError, match="num_queries"):
        run_prefill(num_queries=2**31)
    with pytest.raises(ValueError, match="query_start_loc"):
        run_prefill(query_start_loc=pf["query_start_loc"][:-1])
    with pytest.raises(ValueError, match="logits must be"):
        run_prefill(logits=pf["logits"][:, :0])
    with pytest.raises(ValueError, match="aligned"):
        run_prefill(q=misaligned_copy(pf["q"]))
    with pytest.raises(ValueError, match="aligned"):
        run_prefill(k_cache=misaligned_copy(pf["k_cache"]))
    with pytest.raises(ValueError, match="aligned"):
        run_prefill(
            q=torch.empty(2, 4, 129, dtype=torch.float16, device=_DEVICE)[..., :128]
        )
    with pytest.raises(ValueError, match="aligned"):
        run_prefill(
            k_cache=torch.empty(16, 16, 1, 129, dtype=torch.float16, device=_DEVICE)[
                ..., :128
            ]
        )
    empty_case = _make_prefill_case(
        torch.float16,
        "discrete",
        query_lens=(2,),
        query_offset=0,
        num_queries=0,
        logits_padding=2,
        seed=120,
    )
    run_prefill(
        q=empty_case["q"],
        k_cache=empty_case["k_cache"],
        page_table=empty_case["page_table"],
        query_start_loc=empty_case["query_start_loc"],
        visible=empty_case["visible"],
        logits=empty_case["logits"],
        max_query_len=empty_case["max_query_len"],
        query_offset=empty_case["query_offset"],
        num_queries=0,
    )


# ---------------------------------------------------------------------------
# Packed prefill MQA indexer tests
# ---------------------------------------------------------------------------


def _make_prefill_case(
    q_dtype,
    kind="discrete",
    *,
    kv_dtype=torch.float16,
    query_lens=(3, 1, 4),
    query_start_base=0,
    query_offset=0,
    num_queries=None,
    logits_padding=0,
    visible=None,
    heads=4,
    page_size=16,
    table_width=8,
    num_blocks=16,
    seed=1,
):
    torch.manual_seed(seed)
    device = _DEVICE
    rows = sum(query_lens)
    columns = table_width * page_size
    if num_queries is None:
        num_queries = rows - query_offset
    q = _pattern("q", kind, (rows, heads, 128), q_dtype, device)
    k_cache = _pattern("k", kind, (num_blocks, page_size, 1, 128), kv_dtype, device)
    page_table = torch.randint(
        0, num_blocks, (len(query_lens), table_width), device=device, dtype=torch.int32
    )
    starts = [query_start_base]
    for length in query_lens:
        starts.append(starts[-1] + length)
    query_start_loc = torch.tensor(starts, dtype=torch.int32, device=device)
    if visible is None:
        visible = torch.randint(
            0, columns + 9, (rows,), device=device, dtype=torch.int32
        )
    else:
        visible = torch.tensor(visible, dtype=torch.int32, device=device)
    logits_full = torch.full(
        (num_queries, columns + logits_padding),
        _SENTINEL,
        device=device,
        dtype=torch.float32,
    )
    logits = logits_full[:, :columns]
    return {
        "q": q,
        "k_cache": k_cache,
        "page_table": page_table,
        "query_start_loc": query_start_loc,
        "visible": visible,
        "logits_full": logits_full,
        "logits": logits,
        "max_query_len": max(query_lens),
        "query_offset": query_offset,
        "num_queries": num_queries,
    }


def _prefill_reference(case):
    q_f = case["q"].float().cpu()
    k_f = case["k_cache"].float().cpu()
    pt = case["page_table"].cpu()
    qsl = case["query_start_loc"].cpu()
    vis = case["visible"].cpu()
    logits = case["logits"]
    lw = logits.shape[1]
    _, page_size, _, _ = k_f.shape
    columns = pt.shape[1] * page_size
    num_blocks = k_f.shape[0]
    query_offset = case["query_offset"]
    num_queries = case["num_queries"]
    query_base = int(qsl[0])
    ref = torch.full(tuple(case["logits_full"].shape), _SENTINEL, dtype=torch.float32)
    for req in range(pt.shape[0]):
        for row in range(int(qsl[req]) - query_base, int(qsl[req + 1]) - query_base):
            if row < query_offset or row >= query_offset + num_queries:
                continue
            width = max(0, min(int(vis[row]), columns, lw))
            if width == 0:
                continue
            cols = torch.arange(width, dtype=torch.long)
            pages = cols // page_size
            offs = cols % page_size
            phys = pt[req, pages]
            valid = (phys >= 0) & (phys < num_blocks)
            scores = torch.zeros(width, dtype=torch.float32)
            if valid.any():
                keys = k_f[phys[valid], offs[valid], 0, :]
                scores[valid] = torch.relu(q_f[row] @ keys.T).sum(dim=0)
            ref[row - query_offset, :width] = scores
    return ref


def _call_prefill(case):
    return qsa_paged_mqa_prefill_logits(
        case["q"],
        case["k_cache"],
        case["page_table"],
        case["query_start_loc"],
        case["visible"],
        case["logits"],
        case["max_query_len"],
        case["query_offset"],
        case["num_queries"],
    )


def _direct_prefill_call(case, entry):
    getattr(get_qsa_native_module(), entry)(
        case["q"],
        case["k_cache"],
        case["page_table"],
        case["query_start_loc"],
        case["visible"],
        case["logits"],
        case["max_query_len"],
        case["query_offset"],
        case["num_queries"],
        qsa_native_mod._q_format(case["q"].dtype),
        qsa_native_mod._kv_format(case["k_cache"].dtype),
    )
    torch.cuda.synchronize()
    return case["logits_full"]


@pytest.mark.parametrize(
    "q_dtype,kv_dtype",
    [
        (torch.float16, torch.float16),
        (torch.bfloat16, torch.bfloat16),
        (torch.float8_e4m3fn, torch.float16),
        (torch.float8_e4m3fn, torch.bfloat16),
    ],
)
@pytest.mark.parametrize("query_lens", [(1,), (3, 1, 4), (8, 2)])
def test_prefill_indexer_matches_reference(q_dtype, kv_dtype, query_lens):
    rows = sum(query_lens)
    visible = [0, 17, 128, 200, 1, 15, 127, 129] if rows == 8 else None
    case = _make_prefill_case(
        q_dtype,
        "discrete",
        kv_dtype=kv_dtype,
        query_lens=query_lens,
        logits_padding=5,
        visible=visible,
        seed=71,
    )
    out = _call_prefill(case)
    torch.cuda.synchronize()
    assert out is case["logits"]
    ref = _prefill_reference(case)
    torch.testing.assert_close(case["logits_full"].cpu(), ref, atol=2e-4, rtol=1e-4)


def test_prefill_indexer_fp8_nan_codes_matches_scalar():
    case = _make_prefill_case(
        torch.float8_e4m3fn,
        "fp8_codes",
        kv_dtype=torch.float16,
        query_lens=(3, 1, 4),
        logits_padding=5,
        visible=[0, 17, 128, 200, 1, 15, 127, 129],
        seed=72,
    )
    q_bytes = case["q"].view(torch.uint8)
    q_bytes[..., 0::2].fill_(0x7F)
    q_bytes[..., 1::2].fill_(0xFF)
    tensor_out = _direct_prefill_call(case, "prefill_logits").clone()
    scalar_out = _direct_prefill_call(case, "prefill_logits_scalar").clone()
    torch.testing.assert_close(
        tensor_out.cpu(), scalar_out.cpu(), atol=2e-4, rtol=1e-4, equal_nan=True
    )


@pytest.mark.parametrize(
    "q_dtype,kv_dtype",
    [(torch.float16, torch.float16), (torch.bfloat16, torch.bfloat16)],
)
@pytest.mark.parametrize("entry", ["prefill_logits", "prefill_logits_scalar"])
def test_prefill_indexer_masks_padded_heads_for_infinite_keys(q_dtype, kv_dtype, entry):
    case = _make_prefill_case(
        q_dtype,
        "zero",
        kv_dtype=kv_dtype,
        query_lens=(1,),
        heads=1,
        page_size=16,
        table_width=1,
        num_blocks=1,
        visible=[16],
        seed=85,
    )
    case["q"].zero_()
    case["k_cache"].zero_()
    case["q"][..., 0] = 1.0
    case["k_cache"][0, 0, 0, 0] = float("-inf")
    _direct_prefill_call(case, entry)
    ref = _prefill_reference(case)
    torch.testing.assert_close(case["logits_full"].cpu(), ref, atol=2e-4, rtol=1e-4)


@pytest.mark.parametrize(
    "q_dtype,kv_dtype",
    [
        (torch.float16, torch.float16),
        (torch.bfloat16, torch.bfloat16),
        (torch.float8_e4m3fn, torch.float16),
    ],
)
def test_prefill_indexer_forced_scalar_matches_reference(q_dtype, kv_dtype):
    case = _make_prefill_case(
        q_dtype,
        "discrete",
        kv_dtype=kv_dtype,
        query_lens=(3, 1, 4),
        query_offset=2,
        num_queries=4,
        logits_padding=3,
        visible=[0, 5, 17, 128, 1, 64, 129, 3],
        seed=75,
    )
    _direct_prefill_call(case, "prefill_logits_scalar")
    ref = _prefill_reference(case)
    torch.testing.assert_close(case["logits_full"].cpu(), ref, atol=2e-4, rtol=2e-4)


@pytest.mark.parametrize("entry", ["prefill_logits", "prefill_logits_scalar"])
@pytest.mark.parametrize("q_dtype", [torch.float16, torch.bfloat16])
def test_prefill_indexer_large_magnitude_inputs_accumulate_in_float32(entry, q_dtype):
    case = _make_prefill_case(
        q_dtype,
        "zero",
        kv_dtype=q_dtype,
        query_lens=(2, 1),
        logits_padding=2,
        visible=[32, 17, 9],
        heads=4,
        page_size=16,
        table_width=2,
        num_blocks=2,
        seed=123,
    )
    case["q"].fill_(128.0)
    case["k_cache"].fill_(128.0)

    # A float16 accumulator would overflow: 128 * 128 * 128 > 65504.
    raw_dot = 128.0 * 128.0 * 128
    assert raw_dot > torch.finfo(torch.float16).max
    ref = _prefill_reference(case)
    assert torch.isfinite(ref[:3, :9]).all()
    assert ref[:3, :9].abs().max() > torch.finfo(torch.float16).max
    out = _direct_prefill_call(case, entry)
    torch.testing.assert_close(out.cpu(), ref, atol=2e-4, rtol=1e-4)


@pytest.mark.parametrize(
    "q_dtype,kv_dtype",
    [
        (torch.float16, torch.float16),
        (torch.bfloat16, torch.bfloat16),
        (torch.float8_e4m3fn, torch.float16),
        (torch.float8_e4m3fn, torch.bfloat16),
    ],
)
def test_prefill_indexer_nonzero_query_start_base(q_dtype, kv_dtype):
    case = _make_prefill_case(
        q_dtype,
        "discrete",
        kv_dtype=kv_dtype,
        query_lens=(5, 2, 3),
        query_start_base=7,
        query_offset=2,
        num_queries=6,
        logits_padding=3,
        visible=[0, 5, 17, 128, 1, 64, 129, 3, 99, 0],
        seed=74,
    )
    out = _call_prefill(case)
    torch.cuda.synchronize()
    assert out is case["logits"]
    ref = _prefill_reference(case)
    torch.testing.assert_close(case["logits_full"].cpu(), ref, atol=2e-4, rtol=2e-4)


@pytest.mark.parametrize(
    "q_dtype,kv_dtype",
    [
        (torch.float16, torch.float16),
        (torch.bfloat16, torch.bfloat16),
        (torch.float8_e4m3fn, torch.float16),
        (torch.float8_e4m3fn, torch.bfloat16),
    ],
)
def test_prefill_indexer_chunk_offset(q_dtype, kv_dtype):
    case = _make_prefill_case(
        q_dtype,
        "discrete",
        kv_dtype=kv_dtype,
        query_lens=(5, 2, 3),
        query_offset=2,
        num_queries=6,
        logits_padding=3,
        visible=[0, 5, 17, 128, 1, 64, 129, 3, 99, 0],
        seed=73,
    )
    out = _call_prefill(case)
    torch.cuda.synchronize()
    assert out is case["logits"]
    ref = _prefill_reference(case)
    torch.testing.assert_close(case["logits_full"].cpu(), ref, atol=2e-4, rtol=2e-4)


def test_prefill_indexer_zero_queries_is_noop():
    case = _make_prefill_case(
        torch.float16,
        "discrete",
        query_lens=(2,),
        query_offset=0,
        num_queries=0,
        logits_padding=2,
        seed=75,
    )
    out = _call_prefill(case)
    assert out is case["logits"]
    assert torch.all(case["logits_full"] == _SENTINEL)


@pytest.mark.parametrize(
    "q_dtype,kv_dtype",
    [
        (torch.float16, torch.float16),
        (torch.bfloat16, torch.bfloat16),
        (torch.float8_e4m3fn, torch.float16),
        (torch.float8_e4m3fn, torch.bfloat16),
    ],
)
def test_prefill_indexer_multiple_row_tiles(q_dtype, kv_dtype):
    case = _make_prefill_case(
        q_dtype,
        "discrete",
        kv_dtype=kv_dtype,
        query_lens=(70, 3),
        logits_padding=2,
        seed=81,
    )
    out = _call_prefill(case)
    torch.cuda.synchronize()
    assert out is case["logits"]
    ref = _prefill_reference(case)
    torch.testing.assert_close(case["logits_full"].cpu(), ref, atol=2e-4, rtol=2e-4)


@pytest.mark.parametrize(
    "q_dtype,kv_dtype",
    [
        (torch.float16, torch.float16),
        (torch.bfloat16, torch.bfloat16),
    ],
)
def test_prefill_indexer_underreported_max_query_len(q_dtype, kv_dtype):
    case = _make_prefill_case(
        q_dtype,
        "discrete",
        kv_dtype=kv_dtype,
        query_lens=(70, 3),
        logits_padding=2,
        seed=82,
    )
    case["max_query_len"] = 1
    out = _call_prefill(case)
    torch.cuda.synchronize()
    assert out is case["logits"]
    ref = _prefill_reference(case)
    torch.testing.assert_close(case["logits_full"].cpu(), ref, atol=2e-4, rtol=2e-4)


@pytest.mark.parametrize(
    "q_dtype,kv_dtype",
    [
        (torch.float16, torch.float16),
        (torch.bfloat16, torch.bfloat16),
    ],
)
def test_prefill_indexer_invalid_page_table_entries(q_dtype, kv_dtype):
    case = _make_prefill_case(
        q_dtype,
        "discrete",
        kv_dtype=kv_dtype,
        query_lens=(5, 2),
        visible=[0, 5, 17, 128, 1, 64, 3],
        seed=83,
    )
    num_blocks = case["k_cache"].shape[0]
    case["page_table"][0, 0] = -1
    case["page_table"][0, 1] = num_blocks
    case["page_table"][1, 0] = num_blocks + 7
    out = _call_prefill(case)
    torch.cuda.synchronize()
    assert out is case["logits"]
    ref = _prefill_reference(case)
    torch.testing.assert_close(case["logits_full"].cpu(), ref, atol=2e-4, rtol=2e-4)


@pytest.mark.parametrize("entry", ["prefill_logits", "prefill_logits_scalar"])
@pytest.mark.parametrize("role", ["q", "k_cache"])
@pytest.mark.parametrize(
    "q_dtype,kv_dtype",
    [
        (torch.float16, torch.float16),
        (torch.bfloat16, torch.bfloat16),
        (torch.float8_e4m3fn, torch.float16),
    ],
)
def test_prefill_indexer_nan_propagates_to_reference(entry, role, q_dtype, kv_dtype):
    case = _make_prefill_case(
        q_dtype,
        "discrete",
        kv_dtype=kv_dtype,
        query_lens=(5, 2),
        logits_padding=3,
        visible=[0, 5, 17, 128, 1, 64, 3],
        seed=86,
    )
    case["page_table"][0, 0] = -1
    tensor = case[role]
    if tensor.dtype == torch.float8_e4m3fn:
        tensor.view(torch.uint8).fill_(0x7F)
    else:
        tensor.fill_(float("nan"))
    out = _direct_prefill_call(case, entry)
    torch.cuda.synchronize()
    assert out is case["logits_full"]
    ref = _prefill_reference(case)
    torch.testing.assert_close(
        case["logits_full"].cpu(), ref, atol=1e-2, rtol=1e-4, equal_nan=True
    )


def test_prefill_indexer_invalid_inputs():
    case = _make_prefill_case(torch.float16, "discrete", query_lens=(3, 1), seed=77)
    with pytest.raises(ValueError, match="float16, bfloat16 or float8_e4m3fn"):
        qsa_paged_mqa_prefill_logits(
            case["q"].float(),
            case["k_cache"],
            case["page_table"],
            case["query_start_loc"],
            case["visible"],
            case["logits"],
            case["max_query_len"],
            case["query_offset"],
            case["num_queries"],
        )
    with pytest.raises(ValueError, match="k_cache must be float16 or bfloat16"):
        qsa_paged_mqa_prefill_logits(
            case["q"],
            case["k_cache"].to(torch.float8_e4m3fn),
            case["page_table"],
            case["query_start_loc"],
            case["visible"],
            case["logits"],
            case["max_query_len"],
            case["query_offset"],
            case["num_queries"],
        )
    with pytest.raises(ValueError, match="query_start_loc"):
        qsa_paged_mqa_prefill_logits(
            case["q"],
            case["k_cache"],
            case["page_table"],
            case["query_start_loc"][:-1],
            case["visible"],
            case["logits"],
            case["max_query_len"],
            case["query_offset"],
            case["num_queries"],
        )
    with pytest.raises(ValueError, match="logits"):
        qsa_paged_mqa_prefill_logits(
            case["q"],
            case["k_cache"],
            case["page_table"],
            case["query_start_loc"],
            case["visible"],
            case["logits"].half(),
            case["max_query_len"],
            case["query_offset"],
            case["num_queries"],
        )
    with pytest.raises(ValueError, match="query chunk"):
        qsa_paged_mqa_prefill_logits(
            case["q"],
            case["k_cache"],
            case["page_table"],
            case["query_start_loc"],
            case["visible"],
            case["logits"],
            case["max_query_len"],
            1,
            case["num_queries"],
        )
    for bad_cache in (
        torch.empty(0, 16, 1, 128, dtype=torch.float16, device=_DEVICE),
        torch.empty(16, 0, 1, 128, dtype=torch.float16, device=_DEVICE),
    ):
        with pytest.raises(ValueError, match="must not be empty"):
            qsa_paged_mqa_prefill_logits(
                case["q"],
                bad_cache,
                case["page_table"],
                case["query_start_loc"],
                case["visible"],
                case["logits"],
                case["max_query_len"],
                case["query_offset"],
                case["num_queries"],
            )
    for field, bad_value in (
        ("max_query_len", 1.0),
        ("max_query_len", True),
        ("query_offset", 0.0),
        ("query_offset", False),
        ("num_queries", 3.0),
        ("num_queries", True),
    ):
        args = {
            "max_query_len": case["max_query_len"],
            "query_offset": case["query_offset"],
            "num_queries": case["num_queries"],
        }
        args[field] = bad_value
        with pytest.raises(ValueError, match=f"{field} must be an integer"):
            qsa_paged_mqa_prefill_logits(
                case["q"],
                case["k_cache"],
                case["page_table"],
                case["query_start_loc"],
                case["visible"],
                case["logits"],
                args["max_query_len"],
                args["query_offset"],
                args["num_queries"],
            )


def test_public_flashinfer_prefill_logits_export():
    assert callable(flashinfer.warmup_qsa_native)
    assert flashinfer.warmup_qsa_native is qsa_native_mod.warmup_qsa_native
    case = _make_prefill_case(
        torch.float16, "discrete", query_lens=(2, 1), logits_padding=2, seed=79
    )
    out = flashinfer.qsa_paged_mqa_prefill_logits(
        case["q"],
        case["k_cache"],
        case["page_table"],
        case["query_start_loc"],
        case["visible"],
        case["logits"],
        case["max_query_len"],
        case["query_offset"],
        case["num_queries"],
    )
    torch.cuda.synchronize()
    assert out is case["logits"]
    ref = _prefill_reference(case)
    torch.testing.assert_close(case["logits_full"].cpu(), ref, atol=2e-4, rtol=1e-4)


@pytest.mark.cpu_only
def test_aot_registers_native_qsa_for_supported_capabilities(monkeypatch):
    monkeypatch.setattr(
        flashinfer_aot, "gen_qsa_sparse_paged_module", lambda: "default"
    )
    monkeypatch.setattr(flashinfer_aot, "gen_qsa_native_module", lambda: "native")
    for capabilities, expected in [
        ({"qsa_native": True}, ["native"]),
        ({"sm80": True, "qsa_native": True}, ["default", "native"]),
        ({"sm90": True, "qsa_native": True}, ["default", "native"]),
        ({"sm80": True}, ["default"]),
        ({"sm90": True}, ["default"]),
        ({"sm120": True}, ["default"]),
        ({"sm121": True}, ["default"]),
        ({"sm100": True}, []),
        ({"sm110": True}, []),
        ({}, []),
    ]:
        assert flashinfer_aot._gen_qsa_aot_specs(capabilities) == expected, capabilities


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "target_archs,expected",
    [
        ({(7, "5")}, True),
        ({(8, "0")}, True),
        ({(9, "0a")}, True),
        ({(10, "0a")}, False),
        ({(10, "3f")}, False),
        ({(11, "0")}, False),
        ({(12, "0f")}, False),
        ({(7, "0")}, False),
        ({(7, "2")}, False),
        ({(7, "0"), (8, "6")}, True),
        ({(7, "5"), (10, "0a")}, True),
        ({(10, "0a"), (12, "0f")}, False),
    ],
)
def test_aot_detects_native_qsa_capability(monkeypatch, target_archs, expected):
    class FakeCompilationContext:
        TARGET_CUDA_ARCHS = target_archs

        def get_nvcc_flags_list(self, supported_major_versions=None):
            return []

    monkeypatch.setattr(flashinfer_aot, "CompilationContext", FakeCompilationContext)
    monkeypatch.setattr(flashinfer_aot, "get_cuda_version", lambda: Version("13.0"))
    capabilities = flashinfer_aot.detect_sm_capabilities()
    assert capabilities["qsa_native"] is expected
    assert capabilities["sm80"] is (any(major == 8 for major, _ in target_archs))


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "cuda_version,expected",
    [
        ("11.7", False),
        ("11.8", True),
        ("11.9", True),
        ("12.0", True),
    ],
)
def test_aot_native_qsa_requires_cuda_11_8(monkeypatch, cuda_version, expected):
    class FakeCompilationContext:
        TARGET_CUDA_ARCHS = {(7, "5")}

        def get_nvcc_flags_list(self, supported_major_versions=None):
            return []

    monkeypatch.setattr(flashinfer_aot, "CompilationContext", FakeCompilationContext)
    monkeypatch.setattr(
        flashinfer_aot, "get_cuda_version", lambda: Version(cuda_version)
    )
    capabilities = flashinfer_aot.detect_sm_capabilities()
    assert capabilities["qsa_native"] is expected


@pytest.mark.cpu_only
def test_qsa_native_jit_refreshes_empty_compilation_context(monkeypatch):
    import flashinfer.jit.qsa_native as jit_qsa_native

    class FakeContext:
        def __init__(self, archs):
            self.TARGET_CUDA_ARCHS = archs
            self.arch_filters = []

        def get_nvcc_flags_list(self, *args, arch_filter=None, **kwargs):
            self.arch_filters.append(arch_filter)
            return ["-gencode=arch=compute_75,code=sm_75"]

    empty = FakeContext(set())
    populated = FakeContext({(7, "5")})
    refresh_calls = []
    specs = []

    def fake_refresh():
        refresh_calls.append(True)
        return populated

    def fake_gen_jit_spec(name, sources, extra_cuda_cflags=None):
        specs.append((name, list(sources), extra_cuda_cflags))
        return "spec"

    monkeypatch.setattr(jit_qsa_native, "current_compilation_context", empty)
    monkeypatch.setattr(
        jit_qsa_native, "refresh_current_compilation_context", fake_refresh
    )
    monkeypatch.setattr(jit_qsa_native, "gen_jit_spec", fake_gen_jit_spec)

    assert jit_qsa_native.gen_qsa_native_module() == "spec"
    assert refresh_calls == [True]
    assert populated.arch_filters == [jit_qsa_native.qsa_native_arch_supported]
    assert specs[-1][0] == "qsa_native"
    assert specs[-1][2] == ["-gencode=arch=compute_75,code=sm_75"]

    monkeypatch.setattr(jit_qsa_native, "current_compilation_context", populated)
    assert jit_qsa_native.gen_qsa_native_module() == "spec"
    assert refresh_calls == [True]
    assert populated.arch_filters[-1] is jit_qsa_native.qsa_native_arch_supported


@pytest.mark.cpu_only
def test_qsa_native_arch_filter_filters_mixed_targets(monkeypatch):
    import flashinfer.compilation_context as compilation_context
    from flashinfer.jit.qsa_native import qsa_native_arch_supported

    monkeypatch.setattr(compilation_context, "_nvcc_supports_sm107", lambda: True)
    context = object.__new__(compilation_context.CompilationContext)
    context.TARGET_CUDA_ARCHS = {
        (7, "0"),
        (7, "2"),
        (7, "5"),
        (8, "0"),
        (8, "6"),
        (8, "9"),
        (9, "0a"),
        (10, "0a"),
        (12, "0f"),
    }
    flags = context.get_nvcc_flags_list(
        arch_filter=qsa_native_arch_supported,
    )
    assert [flag for flag in flags if flag.startswith("-gencode")] == [
        "-gencode=arch=compute_75,code=sm_75",
        "-gencode=arch=compute_80,code=sm_80",
        "-gencode=arch=compute_86,code=sm_86",
        "-gencode=arch=compute_89,code=sm_89",
        "-gencode=arch=compute_90a,code=sm_90a",
    ]
    context.TARGET_CUDA_ARCHS = {(7, "0"), (7, "2")}
    with pytest.raises(RuntimeError, match="No supported CUDA architectures"):
        context.get_nvcc_flags_list(
            arch_filter=qsa_native_arch_supported,
        )
