"""
Copyright (c) 2026 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

The SM107 ``backend="cake"`` route of ``trtllm_batch_context_with_kv_cache``
over an NVFP4 K/V cache with ``use_fp16_softmax=True``.

The CPU tests hold the generated program constants to their units and check
the route selection, the grid and the refusals.  The GPU tests (SM107 only)
compare the API's output with a float reference on the dequantized cache.
"""

from __future__ import annotations

import hashlib
import json
import re

import pytest
import torch

import flashinfer
import flashinfer.cake_fmha_context_nvfp4_fp16softmax as host
from flashinfer.jit import cake_fmha_context_nvfp4_fp16softmax as loader
from flashinfer.jit import cake_program

PAGE = 64
HEAD_DIM = 128
WORKSPACE_BYTES = 128 * 1024 * 1024


# --- The generated programs (CPU) -------------------------------------------


@pytest.mark.parametrize("program", loader.PROGRAMS, ids=lambda p: p.name)
def test_program_constant_matches_its_units(program) -> None:
    assert program.kernel == "kernel_" + program.name
    assert program.targets == ("sm_107a",)
    assert program.args[-3:] == cake_program.GRID_ARGS
    assert set(program.tensors) <= set(program.args)
    kernel, binding = (p.read_text() for p in program.source_paths())
    assert 'extern "C" {' in kernel
    assert re.search(rf"__global__[^;{{]*\bvoid\s+{program.kernel}\(", kernel)
    assert f'extern "C" __global__ void {program.kernel}(' in binding
    assert f"namespace cake_binding_{program.kernel} " in binding
    assert "TVM_FFI_DLL_EXPORT_TYPED_FUNC(run, " in binding
    assert '#include "cake_ffi_checks.h"' in binding
    assert "CAKE_KERNEL_SYMBOL" not in kernel + binding
    digest = hashlib.sha256(
        kernel.encode()
        + binding.encode()
        + json.dumps(
            {"options": list(program.options_for("sm_107a")), "target": "sm_107a"},
            separators=(",", ":"),
            sort_keys=True,
        ).encode()
    ).hexdigest()[:20]
    assert program.digest("sm_107a") == digest
    flags = program.spec("sm_107a").extra_cuda_cflags
    tail = [
        *cake_program.TARGET_FLAGS["sm_107a"],
        "--fmad=false",
        *program.options_for("sm_107a"),
    ]
    assert flags[-len(tail) :] == tail
    assert "-use_fast_math" not in flags and "--use_fast_math" not in flags


def test_route_table_names_every_program_once() -> None:
    routed = list(host._ROUTES.values())
    assert sorted(routed) == sorted(set(routed))
    names = {getattr(loader, identifier).name for identifier in routed}
    assert names == {p.name for p in loader.PROGRAMS}


@pytest.mark.parametrize(
    "mask,num_qo_heads,num_kv_heads,batch_size,max_q_len,expected",
    [
        # Causal, four heads a tile: tile-major on at most 4 requests of at
        # most 2048 tokens over at least 32 head tiles, else qo-major.
        ("causal", 32, 8, 4, 2048, "CAUSAL_G4"),
        ("causal", 64, 8, 4, 2048, "CAUSAL_G4"),
        ("causal", 128, 8, 1, 1024, "CAUSAL_G4"),
        ("causal", 8, 1, 8, 2048, "CAUSAL_G4_QM"),
        ("causal", 32, 8, 1, 8192, "CAUSAL_G4_QM"),
        ("causal", 128, 8, 16, 1024, "CAUSAL_G4_QM"),
        ("causal", 16, 2, 128, 511, "CAUSAL_G4_QM"),
        ("causal", 4, 4, 2, 1703, "CAUSAL_G1_QM"),
        ("causal", 20, 4, 256, 511, "CAUSAL_G1_QM"),
        ("dense", 32, 8, 1, 8192, "DENSE_G4"),
        ("dense", 4, 4, 256, 511, "DENSE_G1_QM"),
        ("window", 32, 8, 4, 2048, "WINDOW_G4"),
    ],
)
@pytest.mark.parametrize("device_scales", [False, True])
def test_select_program(
    mask, num_qo_heads, num_kv_heads, batch_size, max_q_len, expected, device_scales
) -> None:
    identifier, program = host.select_program(
        "sm_107a",
        mask=mask,
        device_scales=device_scales,
        num_qo_heads=num_qo_heads,
        num_kv_heads=num_kv_heads,
        batch_size=batch_size,
        max_q_len=max_q_len,
    )
    assert identifier == expected + ("_DEVICE" if device_scales else "_HOST")
    assert program is getattr(loader, identifier)


def test_window_without_a_four_head_tile_has_no_program() -> None:
    selected = host.select_program(
        "sm_107a",
        mask="window",
        device_scales=False,
        num_qo_heads=20,
        num_kv_heads=4,
        batch_size=2,
        max_q_len=64,
    )
    assert selected is None


def test_launch_grid() -> None:
    # Four heads to a tile: 64 tokens a Q tile; one head: 256.
    assert host.launch_grid(
        "CAUSAL_G4_HOST", num_qo_heads=32, num_kv_heads=4, batch_size=4, max_q_len=511
    ) == (2 * 2 * 8, 4, 4)
    assert host.launch_grid(
        "CAUSAL_G4_QM_HOST",
        num_qo_heads=8,
        num_kv_heads=1,
        batch_size=8,
        max_q_len=2048,
    ) == (2 * 2 * 1, 8, 32)
    assert host.launch_grid(
        "DENSE_G1_QM_DEVICE",
        num_qo_heads=20,
        num_kv_heads=4,
        batch_size=256,
        max_q_len=511,
    ) == (2 * 5 * 4, 256, 2)


def test_unit_axes_restride_only_size_one_axes() -> None:
    cache = torch.empty(3, 64, 1, 8, dtype=torch.uint8).transpose(1, 2).contiguous()
    assert cache.stride(1) == 8  # contiguous() keeps a size-1 axis's stride
    fixed = host._unit_axes(cache)
    assert fixed.stride() == (512, 512, 8, 1)
    assert fixed.data_ptr() == cache.data_ptr() and host._strides_ok(cache, 2)


# --- On SM107 ---------------------------------------------------------------


def _on_sm107() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 7)


sm107 = pytest.mark.skipif(
    not _on_sm107(), reason="the cake NVFP4 context programs are SM107 only"
)


def _inputs(batch_size, num_kv_heads, group, q_lens, kv_lens, seed=0):
    from tests.quantization.test_nvfp4_kv_materialize import (
        _dequantize_reference,
        _random_cache,
        _swizzle_v_scales,
    )

    device = "cuda"
    generator = torch.Generator(device=device).manual_seed(seed)
    pages_per_seq = [(n + PAGE - 1) // PAGE for n in kv_lens]
    num_pages = sum(pages_per_seq) + 2
    k_data, k_scales = _random_cache(num_pages, num_kv_heads, PAGE, HEAD_DIM, generator)
    v_data, v_scales = _random_cache(num_pages, num_kv_heads, PAGE, HEAD_DIM, generator)
    page_ids = torch.randperm(num_pages, generator=generator, device=device)
    block_tables = torch.zeros(batch_size, max(pages_per_seq), dtype=torch.int32)
    start = 0
    for b, n in enumerate(pages_per_seq):
        block_tables[b, :n] = page_ids[start : start + n].cpu()
        start += n
    num_qo_heads = num_kv_heads * group
    query = (
        torch.randn(
            sum(q_lens), num_qo_heads, HEAD_DIM, device=device, generator=generator
        )
        * 0.25
    ).to(torch.float8_e4m3fn)
    return dict(
        query=query,
        k_data=k_data,
        v_data=v_data,
        k_scales=k_scales.view(torch.uint8).view(torch.float8_e4m3fn),
        v_scales=_swizzle_v_scales(v_scales)
        .view(torch.uint8)
        .view(torch.float8_e4m3fn),
        k_ref=_dequantize_reference(k_data, k_scales).float(),
        v_ref=_dequantize_reference(v_data, v_scales).float(),
        block_tables=block_tables.to(device),
        pages_per_seq=pages_per_seq,
        seq_lens=torch.tensor(kv_lens, dtype=torch.int32, device=device),
        cum_q=torch.tensor(
            [0, *torch.tensor(q_lens).cumsum(0).tolist()],
            dtype=torch.int32,
            device=device,
        ),
        q_lens=list(q_lens),
        kv_lens=list(kv_lens),
        group=group,
    )


def _window_bounds(q_lens, kv_lens, window):
    starts, ends = [], []
    for q_len, kv_len in zip(q_lens, kv_lens, strict=True):
        for i in range(q_len):
            pos = kv_len - q_len + i
            starts.append(max(0, pos - window + 1))
            ends.append(pos)
    return (
        torch.tensor(starts, dtype=torch.int32, device="cuda"),
        torch.tensor(ends, dtype=torch.int32, device="cuda"),
    )


def _reference(data, sm_scale, scale_v, mask, bounds=None):
    out = torch.empty(data["query"].shape, dtype=torch.float32, device="cuda")
    cum_q = data["cum_q"].tolist()
    for b, (q_len, kv_len) in enumerate(
        zip(data["q_lens"], data["kv_lens"], strict=True)
    ):
        pages = data["block_tables"][b, : data["pages_per_seq"][b]].long()
        k = data["k_ref"][pages].transpose(0, 1).flatten(1, 2)[:, :kv_len]
        v = data["v_ref"][pages].transpose(0, 1).flatten(1, 2)[:, :kv_len]
        k = k.repeat_interleave(data["group"], 0)
        v = v.repeat_interleave(data["group"], 0)
        q = data["query"][cum_q[b] : cum_q[b + 1]].float().transpose(0, 1)
        scores = q @ k.transpose(1, 2) * sm_scale
        kv_pos = torch.arange(kv_len, device="cuda")[None]
        if mask == "causal":
            q_pos = torch.arange(kv_len - q_len, kv_len, device="cuda")[:, None]
            scores = scores.masked_fill(kv_pos > q_pos, float("-inf"))
        elif mask == "window":
            lo = bounds[0][cum_q[b] : cum_q[b + 1], None]
            hi = bounds[1][cum_q[b] : cum_q[b + 1], None]
            scores = scores.masked_fill((kv_pos < lo) | (kv_pos > hi), float("-inf"))
        out[cum_q[b] : cum_q[b + 1]] = (scores.softmax(-1) @ v).transpose(
            0, 1
        ) * scale_v
    return out


def _call(
    data,
    *,
    causal,
    device_scales,
    kv_layout="HND",
    bounds=None,
    out=None,
    scale_v=1.0,
    scales=None,
    workspace=None,
):
    sm_scale = HEAD_DIM**-0.5
    k_data, v_data = data["k_data"], data["v_data"]
    k_scales, v_scales = data["k_scales"], data["v_scales"]
    if kv_layout == "NHD":
        k_data, v_data = k_data.transpose(1, 2), v_data.transpose(1, 2)
        k_scales, v_scales = k_scales.transpose(1, 2), v_scales.transpose(1, 2)
    bmm1, bmm2 = sm_scale, scale_v
    if scales is not None:
        bmm1, bmm2 = scales
    elif device_scales:
        bmm1 = torch.tensor([sm_scale], dtype=torch.float32, device="cuda")
        bmm2 = torch.tensor([scale_v], dtype=torch.float32, device="cuda")
    if workspace is None:
        workspace = torch.zeros(WORKSPACE_BYTES, dtype=torch.uint8, device="cuda")
    out = (
        torch.empty(data["query"].shape, dtype=torch.float16, device="cuda")
        if out is None
        else out
    )
    flashinfer.prefill.trtllm_batch_context_with_kv_cache(
        query=data["query"],
        kv_cache=(k_data, v_data),
        workspace_buffer=workspace,
        block_tables=data["block_tables"],
        seq_lens=data["seq_lens"],
        max_q_len=max(data["q_lens"]),
        max_kv_len=max(data["kv_lens"]),
        bmm1_scale=bmm1,
        bmm2_scale=bmm2,
        batch_size=len(data["q_lens"]),
        cum_seq_lens_q=data["cum_q"],
        cum_seq_lens_kv=None,
        out=out,
        kv_layout=kv_layout,
        kv_cache_sf=(k_scales, v_scales),
        causal=causal,
        use_fp16_softmax=True,
        backend="cake",
        variable_window_token_starts=None if bounds is None else bounds[0],
        variable_window_token_ends=None if bounds is None else bounds[1],
    )
    return out


def _assert_close(out, ref):
    # FP16 softmax with E4M3 probabilities: compare each half of the head dim
    # by per-token cosine, and the whole output elementwise.
    for out_half, ref_half in zip(
        out.float().chunk(2, -1), ref.chunk(2, -1), strict=True
    ):
        cos = torch.nn.functional.cosine_similarity(
            out_half.flatten(1), ref_half.flatten(1), dim=-1
        )
        assert cos.min() > 0.99, f"min per-token cosine {cos.min():.4f}"
    torch.testing.assert_close(out.float(), ref, atol=0.2, rtol=0.1)


# The page-64 shapes of test_trtllm_batch_prefill's TRTLLM_BATCH_PREFILL_SHAPES
# (batch_size, num_kv_heads, head_grp_size), at its max_q_len 511 and
# max_kv_len 2047 draw.
SHAPES = [(4, 4, 8), (128, 2, 8), (256, 4, 1), (256, 4, 5)]


def _lengths(batch_size):
    torch.manual_seed(0)
    q_lens = torch.randint(1, 512, (batch_size,), dtype=torch.int32)
    q_lens[-1] = 511
    cached = torch.randint(0, 2048, (batch_size,), dtype=torch.int32)
    cached[-1] = 2047
    return q_lens.tolist(), (q_lens + cached).tolist()


@sm107
@pytest.mark.parametrize("batch_size,num_kv_heads,group", SHAPES)
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("device_scales", [False, True])
def test_matches_reference(
    batch_size, num_kv_heads, group, causal, device_scales
) -> None:
    q_lens, kv_lens = _lengths(batch_size)
    data = _inputs(batch_size, num_kv_heads, group, q_lens, kv_lens)
    out = _call(data, causal=causal, device_scales=device_scales, scale_v=0.5)
    ref = _reference(data, HEAD_DIM**-0.5, 0.5, "causal" if causal else "dense")
    _assert_close(out, ref)


@sm107
@pytest.mark.parametrize("num_kv_heads", [1, 3])
def test_nhd_layout_matches_hnd(num_kv_heads) -> None:
    data = _inputs(3, num_kv_heads, 4, [300, 17, 64], [1000, 17, 700])
    hnd = _call(data, causal=True, device_scales=False)
    nhd = _call(data, causal=True, device_scales=False, kv_layout="NHD")
    assert torch.equal(hnd, nhd)
    _assert_close(hnd, _reference(data, HEAD_DIM**-0.5, 1.0, "causal"))


@sm107
@pytest.mark.parametrize("window", [1, 300, 4096])
def test_variable_window_matches_reference(window) -> None:
    q_lens, kv_lens = [300, 200, 1], [1300, 200, 65]
    data = _inputs(3, 2, 4, q_lens, kv_lens)
    bounds = _window_bounds(q_lens, kv_lens, window)
    out = _call(data, causal=True, device_scales=True, bounds=bounds)
    _assert_close(out, _reference(data, HEAD_DIM**-0.5, 1.0, "window", bounds))


@sm107
def test_cuda_graph_replay_matches_eager() -> None:
    data = _inputs(4, 4, 8, [355, 137, 421, 511], [1190, 900, 2152, 2558])
    scales = (
        torch.tensor([HEAD_DIM**-0.5], dtype=torch.float32, device="cuda"),
        torch.tensor([1.0], dtype=torch.float32, device="cuda"),
    )
    workspace = torch.zeros(WORKSPACE_BYTES, dtype=torch.uint8, device="cuda")
    kwargs = dict(causal=True, device_scales=True, scales=scales, workspace=workspace)
    eager = _call(data, **kwargs)
    out = torch.full_like(eager, float("nan"))
    _call(data, out=out, **kwargs)  # warm the JIT module
    out.fill_(float("nan"))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _call(data, out=out, **kwargs)
    out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, eager)


@sm107
@pytest.mark.parametrize(
    "change,message",
    [
        (dict(use_fp16_softmax=False), "use_fp16_softmax"),
        (dict(window_left=127), "causal, dense and variable-window"),
        (dict(return_lse=True), "no LSE"),
    ],
)
def test_refuses_what_it_does_not_serve(change, message) -> None:
    data = _inputs(1, 1, 4, [64], [64])
    kwargs = dict(
        query=data["query"],
        kv_cache=(data["k_data"], data["v_data"]),
        workspace_buffer=torch.zeros(WORKSPACE_BYTES, dtype=torch.uint8, device="cuda"),
        block_tables=data["block_tables"],
        seq_lens=data["seq_lens"],
        max_q_len=64,
        max_kv_len=64,
        bmm1_scale=HEAD_DIM**-0.5,
        bmm2_scale=1.0,
        batch_size=1,
        cum_seq_lens_q=data["cum_q"],
        cum_seq_lens_kv=None,
        out=torch.empty(data["query"].shape, dtype=torch.float16, device="cuda"),
        kv_cache_sf=(data["k_scales"], data["v_scales"]),
        use_fp16_softmax=True,
        backend="cake",
    )
    kwargs.update(change)
    with pytest.raises(NotImplementedError, match=message):
        flashinfer.prefill.trtllm_batch_context_with_kv_cache(**kwargs)
