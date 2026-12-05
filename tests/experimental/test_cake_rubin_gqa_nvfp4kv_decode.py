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

Backend suite of the Cake NVFP4-KV paged GQA decode on Rubin
(``flashinfer.experimental.cake_rubin_gqa_nvfp4kv_decode``): every program
against an FP32 reference over the dequantized cache, split launches and their
counters, CUDA-graph replay, a strided query, repeated launches bit for bit and
the refusals (GPU, SM107); the registry, ``build.json``, the plan and the
program choice (CPU).

The suite imports only the package; the public route's tests are in
``test_cake_rubin_gqa_nvfp4kv_decode_api.py``.
"""

import json
import math
from pathlib import Path

import pytest
import torch

from flashinfer.experimental.cake_rubin_gqa_nvfp4kv_decode import (
    cake_backend,
    cake_jit,
)

PACKAGE_DIR = Path(cake_jit.__file__).resolve().parent
D = 128
# The decode's tolerance: each code times its block scale is exact in E4M3 for
# the power-of-two scales below, P is E4M3; V's values are 3 to 12 in
# magnitude with one sign per (KV head, dim), so a typical |O| is several units.
ATOL, RTOL = 1.0, 0.1
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
E2M1 += tuple(-v for v in E2M1)
Q_SCALE = 3 / 64
K_SCALE = 1 / 3.9


def _device_or_skip() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    index = torch.cuda.current_device()
    capability = tuple(torch.cuda.get_device_capability(index))
    if cake_jit.arch_for_capability(capability) is None:
        pytest.skip(
            f"compute capability {capability} is not an exported target {cake_jit.ARCHES}"
        )
    if not (PACKAGE_DIR / "build.json").exists():
        pytest.skip("the package has no build.json yet (not exported)")
    return torch.device("cuda", index)


def _swizzle_v(scales: torch.Tensor) -> torch.Tensor:
    """V's 4-token interleave within each (page, head): [p, h, t, 8] -> same."""
    p, h, t, g = scales.shape
    return (
        scales.reshape(p, h, t // 4, 4, g // 2, 2)
        .permute(0, 1, 2, 4, 5, 3)
        .reshape(p, h, t, g)
    )


def _unswizzle_v(scales: torch.Tensor) -> torch.Tensor:
    p, h, t, g = scales.shape
    return (
        scales.reshape(p, h, t // 4, g // 2, 2, 4)
        .permute(0, 1, 2, 5, 3, 4)
        .reshape(p, h, t, g)
    )


def _case(batch, heads_q, heads_kv, lens, page, out_dtype, device, *, seed=0):
    """FP8 queries over random NVFP4 pages (K: uniform codes, scales from
    {0.5, 1, 2}; V: magnitudes 3, 4 or 6 with a sign per (head, dim), scales
    from {1, 2}), pages shuffled, the table one entry longer than needed."""
    g = torch.Generator(device=device).manual_seed(seed)
    lens = [int(n) for n in lens]
    width = max(1, -(-max(lens) // page)) + 1
    pages = batch * width

    def randint(high, *shape):
        return torch.randint(0, high, shape, generator=g, device=device)

    def e4m3(values, index):
        table = torch.tensor(values, device=device).to(torch.float8_e4m3fn)
        return table[index]

    k_codes = randint(256, pages, heads_kv, page, 64).to(torch.uint8)
    k_scales = e4m3((0.5, 1.0, 2.0), randint(3, pages, heads_kv, page, 8))
    sign = (randint(2, heads_kv, D) * 8)[None, :, None, :]
    v_nib = ((randint(3, pages, heads_kv, page, D) + 5) | sign).to(torch.uint8)
    v_codes = (v_nib[..., 0::2] | (v_nib[..., 1::2] << 4)).to(torch.uint8)
    v_scales = _swizzle_v(e4m3((1.0, 2.0), randint(2, pages, heads_kv, page, 8)))
    query = (torch.randn(batch, heads_q, D, generator=g, device=device) * 64).to(
        torch.float8_e4m3fn
    )
    table = torch.randperm(pages, generator=g, device=device).int().view(batch, width)
    seq_lens = torch.tensor(lens, dtype=torch.int32, device=device)
    out = torch.empty(batch, heads_q, D, dtype=out_dtype, device=device)
    scale = Q_SCALE * K_SCALE / math.sqrt(D)
    return dict(
        query=query,
        k_codes=k_codes,
        v_codes=v_codes,
        k_scales=k_scales,
        v_scales=v_scales,
        block_tables=table,
        seq_lens=seq_lens,
        out=out,
        lens=lens,
        bmm1_scale=scale,
    )


def _dequant(codes, scales):
    lut = torch.tensor(E2M1, device=codes.device)
    nib = torch.stack((codes & 15, codes >> 4), dim=-1).flatten(-2).long()
    vals = lut[nib].unflatten(-1, (-1, 16))
    return (vals * scales.float()[..., None]).flatten(-2)


def _reference(c, bmm2_scale=1.0):
    k = _dequant(c["k_codes"], c["k_scales"])
    v = _dequant(c["v_codes"], _unswizzle_v(c["v_scales"]))
    batch, heads_q, _ = c["query"].shape
    heads_kv = k.shape[1]
    page = k.shape[2]
    out = torch.zeros(batch, heads_q, D, device=k.device)
    for b, n in enumerate(c["lens"]):
        if n == 0:
            continue
        ids = c["block_tables"][b, : -(-n // page)].long()
        kb = k[ids].transpose(0, 1).reshape(heads_kv, -1, D)[:, :n]
        vb = v[ids].transpose(0, 1).reshape(heads_kv, -1, D)[:, :n]
        q = c["query"][b].float().view(heads_kv, -1, D)
        p = torch.softmax(q @ kb.transpose(1, 2) * c["bmm1_scale"], dim=-1)
        out[b] = (p @ vb).reshape(heads_q, D) * bmm2_scale
    return out


def _run(c, *, workspace=None, counters=None, max_seq_len=None, **kw):
    device = c["query"].device
    batch, heads_kv = c["query"].shape[0], c["k_codes"].shape[1]
    if workspace is None:
        workspace = torch.empty(64 << 20, dtype=torch.uint8, device=device)
    if counters is None:
        counters = torch.zeros(
            cake_backend.counter_bytes(batch, heads_kv),
            dtype=torch.uint8,
            device=device,
        )
    return cake_backend.paged_decode(
        kw.get("query", c["query"]),
        c["k_codes"],
        c["v_codes"],
        c["k_scales"],
        c["v_scales"],
        c["block_tables"],
        c["seq_lens"],
        max(c["lens"]) if max_seq_len is None else max_seq_len,
        bmm1_scale=c["bmm1_scale"],
        bmm2_scale=kw.get("bmm2_scale", 1.0),
        out=c["out"],
        workspace=workspace,
        counters=counters,
    )


def _check(out, ref, lens):
    live = torch.tensor([n > 0 for n in lens], device=out.device)
    torch.testing.assert_close(
        out.float()[live], ref[live], atol=ATOL, rtol=RTOL, check_dtype=False
    )


# --------------------------------------------------------------------------- GPU

# (batch, query heads, KV heads, KV lengths): the served one-token NVFP4 shapes of
# tests/attention/test_trtllm_gen_attention_decode.py (groups 1 and 5), the
# grouped heads of the larger query tile, ragged rows ending inside a page and
# a block, one-token and empty requests.
SHAPES = [
    (4, 2, 2, [96, 37, 57, 111]),
    (4, 10, 2, [96, 37, 57, 111]),
    (3, 8, 1, [512, 33, 129]),
    (4, 14, 2, [1000, 1, 256, 77]),
    (2, 32, 2, [2560, 300]),
    (8, 96, 8, [4096, 127, 0, 1, 64, 65, 128, 129]),
]


@pytest.mark.parametrize("out_dtype", [torch.float8_e4m3fn, torch.bfloat16])
@pytest.mark.parametrize("page", [16, 32, 64])
@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: f"b{s[0]}h{s[1]}kv{s[2]}")
def test_decode_matches_reference(out_dtype, page, shape):
    device = _device_or_skip()
    batch, hq, hkv, lens = shape
    c = _case(batch, hq, hkv, lens, page, out_dtype, device)
    _run(c)
    _check(c["out"], _reference(c), lens)


@pytest.mark.parametrize("page", [16, 64])
def test_split_launch_merges_and_leaves_counters_zero(page):
    device = _device_or_skip()
    c = _case(1, 8, 1, [16384], page, torch.float8_e4m3fn, device, seed=3)
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    splits, _ = cake_backend.plan(1, 1, 16384, sm_count, 8)
    assert splits > 1
    counters = torch.zeros(4, dtype=torch.uint8, device=device)
    _run(c, counters=counters)
    first = c["out"].clone()
    assert torch.count_nonzero(counters).item() == 0
    _check(first, _reference(c), c["lens"])
    _run(c, counters=counters)
    assert torch.equal(first.view(torch.uint8), c["out"].view(torch.uint8))


def test_bmm2_scale_scales_the_output():
    device = _device_or_skip()
    c = _case(2, 16, 2, [700, 33], 32, torch.bfloat16, device, seed=5)
    _run(c, bmm2_scale=0.5)
    _check(c["out"], _reference(c, bmm2_scale=0.5), c["lens"])


def test_strided_query_rows_are_read_in_place():
    device = _device_or_skip()
    c = _case(4, 10, 2, [96, 37, 57, 111], 32, torch.bfloat16, device, seed=2)
    _run(c)
    dense = c["out"].clone()
    wide = torch.zeros(4, 10, 2 * D, dtype=torch.float8_e4m3fn, device=device)
    wide[..., :D] = c["query"]
    _run(c, query=wide[..., :D])
    assert torch.equal(dense.view(torch.uint8), c["out"].view(torch.uint8))


def test_cuda_graph_replay_reads_current_lengths():
    device = _device_or_skip()
    c = _case(4, 32, 4, [3000, 2000, 1000, 17], 64, torch.float8_e4m3fn, device)
    workspace = torch.empty(64 << 20, dtype=torch.uint8, device=device)
    counters = torch.zeros(4 * 4 * 4, dtype=torch.uint8, device=device)
    _run(c, workspace=workspace, counters=counters, max_seq_len=3000)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _run(c, workspace=workspace, counters=counters, max_seq_len=3000)
    c["lens"] = [1, 2999, 129, 3000]
    c["seq_lens"].copy_(torch.tensor(c["lens"], dtype=torch.int32))
    graph.replay()
    torch.cuda.synchronize()
    _check(c["out"], _reference(c), c["lens"])
    assert torch.count_nonzero(counters).item() == 0


@pytest.mark.parametrize(
    "mutate, match",
    [
        ("interleaved_pool", "no view as rows"),
        ("group_17", "at most 16 query heads"),
        ("head_dim_64", "head_dim 128"),
        ("page_8", "page sizes"),
        ("small_workspace", "workspace holds"),
        ("no_counters", "counter buffer"),
        ("int64_table", "int32"),
    ],
)
def test_refusals_name_the_reason(mutate, match):
    device = _device_or_skip()
    c = _case(1, 8, 1, [16384], 16, torch.bfloat16, device)
    kw = {}
    if mutate == "interleaved_pool":
        both = torch.stack([c["k_codes"], c["v_codes"]], dim=1)
        c["k_codes"], c["v_codes"] = both.unbind(1)
    elif mutate == "group_17":
        c["query"] = torch.zeros(1, 17, D, dtype=torch.float8_e4m3fn, device=device)
        c["out"] = torch.empty(1, 17, D, dtype=torch.bfloat16, device=device)
    elif mutate == "head_dim_64":
        c["query"] = torch.zeros(1, 8, 64, dtype=torch.float8_e4m3fn, device=device)
    elif mutate == "page_8":
        for key in ("k_codes", "v_codes", "k_scales", "v_scales"):
            c[key] = c[key].reshape(-1, 1, 8, c[key].shape[-1])
    elif mutate == "small_workspace":
        kw["workspace"] = torch.empty(16, dtype=torch.uint8, device=device)
    elif mutate == "no_counters":
        kw["counters"] = None
    elif mutate == "int64_table":
        c["block_tables"] = c["block_tables"].long()
    with pytest.raises(ValueError, match=match):
        if mutate == "no_counters":
            cake_backend.paged_decode(
                c["query"],
                c["k_codes"],
                c["v_codes"],
                c["k_scales"],
                c["v_scales"],
                c["block_tables"],
                c["seq_lens"],
                16384,
                bmm1_scale=1.0,
                bmm2_scale=1.0,
                out=c["out"],
                workspace=torch.empty(64 << 20, dtype=torch.uint8, device=device),
                counters=None,
            )
        else:
            _run(c, **kw)


# --------------------------------------------------------------------------- CPU


def test_registry_and_build_manifest():
    manifest = json.loads((PACKAGE_DIR / "build.json").read_text())
    libraries = {entry["name"]: entry for entry in manifest["libraries"]}
    builds = set()
    for name, record in cake_jit.MODULES.items():
        assert record["arches"] == ["sm_107a"]
        entry = libraries[cake_jit.library_name(name, "sm_107a")]
        assert entry["arch"] == "sm_107a"
        assert record["kernel"] == record["library"] == name
        assert record["stage"] == "decode" and record["ffi_entry"] == "run"
        assert record["variant"] == "swapab"
        assert record["grid_rule"] == {"kind": "persistent_items"}
        assert record["workspace_rule"] == {"kind": "split_parts"}
        launch = record["launch"]
        assert tuple(launch["cluster"]) == (1, 1, 1)
        assert launch["cooperative"] is False and launch["use_pdl"] is False
        plan = record["arg_plan"]
        assert [key for kind, key in plan if kind == "grid"] == [
            "grid_x",
            "grid_y",
            "grid_z",
        ]
        assert {key for kind, key in plan if kind != "grid"} == set(record["logical"])
        build = record["build"]
        builds.add((build["out"], build["n_q"], build["page_size"]))
    assert builds == {
        (out, n_q, page)
        for out in ("e4m3", "bf16")
        for n_q in (8, 16)
        for page in (16, 32, 64)
    }


@pytest.mark.parametrize(
    "out, group, page, served",
    [
        ("e4m3", 1, 16, 8),
        ("e4m3", 8, 64, 8),
        ("bf16", 9, 32, 16),
        ("bf16", 16, 16, 16),
        ("e4m3", 17, 16, None),
    ],
)
def test_program_choice(out, group, page, served):
    n_q = cake_backend.query_tile(group)
    assert n_q == served
    if n_q is not None:
        name = cake_jit.record_for(
            "swapab", "sm_107a", page_size=page, n_q=n_q, out=out
        )
        assert name is not None
        assert cake_jit.MODULES[name]["build"]["page_size"] == page


@pytest.mark.parametrize(
    "batch, heads_kv, max_len, sms, n_q, want",
    [
        (1, 1, 5000, 212, 8, (20, 2)),  # 40 blocks, two a split
        (1, 1, 32768, 212, 8, (86, 3)),  # the merge staging caps n_q 8 at 96, re-evened
        (1, 1, 32768, 212, 16, (43, 6)),  # and n_q 16 at 48
        (4, 8, 32768, 212, 8, (6, 43)),  # one wave of the SMs
        (256, 8, 1024, 212, 8, (1, 8)),  # more items than SMs: no split
        (2, 4, 0, 212, 8, (1, 1)),  # empty: one block
    ],
)
def test_plan(batch, heads_kv, max_len, sms, n_q, want):
    got = cake_backend.plan(batch, heads_kv, max_len, sms, n_q)
    assert got == want
    splits, per = got
    blocks = max(1, -(-max_len // cake_backend.BLOCK_N))
    assert (splits - 1) * per < blocks <= splits * per
    assert splits * n_q * 2 <= 1536


def test_buffers():
    assert cake_backend.workspace_bytes(4, 2, 1) == 0
    assert cake_backend.workspace_bytes(4, 2, 3) == 24 * (16 * 128 + 32) * 4
    assert cake_backend.counter_bytes(4, 2) == 32


def test_unsupported_reason():
    base = dict(
        q_len_per_req=1,
        cum_seq_lens_q=None,
        max_seq_len=110,
        window_left=-1,
        sinks=None,
        mask=None,
        skip_softmax_threshold_scale_factor=None,
        enable_block_sparse_attention=False,
        uses_shared_paged_kv_idx=True,
        bmm1_scale=0.1,
        bmm2_scale=1.0,
        bmm1_scale_log2=None,
        out_dtype=torch.float8_e4m3fn,
        return_lse=False,
        lse=None,
    )
    assert cake_backend.unsupported_reason(**base) is None
    # A window that cannot bind below max_seq_len, and the inert skip-softmax probe.
    assert cake_backend.unsupported_reason(**{**base, "window_left": 127}) is None
    assert (
        cake_backend.unsupported_reason(
            **{**base, "skip_softmax_threshold_scale_factor": 1e-30}
        )
        is None
    )
    for change in (
        {"q_len_per_req": 2},
        {"window_left": 64},
        {"sinks": [torch.zeros(1)]},
        {"uses_shared_paged_kv_idx": False},
        {"bmm1_scale": torch.ones(1)},
        {"out_dtype": torch.uint8},
        {"return_lse": True},
        {"skip_softmax_threshold_scale_factor": 0.5},
    ):
        assert cake_backend.unsupported_reason(**{**base, **change}) is not None
