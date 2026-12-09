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

Direct tests for the trtllm-gen MoE weight-preparation helpers.

vLLM and SGLang call ``get_w2_permute_indices_with_cache`` and
``_maybe_get_cached_w3_w1_permute_indices`` while loading weights. Until now
they were covered only through end-to-end MoE runs on SM100/SM103, so a wrong
permutation or a cache-key collision showed up as a numerics failure with no
pointer to the cause. These tests pin the row mappings against independent
references and check that every argument that changes the permutation is in
the cache key.
"""

import pytest
import torch

from flashinfer.fused_moe.core import (
    _maybe_get_cached_w3_w1_permute_indices,
    get_reorder_rows_for_gated_act_gemm_row_indices,
    get_w2_permute_indices_with_cache,
)
from flashinfer.tllm_enums import DtypeTrtllmGen, deduce_trtllm_gen_tensor_dtype
from flashinfer.utils import (
    get_shuffle_matrix_a_row_indices,
    get_shuffle_matrix_sf_a_row_indices,
)

# Destination row of source row r inside one shuffle block (from the trtllm-gen
# epilogue layout). Written out here rather than imported so a change to the
# library tables is caught.
_BLK16 = [0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15]
_BLK32 = [0, 8, 16, 24, 1, 9, 17, 25, 2, 10, 18, 26, 3, 11, 19, 27]
_BLK32 += [4, 12, 20, 28, 5, 13, 21, 29, 6, 14, 22, 30, 7, 15, 23, 31]


def _ref_shuffle(m: int, epilogue_tile_m: int) -> torch.Tensor:
    block = 32 if epilogue_tile_m % 128 == 0 else 16
    row_map = _BLK32 if block == 32 else _BLK16
    gather = [0] * m
    for src in range(m):
        dst = (src // block) * block + row_map[src % block]
        gather[dst] = src
    return torch.tensor(gather, dtype=torch.long)


def _ref_gated_reorder(m: int) -> torch.Tensor:
    half = m // 2
    out = []
    for i in range(half):
        out += [i, half + i]
    return torch.tensor(out, dtype=torch.long)


def _is_permutation(idx: torch.Tensor, m: int) -> bool:
    return idx.numel() == m and torch.equal(
        torch.sort(idx).values, torch.arange(m, dtype=idx.dtype)
    )


@pytest.mark.parametrize("epilogue_tile_m", [64, 128, 256])
@pytest.mark.parametrize("m", [128, 256, 768])
def test_shuffle_row_indices_match_reference(m, epilogue_tile_m):
    w = torch.empty(m, 8, dtype=torch.uint8)
    idx = get_shuffle_matrix_a_row_indices(w, epilogue_tile_m)
    assert idx.dtype == torch.long
    assert _is_permutation(idx, m)
    assert torch.equal(idx, _ref_shuffle(m, epilogue_tile_m))


def test_shuffle_row_indices_literal_block32():
    # One 32-row block: output row j takes input row 4 * (j % 8) + j // 8.
    idx = get_shuffle_matrix_a_row_indices(torch.empty(32, 1), epilogue_tile_m=128)
    expected = [4 * (j % 8) + j // 8 for j in range(32)]
    assert idx.tolist() == expected


@pytest.mark.parametrize("epilogue_tile_m, block", [(64, 16), (128, 32)])
def test_shuffle_row_indices_rejects_unaligned_rows(epilogue_tile_m, block):
    with pytest.raises(AssertionError, match=f"multiple of {block}"):
        get_shuffle_matrix_a_row_indices(
            torch.empty(block + 8, 4), epilogue_tile_m=epilogue_tile_m
        )


@pytest.mark.parametrize("dtype", [torch.uint8, torch.bfloat16])
@pytest.mark.parametrize("num_elts_per_sf", [16, 32])
def test_sf_shuffle_equals_row_shuffle(dtype, num_elts_per_sf):
    w = torch.empty(256, 4, dtype=dtype)
    sf = get_shuffle_matrix_sf_a_row_indices(w, 128, num_elts_per_sf=num_elts_per_sf)
    assert torch.equal(sf, get_shuffle_matrix_a_row_indices(w, 128))


def test_sf_shuffle_requires_128_rows():
    with pytest.raises(AssertionError, match="multiple of 128"):
        get_shuffle_matrix_sf_a_row_indices(torch.empty(64, 4, dtype=torch.uint8), 128)


@pytest.mark.parametrize("m", [2, 16, 256])
def test_gated_reorder_interleaves_halves(m):
    idx = get_reorder_rows_for_gated_act_gemm_row_indices(torch.empty(m, 4))
    assert torch.equal(idx, _ref_gated_reorder(m))


def test_gated_reorder_rejects_odd_rows():
    with pytest.raises(AssertionError, match="even"):
        get_reorder_rows_for_gated_act_gemm_row_indices(torch.empty(3, 4))


@pytest.mark.parametrize("num_elts_per_sf", [None, 16, 32])
@pytest.mark.parametrize("is_gated", [True, False])
def test_w3_w1_indices_compose_reorder_then_shuffle(is_gated, num_elts_per_sf):
    m = 256
    w = torch.empty(m, 4, dtype=torch.uint8)
    idx = _maybe_get_cached_w3_w1_permute_indices(
        {}, w, 128, num_elts_per_sf=num_elts_per_sf, is_gated_act_gemm=is_gated
    )
    reorder = _ref_gated_reorder(m) if is_gated else torch.arange(m)
    assert torch.equal(idx, reorder[_ref_shuffle(m, 128)])
    # Applied to the rows it must equal the two steps done one after another.
    rows = torch.arange(m * 4, dtype=torch.int32).reshape(m, 4)
    assert torch.equal(rows[idx], rows[reorder][_ref_shuffle(m, 128)])


@pytest.mark.parametrize("num_elts_per_sf", [None, 16])
def test_w2_indices_are_the_row_shuffle(num_elts_per_sf):
    w = torch.empty(256, 4, dtype=torch.uint8)
    idx = get_w2_permute_indices_with_cache({}, w, 64, num_elts_per_sf=num_elts_per_sf)
    assert torch.equal(idx, _ref_shuffle(256, 64))


def _w3_w1(cache, w, **kw):
    args = dict(epilogue_tile_m=128, num_elts_per_sf=None, is_gated_act_gemm=True)
    args.update(kw)
    return _maybe_get_cached_w3_w1_permute_indices(cache, w, **args)


def _w2(cache, w, **kw):
    args = dict(epilogue_tile_m=128, num_elts_per_sf=None, is_gated_act_gemm=None)
    args.update(kw)
    return get_w2_permute_indices_with_cache(cache, w, **args)


@pytest.mark.parametrize("helper", [_w3_w1, _w2], ids=["w3_w1", "w2"])
def test_cache_hit_returns_the_cached_tensor(helper):
    cache = {}
    w = torch.empty(256, 4, dtype=torch.uint8)
    first = helper(cache, w)
    assert len(cache) == 1
    assert helper(cache, torch.empty(256, 4, dtype=torch.uint8)) is first
    assert len(cache) == 1


@pytest.mark.parametrize(
    "helper, change",
    [
        (_w3_w1, {"epilogue_tile_m": 64}),
        (_w3_w1, {"num_elts_per_sf": 16}),
        (_w3_w1, {"is_gated_act_gemm": False}),
        (_w2, {"epilogue_tile_m": 64}),
        (_w2, {"num_elts_per_sf": 16}),
        (_w2, {"is_gated_act_gemm": True}),
    ],
    ids=lambda v: v.__name__.strip("_") if callable(v) else next(iter(v)),
)
def test_every_permutation_argument_is_in_the_cache_key(helper, change):
    # A key that ignored one of these would hand back an earlier caller's
    # permutation, which differs (or, for w2's gated flag, is kept apart on
    # purpose; see get_w2_permute_indices_with_cache).
    cache = {}
    w = torch.empty(256, 4, dtype=torch.uint8)
    base = helper(cache, w)
    other = helper(cache, w, **change)
    assert len(cache) == 2
    assert other is not base


def test_shared_cache_separates_w3_w1_from_w2():
    # One dict may serve both helpers. With every other key field equal, only
    # the helper namespace keeps w2 from receiving the gated w3_w1 reorder.
    cache = {}
    w = torch.empty(256, 4, dtype=torch.uint8)
    a = _w3_w1(cache, w, is_gated_act_gemm=True)
    b = _w2(cache, w, is_gated_act_gemm=True)
    assert len(cache) == 2
    assert torch.equal(b, _ref_shuffle(256, 128))
    assert not torch.equal(a, b)


@pytest.mark.parametrize("helper", [_w3_w1, _w2], ids=["w3_w1", "w2"])
def test_cache_key_ignores_device(helper):
    # Documents current behaviour: the key has no device, so a dict shared
    # across devices returns indices that live on the first caller's device.
    # Every in-tree caller and vLLM/SGLang keep one dict per device-local
    # layer, so this is a contract for callers rather than a bug today.
    cache = {}
    helper(cache, torch.empty(256, 4, dtype=torch.uint8))
    meta = helper(cache, torch.empty(256, 4, dtype=torch.uint8, device="meta"))
    assert meta.device.type == "cpu"


# ---------------------------------------------------------------------------
# deduce_trtllm_gen_tensor_dtype
# ---------------------------------------------------------------------------


def test_deduce_bf16_ignores_scale():
    x = torch.empty(4, 64, dtype=torch.bfloat16)
    assert deduce_trtllm_gen_tensor_dtype(x, None) == DtypeTrtllmGen.Bfloat16


def test_deduce_fp8_per_tensor_vs_block_scaled():
    x = torch.empty(4, 64, dtype=torch.float8_e4m3fn)
    assert deduce_trtllm_gen_tensor_dtype(x, None) == DtypeTrtllmGen.E4m3
    scale = torch.empty(4, 2, dtype=torch.uint8)
    assert deduce_trtllm_gen_tensor_dtype(x, scale) == DtypeTrtllmGen.MxE4m3


@pytest.mark.parametrize(
    "shape",
    [(4, 64), (3, 128), (8, 16, 512)],  # activations [T, H/2], weights [E, M, K/2]
)
def test_deduce_fp4_nvfp4_vs_mxfp4_from_scale_count(shape):
    x = torch.empty(shape, dtype=torch.uint8)  # two e2m1 values per byte
    elems = x.numel() * 2
    nvfp4_scale = torch.empty(elems // 16, dtype=torch.uint8)
    mxfp4_scale = torch.empty(elems // 32, dtype=torch.uint8)
    assert deduce_trtllm_gen_tensor_dtype(x, nvfp4_scale) == DtypeTrtllmGen.E2m1
    assert deduce_trtllm_gen_tensor_dtype(x, mxfp4_scale) == DtypeTrtllmGen.MxE2m1


def test_deduce_fp4_requires_scale():
    with pytest.raises(AssertionError, match="Scale tensor must be provided"):
        deduce_trtllm_gen_tensor_dtype(torch.empty(4, 64, dtype=torch.uint8), None)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.int8])
def test_deduce_rejects_unsupported_dtypes(dtype):
    with pytest.raises(ValueError, match="Unsupported trtllm-gen input tensor"):
        deduce_trtllm_gen_tensor_dtype(torch.empty(4, 64, dtype=dtype), None)
