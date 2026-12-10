# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Compact public-interface acceptance coverage for PrimTS FMHA decode."""

from __future__ import annotations

from dataclasses import dataclass, replace
import inspect
import math
from types import SimpleNamespace
from typing import Literal, Optional, Sequence
import sys
import warnings

import pytest
import torch

# Version strings are unreliable (internal builds report 0.x), so detect the
# task-scheduling API the PrimTS kernels need instead.
pytest.importorskip(
    "cutlass.experimental.task_scheduling",
    reason="PrimTS attention tests require nvidia-cutlass-dsl>=4.7.0",
)

import cutlass
import cutlass.cute as cute
from cutlass import (
    BFloat16,
    Float16,
    Float4E2M1FN,
    Float8E4M3FN,
    Float8E8M0FNU,
    Int32,
)
from cutlass.cute.runtime import make_ptr
from cutlass import utils as cutlass_utils
from cutlass.experimental.task_scheduling.memory import SmemAllocation

import flashinfer.attention.prims_ts.variants.decode as decode_package
import flashinfer.attention.prims_ts.variants.decode.launch as decode_launch
import flashinfer.attention.prims_ts.variants.decode.plan as decode_plan
import flashinfer.attention.prims_ts.variants.decode.validation as decode_validation
from flashinfer.attention.prims_ts.variants.decode.kernel import (
    selection as decode_selection,
)
from flashinfer.attention.prims_ts import (
    BatchDecodePagedTSWrapper,
    batch_decode_with_paged_kv_cache,
)
from flashinfer.attention.prims_ts.variants.decode.validation import (
    DECODE_MAX_KV_LEN,
    DECODE_MAX_KV_TILE_SIZE,
    validate_decode_query_head_extent,
    validate_decode_policy_kv_tile_size,
    validate_dtype_pair,
    validate_head_geometry,
    validate_max_kv_len,
    validate_storage_page_size,
)
from flashinfer.attention.prims_ts.variants.decode.plan import DecodePlanState
from flashinfer.attention.prims_ts.variants.decode.launch import (
    decode_reducer_compile_spec,
    get_compiled_decode,
    make_decode_compile_spec,
    make_decode_workspace_layout,
    resolve_decode_launch_spec,
)
from flashinfer.attention.prims_ts.variants.q_token_kv_block_sparse_metadata.grouping import (
    validate_group_layout,
    validate_route_offsets_cpu,
)
from flashinfer.attention.prims_ts.common.paged_kv import validate_block_table_metadata
from flashinfer.attention.prims_ts.common.split_kv_mode import select_split_kv_modes
from flashinfer.attention.prims_ts.variants.q_token_kv_block_sparse_metadata import (
    QTokenKvBlockSparsePagedTSWrapper,
    get_q_token_kv_block_sparse_workspace_size,
)
from flashinfer.attention.prims_ts.variants.decode.kernel import (
    config as fmha_decode_config,
)
from flashinfer.attention.prims_ts.device import tcgen05 as tcgen05_compat
from flashinfer.attention.prims_ts.variants.decode.kernel.config import FmhaDecodeConfig
from flashinfer.attention.prims_ts.variants.decode.kernel.selection import (
    make_decode_config,
)
from flashinfer.attention.prims_ts.variants.decode.kernel.device.constants import (
    Q_TOKEN_KV_BLOCK_SPARSE_PAGE_MEMBERSHIP_BITS,
    Q_TOKEN_KV_BLOCK_SPARSE_PAGE_MEMBERSHIPS_PER_WORD,
)
from flashinfer.attention.prims_ts.variants.decode.kernel.schedule import (
    build_decode_gen_schedule,
)
from flashinfer.attention.prims_ts.variants.decode.kernel.kernel import (
    decode_acquires_at_entry,
    decode_defers_split_pruning,
    decode_min_blocks_per_mp,
    q_seq_bounds_reads_memory,
    build_decode_task_manager,
)
from flashinfer.attention.prims_ts.variants.decode.kernel.device.q_rows import (
    UniformQueryOffsets,
)
from flashinfer.attention.prims_ts.variants.decode.kernel.device.kv_tile_idx import (
    runtime_last_valid_page_idx,
    runtime_total_kv_tiles,
)
from flashinfer.decode import (
    get_prims_ts_batch_decode_workspace_size,
    make_q_token_kv_block_sparse_qo_indptr as make_prims_ts_q_token_kv_block_sparse_qo_indptr,
    prepare_prims_ts_batch_decode_with_kv_cache,
    suggest_q_token_kv_block_sparse_group_size as suggest_prims_ts_q_token_kv_block_sparse_group_size,
    validate_q_token_kv_block_sparse_group_size as validate_prims_ts_q_token_kv_block_sparse_group_size,
)
from flashinfer.utils import is_sm100a_supported
from tests.attention.test_helpers.quant_output import (
    assert_mxfp8_matches_quantized,
    assert_mxfp8_output,
    mxfp8_reference_quantize,
    swizzled_scale_rows,
    unswizzle_mxfp8_scales,
    written_scale_mask,
)


_DECODE_MODULES = (decode_package, decode_launch, decode_plan, decode_validation)


def _patch_decode_config(monkeypatch, name, value):
    """Patch a decode-config helper in every module that looks it up."""
    from flashinfer.attention.prims_ts.variants.decode.kernel import (
        config,
        selection,
        warp_roles,
    )

    patched = False
    for module in (config, selection, warp_roles):
        if hasattr(module, name):
            monkeypatch.setattr(module, name, value)
            patched = True
    assert patched, name


def _patch_decode(monkeypatch, name, value):
    """Patch a helper in every split module that looks it up."""
    patched = False
    for module in _DECODE_MODULES:
        if hasattr(module, name):
            monkeypatch.setattr(module, name, value)
            patched = True
    assert patched, name


@pytest.mark.parametrize(
    (
        "query_lengths",
        "num_query_tokens",
        "num_qo_heads",
        "num_kv_heads",
        "group_size",
        "expected_group_size",
    ),
    [
        pytest.param([8192], 8192, 24, 2, 4, 4, id="tp1-prefill-q4"),
        pytest.param([4] * 8, 32, 24, 2, 4, 4, id="tp1-small-q4"),
        pytest.param([4] * 8, 32, 12, 1, 4, 4, id="tp2-small-q4"),
        pytest.param([3, 2], 6, 12, 1, 3, 3, id="q3-variable-with-padding"),
        pytest.param([4] * 64, 256, 6, 1, 4, 4, id="tp4-q4"),
        pytest.param([4] * 64 + [0], 256, 24, 2, 4, 4, id="zero-length"),
        pytest.param([2] * 128, 256, 6, 1, 2, 2, id="mtp-q2"),
        pytest.param([4] * 38, 152, 12, 1, 2, 2, id="caller-q2"),
        pytest.param([4] * 64, 256, 20, 1, 4, 4, id="q4-fits-tileq128"),
        pytest.param([4] * 64, 256, 40, 1, 4, None, id="tileq128-cap"),
        pytest.param([5] * 32, 160, 12, 1, 5, 5, id="mtp4-q5-bs32"),
        pytest.param([5] * 16, 80, 12, 1, 5, 5, id="mtp4-q5-bs16"),
        pytest.param([5] * 64, 320, 16, 1, 5, 5, id="mtp4-fits-tileq128"),
        pytest.param([5] * 64, 320, 32, 1, 5, None, id="mtp4-tileq128-cap"),
        pytest.param([8, 7], 16, 12, 1, 8, 8, id="q8-variable-with-padding"),
        pytest.param([1] * 1024, 1024, 12, 1, 4, 4, id="sq1-boundaries"),
        pytest.param([4, 3], 7, 12, 1, 4, 4, id="variable-length"),
        pytest.param([4] * 19 + [0], 80, 24, 2, 4, 4, id="graph-padding"),
        pytest.param([4] * 19 + [0], 79, 24, 2, 4, 4, id="unaligned-padding"),
    ],
)
def test_prims_ts_q_token_kv_block_sparse_fixed_group_validation(
    query_lengths: list[int],
    num_query_tokens: int,
    num_qo_heads: int,
    num_kv_heads: int,
    group_size: int,
    expected_group_size: int | None,
) -> None:
    query_start_loc = [0]
    for query_length in query_lengths:
        query_start_loc.append(query_start_loc[-1] + query_length)
    args = (
        group_size,
        torch.tensor(query_start_loc, dtype=torch.int32),
        num_query_tokens,
        num_qo_heads,
        num_kv_heads,
    )
    if expected_group_size is None:
        with pytest.raises(ValueError):
            validate_group_layout(*args)
    else:
        assert validate_group_layout(*args) == expected_group_size


def test_prims_ts_q_token_kv_block_sparse_fixed_group_validation_is_public() -> None:
    num_query_tokens = 32
    query_start_loc_cpu = torch.tensor(
        [0, num_query_tokens],
        dtype=torch.int32,
    )
    assert (
        validate_prims_ts_q_token_kv_block_sparse_group_size(
            query_start_loc_cpu,
            num_query_tokens,
            12,
            1,
            group_size=4,
        )
        == 4
    )
    assert (
        validate_prims_ts_q_token_kv_block_sparse_group_size(
            None,
            num_query_tokens,
            12,
            1,
            group_size=1,
        )
        == 1
    )
    with pytest.raises(ValueError, match="query_start_loc"):
        validate_prims_ts_q_token_kv_block_sparse_group_size(
            None,
            num_query_tokens,
            12,
            1,
            group_size=4,
        )


def test_q_token_sparse_recommendation_uses_caller_capacity(monkeypatch):
    """Recommendations fit complete head groups without querying the device."""

    def no_device_query(*args, **kwargs):
        raise AssertionError("use the supplied SM count")

    monkeypatch.setattr(torch.cuda, "get_device_properties", no_device_query)
    for batch, sq, ratio in ((1, 4, 12), (64, 3, 64), (1, 8191, 17)):
        group = suggest_prims_ts_q_token_kv_block_sparse_group_size(
            batch, sq, 2051, ratio * 2, 2, 148, head_dim=128
        )
        assert 1 <= group <= min(8, sq, 128 // ratio)


@pytest.mark.parametrize(
    ("argument", "value"),
    (
        ("batch_size", 0),
        ("seq_len_q", True),
        ("selected_seq_len_kv", -1),
        ("multi_processor_count", 0),
    ),
)
def test_suggest_prims_ts_q_token_kv_block_sparse_group_size_rejects_invalid_extent(
    argument: str,
    value: object,
) -> None:
    arguments: dict[str, object] = {
        "batch_size": 8,
        "seq_len_q": 4,
        "selected_seq_len_kv": 2051,
        "num_qo_heads": 12,
        "num_kv_heads": 1,
        "multi_processor_count": 152,
    }
    arguments[argument] = value
    with pytest.raises((TypeError, ValueError)):
        suggest_prims_ts_q_token_kv_block_sparse_group_size(**arguments)


@pytest.mark.parametrize(
    "kwargs",
    (
        {"head_dim": 32},
        {"q_dtype": torch.float32},
        {"q_dtype": "bfloat16"},
        {"split_kv": 1},
        {"packed_query": 1},
    ),
)
def test_q_token_kv_block_sparse_recommendation_rejects_invalid_recipe(kwargs):
    with pytest.raises((ValueError, TypeError)):
        suggest_prims_ts_q_token_kv_block_sparse_group_size(
            1, 4, 2051, 12, 1, 148, **kwargs
        )


@pytest.mark.parametrize(
    ("batch", "seq_len_q", "num_qo_heads", "num_kv_heads"),
    (
        # 152 requests of 8 tokens, 16 Q heads per KV head, 152 SMs: the BF16
        # coverage rule returns G8, 128 Q rows per KV head.
        (152, 8, 16, 1),
        (1, 8, 64, 1),
        (64, 8, 12, 1),
        (16, 3, 96, 2),
        (2, 8, 8, 1),
    ),
)
def test_q_token_kv_block_sparse_recommendation_for_fp8_kv_is_accepted_by_planning(
    monkeypatch, batch: int, seq_len_q: int, num_qo_heads: int, num_kv_heads: int
) -> None:
    """The group suggested for BF16 Q over E4M3 K/V is one planning accepts."""
    _mock_decode_hardware(monkeypatch)
    heads_q_per_kv = num_qo_heads // num_kv_heads

    group = suggest_prims_ts_q_token_kv_block_sparse_group_size(
        batch,
        seq_len_q,
        2048,
        num_qo_heads,
        num_kv_heads,
        152,
        kv_dtype=torch.float8_e4m3fn,
    )

    assert 1 <= group <= min(8, seq_len_q)
    assert group * heads_q_per_kv <= 64
    spec = _resolve_q_token_kv_block_sparse_policy_for_test(
        monkeypatch,
        batch_size=batch,
        num_qo_heads=num_qo_heads,
        num_kv_heads=num_kv_heads,
        group_size=group,
        max_kv_len=2048,
        kv_dtype="float8_e4m3fn",
    )
    assert spec.config.use_keeps_mma_ab
    assert spec.config.tile_size_q == 64


def test_q_token_kv_block_sparse_recommendation_for_fp8_kv_stays_within_64_q_rows(
    monkeypatch,
) -> None:
    """Without ``kv_dtype`` the BF16 rule suggests a group E4M3 K/V refuses."""
    _mock_decode_hardware(monkeypatch)
    arguments = (152, 8, 2048, 16, 1, 152)

    bf16_group = suggest_prims_ts_q_token_kv_block_sparse_group_size(*arguments)
    fp8_kv_group = suggest_prims_ts_q_token_kv_block_sparse_group_size(
        *arguments, kv_dtype=torch.float8_e4m3fn
    )

    assert bf16_group == 8
    assert fp8_kv_group == 4
    assert bf16_group == suggest_prims_ts_q_token_kv_block_sparse_group_size(
        *arguments, kv_dtype=torch.bfloat16
    )
    with pytest.raises(ValueError, match="at most 64 Q rows per KV head"):
        _resolve_q_token_kv_block_sparse_policy_for_test(
            monkeypatch,
            batch_size=152,
            num_qo_heads=16,
            group_size=bf16_group,
            max_kv_len=2048,
            kv_dtype="float8_e4m3fn",
        )


@pytest.mark.parametrize(
    ("kwargs", "message"),
    (
        pytest.param(
            {"kv_dtype": torch.float8_e4m3fn, "head_dim": 128},
            "only with head_dim=256, fixed queries",
            id="fp8-kv-d128",
        ),
        pytest.param(
            {"kv_dtype": torch.float8_e4m3fn, "packed_query": True},
            "got head_dim=256, packed queries",
            id="fp8-kv-packed",
        ),
        pytest.param(
            {"kv_dtype": torch.float8_e4m3fn, "num_qo_heads": 65},
            "65 Q heads per KV head",
            id="fp8-kv-65-heads",
        ),
        pytest.param(
            {"kv_dtype": torch.float8_e4m3fn, "q_dtype": torch.float16},
            "kv_dtype must be None, q_dtype, or float8_e4m3fn with bfloat16",
            id="fp16-q-fp8-kv",
        ),
        pytest.param(
            {"kv_dtype": torch.bfloat16, "q_dtype": torch.float8_e4m3fn},
            "kv_dtype must be None, q_dtype, or float8_e4m3fn with bfloat16",
            id="fp8-q-bf16-kv",
        ),
        pytest.param(
            {"kv_dtype": torch.float8_e4m3fn, "nvfp4_kv": True},
            "kv_dtype must be None with nvfp4_kv=True",
            id="fp8-kv-with-nvfp4",
        ),
        pytest.param(
            {"kv_dtype": torch.bfloat16, "nvfp4_kv": True},
            "kv_dtype must be None with nvfp4_kv=True",
            id="bf16-kv-with-nvfp4",
        ),
        pytest.param(
            {"kv_dtype": torch.uint8, "nvfp4_kv": True},
            "kv_dtype must be None with nvfp4_kv=True",
            id="uint8-kv-with-nvfp4",
        ),
        pytest.param(
            {"kv_dtype": torch.uint8},
            "kv_dtype must be None, q_dtype, or float8_e4m3fn with bfloat16",
            id="uint8-kv",
        ),
        pytest.param(
            {"kv_dtype": "float8_e4m3fn"},
            "kv_dtype must be None, q_dtype, or float8_e4m3fn with bfloat16",
            id="kv-dtype-string",
        ),
    ),
)
def test_q_token_kv_block_sparse_recommendation_rejects_unplannable_kv_dtype(
    kwargs: dict[str, object], message: str
) -> None:
    arguments: dict[str, object] = {"num_qo_heads": 12, **kwargs}
    num_qo_heads = arguments.pop("num_qo_heads")
    with pytest.raises(ValueError, match=message):
        suggest_prims_ts_q_token_kv_block_sparse_group_size(
            8, 4, 2048, num_qo_heads, 1, 152, **arguments
        )


@pytest.mark.parametrize("head_dim", (128, 256))
@pytest.mark.parametrize(
    "q_dtype", (torch.float16, torch.bfloat16, torch.float8_e4m3fn)
)
def test_q_token_kv_block_sparse_recommendation_takes_kv_dtype_equal_to_q_dtype_as_default(
    q_dtype: torch.dtype, head_dim: int
) -> None:
    """``kv_dtype=q_dtype`` gives the ``kv_dtype=None`` suggestion for every Q dtype."""
    arguments = (152, 8, 2048, 16, 1, 152)
    assert suggest_prims_ts_q_token_kv_block_sparse_group_size(
        *arguments, head_dim=head_dim, q_dtype=q_dtype, kv_dtype=q_dtype
    ) == suggest_prims_ts_q_token_kv_block_sparse_group_size(
        *arguments, head_dim=head_dim, q_dtype=q_dtype
    )


def test_q_token_kv_block_sparse_latency_rule_honours_max_tile_size_q() -> None:
    """The NVFP4 latency rule keeps every candidate within ``max_tile_size_q``."""
    from flashinfer.attention.prims_ts.variants.q_token_kv_block_sparse_metadata.selection import (
        suggest_sparse_group,
    )

    arguments = dict(
        batch_size=1,
        seq_len_q=4096,
        selected_kv_tokens=2051,
        heads_q_per_kv=16,
        num_kv_heads=1,
        multi_processor_count=152,
        head_dim=256,
        q_dtype_key="bfloat16",
        split_kv=True,
        nvfp4_kv=True,
        kv_tokens=4096,
        packed_query=True,
    )
    # 16 Q rows per KV head leave room for one query token only.
    assert suggest_sparse_group(**arguments) > 1
    assert suggest_sparse_group(**arguments, max_tile_size_q=16) == 1


@pytest.mark.parametrize(
    ("query_starts", "num_query_tokens", "group_size", "expected"),
    [
        ([0, 4, 7], 7, 4, [0, 4, 7]),
        ([0, 7, 12], 12, 4, [0, 4, 7, 11, 12]),
        ([0, 4, 7], 10, 4, [0, 4, 7, 10]),
        ([0, 0, 3], 3, 4, [0, 3]),
        ([0, 5], 5, 5, [0, 5]),
        ([0, 2, 3], 3, 1, [0, 1, 2, 3]),
    ],
)
def test_make_prims_ts_q_token_kv_block_sparse_qo_indptr_keeps_request_boundaries(
    query_starts: list[int],
    num_query_tokens: int,
    group_size: int,
    expected: list[int],
) -> None:
    actual = make_prims_ts_q_token_kv_block_sparse_qo_indptr(
        torch.tensor(query_starts, dtype=torch.int32),
        num_query_tokens,
        group_size=group_size,
    )
    torch.testing.assert_close(actual, torch.tensor(expected, dtype=torch.int32))


@pytest.mark.parametrize(
    ("route_offsets", "num_query_tokens", "group_size"),
    [
        ([1, 4], 4, 4),
        ([0, 4], 5, 4),
        ([0, 0, 4], 4, 4),
        ([0, 5], 5, 4),
    ],
)
def test_q_token_kv_block_sparse_cpu_route_offsets_must_be_safe_before_upload(
    route_offsets: list[int],
    num_query_tokens: int,
    group_size: int,
) -> None:
    with pytest.raises(ValueError):
        validate_route_offsets_cpu(
            route_offsets,
            num_query_tokens=num_query_tokens,
            group_size=group_size,
        )


_REQUIRES_PRIMTS_GPU = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7))
    or not is_sm100a_supported(torch.device("cuda")),
    reason="PrimTS FMHA decode requires an SM100a, SM103a or SM107a GPU",
)

_REQUIRES_PAGE4_PRIMTS_GPU = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7))
    or not is_sm100a_supported(torch.device("cuda")),
    reason="PrimTS page-4 decode requires an SM100a, SM103a or SM107a GPU",
)

_REQUIRES_BLACKWELL_PRIMTS_GPU = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7))
    or not is_sm100a_supported(torch.device("cuda")),
    reason="PrimTS grouped decode requires an SM100a, SM103a or SM107a GPU",
)

_Q_TOKEN_KV_BLOCK_SPARSE_TP_HEAD_GEOMETRIES = (
    (1, 24, 2),
    (2, 12, 1),
    (4, 6, 1),
    (6, 4, 1),
    (8, 3, 1),
    (12, 2, 1),
    (24, 1, 1),
)


_FP8 = torch.float8_e4m3fn
_FP8_PROBABILITY_SCALE = 448.0
_FP8_KV_TILE_SIZE = 128
_FP8_NUM_KV_INSTANCES = 2


def _mock_decode_hardware(monkeypatch):
    """Keep host dispatch tests independent of a live CUDA context."""
    from flashinfer.attention.prims_ts.variants.decode import launch as decode_launch

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: (10, 0))
    monkeypatch.setattr(decode_launch, "get_device_sm_count", lambda _device: 152)
    monkeypatch.setattr(
        cutlass_utils,
        "HardwareInfo",
        lambda *_a, **_k: SimpleNamespace(get_device_multiprocessor_count=lambda: 152),
    )


def _single_cta_wave_capacity(device: torch.device | str = "cuda") -> int:
    """Return the runtime SM count used by direct-versus-persistent policy."""

    return int(torch.cuda.get_device_properties(device).multi_processor_count)


@cute.kernel
def _runtime_int32_kv_ceil_div_kernel(
    values: cute.Pointer,
    output: cute.Pointer,
    cfg: cutlass.Constexpr[FmhaDecodeConfig],
) -> None:
    """Evaluate the production runtime K-tile/page helpers on device."""

    index, _, _ = cute.arch.block_idx()
    seq_len_kv = Int32(values[index])
    output[index * Int32(2)] = runtime_total_kv_tiles(
        cfg,
        seq_len_kv,
        Int32(1),
        Int32(0),
    )
    output[index * Int32(2) + Int32(1)] = runtime_last_valid_page_idx(
        cfg,
        seq_len_kv,
    )


@cute.jit
def _launch_runtime_int32_kv_ceil_div(
    values: cute.Pointer,
    output: cute.Pointer,
    cfg: cutlass.Constexpr[FmhaDecodeConfig],
    count: cutlass.Constexpr[int],
) -> None:
    _runtime_int32_kv_ceil_div_kernel(values, output, cfg).launch(
        grid=(count, 1, 1),
        block=(1, 1, 1),
    )


@dataclass(frozen=True)
class _DecodeCase:
    """One deterministic fixed-table problem plus a CSR reference oracle."""

    q: torch.Tensor
    paged_kv_cache: torch.Tensor | tuple[torch.Tensor, torch.Tensor]
    k_cache: torch.Tensor
    v_cache: torch.Tensor
    block_tables: torch.Tensor
    seq_lens_kv: torch.Tensor
    paged_kv_indptr: torch.Tensor
    paged_kv_indices: torch.Tensor
    paged_kv_last_page_len: torch.Tensor
    reference_real: torch.Tensor
    out_dtype: torch.dtype
    mask_type: str
    softmax_scale: float
    output_scale: float
    q_scale: float
    k_scale: float
    v_scale: float
    o_scale: float
    window_left: int = -1


def _stored(real: torch.Tensor, dtype: torch.dtype, scale: float) -> torch.Tensor:
    return (real / scale).to(dtype) if dtype == _FP8 else real.to(dtype)


def _seq_lens_from_csr(
    paged_kv_indptr: torch.Tensor,
    paged_kv_last_page_len: torch.Tensor,
    page_size: int,
) -> torch.Tensor:
    page_counts = paged_kv_indptr[1:] - paged_kv_indptr[:-1]
    return (page_counts - 1) * page_size + paged_kv_last_page_len


def _block_tables_from_csr(
    paged_kv_indptr: torch.Tensor,
    paged_kv_indices: torch.Tensor,
    *,
    table_capacity: Optional[int] = None,
    row_stride: Optional[int] = None,
) -> torch.Tensor:
    """Build a row-strided fixed table with poisoned inactive tails."""

    indptr = tuple(int(value) for value in paged_kv_indptr.tolist())
    page_counts = tuple(
        end - begin for begin, end in zip(indptr[:-1], indptr[1:], strict=True)
    )
    capacity = max(page_counts) if table_capacity is None else table_capacity
    stride = capacity if row_stride is None else row_stride
    if capacity < max(page_counts) or stride < capacity:
        raise ValueError("test page-table geometry is too small")
    backing = torch.full(
        (len(page_counts), stride),
        -1,
        dtype=torch.int32,
        device=paged_kv_indices.device,
    )
    block_tables = backing[:, :capacity]
    for request_idx, (page_begin, page_end) in enumerate(
        zip(indptr[:-1], indptr[1:], strict=True)
    ):
        block_tables[request_idx, : page_end - page_begin].copy_(
            paged_kv_indices[page_begin:page_end]
        )
    return block_tables


def _dense_block_table_from_csr(
    paged_kv_indptr: torch.Tensor,
    paged_kv_indices: torch.Tensor,
    *,
    min_num_pages: int = 0,
) -> torch.Tensor:
    """Convert native CSR page IDs to the standalone PrimTS dense ABI."""

    offsets = [int(value) for value in paged_kv_indptr.cpu().tolist()]
    offset_pairs = tuple(zip(offsets[:-1], offsets[1:], strict=True))
    row_lengths = [end - begin for begin, end in offset_pairs]
    max_num_pages = max([1, min_num_pages, *row_lengths])
    block_table = paged_kv_indices.new_full(
        (len(row_lengths), max_num_pages),
        -1,
    )
    for row, (begin, end) in enumerate(offset_pairs):
        block_table[row, : end - begin] = paged_kv_indices[begin:end]
    return block_table


def _packed_q_token_kv_block_sparse_page_memberships_from_csr(
    paged_kv_indptr: torch.Tensor,
    page_memberships: torch.Tensor,
    *,
    min_num_pages: int = 0,
) -> torch.Tensor:
    """Pack separate per-page membership bytes into the dense QToken-KvBlock-Sparse-Attention ABI."""

    offsets = [int(value) for value in paged_kv_indptr.cpu().tolist()]
    offset_pairs = tuple(zip(offsets[:-1], offsets[1:], strict=True))
    row_lengths = [end - begin for begin, end in offset_pairs]
    max_num_pages = max([1, min_num_pages, *row_lengths])
    packed = page_memberships.new_zeros(
        (
            len(row_lengths),
            (max_num_pages + Q_TOKEN_KV_BLOCK_SPARSE_PAGE_MEMBERSHIPS_PER_WORD - 1)
            // Q_TOKEN_KV_BLOCK_SPARSE_PAGE_MEMBERSHIPS_PER_WORD,
        )
    )
    for row, (begin, end) in enumerate(offset_pairs):
        row_memberships = page_memberships[begin:end]
        for byte_idx in range(Q_TOKEN_KV_BLOCK_SPARSE_PAGE_MEMBERSHIPS_PER_WORD):
            byte_values = row_memberships[
                byte_idx::Q_TOKEN_KV_BLOCK_SPARSE_PAGE_MEMBERSHIPS_PER_WORD
            ]
            packed[row, : byte_values.numel()] |= byte_values << (
                byte_idx * Q_TOKEN_KV_BLOCK_SPARSE_PAGE_MEMBERSHIP_BITS
            )
    return packed


def _visible_kv_bounds(
    *,
    kv_len: int,
    seq_len_q: int,
    query_idx: int,
    mask_type: str,
    window_left: int = -1,
) -> tuple[int, int]:
    """Return FlashInfer's bottom-right decode mask interval ``[begin, end)``."""

    if mask_type == "dense":
        end = kv_len
    elif mask_type == "causal":
        end = kv_len - seq_len_q + query_idx + 1
    else:
        raise ValueError("mask_type must be 'dense' or 'causal'")
    if end <= 0:
        raise ValueError("every causal KV sequence must be at least as long as Q")
    begin = 0 if window_left < 0 else max(0, end - window_left - 1)
    return begin, end


@torch.no_grad()
def _decode_reference(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    paged_kv_indptr: torch.Tensor,
    paged_kv_indices: torch.Tensor,
    paged_kv_last_page_len: torch.Tensor,
    *,
    sm_scale: float,
    q_scale: float,
    k_scale: float,
    v_scale: float,
    mask_type: str,
    window_left: int = -1,
    qo_indptr: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Small independent FP32 oracle for HND paged GQA decode."""

    packed_q = qo_indptr is not None
    if packed_q:
        if q.ndim != 3:
            raise ValueError("packed Q must be [total_q, Hq, D]")
        batch_size = qo_indptr.numel() - 1
        num_qo_heads, head_dim = q.shape[-2:]
        q_tokens = q
        preserve_sq1_shape = False
    elif q.ndim == 3:
        q_tokens = q.unsqueeze(1)
        preserve_sq1_shape = True
    elif q.ndim == 4:
        q_tokens = q
        preserve_sq1_shape = False
    else:
        raise ValueError("Q must be [B, Hq, D] or [B, SQ, Hq, D]")
    if not packed_q:
        batch_size, _, num_qo_heads, head_dim = q_tokens.shape
    _, num_kv_heads, page_size, cache_head_dim = k_cache.shape
    if cache_head_dim != head_dim or num_qo_heads % num_kv_heads:
        raise ValueError("invalid GQA head geometry")

    group_size = num_qo_heads // num_kv_heads
    q_real = q_tokens.float() * q_scale
    k_real = k_cache.float() * k_scale
    v_real = v_cache.float() * v_scale
    output = torch.empty_like(q_real)
    for batch_idx in range(batch_size):
        page_begin = int(paged_kv_indptr[batch_idx].item())
        page_end = int(paged_kv_indptr[batch_idx + 1].item())
        page_ids = paged_kv_indices[page_begin:page_end].long()
        kv_len = (page_end - page_begin - 1) * page_size + int(
            paged_kv_last_page_len[batch_idx].item()
        )
        keys = (
            k_real[page_ids]
            .permute(0, 2, 1, 3)
            .reshape(-1, num_kv_heads, head_dim)[:kv_len]
            .repeat_interleave(group_size, dim=1)
        )
        values = (
            v_real[page_ids]
            .permute(0, 2, 1, 3)
            .reshape(-1, num_kv_heads, head_dim)[:kv_len]
            .repeat_interleave(group_size, dim=1)
        )
        if packed_q:
            q_begin = int(qo_indptr[batch_idx].item())
            q_end = int(qo_indptr[batch_idx + 1].item())
            request_queries = q_real[q_begin:q_end]
        else:
            request_queries = q_real[batch_idx]
            q_begin = 0
        seq_len_q = request_queries.shape[0]
        for query_idx in range(seq_len_q):
            begin, end = _visible_kv_bounds(
                kv_len=kv_len,
                seq_len_q=seq_len_q,
                query_idx=query_idx,
                mask_type=mask_type,
                window_left=window_left,
            )
            logits = torch.einsum(
                "hd,thd->ht",
                request_queries[query_idx],
                keys[begin:end],
            )
            probabilities = torch.softmax(logits * sm_scale, dim=-1)
            result = torch.einsum("ht,thd->hd", probabilities, values[begin:end])
            if packed_q:
                output[q_begin + query_idx] = result
            else:
                output[batch_idx, query_idx] = result
    return output[:, 0] if preserve_sq1_shape else output


@torch.no_grad()
def _fp8_decode_reference(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    paged_kv_indptr: torch.Tensor,
    paged_kv_indices: torch.Tensor,
    paged_kv_last_page_len: torch.Tensor,
    *,
    softmax_scale: float,
    output_scale: float,
    out_dtype: torch.dtype,
    o_scale: float,
    mask_type: str,
    window_left: int = -1,
    qo_indptr: Optional[torch.Tensor] = None,
    splits_kv: int = 1,
    num_insts_kv: int = _FP8_NUM_KV_INSTANCES,
    q_tokens_per_cta: int = 1,
    probability_scale: float = _FP8_PROBABILITY_SCALE,
) -> torch.Tensor:
    """Model the kernel's FP8-P operand and split/instance stream merge."""

    if q.dtype != _FP8 or k_cache.dtype != _FP8 or v_cache.dtype != _FP8:
        raise ValueError("the FP8 reference requires E4M3 Q, K, and V")
    if out_dtype not in (torch.float16, torch.bfloat16, _FP8):
        raise ValueError("FP8 FMHA decode supports float16, bfloat16, or E4M3 output")
    if splits_kv <= 0 or num_insts_kv <= 0:
        raise ValueError("splits_kv and num_insts_kv must be positive")
    if not math.isfinite(probability_scale) or probability_scale <= 0:
        raise ValueError("probability_scale must be finite and positive")

    packed_q = qo_indptr is not None
    if packed_q:
        if q.ndim != 3:
            raise ValueError("packed Q must be [total_q, Hq, D]")
        batch_size = qo_indptr.numel() - 1
        num_qo_heads, head_dim = q.shape[-2:]
        q_tokens = q
        preserve_sq1_shape = False
    elif q.ndim == 3:
        batch_size, num_qo_heads, head_dim = q.shape
        q_tokens = q.unsqueeze(1)
        preserve_sq1_shape = True
    elif q.ndim == 4:
        batch_size, _, num_qo_heads, head_dim = q.shape
        q_tokens = q
        preserve_sq1_shape = False
    else:
        raise ValueError("Q must be [B, Hq, D] or [B, SQ, Hq, D]")

    _, num_kv_heads, page_size, cache_head_dim = k_cache.shape
    if cache_head_dim != head_dim or num_qo_heads % num_kv_heads:
        raise ValueError("invalid GQA head geometry")
    group_size = num_qo_heads // num_kv_heads
    k_stored = k_cache.float()
    v_stored = v_cache.float()
    output_shape = (
        q.shape if packed_q else (batch_size, q_tokens.shape[1], num_qo_heads, head_dim)
    )
    output = torch.empty(output_shape, dtype=torch.float32, device=q.device)

    for batch_idx in range(batch_size):
        page_begin = int(paged_kv_indptr[batch_idx].item())
        page_end = int(paged_kv_indptr[batch_idx + 1].item())
        page_ids = paged_kv_indices[page_begin:page_end].long()
        kv_len = (page_end - page_begin - 1) * page_size + int(
            paged_kv_last_page_len[batch_idx].item()
        )
        keys = (
            k_stored[page_ids]
            .permute(0, 2, 1, 3)
            .reshape(-1, num_kv_heads, head_dim)[:kv_len]
            .repeat_interleave(group_size, dim=1)
        )
        values = (
            v_stored[page_ids]
            .permute(0, 2, 1, 3)
            .reshape(-1, num_kv_heads, head_dim)[:kv_len]
            .repeat_interleave(group_size, dim=1)
        )
        if packed_q:
            q_begin = int(qo_indptr[batch_idx].item())
            q_end = int(qo_indptr[batch_idx + 1].item())
            request_queries = q_tokens[q_begin:q_end].float()
        else:
            request_queries = q_tokens[batch_idx].float()
            q_begin = 0

        seq_len_q = request_queries.shape[0]
        for query_idx in range(seq_len_q):
            visible_begin, visible_end = _visible_kv_bounds(
                kv_len=kv_len,
                seq_len_q=seq_len_q,
                query_idx=query_idx,
                mask_type=mask_type,
                window_left=window_left,
            )
            # P is quantized independently in each globally aligned K tile.
            # Compacting the window first changes those quantization boundaries.
            q_group_begin = query_idx // q_tokens_per_cta * q_tokens_per_cta
            q_group_end = min(q_group_begin + q_tokens_per_cta, seq_len_q) - 1
            group_begin, _ = _visible_kv_bounds(
                kv_len=kv_len,
                seq_len_q=seq_len_q,
                query_idx=q_group_begin,
                mask_type=mask_type,
                window_left=window_left,
            )
            _, group_end = _visible_kv_bounds(
                kv_len=kv_len,
                seq_len_q=seq_len_q,
                query_idx=q_group_end,
                mask_type=mask_type,
                window_left=window_left,
            )
            first_token = group_begin // _FP8_KV_TILE_SIZE * _FP8_KV_TILE_SIZE
            num_tiles = (
                group_end - first_token + _FP8_KV_TILE_SIZE - 1
            ) // _FP8_KV_TILE_SIZE
            scores = torch.einsum("hd,thd->ht", request_queries[query_idx], keys)
            tiles_per_group = splits_kv * num_insts_kv
            groups_per_split = (num_tiles + tiles_per_group - 1) // tiles_per_group
            local_tiles = max(
                groups_per_split * num_insts_kv,
                num_insts_kv,
            )
            active_splits = (num_tiles + local_tiles - 1) // local_tiles
            stream_tiles = []
            for split_idx in range(active_splits):
                split_begin = split_idx * local_tiles
                split_end = min(split_begin + local_tiles, num_tiles)
                for instance_idx in range(num_insts_kv):
                    tile_indices = range(
                        split_begin + instance_idx,
                        split_end,
                        num_insts_kv,
                    )
                    if tile_indices.start < tile_indices.stop:
                        stream_tiles.append(tile_indices)

            stream_max = [
                torch.full(
                    (num_qo_heads,),
                    -torch.inf,
                    dtype=torch.float32,
                    device=q.device,
                )
                for _ in stream_tiles
            ]
            stream_sum = [
                torch.zeros(num_qo_heads, dtype=torch.float32, device=q.device)
                for _ in stream_tiles
            ]
            stream_acc = [
                torch.zeros(
                    (num_qo_heads, head_dim),
                    dtype=torch.float32,
                    device=q.device,
                )
                for _ in stream_tiles
            ]
            stream_valid = [False] * len(stream_tiles)

            for stream_idx, tile_indices in enumerate(stream_tiles):
                for tile_idx in tile_indices:
                    tile_start = first_token + tile_idx * _FP8_KV_TILE_SIZE
                    tile_begin = max(tile_start, visible_begin)
                    tile_end = min(tile_start + _FP8_KV_TILE_SIZE, visible_end)
                    if tile_end <= tile_begin:
                        continue
                    tile_scores = scores[:, tile_begin:tile_end]
                    local_max = tile_scores.max(dim=-1).values
                    new_max = (
                        torch.maximum(stream_max[stream_idx], local_max)
                        if stream_valid[stream_idx]
                        else local_max
                    )
                    probabilities = (
                        torch.exp((tile_scores - new_max.unsqueeze(-1)) * softmax_scale)
                        * probability_scale
                    )
                    quantized_probabilities = probabilities.to(_FP8).float()
                    local_sum = probabilities.sum(dim=-1)
                    tile_acc = torch.einsum(
                        "ht,thd->hd",
                        quantized_probabilities,
                        values[tile_begin:tile_end],
                    )
                    if stream_valid[stream_idx]:
                        correction = torch.exp(
                            (stream_max[stream_idx] - new_max) * softmax_scale
                        )
                        stream_sum[stream_idx] = (
                            stream_sum[stream_idx] * correction + local_sum
                        )
                        stream_acc[stream_idx] = (
                            stream_acc[stream_idx] * correction.unsqueeze(-1) + tile_acc
                        )
                    else:
                        stream_sum[stream_idx] = local_sum
                        stream_acc[stream_idx] = tile_acc
                        stream_valid[stream_idx] = True
                    stream_max[stream_idx] = new_max

            valid_streams = [
                (maximum, denominator, accumulator)
                for maximum, denominator, accumulator, valid in zip(
                    stream_max,
                    stream_sum,
                    stream_acc,
                    stream_valid,
                    strict=True,
                )
                if valid
            ]
            final_max = (
                torch.stack([maximum for maximum, _, _ in valid_streams])
                .max(dim=0)
                .values
            )
            final_sum = torch.zeros_like(final_max)
            final_acc = torch.zeros_like(stream_acc[0])
            for maximum, denominator, accumulator in valid_streams:
                correction = torch.exp((maximum - final_max) * softmax_scale)
                final_sum += denominator * correction
                final_acc += accumulator * correction.unsqueeze(-1)
            output_real = final_acc / final_sum.unsqueeze(-1) * output_scale
            output_real = output_real.to(out_dtype).float() * o_scale
            if packed_q:
                output[q_begin + query_idx] = output_real
            else:
                output[batch_idx, query_idx] = output_real
    return output[:, 0] if preserve_sq1_shape else output


def _make_decode_case(
    *,
    kv_lens: Sequence[int],
    num_qo_heads: int,
    num_kv_heads: int,
    head_dim: int,
    seq_len_q: int,
    page_size: int,
    qkv_dtype: torch.dtype,
    out_dtype: torch.dtype,
    cache_form: str,
    mask_type: str,
    window_left: int = -1,
    device: str | torch.device,
    seed: int,
) -> _DecodeCase:
    """Create random data with deterministic nonidentity physical page IDs."""

    if mask_type == "causal" and min(kv_lens) < seq_len_q:
        raise ValueError("causal KV sequences must be at least as long as Q")
    batch_size = len(kv_lens)
    pages_per_request = tuple(
        (length + page_size - 1) // page_size for length in kv_lens
    )
    num_referenced_pages = sum(pages_per_request)
    num_physical_pages = num_referenced_pages + 3
    generator = torch.Generator(device="cpu").manual_seed(seed)
    page_ids = torch.randperm(num_physical_pages, generator=generator)[
        :num_referenced_pages
    ]
    if torch.equal(page_ids, torch.arange(num_referenced_pages)):
        page_ids = torch.roll(page_ids, 1)
    indptr = [0]
    for page_count in pages_per_request:
        indptr.append(indptr[-1] + page_count)

    q_shape = (
        (batch_size, num_qo_heads, head_dim)
        if seq_len_q == 1
        else (batch_size, seq_len_q, num_qo_heads, head_dim)
    )
    q_real = 0.25 * torch.randn(q_shape, generator=generator)
    k_real = 0.25 * torch.randn(
        num_physical_pages, num_kv_heads, page_size, head_dim, generator=generator
    )
    v_real = 0.25 * torch.randn(
        num_physical_pages, num_kv_heads, page_size, head_dim, generator=generator
    )
    q_scale, k_scale, v_scale = (
        (0.5, 0.25, 0.75) if qkv_dtype == _FP8 else (1.0, 1.0, 1.0)
    )
    o_scale = 0.625 if out_dtype == _FP8 else 1.0
    q = _stored(q_real, qkv_dtype, q_scale).to(device)
    k = _stored(k_real, qkv_dtype, k_scale).to(device)
    v = _stored(v_real, qkv_dtype, v_scale).to(device)
    indptr_tensor = torch.tensor(indptr, dtype=torch.int32, device=device)
    indices_tensor = page_ids.to(dtype=torch.int32, device=device)
    block_tables = _block_tables_from_csr(indptr_tensor, indices_tensor)
    last_page_lens = torch.tensor(
        [(length - 1) % page_size + 1 for length in kv_lens],
        dtype=torch.int32,
        device=device,
    )
    if cache_form == "combined":
        combined = torch.stack((k, v), dim=1)
        paged_kv_cache: torch.Tensor | tuple[torch.Tensor, torch.Tensor] = combined
        k, v = combined[:, 0], combined[:, 1]
    elif cache_form == "tuple":
        paged_kv_cache = (k, v)
    else:
        raise ValueError("cache_form must be 'combined' or 'tuple'")

    sm_scale = 1.0 / math.sqrt(head_dim)
    softmax_scale = sm_scale * q_scale * k_scale
    output_scale = v_scale / o_scale
    if qkv_dtype == _FP8:
        reference = _fp8_decode_reference(
            q,
            k,
            v,
            indptr_tensor,
            indices_tensor,
            last_page_lens,
            softmax_scale=softmax_scale,
            output_scale=output_scale,
            out_dtype=out_dtype,
            o_scale=o_scale,
            mask_type=mask_type,
            window_left=window_left,
        )
    else:
        reference = _decode_reference(
            q,
            k,
            v,
            indptr_tensor,
            indices_tensor,
            last_page_lens,
            sm_scale=sm_scale,
            q_scale=q_scale,
            k_scale=k_scale,
            v_scale=v_scale,
            mask_type=mask_type,
            window_left=window_left,
        )
    return _DecodeCase(
        q=q,
        paged_kv_cache=paged_kv_cache,
        k_cache=k,
        v_cache=v,
        block_tables=block_tables,
        seq_lens_kv=torch.tensor(kv_lens, dtype=torch.int32, device=device),
        paged_kv_indptr=indptr_tensor,
        paged_kv_indices=indices_tensor,
        paged_kv_last_page_len=last_page_lens,
        reference_real=reference,
        out_dtype=out_dtype,
        mask_type=mask_type,
        softmax_scale=softmax_scale,
        output_scale=output_scale,
        q_scale=q_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        o_scale=o_scale,
        window_left=window_left,
    )


def _dequantize_nvfp4_cache(
    packed: torch.Tensor,
    scale_factors: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Decode packed E2M1 values using their per-16-value E4M3 scales."""

    lut = torch.tensor(
        (
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            4.0,
            6.0,
            -0.0,
            -0.5,
            -1.0,
            -1.5,
            -2.0,
            -3.0,
            -4.0,
            -6.0,
        ),
        device=packed.device,
        dtype=torch.float32,
    )
    low = packed & 0x0F
    high = (packed >> 4) & 0x0F
    nibbles = torch.stack((low, high), dim=-1).reshape(
        *packed.shape[:-1], packed.shape[-1] * 2
    )
    values = lut[nibbles.long()]
    scales = scale_factors.float().repeat_interleave(16, dim=-1)
    return (values * scales).to(out_dtype)


def _make_mixed_precision_decode_case(
    *,
    batch_size: int,
    seq_len_kv: int,
    num_qo_heads: int,
    num_kv_heads: int,
    head_dim: int,
    seq_len_q: int,
    page_size: int,
    q_dtype: torch.dtype,
    kv_dtype: torch.dtype,
    out_dtype: torch.dtype,
    device: str | torch.device,
    seed: int,
    splits_kv: int = 1,
    num_insts_kv: int = _FP8_NUM_KV_INSTANCES,
    q_tokens_per_cta: int = 1,
    mask_type: str = "dense",
) -> tuple[_DecodeCase, Optional[tuple[torch.Tensor, torch.Tensor]]]:
    """Build a nonzero mixed-Q/KV case and its independent reference."""

    pages_per_request = (seq_len_kv + page_size - 1) // page_size
    num_referenced_pages = batch_size * pages_per_request
    num_physical_pages = num_referenced_pages + 3
    generator = torch.Generator(device="cpu").manual_seed(seed)
    page_ids = torch.randperm(num_physical_pages, generator=generator)[
        :num_referenced_pages
    ]
    if torch.equal(page_ids, torch.arange(num_referenced_pages)):
        page_ids = torch.roll(page_ids, 1)

    q_shape = (
        (batch_size, num_qo_heads, head_dim)
        if seq_len_q == 1
        else (batch_size, seq_len_q, num_qo_heads, head_dim)
    )
    q = torch.randn(q_shape, generator=generator).to(q_dtype).to(device)
    cache_shape = (
        num_physical_pages,
        num_kv_heads,
        page_size,
        head_dim,
    )
    kv_scale_factors: Optional[tuple[torch.Tensor, torch.Tensor]]
    if kv_dtype == _FP8:
        k_cache = torch.randn(cache_shape, generator=generator).to(_FP8).to(device)
        v_cache = torch.randn(cache_shape, generator=generator).to(_FP8).to(device)
        k_reference = k_cache
        v_reference = v_cache
        kv_scale_factors = None
    elif kv_dtype == torch.uint8:
        packed_shape = (*cache_shape[:-1], head_dim // 2)
        scale_shape = (*cache_shape[:-1], head_dim // 16)
        k_cache = torch.randint(
            0,
            256,
            packed_shape,
            generator=generator,
            dtype=torch.uint8,
        ).to(device)
        v_cache = torch.randint(
            0,
            256,
            packed_shape,
            generator=generator,
            dtype=torch.uint8,
        ).to(device)
        k_scale = (
            (torch.randn(scale_shape, generator=generator, dtype=torch.float32) * 0.5)
            .to(_FP8)
            .to(device)
        )
        v_scale = (
            (torch.randn(scale_shape, generator=generator, dtype=torch.float32) * 0.5)
            .to(_FP8)
            .to(device)
        )
        k_reference = _dequantize_nvfp4_cache(k_cache, k_scale, q_dtype)
        v_reference = _dequantize_nvfp4_cache(v_cache, v_scale, q_dtype)
        v_scale_interleaved = (
            v_scale.reshape(
                num_physical_pages,
                num_kv_heads,
                page_size // 4,
                4,
                4,
                head_dim // 64,
            )
            .permute(0, 1, 2, 4, 5, 3)
            .reshape(scale_shape)
            .contiguous()
        )
        kv_scale_factors = (k_scale, v_scale_interleaved)
    else:
        raise ValueError("mixed-precision tests require FP8 or NVFP4 K/V")

    indptr = torch.arange(
        0,
        num_referenced_pages + 1,
        pages_per_request,
        dtype=torch.int32,
        device=device,
    )
    indices = page_ids.to(dtype=torch.int32, device=device)
    last_page_len = torch.full(
        (batch_size,),
        (seq_len_kv - 1) % page_size + 1,
        dtype=torch.int32,
        device=device,
    )
    softmax_scale = 1.0 / math.sqrt(head_dim)
    if q_dtype == _FP8:
        reference = _fp8_decode_reference(
            q,
            k_reference,
            v_reference,
            indptr,
            indices,
            last_page_len,
            softmax_scale=softmax_scale,
            output_scale=1.0,
            out_dtype=out_dtype,
            o_scale=1.0,
            mask_type=mask_type,
            splits_kv=splits_kv,
            num_insts_kv=num_insts_kv,
            q_tokens_per_cta=q_tokens_per_cta,
        )
    else:
        reference = _decode_reference(
            q,
            k_reference,
            v_reference,
            indptr,
            indices,
            last_page_len,
            sm_scale=softmax_scale,
            q_scale=1.0,
            k_scale=1.0,
            v_scale=1.0,
            mask_type=mask_type,
        )
    reference = reference.to(out_dtype).float()
    return (
        _DecodeCase(
            q=q,
            paged_kv_cache=(k_cache, v_cache),
            k_cache=k_cache,
            v_cache=v_cache,
            block_tables=_block_tables_from_csr(indptr, indices),
            seq_lens_kv=torch.full(
                (batch_size,), seq_len_kv, dtype=torch.int32, device=device
            ),
            paged_kv_indptr=indptr,
            paged_kv_indices=indices,
            paged_kv_last_page_len=last_page_len,
            reference_real=reference,
            out_dtype=out_dtype,
            mask_type=mask_type,
            softmax_scale=softmax_scale,
            output_scale=1.0,
            q_scale=1.0,
            k_scale=1.0,
            v_scale=1.0,
            o_scale=1.0,
        ),
        kv_scale_factors,
    )


def _pack_page4_cache_into_storage_pages(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    *,
    storage_page_size: int,
    physical_layout: str = "compact",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack semantic page-4 IDs into separate or K/V-packed cache storage."""

    semantic_page_size = int(k_cache.shape[2])
    assert semantic_page_size == 4
    assert storage_page_size % semantic_page_size == 0
    subpages_per_storage_page = storage_page_size // semantic_page_size
    num_storage_pages = (
        int(k_cache.shape[0]) + subpages_per_storage_page - 1
    ) // subpages_per_storage_page
    num_kv_heads = int(k_cache.shape[1])
    head_dim = int(k_cache.shape[3])
    if physical_layout == "compact":
        packed_shape = (
            num_storage_pages,
            num_kv_heads,
            storage_page_size,
            head_dim,
        )
        packed_k = torch.zeros(packed_shape, dtype=k_cache.dtype, device=k_cache.device)
        packed_v = torch.zeros_like(packed_k)
    elif physical_layout in ("kv-packed-hnd", "kv-packed-nhd"):
        physical_shape = (
            (
                num_storage_pages,
                num_kv_heads,
                storage_page_size,
                2 * head_dim,
            )
            if physical_layout == "kv-packed-hnd"
            else (
                num_storage_pages,
                storage_page_size,
                num_kv_heads,
                2 * head_dim,
            )
        )
        packed_kv = torch.zeros(
            physical_shape, dtype=k_cache.dtype, device=k_cache.device
        )
        logical_hnd = (
            packed_kv
            if physical_layout == "kv-packed-hnd"
            else packed_kv.permute(0, 2, 1, 3)
        )
        packed_k, packed_v = logical_hnd.split(head_dim, dim=-1)
    else:
        raise ValueError(f"unsupported physical_layout {physical_layout!r}")
    for locator in range(int(k_cache.shape[0])):
        physical_page = locator // subpages_per_storage_page
        subpage = locator % subpages_per_storage_page
        token_begin = subpage * semantic_page_size
        token_end = token_begin + semantic_page_size
        packed_k[physical_page, :, token_begin:token_end].copy_(k_cache[locator])
        packed_v[physical_page, :, token_begin:token_end].copy_(v_cache[locator])
    return packed_k, packed_v


def _ragged_lengths(
    batch_size: int, max_kv_len: int, page_size: int
) -> tuple[int, ...]:
    """Return deterministic positive lengths spanning half to full maximum K."""

    if batch_size <= 0 or max_kv_len <= 0 or page_size <= 0:
        raise ValueError("batch size, maximum length, and page size must be positive")
    if batch_size == 1:
        return (max_kv_len,)
    lower = max(page_size, max_kv_len // 2)
    span = max_kv_len - lower
    lengths = [max_kv_len]
    used = {max_kv_len}
    for batch_idx in range(1, batch_size):
        candidate = lower + ((batch_idx * 104729 + batch_size * 37) % span)
        candidate = min(candidate, max_kv_len - 1)
        if candidate % page_size == 0:
            candidate -= 1
        while candidate in used and candidate > lower:
            candidate -= 1
            if candidate % page_size == 0:
                candidate -= 1
        if candidate in used:
            raise AssertionError("ragged test geometry does not have enough lengths")
        used.add(candidate)
        lengths.append(candidate)
    return tuple(lengths)


def _case(
    batch_size: int,
    max_kv_len: int,
    num_qo_heads: int,
    head_dim: int,
    qkv_dtype: torch.dtype,
    seed: int,
    *,
    num_kv_heads: int = 1,
    seq_len_q: int = 1,
    page_size: int = 32,
    out_dtype: torch.dtype | None = None,
    cache_form: str = "combined",
    mask_type: str = "dense",
    window_left: int = -1,
) -> dict[str, object]:
    return {
        "kv_lens": _ragged_lengths(batch_size, max_kv_len, page_size),
        "num_qo_heads": num_qo_heads,
        "num_kv_heads": num_kv_heads,
        "head_dim": head_dim,
        "seq_len_q": seq_len_q,
        "page_size": page_size,
        "qkv_dtype": qkv_dtype,
        "out_dtype": qkv_dtype if out_dtype is None else out_dtype,
        "cache_form": cache_form,
        "mask_type": mask_type,
        "window_left": window_left,
        "seed": seed,
    }


_UNSET = object()


def _policy(
    mma_variant: str,
    tile_size_q: int,
    *,
    grouped: bool = True,
    tile_size_kv: int | object = _UNSET,
    splits: int | object = _UNSET,
    split: bool | object = _UNSET,
    cluster: bool | object = _UNSET,
    separate: bool | object = _UNSET,
    persistent: bool | object = _UNSET,
) -> dict[str, object]:
    """Build only the policy fields that a row intentionally contracts."""

    expected = {
        "mma_variant": mma_variant,
        "tile_size_q": tile_size_q,
        "groups_tokens_heads_q": grouped,
    }
    optional = {
        "tile_size_kv": tile_size_kv,
        "splits_kv": splits,
        "use_split_kv": split,
        "use_cluster_smem_reduction": cluster,
        "use_separate_reduction_kernel": separate,
        "use_persistent_scheduler": persistent,
    }
    expected.update(
        {key: value for key, value in optional.items() if value is not _UNSET}
    )
    return expected


def _param(
    case_kwargs: dict[str, object],
    expected_policy: dict[str, object],
    correction_pattern: str | None,
    *,
    exercise_all_paths: bool = False,
    id: str,
):
    return pytest.param(
        case_kwargs,
        expected_policy,
        correction_pattern,
        exercise_all_paths,
        id=id,
    )


_FMHA_CASES = (
    _param(
        _case(4, 4096, 8, 128, torch.bfloat16, 31001),
        _policy(
            "swaps_mma_ab",
            8,
            tile_size_kv=128,
            split=True,
            cluster=True,
            separate=False,
            persistent=False,
        ),
        "identity",
        exercise_all_paths=True,
        id="F1-bf16-q8-cluster-ragged",
    ),
    _param(
        _case(5, 4097, 64, 256, torch.float8_e4m3fn, 31002, num_kv_heads=4),
        _policy(
            "swaps_mma_ab",
            16,
            splits=6,
            cluster=True,
            separate=False,
            persistent=False,
        ),
        "mixed",
        id="F2-fp8-d256-q16-s6-cluster",
    ),
    _param(
        _case(
            38,
            2177,
            128,
            64,
            torch.bfloat16,
            31003,
            num_kv_heads=4,
            page_size=64,
            cache_form="tuple",
        ),
        _policy(
            "swaps_mma_ab",
            32,
            split=False,
            cluster=False,
            separate=False,
            persistent=True,
        ),
        None,
        id="F3-bf16-d64-q32-direct-page64",
    ),
    _param(
        _case(
            38,
            2048,
            32,
            128,
            torch.float16,
            31004,
            num_kv_heads=4,
            page_size=128,
        ),
        _policy(
            "swaps_mma_ab",
            8,
            tile_size_kv=128,
            split=False,
            cluster=False,
            separate=False,
            persistent=True,
        ),
        None,
        id="F4-fp16-q8-clc-page128",
    ),
    _param(
        _case(
            8,
            4097,
            24,
            128,
            torch.float8_e4m3fn,
            31005,
            seq_len_q=4,
            out_dtype=torch.float16,
            mask_type="causal",
        ),
        # FP8 multi-Q may select Swaps or Keeps through the cost model.
        {},
        "mixed",
        id="F5-fp8-fp16-sq4-runtime-causal",
    ),
    _param(
        _case(
            4,
            8192,
            64,
            64,
            torch.float8_e4m3fn,
            31006,
            num_kv_heads=4,
            seq_len_q=4,
            mask_type="causal",
        ),
        _policy(
            "keeps_mma_ab",
            64,
            splits=8,
            separate=False,
        ),
        "identity",
        id="F6-fp8-d64-sq4-q64-s8",
    ),
    _param(
        _case(
            4,
            8192,
            128,
            128,
            torch.float8_e4m3fn,
            31007,
            num_kv_heads=4,
            seq_len_q=4,
            cache_form="tuple",
            mask_type="causal",
        ),
        _policy(
            "keeps_mma_ab",
            128,
            splits=8,
            separate=True,
        ),
        "mixed",
        id="F7-fp8-sq4-q128-separate",
    ),
    _param(
        _case(
            2,
            2049,
            16,
            128,
            torch.bfloat16,
            31008,
            seq_len_q=4,
            page_size=16,
            mask_type="dense",
        ),
        _policy(
            "swaps_mma_ab",
            16,
            splits=5,
            cluster=True,
        ),
        "tail",
        id="F8-spec-dense-tail-visible",
    ),
    _param(
        _case(
            2,
            2049,
            16,
            128,
            torch.bfloat16,
            31008,
            seq_len_q=4,
            page_size=16,
            mask_type="causal",
        ),
        _policy(
            "swaps_mma_ab",
            16,
            splits=5,
            cluster=True,
        ),
        "tail",
        id="F9-spec-causal-tail-progressive",
    ),
    _param(
        _case(
            3,
            2051,
            32,
            256,
            torch.bfloat16,
            31009,
            num_kv_heads=4,
            page_size=16,
        ),
        _policy("swaps_mma_ab", 8),
        None,
        id="F10-bf16-d256-page16-staged",
    ),
    _param(
        _case(
            16,
            2051,
            96,
            128,
            torch.float8_e4m3fn,
            31010,
            num_kv_heads=8,
            seq_len_q=8,
            page_size=32,
            mask_type="causal",
        ),
        _policy("keeps_mma_ab", 128, splits=1, split=False),
        "tail",
        id="F11-fp8-sq8-q128-runtime-causal",
    ),
    _param(
        _case(
            1,
            2048,
            64,
            64,
            torch.bfloat16,
            31011,
            num_kv_heads=4,
        ),
        _policy(
            "swaps_mma_ab",
            8,
            grouped=False,
            splits=4,
            split=True,
            cluster=True,
            separate=False,
            persistent=False,
        ),
        None,
        exercise_all_paths=True,
        id="F12-bf16-q16-underfilled-head-bands",
    ),
)


def _plan_case(
    case,
    *,
    max_kv_len: int,
    qo_indptr: Optional[torch.Tensor] = None,
    max_q_len: Optional[int] = None,
    kv_scale_factors=None,
    dynamic_kv: bool = True,
    lse_mode: str = "none",
    out_scale_dtype: Optional[torch.dtype] = None,
):
    wrapper = BatchDecodePagedTSWrapper(kv_layout="HND")
    seq_len_q = 1 if case.q.ndim == 3 else int(case.q.shape[1])
    seq_lens_kv = (
        None
        if dynamic_kv
        else _seq_lens_from_csr(
            case.paged_kv_indptr,
            case.paged_kv_last_page_len,
            int(case.k_cache.shape[2]),
        ).cpu()
    )
    wrapper.plan(
        case.q.device,
        int(case.paged_kv_indptr.numel()) - 1,
        case.q.shape[-2],
        case.k_cache.shape[1],
        case.q.shape[-1],
        case.k_cache.shape[2],
        max_kv_len,
        packed_query=qo_indptr is not None,
        q_dtype=case.q.dtype,
        k_dtype=case.k_cache.dtype,
        v_dtype=case.v_cache.dtype,
        out_dtype=case.out_dtype,
        out_scale_dtype=out_scale_dtype,
        mask_type=case.mask_type,
        window_left=case.window_left,
        max_q_len=seq_len_q if max_q_len is None else max_q_len,
        seq_lens_kv=seq_lens_kv,
        lse_mode=lse_mode,
    )

    return wrapper


def _assert_auto_policy(
    policy: dict[str, object],
    expected_b200: dict[str, object],
    *,
    device: torch.device,
) -> None:
    """Contract exact B200 coverage and portable Blackwell legality."""

    assert policy.get("source", "auto") == "auto"
    assert policy["mma_variant"] in ("swaps_mma_ab", "keeps_mma_ab")
    assert policy["tile_size_q"] in (8, 16, 32, 64, 128)
    assert policy["tile_size_kv"] in (128, 256)
    assert isinstance(policy["groups_tokens_heads_q"], bool)
    assert policy["query_layout"] == policy["output_layout"]
    splits_kv = int(policy["splits_kv"])
    assert 1 <= splits_kv <= int(policy["max_splits_kv"])
    use_split_kv = bool(policy["use_split_kv"])
    use_cluster = bool(policy["use_cluster_smem_reduction"])
    use_separate = bool(policy["use_separate_reduction_kernel"])
    assert not (use_cluster and use_separate)
    if not use_split_kv:
        assert splits_kv == 1
        assert not use_cluster
        assert not use_separate
    if use_cluster or use_separate:
        assert use_split_kv
    if "tile_size_kv" in expected_b200:
        assert policy["tile_size_kv"] == expected_b200["tile_size_kv"]

    if (
        torch.cuda.get_device_capability(device) == (10, 0)
        and policy["tile_size_kv"] == 128
        and _single_cta_wave_capacity(device) == 148
    ):
        for key, expected in expected_b200.items():
            assert policy[key] == expected, (key, policy, expected_b200)


def _run_case(
    wrapper,
    case,
    *,
    seq_lens_kv: Optional[torch.Tensor] = None,
    qo_indptr: Optional[torch.Tensor] = None,
    out=None,
    validate: bool = True,
    kv_scale_factors=None,
):
    if seq_lens_kv is None and wrapper.plan_state.planned_seq_lens_kv_device is None:
        seq_lens_kv = case.seq_lens_kv
    return wrapper.run(
        case.q,
        case.paged_kv_cache,
        seq_lens_kv,
        case.block_tables,
        qo_indptr=qo_indptr,
        kv_scale_factors=kv_scale_factors,
        softmax_scale=case.softmax_scale,
        output_scale=case.output_scale,
        out=out,
        validate=validate,
    )


def _run_standalone(
    case,
    seq_lens_kv,
    *,
    max_kv_len: int,
    qo_indptr: Optional[torch.Tensor] = None,
    max_q_len: Optional[int] = None,
    out: Optional[torch.Tensor] = None,
    workspace_buffer: Optional[torch.Tensor] = None,
    block_table: Optional[torch.Tensor] = None,
    page_size: Optional[int] = None,
    storage_page_size: Optional[int] = None,
    validate: bool = True,
):
    """Run the caller-workspace public entry point for wrapper parity."""

    seq_len_q = 1 if case.q.ndim == 3 else int(case.q.shape[1])
    # The standalone ABI owns persistent reduction counters in this buffer.
    if workspace_buffer is None:
        workspace_size = get_prims_ts_batch_decode_workspace_size(
            case.paged_kv_indptr.numel() - 1,
            case.q.shape[-2],
            case.k_cache.shape[1],
            case.q.shape[-1],
            case.k_cache.shape[2] if page_size is None else page_size,
            max_kv_len,
            seq_len_q=seq_len_q,
            qo_indptr=qo_indptr,
            max_q_len=max_q_len,
            q_dtype=case.q.dtype,
            k_dtype=case.k_cache.dtype,
            v_dtype=case.v_cache.dtype,
            out_dtype=case.out_dtype,
            mask_type=case.mask_type,
            window_left=case.window_left,
            kv_layout="HND",
            storage_page_size=storage_page_size,
            device=case.q.device,
        )
        workspace = torch.zeros(workspace_size, dtype=torch.int8, device=case.q.device)
    else:
        workspace = workspace_buffer
    output = torch.empty_like(case.q, dtype=case.out_dtype) if out is None else out
    if block_table is None:
        block_table = case.block_tables
    result = batch_decode_with_paged_kv_cache(
        case.q,
        case.paged_kv_cache,
        block_table,
        seq_lens_kv,
        workspace_buffer=workspace,
        max_kv_len=max_kv_len,
        seq_len_q=seq_len_q,
        qo_indptr=qo_indptr,
        max_q_len=max_q_len,
        softmax_scale=case.softmax_scale,
        output_scale=case.output_scale,
        out=output,
        out_dtype=case.out_dtype,
        mask_type=case.mask_type,
        window_left=case.window_left,
        kv_layout="HND",
        page_size=page_size,
        validate=validate,
    )
    assert result is output
    return output


def _assert_case_correct(output, case):
    actual = output.float() * case.o_scale
    expected = case.reference_real
    assert output.shape == case.q.shape
    assert output.dtype == case.out_dtype
    assert torch.isfinite(actual).all()
    if case.k_cache.dtype == torch.uint8 and case.out_dtype == _FP8:
        # Use relatively loose tolenrences for fp8o-nvfp4kv.
        rtol, atol = 1e-2, 0.125
        close = torch.isclose(actual, expected, atol=atol, rtol=rtol)
        match_ratio = close.float().mean()
        threshold = 0.95
        assert match_ratio > threshold, (
            f"match ratio {match_ratio} is below {threshold}"
        )
        return
    elif case.out_dtype == _FP8:
        rtol, atol = 5e-2, 2e-3
    elif case.q.dtype == _FP8 and case.out_dtype == torch.bfloat16:
        # BF16 split partials and final publication each round at BF16
        # precision. Cancellation can magnify relative error near zero, so
        # bound aggregate error plus the largest absolute rounding error.
        epsilon = torch.finfo(torch.bfloat16).eps
        assert (actual - expected).norm() <= (epsilon / 2) * expected.norm()
        assert (actual - expected).abs().max() <= epsilon * expected.abs().max()
        return
    elif case.q.dtype == _FP8:
        rtol, atol = 1e-3, 2.5e-4
    else:
        rtol, atol = 1e-2, 1e-2
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)


def _exercise_public_paths(
    wrapper,
    case,
    seq_lens_kv,
    *,
    max_kv_len: int,
    exercise_all_paths: bool,
    qo_indptr: Optional[torch.Tensor] = None,
    max_q_len: Optional[int] = None,
):
    """Always check eager; reserve standalone/graph parity for anchor rows."""

    if case.q.dtype == _FP8:
        policy = dict(wrapper.policy)
        state = wrapper.plan_state
        assert state is not None
        case = _with_reference(
            case,
            qo_indptr=qo_indptr,
            splits_kv=state.requested_splits,
            num_insts_kv=int(policy["num_insts_kv"]),
            q_tokens_per_cta=(
                int(policy["tile_size_q"])
                // (case.q.shape[-2] // case.k_cache.shape[1])
                if policy["groups_tokens_heads_q"]
                else 1
            ),
        )
    runtime_seq_lens_kv = (
        seq_lens_kv if wrapper.plan_state.planned_seq_lens_kv_device is None else None
    )
    eager = _run_case(
        wrapper,
        case,
        seq_lens_kv=runtime_seq_lens_kv,
        qo_indptr=qo_indptr,
    )
    _assert_case_correct(eager, case)
    if not exercise_all_paths:
        return eager

    standalone = _run_standalone(
        case,
        seq_lens_kv,
        max_kv_len=max_kv_len,
        qo_indptr=qo_indptr,
        max_q_len=max_q_len,
    )
    _assert_case_correct(standalone, case)
    torch.testing.assert_close(standalone, eager, rtol=0, atol=0)

    graph_out = torch.full_like(eager, float("nan"))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = _run_case(
            wrapper,
            case,
            seq_lens_kv=runtime_seq_lens_kv,
            qo_indptr=qo_indptr,
            out=graph_out,
            validate=False,
        )
    assert captured is graph_out
    graph_out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    _assert_case_correct(graph_out, case)
    torch.testing.assert_close(graph_out, eager, rtol=0, atol=0)
    policy = dict(wrapper.policy)
    if (
        qo_indptr is None
        and runtime_seq_lens_kv is not None
        and policy["kv_lengths_mode"] == "dynamic"
        and policy["kv_prefix_mode"] == "dynamic"
    ):
        saved_length = seq_lens_kv[0].clone()
        saved_pages = case.block_tables[0].clone()
        seq_lens_kv[0] = 0
        case.block_tables[0].fill_(-1)
        graph_out.fill_(8)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(
            graph_out[0].float(),
            torch.full_like(graph_out[0].float(), 8),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            graph_out[1:].float(), eager[1:].float(), rtol=0, atol=0
        )
        seq_lens_kv[0].copy_(saved_length)
        case.block_tables[0].copy_(saved_pages)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(graph_out.float(), eager.float(), rtol=0, atol=0)
    return eager


def _with_reference(
    case,
    *,
    q: Optional[torch.Tensor] = None,
    qo_indptr: Optional[torch.Tensor] = None,
    splits_kv: int = 1,
    num_insts_kv: int = _FP8_NUM_KV_INSTANCES,
    q_tokens_per_cta: int = 1,
):
    """Return a case whose oracle reflects its current mutable Q/K/V data."""

    query = case.q if q is None else q
    if query.dtype == _FP8:
        reference = _fp8_decode_reference(
            query,
            case.k_cache,
            case.v_cache,
            case.paged_kv_indptr,
            case.paged_kv_indices,
            case.paged_kv_last_page_len,
            softmax_scale=case.softmax_scale,
            output_scale=case.output_scale,
            out_dtype=case.out_dtype,
            o_scale=case.o_scale,
            mask_type=case.mask_type,
            window_left=case.window_left,
            qo_indptr=qo_indptr,
            splits_kv=splits_kv,
            num_insts_kv=num_insts_kv,
            q_tokens_per_cta=q_tokens_per_cta,
        )
    else:
        reference = _decode_reference(
            query,
            case.k_cache,
            case.v_cache,
            case.paged_kv_indptr,
            case.paged_kv_indices,
            case.paged_kv_last_page_len,
            sm_scale=1.0 / math.sqrt(query.shape[-1]),
            q_scale=case.q_scale,
            k_scale=case.k_scale,
            v_scale=case.v_scale,
            mask_type=case.mask_type,
            window_left=case.window_left,
            qo_indptr=qo_indptr,
        )
    return replace(case, q=query, reference_real=reference)


def _pack_decode_case(
    case: _DecodeCase,
    q_lens: Sequence[int],
) -> tuple[_DecodeCase, torch.Tensor]:
    """Pack fixed-Q storage and return its cumulative runtime Q offsets."""

    if case.q.ndim != 4 or len(q_lens) != case.q.shape[0]:
        raise ValueError("packed-Q source must be [B, SQ, H, D] with B lengths")
    if min(q_lens) <= 0 or max(q_lens) > case.q.shape[1]:
        raise ValueError("packed Q lengths must be positive and within source SQ")
    offsets = [0]
    for q_len in q_lens:
        offsets.append(offsets[-1] + q_len)
    qo_indptr = torch.tensor(offsets, dtype=torch.int32, device=case.q.device)
    packed_q = torch.cat(
        [case.q[batch_idx, :q_len] for batch_idx, q_len in enumerate(q_lens)]
    ).contiguous()
    return _with_reference(case, q=packed_q, qo_indptr=qo_indptr), qo_indptr


def _exercise_auto_case(
    case: _DecodeCase,
    *,
    qo_indptr: Optional[torch.Tensor] = None,
    max_q_len: Optional[int] = None,
    exercise_all_paths: bool = False,
    dynamic_kv: bool = True,
) -> dict[str, object]:
    """Plan automatically and validate one eager public-interface launch."""

    page_size = int(case.k_cache.shape[2])
    seq_lens_kv = _seq_lens_from_csr(
        case.paged_kv_indptr,
        case.paged_kv_last_page_len,
        page_size,
    )
    max_kv_len = int(seq_lens_kv.max().item())
    wrapper = _plan_case(
        case,
        max_kv_len=max_kv_len,
        qo_indptr=qo_indptr,
        max_q_len=max_q_len,
        dynamic_kv=dynamic_kv,
    )
    policy = dict(wrapper.policy)
    _assert_auto_policy(policy, {}, device=case.q.device)
    _exercise_public_paths(
        wrapper,
        case,
        seq_lens_kv,
        max_kv_len=max_kv_len,
        exercise_all_paths=exercise_all_paths,
        qo_indptr=qo_indptr,
        max_q_len=max_q_len,
    )
    return policy


def _exercise_explicit_profile_case(
    monkeypatch: pytest.MonkeyPatch,
    case: _DecodeCase,
    explicit_profile: dict[str, object],
    *,
    qo_indptr: Optional[torch.Tensor] = None,
    max_q_len: Optional[int] = None,
    exercise_all_paths: bool = False,
) -> dict[str, object]:
    """Run a public path with ``explicit_profile`` pinned over automatic selection."""

    original_make_decode_config = decode_selection.make_decode_config

    def _make_explicit_config(*args, **kwargs):
        source = kwargs.get("args")
        kwargs["args"] = (
            explicit_profile if source is None else (source, explicit_profile)
        )
        return original_make_decode_config(*args, **kwargs)

    _patch_decode_config(
        monkeypatch,
        "make_decode_config",
        _make_explicit_config,
    )
    decode_launch.resolve_decode_launch_spec.cache_clear()
    decode_launch.get_compiled_decode.cache_clear()
    try:
        return _exercise_auto_case(
            case,
            qo_indptr=qo_indptr,
            max_q_len=max_q_len,
            exercise_all_paths=exercise_all_paths,
        )
    finally:
        decode_launch.resolve_decode_launch_spec.cache_clear()
        decode_launch.get_compiled_decode.cache_clear()


def _exercise_explicit_kv256_case(
    monkeypatch: pytest.MonkeyPatch,
    case: _DecodeCase,
    *,
    exercise_all_paths: bool = False,
) -> dict[str, object]:
    """Run a public path with the qualified logical KV256 profile pinned."""

    return _exercise_explicit_profile_case(
        monkeypatch,
        case,
        {
            "use_keeps_mma_ab": True,
            "tile_size_q": 64,
            "tile_size_kv": 256,
            "groups_tokens_heads_q": True,
        },
        exercise_all_paths=exercise_all_paths,
    )


@torch.no_grad()
def _apply_decode_correction_pattern(case, pattern: str):
    query = case.q.unsqueeze(1) if case.q.ndim == 3 else case.q
    query.zero_()
    logical_rows = torch.arange(
        query.shape[1] * query.shape[2], device=query.device
    ).view(query.shape[1], query.shape[2])
    if pattern == "identity":
        signs = torch.ones_like(logical_rows)
    elif pattern == "mixed":
        signs = torch.where(logical_rows.remainder(2) == 0, 1, -1)
    else:
        raise ValueError(f"unsupported correction pattern {pattern!r}")
    magnitude = 8 if query.dtype == torch.float8_e4m3fn else 1
    query[..., 0] = (magnitude * signs).to(query.dtype).unsqueeze(0)

    page_size = case.k_cache.shape[2]
    for batch_idx in range(query.shape[0]):
        page_begin = int(case.paged_kv_indptr[batch_idx].item())
        page_end = int(case.paged_kv_indptr[batch_idx + 1].item())
        page_ids = case.paged_kv_indices[page_begin:page_end].to(torch.long)
        logical_tokens = torch.arange(page_ids.numel() * page_size, device=query.device)
        stored_k = (32 - logical_tokens // 128).clamp_min(0).to(case.k_cache.dtype)
        case.k_cache[page_ids, :, :, 0] = stored_k.view(-1, 1, page_size).expand(
            -1, case.k_cache.shape[1], -1
        )

    return _with_reference(case)


@torch.no_grad()
def _apply_speculative_tail_markers(case):
    """Make dense and bottom-right causal SQ>1 results observably different."""

    query = case.q if case.q.ndim == 4 else case.q.unsqueeze(1)
    if query.shape[1] <= 1:
        raise ValueError("tail-marker coverage requires SQ>1 input")
    query.zero_()
    query[..., 0] = 8 if query.dtype == _FP8 else 1
    case.k_cache.zero_()
    case.v_cache.zero_()
    page_size = int(case.k_cache.shape[2])
    for batch_idx in range(query.shape[0]):
        page_begin = int(case.paged_kv_indptr[batch_idx].item())
        page_end = int(case.paged_kv_indptr[batch_idx + 1].item())
        page_ids = case.paged_kv_indices[page_begin:page_end].long()
        kv_len = (page_end - page_begin - 1) * page_size + int(
            case.paged_kv_last_page_len[batch_idx].item()
        )
        for tail_idx in range(query.shape[1] - 1):
            logical_token = kv_len - query.shape[1] + 1 + tail_idx
            page_id = page_ids[logical_token // page_size]
            page_offset = logical_token % page_size
            case.k_cache[page_id, :, page_offset, 0] = 80
            value_marker = (
                tail_idx + 1 if case.v_cache.dtype == _FP8 else 8 * (tail_idx + 1)
            )
            case.v_cache[page_id, :, page_offset, 0] = value_marker
    return _with_reference(case)


@_REQUIRES_BLACKWELL_PRIMTS_GPU
@pytest.mark.parametrize(
    ("kv_lens", "num_qo_heads", "owned_lengths", "seq_len_q", "page_size"),
    (
        ((32768, 16385, 8192), 64, False, 1, 64),
        ((32768, 16385, 8192, 257), 64, False, 1, 64),
        ((8192,) * 8, 8, True, 1, 64),
        ((32768,) * 8, 8, True, 1, 64),
        ((32768,) * 8, 16, True, 4, 32),
        ((32768, 16385, 8192, 4097, 2048, 1025, 512, 257), 16, False, 4, 32),
    ),
)
def test_attention_ts_decode_runtime_split_accuracy(
    kv_lens, num_qo_heads, owned_lengths, seq_len_q, page_size
):
    """Check live split prefixes and fixed-length cluster paths against the reference."""
    case = _make_decode_case(
        kv_lens=kv_lens,
        num_qo_heads=num_qo_heads,
        num_kv_heads=1,
        head_dim=128,
        seq_len_q=seq_len_q,
        page_size=page_size,
        qkv_dtype=_FP8,
        out_dtype=torch.float16,
        cache_form="combined",
        mask_type="causal",
        device="cuda",
        seed=6979,
    )
    wrapper = _plan_case(case, max_kv_len=max(kv_lens), dynamic_kv=not owned_lengths)
    seq_lens_kv = _seq_lens_from_csr(
        case.paged_kv_indptr, case.paged_kv_last_page_len, page_size
    )
    _exercise_public_paths(
        wrapper,
        case,
        seq_lens_kv,
        max_kv_len=max(kv_lens),
        exercise_all_paths=True,
    )


@_REQUIRES_BLACKWELL_PRIMTS_GPU
@pytest.mark.parametrize(
    ("dtype", "page_size"), ((torch.bfloat16, 16), (torch.float16, 128))
)
def test_attention_ts_decode_paged_wide_head_group_graph(dtype, page_size):
    """Ordinary paged Keeps must bind its per-instance K/V staging base."""
    kv_lens = (512, 507)
    case = _make_decode_case(
        kv_lens=kv_lens,
        num_qo_heads=128,
        num_kv_heads=1,
        head_dim=128,
        seq_len_q=1,
        page_size=page_size,
        qkv_dtype=dtype,
        out_dtype=dtype,
        cache_form="tuple",
        mask_type="causal",
        device="cuda",
        seed=41283,
    )
    wrapper = BatchDecodePagedTSWrapper()
    wrapper.plan(
        case.q.device,
        len(kv_lens),
        128,
        1,
        128,
        page_size,
        max(kv_lens),
        q_dtype=dtype,
        mask_type="causal",
        split_kv=False,
    )
    seq_lens_kv = torch.tensor(kv_lens, dtype=torch.int32, device=case.q.device)
    out = torch.empty_like(case.q)

    def run():
        return wrapper.run(
            case.q,
            case.paged_kv_cache,
            seq_lens_kv,
            case.block_tables,
            out=out,
            validate=False,
        )

    assert run() is out
    _assert_case_correct(out, case)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for _ in range(2):
        out.fill_(torch.nan)
        graph.replay()
        _assert_case_correct(out, case)


def test_attention_ts_decode_storage_page_size_contract() -> None:
    """An encoded fragment must divide its physical cache page."""

    assert validate_storage_page_size(4, 4) == 4
    assert validate_storage_page_size(4, 16) == 16
    with pytest.raises(ValueError, match="divisible by page_size"):
        validate_storage_page_size(4, 18)
    assert validate_storage_page_size(8, 32) == 32
    assert validate_storage_page_size(16, 32) == 32
    with pytest.raises(ValueError, match="divisible by page_size"):
        validate_storage_page_size(16, 24)
    with pytest.raises(TypeError, match="must be a positive integer"):
        validate_storage_page_size(4, True)


def test_attention_ts_decode_dtype_pair_guards() -> None:
    """Reject unsupported mixes while allowing transformed KV and FP8 PV."""

    validate_dtype_pair(
        torch.bfloat16, torch.bfloat16, torch.float8_e4m3fn, torch.bfloat16
    )
    with pytest.raises(NotImplementedError, match=r"attention-ts decode supports"):
        validate_dtype_pair(
            torch.float16, torch.float8_e4m3fn, torch.float16, torch.float16
        )
    for q_dtype, v_dtype in (
        (torch.float16, torch.float8_e4m3fn),
        (torch.float8_e4m3fn, torch.bfloat16),
        (torch.bfloat16, torch.float16),
    ):
        with pytest.raises(NotImplementedError, match=r"attention-ts decode supports"):
            validate_dtype_pair(q_dtype, q_dtype, v_dtype, torch.float16)


@pytest.mark.parametrize("kv_dtype", (torch.float8_e4m3fn, torch.uint8))
def test_attention_ts_decode_common_kv_dtype_alias(kv_dtype):
    from flashinfer.attention.prims_ts.common.attention_args import resolve_kv_dtypes

    assert resolve_kv_dtypes(torch.bfloat16, None, None, kv_dtype) == (
        kv_dtype,
        kv_dtype,
    )
    assert resolve_kv_dtypes(torch.bfloat16, kv_dtype, kv_dtype, kv_dtype) == (
        kv_dtype,
        kv_dtype,
    )
    with pytest.raises(ValueError, match="must agree"):
        resolve_kv_dtypes(torch.bfloat16, torch.bfloat16, None, kv_dtype)
    with pytest.raises(ValueError, match="must agree"):
        resolve_kv_dtypes(torch.bfloat16, None, torch.bfloat16, kv_dtype)


def test_attention_ts_decode_public_query_geometry_guards() -> None:
    """Reject unsafe Q extents and head ratios above 128."""

    int32_max = 2**31 - 1
    validate_decode_query_head_extent(
        batch_size=int32_max,
        num_qo_heads=1,
        max_q_len=1,
    )
    with pytest.raises(
        NotImplementedError,
        match=r"batch_size \* max_q_len \* num_qo_heads.*signed int32",
    ):
        validate_decode_query_head_extent(
            batch_size=int32_max + 1,
            num_qo_heads=1,
            max_q_len=1,
        )

    for supported_ratio in range(1, 129):
        validate_head_geometry(supported_ratio, 1)
    with pytest.raises(ValueError, match="must be divisible"):
        validate_head_geometry(127, 2)
    with pytest.raises(ValueError, match=r"1 <= Hq/Hkv <= 128"):
        validate_head_geometry(129, 1)


@pytest.mark.parametrize(
    ("head_ratio", "expected_mma", "expected_tile_q"),
    (
        (1, "swaps_mma_ab", 8),
        (8, "swaps_mma_ab", 8),
        (9, "swaps_mma_ab", 16),
        (16, "swaps_mma_ab", 16),
        (17, "swaps_mma_ab", 32),
        (32, "swaps_mma_ab", 32),
        (33, "keeps_mma_ab", 64),
        (64, "keeps_mma_ab", 64),
        (65, "keeps_mma_ab", 128),
        (128, "keeps_mma_ab", 128),
    ),
)
@pytest.mark.parametrize("head_dim", (64, 128, 256), ids=lambda value: f"d{value}")
def test_attention_ts_decode_fp8_head_ratio_buckets(
    monkeypatch: pytest.MonkeyPatch,
    head_ratio: int,
    expected_mma: str,
    expected_tile_q: int,
    head_dim: int,
) -> None:
    """Dispatch each supported ratio range to its smallest qualified Q tile."""
    _mock_decode_hardware(monkeypatch)

    from contextlib import nullcontext

    monkeypatch.setattr(torch.cuda, "device", lambda *_args, **_kwargs: nullcontext())
    _patch_decode_config(
        monkeypatch,
        "get_max_active_clusters_for_cluster_size",
        lambda cluster_size: 152 // cluster_size,
    )
    decode_launch.resolve_decode_launch_spec.cache_clear()
    try:
        spec = decode_launch.resolve_decode_launch_spec(
            0,
            256,
            head_ratio,
            1,
            head_dim,
            32,
            4096,
            1,
            "float8_e4m3fn",
            "float8_e4m3fn",
            "float8_e4m3fn",
            "float8_e4m3fn",
            "HND",
            "dense",
            False,
            -1,
        )
    finally:
        decode_launch.resolve_decode_launch_spec.cache_clear()

    policy = dict(spec.policy)
    assert policy["mma_variant"] == expected_mma
    assert policy["tile_size_q"] == expected_tile_q
    assert policy["groups_tokens_heads_q"] is True


def test_attention_ts_decode_reserves_int32_kv_tile_padding() -> None:
    """The public K/V bound leaves room for the final exclusive tile endpoint."""

    safe_max = 2**31 - DECODE_MAX_KV_TILE_SIZE
    assert safe_max == DECODE_MAX_KV_LEN
    assert validate_max_kv_len(safe_max, "max_kv_len") == safe_max
    assert safe_max + DECODE_MAX_KV_TILE_SIZE - 1 == 2**31 - 1
    assert (
        safe_max + DECODE_MAX_KV_TILE_SIZE - 1
    ) // DECODE_MAX_KV_TILE_SIZE * DECODE_MAX_KV_TILE_SIZE <= 2**31 - 1
    assert (
        safe_max + 1 + DECODE_MAX_KV_TILE_SIZE - 1
    ) // DECODE_MAX_KV_TILE_SIZE * DECODE_MAX_KV_TILE_SIZE == 2**31

    with pytest.raises(
        NotImplementedError,
        match=rf"max_kv_len must be <= {safe_max}.*signed int32",
    ):
        validate_max_kv_len(safe_max + 1, "max_kv_len")

    validate_decode_policy_kv_tile_size(
        type("Config", (), {"tile_size_kv": DECODE_MAX_KV_TILE_SIZE})()
    )
    unsupported_tile_size = DECODE_MAX_KV_TILE_SIZE * 2
    with pytest.raises(
        RuntimeError,
        match=(
            rf"K/V tile no larger than {DECODE_MAX_KV_TILE_SIZE}"
            rf".*got {unsupported_tile_size}"
        ),
    ):
        validate_decode_policy_kv_tile_size(
            type("Config", (), {"tile_size_kv": unsupported_tile_size})()
        )


def test_attention_ts_decode_workspace_layout_uses_explicit_reducer_mode() -> None:
    """FP8 partial-O storage follows the selected reducer, not shape inference."""

    scratch_shapes = (
        (2, 3, 4, 5, 128),
        (2, 3, 4, 5),
        (2, 3, 5),
    )
    separate = make_decode_workspace_layout(
        scratch_shapes,
        torch.float8_e4m3fn,
        use_separate_reduction_kernel=True,
    )
    inline = make_decode_workspace_layout(
        scratch_shapes,
        torch.float8_e4m3fn,
        use_separate_reduction_kernel=False,
    )
    assert separate.partial_o.dtype == torch.bfloat16
    assert inline.partial_o.dtype == torch.float16


@pytest.mark.parametrize(
    (
        "tile_size_q",
        "tile_size_kv",
        "use_keeps_mma_ab",
        "total_kv_tiles",
        "expected_budgets",
    ),
    (
        (64, 128, True, 32, (None, None, None)),
        (128, 128, False, 32, (None, None, None)),
        (128, 128, True, 1, (184, 88, 56)),
        (64, 256, True, 31, (None, None, None)),
        (64, 256, True, 32, (152, 152, 56)),
    ),
)
def test_attention_ts_decode_register_reallocation_follows_task_graph(
    tile_size_q: int,
    tile_size_kv: int,
    use_keeps_mma_ab: bool,
    total_kv_tiles: int,
    expected_budgets: tuple[int | None, int | None, int | None],
) -> None:
    """Register hand-off follows topology and amortized KV256 loop length."""

    config = FmhaDecodeConfig(
        fixed_seqlen=True,
        tile_size_q=tile_size_q,
        tile_size_kv=tile_size_kv,
        use_keeps_mma_ab=use_keeps_mma_ab,
        total_kv_tiles=total_kv_tiles,
    )
    budgets = (
        config.softmax_task_num_registers,
        config.correction_task_num_registers,
        config.mma_load_task_num_registers,
    )
    assert budgets == expected_budgets
    assert config.uses_task_register_reallocation is (expected_budgets[0] is not None)
    if config.uses_task_register_reallocation:
        assert all(value is not None and value % 8 == 0 for value in budgets)


@pytest.mark.parametrize(
    ("load_warps", "num_insts_kv", "q_dtype", "kv_dtype", "transformed_tmem"),
    [
        *[
            pytest.param(
                warps,
                insts,
                Float16,
                Float16,
                False,
                id=f"native-load{warps}-inst{insts}",
            )
            for warps in (1, 4, 8)
            for insts in (1, 2)
        ],
        *[
            pytest.param(warps, 1, q, kv, tmem, id=f"{name}-load{warps}")
            for warps in (4, 8)
            for name, q, kv, tmem in (
                ("bf16q-fp8kv", BFloat16, Float8E4M3FN, False),
                ("bf16q-nvfp4kv", BFloat16, Float4E2M1FN, False),
                ("fp8q-nvfp4kv", Float8E4M3FN, Float4E2M1FN, True),
            )
        ],
    ],
)
def test_attention_ts_decode_register_reallocation_fits_initial_cta_pool(
    load_warps: int,
    num_insts_kv: int,
    q_dtype,
    kv_dtype,
    transformed_tmem: bool,
) -> None:
    """Padding, active tasks and transforms must fit the initial CTA pool."""
    from flashinfer.attention.prims_ts.variants.decode.kernel.warp_roles import (
        active_warp_roles,
    )

    mixed_precision = q_dtype != kv_dtype
    config = FmhaDecodeConfig(
        use_keeps_mma_ab=not mixed_precision,
        tile_size_q=16 if mixed_precision else 128,
        tile_size_kv=128,
        headdim=256 if num_insts_kv == 1 else 128,
        head_dim_per_stage_kv=128 if num_insts_kv == 1 else 0,
        num_insts_kv=num_insts_kv,
        o_stages=1 if num_insts_kv == 1 else 2,
        q_dtype=q_dtype,
        kv_dtype=kv_dtype,
        store_transformed_kv_in_tmem=transformed_tmem,
        transform_kv_warp_idx=4,
        transform_kv_num_warps=4,
        load_warp_idx=16,
        load_num_warps=load_warps,
    )
    threads = config.threads_per_cta
    requested = 0
    warpgroup_budgets: dict[int, set[int]] = {}
    for role in active_warp_roles(config):
        if role.is_padding:
            budget = config.padding_task_num_registers(
                role.preferred_warp_idx, role.num_warps
            )
            if role.num_warps != 4 or config.use_transform_kv:
                assert budget == config.mma_load_task_num_registers
        elif role.name.startswith("softmax"):
            budget = config.softmax_task_num_registers
        elif role.name == "correction":
            budget = config.correction_task_num_registers
        elif role.name == "transform_kv":
            budget = config.transform_kv_task_num_registers
        else:
            budget = config.mma_load_task_num_registers
        assert budget is not None and 24 <= budget <= 256 and budget % 8 == 0
        requested += 32 * role.num_warps * budget
        for warp in range(
            role.preferred_warp_idx, role.preferred_warp_idx + role.num_warps
        ):
            warpgroup_budgets.setdefault(warp // 4, set()).add(budget)
    assert all(len(budgets) == 1 for budgets in warpgroup_budgets.values())
    initial_per_thread = 65536 // (threads * 8) * 8
    assert requested <= threads * initial_per_thread


@_REQUIRES_PRIMTS_GPU
def test_attention_ts_decode_launch_and_plan_reject_unsafe_int32_kv_bound() -> None:
    """Standalone launch and reusable planning share the padded-coordinate cap."""

    device = torch.device("cuda")
    page_size = 16
    assert (
        get_prims_ts_batch_decode_workspace_size(
            batch_size=1,
            num_qo_heads=8,
            num_kv_heads=1,
            head_dim=64,
            page_size=page_size,
            max_kv_len=DECODE_MAX_KV_LEN,
            device=device,
        )
        > 0
    )
    q = torch.empty((1, 8, 64), dtype=torch.float16, device=device)
    kv_cache = torch.empty((1, 2, 1, page_size, 64), dtype=torch.float16, device=device)
    paged_kv_indices = torch.tensor((0,), dtype=torch.int32, device=device)
    block_tables = paged_kv_indices.view(1, 1)
    last_page_len = torch.tensor((page_size,), dtype=torch.int32, device=device)
    seq_lens_kv = last_page_len.clone()
    unsafe_max = DECODE_MAX_KV_LEN + 1

    with pytest.raises(
        NotImplementedError, match=r"padded FMHA decode K/V coordinates"
    ):
        batch_decode_with_paged_kv_cache(
            q,
            kv_cache,
            block_tables,
            seq_lens_kv,
            workspace_buffer=torch.empty(1, dtype=torch.uint8, device=device),
            max_kv_len=unsafe_max,
        )

    with pytest.raises(
        NotImplementedError, match=r"padded FMHA decode K/V coordinates"
    ):
        BatchDecodePagedTSWrapper().plan(device, 1, 8, 1, 64, page_size, unsafe_max)


@pytest.mark.parametrize(
    ("tile_size_q", "head_dim", "split_kv"),
    ((8, 64, 2), (16, 128, 32), (128, 256, 128)),
)
def test_attention_ts_decode_reduction_mode_order_is_structural(
    tile_size_q: int,
    head_dim: int,
    split_kv: int,
) -> None:
    """FMHA reducer order is independent of measured shape crossovers."""

    assert select_split_kv_modes(
        family="fmha_decode",
        topology="1cta",
        tile_size_q=tile_size_q,
        head_dim=head_dim,
        head_dim_per_cta_v=None,
        split_kv=split_kv,
        available_modes=(
            "gmem_reduction",
            "gmem_reduction_with_separate_kernel",
            "cluster_smem_reduction",
        ),
    ) == (
        "cluster_smem_reduction",
        "gmem_reduction_with_separate_kernel",
        "gmem_reduction",
    )


_DECODE_PUBLIC_SURFACES = (
    BatchDecodePagedTSWrapper.__init__,
    BatchDecodePagedTSWrapper.plan,
    BatchDecodePagedTSWrapper.run,
    batch_decode_with_paged_kv_cache,
    get_prims_ts_batch_decode_workspace_size,
)


def test_attention_ts_decode_wrapper_has_compile_oriented_contract() -> None:
    """Freeze the compile-oriented plan/run split."""

    assert tuple(inspect.signature(batch_decode_with_paged_kv_cache).parameters) == (
        "q",
        "paged_kv_cache",
        "block_tables",
        "seq_lens_kv",
        "kv_scale_factors",
        "seq_len_q",
        "qo_indptr",
        "max_q_len",
        "mask_type",
        "window_left",
        "kv_layout",
        "softmax_scale",
        "output_scale",
        "out",
        "lse",
        "return_lse",
        "attention_sinks",
        "lse_mode",
        "out_dtype",
        "page_size",
        "split_kv",
        "workspace_buffer",
        "max_kv_len",
        "validate",
        "out_scale",
        "enable_pdl",
    )
    one_shot_parameters = inspect.signature(batch_decode_with_paged_kv_cache).parameters
    assert one_shot_parameters["out_scale"].kind is inspect.Parameter.KEYWORD_ONLY
    assert one_shot_parameters["out_scale"].default is None
    assert tuple(inspect.signature(BatchDecodePagedTSWrapper.__init__).parameters) == (
        "self",
        "kv_layout",
    )
    assert tuple(inspect.signature(BatchDecodePagedTSWrapper.plan).parameters) == (
        "self",
        "device",
        "batch_size",
        "num_qo_heads",
        "num_kv_heads",
        "head_dim",
        "page_size",
        "max_kv_len",
        "max_q_len",
        "packed_query",
        "q_dtype",
        "k_dtype",
        "v_dtype",
        "kv_dtype",
        "out_dtype",
        "mask_type",
        "lse_mode",
        "use_attention_sinks",
        "window_left",
        "seq_lens_kv",
        "workspace_buffer",
        "storage_page_size",
        "split_kv",
        "validate",
        "initialize_workspace",
        "softmax_scale",
        "output_scale",
        "out_scale_dtype",
        "enable_pdl",
    )
    plan_parameters = inspect.signature(BatchDecodePagedTSWrapper.plan).parameters
    assert plan_parameters["out_scale_dtype"].kind is inspect.Parameter.KEYWORD_ONLY
    assert plan_parameters["out_scale_dtype"].default is None
    run_parameters = inspect.signature(BatchDecodePagedTSWrapper.run).parameters
    assert tuple(run_parameters) == (
        "self",
        "q",
        "paged_kv_cache",
        "seq_lens_kv",
        "block_tables",
        "kv_scale_factors",
        "qo_indptr",
        "softmax_scale",
        "output_scale",
        "max_q_len",
        "max_kv_len",
        "out",
        "out_scale",
        "lse",
        "return_lse",
        "attention_sinks",
        "validate",
    )
    assert run_parameters["out_scale"].kind is inspect.Parameter.KEYWORD_ONLY
    assert run_parameters["out_scale"].default is None
    assert run_parameters["validate"].kind is inspect.Parameter.KEYWORD_ONLY
    assert run_parameters["validate"].default is True

    assert DecodePlanState.__dataclass_params__.frozen is True
    assert {"batch_size", "max_kv_len", "max_q_len", "seq_lens_kv"}.issubset(
        inspect.signature(BatchDecodePagedTSWrapper.plan).parameters
    )
    request_fields = {"qo_indptr", "block_tables"}
    assert request_fields.isdisjoint(DecodePlanState.__dataclass_fields__)


_FORBIDDEN_DECODE_TUNING_PARAMETERS = frozenset(
    {
        "args",
        "auto_tuner",
        "autotuner",
        "config",
        "enable_clc",
        "fixed_split_size",
        "groups_tokens_heads_q",
        "kv_stages",
        "mma_variant",
        "num_insts_kv",
        "num_stages",
        "num_warps",
        "o_stages",
        "profile",
        "q_stages",
        "reduction_mode",
        "schedule",
        "single_kv",
        "split_kv_mode",
        "splits_kv",
        "tile_size_kv",
        "tile_size_q",
        "use_cluster_smem_reduction",
        "use_keeps_mma_ab",
        "use_persistent_scheduler",
        "use_separate_reduction_kernel",
        "warp_specialization",
    }
)
_FORBIDDEN_TUNING_TOKEN_PREFIXES = frozenset(
    {
        "autotun",
        "clc",
        "config",
        "cta",
        "impl",
        "inst",
        "kernel",
        "mma",
        "pdl",
        "persist",
        "profil",
        "reduc",
        "schedul",
        "split",
        "stag",
        "tile",
        "warp",
    }
)
_FORBIDDEN_TUNING_TOKEN_SEQUENCES = (
    ("groups", "tokens", "heads"),
    ("single", "kv"),
    ("tensor", "cores"),
)


def test_attention_ts_decode_public_surfaces_have_no_internal_tuning_knobs() -> None:
    """Keep launch-policy controls private without freezing whole signatures."""

    violations = []
    for surface in _DECODE_PUBLIC_SURFACES:
        parameters = inspect.signature(surface).parameters
        for parameter in parameters.values():
            if parameter.name == "split_kv":
                # A public on/off permission is not a tile, fanout or reducer
                # tuning knob. It is fixed at planning, not on run().
                assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
                assert parameter.default is True
                assert parameter.annotation in (bool, "bool")
                continue
            if parameter.name == "enable_pdl":
                # The FlashInfer-wide PDL switch, resolved at planning.
                assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
                assert parameter.default is None
                continue
            if parameter.kind is inspect.Parameter.VAR_KEYWORD:
                violations.append(f"{surface.__qualname__}.**{parameter.name}")
                continue
            tokens = tuple(parameter.name.split("_"))
            has_forbidden_token = any(
                token.startswith(prefix)
                for token in tokens
                for prefix in _FORBIDDEN_TUNING_TOKEN_PREFIXES
            )
            has_forbidden_sequence = any(
                tokens[index : index + len(sequence)] == sequence
                for sequence in _FORBIDDEN_TUNING_TOKEN_SEQUENCES
                for index in range(len(tokens) - len(sequence) + 1)
            )
            if (
                parameter.name in _FORBIDDEN_DECODE_TUNING_PARAMETERS
                or has_forbidden_token
                or has_forbidden_sequence
            ):
                violations.append(f"{surface.__qualname__}.{parameter.name}")

    assert violations == []


@pytest.mark.parametrize(
    ("split_kv_mode", "num_heads_q", "persistent", "expected_pdl"),
    (
        ("disabled", 8, False, True),
        ("disabled", 8, True, True),
        ("gmem_reduction_with_separate_kernel", 16, False, True),
        ("gmem_reduction", 8, False, False),
        ("cluster_smem_reduction", 8, False, False),
    ),
)
def test_attention_ts_decode_pdl_never_changes_the_launch(
    split_kv_mode: str, num_heads_q: int, persistent: bool, expected_pdl: bool
) -> None:
    """PDL is resolved after launch selection and only where it is supported."""

    def make(use_pdl: bool):
        args = {"fixed_seqlen": True, "use_pdl": use_pdl}
        if persistent:
            args["use_persistent_scheduler"] = True
        splits_kv = 1 if split_kv_mode == "disabled" else 4
        return make_decode_config(
            headdim=128,
            args=args,
            seq_len_q=1,
            seq_len_kv=8192,
            batch_size=1,
            num_heads_q=num_heads_q,
            num_heads_kv=1,
            q_dtype=BFloat16,
            k_dtype=BFloat16,
            v_dtype=BFloat16,
            o_dtype=BFloat16,
            qkv_layout="pagedKv",
            num_tokens_per_page=32,
            split_kv_mode=split_kv_mode,
            splits_kv=splits_kv,
            max_splits_kv=splits_kv if splits_kv > 1 else None,
            mask_type="dense",
            auto_tuner=False,
        )

    without_pdl = make(False)
    with_pdl = make(True)
    assert not without_pdl.use_pdl
    assert with_pdl.use_pdl is expected_pdl
    assert with_pdl.supports_pdl is expected_pdl
    assert replace(with_pdl, use_pdl=False) == without_pdl


@pytest.mark.parametrize(
    ("batch_size", "num_heads_q", "seq_len_q", "seq_len_kv", "launch", "expected_pdl"),
    (
        (1, 64, 1, 8192, "separate_reducer", True),
        (1, 8, 2, 65536, "fused_reducer", False),
        (1, 8, 1, 8192, "cluster", False),
        # Split-KV clears the persistent scheduler, so automatic persistence
        # is a direct launch.
        (256, 8, 1, 8192, "persistent", True),
    ),
    ids=("separate_reducer", "fused_reducer", "cluster", "persistent"),
)
def test_attention_ts_decode_pdl_never_changes_the_auto_launch(
    monkeypatch: pytest.MonkeyPatch,
    batch_size: int,
    num_heads_q: int,
    seq_len_q: int,
    seq_len_kv: int,
    launch: str,
    expected_pdl: bool,
) -> None:
    """Automatic selection resolves the same launch with and without PDL."""
    from contextlib import nullcontext

    _mock_decode_hardware(monkeypatch)
    monkeypatch.setattr(torch.cuda, "device", lambda *_args, **_kwargs: nullcontext())
    _patch_decode_config(
        monkeypatch,
        "get_max_active_clusters_for_cluster_size",
        lambda cluster_size: 152 // cluster_size,
    )

    def resolve(use_pdl: bool):
        return resolve_decode_launch_spec.__wrapped__(
            0,
            batch_size,
            num_heads_q,
            1,
            128,
            32,
            seq_len_kv,
            seq_len_q,
            "bfloat16",
            "bfloat16",
            "bfloat16",
            "bfloat16",
            "HND",
            "dense",
            False,
            -1,
            use_pdl=use_pdl,
        )

    without_pdl = resolve(False)
    with_pdl = resolve(True)
    cfg = with_pdl.config
    if not cfg.use_split_kv:
        selected = "persistent" if cfg.use_persistent_scheduler else "direct"
    elif cfg.use_cluster_smem_reduction:
        selected = "cluster"
    elif cfg.use_separate_reduction_kernel:
        selected = "separate_reducer"
    else:
        selected = "fused_reducer"
    assert selected == launch
    assert not without_pdl.config.use_pdl
    assert cfg.use_pdl is expected_pdl
    assert cfg.supports_pdl is expected_pdl
    assert replace(with_pdl, config=replace(cfg, use_pdl=False)) == without_pdl


_STATIC_SPLIT = {"use_split_kv": True, "splits_kv": 4, "max_splits_kv": 4}


@pytest.mark.parametrize(
    ("launch_args", "expected_pdl"),
    (
        ({}, True),
        ({"use_persistent_scheduler": True}, True),
        ({**_STATIC_SPLIT, "use_separate_reduction_kernel": True}, True),
        (_STATIC_SPLIT, False),
        ({**_STATIC_SPLIT, "use_cluster_smem_reduction": True}, False),
    ),
    ids=("direct", "persistent", "separate_reducer", "fused_reducer", "cluster"),
)
def test_attention_ts_decode_static_config_resolves_pdl(
    monkeypatch: pytest.MonkeyPatch,
    launch_args: dict[str, object],
    expected_pdl: bool,
) -> None:
    """The shape-less constructor applies the same effective PDL rule, and a
    requested PDL that the launch cannot keep is logged at debug level."""
    from flashinfer.jit import core as jit_core

    messages: list[str] = []
    monkeypatch.setattr(
        jit_core.logger, "debug", lambda msg, *args: messages.append(str(msg))
    )

    without_pdl = make_decode_config(headdim=128, args={**launch_args})
    assert not any("without PDL" in message for message in messages)
    with_pdl = make_decode_config(headdim=128, args={**launch_args, "use_pdl": True})
    assert not without_pdl.use_pdl
    assert with_pdl.supports_pdl is expected_pdl
    assert with_pdl.use_pdl is expected_pdl
    assert replace(with_pdl, use_pdl=False) == without_pdl
    assert any("without PDL" in message for message in messages) is not expected_pdl


def test_attention_ts_decode_entry_acquire_follows_query_offset_reads() -> None:
    """A PDL decode CTA acquires at entry only before its tile predicate loads
    query offsets or Q-tile-pruning KV lengths; a split launch that skips that
    acquire prunes its runtime split prefix after the later one."""

    offsets = make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4)
    uniform = UniformQueryOffsets(4)
    packed = FmhaDecodeConfig(use_variable_seqlens_q=True)
    assert q_seq_bounds_reads_memory(packed, offsets)
    assert not q_seq_bounds_reads_memory(packed, uniform)
    assert not q_seq_bounds_reads_memory(FmhaDecodeConfig(), offsets)

    pdl = FmhaDecodeConfig(use_variable_seqlens_q=True, use_pdl=True)
    assert decode_acquires_at_entry(pdl, offsets, False)
    assert decode_acquires_at_entry(pdl, uniform, True)
    # Uniform query offsets and no KV-length tile pruning (static lengths, or
    # the QToken route): nothing to read before resource setup, so the acquire
    # waits until after it.
    assert not decode_acquires_at_entry(pdl, uniform, False)
    assert not decode_acquires_at_entry(packed, offsets, True)

    split = FmhaDecodeConfig(use_pdl=True, use_split_kv=True)
    packed_split = FmhaDecodeConfig(
        use_variable_seqlens_q=True, use_pdl=True, use_split_kv=True
    )
    # Runtime KV lengths without an entry acquire: prune after the acquire.
    assert decode_defers_split_pruning(split, uniform, False, True)
    # An entry acquire (pruning KV lengths or packed offsets) already covers it.
    assert not decode_defers_split_pruning(split, uniform, True, True)
    assert not decode_defers_split_pruning(packed_split, offsets, False, True)
    # Static KV lengths, no split, or no PDL: nothing to defer.
    assert not decode_defers_split_pruning(split, uniform, False, False)
    assert not decode_defers_split_pruning(pdl, uniform, False, True)
    assert not decode_defers_split_pruning(
        FmhaDecodeConfig(use_split_kv=True), uniform, False, True
    )


def test_attention_ts_decode_bound_wrapper_trace_uses_plan_state():
    """Trace packed-Q shape and planned output dtype from the live wrapper."""
    from flashinfer.fi_trace import fi_trace

    wrapper = BatchDecodePagedTSWrapper()
    q = torch.empty((5, 32, 128), dtype=_FP8)
    k_cache = torch.empty((8, 4, 32, 128), dtype=_FP8)
    v_cache = torch.empty_like(k_cache)
    kwargs = {
        "q": q,
        "paged_kv_cache": (k_cache, v_cache),
        "seq_lens_kv": torch.tensor((32, 64), dtype=torch.int32),
        "block_tables": torch.tensor(((0, -1), (1, 2)), dtype=torch.int32),
        "qo_indptr": torch.tensor((0, 2, 5), dtype=torch.int32),
    }

    with pytest.raises(
        ValueError,
        match=r"requires the live wrapper's plan state.*flashinfer\.fi_trace",
    ):
        wrapper.run.fi_trace(**kwargs)
    with pytest.raises(RuntimeError, match=r"plan\(\) must be called before run\(\)"):
        fi_trace(wrapper.run, **kwargs)

    # A successful plan publishes one frozen state. A minimal stand-in keeps
    # this trace dispatcher contract test CPU-only.
    wrapper.plan_state = type(
        "_TraceDecodePlanState",
        (),
        {
            "page_size": 32,
            "storage_page_size": 32,
            "packed_query": True,
            "seq_len_q": 3,
            "out_dtype": torch.float16,
            "mask_type": "causal",
            "window_left": -1,
            "max_kv_len": 64,
            "kv_prefix_mode": "dynamic",
            "kv_lengths_mode": "dynamic",
            "planned_seq_lens_kv_host": None,
            "planned_seq_lens_kv_device": None,
        },
    )()
    for required_name in (
        "seq_lens_kv",
        "block_tables",
        "qo_indptr",
    ):
        incomplete_kwargs = dict(kwargs)
        incomplete_kwargs.pop(required_name)
        with pytest.raises(ValueError, match=required_name):
            fi_trace(wrapper.run, **incomplete_kwargs)

    defn = fi_trace(wrapper.run, **kwargs)
    assert defn["name"].startswith("prims_ts_decode_wrapper_tuple_fp16_output_packed_q")
    assert defn["inputs"]["q"]["shape"] == [
        "total_q",
        "num_qo_heads",
        "head_dim",
    ]
    assert defn["outputs"]["output"] == {
        "shape": ["total_q", "num_qo_heads", "head_dim"],
        "dtype": "float16",
        "param": "out",
    }
    assert defn["axes"]["max_q_len"]["value"] == 3
    assert defn["axes"]["max_kv_len"]["value"] == 64
    assert "mask:causal" in defn["tags"]


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def _decode_resources_by_name(resource_dependency_graph):
    resources_by_id = {}
    for resource, dependencies in resource_dependency_graph.items():
        resources_by_id[id(resource)] = resource
        for dependency in dependencies:
            resources_by_id[id(dependency)] = dependency
    return {resource.name: resource for resource in resources_by_id.values()}


def _make_contiguous_keeps_config(*, dtype, tile_size_q: int, headdim: int = 128):
    return make_decode_config(
        headdim=headdim,
        args={
            "use_keeps_mma_ab": True,
            "tile_size_q": tile_size_q,
            "groups_tokens_heads_q": False,
        },
        seq_len_q=1,
        seq_len_kv=4096,
        batch_size=8,
        num_heads_q=4 * tile_size_q,
        num_heads_kv=4,
        q_dtype=dtype,
        k_dtype=dtype,
        v_dtype=dtype,
        o_dtype=Float16 if dtype == Float8E4M3FN else dtype,
        qkv_layout="contiguousKv",
        split_kv_mode="disabled",
        splits_kv=1,
        mask_type="dense",
        auto_tuner=False,
    )


def _make_contiguous_kv256_config(
    *,
    dtype=BFloat16,
    persistent: bool | None = None,
    config_args: dict[str, object] | None = None,
    split_kv_mode: str = "disabled",
    splits_kv: int = 1,
):
    """Build the qualified Q64/KV256 profile for schedule-level tests."""

    args = {
        "use_keeps_mma_ab": True,
        "tile_size_q": 64,
        "tile_size_kv": 256,
        "groups_tokens_heads_q": True,
    }
    if persistent is not None:
        args["use_persistent_scheduler"] = persistent
    if config_args is not None:
        args.update(config_args)
    return make_decode_config(
        headdim=128,
        args=args,
        seq_len_q=64,
        seq_len_kv=4096,
        batch_size=1,
        num_heads_q=32,
        num_heads_kv=32,
        q_dtype=dtype,
        k_dtype=dtype,
        v_dtype=dtype,
        o_dtype=dtype,
        qkv_layout="contiguousKv",
        split_kv_mode=split_kv_mode,
        splits_kv=splits_kv,
        mask_type="dense",
        auto_tuner=False,
    )


def _make_paged_window_crossing_config(*, page_size: int):
    """Build two visible K tiles whose page IDs cross the 32-ID window."""

    pages_per_tile = 128 // page_size
    page_window_tiles = 32 // pages_per_tile
    return make_decode_config(
        headdim=128,
        args={
            "fixed_seqlen": True,
            "use_keeps_mma_ab": True,
            "tile_size_q": 64,
            "groups_tokens_heads_q": False,
        },
        seq_len_q=1,
        seq_len_kv=(page_window_tiles + 1) * 128,
        batch_size=1,
        num_heads_q=64,
        num_heads_kv=1,
        q_dtype=BFloat16,
        k_dtype=BFloat16,
        v_dtype=BFloat16,
        o_dtype=BFloat16,
        qkv_layout="pagedKv",
        num_tokens_per_page=page_size,
        split_kv_mode="disabled",
        splits_kv=1,
        sliding_window_causal=True,
        attention_window_size=256,
        mask_type="causal",
        auto_tuner=False,
    )


def _build_decode_resources(cfg):
    cfg.total_kv_tiles = 32
    native_paged_kwargs = {}
    if cfg.uses_scattered_page_route:
        native_paged_kwargs = {
            "use_native_paged_kv": True,
            "tma_desc_k": object(),
            "tma_desc_v": object(),
            "page_idx_kv": object(),
            "page_table_stride": 513,
            "page_table_capacity": 513,
        }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        (
            _tasks,
            resource_dependency_graph,
            _dma_consumer_release_labels,
            smem_allocator,
            tmem_allocator,
            _correction_resources,
        ) = build_decode_gen_schedule(
            cfg,
            total_kv_tiles=cfg.total_kv_tiles,
            # Resource construction stores but does not dereference this marker.
            tma_desc_q=object(),
            **native_paged_kwargs,
        )
    return (
        _decode_resources_by_name(resource_dependency_graph),
        smem_allocator,
        tmem_allocator,
    )


def _assert_decode_smem_within_capacity(cfg, smem_allocator) -> None:
    unified_smem_bytes = (
        _align_up(smem_allocator.total_smem_bytes, 8)
        + smem_allocator.barrier_smem_bytes
    )
    launch_smem_bytes = _align_up(unified_smem_bytes, cfg.stensor_align)
    assert launch_smem_bytes <= cutlass_utils.get_smem_capacity_in_bytes("sm_100")


@pytest.mark.parametrize("page_size", (4, 16, 32, 64, 128))
def test_attention_ts_decode_page_offsets_cross_window_schedule_is_safe(
    page_size: int,
) -> None:
    """Exhaustively check the schedule when page loading crosses ID 32."""

    cfg = _make_paged_window_crossing_config(page_size=page_size)
    pages_per_tile = cfg.tile_size_kv // page_size
    page_window_tiles = 32 // pages_per_tile
    seq_len_kv = (page_window_tiles + 1) * cfg.tile_size_kv
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        build_decode_task_manager(
            cfg,
            seq_len_kv=seq_len_kv,
            batch_size=1,
            num_heads_kv=1,
            verbose=False,
            skip_validation=False,
            exhaustive_deadlock_race_check=True,
        )

    assert cfg.static_num_skipped_kv_tiles == page_window_tiles - 1
    assert cfg.total_kv_tiles == 2
    assert cfg.static_num_skipped_kv_tiles * pages_per_tile == 32 - pages_per_tile
    assert (cfg.static_num_skipped_kv_tiles + 1) * pages_per_tile == 32


@pytest.mark.parametrize(
    ("tp_size", "num_qo_heads", "num_kv_heads"),
    _Q_TOKEN_KV_BLOCK_SPARSE_TP_HEAD_GEOMETRIES,
    ids=("tp1", "tp2", "tp4", "tp6", "tp8", "tp12", "tp24"),
)
@_REQUIRES_PAGE4_PRIMTS_GPU
def test_attention_ts_decode_page4_q_token_kv_block_sparse_causal_all_tp_geometries(
    tp_size: int,
    num_qo_heads: int,
    num_kv_heads: int,
) -> None:
    """Cover every valid QToken-KvBlock-Sparse-Attention TP shape and every compacted tail length."""

    assert num_qo_heads == 24 // tp_size
    assert num_kv_heads == max(1, 2 // tp_size)
    case = _make_decode_case(
        kv_lens=(1, 3, 4, 2047, 2048, 2049, 2050, 2051),
        num_qo_heads=num_qo_heads,
        num_kv_heads=num_kv_heads,
        head_dim=256,
        seq_len_q=1,
        page_size=4,
        qkv_dtype=torch.bfloat16,
        out_dtype=torch.bfloat16,
        cache_form="tuple",
        mask_type="causal",
        device="cuda",
        seed=41000 + num_qo_heads + num_kv_heads,
    )

    _exercise_auto_case(case)


@_REQUIRES_PAGE4_PRIMTS_GPU
def test_attention_ts_decode_prepared_dynamic_block_table_eager_and_graph() -> None:
    """Prepared launches support padded page rows and dynamic Q storage."""

    storage_page_size = 16
    case = _make_decode_case(
        kv_lens=(2048,) * 8,
        num_qo_heads=12,
        num_kv_heads=1,
        head_dim=256,
        seq_len_q=1,
        page_size=4,
        qkv_dtype=torch.bfloat16,
        out_dtype=torch.bfloat16,
        cache_form="tuple",
        mask_type="causal",
        device="cuda",
        seed=41505,
    )
    packed_cache = _pack_page4_cache_into_storage_pages(
        case.k_cache,
        case.v_cache,
        storage_page_size=storage_page_size,
    )
    seq_lens_kv = _seq_lens_from_csr(
        case.paged_kv_indptr,
        case.paged_kv_last_page_len,
        4,
    )
    workspace_size = get_prims_ts_batch_decode_workspace_size(
        case.q.shape[0],
        case.q.shape[1],
        packed_cache[0].shape[1],
        case.q.shape[2],
        4,
        2051,
        q_dtype=case.q.dtype,
        k_dtype=packed_cache[0].dtype,
        v_dtype=packed_cache[1].dtype,
        out_dtype=case.out_dtype,
        mask_type="causal",
        storage_page_size=storage_page_size,
        device="cuda",
    )
    workspace = torch.full((workspace_size,), 0x55, dtype=torch.int8, device="cuda")
    representative_out = torch.empty_like(case.q, dtype=case.out_dtype)
    block_table = _dense_block_table_from_csr(
        case.paged_kv_indptr,
        case.paged_kv_indices,
        min_num_pages=(2051 + 3) // 4,
    )
    padded_table = torch.full(
        (block_table.shape[0], block_table.shape[1] + 17),
        -1,
        dtype=torch.int32,
        device=block_table.device,
    )
    padded_table[:, : block_table.shape[1]].copy_(block_table)
    block_table = padded_table[:, : block_table.shape[1]]
    plan = prepare_prims_ts_batch_decode_with_kv_cache(
        case.q,
        packed_cache,
        workspace,
        block_table,
        seq_lens_kv,
        2051,
        out=representative_out,
        out_dtype=case.out_dtype,
        mask_type="causal",
        page_size=4,
    )
    # This BS8/Hkv1 geometry resolves to fused split-KV on GB300. Starting
    # from nonzero workspace bytes proves preparation owns the sole explicit
    # counter initialization.
    assert plan.workspace.split_kv_counter.numel() > 1
    assert not torch.count_nonzero(plan.workspace.split_kv_counter).item()

    dynamic_q = case.q.clone()
    eager_out = torch.empty_like(representative_out)
    assert (
        plan.run(
            dynamic_q,
            packed_cache,
            out=eager_out,
            softmax_scale=case.softmax_scale,
            output_scale=case.output_scale,
        )
        is eager_out
    )
    _assert_case_correct(eager_out, case)
    assert not torch.count_nonzero(plan.workspace.split_kv_counter).item()

    graph_out = torch.empty_like(representative_out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = plan.run(
            dynamic_q,
            packed_cache,
            out=graph_out,
            softmax_scale=case.softmax_scale,
            output_scale=case.output_scale,
        )
    assert captured is graph_out
    graph.replay()
    torch.cuda.synchronize()
    _assert_case_correct(graph_out, case)
    assert not torch.count_nonzero(plan.workspace.split_kv_counter).item()

    with pytest.raises(ValueError, match="query must preserve"):
        plan.run(
            dynamic_q[:4],
            packed_cache,
            out=graph_out,
            softmax_scale=case.softmax_scale,
            output_scale=case.output_scale,
        )


@pytest.mark.parametrize(
    "physical_layout",
    ("compact", "kv-packed-hnd", "kv-packed-nhd"),
    ids=("compact", "packed-hnd", "packed-nhd"),
)
@pytest.mark.parametrize(
    ("tp_size", "num_qo_heads", "num_kv_heads"),
    _Q_TOKEN_KV_BLOCK_SPARSE_TP_HEAD_GEOMETRIES,
    ids=("tp1", "tp2", "tp4", "tp6", "tp8", "tp12", "tp24"),
)
@_REQUIRES_PAGE4_PRIMTS_GPU
def test_attention_ts_decode_page4_encoded_subpages_all_tp_geometries(
    tp_size: int,
    num_qo_heads: int,
    num_kv_heads: int,
    physical_layout: str,
) -> None:
    """Decode page-4 locators across cache layouts for every valid TP."""

    assert num_qo_heads == 24 // tp_size
    assert num_kv_heads == max(1, 2 // tp_size)
    storage_page_size = 16
    kv_lens = (1, 3, 4, 2047, 2048, 2049, 2050, 2051)
    case = _make_decode_case(
        kv_lens=kv_lens,
        num_qo_heads=num_qo_heads,
        num_kv_heads=num_kv_heads,
        head_dim=256,
        seq_len_q=1,
        page_size=4,
        qkv_dtype=torch.bfloat16,
        out_dtype=torch.bfloat16,
        cache_form="tuple",
        mask_type="causal",
        device="cuda",
        seed=42000 + num_qo_heads + num_kv_heads,
    )
    packed_cache = _pack_page4_cache_into_storage_pages(
        case.k_cache,
        case.v_cache,
        storage_page_size=storage_page_size,
        physical_layout=physical_layout,
    )
    seq_lens_kv = _seq_lens_from_csr(
        case.paged_kv_indptr,
        case.paged_kv_last_page_len,
        4,
    )
    workspace_size = get_prims_ts_batch_decode_workspace_size(
        len(kv_lens),
        num_qo_heads,
        num_kv_heads,
        256,
        4,
        2051,
        q_dtype=torch.bfloat16,
        k_dtype=torch.bfloat16,
        v_dtype=torch.bfloat16,
        out_dtype=torch.bfloat16,
        mask_type="causal",
        storage_page_size=storage_page_size,
        device="cuda",
    )
    workspace = torch.zeros(workspace_size, dtype=torch.int8, device="cuda")
    output = torch.empty_like(case.q)
    block_table = _dense_block_table_from_csr(
        case.paged_kv_indptr,
        case.paged_kv_indices,
        min_num_pages=(2051 + 3) // 4,
    )
    result = batch_decode_with_paged_kv_cache(
        case.q,
        packed_cache,
        block_table,
        seq_lens_kv,
        workspace_buffer=workspace,
        max_kv_len=2051,
        softmax_scale=case.softmax_scale,
        output_scale=case.output_scale,
        out=output,
        out_dtype=torch.bfloat16,
        mask_type="causal",
        page_size=4,
    )

    assert result is output
    _assert_case_correct(output, case)
    one_shot = batch_decode_with_paged_kv_cache(
        case.q,
        packed_cache,
        block_table,
        seq_lens_kv,
        mask_type="causal",
        softmax_scale=case.softmax_scale,
        output_scale=case.output_scale,
        page_size=4,
    )
    _assert_case_correct(one_shot, case)


@_REQUIRES_PAGE4_PRIMTS_GPU
def test_q_token_membership_keep_word16():
    """Packed extraction preserves all query bits and the sixteen page positions."""
    import cutlass.cute as cute
    from cutlass import Int32, Uint32
    from cutlass.cute.runtime import from_dlpack
    from flashinfer.attention.prims_ts.variants.decode.kernel.resources.smem_resources import (
        q_token_membership_keep_word16,
    )

    rows, queries, expected = [], [], []
    # Every four-page pattern at every query bit, with both clear and set
    # non-query bits. Distinct nibbles check ordering of the four packed words.
    for other_bits in (0, 255):
        for query in range(8):
            for pattern in range(16):
                keep = sum(
                    ((pattern + 3 * word) % 16) << (4 * word) for word in range(4)
                )
                page_bytes = [
                    (other_bits & ~(1 << query)) | (((keep >> page) & 1) << query)
                    for page in range(16)
                ]
                rows.append(page_bytes)
                queries.append(query)
                expected.append(keep)
    for query in (8, 15, 31, 32, 63):
        rows.append([255] * 16)
        queries.append(query)
        expected.append(0)
    words = torch.tensor(rows, dtype=torch.uint8, device="cuda").view(torch.int32)
    query_indices = torch.tensor(queries, dtype=torch.int32, device="cuda")
    output = torch.empty(len(rows), dtype=torch.int32, device="cuda")

    @cute.kernel
    def extract(words: cute.Tensor, queries: cute.Tensor, output: cute.Tensor):
        i = cute.arch.thread_idx()[0] + cute.arch.block_idx()[0] * 128
        if i < output.shape[0]:
            output[i] = Int32(
                q_token_membership_keep_word16(
                    Uint32(words[i, 0]),
                    Uint32(words[i, 1]),
                    Uint32(words[i, 2]),
                    Uint32(words[i, 3]),
                    queries[i],
                )
            )

    @cute.jit
    def launch(words: cute.Tensor, queries: cute.Tensor, output: cute.Tensor):
        extract(words, queries, output).launch(grid=(3, 1, 1), block=(128, 1, 1))

    launch(from_dlpack(words), from_dlpack(query_indices), from_dlpack(output))
    torch.testing.assert_close(
        output, torch.tensor(expected, dtype=torch.int32, device="cuda"), atol=0, rtol=0
    )


@_REQUIRES_PAGE4_PRIMTS_GPU
@pytest.mark.parametrize(
    ("group_size", "splits"), ((2, 2), (4, 2), (5, 2), (4, 5), (5, 9), (5, 16))
)
def test_attention_ts_decode_grouped_keeps_split_reduction(
    monkeypatch,
    group_size: int,
    splits: int,
) -> None:
    """Merge grouped BF16 rows with the standard split-KV reducer."""

    from flashinfer.attention.prims_ts.variants.decode.kernel import (
        config as fmha_decode_config,
    )

    kv_tokens = max(2528, splits * 256 + 32)
    storage_page_size = 16
    issuers = 8
    cfg = decode_selection.make_decode_config(
        headdim=256,
        args={
            "use_keeps_mma_ab": True,
            "use_q_token_kv_block_sparse_route": True,
            "groups_tokens_heads_q": True,
            "tile_size_q": 64,
            "tile_size_kv": 128,
            "head_dim_per_stage_kv": 128,
            "num_insts_kv": 1,
            "o_stages": 1,
            "use_persistent_scheduler": False,
            "correction_num_warps": 4,
            "mma_warp_idx": 12,
            "page_offsets_warp_idx": 13,
            "load_warp_idx": 16,
            "load_num_warps": issuers,
        },
        seq_len_q=group_size,
        seq_len_kv=kv_tokens,
        batch_size=1,
        num_heads_q=12,
        num_heads_kv=1,
        q_dtype=BFloat16,
        k_dtype=BFloat16,
        v_dtype=BFloat16,
        o_dtype=BFloat16,
        qkv_layout="pagedKv",
        num_tokens_per_page=4,
        storage_tokens_per_page=storage_page_size,
        split_kv_mode="gmem_reduction_with_separate_kernel",
        splits_kv=splits,
        max_splits_kv=splits,
        mask_type="causal",
        auto_tuner=False,
    )
    assert cfg.splits_kv == splits
    assert cfg.use_separate_reduction_kernel
    spec = decode_launch.decode_launch_spec_from_config(
        cfg,
        batch_size=1,
        num_qo_heads=12,
        num_kv_heads=1,
        head_dim=256,
        seq_len_q=group_size,
        max_active_clusters=(
            fmha_decode_config.get_max_active_clusters_for_cluster_size(1)
        ),
    )
    _patch_decode(
        monkeypatch,
        "resolve_decode_launch_spec",
        lambda *_args, **_kwargs: spec,
    )
    decode_launch.get_compiled_decode.cache_clear()

    case = _make_decode_case(
        kv_lens=(kv_tokens,),
        num_qo_heads=12,
        num_kv_heads=1,
        head_dim=256,
        seq_len_q=group_size,
        page_size=4,
        qkv_dtype=torch.bfloat16,
        out_dtype=torch.bfloat16,
        cache_form="tuple",
        mask_type="causal",
        device="cuda",
        seed=42528,
    )
    packed_cache = _pack_page4_cache_into_storage_pages(
        case.k_cache,
        case.v_cache,
        storage_page_size=storage_page_size,
    )
    page_memberships = torch.full_like(
        case.paged_kv_indices,
        (1 << group_size) - 1,
    )
    seq_lens_kv = torch.full((1,), kv_tokens, dtype=torch.int32, device="cuda")
    workspace_size = get_prims_ts_batch_decode_workspace_size(
        1,
        12,
        1,
        256,
        4,
        kv_tokens,
        seq_len_q=group_size,
        q_dtype=torch.bfloat16,
        k_dtype=torch.bfloat16,
        v_dtype=torch.bfloat16,
        out_dtype=torch.bfloat16,
        mask_type="causal",
        storage_page_size=storage_page_size,
        device="cuda",
    )
    output = torch.empty_like(case.q)
    block_table = _dense_block_table_from_csr(
        case.paged_kv_indptr,
        case.paged_kv_indices,
    )
    q_token_kv_block_sparse_page_memberships = (
        _packed_q_token_kv_block_sparse_page_memberships_from_csr(
            case.paged_kv_indptr,
            page_memberships,
        )
    )
    workspace = torch.zeros(workspace_size, dtype=torch.uint8, device="cuda")
    try:
        plan, prepared_output = decode_plan.prepare_batch_decode_plan(
            case.q,
            packed_cache,
            workspace,
            block_table,
            seq_lens_kv,
            kv_tokens,
            seq_len_q=group_size,
            qo_indptr=None,
            max_q_len=None,
            out=output,
            out_dtype=torch.bfloat16,
            mask_type="causal",
            window_left=-1,
            kv_layout="HND",
            page_size=4,
            q_token_kv_block_sparse_page_memberships=q_token_kv_block_sparse_page_memberships,
            use_q_token_kv_block_sparse_route=True,
        )
        result = plan.run(
            case.q,
            packed_cache,
            out=prepared_output,
            softmax_scale=case.softmax_scale,
            output_scale=case.output_scale,
        )
        torch.cuda.synchronize()
    finally:
        decode_launch.get_compiled_decode.cache_clear()

    assert result is output
    _assert_case_correct(output, case)


@_REQUIRES_PAGE4_PRIMTS_GPU
@pytest.mark.parametrize("kv_tokens", (240, 256, 2528))
@pytest.mark.parametrize("batch_size", (1, 4))
def test_attention_ts_decode_q4_keeps_kv128_d256_page_membership(
    monkeypatch,
    kv_tokens: int,
    batch_size: int,
) -> None:
    """Apply each packed page-membership bit to the corresponding Q token."""

    from flashinfer.attention.prims_ts.variants.decode.kernel import (
        config as fmha_decode_config,
    )

    storage_page_size = 16
    kv_lens = tuple(kv_tokens - 32 * batch_idx for batch_idx in range(batch_size))
    config_args = {
        "use_keeps_mma_ab": True,
        "use_q_token_kv_block_sparse_route": True,
        "groups_tokens_heads_q": True,
        "tile_size_q": 64,
        "tile_size_kv": 128,
        "use_persistent_scheduler": False,
        "head_dim_per_stage_kv": 128,
        "num_insts_kv": 1,
        "o_stages": 1,
        "correction_num_warps": 4,
        "mma_warp_idx": 12,
        "page_offsets_warp_idx": 13,
        "load_warp_idx": 16,
        "load_num_warps": 8,
    }
    cfg = decode_selection.make_decode_config(
        headdim=256,
        args=config_args,
        seq_len_q=4,
        seq_len_kv=kv_tokens,
        batch_size=batch_size,
        num_heads_q=12,
        num_heads_kv=1,
        q_dtype=BFloat16,
        k_dtype=BFloat16,
        v_dtype=BFloat16,
        o_dtype=BFloat16,
        qkv_layout="pagedKv",
        num_tokens_per_page=4,
        storage_tokens_per_page=storage_page_size,
        split_kv_mode="disabled",
        mask_type="causal",
        auto_tuner=False,
    )
    spec = decode_launch.decode_launch_spec_from_config(
        cfg,
        batch_size=batch_size,
        num_qo_heads=12,
        num_kv_heads=1,
        head_dim=256,
        seq_len_q=4,
        max_active_clusters=(
            fmha_decode_config.get_max_active_clusters_for_cluster_size(1)
        ),
    )
    _patch_decode(
        monkeypatch,
        "resolve_decode_launch_spec",
        lambda *_args, **_kwargs: spec,
    )
    decode_launch.get_compiled_decode.cache_clear()

    case = _make_decode_case(
        kv_lens=kv_lens,
        num_qo_heads=12,
        num_kv_heads=1,
        head_dim=256,
        seq_len_q=4,
        page_size=4,
        qkv_dtype=torch.bfloat16,
        out_dtype=torch.bfloat16,
        cache_form="tuple",
        mask_type="causal",
        device="cuda",
        seed=42531,
    )
    if kv_tokens == 240:
        case.q.fill_(1)
        case.k_cache.zero_()
        case.v_cache.zero_()
        for token_rank in range(kv_tokens):
            page_rank, token_offset = divmod(token_rank, 4)
            page_id = int(case.paged_kv_indices[page_rank].item())
            case.v_cache[page_id, :, token_offset].fill_((token_rank + 1) / kv_tokens)
        target_token_rank = 128
        target_page_id = int(case.paged_kv_indices[target_token_rank // 4].item())
        case.k_cache[target_page_id, :, target_token_rank % 4].fill_(0.5)
    packed_cache = _pack_page4_cache_into_storage_pages(
        case.k_cache,
        case.v_cache,
        storage_page_size=storage_page_size,
        physical_layout="compact",
    )
    memberships = torch.empty_like(case.paged_kv_indices)
    for batch_idx in range(batch_size):
        page_begin = int(case.paged_kv_indptr[batch_idx].item())
        page_end = int(case.paged_kv_indptr[batch_idx + 1].item())
        page_ranks = torch.arange(
            page_end - page_begin, device="cuda", dtype=torch.int32
        )
        memberships[page_begin:page_end] = torch.bitwise_left_shift(
            torch.ones_like(page_ranks),
            page_ranks.remainder(4),
        )
        assigned_query = page_ranks.remainder(4)
        assigned_causal_end = kv_lens[batch_idx] - 4 + assigned_query + 1
        memberships[page_begin:page_end] *= page_ranks * 4 < assigned_causal_end
    if kv_tokens == 240:
        memberships.fill_(0xF)
    kernel_page_indices = case.paged_kv_indices
    kernel_page_memberships = memberships
    kernel_indptr = case.paged_kv_indptr
    if kv_tokens == 240 and batch_size == 1:
        # Model-facing grouped QToken-KvBlock-Sparse-Attention uses a fixed-capacity dense row. Make its
        # padding maximally hostile by pointing every unused slot at the
        # high-logit membership-full page; seq_lens, not row capacity, must
        # keep those entries inert.
        padding_pages = 4
        kernel_page_indices = torch.cat(
            (
                kernel_page_indices,
                kernel_page_indices[target_token_rank // 4].repeat(padding_pages),
            )
        )
        kernel_page_memberships = torch.cat(
            (
                kernel_page_memberships,
                kernel_page_memberships[target_token_rank // 4].repeat(padding_pages),
            )
        )
        kernel_indptr = torch.tensor(
            (0, kernel_page_indices.numel()),
            dtype=torch.int32,
            device="cuda",
        )
    seq_lens_kv = torch.tensor(kv_lens, dtype=torch.int32, device="cuda")
    workspace_size = get_prims_ts_batch_decode_workspace_size(
        batch_size,
        12,
        1,
        256,
        4,
        kv_tokens,
        seq_len_q=4,
        q_dtype=torch.bfloat16,
        k_dtype=torch.bfloat16,
        v_dtype=torch.bfloat16,
        out_dtype=torch.bfloat16,
        mask_type="causal",
        storage_page_size=storage_page_size,
        device="cuda",
    )
    output = torch.empty_like(case.q)
    block_table = _dense_block_table_from_csr(kernel_indptr, kernel_page_indices)
    q_token_kv_block_sparse_page_memberships = (
        _packed_q_token_kv_block_sparse_page_memberships_from_csr(
            kernel_indptr,
            kernel_page_memberships,
        )
    )
    workspace = torch.zeros(workspace_size, dtype=torch.uint8, device="cuda")
    try:
        plan, prepared_output = decode_plan.prepare_batch_decode_plan(
            case.q,
            packed_cache,
            workspace,
            block_table,
            seq_lens_kv,
            kv_tokens,
            seq_len_q=4,
            qo_indptr=None,
            max_q_len=None,
            out=output,
            out_dtype=torch.bfloat16,
            mask_type="causal",
            window_left=-1,
            kv_layout="HND",
            page_size=4,
            q_token_kv_block_sparse_page_memberships=q_token_kv_block_sparse_page_memberships,
            use_q_token_kv_block_sparse_route=True,
        )
        plan.run(
            case.q,
            packed_cache,
            out=prepared_output,
            softmax_scale=case.softmax_scale,
            output_scale=case.output_scale,
        )
        torch.cuda.synchronize()
    finally:
        decode_launch.get_compiled_decode.cache_clear()

    reference = torch.empty_like(output, dtype=torch.float32)
    for batch_idx in range(batch_size):
        page_begin = int(case.paged_kv_indptr[batch_idx].item())
        page_end = int(case.paged_kv_indptr[batch_idx + 1].item())
        page_ids = case.paged_kv_indices[page_begin:page_end].long()
        batch_kv_tokens = kv_lens[batch_idx]
        all_keys = (
            case.k_cache[page_ids]
            .permute(0, 2, 1, 3)
            .reshape(-1, 1, 256)[:batch_kv_tokens]
        )
        all_values = (
            case.v_cache[page_ids]
            .permute(0, 2, 1, 3)
            .reshape(-1, 1, 256)[:batch_kv_tokens]
        )
        batch_memberships = memberships[page_begin:page_end]
        token_ranks = torch.arange(batch_kv_tokens, device="cuda")
        for query_idx in range(4):
            member_tokens = (
                (batch_memberships & (1 << query_idx)) != 0
            ).repeat_interleave(4)[:batch_kv_tokens]
            member_tokens &= token_ranks < batch_kv_tokens - 4 + query_idx + 1
            keys = all_keys[member_tokens]
            values = all_values[member_tokens]
            keys = keys.repeat_interleave(12, dim=1)
            values = values.repeat_interleave(12, dim=1)
            scores = torch.einsum(
                "hd,khd->hk", case.q[batch_idx, query_idx].float(), keys.float()
            )
            probabilities = torch.softmax(scores * case.softmax_scale, dim=-1)
            reference[batch_idx, query_idx] = torch.einsum(
                "hk,khd->hd", probabilities, values.float()
            )
    torch.testing.assert_close(output.float(), reference, rtol=1e-2, atol=1e-2)


@_REQUIRES_PAGE4_PRIMTS_GPU
def test_attention_ts_decode_page4_inert_block_table_row_is_zero() -> None:
    """Reserve locator -1 plus length one for CUDA-graph padding rows."""

    num_qo_heads = 6
    num_kv_heads = 1
    head_dim = 256
    semantic_page_size = 4
    storage_page_size = 16
    q = torch.randn(
        2,
        num_qo_heads,
        head_dim,
        dtype=torch.bfloat16,
        device="cuda",
    )
    k_cache = torch.randn(
        1,
        num_kv_heads,
        storage_page_size,
        head_dim,
        dtype=torch.bfloat16,
        device="cuda",
    )
    v_cache = torch.randn_like(k_cache)
    paged_kv_indptr = torch.tensor([0, 1, 2], dtype=torch.int32, device="cuda")
    paged_kv_indices = torch.tensor([0, -1], dtype=torch.int32, device="cuda")
    seq_lens_kv = torch.ones(2, dtype=torch.int32, device="cuda")
    max_kv_len = 2051
    workspace_size = get_prims_ts_batch_decode_workspace_size(
        2,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        semantic_page_size,
        max_kv_len,
        q_dtype=q.dtype,
        k_dtype=k_cache.dtype,
        v_dtype=v_cache.dtype,
        out_dtype=q.dtype,
        mask_type="causal",
        storage_page_size=storage_page_size,
        device="cuda",
    )
    workspace = torch.zeros(workspace_size, dtype=torch.int8, device="cuda")
    output = torch.empty_like(q)
    block_table = _dense_block_table_from_csr(
        paged_kv_indptr,
        paged_kv_indices,
        min_num_pages=(max_kv_len + semantic_page_size - 1) // semantic_page_size,
    )

    batch_decode_with_paged_kv_cache(
        q,
        (k_cache, v_cache),
        block_table,
        seq_lens_kv,
        workspace_buffer=workspace,
        max_kv_len=max_kv_len,
        out=output,
        mask_type="causal",
        page_size=semantic_page_size,
        # The kernel's inert padding locator is outside the validated page-ID contract.
        validate=False,
    )

    expected_active = v_cache[0, :, 0].repeat_interleave(
        num_qo_heads // num_kv_heads,
        dim=0,
    )
    torch.testing.assert_close(output[0], expected_active, rtol=0, atol=0)
    torch.testing.assert_close(output[1], torch.zeros_like(output[1]), rtol=0, atol=0)


@pytest.mark.parametrize("dtype", (BFloat16,))
@pytest.mark.parametrize("headdim", (64, 128))
def test_attention_ts_decode_q128_tmem_p_aliases_consumed_s_region(
    dtype,
    headdim: int,
) -> None:
    """Q128 P overlays only its own consumed S region within capacity."""

    cfg = _make_contiguous_keeps_config(
        dtype=dtype,
        tile_size_q=128,
        headdim=headdim,
    )
    assert cfg.uses_two_inst_tmem_p
    resources, smem_allocator, tmem_allocator = _build_decode_resources(cfg)
    s0 = resources["tmemS0"].alloc
    s1 = resources["tmemS1"].alloc
    p0 = resources["smemP0"].tmem_alloc
    p1 = resources["smemP1"].tmem_alloc
    output = resources["tmemO"].alloc

    for name in ("tmemSoftmaxLocal0", "tmemSoftmaxLocal1"):
        stats = resources[name]
        if cfg.keeps_stats_via_smem:
            assert stats.alloc is None
        else:
            assert stats.alloc is not None
    if cfg.streams_tmem_p_fragments:
        # Streamed P fragments overlay S from its first column so every
        # 16-column P store lands on consumed scores; O leads the layout.
        assert cfg.keeps_stats_via_smem
        assert output.offset == 0
        assert s0.offset == output.offset + output.num_columns
        assert p0.offset == s0.offset
        assert p1.offset == s1.offset
    elif cfg.keeps_stats_via_smem:
        assert p0.offset == s0.offset + cfg.tmem_stats_cols
        assert p1.offset == s1.offset + cfg.tmem_stats_cols
        assert output.offset >= s1.offset + s1.num_columns
    else:
        stats0 = resources["tmemSoftmaxLocal0"].alloc
        stats1 = resources["tmemSoftmaxLocal1"].alloc
        assert p0.offset == s0.offset
        assert p1.offset == s1.offset
        assert stats0.offset == s1.offset + s1.num_columns
        assert stats1.offset == stats0.offset + stats0.num_columns
        assert output.offset == stats1.offset + stats1.num_columns

    expected_p_cols = cfg.tile_size_kv * cfg.q_dtype_bytes // 4
    assert p0.num_columns == p1.num_columns == expected_p_cols
    assert s0.offset <= p0.offset
    assert p0.offset + p0.num_columns <= s0.offset + s0.num_columns
    assert s1.offset <= p1.offset
    assert p1.offset + p1.num_columns <= s1.offset + s1.num_columns
    assert resources["smemP0"].alloc is None
    assert resources["smemP1"].alloc is None
    assert {"smemK0", "smemK1", "smemV0", "smemV1"} <= resources.keys()
    assert tmem_allocator.total_tmem_columns == cfg.tmem_total_cols <= 512
    _assert_decode_smem_within_capacity(cfg, smem_allocator)


def test_attention_ts_decode_kv256_uses_fragment_ready_p_policy() -> None:
    """KV256 publishes four TMEM P fragments without a full/empty FIFO."""

    cfg = _make_contiguous_kv256_config()
    resources, smem_allocator, _tmem_allocator = _build_decode_resources(cfg)

    assert cfg.keeps_stats_via_smem
    assert resources["tmemSoftmaxLocal0"].alloc is None
    assert resources["tmemSoftmaxLocal1"].alloc is None
    assert resources["tmemO"].alloc.offset == 0
    assert resources["smemP0"].tmem_alloc.offset == resources["tmemS0"].alloc.offset
    assert resources["smemP1"].tmem_alloc.offset == resources["tmemS1"].alloc.offset

    # One score generation advances both P-ready parity and the matching
    # two-stage O completion credit exactly once per instance. These structural
    # invariants keep the hand-managed fragment protocol aligned across
    # persistent work-tile boundaries.
    assert cfg.num_insts_kv == cfg.o_stages == 2
    assert resources["tmemS0"].pipeline_config.num_stages == 1
    assert resources["tmemS1"].pipeline_config.num_stages == 1
    assert resources["tmemO"].pipeline_config.num_stages == cfg.o_stages
    for name in ("smemP0", "smemP1"):
        p = resources[name]
        assert p.pipeline_config is None
        assert p.tmem_o_ref is resources["tmemO"]
        assert isinstance(p.fragment_ready_alloc, SmemAllocation)
        assert p.fragment_ready_alloc.size_bytes == (
            cfg.num_softmax_score_fragments * 8
        )
    _assert_decode_smem_within_capacity(cfg, smem_allocator)


@pytest.mark.parametrize("persistent", (False, True))
def test_attention_ts_decode_streamed_p_fragments_follow_kv_tile(
    persistent: bool,
) -> None:
    """KV256 and BF16/FP8 Q128 stream score fragments; FP8 D64 Q128 does not.

    Streamed profiles share one rolled fragment loop whose geometry follows
    the fragment register count, so the profile property and the fragment
    count are pinned together. They also run their two softmax groups
    unordered. KV256 tiles and block-sparse routes stream, as do BF16
    Q128/KV128 tiles; dense 8-bit Q128/KV128 tiles, Sage included, stage a
    complete P row in SMEM instead (``stages_q128_p_in_smem``).
    """

    kv256 = _make_contiguous_kv256_config(persistent=persistent)
    assert kv256.streams_tmem_p_fragments
    assert kv256.softmax_score_fragment_regs == 32
    assert kv256.num_softmax_score_fragments == 4
    assert kv256.kv_block_size % kv256.softmax_score_fragment_regs == 0
    assert not kv256.uses_ordered_softmax_barrier

    q128 = _make_contiguous_keeps_config(dtype=BFloat16, tile_size_q=128)
    assert q128.tile_size_kv == 128 and q128.uses_two_inst_tmem_p
    assert q128.streams_tmem_p_fragments
    assert q128.num_softmax_score_fragments == 4
    assert not q128.uses_ordered_softmax_barrier

    for headdim in (64, 128):
        q128_fp8 = _make_contiguous_keeps_config(
            dtype=Float8E4M3FN, tile_size_q=128, headdim=headdim
        )
        assert q128_fp8.stages_q128_p_in_smem
        assert not q128_fp8.uses_tmem_p and not q128_fp8.streams_tmem_p_fragments
        assert q128_fp8.num_softmax_score_fragments == 1


def test_attention_ts_decode_arch_config_args_follow_softmax_hardware() -> None:
    """SM103 keeps exponentials on MUFU and takes score maxima from LDTM.STAT.

    SM103 doubles the MUFU ex2 rate, so FMA polynomials only add
    instructions there, and its TMEM loads can return the fragment maximum.
    Configs built without a device keep the SM100 values.
    """

    arch_args = fmha_decode_config.arch_config_args
    assert arch_args((10, 0)) == {"ex2_emulated_pairs": 6, "uses_ldtm_stat": False}
    assert arch_args((10, 3)) == {
        "ex2_emulated_pairs": 0,
        "uses_ldtm_stat": tcgen05_compat.dsl_supports_ldtm_stat(),
    }
    cfg = _make_contiguous_kv256_config(persistent=False)
    assert cfg.ex2_emulated_pairs == 6 and not cfg.uses_ldtm_stat
    assert cfg.fragment_ex2_emulated_pairs == 4
    q128 = _make_contiguous_keeps_config(dtype=BFloat16, tile_size_q=128)
    assert q128.fragment_ex2_emulated_pairs == 6


def test_attention_ts_decode_kv256_static_skips_unmodeled_fragment_alias_check() -> (
    None
):
    """Keep structural validation enabled when TS cannot model P barriers."""

    cfg = _make_contiguous_kv256_config(persistent=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        task_manager = build_decode_task_manager(
            cfg,
            seq_len_kv=2 * cfg.tile_size_kv,
            batch_size=1,
            num_heads_kv=32,
            verbose=False,
            skip_validation=False,
            exhaustive_deadlock_race_check=True,
        )

    assert task_manager._exhaustive_deadlock_race_check is False


@pytest.mark.parametrize(
    ("field_name", "invalid_value", "error_type", "message"),
    (
        pytest.param(
            "mma_tile_n_bmm1",
            128,
            ValueError,
            "mma_tile_n_bmm1",
            id="mma-geometry",
        ),
        pytest.param(
            "kv_stages",
            4,
            ValueError,
            "KV256 shared-memory pipeline",
            id="pipeline-capacity",
        ),
        pytest.param(
            "load_warp_idx",
            14,
            ValueError,
            "load_warp_idx",
            id="static-load-role",
        ),
        pytest.param(
            "kv_stages",
            2.5,
            TypeError,
            "kv_stages must be a Python integer",
            id="fractional-kv-stages",
        ),
        pytest.param(
            "q_stages",
            True,
            TypeError,
            "q_stages must be a Python integer",
            id="boolean-q-stages",
        ),
        pytest.param(
            "load_warp_idx",
            13.0,
            TypeError,
            "load_warp_idx must be a Python integer",
            id="fractional-load-role",
        ),
    ),
)
def test_attention_ts_decode_kv256_rejects_incompatible_profile_overrides(
    field_name: str,
    invalid_value: object,
    error_type: type[Exception],
    message: str,
) -> None:
    """Reject unsupported KV256 geometry, capacity, types, and roles."""

    with pytest.raises(error_type, match=message):
        _make_contiguous_kv256_config(
            config_args={field_name: invalid_value},
        )


@pytest.mark.parametrize(
    ("persistent", "use_attention_sinks", "expected_error"),
    (
        pytest.param(False, False, None, id="static"),
        pytest.param(True, False, None, id="persistent-direct"),
        pytest.param(True, True, None, id="persistent-sinks"),
    ),
)
def test_attention_ts_decode_kv256_explicit_pipeline_depth_contract(
    persistent: bool,
    use_attention_sinks: bool,
    expected_error: str | None,
) -> None:
    """Two K/V stages are legal for every KV256 scheduler.

    The tail exchange owns its own SMEM, so no scheduler needs a spare ring
    stage for it; the pipeline depth is a pure throughput tunable.
    """

    config_args = {
        "kv_stages": 2,
        "use_attention_sinks": use_attention_sinks,
    }
    if expected_error is not None:
        with pytest.raises(ValueError, match=expected_error):
            _make_contiguous_kv256_config(
                persistent=persistent,
                config_args=config_args,
            )
        return

    cfg = _make_contiguous_kv256_config(
        persistent=persistent,
        config_args=config_args,
    )
    assert cfg.kv_stages == 2
    assert cfg.use_persistent_scheduler is persistent
    assert cfg.use_attention_sinks is use_attention_sinks

    if not persistent:
        resources, smem_allocator, _tmem_allocator = _build_decode_resources(cfg)
        assert resources["smemKv"].pipeline_config.num_stages == 2
        _assert_decode_smem_within_capacity(cfg, smem_allocator)


@pytest.mark.parametrize("persistent", (False, True))
def test_attention_ts_decode_kv256_uses_dedicated_fragment_exchange(
    persistent: bool,
) -> None:
    """Direct KV256 correction owns a compact exchange outside the K/V ring."""

    from flashinfer.attention.prims_ts.variants.decode.kernel.resources.tmem_corr import (
        TmemCorrResource,
    )

    cfg = _make_contiguous_kv256_config(persistent=persistent)
    tmem_corr1 = TmemCorrResource(
        cfg=cfg,
        inst_id=1,
        pipeline_config=None,
        name="tmemCorr1",
    )
    exchange_alloc = tmem_corr1.get_smem_requirements()[-1]

    # The tail exchanges 128 float4 stats plus one padded D32 fragment per
    # logical output row, so the buffer no longer has to alias the K/V ring
    # and the load warp can stream the next tile while correction finishes.
    assert tmem_corr1.kv_tile_256_exchange_entries() * 4 == 11_264
    assert exchange_alloc.size_bytes == 11_264

    if not persistent:
        _resources, smem_allocator, _tmem_allocator = _build_decode_resources(cfg)
        _assert_decode_smem_within_capacity(cfg, smem_allocator)


@pytest.mark.parametrize(
    ("split_kv_mode", "uses_separate_reduction"),
    (
        pytest.param("gmem_reduction", False, id="fused"),
        pytest.param(
            "gmem_reduction_with_separate_kernel",
            True,
            id="separate",
        ),
    ),
)
def test_attention_ts_decode_kv256_split_uses_compact_exchange(
    split_kv_mode: str,
    uses_separate_reduction: bool,
) -> None:
    """Both KV256 split reducers exchange only 64 logical output rows."""

    from flashinfer.attention.prims_ts.variants.decode.kernel.resources.tmem_corr import (
        TmemCorrResource,
    )

    cfg = _make_contiguous_kv256_config(
        dtype=Float16,
        split_kv_mode=split_kv_mode,
        splits_kv=2,
    )
    assert cfg.use_split_kv
    assert cfg.splits_kv == 2
    assert cfg.use_separate_reduction_kernel is uses_separate_reduction

    tmem_corr1 = TmemCorrResource(
        cfg=cfg,
        inst_id=1,
        pipeline_config=None,
        name="tmemCorr1",
    )
    exchange_alloc = tmem_corr1.get_smem_requirements()[-1]

    assert tmem_corr1.kv_tile_256_exchange_entries() * 4 == 11_264
    assert exchange_alloc.size_bytes == 11_264


def test_attention_ts_decode_kv256_register_launch_bound_is_amortized() -> None:
    """Only long KV256 mainloops pay for dynamic register hand-off."""

    cfg = _make_contiguous_kv256_config()
    assert decode_min_blocks_per_mp(cfg, 31 * cfg.tile_size_kv) == 0
    assert decode_min_blocks_per_mp(cfg, 31 * cfg.tile_size_kv + 1) == 1
    # Runtime KV lengths cannot amortize, so they always keep the bound.
    assert decode_min_blocks_per_mp(cfg, None) == 1


def test_attention_ts_decode_kv256_register_budget_matches_launch_bound() -> None:
    """KV256 enables its 176/104/56 hand-off only once it is amortized."""

    cfg = make_decode_config(
        headdim=128,
        args={
            "fixed_seqlen": True,
            "use_keeps_mma_ab": True,
            "tile_size_q": 64,
            "tile_size_kv": 256,
            "groups_tokens_heads_q": True,
        },
        seq_len_q=64,
        seq_len_kv=8192,
        batch_size=1,
        num_heads_q=32,
        num_heads_kv=32,
        q_dtype=BFloat16,
        k_dtype=BFloat16,
        v_dtype=BFloat16,
        o_dtype=BFloat16,
        qkv_layout="contiguousKv",
        split_kv_mode="disabled",
        splits_kv=1,
        mask_type="dense",
        auto_tuner=False,
    )

    short_cfg = replace(cfg, total_kv_tiles=31)
    long_cfg = replace(cfg, total_kv_tiles=32)
    assert (
        short_cfg.softmax_task_num_registers,
        short_cfg.correction_task_num_registers,
        short_cfg.mma_load_task_num_registers,
    ) == (None, None, None)
    assert (
        long_cfg.softmax_task_num_registers,
        long_cfg.correction_task_num_registers,
        long_cfg.mma_load_task_num_registers,
    ) == (152, 152, 56)
    assert cfg.tmem_s_cols == 128
    assert cfg.mma_tile_n_bmm1 == 256


@pytest.mark.parametrize("dtype", (BFloat16, Float8E4M3FN))
@pytest.mark.parametrize("headdim", (64, 128))
def test_attention_ts_decode_q64_keeps_p_in_smem_within_capacity(
    dtype,
    headdim: int,
) -> None:
    """Q64 keeps P in SMEM so the next QK wave can reuse released S."""

    cfg = _make_contiguous_keeps_config(
        dtype=dtype,
        tile_size_q=64,
        headdim=headdim,
    )
    assert not cfg.uses_tmem_p
    resources, smem_allocator, tmem_allocator = _build_decode_resources(cfg)
    s0 = resources["tmemS0"].alloc
    s1 = resources["tmemS1"].alloc
    output = resources["tmemO"].alloc
    for name in ("tmemSoftmaxLocal0", "tmemSoftmaxLocal1"):
        stats = resources[name]
        if cfg.keeps_stats_via_smem:
            assert stats.alloc is None
        else:
            assert stats.alloc is not None
    if cfg.keeps_stats_via_smem:
        assert output.offset == 0
    else:
        stats0 = resources["tmemSoftmaxLocal0"].alloc
        stats1 = resources["tmemSoftmaxLocal1"].alloc
        assert stats0.offset == 0
        assert stats1.offset == stats0.offset + stats0.num_columns
        assert output.offset == stats1.offset + stats1.num_columns
    assert s0.offset == output.offset + output.num_columns
    assert s1.offset == s0.offset + s0.num_columns
    assert s1.offset + s1.num_columns == cfg.tmem_total_cols
    for name in ("smemP0", "smemP1"):
        p = resources[name]
        assert isinstance(p.alloc, SmemAllocation)
        assert p.alloc.size_bytes == cfg.smem_p_tile_bytes
        assert p.tmem_alloc is None
    assert "tmemStatsDone0" not in resources
    assert "tmemStatsDone1" not in resources
    assert tmem_allocator.total_tmem_columns == cfg.tmem_total_cols <= 512
    _assert_decode_smem_within_capacity(cfg, smem_allocator)


@pytest.mark.parametrize("dtype", (BFloat16, Float8E4M3FN))
@pytest.mark.parametrize("tile_size_q", (64, 128))
def test_attention_ts_decode_d256_staged_tmem_p_has_separate_stats(
    dtype,
    tile_size_q: int,
) -> None:
    """D256 P stays inside S while statistics have independent SMEM storage."""

    cfg = _make_contiguous_keeps_config(
        dtype=dtype,
        tile_size_q=tile_size_q,
        headdim=256,
    )
    assert cfg.uses_staged_one_inst_tmem_p
    resources, smem_allocator, tmem_allocator = _build_decode_resources(cfg)
    s = resources["tmemS0"].alloc
    p = resources["smemP0"].tmem_alloc

    assert cfg.keeps_stats_via_smem
    assert resources["tmemSoftmaxLocal0"].alloc is None
    assert isinstance(resources["tmemSoftmaxLocal0"].smem_alloc, SmemAllocation)
    assert p.offset == s.offset + cfg.tmem_stats_cols

    # Same-warp MMA A reads precede later MMA D writes to the aliased slot.
    # The softmax-local pipeline independently protects the SMEM statistics.
    assert cfg.mma_num_warps == 1
    assert resources["smemP0"].alloc is None
    assert s.offset <= p.offset
    assert p.offset + p.num_columns <= s.offset + s.num_columns
    assert cfg.tmem_total_cols <= tmem_allocator.total_tmem_columns <= 512
    _assert_decode_smem_within_capacity(cfg, smem_allocator)


@pytest.mark.parametrize("headdim", (128, 256, 512))
def test_attention_ts_decode_nvfp4_defaults_to_transformed_tmem(
    headdim: int,
) -> None:
    """FP8-Q/NVFP4 decode stores dequantized values in TMEM for staged heads."""

    cfg = make_decode_config(
        headdim=headdim,
        seq_len_q=1,
        seq_len_kv=256,
        batch_size=1,
        num_heads_q=8,
        num_heads_kv=1,
        qkv_dtype=Float8E4M3FN,
        kv_dtype=Float4E2M1FN,
        o_dtype=Float16,
        qkv_layout="pagedKv",
        num_tokens_per_page=32,
        auto_tuner=False,
    )
    resources, smem_allocator, tmem_allocator = _build_decode_resources(cfg)

    assert cfg.store_transformed_kv_in_tmem
    assert cfg.head_dim_kv_stage == 128
    assert cfg.smem_kv_sf_bytes_per_token == headdim // 16
    assert cfg.smem_kv_sf_tile_bytes == cfg.tile_size_kv * headdim // 16
    # The unpacking B4X16_P64 layout pads every FP4 value to a byte; the
    # packed payload (dense D512 Q8 default) stores the transferred bytes.
    assert (
        cfg.smem_kv_storage_tile_bytes
        == (1 if cfg.use_packed_nvfp4_raw_payload else 2) * cfg.smem_kv_tile_bytes
    )
    assert "tmemTransformedKv" in resources
    assert "smemTransformedKv" not in resources
    transformed = resources["tmemTransformedKv"]
    # transformed_kv_stages counts ring slots; a slot holds
    # transformed_kv_hd_stages_per_slot head-dim stages.
    assert cfg.tmem_transformed_kv_slot_cols == (
        cfg.tmem_transformed_kv_stage_cols * cfg.transformed_kv_hd_stages_per_slot
    )
    assert transformed.alloc.num_columns == (
        cfg.tmem_transformed_kv_slot_cols * cfg.transformed_kv_stages
    )
    assert tmem_allocator.total_tmem_columns == cfg.tmem_total_cols <= 512
    _assert_decode_smem_within_capacity(cfg, smem_allocator)


def test_attention_ts_decode_nvfp4_d512_q8_groups_transformed_slots() -> None:
    """Dense D512 Swaps Q8 NVFP4 converts with two warp groups into one TMEM
    slot per K/V tile; other profiles keep per-head-dim-stage slots."""

    def config(**overrides):
        return make_decode_config(
            headdim=512,
            args=overrides or None,
            seq_len_q=1,
            seq_len_kv=32768,
            batch_size=32,
            num_heads_q=32,
            num_heads_kv=4,
            qkv_dtype=Float8E4M3FN,
            kv_dtype=Float4E2M1FN,
            o_dtype=Float16,
            qkv_layout="pagedKv",
            num_tokens_per_page=64,
            auto_tuner=False,
        )

    cfg = config()
    assert cfg.tile_size_q == 8 and cfg.store_transformed_kv_in_tmem
    # Whole-tile packed stages use one converter group (see the policy).
    assert (cfg.transform_kv_warp_idx, cfg.transform_kv_num_warps) == (16, 4)
    assert cfg.uses_fused_slot_mma_issue
    assert cfg.transformed_kv_hd_stages_per_slot == cfg.num_head_dim_stages_kv == 4
    assert cfg.tmem_transformed_kv_slot_cols == 4 * cfg.tmem_transformed_kv_stage_cols
    assert cfg.transformed_kv_stages >= 2
    assert cfg.tmem_total_cols <= 512
    # Whole-tile packed raw stages: one raw stage per K or V tile holding all
    # four packed D128 slices plus the scale rows once.
    assert cfg.use_packed_nvfp4_raw_payload and cfg.use_whole_tile_nvfp4_raw_stage
    assert cfg.num_raw_kv_head_dim_stages == 1
    assert cfg.smem_kv_tile_bytes == cfg.tile_size_kv * 512 // 2
    assert cfg.raw_nvfp4_slice_bytes == cfg.tile_size_kv * 128 // 2
    assert cfg.permutes_nvfp4_v_rows
    assert 2 <= cfg.kv_stages <= 4
    # The dense packed multiply keeps K in logical order. The even-then-odd
    # order is opt-in; persistent schedules derive Q descriptors on several
    # paths, so it stays off there (both sides read the same property).
    assert not cfg.use_permuted_packed_k_order
    assert config(use_permuted_packed_k_order=True).uses_permuted_packed_k_order
    persistent = config(use_persistent_scheduler=True)
    assert not persistent.uses_permuted_packed_k_order
    assert not config(
        use_persistent_scheduler=True, use_permuted_packed_k_order=True
    ).uses_permuted_packed_k_order
    # Fused slot issue needs a routed Q descriptor; schedules that derive Q
    # from q_ref keep per-stage issue.
    assert persistent.uses_fused_slot_mma_issue == (not persistent.uses_q_desc_ref)
    # Explicit two-group override still resolves (the edit 1 layout).
    assert config(transform_kv_num_warps=8).transform_kv_num_warps == 8
    resources, smem_allocator, tmem_allocator = _build_decode_resources(cfg)
    assert resources["tmemTransformedKv"].alloc.num_columns == (
        cfg.tmem_transformed_kv_slot_cols * cfg.transformed_kv_stages
    )
    assert tmem_allocator.total_tmem_columns == cfg.tmem_total_cols <= 512
    _assert_decode_smem_within_capacity(cfg, smem_allocator)

    # Explicit per-stage slots remain available.
    assert (
        config(transformed_kv_hd_stages_per_slot=1).transformed_kv_hd_stages_per_slot
        == 1
    )
    # An explicit ring depth keeps counting head-dim stages, as before slots
    # were grouped, and stays within the TMEM budget.
    for depth in (4, 8):
        pinned = config(transformed_kv_stages=depth)
        assert pinned.transformed_kv_stages == depth
        assert pinned.transformed_kv_hd_stages_per_slot == 1
        assert pinned.tmem_total_cols <= 512
    # The packed/whole-tile defaults belong to the TMEM converter; an explicit
    # SMEM converter keeps one four-warp group and per-stage staging.
    smem = config(store_transformed_kv_in_tmem=False)
    assert not smem.store_transformed_kv_in_tmem
    assert (smem.transform_kv_warp_idx, smem.transform_kv_num_warps) == (4, 4)
    assert smem.transformed_kv_hd_stages_per_slot == 1
    assert not (
        smem.use_packed_nvfp4_raw_payload
        or smem.use_whole_tile_nvfp4_raw_stage
        or smem.use_permuted_packed_k_order
        or smem.use_fused_slot_mma_issue
    )
    # Grouping must divide the head-dim stages.
    with pytest.raises(ValueError, match="transformed_kv_hd_stages_per_slot"):
        config(transformed_kv_hd_stages_per_slot=3)


def test_attention_ts_decode_nvfp4_d512_keeps_ring_depths_fit() -> None:
    """D512 grouped Keeps NVFP4 converted-ring depths and raw depth fit SMEM."""

    def config(**overrides):
        return make_decode_config(
            headdim=512,
            args={
                "use_keeps_mma_ab": True,
                "groups_tokens_heads_q": True,
                "tile_size_q": 64,
                "use_persistent_scheduler": False,
                **overrides,
            },
            seq_len_q=8,
            seq_len_kv=32768,
            batch_size=8,
            num_heads_q=32,
            num_heads_kv=4,
            q_dtype=Float8E4M3FN,
            k_dtype=Float4E2M1FN,
            v_dtype=Float4E2M1FN,
            o_dtype=BFloat16,
            qkv_layout="pagedKv",
            num_tokens_per_page=64,
            mask_type="causal",
            split_kv_mode="disabled",
            auto_tuner=False,
        )

    cfg = config()
    assert cfg.keeps_o_uses_lane_panels and cfg.uses_stage_sliced_nvfp4_sf
    assert (cfg.transformed_kv_stages, cfg.transformed_v_stages) == (4, 3)
    # K/V rows stay in logical order unless the even-then-odd order is opted in.
    assert not (cfg.uses_permuted_packed_k_order or cfg.uses_permuted_packed_v_order)
    opted = config(use_permuted_packed_k_order=True, use_permuted_packed_v_order=True)
    assert opted.uses_permuted_packed_k_order and opted.uses_permuted_packed_v_order
    # An explicit V depth of zero shares the K depth; three slots each fit.
    shared = config(transformed_v_stages=0)
    assert (shared.transformed_kv_stages, shared.transformed_v_stages) == (3, 0)
    # The inferred raw depth reserves both converted rings and keeps complete
    # head-dim rounds, so an explicit launch at that depth still fits.
    raw_stages = cfg.infer_kv_stages(cap_kv_staging=False)
    assert raw_stages % (2 * cfg.num_head_dim_stages_kv) == 0
    for checked in (cfg, shared, config(kv_stages=raw_stages)):
        _, smem_allocator, _ = _build_decode_resources(checked)
        _assert_decode_smem_within_capacity(checked, smem_allocator)


def test_attention_ts_decode_whole_tile_nvfp4_stage_requires_full_slices() -> None:
    """Whole-tile NVFP4 staging copies full D128 slices, so D192 is rejected."""
    with pytest.raises(ValueError, match="use_whole_tile_nvfp4_raw_stage"):
        make_decode_config(
            headdim=192,
            args={
                "head_dim_per_stage_kv": 128,
                "use_packed_nvfp4_raw_payload": True,
                "use_whole_tile_nvfp4_raw_stage": True,
            },
            seq_len_q=1,
            seq_len_kv=4096,
            batch_size=4,
            num_heads_q=8,
            num_heads_kv=1,
            qkv_dtype=Float8E4M3FN,
            kv_dtype=Float4E2M1FN,
            o_dtype=Float16,
            qkv_layout="pagedKv",
            num_tokens_per_page=8,
            auto_tuner=False,
        )


@pytest.mark.parametrize(
    ("q_dtype", "kv_dtype", "out_dtype"),
    (
        (torch.bfloat16, torch.float8_e4m3fn, torch.bfloat16),
        (torch.bfloat16, torch.uint8, torch.bfloat16),
        (torch.float8_e4m3fn, torch.uint8, torch.float8_e4m3fn),
        (torch.float8_e4m3fn, torch.uint8, torch.bfloat16),
    ),
)
def test_attention_ts_mixed_dtype_contract(q_dtype, kv_dtype, out_dtype):
    decode_validation.validate_dtype_pair(q_dtype, kv_dtype, kv_dtype, out_dtype)


def test_attention_ts_rejects_unsupported_fp16_q_fp8_kv():
    with pytest.raises(NotImplementedError, match=r"BF16 Q \+ FP8 K/V"):
        decode_validation.validate_dtype_pair(
            torch.float16,
            torch.float8_e4m3fn,
            torch.float8_e4m3fn,
            torch.float16,
        )


@pytest.mark.parametrize("head_dim", (64, 128, 256))
def test_attention_ts_decode_paged_mixed_matches_o_stages_to_kv_insts(head_dim):
    # When using paged KV, the transform task needs to take whole WG1.
    # num_insts_kv will be forced to 1.
    cfg = make_decode_config(
        headdim=head_dim,
        args={"use_keeps_mma_ab": False},
        seq_len_q=1,
        seq_len_kv=384,
        batch_size=2,
        num_heads_q=8,
        num_heads_kv=1,
        qkv_dtype=BFloat16,
        kv_dtype=Float8E4M3FN,
        o_dtype=BFloat16,
        qkv_layout="pagedKv",
        num_tokens_per_page=32,
        split_kv_mode="disabled",
        auto_tuner=False,
    )

    assert cfg.num_insts_kv == 1
    assert cfg.o_stages == 1
    assert cfg.transform_kv_warp_idx == 4
    assert cfg.transform_kv_num_warps == 4


@pytest.mark.parametrize("heads_q_per_kv", (33, 64, 65, 128))
@pytest.mark.parametrize(
    ("q_dtype", "kv_dtype", "out_dtype"),
    (
        pytest.param(BFloat16, Float8E4M3FN, BFloat16, id="bf16q-fp8kv"),
        pytest.param(BFloat16, Float4E2M1FN, BFloat16, id="bf16q-nvfp4kv"),
        pytest.param(Float8E4M3FN, Float4E2M1FN, Float16, id="fp8q-nvfp4kv"),
    ),
)
def test_attention_ts_decode_mixed_wide_heads_use_swaps_fallback(
    monkeypatch, heads_q_per_kv, q_dtype, kv_dtype, out_dtype
):
    """Wide mixed-precision groups must avoid unsupported D256 Keeps profiles."""

    _patch_decode_config(
        monkeypatch, "select_auto_launch_mode", lambda **_kwargs: "static"
    )
    _patch_decode_config(
        monkeypatch,
        "get_max_active_clusters_for_cluster_size",
        lambda _cluster_size: 148,
    )
    cfg = make_decode_config(
        headdim=256,
        seq_len_q=1,
        seq_len_kv=256,
        batch_size=1,
        num_heads_q=heads_q_per_kv,
        num_heads_kv=1,
        qkv_dtype=q_dtype,
        kv_dtype=kv_dtype,
        o_dtype=out_dtype,
        qkv_layout="pagedKv",
        num_tokens_per_page=32,
        auto_tuner=True,
    )

    assert cfg.q_dtype == q_dtype
    assert cfg.kv_dtype == kv_dtype
    assert cfg.out_dtype == out_dtype
    assert cfg.use_transform_kv
    assert not cfg.use_keeps_mma_ab
    assert not cfg.groups_tokens_heads_q
    assert cfg.tile_size_q == 16
    assert cfg.tile_size_kv == 128
    assert cfg.num_insts_kv == 1


def test_attention_ts_decode_rejects_mismatched_o_stages_and_kv_insts():
    with pytest.raises(ValueError, match="o_stages == num_insts_kv"):
        make_decode_config(
            headdim=64,
            args={
                "use_keeps_mma_ab": False,
                "num_insts_kv": 1,
                "o_stages": 2,
            },
            seq_len_kv=384,
            batch_size=1,
            num_heads_q=8,
            num_heads_kv=1,
            auto_tuner=False,
        )


def test_attention_ts_nvfp4_cache_contract():
    from flashinfer.attention.prims_ts.common import paged_kv

    packed = torch.empty((2, 1, 64, 32), dtype=torch.uint8)
    scales = torch.empty((2, 1, 64, 4), dtype=torch.float8_e4m3fn)
    normalized = paged_kv.normalize_paged_kv_cache(
        (packed, packed),
        expected_device=packed.device,
        logical_head_dim=64,
    )
    assert normalized[5] == 64
    k_sf, v_sf, k_sf_strides, v_sf_strides = paged_kv.normalize_paged_kv_scale_factors(
        (scales, scales),
        k_cache=packed,
        logical_head_dim=64,
    )
    assert k_sf is scales
    assert v_sf is scales
    assert k_sf_strides == v_sf_strides == scales.stride()[:3]
    # D64 scale rows (4 bytes) are copied several tokens per TMA box row, so
    # they must be token-contiguous; a transposed token-major view is not.
    token_major = torch.empty((2, 64, 2, 4), dtype=torch.float8_e4m3fn)
    with pytest.raises(ValueError, match="token-contiguous"):
        paged_kv.normalize_paged_kv_scale_factors(
            (token_major.transpose(1, 2),) * 2,
            k_cache=torch.empty((2, 2, 64, 32), dtype=torch.uint8),
            logical_head_dim=64,
        )
    with pytest.raises(ValueError, match="requires kv_scale_factors"):
        paged_kv.normalize_paged_kv_scale_factors(
            None,
            k_cache=packed,
            logical_head_dim=64,
        )


def _check_workspace_and_graph(
    case, kv_scale_factors, *, seq_len_kv, seq_len_q, page_size
):
    """Exercise caller-owned scratch and prepared/one-shot graph launches."""
    seq_lens_kv = _seq_lens_from_csr(
        case.paged_kv_indptr, case.paged_kv_last_page_len, page_size
    )
    workspace_bytes = get_prims_ts_batch_decode_workspace_size(
        case.q.shape[0],
        case.q.shape[-2],
        case.k_cache.shape[1],
        case.q.shape[-1],
        page_size,
        seq_len_kv,
        seq_len_q=seq_len_q,
        q_dtype=case.q.dtype,
        k_dtype=case.k_cache.dtype,
        v_dtype=case.v_cache.dtype,
        out_dtype=case.out_dtype,
        device=case.q.device,
    )
    workspace = torch.zeros(workspace_bytes, dtype=torch.uint8, device=case.q.device)
    explicit_out = torch.empty_like(case.q, dtype=case.out_dtype)

    def run_with_workspace(validate):
        return batch_decode_with_paged_kv_cache(
            case.q,
            case.paged_kv_cache,
            case.block_tables,
            seq_lens_kv,
            kv_scale_factors=kv_scale_factors,
            seq_len_q=seq_len_q,
            softmax_scale=case.softmax_scale,
            output_scale=case.output_scale,
            out=explicit_out,
            workspace_buffer=workspace,
            max_kv_len=seq_len_kv,
            validate=validate,
        )

    for validate in (True, False):
        assert run_with_workspace(validate) is explicit_out
        _assert_case_correct(explicit_out, case)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run_with_workspace(False)
    # Clear the eager result so a replay that writes nothing cannot pass.
    explicit_out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    _assert_case_correct(explicit_out, case)

    plan = prepare_prims_ts_batch_decode_with_kv_cache(
        case.q,
        case.paged_kv_cache,
        workspace,
        case.block_tables,
        seq_lens_kv,
        seq_len_kv,
        kv_scale_factors=kv_scale_factors,
        seq_len_q=seq_len_q,
        out=explicit_out,
        out_dtype=case.out_dtype,
    )

    def run_plan():
        return plan.run(
            case.q,
            case.paged_kv_cache,
            out=explicit_out,
            kv_scale_factors=kv_scale_factors,
            softmax_scale=case.softmax_scale,
            output_scale=case.output_scale,
        )

    assert run_plan() is explicit_out
    _assert_case_correct(explicit_out, case)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run_plan()
    explicit_out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    _assert_case_correct(explicit_out, case)


_MixedPrecisionKind = Literal[
    "bf16q-fp8kv", "bf16q-nvfp4kv", "fp8q-nvfp4kv", "fp8q-nvfp4kv-bf16o"
]


def run_mixed_precision_decode_case(
    batch_size: int,
    seq_len_kv: int,
    seq_len_q: int,
    num_qo_heads: int,
    num_kv_heads: int,
    head_dim: int,
    page_size: int,
    qkv_dtype: _MixedPrecisionKind,
):
    """Check one mixed-precision decode case on every public entry point.

    Shared with test_attention_ts_decode_mixed_precision.py, which holds the
    full grid in its own file so it gets its own CI time budget.
    """
    dtype_dict = {
        "bf16q-fp8kv": (torch.bfloat16, _FP8, torch.bfloat16),
        "bf16q-nvfp4kv": (torch.bfloat16, torch.uint8, torch.bfloat16),
        "fp8q-nvfp4kv": (_FP8, torch.uint8, _FP8),
        "fp8q-nvfp4kv-bf16o": (_FP8, torch.uint8, torch.bfloat16),
    }
    q_dtype, kv_dtype, out_dtype = dtype_dict[qkv_dtype]
    reference_splits_kv = 1
    reference_num_insts_kv = _FP8_NUM_KV_INSTANCES
    if q_dtype == _FP8:
        # FP8-P rounding follows each split's local max. Model the actual
        # schedule after dequantizing NVFP4, just as homogeneous FP8 tests do.
        kv_dtype_key = "float4_e2m1fn" if kv_dtype == torch.uint8 else "float8_e4m3fn"
        reference_spec = resolve_decode_launch_spec(
            torch.cuda.current_device(),
            batch_size,
            num_qo_heads,
            num_kv_heads,
            head_dim,
            page_size,
            seq_len_kv,
            seq_len_q,
            "float8_e4m3fn",
            kv_dtype_key,
            kv_dtype_key,
            str(out_dtype).removeprefix("torch."),
            "HND",
            "dense",
            False,
            -1,
        )
        # Capacity buckets can exceed the runtime count. FP8-P rounding
        # follows the actual split partition, independently of scratch padding.
        assert reference_spec.requested_splits is not None
        reference_splits_kv = reference_spec.requested_splits
        reference_num_insts_kv = reference_spec.config.num_insts_kv
    if head_dim == 512 and q_dtype != _FP8:
        pytest.skip("H512 is qualified only for FP8 Q with NVFP4 K/V")
    case, kv_scale_factors = _make_mixed_precision_decode_case(
        batch_size=batch_size,
        seq_len_kv=seq_len_kv,
        num_qo_heads=num_qo_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        seq_len_q=seq_len_q,
        page_size=page_size,
        q_dtype=q_dtype,
        kv_dtype=kv_dtype,
        out_dtype=out_dtype,
        device="cuda",
        seed=20260721,
        splits_kv=reference_splits_kv,
        num_insts_kv=reference_num_insts_kv,
    )
    wrapper = _plan_case(case, max_kv_len=seq_len_kv, kv_scale_factors=kv_scale_factors)
    for validate in (True, False):
        output = wrapper.run(
            case.q,
            case.paged_kv_cache,
            case.seq_lens_kv,
            case.block_tables,
            kv_scale_factors=kv_scale_factors,
            softmax_scale=case.softmax_scale,
            output_scale=case.output_scale,
            validate=validate,
        )
        _assert_case_correct(output, case)

    one_shot = batch_decode_with_paged_kv_cache(
        case.q,
        case.paged_kv_cache,
        case.block_tables,
        _seq_lens_from_csr(
            case.paged_kv_indptr,
            case.paged_kv_last_page_len,
            page_size,
        ),
        kv_scale_factors=kv_scale_factors,
        seq_len_q=seq_len_q,
        softmax_scale=case.softmax_scale,
        output_scale=case.output_scale,
        out_dtype=case.out_dtype,
    )
    _assert_case_correct(one_shot, case)

    _check_workspace_and_graph(
        case,
        kv_scale_factors,
        seq_len_kv=seq_len_kv,
        seq_len_q=seq_len_q,
        page_size=page_size,
    )


@_REQUIRES_PRIMTS_GPU
@pytest.mark.parametrize(
    "head_dim,page_size,qkv_dtype",
    [
        (128, 4, "fp8q-nvfp4kv-bf16o"),
        (128, 8, "fp8q-nvfp4kv-bf16o"),
        (256, 4, "fp8q-nvfp4kv-bf16o"),
        (256, 4, "fp8q-nvfp4kv"),
        (256, 4, "bf16q-nvfp4kv"),
    ],
    ids=lambda value: str(value),
)
def test_attention_ts_decode_nvfp4_small_page_scale_fragments(
    head_dim: int, page_size: int, qkv_dtype: str
):
    """Scale fragments below 128 bytes occupy padded SMEM slots.

    Every converter, including the row-per-thread Keeps FP8 converter that
    FP8 Q with BF16 output selects here, must skip that padding.
    """
    assert page_size * head_dim // 16 < 128
    run_mixed_precision_decode_case(
        batch_size=8,
        seq_len_kv=2048,
        seq_len_q=8,
        num_qo_heads=32,
        num_kv_heads=4,
        head_dim=head_dim,
        page_size=page_size,
        qkv_dtype=qkv_dtype,
    )


@_REQUIRES_PRIMTS_GPU
@pytest.mark.parametrize("out_dtype", (torch.bfloat16, torch.float16))
def test_attention_ts_decode_nvfp4_padded_scale_page_stride(out_dtype):
    """Consume zero-copy scale views embedded in a larger physical page."""
    batch_size = 2
    seq_len_kv = 1024
    num_qo_heads = 32
    num_kv_heads = 4
    head_dim = 512
    seq_len_q = 1
    page_size = 64
    q_dtype = _FP8
    kv_dtype = torch.uint8
    # FP8-P rounding follows each split's local max; model the planned split.
    reference_spec = resolve_decode_launch_spec(
        torch.cuda.current_device(),
        batch_size,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        page_size,
        seq_len_kv,
        seq_len_q,
        "float8_e4m3fn",
        "float4_e2m1fn",
        "float4_e2m1fn",
        str(out_dtype).removeprefix("torch."),
        "HND",
        "dense",
        False,
        -1,
    )
    # Capacity buckets can exceed the runtime count. FP8-P rounding follows
    # the actual split partition, independently of scratch padding.
    assert reference_spec.requested_splits is not None

    case, kv_scale_factors = _make_mixed_precision_decode_case(
        batch_size=batch_size,
        seq_len_kv=seq_len_kv,
        num_qo_heads=num_qo_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        seq_len_q=seq_len_q,
        page_size=page_size,
        q_dtype=q_dtype,
        kv_dtype=kv_dtype,
        out_dtype=out_dtype,
        device="cuda",
        seed=20260806,
        splits_kv=reference_spec.requested_splits,
        num_insts_kv=reference_spec.config.num_insts_kv,
    )
    assert kv_scale_factors is not None

    def with_padded_outer_stride(scale: torch.Tensor) -> torch.Tensor:
        compact_page_elements = scale[0].numel()
        padded_page_stride = compact_page_elements + 16
        storage = scale.new_empty((scale.shape[0] * padded_page_stride,))
        padded = storage.as_strided(
            scale.shape,
            (padded_page_stride, *scale.stride()[1:]),
        )
        padded.copy_(scale)
        return padded

    padded_scales = tuple(with_padded_outer_stride(sf) for sf in kv_scale_factors)
    assert padded_scales[0].stride(0) > padded_scales[0][0].numel()

    wrapper = _plan_case(case, max_kv_len=seq_len_kv, kv_scale_factors=padded_scales)
    output = wrapper.run(
        case.q,
        case.paged_kv_cache,
        case.seq_lens_kv,
        case.block_tables,
        kv_scale_factors=padded_scales,
        softmax_scale=case.softmax_scale,
        output_scale=case.output_scale,
    )
    _assert_case_correct(output, case)

    _check_workspace_and_graph(
        case,
        padded_scales,
        seq_len_kv=seq_len_kv,
        seq_len_q=seq_len_q,
        page_size=page_size,
    )


@_REQUIRES_PRIMTS_GPU
@pytest.mark.parametrize(
    ("q_dtype", "kv_dtype", "out_dtype"),
    (
        pytest.param(torch.bfloat16, _FP8, torch.bfloat16, id="bf16q-fp8kv"),
        pytest.param(torch.bfloat16, torch.uint8, torch.bfloat16, id="bf16q-nvfp4kv"),
        pytest.param(_FP8, torch.uint8, _FP8, id="fp8q-nvfp4kv"),
    ),
)
def test_attention_ts_decode_mixed_precision_more_loaders_than_pages(
    monkeypatch, q_dtype, kv_dtype, out_dtype
):
    """Inactive loader warps must not duplicate payload or scale-factor copies."""

    decode_launch.resolve_decode_launch_spec.cache_clear()
    original_make_decode_config = decode_selection.make_decode_config

    def make_multiwarp_config(*args, **kwargs):
        # Config sources are layered; the last layer takes precedence.
        kwargs["args"] = (
            kwargs.get("args"),
            {
                "load_warp_idx": 16,
                "load_num_warps": 8,
                "use_persistent_scheduler": False,
            },
        )
        cfg = original_make_decode_config(*args, **kwargs)
        assert cfg.tile_size_kv // cfg.num_tokens_per_page < cfg.load_num_warps
        return cfg

    _patch_decode_config(monkeypatch, "make_decode_config", make_multiwarp_config)
    _patch_decode(
        monkeypatch,
        "resolve_decode_launch_spec",
        decode_launch.resolve_decode_launch_spec.__wrapped__,
    )
    case, kv_scale_factors = _make_mixed_precision_decode_case(
        batch_size=1,
        seq_len_kv=128,
        num_qo_heads=32,
        num_kv_heads=4,
        head_dim=128,
        seq_len_q=1,
        page_size=64,
        q_dtype=q_dtype,
        kv_dtype=kv_dtype,
        out_dtype=out_dtype,
        device="cuda",
        seed=20260721,
    )
    wrapper = _plan_case(case, max_kv_len=128, kv_scale_factors=kv_scale_factors)
    output = wrapper.run(
        case.q,
        case.paged_kv_cache,
        case.seq_lens_kv,
        case.block_tables,
        kv_scale_factors=kv_scale_factors,
        softmax_scale=case.softmax_scale,
        output_scale=case.output_scale,
    )
    _assert_case_correct(output, case)


@pytest.mark.parametrize(
    ("tile_size_q", "dtype", "headdim"),
    (
        (128, BFloat16, 128),
        (128, Float8E4M3FN, 128),
        (64, BFloat16, 64),
        (64, Float8E4M3FN, 128),
    ),
    ids=("q128-bf16", "q128-fp8", "q64-bf16-d64", "q64-fp8-d128"),
)
def test_attention_ts_decode_keeps_alias_schedule_is_race_free(
    tile_size_q: int,
    dtype,
    headdim: int,
) -> None:
    """Exhaust HEAD, LOOP, and odd TAIL reuse for representative profiles."""

    cfg = _make_contiguous_keeps_config(
        dtype=dtype,
        tile_size_q=tile_size_q,
        headdim=headdim,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        build_decode_task_manager(
            cfg,
            seq_len_kv=3 * cfg.tile_size_kv,
            batch_size=1,
            num_heads_kv=4,
            verbose=False,
            skip_validation=False,
            exhaustive_deadlock_race_check=True,
        )


@_REQUIRES_PAGE4_PRIMTS_GPU
def test_attention_ts_decode_runtime_kv_ceil_div_covers_int32_domain() -> None:
    """Keep runtime K-tile and page ceilings safe through signed Int32 max."""

    int32_max = 2**31 - 1
    for page_size in (4, 16, 32, 64, 128):
        cfg = FmhaDecodeConfig(num_tokens_per_page=page_size)
        host_values = (
            0,
            1,
            page_size - 1,
            page_size,
            page_size + 1,
            int32_max - page_size + 1,
            int32_max - page_size + 2,
            int32_max,
        )
        values = torch.tensor(host_values, device="cuda", dtype=torch.int32)
        output = torch.empty(
            (2 * len(host_values),),
            device="cuda",
            dtype=torch.int32,
        )
        values_ptr = make_ptr(
            Int32,
            values.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        )
        output_ptr = make_ptr(
            Int32,
            output.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        )

        _launch_runtime_int32_kv_ceil_div(
            values_ptr,
            output_ptr,
            cfg,
            len(host_values),
        )

        expected = torch.tensor(
            tuple(
                (
                    (seq_len_kv + cfg.tile_size_kv - 1) // cfg.tile_size_kv,
                    max((seq_len_kv + page_size - 1) // page_size - 1, 0),
                )
                for seq_len_kv in host_values
            ),
            dtype=torch.int32,
        )
        torch.testing.assert_close(
            output.cpu().view(-1, 2),
            expected,
            rtol=0,
            atol=0,
        )


@pytest.mark.parametrize("split_kv", (False, True))
@pytest.mark.parametrize("workspace_mode", ("owned", "validated", "trusted"))
@pytest.mark.parametrize(
    ("k_dtype", "v_dtype"),
    (
        (torch.bfloat16, torch.bfloat16),
        (torch.bfloat16, _FP8),
        (_FP8, _FP8),
        (torch.uint8, torch.uint8),
    ),
)
def test_attention_ts_decode_one_shot_forwards_split_kv(
    monkeypatch, split_kv, workspace_mode, k_dtype, v_dtype
):
    """Workspace sizing and planning must share the split policy and K/V dtypes."""

    from unittest.mock import Mock

    q = torch.empty((1, 8, 64), dtype=torch.bfloat16)
    storage_head_dim = 32 if k_dtype == torch.uint8 else 64
    cache = torch.empty((1, 1, 32, storage_head_dim), dtype=k_dtype)
    kv_scale_factors = (
        (torch.empty((1, 1, 32, 4), dtype=_FP8),) * 2
        if k_dtype == torch.uint8
        else None
    )
    v_cache = torch.empty_like(cache, dtype=v_dtype)
    seq_lens_kv = torch.tensor([32], dtype=torch.int32)
    block_tables = torch.zeros((1, 1), dtype=torch.int32)
    workspace = torch.empty(128, dtype=torch.int8)
    wrapper = Mock()
    wrapper.require_plan_state.return_value = SimpleNamespace(
        workspace_layout=SimpleNamespace(
            partial_stats=SimpleNamespace(byte_offset=0, byte_size=0),
            split_kv_counter=SimpleNamespace(byte_size=0),
        )
    )
    workspace_size = Mock(return_value=workspace.numel())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    _patch_decode(monkeypatch, "BatchDecodePagedTSWrapper", Mock(return_value=wrapper))
    _patch_decode(
        monkeypatch, "get_prims_ts_batch_decode_workspace_size", workspace_size
    )
    _patch_decode(
        monkeypatch, "validate_block_table_metadata", lambda *_: (q.device, 1, 1)
    )
    _patch_decode(monkeypatch, "validate_q", lambda *_, **__: None)
    _patch_decode(
        monkeypatch,
        "normalize_paged_kv_cache_views",
        lambda *_, **__: (cache, v_cache, 1, 1, 32, 64),
    )

    output = batch_decode_with_paged_kv_cache(
        q,
        (cache, v_cache),
        block_tables,
        seq_lens_kv,
        split_kv=split_kv,
        kv_scale_factors=kv_scale_factors,
        workspace_buffer=None if workspace_mode == "owned" else workspace,
        max_kv_len=32,
        validate=workspace_mode != "trusted",
        enable_pdl=False,
    )

    assert output is wrapper.run.return_value
    wrapper.plan.assert_called_once()
    assert wrapper.plan.call_args.kwargs["head_dim"] == 64
    assert wrapper.plan.call_args.kwargs["enable_pdl"] is False
    assert wrapper.run.call_args.kwargs["kv_scale_factors"] is kv_scale_factors
    assert wrapper.plan.call_args.kwargs["split_kv"] is split_kv
    assert wrapper.plan.call_args.kwargs["k_dtype"] is cache.dtype
    assert wrapper.plan.call_args.kwargs["v_dtype"] is v_dtype
    # Workspace sizing/allocation belongs to plan(), including the
    # convenience path; this mocked wrapper does not execute that body.
    workspace_size.assert_not_called()
    assert wrapper.plan.call_args.kwargs["workspace_buffer"] is (
        None if workspace_mode == "owned" else workspace
    )


def test_attention_ts_decode_run_requires_plan():
    wrapper = BatchDecodePagedTSWrapper()
    with pytest.raises(RuntimeError, match=r"plan\(\) must be called before run\(\)"):
        wrapper.run(None, None, None, None)


def test_attention_ts_decode_run_validate_false_skips_explicit_checks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The trusted run path canonicalizes and launches without validators."""

    wrapper = BatchDecodePagedTSWrapper()
    wrapper.plan_state = type(
        "_TrustedDecodePlanState",
        (),
        {
            "device": torch.device("cpu"),
            "out_dtype": torch.bfloat16,
            "lse_mode": "none",
            "use_attention_sinks": False,
            "requested_splits": 1,
            "max_kv_len": 128,
            "packed_query": False,
            "seq_len_q": 1,
            "fixed_q_offsets": torch.arange(3, dtype=torch.int32),
            "workspace": object(),
            "compiled_main": object(),
            "compiled_reducer": None,
            "softmax_scale": 1.0,
            "output_scale": 1.0,
            "planned_seq_lens_kv_host": None,
            "planned_seq_lens_kv_device": None,
            "out_scale_dtype": None,
        },
    )()
    runtime = object()
    runtime_seq_lens_kv = torch.tensor([127, 128], dtype=torch.int32)
    output = object()

    def fail_validation(*_args, **_kwargs):
        raise AssertionError("explicit validation must be skipped")

    _patch_decode(
        monkeypatch,
        "validate_block_table_metadata",
        fail_validation,
    )
    _patch_decode(monkeypatch, "prepare_decode_runtime", fail_validation)
    _patch_decode(
        monkeypatch,
        "validate_decode_run_metadata_values",
        fail_validation,
    )
    _patch_decode(
        monkeypatch,
        "prepare_decode_runtime_unchecked",
        lambda *_args, **_kwargs: runtime,
    )

    def launch(actual_runtime, *, seq_lens_kv, **_kwargs):
        if actual_runtime is not runtime or seq_lens_kv is not runtime_seq_lens_kv:
            fail_validation()
        return output

    _patch_decode(monkeypatch, "launch_decode", launch)

    assert (
        wrapper.run(
            torch.empty((2, 8, 128), dtype=torch.bfloat16),
            object(),
            runtime_seq_lens_kv,
            object(),
            out=object(),
            validate=False,
        )
        is output
    )


def test_attention_ts_decode_run_validates_control_and_q_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validation control is Boolean and Q offsets follow the planned mode."""

    wrapper = BatchDecodePagedTSWrapper()
    wrapper.plan_state = type(
        "_DecodeQModePlanState",
        (),
        {
            "packed_query": True,
            "device": torch.device("cuda:0"),
            "batch_size": 2,
            "softmax_scale": 1.0,
            "output_scale": 1.0,
            "planned_seq_lens_kv_host": None,
            "planned_seq_lens_kv_device": None,
        },
    )()
    args = (object(), object(), object(), object())
    with pytest.raises(TypeError, match="validate must be a bool"):
        wrapper.run(*args, validate=1)

    _patch_decode(
        monkeypatch,
        "validate_block_table_metadata",
        lambda *_args, **_kwargs: (torch.device("cuda:0"), 2, 1),
    )
    with pytest.raises(ValueError, match="qo_indptr is required"):
        wrapper.run(*args)

    wrapper.plan_state = type(
        "_DecodeQModePlanState",
        (),
        {
            "packed_query": False,
            "device": torch.device("cuda:0"),
            "batch_size": 2,
            "softmax_scale": 1.0,
            "output_scale": 1.0,
            "planned_seq_lens_kv_host": None,
            "planned_seq_lens_kv_device": None,
        },
    )()
    with pytest.raises(ValueError, match="qo_indptr cannot be used"):
        wrapper.run(*args, qo_indptr=object())


@_REQUIRES_PRIMTS_GPU
def test_attention_ts_decode_runtime_owned_seq_lens_remain_dynamic_in_graph() -> None:
    """Run-owned lengths may change values and identity across graph replays."""

    case = _make_decode_case(
        kv_lens=(128,),
        num_qo_heads=8,
        num_kv_heads=1,
        head_dim=64,
        seq_len_q=1,
        page_size=16,
        qkv_dtype=torch.float16,
        out_dtype=torch.float16,
        cache_form="combined",
        mask_type="dense",
        device="cuda",
        seed=20260901,
    )
    wrapper = BatchDecodePagedTSWrapper()
    wrapper.plan(case.q.device, 1, 8, 1, 64, 16, 128)
    policy = dict(wrapper.policy)
    assert policy["kv_prefix_mode"] == "dynamic"
    assert policy["kv_lengths_mode"] == "dynamic"

    seq_lens_kv = _seq_lens_from_csr(
        case.paged_kv_indptr,
        case.paged_kv_last_page_len,
        int(case.k_cache.shape[2]),
    )
    output = _run_case(wrapper, case, seq_lens_kv=seq_lens_kv)
    _assert_case_correct(output, case)

    graph_out = torch.empty_like(output)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = _run_case(
            wrapper,
            case,
            seq_lens_kv=seq_lens_kv,
            out=graph_out,
            validate=False,
        )
    assert captured is graph_out

    shorter_len = 64
    shorter_page_count = shorter_len // int(case.k_cache.shape[2])
    shorter_case = replace(
        case,
        paged_kv_indptr=torch.tensor(
            (0, shorter_page_count), dtype=torch.int32, device=case.q.device
        ),
        paged_kv_indices=case.paged_kv_indices[:shorter_page_count],
        paged_kv_last_page_len=torch.tensor(
            (int(case.k_cache.shape[2]),),
            dtype=torch.int32,
            device=case.q.device,
        ),
    )
    shorter_case = _with_reference(shorter_case)
    seq_lens_kv.fill_(shorter_len)
    graph.replay()
    torch.cuda.synchronize()
    _assert_case_correct(graph_out, shorter_case)

    rebound_seq_lens = seq_lens_kv.clone()
    assert rebound_seq_lens.data_ptr() != seq_lens_kv.data_ptr()
    rebound = _run_case(wrapper, case, seq_lens_kv=rebound_seq_lens)
    _assert_case_correct(rebound, shorter_case)

    seq_lens_kv.zero_()
    case.block_tables.fill_(-123)
    graph_out.fill_(8)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(graph_out, torch.full_like(graph_out, 8), rtol=0, atol=0)
    # Plan-owned inactive lengths must also bypass the causal Q > KV check.
    for inactive_length in (0, -1):
        frozen = BatchDecodePagedTSWrapper()
        frozen.plan(
            case.q.device,
            1,
            8,
            1,
            64,
            16,
            128,
            mask_type="causal",
            seq_lens_kv=[inactive_length],
        )
        _run_case(frozen, case, out=graph_out)
        torch.testing.assert_close(
            graph_out, torch.full_like(graph_out, 8), rtol=0, atol=0
        )


@pytest.mark.parametrize(
    ("runtime_seq_lens_kv", "table_values", "message"),
    (
        ((1, 65), ((0, -101), (1, 2)), r"must be within \[1, 64\]"),
        ((64, 64), ((0,), (1,)), "does not have enough columns"),
        ((1, 1), ((0, -101), (8, -102)), "must index the physical K/V cache"),
    ),
    ids=(
        "sequence-too-long",
        "table-too-narrow",
        "active-page-id-out-of-range",
    ),
)
@_REQUIRES_PRIMTS_GPU
def test_attention_ts_decode_run_rejects_malformed_fixed_metadata_values(
    runtime_seq_lens_kv,
    table_values,
    message,
):
    """Default run validation rejects malformed active fixed-table values."""

    device = torch.device("cuda")
    block_tables = torch.tensor(table_values, dtype=torch.int32, device=device)
    seq_lens_kv = torch.tensor(runtime_seq_lens_kv, dtype=torch.int32, device=device)
    q = torch.empty((2, 8, 128), dtype=torch.float16, device=device)
    kv_cache = torch.empty(
        (4, 2, 1, 32, 128),
        dtype=torch.float16,
        device=device,
    )
    wrapper = BatchDecodePagedTSWrapper()
    wrapper.plan(device, 2, 8, 1, 128, 32, 64)
    with pytest.raises(ValueError, match=message):
        wrapper.run(q, kv_cache, seq_lens_kv, block_tables)


@_REQUIRES_PRIMTS_GPU
def test_attention_ts_decode_block_table_structure_accepts_padded_rows() -> None:
    """The native table requires compact rows, not a compact outer stride."""

    device = torch.device("cuda")
    seq_lens_kv = torch.tensor((1, 33), dtype=torch.int32, device=device)
    backing = torch.full((2, 4), -101, dtype=torch.int32, device=device)
    block_tables = backing[:, :2]
    block_tables[0, 0] = 0
    block_tables[1].copy_(torch.tensor((1, 2), dtype=torch.int32, device=device))

    assert block_tables.shape == (2, 2)
    assert block_tables.stride() == (4, 1)
    assert validate_block_table_metadata(block_tables, seq_lens_kv) == (
        seq_lens_kv.device,
        2,
        2,
    )

    noncompact_rows = backing[:, ::2]
    with pytest.raises(ValueError, match="contiguous within each row"):
        validate_block_table_metadata(noncompact_rows, seq_lens_kv)

    overlapping_rows = torch.empty(3, dtype=torch.int32, device=device).as_strided(
        (2, 2), (1, 1)
    )
    with pytest.raises(ValueError, match="rows must not overlap"):
        validate_block_table_metadata(overlapping_rows, seq_lens_kv)


@pytest.mark.parametrize(
    ("seq_lens_kv", "table_values", "message"),
    (
        ((65, 1), ((0, 1), (2, -102)), "does not have enough columns"),
        ((1, 1), ((0, -101), (8, -102)), "must index the physical K/V cache"),
    ),
    ids=("table-too-narrow", "active-page-id-out-of-range"),
)
@_REQUIRES_PRIMTS_GPU
def test_attention_ts_decode_one_shot_rejects_malformed_fixed_metadata(
    seq_lens_kv,
    table_values,
    message,
) -> None:
    """The one-shot surface validates fixed-table values through its wrapper."""

    device = torch.device("cuda")
    q = torch.empty((2, 8, 64), dtype=torch.float16, device=device)
    kv_cache = torch.empty((4, 2, 1, 32, 64), dtype=torch.float16, device=device)
    with pytest.raises(ValueError, match=message):
        batch_decode_with_paged_kv_cache(
            q,
            kv_cache,
            torch.tensor(table_values, dtype=torch.int32, device=device),
            torch.tensor(seq_lens_kv, dtype=torch.int32, device=device),
        )


@_REQUIRES_PRIMTS_GPU
def test_attention_ts_decode_one_shot_rejects_graph_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Host-derived plan bounds are explicitly outside graph capture."""

    device = torch.device("cuda")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="CUDA graph capture requires"):
        batch_decode_with_paged_kv_cache(
            torch.empty((1, 8, 64), dtype=torch.float16, device=device),
            torch.empty((1, 2, 1, 32, 64), dtype=torch.float16, device=device),
            torch.tensor(((0,),), dtype=torch.int32, device=device),
            torch.tensor((1,), dtype=torch.int32, device=device),
        )


@pytest.mark.parametrize("packed_q", (False, True), ids=("fixed", "packed"))
@_REQUIRES_PRIMTS_GPU
def test_attention_ts_decode_rejects_per_request_causal_q_longer_than_kv(
    packed_q: bool,
):
    """Reject a short KV row even when another row satisfies the global bound."""

    device = torch.device("cuda")
    page_size = 16
    block_tables = torch.tensor(((0,), (1,)), dtype=torch.int32, device=device)
    seq_lens_kv = torch.tensor((4, 16), dtype=torch.int32, device=device)
    qo_indptr = (
        torch.tensor([0, 5, 6], dtype=torch.int32, device=device) if packed_q else None
    )
    seq_len_q = 1 if packed_q else 8
    max_q_len = 5 if packed_q else None
    q = torch.empty(
        (6, 8, 64) if packed_q else (2, 8, 8, 64),
        dtype=torch.float16,
        device=device,
    )
    kv_cache = torch.empty((2, 2, 1, page_size, 64), dtype=torch.float16, device=device)
    match = r"request 0 has Q=(5|8) and K/V=4"

    wrapper = BatchDecodePagedTSWrapper()
    wrapper.plan(
        device,
        2,
        8,
        1,
        64,
        page_size,
        16,
        packed_query=packed_q,
        mask_type="causal",
        max_q_len=max_q_len if packed_q else seq_len_q,
    )
    with pytest.raises(ValueError, match=match):
        wrapper.run(q, kv_cache, seq_lens_kv, block_tables, qo_indptr=qo_indptr)
    with pytest.raises(ValueError, match=match):
        batch_decode_with_paged_kv_cache(
            q,
            kv_cache,
            block_tables,
            seq_lens_kv,
            seq_len_q=seq_len_q,
            qo_indptr=qo_indptr,
            max_q_len=max_q_len,
            mask_type="causal",
        )


@pytest.mark.parametrize(
    "device,expected",
    [
        (None, "cuda:3"),
        (2, "cuda:2"),
        ("cuda", "cuda:3"),
        ("cuda:1", "cuda:1"),
        (torch.device("cuda:0"), "cuda:0"),
        ("cpu", "cpu:0"),
    ],
)
def test_attention_ts_decode_device_resolution_does_not_validate(
    monkeypatch, device, expected
):
    from flashinfer.attention.prims_ts.common import tensors

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 3)

    def unexpected_validation(*_args, **_kwargs):
        pytest.fail("device resolution must not check runtime CUDA support")

    monkeypatch.setattr(tensors, "validate_runtime_device", unexpected_validation)
    monkeypatch.setattr(torch.cuda, "get_device_capability", unexpected_validation)
    resolved, device_index = tensors.resolve_cuda_device(device)
    assert resolved == torch.device(expected)
    assert device_index == resolved.index


@pytest.mark.parametrize(
    "device,error,message",
    [
        ("cuda:0", NotImplementedError, r"requires an SM100a/B200.*GPU.*\(9, 0\)"),
        ("cpu", ValueError, "must be CUDA tensors"),
    ],
)
def test_attention_ts_decode_shared_arch_guard_rejects_unsupported_gpu(
    monkeypatch, device, error, message
):
    """Both public decode workspace APIs enforce the shared architecture guard."""

    from contextlib import nullcontext

    from flashinfer.mla import get_prims_ts_batch_mla_decode_workspace_size

    monkeypatch.setattr(torch.cuda, "device", lambda *_args, **_kwargs: nullcontext())
    monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda *_args, **_kwargs: (9, 0)
    )
    workspace_queries = (
        lambda: get_prims_ts_batch_decode_workspace_size(
            batch_size=1,
            num_qo_heads=8,
            num_kv_heads=1,
            head_dim=128,
            page_size=32,
            max_kv_len=128,
            device=device,
        ),
        lambda: get_prims_ts_batch_mla_decode_workspace_size(
            batch_size=1,
            num_qo_heads=8,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            page_size=32,
            max_kv_len=128,
            device=device,
        ),
    )
    for query in workspace_queries:
        with pytest.raises(error, match=message):
            query()


def test_attention_ts_decode_auto_launch_persists_only_above_one_sm_wave(
    monkeypatch,
):
    """A partial second CTA wave is the general persistence boundary."""

    from flashinfer.attention.prims_ts.variants.decode.kernel import (
        config as fmha_decode_config,
    )
    from flashinfer.attention.prims_ts.variants.decode.kernel.selection import (
        select_auto_launch_mode,
    )

    class _FourSmHardware:
        def get_device_multiprocessor_count(self) -> int:
            return 4

    monkeypatch.setattr(fmha_decode_config.utils, "HardwareInfo", _FourSmHardware)
    modes = tuple(
        select_auto_launch_mode(
            batch_size=ctas,
            num_heads_kv=1,
            seq_len_kv=128,
            num_q_tiles=1,
            tile_size_kv=128,
        )
        for ctas in (3, 4, 5)
    )
    assert modes == ("static", "static", "persistent")


@pytest.mark.parametrize(
    ("tile_size_kv", "threshold_tiles"),
    (
        pytest.param(128, 16, id="kv128"),
        pytest.param(256, 8, id="kv256"),
    ),
)
def test_attention_ts_decode_auto_split_threshold_scales_with_kv_tile(
    monkeypatch,
    tile_size_kv: int,
    threshold_tiles: int,
) -> None:
    """Equivalent scheduled KV work reaches split at either tile width."""

    from flashinfer.attention.prims_ts.variants.decode.kernel import (
        config as fmha_decode_config,
    )

    class _FourSmHardware:
        def get_device_multiprocessor_count(self) -> int:
            return 4

    monkeypatch.setattr(fmha_decode_config.utils, "HardwareInfo", _FourSmHardware)

    modes = tuple(
        decode_selection.select_auto_launch_mode(
            batch_size=1,
            num_heads_kv=1,
            seq_len_kv=seq_len_kv,
            tile_size_kv=tile_size_kv,
        )
        for seq_len_kv in (
            (threshold_tiles - 1) * tile_size_kv,
            (threshold_tiles - 1) * tile_size_kv + 1,
        )
    )
    assert modes == ("static", "gmem_reduction")


@pytest.mark.parametrize("seq_len_q", (3, 5, 17))
def test_attention_ts_decode_config_accepts_arbitrary_positive_q_length(
    seq_len_q: int,
):
    """The public fixed-Q geometry is not restricted to power-of-two lengths."""

    from cutlass import BFloat16
    from flashinfer.attention.prims_ts.variants.decode.kernel.selection import (
        make_decode_config,
    )

    cfg = make_decode_config(
        headdim=128,
        args={"fixed_seqlen": True},
        seq_len_q=seq_len_q,
        seq_len_kv=257,
        batch_size=1,
        num_heads_q=8,
        num_heads_kv=1,
        q_dtype=BFloat16,
        k_dtype=BFloat16,
        v_dtype=BFloat16,
        o_dtype=BFloat16,
        qkv_layout="pagedKv",
        num_tokens_per_page=32,
        mask_type="causal",
        auto_tuner=False,
    )
    assert cfg.max_seq_len_q == seq_len_q
    assert cfg.num_q_ctas == seq_len_q


@pytest.mark.parametrize(
    ("windowed", "splits", "capacity", "supported"),
    (
        pytest.param(False, 1, 1, True, id="direct"),
        pytest.param(True, 1, 1, True, id="windowed-direct"),
        pytest.param(False, 2, 2, True, id="split"),
        pytest.param(True, 2, 2, False, id="windowed-split"),
        pytest.param(False, 2, 1, False, id="insufficient-split-capacity"),
    ),
)
def test_attention_ts_decode_d192_keeps_split_contract(
    windowed, splits, capacity, supported
):
    """Validate explicit D192 launch modes before compiling a kernel."""
    options = dict(
        headdim=192,
        args={
            "use_keeps_mma_ab": True,
            "groups_tokens_heads_q": True,
            "tile_size_q": 64,
            "tile_size_kv": 128,
            "head_dim_per_stage_kv": 128,
            "num_insts_kv": 1,
            "o_stages": 1,
            "use_split_kv": splits > 1,
            "splits_kv": splits,
            "max_splits_kv": capacity,
        },
        seq_len_q=4,
        seq_len_kv=1024,
        batch_size=2,
        num_heads_q=8,
        num_heads_kv=1,
        q_dtype=BFloat16,
        k_dtype=BFloat16,
        v_dtype=BFloat16,
        o_dtype=BFloat16,
        qkv_layout="pagedKv",
        num_tokens_per_page=32,
        mask_type="causal",
        sliding_window_causal=windowed,
        attention_window_size=128 if windowed else 0,
        split_kv_mode="disabled",
        auto_tuner=False,
    )
    if supported:
        cfg = make_decode_config(**options)
        assert cfg.use_split_kv is (splits > 1)
    else:
        with pytest.raises(ValueError, match="grouped KeepsMmaAb"):
            make_decode_config(**options)


@pytest.mark.parametrize(
    ("num_heads_q", "num_heads_kv"),
    (
        pytest.param(0, 1, id="zero-q-heads"),
        pytest.param(1, 0, id="zero-kv-heads"),
    ),
)
def test_attention_ts_decode_config_requires_positive_head_counts(
    num_heads_q: int,
    num_heads_kv: int,
) -> None:
    """Reject non-positive head counts before automatic profile selection."""

    with pytest.raises(ValueError, match="head counts must be positive"):
        make_decode_config(
            headdim=128,
            seq_len_q=1,
            seq_len_kv=2048,
            batch_size=1,
            num_heads_q=num_heads_q,
            num_heads_kv=num_heads_kv,
            q_dtype=BFloat16,
            k_dtype=BFloat16,
            v_dtype=BFloat16,
            o_dtype=BFloat16,
            qkv_layout="pagedKv",
            num_tokens_per_page=16,
            auto_tuner=True,
        )


def _make_auto_kv_tile_config(monkeypatch, **overrides):
    """Resolve one automatic KV-tile candidate without compiling a kernel."""

    _patch_decode_config(
        monkeypatch,
        "select_auto_launch_mode",
        lambda **_kwargs: "static",
    )
    _patch_decode_config(
        monkeypatch,
        "get_max_active_clusters_for_cluster_size",
        lambda _cluster_size: 148,
    )
    kwargs = {
        "headdim": 128,
        "seq_len_q": 64,
        "seq_len_kv": 1024,
        "batch_size": 1,
        "num_heads_q": 32,
        "num_heads_kv": 32,
        "q_dtype": BFloat16,
        "k_dtype": BFloat16,
        "v_dtype": BFloat16,
        "o_dtype": BFloat16,
        "qkv_layout": "pagedKv",
        "num_tokens_per_page": 16,
        "mask_type": "dense",
        "auto_tuner": True,
    }
    return decode_selection.make_decode_config(**{**kwargs, **overrides})


def test_attention_ts_decode_cluster_preserves_resident_fanout(monkeypatch):
    """Physical split clusters must fit the policy's resident wave."""
    from contextlib import nullcontext

    _mock_decode_hardware(monkeypatch)
    monkeypatch.setattr(torch.cuda, "device", lambda *_a, **_k: nullcontext())
    _patch_decode_config(
        monkeypatch,
        "get_max_active_clusters_for_cluster_size",
        lambda size: 152 // size,
    )
    spec = resolve_decode_launch_spec.__wrapped__(
        0,
        32,
        16,
        1,
        128,
        64,
        8192,
        4,
        "float8_e4m3fn",
        "float8_e4m3fn",
        "float8_e4m3fn",
        "float16",
        "HND",
        "causal",
        False,
        -1,
    )
    cfg = spec.config
    q_tiles = fmha_decode_config.make_q_tile_geometry(
        rows_per_cta=cfg.tile_size_q,
        heads_q_per_kv=16,
        groups_tokens_heads_q=cfg.groups_tokens_heads_q,
    ).num_q_ctas(4)
    assert not cfg.use_cluster_smem_reduction or 32 * q_tiles <= 152 // cfg.splits_kv
    assert spec.requested_splits <= cfg.max_splits_kv


@pytest.mark.parametrize("dtype", (BFloat16, Float16))
def test_attention_ts_decode_auto_config_selects_kv256(monkeypatch, dtype):
    """A Q64 cost-model result promotes both qualified 16-bit dtypes."""

    dtype_args = {
        "seq_len_q": 64,
        "num_heads_q": 128,
        "num_heads_kv": 4,
        "q_dtype": dtype,
        "k_dtype": dtype,
        "v_dtype": dtype,
        "o_dtype": dtype,
        "num_tokens_per_page": 32,
        "mask_type": "causal",
    }
    cfg = _make_auto_kv_tile_config(monkeypatch, **dtype_args)
    explicit_kv = _make_auto_kv_tile_config(
        monkeypatch, **dtype_args, args={"tile_size_kv": 256}
    )
    explicit_reference = _make_auto_kv_tile_config(
        monkeypatch,
        **dtype_args,
        args={
            "use_keeps_mma_ab": True,
            "tile_size_q": 64,
            "tile_size_kv": 256,
            "groups_tokens_heads_q": True,
        },
    )

    assert cfg.use_keeps_mma_ab is True
    assert cfg.tile_size_q == 64
    assert cfg.tile_size_kv == 256
    assert cfg.groups_tokens_heads_q is True
    assert cfg.q_tokens_per_cta == 2
    register_cfg = replace(cfg, total_kv_tiles=32)
    assert register_cfg.softmax_task_num_registers == 152
    assert register_cfg.correction_task_num_registers == 152
    assert cfg == explicit_reference
    assert cfg == explicit_kv


@pytest.mark.parametrize(
    (
        "overrides",
        "expected_tile_size_q",
        "expected_tile_size_kv",
        "expected_keeps",
        "expected_splits",
        "expect_q_cost_model",
        "expected_events",
    ),
    (
        pytest.param(
            {
                "seq_len_q": 1,
                "num_heads_q": 32,
                "num_heads_kv": 4,
                "q_dtype": Float16,
                "k_dtype": Float16,
                "v_dtype": Float16,
                "o_dtype": Float16,
                "num_tokens_per_page": 32,
                "mask_type": "causal",
            },
            8,
            128,
            False,
            1,
            False,
            ("q", "kv", "launch"),
            id="sq1-bypasses-q-cost-and-keeps-kv128",
        ),
        pytest.param(
            {
                "seq_len_q": 64,
                "num_heads_q": 128,
                "num_heads_kv": 4,
                "num_tokens_per_page": 32,
                "mask_type": "causal",
            },
            64,
            256,
            True,
            1,
            True,
            ("q", "kv", "launch"),
            id="q-cost-selects-q64-before-kv256",
        ),
        pytest.param(
            {
                "seq_len_q": 8,
                "num_heads_q": 32,
                "num_heads_kv": 1,
                "args": {"use_variable_seqlens_q": True},
            },
            32,
            128,
            False,
            2,
            True,
            ("q", "kv"),
            id="variable-q",
        ),
        pytest.param(
            {
                "seq_len_q": 1,
                "num_heads_q": 64,
                "num_heads_kv": 4,
                "q_dtype": Float16,
                "k_dtype": Float16,
                "v_dtype": Float16,
                "o_dtype": Float16,
                "num_tokens_per_page": 32,
                "mask_type": "causal",
            },
            16,
            128,
            False,
            1,
            False,
            ("q", "kv", "launch"),
            id="sq1-ratio16-bypasses-q-cost-and-keeps-kv128",
        ),
        pytest.param(
            {
                "headdim": 256,
                "seq_len_q": 2,
                "seq_len_kv": 512,
                "num_heads_q": 16,
                "num_heads_kv": 1,
                "q_dtype": Float8E4M3FN,
                "k_dtype": Float8E4M3FN,
                "v_dtype": Float8E4M3FN,
                "o_dtype": Float16,
                "num_tokens_per_page": 32,
                "mask_type": "causal",
            },
            64,
            128,
            True,
            2,
            True,
            ("q", "kv"),
            id="d256-cost-uses-finalized-one-inst-profile",
        ),
        pytest.param(
            {
                "seq_len_q": 1,
                "num_heads_q": 32,
                "num_heads_kv": 4,
                "args": {
                    "use_keeps_mma_ab": True,
                    "tile_size_q": 64,
                    "tile_size_kv": 256,
                    "groups_tokens_heads_q": True,
                },
            },
            64,
            256,
            True,
            1,
            False,
            ("q", "kv", "launch"),
            id="explicit-kv256",
        ),
    ),
)
def test_attention_ts_decode_auto_kv_tile_policy(
    monkeypatch,
    overrides: dict[str, object],
    expected_tile_size_q: int,
    expected_tile_size_kv: int,
    expected_keeps: bool,
    expected_splits: int,
    expect_q_cost_model: bool,
    expected_events: tuple[str, ...],
) -> None:
    """Cover KV/Q composition at utilization and compatibility boundaries."""

    events = []
    launch_kv_tiles = []
    launch_persistent_flags = []
    q_cost_kv_tiles = []
    grouped_q_selections = []
    original_q_selector = decode_selection.apply_auto_grouped_q_mma_config
    original_kv_promoter = decode_selection.try_apply_auto_kv256_profile
    original_launch_selector = decode_selection.apply_auto_launch_mode
    original_make_q_recipe = decode_selection.make_grouped_q_launch_candidate

    def _spy_q_selector(*args, **kwargs):
        events.append("q")
        selected = original_q_selector(*args, **kwargs)
        grouped_q_selections.append(selected)
        return selected

    def _spy_kv_promoter(*args, **kwargs):
        # Record final materialization, excluding eligibility probes during Q search.
        if grouped_q_selections:
            events.append("kv")
        return original_kv_promoter(*args, **kwargs)

    def _spy_make_q_recipe(*args, **kwargs):
        q_cost_kv_tiles.append(kwargs["tile_size_kv"])
        return original_make_q_recipe(*args, **kwargs)

    def _spy_launch_selector(*args, **kwargs):
        events.append("launch")
        launch_kv_tiles.append(args[0].tile_size_kv)
        launch_persistent_flags.append(args[0].use_persistent_scheduler)
        return original_launch_selector(*args, **kwargs)

    _patch_decode_config(
        monkeypatch,
        "apply_auto_grouped_q_mma_config",
        _spy_q_selector,
    )
    _patch_decode_config(
        monkeypatch,
        "try_apply_auto_kv256_profile",
        _spy_kv_promoter,
    )
    _patch_decode_config(
        monkeypatch,
        "make_grouped_q_launch_candidate",
        _spy_make_q_recipe,
    )
    _patch_decode_config(
        monkeypatch,
        "apply_auto_launch_mode",
        _spy_launch_selector,
    )
    cfg = _make_auto_kv_tile_config(monkeypatch, **overrides)

    assert cfg.tile_size_q == expected_tile_size_q
    assert cfg.tile_size_kv == expected_tile_size_kv
    assert cfg.use_keeps_mma_ab is expected_keeps
    assert cfg.splits_kv == expected_splits
    assert len(grouped_q_selections) == 1
    assert (grouped_q_selections[0] is not None) is expect_q_cost_model
    assert bool(q_cost_kv_tiles) is expect_q_cost_model
    assert set(q_cost_kv_tiles) <= {128}
    assert tuple(events) == expected_events
    expected_launch_kv_tiles = (
        (expected_tile_size_kv,) if "launch" in expected_events else ()
    )
    assert tuple(launch_kv_tiles) == expected_launch_kv_tiles
    assert tuple(launch_persistent_flags) == (False,) * len(expected_launch_kv_tiles)


def test_attention_ts_decode_auto_config_selection_is_device_agnostic(monkeypatch):
    """Kernel config selection relies on the public wrapper's device guard."""

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    cfg = _make_auto_kv_tile_config(
        monkeypatch,
        seq_len_q=64,
        num_heads_q=128,
        num_heads_kv=4,
        num_tokens_per_page=32,
        mask_type="causal",
    )

    assert cfg.tile_size_kv == 256


def test_attention_ts_decode_split_work_floor_is_explicit() -> None:
    """Specialized bounded routes may lower the dense split-work floor."""

    from flashinfer.attention.prims_ts.variants.decode.kernel.selection import (
        select_splits_kv,
    )

    inputs = {
        "seq_len_kv": 2051,
        "batch_size": 1,
        "num_heads_kv": 1,
        "tile_size_kv": 128,
        "num_insts_kv": 2,
        "service_capacity": 152,
        "max_splits_kv": 8,
    }
    assert select_splits_kv(**inputs) == 5
    assert select_splits_kv(**inputs, min_loop_iters_per_split=1) == 8
    with pytest.raises(ValueError, match="min_loop_iters_per_split must be positive"):
        select_splits_kv(**inputs, min_loop_iters_per_split=0)


@pytest.mark.parametrize(
    "controls",
    (
        {"split_kv_mode": "gmem_reduction"},
        {"splits_kv": 4},
        {"args": {"use_split_kv": True, "splits_kv": 4}},
    ),
)
def test_fmha_split_control_rejects_conflicting_explicit_requests(controls):
    with pytest.raises(ValueError, match="split_kv=False conflicts"):
        make_decode_config(split_kv=False, **controls)


@_REQUIRES_BLACKWELL_PRIMTS_GPU
@pytest.mark.parametrize("dtype", (torch.bfloat16,))
@pytest.mark.parametrize("packed", (False, True), ids=("fixed", "packed"))
@pytest.mark.parametrize("split_kv", (False, True), ids=("no-split", "split"))
def test_dense_split_control_graph_and_workspace(dtype, packed, split_kv):
    torch.manual_seed(5914)
    batch, sq, hq, dim, page, context = 2, 4, 16, 128, 32, 8192
    lengths_q = [4, 3] if packed else [4, 4]
    offsets = (
        torch.tensor([0, 4, sum(lengths_q)], device="cuda", dtype=torch.int32)
        if packed
        else None
    )
    query_shape = (sum(lengths_q), hq, dim) if packed else (batch, sq, hq, dim)
    query = torch.randn(query_shape, device="cuda", dtype=dtype) * 0.25
    k = (
        torch.randn(batch * context // page, 1, page, dim, device="cuda", dtype=dtype)
        * 0.25
    )
    v = torch.randn_like(k)
    table = torch.randperm(k.shape[0], device="cuda", dtype=torch.int32).reshape(
        batch, -1
    )
    lengths = torch.tensor([8192, 4096], device="cuda", dtype=torch.int32)
    out = torch.empty_like(query)
    byte_count = get_prims_ts_batch_decode_workspace_size(
        batch,
        hq,
        1,
        dim,
        page,
        context,
        seq_len_q=sq,
        qo_indptr=offsets,
        max_q_len=sq if packed else None,
        q_dtype=dtype,
        out_dtype=dtype,
        mask_type="causal",
        device=query.device,
        split_kv=split_kv,
    )
    workspace = torch.empty(byte_count, device="cuda", dtype=torch.uint8)
    wrapper = BatchDecodePagedTSWrapper()
    wrapper.plan(
        query.device,
        batch,
        hq,
        1,
        dim,
        page,
        context,
        packed_query=packed,
        q_dtype=dtype,
        out_dtype=dtype,
        mask_type="causal",
        workspace_buffer=workspace,
        split_kv=split_kv,
        max_q_len=sq,
    )
    if not split_kv:
        assert not dict(wrapper.policy)["use_split_kv"]

    from flashinfer.fi_trace import fi_trace

    trace = fi_trace(
        wrapper.run,
        q=query,
        paged_kv_cache=(k, v),
        seq_lens_kv=lengths,
        block_tables=table,
        qo_indptr=offsets,
        out=out,
    )
    assert trace["axes"]["split_kv_allowed"]["value"] == int(split_kv)

    def run():
        wrapper.run(
            query, (k, v), lengths, table, qo_indptr=offsets, out=out, validate=False
        )

    def check():
        first = 0
        for request, q_len in enumerate(lengths_q):
            visible = int(lengths[request])
            tokens = torch.arange(visible, device="cuda")
            physical = table[request, tokens // page].long()
            keys, values = (
                k[physical, 0, tokens % page].float(),
                v[physical, 0, tokens % page].float(),
            )
            for local_q in range(q_len):
                end = visible - q_len + local_q + 1
                actual_q = query[first + local_q] if packed else query[request, local_q]
                expected = (actual_q.float() @ keys[:end].T * dim**-0.5).softmax(
                    -1
                ) @ values[:end]
                actual = out[first + local_q] if packed else out[request, local_q]
                torch.testing.assert_close(
                    actual.float(), expected, rtol=0.02, atol=0.01
                )
            first += q_len

    run()
    check()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for current_lengths in ([15, 7], [8192, 4096]):
        lengths.copy_(torch.tensor(current_lengths, device="cuda", dtype=torch.int32))
        out.fill_(torch.nan)
        graph.replay()
        check()


def test_attention_ts_decode_public_sq1_head_band_stays_kv128(monkeypatch) -> None:
    """Keep the legacy public Q8 override outside KV256 selection."""
    _mock_decode_hardware(monkeypatch)

    from contextlib import nullcontext

    _patch_decode_config(
        monkeypatch,
        "select_auto_launch_mode",
        lambda **_kwargs: "gmem_reduction",
    )
    _patch_decode_config(
        monkeypatch,
        "select_splits_kv",
        lambda **_kwargs: 4,
    )
    _patch_decode_config(
        monkeypatch,
        "get_max_active_clusters_for_cluster_size",
        lambda cluster_size: 148 // cluster_size,
    )
    make_config_calls = []
    kv_q_candidates = []
    original_make_decode_config = decode_selection.make_decode_config
    original_kv_promoter = decode_selection.try_apply_auto_kv256_profile

    def _record_make_decode_config(*args, **kwargs):
        cfg = original_make_decode_config(*args, **kwargs)
        make_config_calls.append(cfg)
        return cfg

    def _record_kv_promoter(*args, q_candidate, **kwargs):
        kv_q_candidates.append(q_candidate)
        return original_kv_promoter(*args, q_candidate=q_candidate, **kwargs)

    _patch_decode_config(
        monkeypatch,
        "make_decode_config",
        _record_make_decode_config,
    )
    _patch_decode_config(
        monkeypatch,
        "try_apply_auto_kv256_profile",
        _record_kv_promoter,
    )
    monkeypatch.setattr(torch.cuda, "device", lambda *_args, **_kwargs: nullcontext())
    decode_launch.resolve_decode_launch_spec.cache_clear()
    try:
        public_spec = decode_launch.resolve_decode_launch_spec(
            0,
            1,
            16,
            1,
            128,
            32,
            2048,
            1,
            "float16",
            "float16",
            "float16",
            "float16",
            "HND",
            "causal",
            False,
            -1,
        )
    finally:
        decode_launch.resolve_decode_launch_spec.cache_clear()

    assert len(make_config_calls) == 2
    grouped_cfg, head_band_cfg = make_config_calls
    assert grouped_cfg.tile_size_q == 16
    assert grouped_cfg.groups_tokens_heads_q is True
    assert grouped_cfg.tile_size_kv == 128
    assert head_band_cfg.tile_size_q == 8
    assert head_band_cfg.groups_tokens_heads_q is False
    assert head_band_cfg.tile_size_kv == 128
    assert kv_q_candidates == [None, None]
    assert public_spec.config.tile_size_q == 8
    assert public_spec.config.groups_tokens_heads_q is False
    assert public_spec.config.tile_size_kv == 128


def _resolve_q_token_kv_block_sparse_policy_for_test(
    monkeypatch,
    *,
    batch_size: int = 16,
    num_qo_heads: int = 12,
    num_kv_heads: int = 1,
    group_size: int = 4,
    max_kv_len: int = 2051,
    qkv_dtype: str = "bfloat16",
    out_dtype: str = "bfloat16",
    kv_dtype: str | None = None,
    packed_query: bool = False,
    head_dim: int = 256,
    page_size: int = 4,
    mask_type: str = "causal",
    window_left: int = -1,
    split_kv: bool = True,
):
    """Resolve QToken-KvBlock-Sparse-Attention policy without requiring a CUDA device in host tests.

    ``kv_dtype`` overrides the K/V storage dtype key (``qkv_dtype`` names Q
    and, by default, K/V).
    """

    from contextlib import nullcontext

    if kv_dtype is None:
        kv_dtype = qkv_dtype
    _patch_decode_config(
        monkeypatch,
        "get_max_active_clusters_for_cluster_size",
        lambda cluster_size: 148 // cluster_size,
    )
    monkeypatch.setattr(torch.cuda, "device", lambda *_args, **_kwargs: nullcontext())
    decode_launch.resolve_decode_launch_spec.cache_clear()
    try:
        return decode_launch.resolve_decode_launch_spec(
            0,
            batch_size,
            num_qo_heads,
            num_kv_heads,
            head_dim,
            page_size,
            max_kv_len,
            group_size,
            qkv_dtype,
            kv_dtype,
            kv_dtype,
            out_dtype,
            "HND",
            mask_type,
            packed_query,
            window_left,
            16,
            True,
            split_kv=split_kv,
        )
    finally:
        decode_launch.resolve_decode_launch_spec.cache_clear()


@pytest.mark.parametrize(
    (
        "batch_size",
        "num_qo_heads",
        "group_size",
        "max_kv_len",
        "qkv_dtype",
        "out_dtype",
        "packed_query",
        "split_kv",
    ),
    (
        (16, 6, 1, 2051, "bfloat16", "bfloat16", False, True),
        (16, 12, 4, 2051, "bfloat16", "bfloat16", False, True),
        (128, 12, 2, 8208, "bfloat16", "bfloat16", True, False),
        (1024, 12, 8, 16416, "float8_e4m3fn", "bfloat16", True, False),
    ),
)
def test_attention_ts_decode_q_token_kv_block_sparse_policy_is_structural(
    monkeypatch,
    batch_size: int,
    num_qo_heads: int,
    group_size: int,
    max_kv_len: int,
    qkv_dtype: str,
    out_dtype: str,
    packed_query: bool,
    split_kv: bool,
) -> None:
    """Fixed G must fit Q capacity, useful KV work, and one split service wave."""
    _mock_decode_hardware(monkeypatch)
    from flashinfer.attention.prims_ts.variants.q_token_kv_block_sparse_metadata.selection import (
        MAX_SPLITS_KV,
    )
    from flashinfer.attention.prims_ts.variants.decode.kernel.device.constants import (
        MIN_LOOP_ITERS_PER_SPLIT,
    )

    spec = _resolve_q_token_kv_block_sparse_policy_for_test(
        monkeypatch,
        batch_size=batch_size,
        num_qo_heads=num_qo_heads,
        group_size=group_size,
        max_kv_len=max_kv_len,
        qkv_dtype=qkv_dtype,
        out_dtype=out_dtype,
        packed_query=packed_query,
        split_kv=split_kv,
    )
    cfg = spec.config
    group_rows = num_qo_heads * group_size  # This cohort has one KV head.

    assert cfg.use_q_token_kv_block_sparse_route and cfg.groups_tokens_heads_q
    assert cfg.q_tokens_per_cta >= group_size
    assert group_rows <= cfg.tile_size_q <= 128
    assert cfg.tile_size_kv == 128
    assert cfg.use_variable_seqlens_q is packed_query
    assert cfg.use_split_kv is (cfg.splits_kv > 1)
    if not split_kv:
        assert cfg.splits_kv == 1
    iteration_tokens = cfg.tile_size_kv * cfg.num_insts_kv
    work_bound = max(
        1,
        max_kv_len // iteration_tokens
        if group_size == 1
        else math.ceil(max_kv_len / (iteration_tokens * MIN_LOOP_ITERS_PER_SPLIT)),
    )
    assert cfg.splits_kv <= min(MAX_SPLITS_KV, work_bound, max(148 // batch_size, 1))
    expected_partial_o_shape = (
        (batch_size, 1, cfg.splits_kv, group_rows, 256)
        if cfg.use_split_kv
        else (1, 1, 1, 1, 1)
    )
    assert spec.scratch_shapes[0] == expected_partial_o_shape


@pytest.mark.parametrize(
    ("overrides", "message"),
    (
        pytest.param(
            {"group_size": 9},
            "group_size must be one of",
            id="unsupported-group",
        ),
        pytest.param(
            {"group_size": 8, "num_qo_heads": 24},
            "exceeds the TileQ128/head capacity",
            id="group-exceeds-tileq128",
        ),
        pytest.param(
            {"mask_type": "dense"},
            "causal non-windowed mask",
            id="dense-mask",
        ),
        pytest.param(
            {"window_left": 128},
            "causal non-windowed mask",
            id="sliding-window",
        ),
        pytest.param(
            {"page_size": 2},
            "supported sparse-fragment size",
            id="unsupported-fragment",
        ),
        pytest.param(
            {"head_dim": 32},
            "head_dim in",
            id="unsupported-dimension",
        ),
        pytest.param(
            {"qkv_dtype": "float16", "out_dtype": "bfloat16"},
            "matching output",
            id="mismatched-output-dtype",
        ),
        pytest.param(
            {
                "qkv_dtype": "float16",
                "kv_dtype": "float8_e4m3fn",
                "out_dtype": "float16",
            },
            "BF16 Q with FP8 E4M3 K/V",
            id="fp16-q-fp8-kv",
        ),
        pytest.param(
            {
                "qkv_dtype": "bfloat16",
                "kv_dtype": "float8_e4m3fn",
                "out_dtype": "float16",
            },
            "BF16 Q with FP8 E4M3 K/V",
            id="bf16-q-fp8-kv-fp16-out",
        ),
        pytest.param(
            {"qkv_dtype": "float8_e4m3fn", "kv_dtype": "bfloat16"},
            "BF16 Q with FP8 E4M3 K/V",
            id="fp8-q-bf16-kv",
        ),
        pytest.param(
            {"qkv_dtype": "bfloat16", "kv_dtype": "float8_e4m3fn", "head_dim": 128},
            "only with head_dim=256",
            id="fp8-kv-d128",
        ),
        pytest.param(
            {
                "qkv_dtype": "bfloat16",
                "kv_dtype": "float8_e4m3fn",
                "packed_query": True,
            },
            "only for fixed queries with at most 64 Q rows",
            id="fp8-kv-packed",
        ),
        pytest.param(
            {
                "qkv_dtype": "bfloat16",
                "kv_dtype": "float8_e4m3fn",
                "num_qo_heads": 65,
                "num_kv_heads": 1,
                "group_size": 1,
            },
            "at most 64 Q rows per KV head",
            id="fp8-kv-65-rows",
        ),
    ),
)
def test_attention_ts_decode_q_token_kv_block_sparse_rejects_unsupported_contracts(
    monkeypatch,
    overrides: dict[str, object],
    message: str,
) -> None:
    """Reject QToken-KvBlock-Sparse-Attention inputs outside the deliberately narrow public contract."""
    _mock_decode_hardware(monkeypatch)

    with pytest.raises(ValueError, match=message):
        _resolve_q_token_kv_block_sparse_policy_for_test(monkeypatch, **overrides)


@pytest.mark.parametrize(
    (
        "batch_size",
        "num_qo_heads",
        "num_kv_heads",
        "expected_splits",
        "expected_persistent",
    ),
    (
        (64, 3, 1, 2, False),
        (128, 12, 1, 1, False),
        (256, 6, 1, 1, True),
        (64, 24, 2, 1, False),
        # 32 and 64 Q rows per KV head fill the Q64 tile; 65 and more are refused.
        (16, 32, 1, 9, False),
        (8, 64, 1, 16, False),
    ),
)
def test_attention_ts_decode_q_token_kv_block_sparse_fp8_kv_bf16_q_takes_keeps_transform(
    monkeypatch,
    batch_size: int,
    num_qo_heads: int,
    num_kv_heads: int,
    expected_splits: int,
    expected_persistent: bool,
) -> None:
    """BF16 Q over E4M3 K/V resolves to the one-instance Keeps band transform.

    The raw E4M3 ring stages 128-channel bands (16 KB), TransformKvTask expands
    each into one BF16 D128-band ring stage, and both MMAs run BF16 with FP32
    accumulation (the BF16 route's arithmetic on the exactly expanded cache).
    """
    _mock_decode_hardware(monkeypatch)

    spec = _resolve_q_token_kv_block_sparse_policy_for_test(
        monkeypatch,
        batch_size=batch_size,
        num_qo_heads=num_qo_heads,
        num_kv_heads=num_kv_heads,
        group_size=1,
        max_kv_len=2051,
        qkv_dtype="bfloat16",
        kv_dtype="float8_e4m3fn",
        out_dtype="bfloat16",
        page_size=4,
        split_kv=True,
    )
    cfg = spec.config
    assert cfg.use_q_token_kv_block_sparse_route and cfg.use_keeps_mma_ab
    assert cfg.tile_size_q == 64 and cfg.tile_size_kv == 128
    assert cfg.num_insts_kv == 1 and cfg.o_stages == 1
    assert cfg.use_transform_kv and cfg.use_fp8_kv and not cfg.use_nvfp4_kv
    assert cfg.uses_keeps_transformed_kv and not cfg.store_transformed_kv_in_tmem
    assert not cfg.uses_nvfp4_raw_register_capture
    assert cfg.qk_dtype == cfg.pv_dtype == cutlass.BFloat16
    assert cfg.head_dim_per_stage_kv == 128 and cfg.raw_kv_head_dim_stage == 128
    assert cfg.num_raw_kv_head_dim_stages == cfg.num_head_dim_stages_kv == 2
    assert cfg.smem_kv_tile_bytes == 128 * 128
    assert cfg.smem_transformed_kv_tile_bytes == 128 * 128 * 2
    assert cfg.transformed_kv_stages == 2 and cfg.kv_stages == 3
    assert cfg.transform_kv_warp_idx == 16 and cfg.transform_kv_num_warps == 8
    assert cfg.load_warp_idx == 8 and cfg.load_num_warps == 4
    assert cfg.splits_kv == expected_splits
    assert cfg.use_persistent_scheduler is expected_persistent
    # The rings have the plain BF16 D128-band Keeps geometry.
    ring_cfg = cfg.keeps_transformed_kv_ring_cfg
    assert ring_cfg.k_dtype == ring_cfg.v_dtype == cutlass.BFloat16
    assert ring_cfg.smem_k_tile_bytes == 128 * 128 * 2


def test_attention_ts_decode_fixed_storage_subpages_do_not_infer_q_token_kv_block_sparse(
    monkeypatch,
) -> None:
    """Keep generic fixed multi-Q tables on the storage-subpage route."""
    _mock_decode_hardware(monkeypatch)

    from contextlib import nullcontext

    from flashinfer.attention.prims_ts.variants.decode.kernel import (
        config as fmha_decode_config,
    )

    _patch_decode_config(
        monkeypatch,
        "get_max_active_clusters_for_cluster_size",
        lambda cluster_size: 148 // cluster_size,
    )

    class _B200Hardware:
        def get_device_multiprocessor_count(self) -> int:
            return 148

    monkeypatch.setattr(fmha_decode_config.utils, "HardwareInfo", _B200Hardware)
    monkeypatch.setattr(torch.cuda, "device", lambda *_args, **_kwargs: nullcontext())
    decode_launch.resolve_decode_launch_spec.cache_clear()
    try:
        spec = decode_launch.resolve_decode_launch_spec(
            0,
            1,
            12,
            1,
            256,
            4,
            35,
            4,
            "bfloat16",
            "bfloat16",
            "bfloat16",
            "bfloat16",
            "HND",
            "causal",
            False,
            -1,
            16,
        )
    finally:
        decode_launch.resolve_decode_launch_spec.cache_clear()

    assert spec.config.has_storage_subpages
    assert not spec.config.uses_scattered_page_route
    assert not spec.config.use_q_token_kv_block_sparse_route
    assert not spec.config.uses_q_token_kv_block_sparse_page_route
    assert not spec.config.uses_q_token_kv_block_sparse_page_membership


def test_attention_ts_decode_public_head_band_does_not_reduce_kv_fanout(
    monkeypatch,
) -> None:
    """Keep grouped Q when extra head-band CTAs would reduce KV fanout."""
    _mock_decode_hardware(monkeypatch)

    from contextlib import nullcontext

    from flashinfer.attention.prims_ts.variants.decode.kernel import (
        config as fmha_decode_config,
    )

    _patch_decode_config(
        monkeypatch,
        "get_max_active_clusters_for_cluster_size",
        lambda cluster_size: 148 // cluster_size,
    )

    class _B200Hardware:
        def get_device_multiprocessor_count(self) -> int:
            return 148

    monkeypatch.setattr(fmha_decode_config.utils, "HardwareInfo", _B200Hardware)
    monkeypatch.setattr(torch.cuda, "device", lambda *_args, **_kwargs: nullcontext())
    decode_launch.resolve_decode_launch_spec.cache_clear()
    try:
        spec = decode_launch.resolve_decode_launch_spec(
            0,
            3,
            32,
            1,
            128,
            32,
            8192,
            1,
            "float16",
            "float16",
            "float16",
            "float16",
            "HND",
            "causal",
            False,
            -1,
        )
    finally:
        decode_launch.resolve_decode_launch_spec.cache_clear()

    cfg = spec.config

    assert cfg.tile_size_q == 32
    assert cfg.groups_tokens_heads_q is True
    assert cfg.tile_size_kv == 128
    assert cfg.use_split_kv is True
    assert cfg.splits_kv == 16
    assert cfg.max_splits_kv == 16
    assert cfg.use_cluster_smem_reduction is True
    assert cfg.use_separate_reduction_kernel is False
    assert cfg.use_persistent_scheduler is False


def test_attention_ts_decode_split_workspace_is_plan_invariant(monkeypatch) -> None:
    """Plans bound to one buffer share counters placed after every partial."""
    _mock_decode_hardware(monkeypatch)

    from contextlib import nullcontext

    from flashinfer.attention.prims_ts.variants import decode as decode_module

    sm_count = 152
    _patch_decode_config(
        monkeypatch,
        "get_max_active_clusters_for_cluster_size",
        lambda cluster_size: sm_count // cluster_size,
    )
    monkeypatch.setattr(torch.cuda, "device", lambda *_args, **_kwargs: nullcontext())
    decode_launch.resolve_decode_launch_spec.cache_clear()
    specs = []
    try:
        # Fused, separate and cluster splits of several fanouts, then no split.
        for seq_len_q in (2, 4):
            for batch_size in (1, 2, 3, 4, 5, 8, 26, 39):
                spec = decode_launch.resolve_decode_launch_spec(
                    0,
                    batch_size,
                    16,
                    2,
                    128,
                    32,
                    131072,
                    seq_len_q,
                    "float16",
                    "float16",
                    "float16",
                    "float16",
                    "HND",
                    "causal",
                    False,
                    -1,
                )
                if spec.config.uses_compact_split_grid:
                    assert spec.scratch_shapes[0] == (
                        batch_size * 2 * spec.requested_splits,
                        8 * seq_len_q,
                        128,
                    )
                specs.append(spec)
        # FP8 page-4 subpage plans always split with the separate reducer;
        # standalone reducers never touch split_kv_counter, so batch 160 / Hkv 2
        # keeps counter_shape=(1, 1, 1) and the same tail layout as other plans.
        fp8_subpage_spec = decode_launch.resolve_decode_launch_spec(
            0,
            160,
            16,
            2,
            128,
            4,
            4096,
            1,
            "float8_e4m3fn",
            "float8_e4m3fn",
            "float8_e4m3fn",
            "bfloat16",
            "HND",
            "causal",
            False,
            -1,
            16,
        )
        assert fp8_subpage_spec.config.use_separate_reduction_kernel
        assert fp8_subpage_spec.scratch_shapes[2] == (1, 1, 1)
        specs.append(fp8_subpage_spec)
        assert (
            decode_module.get_prims_ts_batch_decode_workspace_size(
                batch_size=160,
                num_qo_heads=16,
                num_kv_heads=2,
                head_dim=128,
                page_size=4,
                max_kv_len=4096,
                q_dtype=torch.float8_e4m3fn,
                kv_dtype=torch.float8_e4m3fn,
                out_dtype=torch.bfloat16,
                mask_type="causal",
                storage_page_size=16,
                device=0,
            )
            > 0
        )
    finally:
        decode_launch.resolve_decode_launch_spec.cache_clear()
    assert specs
    compact_fanouts = {
        spec.requested_splits for spec in specs if spec.config.uses_compact_split_grid
    }
    assert len(compact_fanouts) > 1

    layouts = [
        decode_launch.make_decode_workspace_layout(
            spec.scratch_shapes,
            torch.bfloat16 if spec is fp8_subpage_spec else torch.float16,
            use_separate_reduction_kernel=spec.config.use_separate_reduction_kernel,
            use_split_kv=spec.config.use_split_kv,
            scratch_reserve=spec.scratch_reserve,
        )
        for spec in specs
    ]
    buffer = torch.full(
        (max(layout.total_bytes for layout in layouts),), 0x5A, dtype=torch.uint8
    )
    views = [decode_launch.bind_decode_workspace(buffer, layout) for layout in layouts]
    assert len({view.cu_seqlens_q.data_ptr() for view in views}) == 1
    assert len({view.attention_sinks.data_ptr() for view in views}) == 1
    assert len({view.split_kv_counter.data_ptr() for view in views}) == 1
    assert len({view.route_order_counter.data_ptr() for view in views}) == 1
    state_slices = [
        decode_launch.decode_workspace_state_slice(buffer, layout) for layout in layouts
    ]
    assert len({(s.data_ptr(), s.numel()) for s in state_slices}) == 1
    state_slices[0].zero_()
    for view in views:
        for state_tensor in (
            view.cu_seqlens_q,
            view.attention_sinks,
            view.split_kv_counter,
            view.route_order_counter,
        ):
            assert not torch.any(state_tensor)
    state_begin = min(
        tensor.data_ptr()
        for view in views
        for tensor in (
            view.split_kv_counter,
            view.cu_seqlens_q,
            view.attention_sinks,
            view.route_order_counter,
        )
    )
    for view in views:
        for partial in (view.partial_o, view.partial_stats):
            assert partial.data_ptr() + partial.nbytes <= state_begin


@_REQUIRES_BLACKWELL_PRIMTS_GPU
def test_attention_ts_decode_plans_share_one_zeroed_workspace():
    """Split plans of different fanouts alternate on one zeroed buffer."""
    torch.manual_seed(8078)
    heads_q, heads_kv, dim, page, context, seq_len_q = 8, 1, 64, 32, 131072, 2
    dtype = torch.bfloat16
    pages = context // page
    k = torch.randn(pages, heads_kv, page, dim, device="cuda", dtype=dtype) * 0.25
    v = torch.randn_like(k)
    # Fused (32 and 24 splits) and separate-reducer (32 and 18 splits) plans
    # on 148-SM parts.
    batches = (1, 3, 4, 8)
    workspace = torch.zeros(
        max(
            get_prims_ts_batch_decode_workspace_size(
                batch,
                heads_q,
                heads_kv,
                dim,
                page,
                context,
                seq_len_q=seq_len_q,
                q_dtype=dtype,
                out_dtype=dtype,
                mask_type="causal",
                device="cuda",
            )
            for batch in batches
        ),
        device="cuda",
        dtype=torch.uint8,
    )
    plans = []
    for batch in batches:
        query = torch.randn(batch, seq_len_q, heads_q, dim, device="cuda", dtype=dtype)
        table = torch.stack(
            [
                torch.randperm(pages, device="cuda", dtype=torch.int32)
                for _ in range(batch)
            ]
        )
        lengths = torch.randint(
            context // 2, context + 1, (batch,), device="cuda", dtype=torch.int32
        )
        shared, private = BatchDecodePagedTSWrapper(), BatchDecodePagedTSWrapper()
        for wrapper, buffer in ((shared, workspace), (private, None)):
            wrapper.plan(
                torch.device("cuda"),
                batch,
                heads_q,
                heads_kv,
                dim,
                page,
                context,
                max_q_len=seq_len_q,
                q_dtype=dtype,
                out_dtype=dtype,
                mask_type="causal",
                workspace_buffer=buffer,
            )
        expected = private.run(query, (k, v), lengths, table)
        plans.append((shared, (query, (k, v), lengths, table), expected))
    assert len({dict(plan[0].policy)["splits_kv"] for plan in plans}) > 1

    for index in (0, 1, 0, 2, 3, 2, 1, 3, 0):
        shared, args, expected = plans[index]
        assert torch.equal(shared.run(*args), expected)
    torch.cuda.synchronize()
    for shared, _, _ in plans:
        assert not torch.any(shared.plan_state.workspace.split_kv_counter)


def test_attention_ts_decode_explicit_kv_does_not_change_sq1_q_policy(
    monkeypatch,
) -> None:
    """Keep explicit KV materialization independent of the SQ1 Q policy."""

    _patch_decode_config(
        monkeypatch,
        "select_auto_launch_mode",
        lambda **_kwargs: "static",
    )
    _patch_decode_config(
        monkeypatch,
        "get_max_active_clusters_for_cluster_size",
        lambda cluster_size: 148 // cluster_size,
    )
    common = dict(
        headdim=64,
        seq_len_q=1,
        seq_len_kv=1024,
        batch_size=1,
        num_heads_q=16,
        num_heads_kv=1,
        q_dtype=Float16,
        k_dtype=Float16,
        v_dtype=Float16,
        o_dtype=Float16,
        qkv_layout="pagedKv",
        num_tokens_per_page=16,
        mask_type="dense",
        auto_tuner=True,
    )
    implicit = decode_selection.make_decode_config(**common)
    explicit = decode_selection.make_decode_config(
        **common,
        args={"tile_size_kv": 128},
    )

    assert implicit.tile_size_q == explicit.tile_size_q == 16
    assert implicit.groups_tokens_heads_q is explicit.groups_tokens_heads_q is True
    assert implicit.tile_size_kv == explicit.tile_size_kv == 128


@pytest.mark.parametrize(
    (
        "q_dtype",
        "k_dtype",
        "v_dtype",
        "pv_dtype",
        "qk_step",
        "pv_step",
        "p_bytes",
        "p_regs",
    ),
    (
        pytest.param(Float16, Float16, Float16, Float16, 16, 16, 2048, 4, id="fp16"),
        pytest.param(
            BFloat16, BFloat16, BFloat16, BFloat16, 16, 16, 2048, 4, id="bf16"
        ),
        pytest.param(
            Float8E4M3FN,
            Float8E4M3FN,
            Float8E4M3FN,
            Float8E4M3FN,
            32,
            32,
            1024,
            2,
            id="fp8",
        ),
        pytest.param(
            BFloat16,
            Float8E4M3FN,
            Float8E4M3FN,
            BFloat16,
            16,
            16,
            2048,
            4,
            id="bf16q-fp8kv",
        ),
        pytest.param(
            BFloat16,
            Float4E2M1FN,
            Float4E2M1FN,
            BFloat16,
            16,
            16,
            2048,
            4,
            id="bf16q-nvfp4kv",
        ),
        pytest.param(
            Float8E4M3FN,
            Float4E2M1FN,
            Float4E2M1FN,
            Float8E4M3FN,
            32,
            32,
            1024,
            2,
            id="fp8q-nvfp4kv",
        ),
        pytest.param(
            BFloat16,
            BFloat16,
            Float8E4M3FN,
            Float8E4M3FN,
            16,
            32,
            1024,
            2,
            id="bf16qk-fp8v",
        ),
    ),
)
def test_attention_ts_decode_effective_mma_precision(
    q_dtype, k_dtype, v_dtype, pv_dtype, qk_step, pv_step, p_bytes, p_regs
):
    """KV storage width must not select transformed MMA or P precision."""
    from cutlass.experimental import primitives as prims
    from flashinfer.attention.prims_ts.variants.decode.kernel.device.mma_kinds import (
        mma_k_step_pv,
        mma_k_step_qk,
        mma_kind_for_pv,
        mma_kind_for_qk,
    )

    cfg = FmhaDecodeConfig(
        headdim=128,
        q_dtype=q_dtype,
        k_dtype=k_dtype,
        v_dtype=v_dtype,
        out_dtype=q_dtype,
        use_keeps_mma_ab=False,
        tile_size_q=8,
    )
    assert cfg.qk_dtype == q_dtype
    assert cfg.pv_dtype == pv_dtype
    assert mma_k_step_qk(cfg) == qk_step
    assert mma_k_step_pv(cfg) == pv_step
    assert mma_kind_for_qk(cfg) == (
        prims.Tcgen05MMAKind.F8F6F4 if qk_step == 32 else prims.Tcgen05MMAKind.F16
    )
    assert mma_kind_for_pv(cfg) == (
        prims.Tcgen05MMAKind.F8F6F4 if pv_step == 32 else prims.Tcgen05MMAKind.F16
    )
    assert cfg.smem_p_tile_bytes == p_bytes
    assert cfg.num_packed_p_regs == p_regs


def _make_mixed_kv_dtype_config(
    *,
    tile_size_q: int = 64,
    v_dtype: type = Float8E4M3FN,
    config_args: dict[str, object] | None = None,
):
    """qk=BF16 and v=FP8 config for exercising the mixed-dtype profile gate."""

    args = {
        "use_keeps_mma_ab": True,
        "tile_size_kv": 128,
        "tile_size_q": tile_size_q,
        "num_insts_kv": 2,
        "groups_tokens_heads_q": False,
    }
    if config_args is not None:
        args.update(config_args)
    return make_decode_config(
        headdim=128,
        args=args,
        seq_len_q=1,
        seq_len_kv=1024,
        batch_size=1,
        num_heads_q=tile_size_q,
        num_heads_kv=1,
        q_dtype=BFloat16,
        k_dtype=BFloat16,
        v_dtype=v_dtype,
        o_dtype=BFloat16,
        qkv_layout="contiguousKv",
        mask_type="dense",
        auto_tuner=False,
    )


@pytest.mark.parametrize(
    ("tile_size_q", "config_args", "via_static_path", "expected_error"),
    (
        pytest.param(64, None, False, None, id="keeps-kv128-q64"),
        pytest.param(128, None, False, None, id="keeps-kv128-q128"),
        pytest.param(8, {"use_keeps_mma_ab": False}, False, None, id="swaps-kv128-q8"),
        pytest.param(
            16, {"use_keeps_mma_ab": False}, False, None, id="swaps-kv128-q16"
        ),
        pytest.param(
            32, {"use_keeps_mma_ab": False}, False, None, id="swaps-kv128-q32"
        ),
        pytest.param(
            64,
            {"tile_size_kv": 256},
            False,
            "k_dtype != v_dtype requires",
            id="kv256",
        ),
        pytest.param(
            64,
            {"use_block_sparse": True},
            False,
            "k_dtype != v_dtype requires",
            id="block-sparse",
        ),
        pytest.param(
            8,
            {"use_keeps_mma_ab": False},
            True,
            None,
            id="swaps-no-shape-args",
        ),
    ),
)
def test_attention_ts_decode_config_mixed_kv_dtype_profile_gate(
    tile_size_q: int,
    config_args: dict[str, object] | None,
    via_static_path: bool,
    expected_error: str | None,
) -> None:
    """k_dtype != v_dtype builds on KV128 + non-block-sparse, either MMA layout."""

    if via_static_path:
        static_args = {
            "q_dtype": BFloat16,
            "k_dtype": BFloat16,
            "v_dtype": Float8E4M3FN,
            "out_dtype": BFloat16,
            **config_args,
        }
        if expected_error is not None:
            with pytest.raises(ValueError, match=expected_error):
                make_decode_config(headdim=128, args=static_args)
            return
        cfg = make_decode_config(headdim=128, args=static_args)
        assert cfg.k_dtype != cfg.v_dtype
        assert cfg.use_keeps_mma_ab is False
        return

    if expected_error is not None:
        with pytest.raises(ValueError, match=expected_error):
            _make_mixed_kv_dtype_config(
                tile_size_q=tile_size_q, config_args=config_args
            )
        return

    cfg = _make_mixed_kv_dtype_config(tile_size_q=tile_size_q, config_args=config_args)
    assert cfg.k_dtype != cfg.v_dtype
    assert cfg.use_fp8_qkv is False

    bf16_cfg = _make_mixed_kv_dtype_config(
        tile_size_q=tile_size_q, v_dtype=BFloat16, config_args=config_args
    )
    assert cfg.smem_p_tile_bytes == bf16_cfg.smem_p_tile_bytes // 2


@pytest.mark.parametrize(
    ("tile_size_q", "config_args"),
    (
        pytest.param(64, None, id="keeps-q64"),
        pytest.param(128, None, id="keeps-q128"),
        pytest.param(8, {"use_keeps_mma_ab": False}, id="swaps-q8"),
        pytest.param(16, {"use_keeps_mma_ab": False}, id="swaps-q16"),
        pytest.param(32, {"use_keeps_mma_ab": False}, id="swaps-q32"),
    ),
)
def test_attention_ts_decode_mixed_kv_dtype_resources_build(
    tile_size_q: int, config_args: dict[str, object] | None
) -> None:
    """Build K/V SMEM resources and pipelines for k_dtype != v_dtype case."""

    cfg = _make_mixed_kv_dtype_config(tile_size_q=tile_size_q, config_args=config_args)
    resources, smem_allocator, _tmem_allocator = _build_decode_resources(cfg)

    # Mixed k_dtype != v_dtype shares one K ring and one V ring across both
    # K/V instances rather than allocating separate rings per instance.
    assert {"smemK0", "smemV0"} <= resources.keys()
    assert "smemK1" not in resources
    assert "smemV1" not in resources
    assert cfg.smem_k_tile_bytes == cfg.smem_v_tile_bytes * 2
    _assert_decode_smem_within_capacity(cfg, smem_allocator)


@pytest.mark.parametrize(
    "num_qo_heads,num_kv_heads",
    (
        pytest.param(8, 1, id="mqa"),
        pytest.param(32, 8, id="gqa"),
    ),
)
@pytest.mark.parametrize(
    "use_keeps_mma_ab,tile_size_q",
    (
        pytest.param(True, 64, id="keeps"),
        pytest.param(False, 8, id="swaps"),
    ),
)
@_REQUIRES_PRIMTS_GPU
def test_attention_ts_decode_mixed_kv_dtype_accuracy(
    monkeypatch: pytest.MonkeyPatch,
    use_keeps_mma_ab: bool,
    tile_size_q: int,
    num_qo_heads: int,
    num_kv_heads: int,
) -> None:
    """Grouped KV128 kernel compile and run stays accurate for QK-BF16/PV-FP8, either MMA layout."""

    case = _make_decode_case(
        kv_lens=(200, 300),
        num_qo_heads=num_qo_heads,
        num_kv_heads=num_kv_heads,
        head_dim=128,
        seq_len_q=1,
        page_size=32,
        qkv_dtype=torch.bfloat16,
        out_dtype=torch.bfloat16,
        cache_form="tuple",
        mask_type="causal",
        device="cuda",
        seed=2026090301 + num_qo_heads,
    )
    v_scale = 0.75
    v_cache = _stored(case.v_cache.float(), _FP8, v_scale)
    case = _with_reference(
        replace(
            case,
            v_cache=v_cache,
            paged_kv_cache=(case.k_cache, v_cache),
            v_scale=v_scale,
            output_scale=v_scale / case.o_scale,
        )
    )

    original_make_decode_config = decode_selection.make_decode_config
    explicit_profile = {
        "use_keeps_mma_ab": use_keeps_mma_ab,
        "tile_size_q": tile_size_q,
        "tile_size_kv": 128,
        "groups_tokens_heads_q": True,
    }

    def _make_explicit_config(*args, **kwargs):
        source = kwargs.get("args")
        kwargs["args"] = (
            explicit_profile if source is None else (source, explicit_profile)
        )
        return original_make_decode_config(*args, **kwargs)

    _patch_decode_config(monkeypatch, "make_decode_config", _make_explicit_config)
    resolve_decode_launch_spec.cache_clear()
    get_compiled_decode.cache_clear()
    try:
        _exercise_auto_case(case, exercise_all_paths=True)
    finally:
        resolve_decode_launch_spec.cache_clear()
        get_compiled_decode.cache_clear()


_FP8_KEY = "float8_e4m3fn"
_NVFP4_KEY = "float4_e2m1fn"


@pytest.mark.parametrize(
    (
        "kv_dtype_key",
        "packed_query",
        "runtime_q_lengths",
        "seq_len_q",
        "batch_size",
        "expect_fixed",
    ),
    (
        # Complete grouped Q tiles drop the inactive-row score mask.
        (_FP8_KEY, False, False, 4, 16, True),
        # Packed Q keeps one kernel across lengths.
        (_FP8_KEY, True, True, 4, 16, False),
        # A partial final token band still needs the mask: no gain, keep reuse.
        (_FP8_KEY, False, False, 3, 16, False),
        # One-request tiles are already full without the exact length.
        (_FP8_KEY, False, False, 4, 1, False),
        # Callers that do not opt in (prepared sparse plans) are unchanged.
        (_FP8_KEY, False, True, 4, 16, False),
        # Guarded FP8 Keeps and NVFP4 Swaps already drop the mask once the
        # launch binds uniform Q offsets, so the exact length buys nothing.
        (_FP8_KEY, False, False, 8, 16, False),
        (_NVFP4_KEY, False, False, 6, 16, False),
        # Unguarded NVFP4 Keeps gains; its standalone reducer stays shared.
        (_NVFP4_KEY, False, False, 8, 16, True),
    ),
    ids=(
        "fixed-q4",
        "packed-q4",
        "fixed-q3",
        "fixed-q4-b1",
        "default-runtime-q",
        "guarded-fp8-keeps-q8",
        "guarded-nvfp4-swaps-q6",
        "nvfp4-keeps-q8",
    ),
)
def test_attention_ts_decode_fixed_q_compiles_exact_q_length(
    monkeypatch: pytest.MonkeyPatch,
    kv_dtype_key: str,
    packed_query: bool,
    runtime_q_lengths: bool,
    seq_len_q: int,
    batch_size: int,
    expect_fixed: bool,
):
    """Fixed-Q plans key the kernel on the Q length only when it drops a mask."""
    _mock_decode_hardware(monkeypatch)

    from contextlib import nullcontext

    monkeypatch.setattr(torch.cuda, "device", lambda *_args, **_kwargs: nullcontext())
    _patch_decode_config(
        monkeypatch,
        "get_max_active_clusters_for_cluster_size",
        lambda cluster_size: 152 // cluster_size,
    )

    def compile_spec_for(runtime_q_lengths: bool):
        spec = resolve_decode_launch_spec(
            0,
            batch_size,
            32,
            4,
            128,
            32,
            1024 if batch_size == 1 else 4096,
            seq_len_q,
            _FP8_KEY,
            kv_dtype_key,
            kv_dtype_key,
            "bfloat16",
            "HND",
            "causal",
            packed_query,
            -1,
        )
        compile_spec = make_decode_compile_spec(
            spec,
            device_index=0,
            num_qo_heads=32,
            num_kv_heads=4,
            head_dim=128,
            page_size=32,
            q_dtype_key=_FP8_KEY,
            k_dtype_key=kv_dtype_key,
            v_dtype_key=kv_dtype_key,
            out_dtype_key="bfloat16",
            packed_query=packed_query,
            runtime_q_lengths=runtime_q_lengths,
        )
        assert compile_spec.packed_query == packed_query
        return compile_spec

    # Planner results are cached per process; keep mocked hardware out of them.
    resolve_decode_launch_spec.cache_clear()
    try:
        compile_spec = compile_spec_for(runtime_q_lengths)
        runtime_spec = compile_spec_for(True)
    finally:
        resolve_decode_launch_spec.cache_clear()
    items = dict(compile_spec.config_items)
    assert items["fixed_seqlen_q"] is expect_fixed
    assert ("max_seq_len_q" in items) is expect_fixed
    if expect_fixed:
        assert items["max_seq_len_q"] == seq_len_q
        launched = replace(FmhaDecodeConfig(**items), uniform_query_offsets=True)
        assert not launched.q_score_rows_need_mask
        assert compile_spec != runtime_spec
        if kv_dtype_key == _NVFP4_KEY:
            # This profile launches the standalone reducer, so sharing it
            # across Q lengths saves a JIT build per Q length.
            assert FmhaDecodeConfig(**items).use_separate_reduction_kernel
    else:
        assert compile_spec == runtime_spec
    # The standalone reducer reads Q through runtime offsets, so every Q-length
    # specialization of the main kernel shares the runtime-Q reducer.
    assert decode_reducer_compile_spec(compile_spec) == decode_reducer_compile_spec(
        runtime_spec
    )


@pytest.mark.parametrize(
    (
        "batch_size",
        "seq_len_kv",
        "seq_len_q",
        "expected_use_keeps_mma_ab",
        "expected_tile_size_q",
    ),
    (
        pytest.param(4, 1024, 8, False, 16, id="baseline"),
        pytest.param(1, 1024, 8, False, 8, id="batch-1"),
        pytest.param(4, 512, 8, False, 8, id="skv-512"),
        pytest.param(4, 1024, 16, False, 32, id="sqo-16-batch-4"),
        pytest.param(16, 1024, 16, True, 64, id="sqo-16-batch-16"),
        pytest.param(64, 1024, 16, True, 64, id="sqo-16-batch-64"),
    ),
)
def test_attention_ts_decode_mixed_kv_dtype_auto_selects_mma_layout(
    monkeypatch: pytest.MonkeyPatch,
    batch_size: int,
    seq_len_kv: int,
    seq_len_q: int,
    expected_use_keeps_mma_ab: bool,
    expected_tile_size_q: int,
) -> None:
    """auto_tuner picks SwapsMmaAb by default, KeepsMmaAb once draft length/batch grow enough."""
    _mock_decode_hardware(monkeypatch)

    from contextlib import nullcontext

    _patch_decode_config(
        monkeypatch,
        "get_max_active_clusters_for_cluster_size",
        lambda cluster_size: 148 // cluster_size,
    )

    class _B200Hardware:
        def get_device_multiprocessor_count(self) -> int:
            return 148

    monkeypatch.setattr(fmha_decode_config.utils, "HardwareInfo", _B200Hardware)
    monkeypatch.setattr(torch.cuda, "device", lambda *_args, **_kwargs: nullcontext())
    resolve_decode_launch_spec.cache_clear()
    try:
        spec = resolve_decode_launch_spec(
            0,
            batch_size,
            32,
            8,
            128,
            32,
            seq_len_kv,
            seq_len_q,
            "bfloat16",
            "bfloat16",
            "float8_e4m3fn",
            "bfloat16",
            "HND",
            "causal",
            False,
            -1,
        )
    finally:
        resolve_decode_launch_spec.cache_clear()

    assert spec.config.use_keeps_mma_ab is expected_use_keeps_mma_ab
    assert spec.config.tile_size_q == expected_tile_size_q


@pytest.mark.parametrize(
    "overrides",
    (
        pytest.param({"headdim": 64}, id="head-dim-64"),
        pytest.param({"args": {"tile_size_kv": 128}}, id="explicit-kv128"),
        pytest.param(
            {
                "q_dtype": Float16,
                "k_dtype": Float16,
                "v_dtype": Float16,
                "o_dtype": BFloat16,
            },
            id="mixed-16-bit-io",
        ),
    ),
)
def test_attention_ts_decode_auto_config_falls_back_to_kv128(
    monkeypatch,
    overrides,
):
    """An unqualified or explicitly pinned request retains generic KV128."""

    qualified_auto_shape = {
        "seq_len_q": 64,
        "num_heads_q": 128,
        "num_heads_kv": 4,
        "q_dtype": Float16,
        "k_dtype": Float16,
        "v_dtype": Float16,
        "o_dtype": Float16,
        "num_tokens_per_page": 32,
        "mask_type": "causal",
    }
    cfg = _make_auto_kv_tile_config(
        monkeypatch,
        **{**qualified_auto_shape, **overrides},
    )

    assert cfg.tile_size_kv == 128


def test_attention_ts_decode_q_cost_uses_kv128_with_explicit_kv256(
    monkeypatch,
) -> None:
    """Keep explicit KV materialization downstream of the TileQ cost model."""

    q_cost_kv_tiles = []
    selected_q_candidates = []
    original_make_q_recipe = decode_selection.make_grouped_q_launch_candidate
    original_kv_promoter = decode_selection.try_apply_auto_kv256_profile

    def _record_q_cost_kv_tile(*args, **kwargs):
        q_cost_kv_tiles.append(kwargs["tile_size_kv"])
        return original_make_q_recipe(*args, **kwargs)

    def _record_q_winner(*args, q_candidate, **kwargs):
        selected_q_candidates.append(q_candidate)
        return original_kv_promoter(*args, q_candidate=q_candidate, **kwargs)

    _patch_decode_config(
        monkeypatch,
        "make_grouped_q_launch_candidate",
        _record_q_cost_kv_tile,
    )
    _patch_decode_config(
        monkeypatch,
        "try_apply_auto_kv256_profile",
        _record_q_winner,
    )

    with pytest.raises(ValueError, match="KV256"):
        _make_auto_kv_tile_config(
            monkeypatch,
            seq_len_q=8,
            seq_len_kv=4096,
            num_heads_q=32,
            num_heads_kv=4,
            q_dtype=Float16,
            k_dtype=Float16,
            v_dtype=Float16,
            o_dtype=Float16,
            num_tokens_per_page=32,
            mask_type="causal",
            args={"tile_size_kv": 256},
        )

    assert q_cost_kv_tiles
    assert set(q_cost_kv_tiles) == {128}
    assert [candidate.tile_size_q for candidate in selected_q_candidates] == [8]


@pytest.mark.parametrize(
    ("packed_q", "sliding_window"),
    (
        pytest.param(True, False, id="packed-q"),
        pytest.param(False, True, id="sliding-window"),
        pytest.param(True, True, id="packed-q-sliding-window"),
    ),
)
def test_attention_ts_decode_runtime_q_features_use_structural_persistence(
    monkeypatch,
    packed_q: bool,
    sliding_window: bool,
):
    """Packed-Q and sliding-window grids persist only above one CTA wave."""

    from cutlass import BFloat16
    from flashinfer.attention.prims_ts.variants.decode.kernel import (
        config as fmha_decode_config,
    )

    class _FourSmHardware:
        def get_device_multiprocessor_count(self) -> int:
            return 4

        def get_max_active_clusters(self, cluster_size: int) -> int:
            return 4 // cluster_size

    monkeypatch.setattr(fmha_decode_config.utils, "HardwareInfo", _FourSmHardware)
    # Pin Q8/KV128 so this tests launch-mode persistence at a fixed Q grid.
    # Joint grouped-Q selection has its own occupancy search.
    _patch_decode_config(
        monkeypatch,
        "get_max_active_clusters_for_cluster_size",
        lambda cluster_size: 4 // cluster_size,
    )
    config_args: dict[str, object] = {"tile_size_q": 8, "tile_size_kv": 128}
    if packed_q:
        config_args["use_variable_seqlens_q"] = True
    common = dict(
        headdim=128,
        args=config_args,
        seq_len_q=3,
        seq_len_kv=257,
        num_heads_q=8,
        num_heads_kv=1,
        q_dtype=BFloat16,
        k_dtype=BFloat16,
        v_dtype=BFloat16,
        o_dtype=BFloat16,
        qkv_layout="pagedKv",
        num_tokens_per_page=32,
        split_kv_mode="disabled",
        mask_type="causal",
        sliding_window_causal=sliding_window,
        attention_window_size=128 if sliding_window else 0,
        auto_tuner=True,
    )
    one_wave = decode_selection.make_decode_config(batch_size=1, **common)
    # Five requests exceed four SMs even if a wider tile groups all Q rows.
    multi_wave = decode_selection.make_decode_config(batch_size=5, **common)

    assert one_wave.use_persistent_scheduler is False
    assert multi_wave.use_persistent_scheduler is True
    assert multi_wave.use_split_kv is False


@pytest.mark.parametrize(
    "head_dim,num_qo_heads,num_kv_heads,seq_len_q,page_size,window_left",
    (
        (192, 64, 4, 4, 32, 511),
        (192, 32, 2, 4, 64, 511),
        (192, 16, 1, 4, 128, 511),
        (192, 8, 1, 4, 64, 511),
        (192, 4, 1, 4, 32, 511),
        (192, 32, 2, 2, 64, 511),
        (192, 32, 2, 3, 64, 511),
        (192, 32, 2, 5, 64, 511),
        (192, 20, 2, 3, 32, 128),
        (192, 32, 2, 4, 128, 1023),
        (192, 32, 2, 4, 64, 0),
        (192, 32, 2, 7, 16, 511),
        (128, 32, 2, 3, 4, 511),
        (128, 32, 2, 5, 8, 511),
        (256, 32, 2, 7, 64, 511),
    ),
)
@_REQUIRES_PRIMTS_GPU
@pytest.mark.parametrize(
    "qkv_dtype", (torch.bfloat16, torch.float8_e4m3fn), ids=("bf16", "fp8")
)
def test_attention_ts_decode_window_grouped_graph_live_metadata(
    head_dim: int,
    num_qo_heads: int,
    num_kv_heads: int,
    seq_len_q: int,
    page_size: int,
    window_left: int,
    qkv_dtype: torch.dtype,
):
    """Packed window tiles preserve tails, strided KV and replayed lengths/pages."""
    _check_window_grouped_graph_live_metadata(
        head_dim,
        num_qo_heads,
        num_kv_heads,
        seq_len_q,
        page_size,
        window_left,
        qkv_dtype,
    )


def _check_window_grouped_graph_live_metadata(
    head_dim,
    num_qo_heads,
    num_kv_heads,
    seq_len_q,
    page_size,
    window_left,
    qkv_dtype,
    kv_lengths=None,
    poison_evicted_pages=False,
):
    out_dtype = (
        torch.float16 if qkv_dtype == _FP8 and head_dim != 192 else torch.bfloat16
    )
    batch_size = (
        len(kv_lengths)
        if kv_lengths is not None
        else math.ceil(_single_cta_wave_capacity() / num_kv_heads)
    )
    boundaries = (
        seq_len_q,
        page_size - 1,
        page_size,
        page_size + 1,
        window_left,
        window_left + 1,
        window_left + page_size + 2,
    )
    lengths = (
        kv_lengths
        if kv_lengths is not None
        else tuple(
            max(seq_len_q, boundaries[i % len(boundaries)]) for i in range(batch_size)
        )
    )
    # CPU FP32 oracle also avoids dependencies on GPU GEMM precision settings.
    host = _make_decode_case(
        kv_lens=lengths,
        num_qo_heads=num_qo_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        seq_len_q=seq_len_q,
        page_size=page_size,
        qkv_dtype=torch.bfloat16,
        out_dtype=torch.bfloat16,
        cache_form="tuple",
        mask_type="causal",
        window_left=window_left,
        device="cpu",
        seed=31400,
    )
    # Amplify one-token mask errors that random values averaged over a long
    # window could otherwise hide inside the numerical tolerance.
    for i, length in enumerate(lengths):
        left = max(0, length - seq_len_q - window_left)
        page_begin = int(host.paged_kv_indptr[i])
        for channel, token, value in (
            (0, left - 1, 16),
            (1, left, -16),
            (2, length - 1, 32),
        ):
            if token >= 0:
                physical = host.paged_kv_indices[page_begin + token // page_size]
                host.v_cache[physical, :, token % page_size, channel] = value
    if qkv_dtype == torch.float8_e4m3fn:
        # Model FP8 probability quantization as well as Q/K/V quantization.
        host = replace(
            host,
            q=host.q.to(qkv_dtype),
            k_cache=host.k_cache.to(qkv_dtype),
            v_cache=host.v_cache.to(qkv_dtype),
            out_dtype=out_dtype,
        )
    atol, rtol = (0.015, 0.05) if qkv_dtype == torch.float8_e4m3fn else (0.004, 0.02)
    q = host.q.to(qkv_dtype).cuda()
    cache = torch.empty(
        host.k_cache.shape[0],
        page_size,
        num_kv_heads,
        head_dim * 2,
        dtype=q.dtype,
        device=q.device,
    ).transpose(1, 2)
    cache[..., :head_dim].copy_(host.k_cache)
    cache[..., head_dim:].copy_(host.v_cache)

    def poison_skipped_pages(table_cpu, live_lengths):
        if not poison_evicted_pages:
            return
        cache[..., :head_dim].copy_(host.k_cache)
        cache[..., head_dim:].copy_(host.v_cache)
        for request, length in enumerate(live_lengths):
            first_key = max(0, length - seq_len_q - window_left)
            for page in table_cpu[request, : first_key // page_size].tolist():
                cache[page].fill_(float("nan"))

    poison_skipped_pages(host.block_tables, lengths)
    table = host.block_tables.cuda()
    seq_lens_kv = torch.tensor(lengths, dtype=torch.int32, device="cuda")
    wrapper = BatchDecodePagedTSWrapper()
    wrapper.plan(
        device="cuda",
        batch_size=batch_size,
        num_qo_heads=num_qo_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        page_size=page_size,
        max_kv_len=1048576,
        max_q_len=seq_len_q,
        q_dtype=qkv_dtype,
        out_dtype=out_dtype,
        mask_type="causal",
        window_left=window_left,
        split_kv=False,
    )
    policy = dict(wrapper.policy)
    reference_kwargs = dict(
        num_insts_kv=int(policy["num_insts_kv"]),
        q_tokens_per_cta=(
            int(policy["tile_size_q"]) // (num_qo_heads // num_kv_heads)
            if policy["groups_tokens_heads_q"]
            else 1
        ),
    )
    host = _with_reference(host, **reference_kwargs)
    output = torch.empty_like(q, dtype=out_dtype)

    def run():
        return wrapper.run(
            q,
            (cache[..., :head_dim], cache[..., head_dim:]),
            seq_lens_kv,
            table,
            out=output,
            validate=False,
        )

    run()
    torch.testing.assert_close(
        output.float().cpu(), host.reference_real, atol=atol, rtol=rtol
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()

    # Replay with different page IDs and shorter live windows in the same plan.
    new_lengths = tuple(max(seq_len_q, n - 1) for n in lengths)
    indices, offsets = [], [0]
    new_table = host.block_tables.clone()
    for i, length in enumerate(new_lengths):
        count = math.ceil(length / page_size)
        ids = new_table[i, :count].flip(0).clone()
        new_table[i, :count] = ids
        indices.extend(ids.tolist())
        offsets.append(len(indices))
    table.copy_(new_table)
    poison_skipped_pages(new_table, new_lengths)
    seq_lens_kv.copy_(torch.tensor(new_lengths, dtype=torch.int32))
    expected = _with_reference(
        replace(
            host,
            paged_kv_indptr=torch.tensor(offsets, dtype=torch.int32),
            paged_kv_indices=torch.tensor(indices, dtype=torch.int32),
            paged_kv_last_page_len=torch.tensor(
                [(n - 1) % page_size + 1 for n in new_lengths], dtype=torch.int32
            ),
        ),
        **reference_kwargs,
    ).reference_real
    seq_lens_kv[0] = 0
    table[0].fill_(-1)
    expected[0].fill_(8)
    output.fill_(8)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(output.float().cpu(), expected, atol=atol, rtol=rtol)


@_REQUIRES_PRIMTS_GPU
def test_attention_ts_decode_persistent_d256_graph_reloads_page_ids():
    """Persistence must cover a partial second wave and reload page IDs."""

    num_kv_heads = 4
    service_capacity = _single_cta_wave_capacity()
    batch_size = service_capacity // num_kv_heads + 1
    logical_work = batch_size * num_kv_heads
    assert (batch_size - 1) * num_kv_heads <= service_capacity < logical_work

    case = _make_decode_case(
        # Use the smallest whole batch that occupies a partial second CTA wave
        # on the GPU running this test.
        kv_lens=(257,) * batch_size,
        num_qo_heads=32,
        num_kv_heads=num_kv_heads,
        head_dim=256,
        seq_len_q=1,
        page_size=32,
        qkv_dtype=torch.bfloat16,
        out_dtype=torch.bfloat16,
        cache_form="combined",
        mask_type="dense",
        device="cuda",
        seed=31100,
    )
    with pytest.raises(
        ValueError,
        match=r"plan seq_lens_kv values must be within \[0, 256\]",
    ):
        _plan_case(case, max_kv_len=256, dynamic_kv=False)

    wrapper = _plan_case(case, max_kv_len=257)
    policy = dict(wrapper.policy)
    assert policy["use_persistent_scheduler"] is True
    assert policy["kv_lengths_mode"] == "dynamic"

    eager = _run_case(wrapper, case).clone()
    _assert_case_correct(eager, case)

    graph_out = torch.full_like(eager, float("nan"))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = _run_case(
            wrapper,
            case,
            out=graph_out,
            validate=False,
        )
    assert captured is graph_out

    graph_out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(graph_out, eager, rtol=0, atol=0)

    table_ptr = case.block_tables.data_ptr()
    table_shape = case.block_tables.shape
    table_stride = case.block_tables.stride()
    original_page_ids = case.paged_kv_indices.clone()

    num_physical_pages = case.k_cache.shape[0]
    remapped_page_ids = (original_page_ids + 1) % num_physical_pages
    case.paged_kv_indices.copy_(remapped_page_ids)
    case.block_tables.copy_(remapped_page_ids.view_as(case.block_tables))
    assert case.block_tables.data_ptr() == table_ptr
    assert case.block_tables.shape == table_shape
    assert case.block_tables.stride() == table_stride
    assert not torch.equal(case.paged_kv_indices, original_page_ids)
    remapped_case = _with_reference(case)

    graph_out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()

    _assert_case_correct(graph_out, remapped_case)
    assert not torch.allclose(graph_out.float(), eager.float(), rtol=1e-3, atol=1e-3)


@_REQUIRES_PRIMTS_GPU
@pytest.mark.parametrize("kv_len", (256, 257))
def test_attention_ts_decode_static_fp8_d128_odd_kv_tail_is_finite(kv_len: int):
    """Grouped Q8 keeps aligned and odd KV tails finite and repeatable."""

    case = _make_decode_case(
        kv_lens=(kv_len,),
        num_qo_heads=32,
        num_kv_heads=4,
        head_dim=128,
        seq_len_q=1,
        page_size=32,
        qkv_dtype=_FP8,
        out_dtype=_FP8,
        cache_form="combined",
        mask_type="dense",
        device="cuda",
        seed=31103,
    )
    wrapper = _plan_case(case, max_kv_len=kv_len)
    policy = dict(wrapper.policy)
    assert policy["tile_size_q"] == 8
    assert policy["groups_tokens_heads_q"] is True
    assert policy["use_persistent_scheduler"] is False
    assert policy["use_split_kv"] is False

    first_output = None
    for _ in range(3):
        output = _run_case(wrapper, case).clone()
        _assert_case_correct(output, case)
        if first_output is None:
            first_output = output
        else:
            torch.testing.assert_close(output, first_output, rtol=0, atol=0)


@_REQUIRES_PRIMTS_GPU
def test_attention_ts_decode_standalone_graph_reloads_all_live_metadata():
    """Replay reloads Q offsets, lengths, and a padded fixed page table."""

    max_q_len = 8
    max_kv_len = 257
    case = _make_decode_case(
        kv_lens=(65, max_kv_len),
        num_qo_heads=8,
        num_kv_heads=1,
        head_dim=128,
        seq_len_q=max_q_len,
        page_size=32,
        qkv_dtype=torch.bfloat16,
        out_dtype=torch.bfloat16,
        cache_form="combined",
        mask_type="causal",
        device="cuda",
        seed=31101,
    )
    case, qo_indptr = _pack_decode_case(case, (1, 7))
    table_capacity = int(case.block_tables.shape[1])
    case = replace(
        case,
        block_tables=_block_tables_from_csr(
            case.paged_kv_indptr,
            case.paged_kv_indices,
            table_capacity=table_capacity,
            row_stride=2 * table_capacity,
        ),
    )
    assert case.block_tables.stride() == (2 * table_capacity, 1)
    assert torch.all(case.block_tables[0, 3:] == -1)
    seq_lens_kv = _seq_lens_from_csr(
        case.paged_kv_indptr,
        case.paged_kv_last_page_len,
        int(case.k_cache.shape[2]),
    )
    block_table = _dense_block_table_from_csr(
        case.paged_kv_indptr,
        case.paged_kv_indices,
        min_num_pages=(max_kv_len + case.k_cache.shape[2] - 1) // case.k_cache.shape[2],
    )

    eager = _run_standalone(
        case,
        seq_lens_kv,
        max_kv_len=max_kv_len,
        qo_indptr=qo_indptr,
        max_q_len=max_q_len,
        block_table=block_table,
    )
    _assert_case_correct(eager, case)

    workspace_size = get_prims_ts_batch_decode_workspace_size(
        2,
        case.q.shape[-2],
        case.k_cache.shape[1],
        case.q.shape[-1],
        case.k_cache.shape[2],
        max_kv_len,
        seq_len_q=1,
        qo_indptr=qo_indptr,
        max_q_len=max_q_len,
        q_dtype=case.q.dtype,
        k_dtype=case.k_cache.dtype,
        out_dtype=case.out_dtype,
        mask_type=case.mask_type,
        kv_layout="HND",
        device=case.q.device,
    )
    workspace = torch.zeros(workspace_size, dtype=torch.int8, device=case.q.device)
    graph_out = torch.full_like(eager, float("nan"))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = _run_standalone(
            case,
            seq_lens_kv,
            max_kv_len=max_kv_len,
            qo_indptr=qo_indptr,
            max_q_len=max_q_len,
            out=graph_out,
            workspace_buffer=workspace,
            block_table=block_table,
            validate=False,
        )
    assert captured is graph_out
    graph_out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(graph_out, eager, rtol=0, atol=0)

    table_ptr = case.block_tables.data_ptr()
    table_shape = case.block_tables.shape
    table_stride = case.block_tables.stride()
    qo_indptr.copy_(torch.tensor((0, 4, 8), dtype=torch.int32, device="cuda"))
    case.paged_kv_indptr.copy_(
        torch.tensor((0, 9, 12), dtype=torch.int32, device="cuda")
    )
    seq_lens_kv.copy_(torch.tensor((257, 65), dtype=torch.int32, device="cuda"))
    original_page_ids = case.paged_kv_indices.clone()
    remapped_page_ids = (original_page_ids + 1) % int(case.k_cache.shape[0])
    case.paged_kv_indices.copy_(remapped_page_ids)
    case.block_tables.fill_(-1)
    case.block_tables[0, :9].copy_(remapped_page_ids[:9])
    case.block_tables[1, :3].copy_(remapped_page_ids[9:])
    assert case.block_tables.data_ptr() == table_ptr
    assert case.block_tables.shape == table_shape
    assert case.block_tables.stride() == table_stride
    assert torch.all(case.block_tables[1, 3:] == -1)
    assert not torch.equal(case.paged_kv_indices, original_page_ids)
    block_table.copy_(
        _dense_block_table_from_csr(
            case.paged_kv_indptr,
            case.paged_kv_indices,
            min_num_pages=block_table.shape[1],
        )
    )
    replay_case = _with_reference(case, qo_indptr=qo_indptr)

    graph_out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()

    _assert_case_correct(graph_out, replay_case)
    assert not torch.allclose(graph_out.float(), eager.float(), rtol=1e-3, atol=1e-3)


def test_attention_ts_speculative_mask_oracle_distinguishes_tail_visibility():
    common = dict(
        kv_lens=(65,),
        num_qo_heads=2,
        num_kv_heads=1,
        head_dim=64,
        seq_len_q=4,
        page_size=16,
        qkv_dtype=torch.bfloat16,
        out_dtype=torch.bfloat16,
        cache_form="combined",
        device="cpu",
        seed=31099,
    )
    dense = _apply_speculative_tail_markers(
        _make_decode_case(mask_type="dense", **common)
    )
    causal = _apply_speculative_tail_markers(
        _make_decode_case(mask_type="causal", **common)
    )
    # MTP/Eagle bottom-right causal hides the last SQ-1 tokens from the first
    # row, then reveals one token per row. DFlash/DSpark dense sees all tails.
    assert float(dense.reference_real[0, 0, 0, 0]) > 4
    assert float(causal.reference_real[0, 0, 0, 0]) == 0
    torch.testing.assert_close(
        causal.reference_real[:, -1], dense.reference_real[:, -1]
    )


@_REQUIRES_PRIMTS_GPU
def test_attention_ts_decode_packed_launch_bounds():
    """Safe buckets cover every packed Q row; an underestimate cannot launch."""
    case = _make_decode_case(
        kv_lens=(257, 129),
        num_qo_heads=8,
        num_kv_heads=8,
        head_dim=128,
        seq_len_q=4,
        page_size=32,
        qkv_dtype=torch.bfloat16,
        out_dtype=torch.bfloat16,
        cache_form="tuple",
        mask_type="causal",
        device="cuda",
        seed=710646,
    )
    case, offsets = _pack_decode_case(case, (2, 3))
    lengths = torch.tensor((257, 129), dtype=torch.int32, device="cuda")
    wrapper = _plan_case(
        case, max_kv_len=320, qo_indptr=offsets, max_q_len=4, dynamic_kv=True
    )
    out = torch.empty_like(case.q)

    def run(**bounds):
        return wrapper.run(
            case.q,
            case.paged_kv_cache,
            lengths,
            case.block_tables,
            qo_indptr=offsets,
            softmax_scale=case.softmax_scale,
            output_scale=case.output_scale,
            out=out,
            **bounds,
        )

    for bounds in (
        {},
        dict(max_q_len=3, max_kv_len=257),
        dict(max_q_len=4, max_kv_len=320),
    ):
        _assert_case_correct(run(**bounds), case)
    for name, value, message in (
        ("max_q_len", 2, "cover"),
        ("max_kv_len", 256, "cover"),
        ("max_q_len", 5, "capacity"),
        ("max_kv_len", 321, "capacity"),
    ):
        out.fill_(float("nan"))
        with pytest.raises(ValueError, match=f"{name}.*{message}"):
            run(**{name: value})
        assert out.isnan().all()


@_REQUIRES_PRIMTS_GPU
def test_attention_ts_decode_packed_q_sliding_window_public_parity():
    """Use cumulative Q lengths as the sole runtime ragged-Q definition."""

    q_lens = (1, 3, 8)
    max_q_len = max(q_lens)
    case = _make_decode_case(
        kv_lens=(4097, 3071, 2053),
        num_qo_heads=8,
        num_kv_heads=1,
        head_dim=64,
        seq_len_q=max_q_len,
        page_size=64,
        qkv_dtype=torch.bfloat16,
        out_dtype=torch.bfloat16,
        cache_form="tuple",
        mask_type="causal",
        window_left=127,
        device="cuda",
        seed=31100,
    )
    case, qo_indptr = _pack_decode_case(case, q_lens)
    seq_lens_kv = _seq_lens_from_csr(
        case.paged_kv_indptr,
        case.paged_kv_last_page_len,
        int(case.k_cache.shape[2]),
    )
    wrapper = _plan_case(
        case,
        max_kv_len=int(seq_lens_kv.max().item()),
        qo_indptr=qo_indptr,
        max_q_len=max_q_len,
    )
    policy = dict(wrapper.policy)
    assert policy["packed_query"] is True
    assert policy["max_q_len"] == max_q_len
    assert policy["window_left"] == 127

    eager = _exercise_public_paths(
        wrapper,
        case,
        seq_lens_kv,
        max_kv_len=int(seq_lens_kv.max().item()),
        exercise_all_paths=True,
        qo_indptr=qo_indptr,
        max_q_len=max_q_len,
    )
    one_shot = batch_decode_with_paged_kv_cache(
        case.q,
        case.paged_kv_cache,
        case.block_tables,
        seq_lens_kv,
        qo_indptr=qo_indptr,
        max_q_len=max_q_len,
        mask_type=case.mask_type,
        window_left=case.window_left,
        softmax_scale=case.softmax_scale,
        output_scale=case.output_scale,
        out_dtype=case.out_dtype,
    )
    _assert_case_correct(one_shot, case)
    torch.testing.assert_close(one_shot, eager, rtol=0, atol=0)


@_REQUIRES_PRIMTS_GPU
def test_attention_ts_decode_packed_q_sliding_window_clc_persistent():
    """Run live packed offsets and sliding bounds through the CLC scheduler."""

    # The scheduler picks CLC persistence only when the direct launch exceeds
    # one wave, so scale the 22-request shape (sized for 148 SMs) with the SM count.
    sm_count = torch.cuda.get_device_properties("cuda").multi_processor_count
    num_requests = 22 * -(-sm_count // 148)
    q_lens = tuple((3, 5, 7)[batch_idx % 3] for batch_idx in range(num_requests))
    max_q_len = max(q_lens)
    case = _make_decode_case(
        kv_lens=(257,) * len(q_lens),
        num_qo_heads=8,
        num_kv_heads=1,
        head_dim=64,
        seq_len_q=max_q_len,
        page_size=32,
        qkv_dtype=torch.bfloat16,
        out_dtype=torch.bfloat16,
        cache_form="combined",
        mask_type="causal",
        window_left=127,
        device="cuda",
        seed=31102,
    )
    case, qo_indptr = _pack_decode_case(case, q_lens)
    policy = _exercise_auto_case(
        case,
        qo_indptr=qo_indptr,
        max_q_len=max_q_len,
    )
    assert policy["use_persistent_scheduler"] is True
    assert policy["use_split_kv"] is False


@pytest.mark.parametrize(
    (
        "qkv_dtype",
        "out_dtype",
        "head_dim",
        "seq_len_q",
        "work_tiles_per_batch",
    ),
    (
        pytest.param(_FP8, _FP8, 128, 1, 4, id="fp8-d128-fixed"),
        pytest.param(_FP8, torch.bfloat16, 128, 1, 4, id="fp8-bf16-d128-fixed"),
        pytest.param(
            torch.bfloat16,
            torch.bfloat16,
            256,
            2,
            # Both queries can share one CTA. Size the batch to exceed one
            # wave even when the window-aware selector groups them together.
            1,
            id="bf16-d256-sliding",
        ),
    ),
)
@_REQUIRES_PRIMTS_GPU
def test_attention_ts_decode_clc_persistent_dtype_head_dim_product(
    qkv_dtype: torch.dtype,
    out_dtype: torch.dtype,
    head_dim: int,
    seq_len_q: int,
    work_tiles_per_batch: int,
):
    """Cover fixed and sliding CLC across FP8/BF16 and D128/D256."""

    service_capacity = _single_cta_wave_capacity()
    batch_size = service_capacity // work_tiles_per_batch + 1
    logical_work = batch_size * work_tiles_per_batch
    assert (batch_size - 1) * work_tiles_per_batch <= service_capacity < logical_work
    num_kv_heads = 4 if seq_len_q == 1 else 1
    case = _make_decode_case(
        kv_lens=(257,) * batch_size,
        num_qo_heads=8 * num_kv_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        seq_len_q=seq_len_q,
        page_size=32,
        qkv_dtype=qkv_dtype,
        out_dtype=out_dtype,
        cache_form="combined",
        mask_type="causal" if seq_len_q > 1 else "dense",
        window_left=127 if seq_len_q > 1 else -1,
        device="cuda",
        seed=31200 + head_dim,
    )
    policy = _exercise_auto_case(case)
    assert policy["use_persistent_scheduler"] is True
    assert policy["use_split_kv"] is False
    assert policy["kv_lengths_mode"] == "dynamic"


@pytest.mark.parametrize(
    (
        "qkv_dtype",
        "seq_len_q",
        "kv_len",
        "batch_work_tiles",
        "window_left",
    ),
    (
        pytest.param(_FP8, 1, 256, 4, 127, id="sq1-sliding-parity-inversion"),
        pytest.param(
            torch.bfloat16,
            145,
            512,
            40,
            -1,
            id="multi-q-causal-parity-inversion",
        ),
    ),
)
@_REQUIRES_PRIMTS_GPU
def test_attention_ts_decode_persistent_effective_k_domain_parity(
    qkv_dtype: torch.dtype,
    seq_len_q: int,
    kv_len: int,
    batch_work_tiles: int,
    window_left: int,
):
    """Keep Q/window-dependent odd K tails on runtime-safe resources."""

    service_capacity = _single_cta_wave_capacity()
    batch_size = service_capacity // batch_work_tiles + 1
    case = _make_decode_case(
        kv_lens=(kv_len,) * batch_size,
        num_qo_heads=32,
        num_kv_heads=4,
        head_dim=128,
        seq_len_q=seq_len_q,
        page_size=32,
        qkv_dtype=qkv_dtype,
        out_dtype=qkv_dtype,
        cache_form="combined",
        mask_type="causal",
        window_left=window_left,
        device="cuda",
        seed=31300 + seq_len_q,
    )
    policy = _exercise_auto_case(case, exercise_all_paths=True)
    assert policy["use_persistent_scheduler"] is True
    assert policy["use_split_kv"] is False
    assert policy["kv_lengths_mode"] == "dynamic"


@_REQUIRES_PRIMTS_GPU
def test_attention_ts_decode_static_sliding_domain_uses_runtime_lengths():
    """A direct sliding plan guards the effective domain after leading skips."""

    case = _make_decode_case(
        kv_lens=(256,),
        num_qo_heads=32,
        num_kv_heads=4,
        head_dim=128,
        seq_len_q=1,
        page_size=32,
        qkv_dtype=_FP8,
        out_dtype=_FP8,
        cache_form="combined",
        mask_type="causal",
        window_left=127,
        device="cuda",
        seed=31301,
    )
    policy = _exercise_auto_case(case, exercise_all_paths=True)
    assert policy["use_persistent_scheduler"] is False
    assert policy["use_split_kv"] is False
    assert policy["kv_lengths_mode"] == "dynamic"


@pytest.mark.parametrize(
    (
        "case_kwargs",
        "expected_policy",
        "correction_pattern",
        "exercise_all_paths",
    ),
    _FMHA_CASES,
)
@_REQUIRES_PRIMTS_GPU
def test_attention_ts_decode_compact_variable_k_acceptance(
    case_kwargs,
    expected_policy,
    correction_pattern,
    exercise_all_paths,
):
    """Exercise pairwise dtype/shape/mask policies with runtime-valued K."""

    case = _make_decode_case(device="cuda", **case_kwargs)
    if correction_pattern == "tail":
        case = _apply_speculative_tail_markers(case)
    elif correction_pattern is not None:
        case = _apply_decode_correction_pattern(case, correction_pattern)

    page_size = int(case.k_cache.shape[2])
    seq_lens_kv = _seq_lens_from_csr(
        case.paged_kv_indptr,
        case.paged_kv_last_page_len,
        page_size,
    )
    assert seq_lens_kv.tolist() == list(case_kwargs["kv_lens"])
    assert torch.unique(seq_lens_kv).numel() == seq_lens_kv.numel()
    assert int(seq_lens_kv.max().item()) == max(case_kwargs["kv_lens"])
    assert bool((seq_lens_kv[1:] % page_size != 0).all().item())

    wrapper = _plan_case(case, max_kv_len=max(case_kwargs["kv_lens"]))
    policy = dict(wrapper.policy)
    assert policy["splits_kv"] == wrapper.plan_state.requested_splits
    _assert_auto_policy(policy, expected_policy, device=case.q.device)

    _exercise_public_paths(
        wrapper,
        case,
        seq_lens_kv,
        max_kv_len=max(case_kwargs["kv_lens"]),
        exercise_all_paths=exercise_all_paths,
    )


@_REQUIRES_PRIMTS_GPU
@pytest.mark.parametrize("qkv_dtype", (torch.bfloat16, torch.float16))
def test_attention_ts_decode_qfirst_auto_selects_q64_kv256(
    qkv_dtype: torch.dtype,
):
    """Exercise a cost-model Q64 result and derived KV256 public launch."""

    case = _make_decode_case(
        kv_lens=(1024,),
        num_qo_heads=128,
        num_kv_heads=4,
        head_dim=128,
        seq_len_q=64,
        page_size=32,
        qkv_dtype=qkv_dtype,
        out_dtype=qkv_dtype,
        cache_form="combined",
        mask_type="causal",
        device="cuda",
        seed=20260729,
    )

    policy = _exercise_auto_case(case)

    assert policy["tile_size_q"] == 64
    assert policy["tile_size_kv"] == 256
    assert policy["mma_variant"] == "keeps_mma_ab"
    assert policy["use_split_kv"] is False


@_REQUIRES_PRIMTS_GPU
@pytest.mark.parametrize(
    ("qkv_dtype", "kv_len", "num_qo_heads", "forced_mode", "expect_separate"),
    (
        pytest.param(
            torch.float16,
            8192,
            32,
            None,
            True,
            id="fp16-separate-multi-head",
        ),
        pytest.param(
            torch.float16,
            8192,
            16,
            "gmem_reduction",
            False,
            id="fp16-fused",
        ),
        pytest.param(
            torch.bfloat16,
            65536,
            1,
            None,
            True,
            id="bf16-separate-long-kv",
        ),
    ),
)
def test_attention_ts_decode_q64_kv256_split_launch(
    monkeypatch: pytest.MonkeyPatch,
    qkv_dtype: torch.dtype,
    kv_len: int,
    num_qo_heads: int,
    forced_mode: str | None,
    expect_separate: bool,
) -> None:
    """Exercise KV256 split-KV across distinct reducers and fanout shapes."""

    if forced_mode is not None:
        _patch_decode_config(
            monkeypatch,
            "select_split_kv_modes",
            lambda **_kwargs: (forced_mode,),
        )

    case = _make_decode_case(
        kv_lens=(kv_len,),
        num_qo_heads=num_qo_heads,
        num_kv_heads=num_qo_heads,
        head_dim=128,
        seq_len_q=64,
        page_size=128,
        qkv_dtype=qkv_dtype,
        out_dtype=qkv_dtype,
        cache_form="combined",
        mask_type="dense",
        device="cuda",
        seed=20260805,
    )

    policy = _exercise_explicit_kv256_case(monkeypatch, case)

    assert policy["tile_size_kv"] == 256
    assert policy["use_split_kv"] is True
    assert policy["use_separate_reduction_kernel"] is expect_separate


@_REQUIRES_PRIMTS_GPU
@pytest.mark.parametrize(
    (
        "seq_len_q",
        "kv_lens",
        "page_size",
        "cache_form",
        "mask_type",
        "window_left",
        "persistent",
    ),
    (
        pytest.param(
            64,
            (129,),
            16,
            "combined",
            "causal",
            -1,
            False,
            id="single-kv-tile-tail",
        ),
        pytest.param(
            64,
            (769,),
            128,
            "tuple",
            "causal",
            127,
            False,
            id="static-window-kv-tail",
        ),
        pytest.param(
            512,
            # Two, four, and six physical KV tiles produce runtime loop
            # domains 0/1/2, exercising every modulo-three cursor advance in
            # one persistent launch.
            (257, 769, 1281),
            64,
            "combined",
            "dense",
            -1,
            True,
            id="persistent-ragged-rotating-cursor",
        ),
    ),
)
def test_attention_ts_decode_q64_kv256_boundaries(
    monkeypatch: pytest.MonkeyPatch,
    seq_len_q: int,
    kv_lens: tuple[int, ...],
    page_size: int,
    cache_form: str,
    mask_type: str,
    window_left: int,
    persistent: bool,
):
    """Cover KV256 tails under windowed static and ragged persistent work."""

    case = _make_decode_case(
        kv_lens=kv_lens,
        num_qo_heads=32,
        num_kv_heads=32,
        head_dim=128,
        seq_len_q=seq_len_q,
        page_size=page_size,
        qkv_dtype=torch.bfloat16,
        out_dtype=torch.bfloat16,
        cache_form=cache_form,
        mask_type=mask_type,
        window_left=window_left,
        device="cuda",
        seed=20260804 + max(kv_lens),
    )

    policy = _exercise_explicit_kv256_case(monkeypatch, case)

    assert policy["tile_size_q"] == 64
    assert policy["tile_size_kv"] == 256
    assert policy["window_left"] == window_left
    assert policy["use_persistent_scheduler"] is persistent
    if persistent:
        assert policy["use_split_kv"] is False


# Pins grouped Keeps Q128 on 16-bit paged K/V; automatic selection takes it only
# for fixed multi-token page-32 launches.
_EXPLICIT_PAGED_16BIT_Q128_PROFILE = {
    "use_keeps_mma_ab": True,
    "tile_size_q": 128,
    "groups_tokens_heads_q": True,
    "use_persistent_scheduler": False,
}


@_REQUIRES_PRIMTS_GPU
@pytest.mark.parametrize(
    (
        "dtype",
        "heads_q_per_kv",
        "seq_len_q",
        "q_lens",
        "mask_type",
        "page_size",
        "kv_lens",
    ),
    (
        pytest.param(
            torch.bfloat16, 8, 48, None, "causal", 32, (1040, 300), id="bf16-group8"
        ),
        pytest.param(
            torch.float16, 8, 17, None, "dense", 16, (777, 64), id="fp16-page16"
        ),
        # 96 heads leave 32 structural padding rows in the tile.
        pytest.param(
            torch.float16, 96, 3, None, "dense", 64, (900, 450), id="fp16-group96"
        ),
        pytest.param(
            torch.bfloat16,
            128,
            5,
            None,
            "causal",
            128,
            (1000, 2048),
            id="bf16-group128-page128",
        ),
        pytest.param(
            torch.bfloat16,
            8,
            48,
            (37, 5),
            "causal",
            32,
            (1000, 300),
            id="bf16-packed",
        ),
    ),
)
def test_attention_ts_decode_explicit_16bit_paged_keeps_q128(
    monkeypatch: pytest.MonkeyPatch,
    dtype: torch.dtype,
    heads_q_per_kv: int,
    seq_len_q: int,
    q_lens: tuple[int, ...] | None,
    mask_type: str,
    page_size: int,
    kv_lens: tuple[int, ...],
):
    """A pinned grouped Keeps Q128 tile runs FP16/BF16 paged K/V."""

    case = _make_decode_case(
        kv_lens=kv_lens,
        num_qo_heads=2 * heads_q_per_kv,
        num_kv_heads=2,
        head_dim=128,
        seq_len_q=seq_len_q,
        page_size=page_size,
        qkv_dtype=dtype,
        out_dtype=dtype,
        cache_form="tuple",
        mask_type=mask_type,
        device="cuda",
        seed=20261020 + heads_q_per_kv,
    )
    qo_indptr = None
    if q_lens is not None:
        case, qo_indptr = _pack_decode_case(case, q_lens)

    policy = _exercise_explicit_profile_case(
        monkeypatch,
        case,
        _EXPLICIT_PAGED_16BIT_Q128_PROFILE,
        qo_indptr=qo_indptr,
        max_q_len=None if q_lens is None else seq_len_q,
    )

    assert policy["mma_variant"] == "keeps_mma_ab"
    assert policy["tile_size_q"] == 128
    assert policy["groups_tokens_heads_q"] is True


def test_attention_ts_decode_16bit_paged_keeps_q128_automatic_scope(
    monkeypatch,
) -> None:
    """The grouped-Q cost model scores 16-bit paged Keeps Q128 for fixed multi-Q launches."""

    shape = dict(
        seq_len_q=64,
        seq_len_kv=8192,
        batch_size=16,
        num_heads_q=64,
        num_heads_kv=8,
        num_tokens_per_page=32,
    )
    for page in (16, 32, 64):
        pinned = _make_auto_kv_tile_config(
            monkeypatch,
            args=_EXPLICIT_PAGED_16BIT_Q128_PROFILE,
            **{**shape, "num_tokens_per_page": page},
        )
        assert pinned.supports_auto_grouped_keeps
    single_token = _make_auto_kv_tile_config(
        monkeypatch,
        args=_EXPLICIT_PAGED_16BIT_Q128_PROFILE,
        **{**shape, "seq_len_q": 1},
    )
    assert single_token.supports_grouped_keeps
    assert not single_token.supports_auto_grouped_keeps
    # Dense multi-Q launches take the cost model's tile instead of a head band.
    automatic = _make_auto_kv_tile_config(monkeypatch, **shape)
    assert automatic.use_keeps_mma_ab
    assert automatic.tile_size_q == 128
    assert automatic.groups_tokens_heads_q


@_REQUIRES_PRIMTS_GPU
@pytest.mark.parametrize("packed_query", (False, True), ids=("fixed", "packed"))
def test_attention_ts_decode_reuses_compiled_topology_across_batch_sizes(
    packed_query: bool,
):
    """One topology accepts different batch, Q and KV extents."""

    wrappers = []
    for batch_size, q_length, kv_length in ((2, 3, 257), (3, 5, 273)):
        case = _make_decode_case(
            kv_lens=(kv_length,) * batch_size,
            num_qo_heads=4,
            num_kv_heads=4,
            head_dim=128,
            seq_len_q=q_length,
            page_size=32,
            qkv_dtype=torch.bfloat16,
            out_dtype=torch.bfloat16,
            cache_form="combined",
            mask_type="dense",
            device="cuda",
            seed=32900 + batch_size,
        )
        qo_indptr = None
        if packed_query:
            case, qo_indptr = _pack_decode_case(case, (q_length,) * batch_size)
        wrapper = _plan_case(
            case,
            max_kv_len=kv_length,
            qo_indptr=qo_indptr,
            max_q_len=q_length if packed_query else None,
        )
        output = _run_case(wrapper, case, qo_indptr=qo_indptr)
        _assert_case_correct(output, case)
        wrappers.append(wrapper)

    first_state = wrappers[0].require_plan_state()
    second_state = wrappers[1].require_plan_state()
    assert first_state.compiled_main is second_state.compiled_main
    assert first_state.compiled_reducer is second_state.compiled_reducer


@pytest.mark.parametrize("head_dim", (64, 128, 256), ids=lambda value: f"d{value}")
@pytest.mark.parametrize(
    "num_qo_heads_per_kv",
    (1, 8, 15, 16, 32),
    ids=lambda value: f"gqa{value}",
)
@_REQUIRES_PRIMTS_GPU
def test_attention_ts_decode_head_dim_gqa_product(
    head_dim: int,
    num_qo_heads_per_kv: int,
):
    """Cross head width with GQA ratio using automatic runtime-K planning."""

    num_kv_heads = 2
    max_kv_len = 2049
    page_size = 32
    kv_lens = _ragged_lengths(2, max_kv_len, page_size)
    case = _make_decode_case(
        kv_lens=kv_lens,
        num_qo_heads=num_kv_heads * num_qo_heads_per_kv,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        seq_len_q=1,
        page_size=page_size,
        qkv_dtype=torch.bfloat16,
        out_dtype=torch.bfloat16,
        cache_form="combined",
        mask_type="dense",
        device="cuda",
        seed=33000 + head_dim + num_qo_heads_per_kv,
    )
    seq_lens_kv = _seq_lens_from_csr(
        case.paged_kv_indptr,
        case.paged_kv_last_page_len,
        page_size,
    )
    assert seq_lens_kv.tolist() == list(kv_lens)
    assert bool((seq_lens_kv % page_size != 0).all().item())

    wrapper = _plan_case(case, max_kv_len=max_kv_len)
    policy = dict(wrapper.policy)
    _assert_auto_policy(policy, {}, device=case.q.device)
    if policy["groups_tokens_heads_q"]:
        assert int(policy["tile_size_q"]) >= num_qo_heads_per_kv
    else:
        assert int(policy["tile_size_q"]) == 8
        assert num_qo_heads_per_kv > int(policy["tile_size_q"])
    _exercise_public_paths(
        wrapper,
        case,
        seq_lens_kv,
        max_kv_len=max_kv_len,
        exercise_all_paths=False,
    )


@pytest.mark.parametrize("head_dim", (64, 128, 256), ids=lambda value: f"d{value}")
@pytest.mark.parametrize("head_ratio,page_size", ((33, 8), (65, 64)))
@pytest.mark.parametrize("out_dtype", (_FP8, torch.bfloat16))
@_REQUIRES_PRIMTS_GPU
def test_attention_ts_decode_wide_fp8_gqa_accuracy(
    head_dim: int,
    head_ratio: int,
    page_size: int,
    out_dtype: torch.dtype,
):
    """Check partial head bands and 16-bit output against the FP8 reference."""

    case = _make_decode_case(
        kv_lens=(257, 193),
        num_qo_heads=head_ratio,
        num_kv_heads=1,
        head_dim=head_dim,
        seq_len_q=1,
        page_size=page_size,
        qkv_dtype=_FP8,
        out_dtype=out_dtype,
        cache_form="combined",
        mask_type="dense",
        device="cuda",
        seed=33500 + head_dim + head_ratio,
    )
    _exercise_auto_case(case)


@pytest.mark.parametrize(
    ("qkv_dtype", "out_dtype"),
    (
        pytest.param(torch.bfloat16, torch.bfloat16, id="bf16"),
        pytest.param(_FP8, _FP8, id="fp8"),
        pytest.param(_FP8, torch.bfloat16, id="fp8-bf16"),
    ),
)
@pytest.mark.parametrize("mask_type", ("dense", "causal"))
@pytest.mark.parametrize("seq_len_q", (2, 8), ids=lambda value: f"sq{value}")
@_REQUIRES_PRIMTS_GPU
def test_attention_ts_decode_fixed_q_dtype_mask_product(
    qkv_dtype: torch.dtype,
    out_dtype: torch.dtype,
    mask_type: str,
    seq_len_q: int,
):
    """Cross the missing fixed speculative-Q bounds with dtype and mask."""

    case = _make_decode_case(
        device="cuda",
        **_case(
            2,
            2051,
            16,
            128,
            qkv_dtype,
            36000 + seq_len_q + (100 if qkv_dtype == _FP8 else 0),
            num_kv_heads=2,
            seq_len_q=seq_len_q,
            out_dtype=out_dtype,
            mask_type=mask_type,
        ),
    )
    case = _apply_speculative_tail_markers(case)
    _exercise_auto_case(case)


@_REQUIRES_PRIMTS_GPU
def test_attention_ts_decode_non_power_of_two_q_above_16k_kv():
    """Exercise arbitrary fixed SQ and a KV bound beyond the former 16K cap."""

    case = _make_decode_case(
        device="cuda",
        **_case(
            1,
            32769,
            8,
            64,
            torch.bfloat16,
            36503,
            seq_len_q=3,
            mask_type="causal",
        ),
    )
    _exercise_auto_case(case)


@pytest.mark.parametrize(
    "q_lens",
    (
        pytest.param((1, 2, 1, 2), id="maxsq2"),
        pytest.param((1, 2, 4, 3), id="maxsq4"),
        pytest.param((1, 3, 8, 5), id="maxsq8"),
    ),
)
@pytest.mark.parametrize("mask_type", ("dense", "causal"))
@pytest.mark.parametrize("out_dtype", (_FP8, torch.bfloat16))
@_REQUIRES_PRIMTS_GPU
def test_attention_ts_decode_packed_fp8_q_mask_product(
    q_lens: tuple[int, ...],
    mask_type: str,
    out_dtype: torch.dtype,
):
    """Cross packed FP8 static Q bounds with dense and causal masks."""

    max_q_len = max(q_lens)
    case = _make_decode_case(
        device="cuda",
        **_case(
            len(q_lens),
            2051,
            16,
            128,
            _FP8,
            37000 + max_q_len,
            num_kv_heads=2,
            seq_len_q=max_q_len,
            mask_type=mask_type,
            out_dtype=out_dtype,
        ),
    )
    case = _apply_speculative_tail_markers(case)
    case, qo_indptr = _pack_decode_case(case, q_lens)
    policy = _exercise_auto_case(
        case,
        qo_indptr=qo_indptr,
        max_q_len=max_q_len,
    )
    assert policy["packed_query"] is True
    assert policy["max_q_len"] == max_q_len


@pytest.mark.parametrize(
    ("qkv_dtype", "out_dtype", "correction_pattern"),
    (
        pytest.param(torch.float16, torch.float16, "identity", id="fp16"),
        pytest.param(_FP8, torch.float16, None, id="fp8-fp16"),
    ),
)
@pytest.mark.parametrize("head_dim", (64, 192, 256), ids=lambda value: f"d{value}")
@_REQUIRES_PRIMTS_GPU
def test_attention_ts_decode_missing_dtype_head_dim_product(
    qkv_dtype: torch.dtype,
    out_dtype: torch.dtype,
    correction_pattern: str | None,
    head_dim: int,
):
    """Fill unsupported-by-existing-tests dtype and head-width cells."""

    case = _make_decode_case(
        device="cuda",
        **_case(
            2,
            2049,
            16,
            head_dim,
            qkv_dtype,
            38000 + head_dim + (1 if qkv_dtype == _FP8 else 0),
            num_kv_heads=2,
            out_dtype=out_dtype,
        ),
    )
    if correction_pattern is not None:
        case = _apply_decode_correction_pattern(case, correction_pattern)
    _exercise_auto_case(case)


@pytest.mark.parametrize("seq_len_q", (1, 4))
@pytest.mark.arch_blackwell
@_REQUIRES_PRIMTS_GPU
def test_attention_ts_decode_d192_fp8_output(seq_len_q):
    """D192 FP8 output preserves window boundaries and graph replay."""
    case = _make_decode_case(
        device="cuda",
        **_case(
            2,
            2051,
            16,
            192,
            _FP8,
            48192 + seq_len_q,
            num_kv_heads=2,
            seq_len_q=seq_len_q,
            out_dtype=_FP8,
            mask_type="causal",
            window_left=127,
        ),
    )
    _exercise_auto_case(case)


@pytest.mark.parametrize("page_size", (16, 32, 64, 128))
@pytest.mark.parametrize("cache_form", ("combined", "tuple"))
@_REQUIRES_PRIMTS_GPU
def test_attention_ts_decode_page_cache_sliding_product(
    page_size: int,
    cache_form: str,
):
    """Cross native page/cache forms and one padded outer page stride."""

    case = _make_decode_case(
        device="cuda",
        **_case(
            2,
            2051,
            8,
            64,
            torch.bfloat16,
            39000 + page_size + (1 if cache_form == "tuple" else 0),
            seq_len_q=2,
            page_size=page_size,
            cache_form=cache_form,
            mask_type="causal",
            window_left=127,
        ),
    )
    if page_size == 32 and cache_form == "tuple":
        compact_page_elements = case.k_cache[0].numel()
        padded_page_stride = compact_page_elements + 8

        def with_padded_outer_stride(cache: torch.Tensor) -> torch.Tensor:
            storage = cache.new_empty((cache.shape[0] * padded_page_stride,))
            padded = storage.as_strided(
                cache.shape,
                (padded_page_stride, *cache.stride()[1:]),
            )
            padded.copy_(cache)
            return padded

        padded_k = with_padded_outer_stride(case.k_cache)
        padded_v = with_padded_outer_stride(case.v_cache)
        assert padded_k.stride(0) > compact_page_elements
        assert padded_k.stride(0) * padded_k.element_size() % 16 == 0
        case = replace(
            case,
            paged_kv_cache=(padded_k, padded_v),
            k_cache=padded_k,
            v_cache=padded_v,
        )
        case = _with_reference(case)

    policy = _exercise_auto_case(case)
    assert policy["window_left"] == 127


@_REQUIRES_BLACKWELL_PRIMTS_GPU
@pytest.mark.parametrize(
    (
        "group",
        "dim",
        "ratio",
        "block",
        "page",
        "packed",
        "shared",
        "batch",
        "dtype",
        "seed",
    ),
    (
        (1, 64, 3, 4, 16, False, False, 256, torch.bfloat16, 71845),
        (3, 128, 4, 8, 16, True, False, 2, torch.bfloat16, 71845),
        (5, 128, 6, 16, 128, False, True, 2, torch.bfloat16, 71845),
        (4, 256, 12, 32, 16, True, False, 256, torch.bfloat16, 71845),
        (8, 64, 3, 64, 128, False, True, 2, torch.bfloat16, 71845),
        (8, 128, 12, 128, 20, True, False, 256, torch.bfloat16, 71845),
        # FP8 page fragments with padded Q rows and non-power-of-two storage.
        (8, 256, 12, 4, 20, True, False, 256, torch.float8_e4m3fn, 71845),
        # On graph replay, one P value is at the 160/176 FP8 rounding boundary.
        pytest.param(
            8, 256, 12, 4, 20, True, False, 256, _FP8, 71850, id="fp8-fused-max-bias"
        ),
        # Query-oriented memberships across one/two-instance and Q64/Q128 profiles.
        pytest.param(2, 64, 32, 4, 20, False, True, 2, _FP8, 71845, id="fp8-query-g2"),
        pytest.param(3, 128, 12, 4, 20, True, False, 2, _FP8, 71845, id="fp8-query-g3"),
        pytest.param(
            4, 256, 12, 4, 20, False, True, 256, _FP8, 71845, id="fp8-query-g4"
        ),
        pytest.param(5, 256, 12, 4, 20, True, False, 2, _FP8, 71845, id="fp8-query-g5"),
        pytest.param(
            6, 128, 12, 4, 20, False, False, 2, _FP8, 71845, id="fp8-query-g6"
        ),
        pytest.param(
            7, 256, 12, 4, 20, True, True, 256, _FP8, 71845, id="fp8-query-g7"
        ),
        pytest.param(
            8,
            64,
            6,
            4,
            20,
            True,
            False,
            2,
            _FP8,
            71845,
            id="fp8-query-layout-d64-r6",
        ),
        pytest.param(
            8,
            128,
            6,
            4,
            20,
            True,
            False,
            256,
            _FP8,
            71845,
            id="fp8-query-layout-d128-r6",
        ),
        pytest.param(
            8,
            128,
            12,
            4,
            20,
            True,
            False,
            2,
            _FP8,
            71845,
            id="fp8-query-layout-d128-r12",
        ),
        pytest.param(
            8,
            256,
            6,
            4,
            20,
            True,
            False,
            2,
            _FP8,
            71845,
            id="fp8-query-layout-d256-r6",
        ),
    ),
)
def test_q_token_sparse_geometry_graph(
    group, dim, ratio, block, page, packed, shared, batch, dtype, seed
):
    """Check sparse geometry and persistent reuse against an independent mask."""
    torch.manual_seed(seed)
    context, topk, hkv = 1024, 3, 2
    q = torch.randn(
        batch, group, hkv * ratio, dim, device="cuda", dtype=torch.bfloat16
    ).to(dtype)
    rows = batch * group - int(packed)
    query = q.reshape(-1, hkv * ratio, dim)[:rows] if packed else q[:, None]
    out = torch.empty_like(query, dtype=torch.bfloat16)
    offsets = torch.arange(batch + 1, device="cuda", dtype=torch.int32) * group
    offsets[-1] = rows
    width = (context + page - 1) // page
    table = torch.randperm(batch * width, device="cuda", dtype=torch.int32).view(
        batch, width
    )
    k = torch.randn(
        batch * width, hkv, page, dim, device="cuda", dtype=torch.bfloat16
    ).to(dtype)
    v = torch.randn(
        batch * width, hkv, page, dim, device="cuda", dtype=torch.bfloat16
    ).to(dtype)
    if context % page:
        k[table[:, -1].long(), :, context % page :] = 0
        v[table[:, -1].long(), :, context % page :] = 0
    requests = torch.arange(batch, device="cuda", dtype=torch.int32).repeat_interleave(
        group
    )[:rows]
    positions = (
        (context - group + torch.arange(group, device="cuda")).expand(batch, -1).clone()
    )
    pattern_heads = 1 if shared else hkv
    candidates = (context - group - block) // block
    ids = (
        torch.rand(batch, group, pattern_heads, candidates, device="cuda")
        .argsort(-1)[..., :topk]
        .to(torch.int32)
    )
    sparse_ids = ids.reshape(batch * group, pattern_heads, topk)[:rows]
    if shared:
        sparse_ids = sparse_ids[:, 0]
    qo_indptr = offsets if packed else None
    workspace = torch.empty(
        get_q_token_kv_block_sparse_workspace_size(
            query,
            k,
            table,
            block_topk=topk,
            max_seq_len_kv=context,
            qo_indptr=qo_indptr,
            group_size=group,
            kv_block_size=block,
            out_dtype=out.dtype,
            split_kv=False,
            share_pattern_across_kv_heads=shared,
        ),
        device="cuda",
        dtype=torch.uint8,
    )
    wrapper = QTokenKvBlockSparsePagedTSWrapper()
    wrapper.plan(
        batch,
        hkv * ratio,
        hkv,
        dim,
        block,
        page,
        topk,
        context,
        group_size=group,
        workspace_buffer=workspace,
        device=workspace.device,
        packed_query=packed,
        split_kv=False,
        share_pattern_across_kv_heads=shared,
        q_dtype=q.dtype,
        out_dtype=out.dtype,
    )

    def run():
        wrapper.run(
            query,
            (k, v),
            table,
            sparse_ids,
            requests,
            positions.flatten()[:rows],
            qo_indptr=qo_indptr,
            out=out,
        )

    tokens = torch.arange(context, device="cuda")
    physical = table[:, tokens // page].long()
    keys = k[physical, :, tokens % page].float()
    values = v[physical, :, tokens % page].float()

    def check():
        selected = (tokens // block == ids[..., None]).any(-2)
        tail = tokens // block == (positions[..., None, None] + 1) // block
        visible = (selected | tail) & (tokens <= positions[..., None, None])
        scores = torch.einsum(
            "bghrd,bkhd->bghrk",
            q.view(batch, group, hkv, ratio, dim).float(),
            keys,
        )
        scores.masked_fill_(~visible[..., None, :], -torch.inf)
        if dtype == _FP8:
            # This union fits one KV tile. Match FP8 P and its FP32 denominator.
            # Both the max bias and score affine transform contract to FP32
            # FMAs. Rounding -max*scale separately can select another FP8 bin.
            assert group * (topk + 1) * block <= _FP8_KV_TILE_SIZE
            scale = torch.tensor(
                dim**-0.5 * math.log2(math.e), device="cuda", dtype=torch.float32
            )
            maximum = scores.amax(-1, keepdim=True)
            bias = torch.addcmul(
                torch.full_like(maximum, math.log2(_FP8_PROBABILITY_SCALE)),
                maximum,
                -scale,
            )
            probabilities = torch.addcmul(bias, scores, scale).exp2()
            weights = probabilities.to(_FP8).float() / probabilities.sum(
                -1, keepdim=True
            )
        else:
            weights = (scores * dim**-0.5).softmax(-1)
        expected = torch.einsum("bghrk,bkhd->bghrd", weights, values)
        torch.testing.assert_close(
            out.reshape(rows, hkv * ratio, dim).float(),
            expected.reshape(batch * group, hkv * ratio, dim)[:rows],
            rtol=0.03,
            atol=0.01,
        )

    run()
    check()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    ids.add_(1).remainder_(candidates)
    positions.sub_(block)
    out.fill_(torch.nan)
    graph.replay()
    check()


@_REQUIRES_BLACKWELL_PRIMTS_GPU
@pytest.mark.parametrize(
    ("group", "dim", "ratio", "dtype", "split_kv"),
    (
        (3, 64, 3, torch.bfloat16, True),
        (8, 256, 12, torch.bfloat16, False),
        (3, 128, 12, _FP8, True),
        (8, 256, 12, _FP8, False),
    ),
)
def test_q_token_sparse_packed_query_boundaries(group, dim, ratio, dtype, split_kv):
    """Query overfetch must not leak across partial packed groups or graph replays."""
    torch.manual_seed(73621 + group)
    lengths = [group - 1, group, 1, group - 2] * (1 if split_kv else 64)
    offsets = [0]
    for length in lengths:
        offsets.append(offsets[-1] + length)
    batch, rows, hkv = len(lengths), offsets[-1], 2
    hq = hkv * ratio
    context, page, topk = (4099, 128, 512) if split_kv else (259, 16, 3)
    width = (context + page - 1) // page
    q = (0.25 * torch.randn(rows, hq, dim, device="cuda", dtype=torch.bfloat16)).to(
        dtype
    )
    k = (
        0.25
        * torch.randn(
            batch * width, hkv, page, dim, device="cuda", dtype=torch.bfloat16
        )
    ).to(dtype)
    v = (0.25 * torch.randn_like(k.float())).to(dtype)
    table = torch.randperm(batch * width, device="cuda", dtype=torch.int32).view(
        batch, width
    )
    k[table[:, -1].long(), :, context % page :] = 0
    v[table[:, -1].long(), :, context % page :] = 0
    qo_indptr = torch.tensor(offsets, device="cuda", dtype=torch.int32)
    requests = torch.repeat_interleave(
        torch.arange(batch, device="cuda", dtype=torch.int32),
        torch.tensor(lengths, device="cuda"),
    )
    positions = torch.tensor(
        [p for length in lengths for p in range(context - length, context)],
        device="cuda",
        dtype=torch.int64,
    )
    candidates = (context - group - 4) // 4
    ids = (
        torch.rand(rows, candidates, device="cuda")
        .argsort(-1)[:, :topk]
        .to(torch.int32)
        .contiguous()
    )
    output_storage = torch.full(
        (rows + 2, hq, dim), -37.0, device="cuda", dtype=torch.bfloat16
    )
    out = output_storage[:rows]
    workspace = torch.empty(
        get_q_token_kv_block_sparse_workspace_size(
            q,
            k,
            table,
            block_topk=topk,
            max_seq_len_kv=context,
            qo_indptr=qo_indptr,
            group_size=group,
            out_dtype=out.dtype,
            split_kv=split_kv,
        ),
        device="cuda",
        dtype=torch.uint8,
    )
    wrapper = QTokenKvBlockSparsePagedTSWrapper()
    wrapper.plan(
        batch,
        hq,
        hkv,
        dim,
        4,
        page,
        topk,
        context,
        group_size=group,
        workspace_buffer=workspace,
        device=workspace.device,
        packed_query=True,
        split_kv=split_kv,
        q_dtype=dtype,
        out_dtype=out.dtype,
    )

    def run():
        wrapper.run(
            q, (k, v), table, ids, requests, positions, qo_indptr=qo_indptr, out=out
        )

    def check():
        # Include both sides of the internal boundary and the true packed end.
        for row in sorted({0, offsets[1] - 1, offsets[1], offsets[1] + 1, rows - 1}):
            selected = (
                ids[row].long()[:, None] * 4 + torch.arange(4, device="cuda")
            ).flatten()
            position = int(positions[row])
            tail = torch.arange((position + 1) // 4 * 4, position + 1, device="cuda")
            selected = torch.cat((selected, tail))
            physical = table[int(requests[row]), selected // page].long()
            keys = (
                k[physical, :, selected % page].float().repeat_interleave(ratio, dim=1)
            )
            values = (
                v[physical, :, selected % page].float().repeat_interleave(ratio, dim=1)
            )
            scores = torch.einsum("hd,khd->hk", q[row].float(), keys) * dim**-0.5
            expected = torch.einsum("hk,khd->hd", scores.softmax(-1), values)
            torch.testing.assert_close(out[row].float(), expected, rtol=0.03, atol=0.01)
        torch.testing.assert_close(
            output_storage[rows:],
            torch.full_like(output_storage[rows:], -37.0),
            rtol=0,
            atol=0,
        )

    run()
    check()
    original = out.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    out.fill_(torch.nan)
    graph.replay()
    torch.testing.assert_close(out, original, rtol=0, atol=0)

    # Repartition the first two sequences without changing captured storage.
    saved_requests, saved_positions = requests.clone(), positions.clone()
    shifted_lengths = [group, group - 1, *lengths[2:]]
    qo_indptr[1] += 1
    requests.copy_(
        torch.repeat_interleave(
            torch.arange(batch, device="cuda", dtype=torch.int32),
            torch.tensor(shifted_lengths, device="cuda"),
        )
    )
    positions.copy_(
        torch.tensor(
            [p for length in shifted_lengths for p in range(context - length, context)],
            device="cuda",
            dtype=positions.dtype,
        )
    )
    out.fill_(torch.nan)
    graph.replay()
    check()
    qo_indptr[1] -= 1
    requests.copy_(saved_requests)
    positions.copy_(saved_positions)

    # A partial group may fetch the following sequence into inactive Q rows.
    # Even NaNs there must not contaminate any other query's output.
    begin, end = offsets[1], offsets[2]
    q[begin:end].fill_(float("nan"))
    out.fill_(torch.nan)
    graph.replay()
    torch.testing.assert_close(out[:begin], original[:begin], rtol=0, atol=0)
    torch.testing.assert_close(out[end:], original[end:], rtol=0, atol=0)
    torch.testing.assert_close(
        output_storage[rows:],
        torch.full_like(output_storage[rows:], -37.0),
        rtol=0,
        atol=0,
    )


@_REQUIRES_BLACKWELL_PRIMTS_GPU
@pytest.mark.parametrize(
    (
        "dim",
        "dtype",
        "group",
        "block",
        "page",
        "topk",
        "context",
        "packed",
        "split_kv",
        "shared",
        "batch",
    ),
    (
        (256, torch.bfloat16, 8, 128, 4, 512, 262144, True, False, False, 2),
        (128, torch.float8_e4m3fn, 8, 128, 4, 512, 524288, False, False, True, 2),
        (256, torch.bfloat16, 5, 128, 128, 16, 16384, False, True, False, 2),
        (128, torch.float8_e4m3fn, 4, 128, 64, 16, 16384, True, True, False, 2),
        (64, torch.float8_e4m3fn, 3, 32, 16, 16, 8192, False, True, False, 2),
        # Full-row FP8 with enough independent work to reuse persistent CTAs.
        (256, torch.float8_e4m3fn, 8, 128, 128, 16, 8192, True, False, True, 256),
    ),
)
def test_q_token_sparse_membership_capacity_and_per_head_reduction(
    dim,
    dtype,
    group,
    block,
    page,
    topk,
    context,
    packed,
    split_kv,
    shared,
    batch,
    ratio=12,
):
    """Large nonsplit metadata and unequal per-head split domains stay correct."""
    hkv = 2
    rows = batch * group - int(packed)
    q_shape = (
        (rows, hkv * ratio, dim) if packed else (batch, 1, group, hkv * ratio, dim)
    )
    q = torch.zeros(q_shape, dtype=torch.bfloat16, device="cuda").to(dtype)
    out = torch.empty_like(q, dtype=torch.bfloat16)
    offsets = torch.arange(batch + 1, device="cuda", dtype=torch.int32) * group
    offsets[-1] = rows
    qo_indptr = offsets if packed else None
    table = torch.arange(context // page, device="cuda", dtype=torch.int32).repeat(
        batch, 1
    )
    k = torch.zeros(
        context // page, hkv, page, dim, device="cuda", dtype=torch.bfloat16
    ).to(dtype)
    heads = torch.arange(hkv, device="cuda")
    values = ((torch.arange(context, device="cuda") // block // topk) % 4 + 1).view(
        -1, 1, page, 1
    ) + 4 * heads.view(1, hkv, 1, 1)
    v = values.expand(-1, -1, -1, dim).to(dtype).contiguous()
    requests = torch.arange(batch, device="cuda", dtype=torch.int32).repeat_interleave(
        group
    )[:rows]
    positions = (context - group + torch.arange(group, device="cuda")).repeat(batch)[
        :rows
    ]
    candidates = (context - group - block) // block
    ids = (
        (
            torch.arange(topk, device="cuda")
            + torch.arange(batch, device="cuda")[:, None, None, None] * (topk // 2)
            + torch.arange(group, device="cuda")[None, :, None, None]
            * heads[None, None, :, None]
            * topk
        )
        .remainder(candidates)
        .reshape(batch * group, hkv, topk)[:rows]
        .to(torch.int32)
    )
    if shared:
        ids = ids[:, 1].contiguous()
    workspace = torch.empty(
        get_q_token_kv_block_sparse_workspace_size(
            q,
            k,
            table,
            block_topk=topk,
            max_seq_len_kv=context,
            qo_indptr=qo_indptr,
            group_size=group,
            kv_block_size=block,
            out_dtype=out.dtype,
            share_pattern_across_kv_heads=shared,
            split_kv=split_kv,
        ),
        device="cuda",
        dtype=torch.uint8,
    )
    wrapper = QTokenKvBlockSparsePagedTSWrapper()
    wrapper.plan(
        batch,
        hkv * ratio,
        hkv,
        dim,
        block,
        page,
        topk,
        context,
        group_size=group,
        workspace_buffer=workspace,
        device=workspace.device,
        packed_query=packed,
        split_kv=split_kv,
        share_pattern_across_kv_heads=shared,
        q_dtype=q.dtype,
        out_dtype=out.dtype,
    )

    def run():
        wrapper.run(
            q, (k, v), table, ids, requests, positions, qo_indptr=qo_indptr, out=out
        )

    def check():
        # Zero Q/K gives uniform attention. Per-head cases give head 0 shared
        # blocks across Q and head 1 different blocks, producing a longer union.
        pattern_ids = ids[:, None] if shared else ids
        chosen = (pattern_ids.long() // topk) % 4 + 1 + 4 * heads[None, :, None]
        tail = (positions + 1) % block
        tail_value = (((positions + 1) // block // topk) % 4 + 1)[:, None] + 4 * heads
        expected = (chosen.float().sum(-1) * block + tail[:, None] * tail_value) / (
            topk * block + tail[:, None]
        )
        actual = out.reshape(rows, hkv, ratio, dim).float()
        torch.testing.assert_close(
            actual,
            expected[..., None, None].expand_as(actual),
            rtol=0.02,
            atol=0.02,
        )

    run()
    prepared = wrapper.prepared_plan
    assert (prepared.attention_plan.compiled_reducer is not None) == split_kv
    if not shared:
        lengths = prepared.metadata_plan.seq_lens.view(batch, hkv)
        assert bool(torch.all(lengths[:, 1] > lengths[:, 0]))
    check()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    ids.add_(topk).remainder_(candidates)
    positions.sub_(block)
    out.fill_(torch.nan)
    graph.replay()
    check()


@_REQUIRES_BLACKWELL_PRIMTS_GPU
@pytest.mark.parametrize(
    ("storage", "fmt"),
    (("contiguous", "bsr"), ("contiguous", "bitmask"), ("paged", "bsr")),
)
@pytest.mark.parametrize("shared", (False, True))
def test_block_sparse_pattern_heads_graph(storage, fmt, shared):
    from flashinfer.attention.prims_ts.variants.block_sparse import (
        BlockSparseTSWrapper,
        BlockSparsePagedTSWrapper,
        block_sparse_attention,
        block_sparse_attention_with_paged_kv_cache,
    )
    from tests.attention.test_attention_ts_block_sparse import (
        _Case,
        _make_bsr,
        _make_exact_block_bits,
        _reference,
    )

    block, mask = 64, "causal"
    torch.manual_seed(45132)
    batch, sq, sk, hq, hkv, dim, qb, page = 2, 32, 256, 12, 3, 128, 16, 64
    q = torch.randn(batch, sq, hq, dim, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(batch, sk, hkv, dim, device="cuda", dtype=q.dtype)
    v = torch.randn_like(k)
    out = torch.empty_like(q)
    pattern_heads = 1 if shared else hkv
    case = _Case(
        "pattern-heads",
        batch,
        hq,
        sq,
        sk,
        qb,
        block,
        q.dtype,
        mask,
        "none",
        "static",
        num_kv_heads=hkv,
    )
    valid = tuple(frozenset(range(sk)) for _ in range(batch))

    def patterns(shift):
        raw = tuple(
            tuple(
                tuple(
                    (0, 1 + (b + h + row + shift) % (sk // block - 1))
                    for row in range(sq // qb)
                )
                for h in range(pattern_heads)
            )
            for b in range(batch)
        )
        full = (
            tuple(tuple(rows[0] for _ in range(hkv)) for rows in raw) if shared else raw
        )
        return raw, full

    raw, full = patterns(0)
    indptr, indices = _make_bsr(raw)
    bits = _make_exact_block_bits(raw, sk // block)
    static = dict(
        device=q.device,
        max_blocks_per_row=2,
        use_kv_valid_bits=False,
        mask_type=mask,
        q_data_type=q.dtype,
        share_pattern_across_kv_heads=shared,
    )
    if storage == "paged":
        pages = torch.randperm(batch * sk // page, device="cuda", dtype=torch.int32)
        cache_k = torch.empty(
            batch * sk // page, hkv, page, dim, device="cuda", dtype=q.dtype
        )
        cache_v = torch.empty_like(cache_k)
        for request in range(batch):
            for logical in range(sk // page):
                physical = pages[request * (sk // page) + logical]
                cache_k[physical] = k[
                    request, logical * page : (logical + 1) * page
                ].transpose(0, 1)
                cache_v[physical] = v[
                    request, logical * page : (logical + 1) * page
                ].transpose(0, 1)
        page_table = pages.view(batch, sk // page)
        lens = torch.full((batch,), sk, device="cuda", dtype=torch.int32)
        w = BlockSparsePagedTSWrapper()
        w.plan(batch, sq, sk, hq, hkv, dim, qb, block, page, **static)

        def run():
            return w.run(
                q, (cache_k, cache_v), page_table, lens, indptr, indices, out=out
            )

        eager = block_sparse_attention_with_paged_kv_cache(
            q,
            (cache_k, cache_v),
            page_table,
            lens,
            indptr,
            indices,
            qb,
            block,
            max_seq_len_kv=sk,
            mask_type=mask,
            share_pattern_across_kv_heads=shared,
        )
    else:
        w = BlockSparseTSWrapper()
        w.plan(batch, sq, sk, hq, hkv, dim, qb, block, sparse_format=fmt, **static)
        route_args = dict(
            block_indptr=indptr if fmt == "bsr" else None,
            block_indices=indices if fmt == "bsr" else None,
            exact_block_bits=bits if fmt == "bitmask" else None,
        )

        def run():
            return w.run(q, k, v, **route_args, out=out)

        eager = block_sparse_attention(
            q,
            k,
            v,
            q_block_size=qb,
            kv_block_size=block,
            sparse_format=fmt,
            mask_type=mask,
            share_pattern_across_kv_heads=shared,
            **route_args,
        )
    expected = _reference(case, q, k, v, full, valid, dim**-0.5)
    torch.testing.assert_close(eager, expected, rtol=0.03, atol=0.01)
    run()
    torch.testing.assert_close(out, expected, rtol=0.03, atol=0.01)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    raw, full = patterns(1)
    new_indptr, new_indices = _make_bsr(raw)
    indptr.copy_(new_indptr)
    indices.copy_(new_indices)
    bits.copy_(_make_exact_block_bits(raw, sk // block))
    graph.replay()
    expected = _reference(case, q, k, v, full, valid, dim**-0.5)
    torch.testing.assert_close(out, expected, rtol=0.03, atol=0.01)


@_REQUIRES_BLACKWELL_PRIMTS_GPU
@pytest.mark.parametrize("dtype", (torch.bfloat16,))
def test_dense_encoded_eight_token_fragments(dtype):
    """The common paged loader also accepts eight-token encoded fragments."""
    from flashinfer.attention.prims_ts.variants.decode import BatchDecodePagedTSWrapper
    from flashinfer.fi_trace import fi_trace

    torch.manual_seed(4173)
    batch, sq, hkv, ratio, dim, storage, fragment, context = (
        2,
        4,
        2,
        8,
        128,
        32,
        8,
        1024,
    )
    q = torch.randn(batch, sq, hkv * ratio, dim, device="cuda", dtype=dtype)
    k = torch.randn(
        batch * context // storage, hkv, storage, dim, device="cuda", dtype=dtype
    )
    v = torch.randn_like(k)
    physical = torch.randperm(k.shape[0], device="cuda", dtype=torch.int32).reshape(
        batch, -1
    )
    per_page = storage // fragment
    table = (
        physical[:, :, None] * per_page
        + torch.arange(per_page, device="cuda", dtype=torch.int32)
    ).reshape(batch, -1)
    lengths = torch.tensor((1024, 777), device="cuda", dtype=torch.int32)
    out = torch.empty_like(q)
    wrapper = BatchDecodePagedTSWrapper()
    wrapper.plan(
        q.device,
        batch,
        hkv * ratio,
        hkv,
        dim,
        fragment,
        context,
        storage_page_size=storage,
        mask_type="causal",
        q_dtype=dtype,
        split_kv=False,
        max_q_len=sq,
    )

    def run():
        wrapper.run(q, (k, v), lengths, table, out=out, validate=False)

    run()
    definition = fi_trace(
        wrapper.run,
        q=q,
        paged_kv_cache=(k, v),
        seq_lens_kv=lengths,
        block_tables=table,
        out=out,
        validate=False,
    )
    assert definition["axes"]["page_size"]["value"] == fragment
    assert definition["axes"]["storage_page_size"]["value"] == storage
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    out.fill_(torch.nan)
    graph.replay()
    for b in range(batch):
        for qi in range(sq):
            tokens = torch.arange(int(lengths[b]) - sq + qi + 1, device="cuda")
            pages = physical[b, tokens // storage].long()
            for head in range(hkv):
                keys = k[pages, head, tokens % storage].float()
                values = v[pages, head, tokens % storage].float()
                qs = q[b, qi, head * ratio : (head + 1) * ratio].float()
                expected = (qs @ keys.T * dim**-0.5).softmax(-1) @ values
                torch.testing.assert_close(
                    out[b, qi, head * ratio : (head + 1) * ratio].float(),
                    expected,
                    rtol=0.03,
                    atol=0.01,
                )


@_REQUIRES_PRIMTS_GPU
@pytest.mark.parametrize("dtype", (torch.bfloat16, _FP8), ids=("bf16", "fp8"))
@pytest.mark.parametrize("packed_query", (False, True), ids=("fixed", "packed"))
@pytest.mark.parametrize("layout", ("HND", "NHD"))
def test_attention_ts_decode_replanned_sizes(dtype, packed_query, layout):
    """Replanned problem sizes retain numerical accuracy and graph replay."""
    out_dtype = torch.float16 if dtype == _FP8 else torch.bfloat16
    wrapper = BatchDecodePagedTSWrapper(layout)
    workspace = torch.empty(
        max(
            get_prims_ts_batch_decode_workspace_size(
                batch_size=batch,
                num_qo_heads=16,
                num_kv_heads=2,
                head_dim=128,
                page_size=32,
                max_kv_len=sk,
                seq_len_q=sq,
                qo_indptr=(
                    torch.arange(batch + 1, dtype=torch.int32, device="cuda") * sq
                )
                if packed_query
                else None,
                max_q_len=sq,
                q_dtype=dtype,
                out_dtype=out_dtype,
                kv_layout=layout,
                device="cuda",
            )
            for batch, sq, sk in (
                (2, 1, 8193),
                (3, 3, 8321),
                (1, 5, 8449),
                (2, 1, 8194),
            )
        ),
        dtype=torch.uint8,
        device="cuda",
    )

    def check(output, case):
        if dtype == _FP8:
            # The legacy long-KV anchor has the same FP8 partial-rounding error;
            # retain an independent FP32 reference with its observed precision.
            torch.testing.assert_close(
                output.float(), case.reference_real, rtol=0.01, atol=5e-4
            )
        else:
            _assert_case_correct(output, case)

    for batch, sq, sk in ((2, 1, 8193), (3, 3, 8321), (1, 5, 8449), (2, 1, 8194)):
        case = _make_decode_case(
            kv_lens=(sk,) * batch,
            num_qo_heads=16,
            num_kv_heads=2,
            head_dim=128,
            seq_len_q=sq,
            page_size=32,
            qkv_dtype=dtype,
            out_dtype=out_dtype,
            cache_form="tuple",
            mask_type="dense",
            device="cuda",
            seed=90300 + batch + sk,
        )
        qo_indptr = None
        if packed_query:
            if case.q.ndim == 3:
                case = replace(case, q=case.q.unsqueeze(1))
            case, qo_indptr = _pack_decode_case(case, (sq,) * batch)
        kv_cache = case.paged_kv_cache
        if layout == "NHD":
            kv_cache = tuple(cache.transpose(1, 2).contiguous() for cache in kv_cache)
        seq_lens_kv = torch.full((batch,), sk, dtype=torch.int32, device="cuda")

        wrapper.plan(
            device="cuda",
            num_qo_heads=16,
            num_kv_heads=2,
            head_dim=128,
            page_size=32,
            q_dtype=dtype,
            out_dtype=out_dtype,
            packed_query=packed_query,
            batch_size=batch,
            max_q_len=sq,
            max_kv_len=sk,
            workspace_buffer=workspace,
        )

        def run(out=None, validate=True):
            return wrapper.run(
                case.q,
                kv_cache,
                seq_lens_kv,
                case.block_tables,
                qo_indptr=qo_indptr,
                softmax_scale=case.softmax_scale,
                output_scale=case.output_scale,
                out=out,
                validate=validate,
            )

        output = run()
        check(output, case)
        assert wrapper.plan_state.workspace_buffer.data_ptr() == workspace.data_ptr()
    out = torch.empty_like(output)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run(out=out, validate=False)
    graph.replay()
    torch.cuda.synchronize()
    check(out, case)


@_REQUIRES_PRIMTS_GPU
def test_attention_ts_decode_standalone_reuses_caller_workspace():
    """The standalone interface reuses caller scratch initialized for each layout."""
    workspace = torch.zeros(
        max(
            get_prims_ts_batch_decode_workspace_size(
                batch_size=batch,
                num_qo_heads=16,
                num_kv_heads=2,
                head_dim=128,
                page_size=32,
                max_kv_len=sk,
                q_dtype=torch.bfloat16,
                device="cuda",
            )
            for batch, sk in ((2, 513), (3, 641), (1, 769), (2, 514))
        ),
        dtype=torch.uint8,
        device="cuda",
    )
    for batch, sk in ((2, 513), (3, 641), (1, 769), (2, 514)):
        case = _make_decode_case(
            kv_lens=(sk,) * batch,
            num_qo_heads=16,
            num_kv_heads=2,
            head_dim=128,
            seq_len_q=1,
            page_size=32,
            qkv_dtype=torch.bfloat16,
            out_dtype=torch.bfloat16,
            cache_form="combined",
            mask_type="dense",
            device="cuda",
            seed=90600 + sk,
        )
        lengths = torch.full((batch,), sk, dtype=torch.int32, device="cuda")
        workspace.zero_()  # Replanning may move persistent control offsets.
        output = batch_decode_with_paged_kv_cache(
            case.q,
            case.paged_kv_cache,
            case.block_tables,
            lengths,
            workspace_buffer=workspace,
            max_kv_len=sk,
            softmax_scale=case.softmax_scale,
            output_scale=case.output_scale,
        )
        _assert_case_correct(output, case)


@_REQUIRES_PRIMTS_GPU
@pytest.mark.parametrize(
    "dtype,dim,heads,nq,nk,packed,mode,page_size",
    (
        (torch.bfloat16, 128, 8, 3, 257, False, "base2", 4),
        (_FP8, 128, 32, 1, 8192, False, "base2", 8),
        (torch.bfloat16, 128, 128, 1, 8192, False, "base2", 16),
        (_FP8, 128, 128, 1, 8192, False, "base2", 64),
        (torch.bfloat16, 64, 15, 9, 513, False, "base2", 128),
        (_FP8, 64, 3, 9, 513, False, "base2", 4),
        (torch.bfloat16, 128, 15, 9, 513, True, "base2", 8),
        (_FP8, 256, 3, 9, 513, True, "base2", 128),
    ),
)
def test_attention_ts_decode_final_statistics(
    dtype, dim, heads, nq, nk, packed, mode, page_size
):
    """NHD sinks/LSE exclude padded Q rows and refresh output on replay."""
    from tests.attention.test_attention_ts_context import _softmax_statistics_reference

    case = _make_decode_case(
        kv_lens=(nk,),
        num_qo_heads=heads,
        num_kv_heads=1,
        head_dim=dim,
        seq_len_q=nq,
        page_size=page_size,
        qkv_dtype=dtype,
        out_dtype=torch.float16 if dtype == _FP8 else dtype,
        cache_form="tuple",
        mask_type="causal",
        device="cuda",
        seed=7213,
    )
    offsets = None
    if packed:
        case, offsets = _pack_decode_case(case, (nq - 2,))
    cache = tuple(t.transpose(1, 2).contiguous() for t in (case.k_cache, case.v_cache))
    sinks = torch.linspace(-4, 10, heads, device="cuda")
    sinks[0], sinks[-1] = -torch.inf, 1000.0
    wrapper = BatchDecodePagedTSWrapper("NHD")
    wrapper.plan(
        device="cuda",
        num_qo_heads=heads,
        num_kv_heads=1,
        head_dim=dim,
        page_size=page_size,
        q_dtype=dtype,
        out_dtype=case.out_dtype,
        mask_type="causal",
        lse_mode=mode,
        use_attention_sinks=True,
        batch_size=1,
        max_kv_len=nk,
        max_q_len=nq,
        packed_query=packed,
    )
    pages = case.block_tables[0, : (nk + page_size - 1) // page_size].long()
    k, v = (
        t[pages].transpose(1, 2).reshape(-1, 1, dim)[:nk]
        for t in (case.k_cache, case.v_cache)
    )
    q = case.q if packed or nq == 1 else case.q[0]
    ref, expected = _softmax_statistics_reference(
        q, k, v, scale=case.softmax_scale, sinks=sinks
    )
    ref *= case.output_scale
    if nq != 1 and not packed:
        ref, expected = ref[None], expected[None]
    if mode == "base2":
        expected /= math.log(2)
    lengths = torch.tensor([nk], dtype=torch.int32, device="cuda")

    def run(**kwargs):
        return wrapper.run(
            case.q,
            cache,
            lengths,
            case.block_tables,
            qo_indptr=offsets,
            softmax_scale=case.softmax_scale,
            output_scale=case.output_scale,
            attention_sinks=sinks,
            **kwargs,
        )

    out, lse = run(return_lse=True)
    state = wrapper.plan_state
    counts = (1, state.config.splits_kv, 2) if state.config.use_split_kv else (1,)
    for count in counts:
        if state.config.use_split_kv:
            wrapper.plan_state = replace(state, requested_splits=count)
        run(out=out, lse=lse)
        torch.testing.assert_close(out.float(), ref, atol=0.02, rtol=0.05)
        torch.testing.assert_close(lse, expected, atol=0.015, rtol=0.002)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run(out=out, lse=lse, validate=False)
    out.fill_(torch.nan)
    lse.fill_(torch.nan)
    graph.replay()
    torch.testing.assert_close(out.float(), ref, atol=0.02, rtol=0.05)
    torch.testing.assert_close(lse, expected, atol=0.015, rtol=0.002)

    live_pages = case.block_tables.clone()
    case.block_tables.fill_(-123)
    for inactive_length in (0, -1, torch.iinfo(torch.int32).min):
        lengths.fill_(inactive_length)
        out.fill_(8)
        lse.fill_(9)
        graph.replay()
        torch.testing.assert_close(out, torch.full_like(out, 8), rtol=0, atol=0)
        torch.testing.assert_close(lse, torch.full_like(lse, 9), rtol=0, atol=0)
    lengths.fill_(nk)
    case.block_tables.copy_(live_pages)
    out.fill_(torch.nan)
    graph.replay()
    torch.testing.assert_close(out.float(), ref, atol=0.02, rtol=0.05)
    torch.testing.assert_close(lse, expected, atol=0.015, rtol=0.002)


@_REQUIRES_PRIMTS_GPU
@pytest.mark.parametrize("packed", (False, True), ids=("uniform_q", "packed_q"))
def test_attention_ts_decode_persistent_sinks_skip_inactive_requests(packed):
    """Persistent sinks skip inactive requests in eager and graph replay."""
    from tests.attention.test_attention_ts_context import _softmax_statistics_reference

    # Two requests per SM exceed one CTA wave, so the planner persists.
    num_requests = 2 * torch.cuda.get_device_properties("cuda").multi_processor_count
    heads, dim, page_size, nk = 8, 64, 32, 257
    q_lens = tuple((3, 5, 7)[i % 3] if packed else 3 for i in range(num_requests))
    case = _make_decode_case(
        kv_lens=(nk,) * num_requests,
        num_qo_heads=heads,
        num_kv_heads=1,
        head_dim=dim,
        seq_len_q=max(q_lens),
        page_size=page_size,
        qkv_dtype=torch.bfloat16,
        out_dtype=torch.bfloat16,
        cache_form="tuple",
        mask_type="causal",
        device="cuda",
        seed=12012,
    )
    offsets = None
    if packed:
        case, offsets = _pack_decode_case(case, q_lens)
    sinks = torch.linspace(-4, 4, heads, device="cuda")
    wrapper = BatchDecodePagedTSWrapper("HND")
    wrapper.plan(
        device="cuda",
        batch_size=num_requests,
        num_qo_heads=heads,
        num_kv_heads=1,
        head_dim=dim,
        page_size=page_size,
        max_kv_len=nk,
        max_q_len=max(q_lens),
        packed_query=packed,
        q_dtype=torch.bfloat16,
        mask_type="causal",
        use_attention_sinks=True,
        split_kv=False,
    )
    assert dict(wrapper.policy)["use_persistent_scheduler"] is True

    # Tasks without skip_if still visit these tiles; they must not wait on the
    # sink barrier that the skipping tasks never reach.
    inactive = {1: 0, num_requests // 2: -1}
    lengths = torch.full((num_requests,), nk, dtype=torch.int32, device="cuda")
    for request, length in inactive.items():
        lengths[request] = length
    out = torch.full_like(case.q, 8)

    def run(*, validate=True):
        wrapper.run(
            case.q,
            (case.k_cache, case.v_cache),
            lengths,
            case.block_tables,
            qo_indptr=offsets,
            softmax_scale=case.softmax_scale,
            output_scale=case.output_scale,
            attention_sinks=sinks,
            out=out,
            validate=validate,
        )

    run()

    expected = torch.empty_like(out, dtype=torch.float32)
    pages_per_request = (nk + page_size - 1) // page_size
    bounds = offsets.tolist() if packed else None
    for request in range(num_requests):
        rows = slice(bounds[request], bounds[request + 1]) if packed else request
        pages = case.block_tables[request, :pages_per_request].long()
        k, v = (
            t[pages].transpose(1, 2).reshape(-1, 1, dim)[:nk]
            for t in (case.k_cache, case.v_cache)
        )
        ref, _ = _softmax_statistics_reference(
            case.q[rows], k, v, scale=case.softmax_scale, sinks=sinks
        )
        expected[rows] = ref * case.output_scale

    active_rows = torch.ones(out.shape[:-2], dtype=torch.bool, device=out.device)
    for request in inactive:
        rows = slice(bounds[request], bounds[request + 1]) if packed else request
        active_rows[rows] = False

    def check_output(has_inactive, sentinel):
        rows = active_rows if has_inactive else slice(None)
        torch.testing.assert_close(
            out[rows].float(), expected[rows], atol=0.02, rtol=0.05
        )
        if has_inactive:
            inactive_output = out[~active_rows]
            torch.testing.assert_close(
                inactive_output,
                torch.full_like(inactive_output, sentinel),
                rtol=0,
                atol=0,
            )

    check_output(True, 8)

    # The eager run warmed up this kernel. Replay the same graph while only
    # device metadata changes: all active, mixed inactive, then all active.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run(validate=False)
    for inactive_requests, sentinel in (({}, 8), (inactive, 9), ({}, 10)):
        lengths.fill_(nk)
        for request, length in inactive_requests.items():
            lengths[request] = length
        # A new sentinel each time exposes stale output as well as wrong writes.
        out.fill_(sentinel)
        graph.replay()
        check_output(bool(inactive_requests), sentinel)


@pytest.mark.parametrize(
    "head_dim,dtype,out_dtype,page_size,tile_q,splits,seq_len_q",
    (
        (192, torch.float16, torch.float16, 4, 64, 1, 5),
        (192, torch.bfloat16, torch.bfloat16, 8, 128, 1, 5),
        (192, _FP8, torch.bfloat16, 16, 64, 1, 5),
        (192, torch.float16, torch.float16, 32, 64, 3, 5),
        (192, torch.bfloat16, torch.bfloat16, 64, 128, 3, 5),
        (192, _FP8, torch.float16, 128, 64, 3, 5),
        (192, _FP8, _FP8, 64, 128, 1, 5),
        (192, torch.bfloat16, torch.bfloat16, 32, 16, 3, 5),
        (64, _FP8, _FP8, 4, 64, 1, 5),
        (128, _FP8, _FP8, 8, 128, 1, 5),
        (256, _FP8, torch.float16, 16, 64, 1, 5),
        (128, _FP8, _FP8, 64, 64, 3, 5),
        (128, _FP8, torch.float16, 64, 64, 4, 8),
        (256, _FP8, torch.float16, 128, 128, 3, 5),
        (64, _FP8, _FP8, 4, 8, 4, 1),
        (256, _FP8, torch.float16, 128, 8, 4, 1),
        (256, _FP8, torch.float16, 8, 64, 4, 1),
    ),
)
@pytest.mark.arch_blackwell
@_REQUIRES_PRIMTS_GPU
def test_attention_ts_decode_paged_keeps_partial_query_groups(
    monkeypatch, head_dim, dtype, out_dtype, page_size, tile_q, splits, seq_len_q
):
    """Fixed-Q MMA handles partial groups and paged direct/GMEM reduction."""
    case = _make_decode_case(
        device="cuda",
        **_case(
            2,
            2051,
            tile_q if seq_len_q == 1 else 16,
            head_dim,
            dtype,
            59200 + page_size,
            num_kv_heads=1 if seq_len_q == 1 else 2,
            seq_len_q=seq_len_q,
            out_dtype=out_dtype,
            page_size=page_size,
            mask_type="causal",
        ),
    )
    original = decode_selection.make_decode_config

    def configured(*args, **kwargs):
        profile = dict(
            use_keeps_mma_ab=tile_q >= 64,
            tile_size_q=tile_q,
            tile_size_kv=128,
            groups_tokens_heads_q=seq_len_q > 1 or tile_q == 8,
            use_persistent_scheduler=False,
        )
        kwargs["args"] = (kwargs["args"], profile) if kwargs.get("args") else profile
        kwargs.update(
            split_kv_mode="gmem_reduction_with_separate_kernel"
            if splits > 1
            else "disabled",
            splits_kv=splits,
            max_splits_kv=splits,
            auto_tuner=False,
        )
        return original(*args, **kwargs)

    _patch_decode_config(monkeypatch, "make_decode_config", configured)
    resolve_decode_launch_spec.cache_clear()
    get_compiled_decode.cache_clear()
    try:
        _exercise_auto_case(case, exercise_all_paths=True, dynamic_kv=True)
    finally:
        resolve_decode_launch_spec.cache_clear()
        get_compiled_decode.cache_clear()


@pytest.mark.parametrize("kv_len", (8193, 163840, 1048576))
@pytest.mark.parametrize("dtype", (torch.bfloat16, _FP8), ids=("bf16", "fp8"))
@pytest.mark.arch_blackwell
@_REQUIRES_PRIMTS_GPU
def test_attention_ts_decode_window_long_context(kv_len, dtype):
    """Read the actual long-cache tail, not just a large planning bound."""
    _check_window_grouped_graph_live_metadata(
        192, 4, 1, 4, 64, 511, dtype, kv_lengths=(kv_len,)
    )


@pytest.mark.parametrize("dtype", (torch.bfloat16, _FP8), ids=("bf16", "fp8"))
@pytest.mark.arch_blackwell
@_REQUIRES_PRIMTS_GPU
def test_attention_ts_decode_window_ignores_evicted_pages(dtype):
    """Recycled pages before the live window must not contaminate PV with NaNs."""
    _check_window_grouped_graph_live_metadata(
        192,
        16,
        1,
        4,
        32,
        511,
        dtype,
        kv_lengths=(1024, 1059),
        poison_evicted_pages=True,
    )


@_REQUIRES_PRIMTS_GPU
@pytest.mark.parametrize("out_dtype", (torch.bfloat16, _FP8))
def test_attention_ts_decode_fp8_speculative_runtime_reduction(out_dtype):
    """Small runtime split grids preserve FP8-P accuracy and graph replay."""
    case = _make_decode_case(
        kv_lens=(16384,) * 8,
        num_qo_heads=96,
        num_kv_heads=8,
        head_dim=128,
        seq_len_q=8,
        page_size=32,
        qkv_dtype=_FP8,
        out_dtype=out_dtype,
        cache_form="tuple",
        mask_type="causal",
        device="cuda",
        seed=710628,
    )
    wrapper = _plan_case(case, max_kv_len=16384)
    _exercise_public_paths(
        wrapper,
        case,
        case.seq_lens_kv,
        max_kv_len=16384,
        exercise_all_paths=True,
    )


@_REQUIRES_PRIMTS_GPU
def test_decode_global_scales_graph_and_prepared(monkeypatch):
    """Device scales stay live through the standalone reducer and prepared API."""
    original = decode_selection.make_decode_config

    def configured(*args, **kwargs):
        profile = dict(
            use_keeps_mma_ab=False,
            tile_size_q=16,
            tile_size_kv=128,
            use_persistent_scheduler=False,
        )
        kwargs["args"] = (kwargs["args"], profile) if kwargs.get("args") else profile
        kwargs.update(
            split_kv_mode="gmem_reduction_with_separate_kernel",
            splits_kv=2,
            max_splits_kv=2,
            auto_tuner=False,
        )
        return original(*args, **kwargs)

    _patch_decode_config(monkeypatch, "make_decode_config", configured)
    resolve_decode_launch_spec.cache_clear()
    try:
        generator = torch.Generator(device="cuda").manual_seed(81)
        dtype = torch.bfloat16
        q = (torch.randn((1, 8, 128), device="cuda", generator=generator) * 0.5).to(
            dtype
        )
        k = (
            torch.randn((128, 1, 16, 128), device="cuda", generator=generator) * 0.5
        ).to(dtype)
        v = torch.randn(k.shape, device="cuda", generator=generator).to(dtype)
        lengths = torch.tensor([2048], dtype=torch.int32, device="cuda")
        table = torch.arange(128, dtype=torch.int32, device="cuda").view(1, -1)
        out = torch.empty(q.shape, dtype=torch.bfloat16, device="cuda")
        scales = dict(
            softmax_scale=torch.tensor(0.125, device="cuda"),
            output_scale=torch.tensor(0.75, device="cuda"),
        )
        wrapper = BatchDecodePagedTSWrapper()
        wrapper.plan(
            "cuda",
            1,
            8,
            1,
            128,
            16,
            2048,
            q_dtype=dtype,
            k_dtype=dtype,
            v_dtype=dtype,
            out_dtype=out.dtype,
            **scales,
        )
        assert wrapper.plan_state.config.use_separate_reduction_kernel
        args = (q, (k, v), lengths, table)

        def check(sm, output):
            scores = q[0].float() @ k[:, 0].reshape(-1, 128).float().T * sm
            expected = (scores.softmax(-1) @ v[:, 0].reshape(-1, 128).float() * output)[
                None
            ]
            torch.testing.assert_close(out.float(), expected, atol=0.02, rtol=0.05)

        wrapper.run(*args, out=out)
        check(0.125, 0.75)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            wrapper.run(*args, out=out, validate=False)
        for scale in scales.values():
            scale.mul_(1.5)
        graph.replay()
        check(0.1875, 1.125)
        workspace = wrapper.plan_state.workspace_buffer
        batch_decode_with_paged_kv_cache(
            q,
            (k, v),
            table,
            lengths,
            max_kv_len=2048,
            out=out,
            workspace_buffer=workspace,
            validate=False,
            **scales,
        )
        check(0.1875, 1.125)
        prepared = prepare_prims_ts_batch_decode_with_kv_cache(
            q,
            (k, v),
            workspace,
            table,
            lengths,
            2048,
            out=out,
            **scales,
        )
        prepared_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(prepared_graph):
            prepared.run(q, (k, v), out=out, validate=False)
        for scale in scales.values():
            scale.mul_(0.5)
        prepared_graph.replay()
        check(0.09375, 0.5625)
        # The checked run rejects per-run K/V that differ from the prepared ones.
        with pytest.raises(ValueError, match="prepared dtype"):
            prepared.run(q, (k, v.half()), out=out)
    finally:
        resolve_decode_launch_spec.cache_clear()


def test_attention_ts_decode_fixed_q_prepares_without_route_offset_table(monkeypatch):
    """Dense fixed Q derives its Q offsets from the query extent: preparing it
    binds the workspace placeholder and creates no route offset table."""
    from flashinfer.attention.prims_ts.common import workspace as prims_ts_workspace

    generator = torch.Generator(device="cuda").manual_seed(83)
    dtype = torch.bfloat16
    batch, heads, head_dim, page_size, pages = 3, 8, 128, 16, 4
    max_kv_len = pages * page_size
    q = (
        torch.randn((batch, heads, head_dim), device="cuda", generator=generator) * 0.5
    ).to(dtype)
    k = (
        torch.randn(
            (batch * pages, 1, page_size, head_dim), device="cuda", generator=generator
        )
        * 0.5
    ).to(dtype)
    v = torch.randn(k.shape, device="cuda", generator=generator).to(dtype)
    lengths = torch.full((batch,), max_kv_len, dtype=torch.int32, device="cuda")
    table = torch.arange(batch * pages, dtype=torch.int32, device="cuda").view(
        batch, -1
    )
    out = torch.empty(q.shape, dtype=dtype, device="cuda")
    wrapper = BatchDecodePagedTSWrapper()
    wrapper.plan(
        "cuda",
        batch,
        heads,
        1,
        head_dim,
        page_size,
        max_kv_len,
        q_dtype=dtype,
        k_dtype=dtype,
        v_dtype=dtype,
        out_dtype=dtype,
    )
    workspace = wrapper.plan_state.workspace_buffer

    def check():
        keys = k[table.long()].reshape(batch, -1, head_dim).float()
        values = v[table.long()].reshape(batch, -1, head_dim).float()
        scores = q.float() @ keys.transpose(1, 2) * head_dim**-0.5
        expected = scores.softmax(-1) @ values
        torch.testing.assert_close(out.float(), expected, atol=0.02, rtol=0.05)

    monkeypatch.setattr(prims_ts_workspace, "STRIDED_OFFSET_CACHE", {})
    plan = prepare_prims_ts_batch_decode_with_kv_cache(
        q, (k, v), workspace, table, lengths, max_kv_len, out=out
    )
    assert plan.qo_indptr is None
    assert prims_ts_workspace.STRIDED_OFFSET_CACHE == {}
    out.fill_(float("nan"))
    plan.run(q, (k, v), out=out)
    check()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        plan.run(q, (k, v), out=out, validate=False)
    q.copy_(
        (
            torch.randn((batch, heads, head_dim), device="cuda", generator=generator)
            * 0.5
        ).to(dtype)
    )
    out.fill_(float("nan"))
    graph.replay()
    check()
    assert prims_ts_workspace.STRIDED_OFFSET_CACHE == {}


@pytest.mark.parametrize(
    "head_dim,keeps,tile,overrides,error",
    (
        (128, True, 64, {"transformed_kv_stages": 0}, None),
        (256, True, 64, {"transformed_kv_stages": 0}, None),
        (128, True, 64, {"transformed_kv_stages": 3}, None),
        (256, True, 64, {"transformed_kv_stages": 3}, None),
        (128, True, 64, {"transform_kv1_num_warps": 2}, "KeepsMmaAb transform-KV"),
        (256, True, 64, {"transform_kv1_num_warps": 2}, "KeepsMmaAb transform-KV"),
        (128, False, 48, {"tmem_stats_cols": 24}, "sufficient TMEM"),
        (128, False, 48, {"tmem_stats_cols": 31}, "sufficient TMEM"),
        (128, False, 48, {"tmem_stats_cols": 32}, None),
    ),
)
def test_attention_ts_decode_nvfp4_resource_overrides(
    head_dim, keeps, tile, overrides, error
):
    """Explicit NVFP4 resources honor auto depth and reject incomplete coverage."""

    def make_config():
        return make_decode_config(
            headdim=head_dim,
            args={
                "use_keeps_mma_ab": keeps,
                "groups_tokens_heads_q": True,
                "tile_size_q": tile,
                "kv_stages": 4,
                "use_persistent_scheduler": False,
                **overrides,
            },
            seq_len_q=6 if tile == 48 else 8,
            seq_len_kv=769,
            batch_size=2,
            num_heads_q=8,
            num_heads_kv=1,
            q_dtype=Float8E4M3FN,
            k_dtype=Float4E2M1FN,
            v_dtype=Float4E2M1FN,
            o_dtype=BFloat16,
            qkv_layout="pagedKv",
            num_tokens_per_page=64,
            mask_type="causal",
            split_kv_mode="disabled",
            auto_tuner=False,
        )

    if error is not None:
        with pytest.raises(ValueError, match=error):
            make_config()
    else:
        cfg = make_config()
        if "transformed_kv_stages" in overrides:
            requested = overrides["transformed_kv_stages"]
            assert cfg.transformed_kv_stages > 0
            if requested:
                assert cfg.transformed_kv_stages == requested


def _resolve_d512_decode_policy(
    monkeypatch,
    *,
    batch_size,
    num_heads_q,
    seq_len_q,
    kv_dtype_key,
    max_kv_len,
    return_spec=False,
):
    """Resolve the automatic D512 launch spec on a mocked 148-SM SM100 device."""
    from contextlib import nullcontext

    _patch_decode_config(
        monkeypatch,
        "get_max_active_clusters_for_cluster_size",
        lambda cluster_size: 148 // cluster_size,
    )

    class _B200Hardware:
        def get_device_multiprocessor_count(self) -> int:
            return 148

    monkeypatch.setattr(fmha_decode_config.utils, "HardwareInfo", _B200Hardware)
    monkeypatch.setattr(torch.cuda, "device", lambda *_args, **_kwargs: nullcontext())
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_args: (10, 0))
    # Split plans clamp the fanout to the device SM count.
    _patch_decode(monkeypatch, "get_device_sm_count", lambda _device: 148)
    decode_launch.resolve_decode_launch_spec.cache_clear()
    try:
        spec = decode_launch.resolve_decode_launch_spec(
            0,
            batch_size,
            num_heads_q,
            4,
            512,
            64,
            max_kv_len,
            seq_len_q,
            "float8_e4m3fn",
            kv_dtype_key,
            kv_dtype_key,
            "bfloat16",
            "HND",
            "causal",
            False,
            -1,
        )
        return spec if return_spec else spec.config
    finally:
        decode_launch.resolve_decode_launch_spec.cache_clear()


@pytest.mark.parametrize(
    ("batch_size", "max_kv_len"),
    (
        (8, 32768),
        (16, 32768),
        (32, 32768),
        (13, 8192),
        (8, 262144),
        (16, 262144),
        (32, 262144),
    ),
)
@pytest.mark.parametrize("kv_dtype_key", ("float4_e2m1fn", "float8_e4m3fn"))
def test_attention_ts_decode_d512_q8_auto_selects_grouped_keeps(
    monkeypatch, batch_size, kv_dtype_key, max_kv_len
):
    """Eight-token D512 decode at eight Q heads per KV head runs grouped Keeps Q64.

    Underfilled grids (B13, or a plan made at the model context) keep Keeps.
    """
    spec = _resolve_d512_decode_policy(
        monkeypatch,
        batch_size=batch_size,
        num_heads_q=32,
        seq_len_q=8,
        kv_dtype_key=kv_dtype_key,
        max_kv_len=max_kv_len,
        return_spec=True,
    )
    cfg = spec.config
    assert cfg.use_keeps_mma_ab
    assert cfg.groups_tokens_heads_q
    assert cfg.tile_size_q == 64
    assert not cfg.use_cluster_smem_reduction
    nvfp4_splits = {(13, 8192): 5, (8, 262144): 9, (16, 262144): 9, (32, 262144): 8}
    if kv_dtype_key == "float4_e2m1fn" and (batch_size, max_kv_len) in nvfp4_splits:
        # Underfilled grids keep the multi-wave split fanout, not one-wave Keeps.
        assert cfg.use_split_kv
        assert spec.requested_splits == nvfp4_splits[(batch_size, max_kv_len)]
    if cfg.use_split_kv:
        # D512 Keeps publishes partials for the standalone reducer, whose
        # tail is shorter than the in-kernel GMEM reduction.
        assert cfg.use_separate_reduction_kernel


def test_attention_ts_decode_d512_keeps_policy_scope(monkeypatch):
    """D512 Keeps stays limited to the qualified head ratio and token counts."""
    wide = _resolve_d512_decode_policy(
        monkeypatch,
        batch_size=16,
        num_heads_q=64,
        seq_len_q=8,
        kv_dtype_key="float4_e2m1fn",
        max_kv_len=32768,
    )
    assert not wide.use_keeps_mma_ab
    # Ratios above 32 take the wide-head fallback, which also stays off D512
    # grouped Keeps.
    wider = _resolve_d512_decode_policy(
        monkeypatch,
        batch_size=4,
        num_heads_q=160,
        seq_len_q=8,
        kv_dtype_key="float4_e2m1fn",
        max_kv_len=32768,
    )
    assert not (wider.use_keeps_mma_ab and wider.groups_tokens_heads_q)
    single = _resolve_d512_decode_policy(
        monkeypatch,
        batch_size=32,
        num_heads_q=32,
        seq_len_q=1,
        kv_dtype_key="float4_e2m1fn",
        max_kv_len=32768,
    )
    assert not single.use_keeps_mma_ab
    assert single.tile_size_q == 8
    with pytest.raises(ValueError, match="PrimTS head_dim=512"):
        _resolve_d512_decode_policy(
            monkeypatch,
            batch_size=16,
            num_heads_q=64,
            seq_len_q=8,
            kv_dtype_key="float8_e4m3fn",
            max_kv_len=32768,
        )


@_REQUIRES_BLACKWELL_PRIMTS_GPU
@pytest.mark.parametrize(
    ("kv_lens", "seq_len_q", "mask_type", "out_dtype"),
    (
        ((8192, 4100), 8, "causal", torch.bfloat16),
        ((3000,) * 16, 8, "dense", torch.bfloat16),
        ((4097, 1025, 520), 5, "causal", torch.float16),
    ),
)
def test_attention_ts_decode_d512_fp8_kv_grouped_keeps(
    kv_lens, seq_len_q, mask_type, out_dtype
):
    """Stored FP8 K/V D512 grouped Keeps matches the reference, including LSE."""
    from tests.attention.test_attention_ts_context import (
        _softmax_statistics_reference,
    )

    case = _make_decode_case(
        kv_lens=kv_lens,
        num_qo_heads=32,
        num_kv_heads=4,
        head_dim=512,
        seq_len_q=seq_len_q,
        page_size=64,
        qkv_dtype=_FP8,
        out_dtype=out_dtype,
        cache_form="tuple",
        mask_type=mask_type,
        device="cuda",
        seed=9602,
    )
    wrapper = _plan_case(case, max_kv_len=max(kv_lens), lse_mode="base2")
    policy = dict(wrapper.policy)
    assert policy["mma_variant"] == "keeps_mma_ab"
    assert int(policy["tile_size_q"]) == 64
    # The FP8 oracle models P quantization per split and per K/V instance
    # stream, so build it from the planned partition.
    case = _with_reference(
        case,
        splits_kv=wrapper.plan_state.requested_splits,
        num_insts_kv=int(policy["num_insts_kv"]),
        q_tokens_per_cta=int(policy["tile_size_q"]) // 8,
    )
    lse = torch.full(case.q.shape[:-1], torch.nan, device="cuda")
    out = torch.empty_like(case.q, dtype=out_dtype)
    wrapper.run(
        case.q,
        case.paged_kv_cache,
        case.seq_lens_kv,
        case.block_tables,
        softmax_scale=case.softmax_scale,
        output_scale=case.output_scale,
        out=out,
        lse=lse,
    )
    _assert_case_correct(out, case)

    # Base-2 LSE of the scaled scores per (request, token, Q head); causal rows
    # see the prefix that ends at their own position.
    for batch, length in enumerate(kv_lens):
        pages = case.block_tables[batch, : (length + 63) // 64].long()
        keys = case.k_cache[pages].transpose(1, 2).reshape(-1, 4, 512)[:length]
        _, stats = _softmax_statistics_reference(
            case.q[batch],
            keys,
            torch.zeros_like(keys, dtype=torch.float32),
            scale=case.softmax_scale,
            sinks=torch.full((32,), -torch.inf, device="cuda"),
            causal=mask_type == "causal",
        )
        torch.testing.assert_close(
            lse[batch], stats / math.log(2), atol=2e-2, rtol=2e-3
        )


@_REQUIRES_PRIMTS_GPU
@pytest.mark.parametrize(
    "head_dim,tile_size_q,seq_len_q,seq_len_kv,heads_q_per_kv,output_dtype,split_kv_mode,page_size,use_keeps_mma_ab",
    (
        (128, 48, 6, 65, 8, torch.float16, "disabled", 64, False),
        (256, 48, 7, 769, 16, torch.bfloat16, "gmem_reduction", 32, False),
        (
            128,
            48,
            7,
            769,
            8,
            torch.float16,
            "gmem_reduction_with_separate_kernel",
            64,
            False,
        ),
        (128, 64, 6, 769, 8, torch.float16, "gmem_reduction", 32, False),
        (
            128,
            64,
            8,
            8193,
            8,
            torch.float16,
            "gmem_reduction_with_separate_kernel",
            64,
            False,
        ),
        (256, 64, 6, 65, 16, torch.bfloat16, "disabled", 64, False),
        (128, 128, 12, 769, 8, torch.float16, "disabled", 64, False),
        (
            256,
            128,
            7,
            8193,
            16,
            torch.bfloat16,
            "gmem_reduction_with_separate_kernel",
            32,
            False,
        ),
        (512, 64, 6, 769, 8, torch.float16, "gmem_reduction", 16, False),
        # Page64 enables D512 V-scale swizzling. Five/six query tokens exercise
        # partial/aligned 16-row output bands, including LSE publication.
        (512, 64, 5, 769, 8, torch.float16, "disabled", 64, False),
        (512, 64, 6, 769, 8, torch.float16, "disabled", 64, False),
        (512, 128, 12, 769, 8, torch.float16, "disabled", 32, False),
        # Keeps Q64 with SMEM-converted NVFP4 K/V: per-instance converters at
        # D128, separate K and V converters at D256.
        (128, 64, 8, 769, 8, torch.float16, "disabled", 64, True),
        (128, 64, 7, 8193, 8, torch.bfloat16, "gmem_reduction", 32, True),
        (
            128,
            64,
            8,
            8193,
            8,
            torch.float16,
            "gmem_reduction_with_separate_kernel",
            16,
            True,
        ),
        (256, 64, 8, 769, 8, torch.bfloat16, "disabled", 64, True),
        (256, 64, 7, 8193, 16, torch.float16, "gmem_reduction", 32, True),
        # D512 Keeps Q64: O head-dim stages 2/3 in TMEM lanes 16-31.
        (512, 64, 8, 769, 8, torch.bfloat16, "disabled", 64, True),
        (512, 64, 5, 769, 8, torch.float16, "disabled", 64, True),
        (512, 64, 8, 8193, 8, torch.bfloat16, "gmem_reduction", 64, True),
        (
            512,
            64,
            8,
            8193,
            8,
            torch.bfloat16,
            "gmem_reduction_with_separate_kernel",
            64,
            True,
        ),
        (
            512,
            64,
            5,
            8193,
            8,
            torch.float16,
            "gmem_reduction_with_separate_kernel",
            64,
            True,
        ),
        (
            512,
            64,
            12,
            8193,
            8,
            torch.bfloat16,
            "gmem_reduction_with_separate_kernel",
            64,
            True,
        ),
    ),
)
def test_attention_ts_decode_large_tile_size_q(
    monkeypatch,
    head_dim: int,
    tile_size_q: int,
    split_kv_mode: str,
    heads_q_per_kv: int,
    output_dtype: torch.dtype,
    seq_len_kv: int,
    seq_len_q: int,
    page_size: int,
    use_keeps_mma_ab: bool,
) -> None:
    """Q48/Q64/Q128 NVFP4 tiles preserve every row through tails and split merge."""

    def make_config():
        return make_decode_config(
            headdim=head_dim,
            args={
                "use_keeps_mma_ab": use_keeps_mma_ab,
                "groups_tokens_heads_q": True,
                "tile_size_q": tile_size_q,
                "use_persistent_scheduler": False,
            },
            seq_len_q=seq_len_q,
            seq_len_kv=seq_len_kv,
            batch_size=2,
            num_heads_q=heads_q_per_kv,
            num_heads_kv=1,
            q_dtype=Float8E4M3FN,
            k_dtype=Float4E2M1FN,
            v_dtype=Float4E2M1FN,
            o_dtype=Float16 if output_dtype == torch.float16 else BFloat16,
            qkv_layout="pagedKv",
            num_tokens_per_page=page_size,
            mask_type="causal",
            split_kv_mode=split_kv_mode,
            splits_kv=2 if split_kv_mode != "disabled" else -1,
            max_splits_kv=2 if split_kv_mode != "disabled" else None,
            auto_tuner=False,
            split_kv=split_kv_mode != "disabled",
        )

    if head_dim == 512 and tile_size_q == 128:
        with pytest.raises(ValueError, match="O stages cannot wrap TMEM rows"):
            make_config()
        return
    cfg = make_config()
    spec = decode_launch.decode_launch_spec_from_config(
        cfg,
        batch_size=2,
        num_qo_heads=heads_q_per_kv,
        num_kv_heads=1,
        head_dim=head_dim,
        seq_len_q=seq_len_q,
        max_active_clusters=fmha_decode_config.get_max_active_clusters_for_cluster_size(
            1
        ),
    )
    _patch_decode(
        monkeypatch, "resolve_decode_launch_spec", lambda *_args, **_kwargs: spec
    )
    case, scale_factors = _make_mixed_precision_decode_case(
        batch_size=2,
        seq_len_kv=seq_len_kv,
        num_qo_heads=heads_q_per_kv,
        num_kv_heads=1,
        head_dim=head_dim,
        seq_len_q=seq_len_q,
        page_size=page_size,
        q_dtype=_FP8,
        kv_dtype=torch.uint8,
        out_dtype=output_dtype,
        device="cuda",
        seed=6979,
        splits_kv=cfg.splits_kv,
        num_insts_kv=cfg.num_insts_kv,
        q_tokens_per_cta=cfg.q_tokens_per_cta,
        mask_type="causal",
    )
    check_lse = not cfg.use_split_kv and not use_keeps_mma_ab
    wrapper = _plan_case(
        case,
        max_kv_len=seq_len_kv,
        kv_scale_factors=scale_factors,
        lse_mode="base2" if check_lse else "none",
    )
    out = torch.empty_like(case.q, dtype=output_dtype)
    lse = None
    if check_lse:
        from tests.attention.test_attention_ts_context import (
            _softmax_statistics_reference,
        )

        lse = torch.full(case.q.shape[:-1], torch.nan, device="cuda")
        k_cache = _dequantize_nvfp4_cache(case.k_cache, scale_factors[0], _FP8)
        expected_lse = []
        sinks = torch.full((heads_q_per_kv,), -torch.inf, device="cuda")
        for batch in range(case.q.shape[0]):
            length = int(case.seq_lens_kv[batch])
            pages = case.block_tables[batch, : (length + page_size - 1) // page_size]
            keys = k_cache[pages.long()].transpose(1, 2).reshape(-1, 1, head_dim)
            keys = keys[:length]
            # One-token decode stores Q as [batch, heads, dim].
            _, stats = _softmax_statistics_reference(
                case.q[batch].reshape(seq_len_q, heads_q_per_kv, head_dim),
                keys,
                torch.zeros_like(keys, dtype=torch.float32),
                scale=case.softmax_scale,
                sinks=sinks,
            )
            expected_lse.append((stats / math.log(2)).reshape(lse.shape[1:]))
        expected_lse = torch.stack(expected_lse)

    def run():
        return wrapper.run(
            case.q,
            case.paged_kv_cache,
            case.seq_lens_kv,
            case.block_tables,
            softmax_scale=case.softmax_scale,
            output_scale=case.output_scale,
            kv_scale_factors=scale_factors,
            out=out,
            lse=lse,
            validate=False,
        )

    run()
    _assert_case_correct(out, case)
    if check_lse:
        torch.testing.assert_close(lse, expected_lse, atol=0.015, rtol=0.002)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    out.fill_(float("nan"))
    if check_lse:
        lse.fill_(torch.nan)
    graph.replay()
    torch.cuda.synchronize()
    _assert_case_correct(out, case)
    if check_lse:
        torch.testing.assert_close(lse, expected_lse, atol=0.015, rtol=0.002)


@_REQUIRES_PRIMTS_GPU
@pytest.mark.parametrize(
    ("use_keeps_mma_ab", "tile_size_q", "seq_len_q", "overrides"),
    (
        (False, 8, 1, {"use_permuted_packed_k_order": True}),
        (
            True,
            64,
            8,
            {"use_permuted_packed_k_order": True, "use_permuted_packed_v_order": True},
        ),
    ),
)
def test_attention_ts_decode_nvfp4_d512_even_odd_order_opt_in(
    monkeypatch, use_keeps_mma_ab, tile_size_q, seq_len_q, overrides
) -> None:
    """The opt-in even-then-odd K/V order (padded multiply) matches the reference."""
    module = sys.modules[__name__]
    original_make_decode_config = module.make_decode_config
    resolved = []

    def make_with_overrides(*args, **kwargs):
        kwargs["args"] = {**kwargs["args"], **overrides}
        cfg = original_make_decode_config(*args, **kwargs)
        resolved.append(cfg)
        return cfg

    monkeypatch.setattr(module, "make_decode_config", make_with_overrides)
    test_attention_ts_decode_large_tile_size_q(
        monkeypatch,
        head_dim=512,
        tile_size_q=tile_size_q,
        split_kv_mode="disabled",
        heads_q_per_kv=8,
        output_dtype=torch.bfloat16,
        seq_len_kv=769,
        seq_len_q=seq_len_q,
        page_size=64,
        use_keeps_mma_ab=use_keeps_mma_ab,
    )
    assert resolved and resolved[-1].uses_permuted_packed_k_order
    assert resolved[-1].uses_permuted_packed_v_order == use_keeps_mma_ab


@_REQUIRES_PRIMTS_GPU
@pytest.mark.parametrize("queries", (1, 12), ids=lambda value: f"q{value}")
@pytest.mark.parametrize("page", (64, 128), ids=lambda value: f"p{value}")
def test_attention_ts_decode_large_grouped_nvfp4_grid(queries: int, page: int):
    """Padded Q1 and large grouped grids share public workspace and graph paths."""
    batch, heads_q, heads_kv, dim, context = 64, 32, 4, 256, 2048
    spec = resolve_decode_launch_spec(
        torch.cuda.current_device(),
        batch,
        heads_q,
        heads_kv,
        dim,
        page,
        context,
        queries,
        "float8_e4m3fn",
        "float4_e2m1fn",
        "float4_e2m1fn",
        "bfloat16",
        "HND",
        "dense",
        False,
        -1,
    )
    case, scales = _make_mixed_precision_decode_case(
        batch_size=batch,
        seq_len_kv=context,
        num_qo_heads=heads_q,
        num_kv_heads=heads_kv,
        head_dim=dim,
        seq_len_q=queries,
        page_size=page,
        q_dtype=_FP8,
        kv_dtype=torch.uint8,
        out_dtype=torch.bfloat16,
        device="cuda",
        seed=9311,
        splits_kv=spec.requested_splits or 1,
        num_insts_kv=spec.config.num_insts_kv,
        q_tokens_per_cta=spec.config.q_tokens_per_cta,
        mask_type="dense",
    )
    _check_workspace_and_graph(
        case,
        scales,
        seq_len_kv=context,
        seq_len_q=queries,
        page_size=page,
    )


@_REQUIRES_PRIMTS_GPU
@pytest.mark.parametrize(("seq_len_q", "num_qo_heads"), ((8, 128), (4, 256)))
def test_attention_ts_decode_fp8_q128_streamed_swaps_causal(
    monkeypatch, seq_len_q: int, num_qo_heads: int
):
    """FP8 Swaps Q128 streams Q32 score bands and masks only boundary tiles.

    Unaligned causal lengths put per-row causal ends inside one K tile, so
    both the masked and the skipped per-band branches run.
    """
    case = _make_decode_case(
        kv_lens=(1000, 2055, 4099, 3001),
        num_qo_heads=num_qo_heads,
        num_kv_heads=8,
        head_dim=128,
        seq_len_q=seq_len_q,
        page_size=32,
        qkv_dtype=_FP8,
        out_dtype=torch.bfloat16,
        cache_form="tuple",
        mask_type="causal",
        device="cuda",
        seed=921121,
    )
    policy = _exercise_explicit_profile_case(
        monkeypatch,
        case,
        {
            "use_keeps_mma_ab": False,
            "tile_size_q": 128,
            "tile_size_kv": 128,
            "use_persistent_scheduler": False,
        },
    )
    assert policy["mma_variant"] == "swaps_mma_ab"
    assert (policy["tile_size_q"], policy["num_insts_kv"]) == (128, 1)


# ---------------------------------------------------------------------------
# MXFP8 output
# ---------------------------------------------------------------------------

_E8M0 = torch.float8_e8m0fnu


def _mxfp8_carrier(qkv_dtype: torch.dtype) -> torch.dtype:
    """The 16-bit output plan that an MXFP8-output plan shares."""
    return torch.float16 if qkv_dtype == torch.float16 else torch.bfloat16


def _mxfp8_relative_l2(qkv_dtype: torch.dtype) -> float:
    return 0.1 if qkv_dtype == _FP8 else 0.05


@pytest.mark.parametrize(
    (
        "case_kwargs",
        "expected_policy",
        "correction_pattern",
        "exercise_all_paths",
    ),
    _FMHA_CASES,
)
@_REQUIRES_PRIMTS_GPU
def test_attention_ts_decode_mxfp8_output(
    case_kwargs,
    expected_policy,
    correction_pattern,
    exercise_all_paths,
):
    """MXFP8 output keeps its 16-bit plan and quantizes every final store.

    The rows cover Swaps and Keeps tiles, KV256, direct and CLC launches, and
    the fused, cluster and standalone split-KV reducers.
    """
    del correction_pattern, exercise_all_paths
    carrier = _mxfp8_carrier(case_kwargs["qkv_dtype"])
    case = _make_decode_case(device="cuda", **{**case_kwargs, "out_dtype": carrier})
    max_kv_len = max(case_kwargs["kv_lens"])
    outputs = {}
    policies = {}
    for out_dtype, out_scale_dtype in ((carrier, None), (_FP8, _E8M0)):
        wrapper = _plan_case(
            replace(case, out_dtype=out_dtype),
            max_kv_len=max_kv_len,
            out_scale_dtype=out_scale_dtype,
        )
        policies[out_scale_dtype] = dict(wrapper.policy)
        outputs[out_scale_dtype] = _run_case(wrapper, case)
    assert policies[_E8M0] == policies[None]
    # The expected policies belong to each case's own output dtype. MXFP8
    # plans its 16-bit carrier, which can select differently (an FP8- or
    # FP16-output case under a BF16 carrier), so the exact B200 policy
    # applies only when the two dtypes match.
    _assert_auto_policy(
        policies[_E8M0],
        expected_policy if case_kwargs["out_dtype"] == carrier else {},
        device=case.q.device,
    )

    out, out_scale = outputs[_E8M0]
    assert out.dtype == _FP8 and out.shape == case.q.shape
    assert out_scale.dtype == _E8M0
    assert_mxfp8_output(
        out,
        out_scale,
        case.reference_real,
        max_relative_l2=_mxfp8_relative_l2(case_kwargs["qkv_dtype"]),
    )
    assert_mxfp8_matches_quantized(out, out_scale, outputs[None])


@_REQUIRES_PRIMTS_GPU
def test_attention_ts_decode_mxfp8_output_public_paths():
    """Packed Q, caller buffers, the one-shot API with a uint8 scale buffer,
    workspace sizing, graph replay and inactive requests follow the MXFP8
    output contract."""
    case = _make_decode_case(
        kv_lens=(700, 650, 811, 900),
        num_qo_heads=32,
        num_kv_heads=4,
        head_dim=128,
        seq_len_q=3,
        page_size=32,
        qkv_dtype=torch.bfloat16,
        out_dtype=torch.bfloat16,
        cache_form="tuple",
        mask_type="causal",
        device="cuda",
        seed=20261109,
    )
    case, qo_indptr = _pack_decode_case(case, (3, 1, 2, 3))
    total_q = int(case.q.shape[0])
    scale_cols = 32 * 128 // 32
    padded_scales = (total_q + 127) // 128 * 128 * scale_cols
    wrapper = BatchDecodePagedTSWrapper(kv_layout="HND")
    wrapper.plan(
        case.q.device,
        4,
        32,
        4,
        128,
        32,
        900,
        packed_query=True,
        max_q_len=3,
        q_dtype=torch.bfloat16,
        out_dtype=_FP8,
        out_scale_dtype=_E8M0,
        mask_type="causal",
        lse_mode="base2",
    )
    out = torch.empty(case.q.shape, dtype=_FP8, device="cuda")
    out_scale_bytes = torch.full(
        (padded_scales,), 0xEE, dtype=torch.uint8, device="cuda"
    )
    out_scale = out_scale_bytes.view(_E8M0)
    result = wrapper.run(
        case.q,
        case.paged_kv_cache,
        case.seq_lens_kv,
        case.block_tables,
        qo_indptr=qo_indptr,
        out=out,
        out_scale=out_scale,
        return_lse=True,
    )
    assert len(result) == 3
    assert result[0] is out and result[1] is out_scale
    assert_mxfp8_output(out, out_scale, case.reference_real, max_relative_l2=0.05)
    padding = ~written_scale_mask(total_q, scale_cols, out_scale.device)
    assert bool((out_scale_bytes[padding] == 0xEE).all())

    # Workspace sizing follows the 16-bit carrier plan.
    sizing = dict(
        qo_indptr=qo_indptr,
        max_q_len=3,
        q_dtype=torch.bfloat16,
        mask_type="causal",
        device=case.q.device,
    )
    workspace_size = get_prims_ts_batch_decode_workspace_size(
        4, 32, 4, 128, 32, 900, out_dtype=_FP8, out_scale_dtype=torch.uint8, **sizing
    )
    assert workspace_size == get_prims_ts_batch_decode_workspace_size(
        4, 32, 4, 128, 32, 900, out_dtype=torch.bfloat16, **sizing
    )
    workspace = torch.zeros(workspace_size, dtype=torch.int8, device="cuda")
    one_shot_out = torch.empty_like(out)
    one_shot_scale = torch.empty_like(out_scale_bytes)

    # The one-shot API infers E4M3 data from the uint8 (MXFP8) scale buffer.
    def one_shot():
        return batch_decode_with_paged_kv_cache(
            case.q,
            case.paged_kv_cache,
            case.block_tables,
            case.seq_lens_kv,
            qo_indptr=qo_indptr,
            max_q_len=3,
            max_kv_len=900,
            mask_type="causal",
            workspace_buffer=workspace,
            out=one_shot_out,
            out_scale=one_shot_scale,
            validate=False,
        )

    result = one_shot()
    assert result[0] is one_shot_out and result[1] is one_shot_scale
    assert torch.equal(one_shot_out.view(torch.uint8), out.view(torch.uint8))
    assert torch.equal(one_shot_scale[~padding], out_scale_bytes[~padding])

    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        one_shot()
    one_shot_out.view(torch.uint8).fill_(0x7F)
    one_shot_scale.fill_(0)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(one_shot_out.view(torch.uint8), out.view(torch.uint8))
    assert torch.equal(one_shot_scale[~padding], out_scale_bytes[~padding])

    # Inactive requests leave their output rows and scale bytes untouched.
    case.seq_lens_kv[1] = 0
    one_shot_out.view(torch.uint8).fill_(0x7F)
    one_shot_scale.fill_(0xEE)
    graph.replay()
    torch.cuda.synchronize()
    begin, end = int(qo_indptr[1]), int(qo_indptr[2])
    out_bytes = one_shot_out.view(torch.uint8)
    assert bool((out_bytes[begin:end] == 0x7F).all())
    assert torch.equal(out_bytes[:begin], out.view(torch.uint8)[:begin])
    assert torch.equal(out_bytes[end:], out.view(torch.uint8)[end:])
    scale_rows = swizzled_scale_rows(total_q, scale_cols, out_scale.device)
    inactive_scales = (scale_rows >= begin) & (scale_rows < end)
    active_scales = (scale_rows >= 0) & ~inactive_scales
    assert bool((one_shot_scale[inactive_scales] == 0xEE).all())
    assert torch.equal(one_shot_scale[active_scales], out_scale_bytes[active_scales])


@_REQUIRES_PRIMTS_GPU
def test_attention_ts_decode_mxfp8_output_contract():
    """MXFP8 output accepts every 16-bit-output input mix and rejects misuse."""
    for q_dtype, kv_dtype in (
        (torch.float16, torch.float16),
        (torch.bfloat16, torch.bfloat16),
        (torch.bfloat16, _FP8),
        (_FP8, _FP8),
    ):
        for scale_dtype in (_E8M0, torch.uint8):
            validate_dtype_pair(q_dtype, kv_dtype, kv_dtype, _FP8, scale_dtype)
    with pytest.raises(NotImplementedError):
        validate_dtype_pair(torch.float16, torch.bfloat16, torch.bfloat16, _FP8, _E8M0)
    with pytest.raises(NotImplementedError, match="unsupported quantized output"):
        validate_dtype_pair(
            torch.bfloat16, torch.bfloat16, torch.bfloat16, torch.bfloat16, _E8M0
        )

    case = _make_decode_case(
        kv_lens=(256, 200),
        num_qo_heads=8,
        num_kv_heads=1,
        head_dim=128,
        seq_len_q=1,
        page_size=32,
        qkv_dtype=torch.bfloat16,
        out_dtype=torch.bfloat16,
        cache_form="combined",
        mask_type="dense",
        device="cuda",
        seed=7,
    )
    wrapper = _plan_case(case, max_kv_len=256)
    with pytest.raises(ValueError, match="out_scale belongs to quantized-output plans"):
        wrapper.run(
            case.q,
            case.paged_kv_cache,
            case.seq_lens_kv,
            case.block_tables,
            out_scale=torch.empty(512, dtype=_E8M0, device="cuda"),
        )
    wrapper = _plan_case(
        replace(case, out_dtype=_FP8), max_kv_len=256, out_scale_dtype=_E8M0
    )
    with pytest.raises(ValueError, match="swizzled"):
        wrapper.run(
            case.q,
            case.paged_kv_cache,
            case.seq_lens_kv,
            case.block_tables,
            out_scale=torch.empty(64, dtype=_E8M0, device="cuda"),
        )
    with pytest.raises(ValueError, match="planned scale dtype"):
        wrapper.run(
            case.q,
            case.paged_kv_cache,
            case.seq_lens_kv,
            case.block_tables,
            out_scale=torch.empty(512, dtype=torch.uint8, device="cuda"),
        )
    with pytest.raises(ValueError, match="dtype"):
        wrapper.run(
            case.q,
            case.paged_kv_cache,
            case.seq_lens_kv,
            case.block_tables,
            out=torch.empty_like(case.q),
        )

    # fi_trace has no schema for the scale output yet; it must refuse rather
    # than describe a quantized call as a plain 16-bit output.
    from flashinfer.fi_trace import fi_trace

    scales = torch.empty(512, dtype=_E8M0, device="cuda")
    with pytest.raises(NotImplementedError, match="quantized decode outputs"):
        fi_trace(
            wrapper.run,
            q=case.q,
            paged_kv_cache=case.paged_kv_cache,
            seq_lens_kv=case.seq_lens_kv,
            block_tables=case.block_tables,
            out_scale=scales,
        )
    with pytest.raises(NotImplementedError, match="quantized decode outputs"):
        fi_trace(
            batch_decode_with_paged_kv_cache,
            q=case.q,
            paged_kv_cache=case.paged_kv_cache,
            block_tables=case.block_tables,
            seq_lens_kv=case.seq_lens_kv,
            out_scale=scales,
        )


def _mxfp8_scale_buffer(tokens: int, cols: int) -> torch.Tensor:
    """A 128x4 swizzled MXFP8 scale buffer, padding filled with 0xEE."""
    rows = (tokens + 127) // 128 * 128
    padded_cols = (cols // 32 + 3) // 4 * 4
    return torch.full(
        (rows * padded_cols,), 0xEE, dtype=torch.uint8, device="cuda"
    ).view(_E8M0)


@_REQUIRES_PRIMTS_GPU
@pytest.mark.parametrize(
    "head_dim,tile_size_q,seq_len_q,seq_len_kv,heads_q_per_kv,split_kv_mode,page_size",
    (
        # Direct Q48+ Swaps tails drain O in 128-column bands
        # (``copy_swaps_o_band``); a quantized output quantizes there.
        (128, 48, 6, 65, 8, "disabled", 64),
        (256, 64, 6, 65, 16, "disabled", 64),
        (128, 128, 12, 769, 8, "disabled", 64),
        # Split Q48 partials quantize in the standalone reducer.
        (128, 48, 7, 769, 8, "gmem_reduction_with_separate_kernel", 64),
    ),
)
def test_attention_ts_decode_mxfp8_output_large_tile_size_q(
    monkeypatch,
    head_dim: int,
    tile_size_q: int,
    seq_len_q: int,
    seq_len_kv: int,
    heads_q_per_kv: int,
    split_kv_mode: str,
    page_size: int,
) -> None:
    """MXFP8 output of Q48+ NVFP4 Swaps tiles, with a large output_scale."""
    split = split_kv_mode != "disabled"
    cfg = make_decode_config(
        headdim=head_dim,
        args={
            "use_keeps_mma_ab": False,
            "groups_tokens_heads_q": True,
            "tile_size_q": tile_size_q,
            "use_persistent_scheduler": False,
        },
        seq_len_q=seq_len_q,
        seq_len_kv=seq_len_kv,
        batch_size=2,
        num_heads_q=heads_q_per_kv,
        num_heads_kv=1,
        q_dtype=Float8E4M3FN,
        k_dtype=Float4E2M1FN,
        v_dtype=Float4E2M1FN,
        o_dtype=Float8E4M3FN,
        out_sf_dtype=Float8E8M0FNU,
        qkv_layout="pagedKv",
        num_tokens_per_page=page_size,
        mask_type="causal",
        split_kv_mode=split_kv_mode,
        splits_kv=2 if split else -1,
        max_splits_kv=2 if split else None,
        auto_tuner=False,
        split_kv=split,
    )
    assert cfg.quant_output is not None and cfg.tile_size_q == tile_size_q
    spec = decode_launch.decode_launch_spec_from_config(
        cfg,
        batch_size=2,
        num_qo_heads=heads_q_per_kv,
        num_kv_heads=1,
        head_dim=head_dim,
        seq_len_q=seq_len_q,
        max_active_clusters=fmha_decode_config.get_max_active_clusters_for_cluster_size(
            1
        ),
    )
    _patch_decode(
        monkeypatch, "resolve_decode_launch_spec", lambda *_args, **_kwargs: spec
    )
    case, scale_factors = _make_mixed_precision_decode_case(
        batch_size=2,
        seq_len_kv=seq_len_kv,
        num_qo_heads=heads_q_per_kv,
        num_kv_heads=1,
        head_dim=head_dim,
        seq_len_q=seq_len_q,
        page_size=page_size,
        q_dtype=_FP8,
        kv_dtype=torch.uint8,
        out_dtype=torch.bfloat16,
        device="cuda",
        seed=6979,
        splits_kv=cfg.splits_kv,
        num_insts_kv=cfg.num_insts_kv,
        q_tokens_per_cta=cfg.q_tokens_per_cta,
        mask_type="causal",
    )
    wrapper = _plan_case(
        replace(case, out_dtype=_FP8),
        max_kv_len=seq_len_kv,
        kv_scale_factors=scale_factors,
        out_scale_dtype=_E8M0,
    )
    # The case's reference is unscaled (output_scale=1); a scale beyond the
    # FP16 range checks that O is quantized before any 16-bit narrowing.
    output_scale = 1000.0
    out = torch.full(case.q.shape, 0.0, device="cuda").to(_FP8)
    tokens = case.q.numel() // (heads_q_per_kv * head_dim)
    out_scale = _mxfp8_scale_buffer(tokens, heads_q_per_kv * head_dim)
    wrapper.run(
        case.q,
        case.paged_kv_cache,
        case.seq_lens_kv,
        case.block_tables,
        softmax_scale=case.softmax_scale,
        output_scale=output_scale,
        kv_scale_factors=scale_factors,
        out=out,
        out_scale=out_scale,
    )
    assert_mxfp8_output(
        out,
        out_scale,
        case.reference_real * output_scale,
        max_relative_l2=_mxfp8_relative_l2(_FP8),
    )
    padding = ~written_scale_mask(tokens, heads_q_per_kv * head_dim // 32, "cuda")
    assert bool((out_scale.view(torch.uint8)[padding] == 0xEE).all())


@_REQUIRES_PRIMTS_GPU
@pytest.mark.parametrize("regime", ("overflow", "underflow"))
@pytest.mark.parametrize(
    "qkv_dtype", (torch.float16, torch.bfloat16), ids=("fp16", "bf16")
)
@pytest.mark.parametrize(
    "tile_size_q,split_kv_mode",
    (
        (8, "disabled"),
        (16, "disabled"),
        (16, "gmem_reduction_with_separate_kernel"),
    ),
    ids=("swaps8-direct", "swaps16-direct", "swaps16-separate"),
)
def test_attention_ts_decode_mxfp8_output_scale_beyond_carrier(
    monkeypatch,
    regime: str,
    qkv_dtype: torch.dtype,
    tile_size_q: int,
    split_kv_mode: str,
) -> None:
    """The block scale follows the FP32 output, not its 16-bit carrier.

    FP16 spans only 2^-24..65504, so O must not pass through it on either
    side of ``output_scale``. Every output equals one exact value:

    - overflow: V = 1 and ``output_scale`` = 1e5, past the FP16 maximum. The
      recipe stores exponent byte 127 + 16 - 8 = 135 and E4M3 code 384
      (1e5 / 2**8 = 390.6 rounds to 384).
    - underflow: Q = 0 makes softmax uniform over 4096 tokens, and V = 2^-14
      at one token gives O = 2^-26, below FP16's flush point 2^-25. With
      ``output_scale`` = 2^20 the output is 2^-6, so exponent byte
      127 - 6 - 8 = 113 and E4M3 code 256.
    """
    original = decode_selection.make_decode_config
    split = split_kv_mode != "disabled"

    def configured(*args, **kwargs):
        profile = dict(
            use_keeps_mma_ab=False,
            tile_size_q=tile_size_q,
            tile_size_kv=128,
            use_persistent_scheduler=False,
        )
        kwargs["args"] = (kwargs["args"], profile) if kwargs.get("args") else profile
        kwargs.update(split_kv_mode=split_kv_mode, auto_tuner=False)
        if split:
            kwargs.update(splits_kv=2, max_splits_kv=2)
        return original(*args, **kwargs)

    _patch_decode_config(monkeypatch, "make_decode_config", configured)
    decode_launch.resolve_decode_launch_spec.cache_clear()
    try:
        kv_lens = (1024, 777) if regime == "overflow" else (4096, 4096)
        case = _make_decode_case(
            kv_lens=kv_lens,
            num_qo_heads=tile_size_q,
            num_kv_heads=1,
            head_dim=128,
            seq_len_q=1,
            page_size=32,
            qkv_dtype=qkv_dtype,
            out_dtype=qkv_dtype,
            cache_form="tuple",
            mask_type="dense",
            device="cuda",
            seed=11,
        )
        if regime == "overflow":
            output_scale, expected_value, expected_byte = 1e5, 1e5, 135
            case.paged_kv_cache[1].fill_(1.0)
        else:
            output_scale, expected_value, expected_byte = 2.0**20, 2.0**-6, 113
            case.q.zero_()
            v_cache = case.paged_kv_cache[1]
            v_cache.zero_()
            # V = 2^-14 at each request's first token (HND: [page, h, slot, d]).
            for batch in range(2):
                v_cache[int(case.block_tables[batch, 0]), :, 0, :] = 2.0**-14
        wrapper = _plan_case(
            replace(case, out_dtype=_FP8),
            max_kv_len=max(kv_lens),
            out_scale_dtype=_E8M0,
        )
        config = wrapper.plan_state.config
        assert config.tile_size_q == tile_size_q
        assert config.use_separate_reduction_kernel is split
        cols = tile_size_q * 128
        out = torch.zeros(case.q.shape, device="cuda").to(_FP8)
        out_scale = _mxfp8_scale_buffer(2, cols)
        wrapper.run(
            case.q,
            case.paged_kv_cache,
            case.seq_lens_kv,
            case.block_tables,
            output_scale=output_scale,
            out=out,
            out_scale=out_scale,
        )
        expected_data, expected_exponents = mxfp8_reference_quantize(
            torch.full((2, cols), expected_value, device="cuda")
        )
        assert int(expected_exponents.unique().item()) == expected_byte
        exponents = unswizzle_mxfp8_scales(out_scale, 2, cols // 32)
        assert torch.equal(exponents, expected_exponents)
        assert torch.equal(
            out.view(2, cols).view(torch.uint8), expected_data.view(torch.uint8)
        )
    finally:
        decode_launch.resolve_decode_launch_spec.cache_clear()
