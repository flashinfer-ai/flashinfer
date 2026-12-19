# Copyright (c) 2026 by FlashInfer team.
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

from __future__ import annotations

import dataclasses
import inspect
import math
from itertools import accumulate

import pytest
import torch

import flashinfer.attention.prims_ts.variants.decode as decode_package
import flashinfer.attention.prims_ts.variants.decode.launch as decode_launch
import flashinfer.attention.prims_ts.variants.decode.plan as decode_plan
import flashinfer.attention.prims_ts.variants.decode.validation as decode_validation
from flashinfer.attention.prims_ts import AttentionTuning
from flashinfer.attention.prims_ts.variants.q_token_kv_block_sparse_metadata import (
    QTokenKvBlockSparsePagedTSWrapper,
    get_q_token_kv_block_sparse_max_workspace_size,
    prepare_q_token_kv_block_sparse_attention as prepare_prims_ts_q_token_kv_block_sparse_attention,
    get_q_token_kv_block_sparse_workspace_size,
    q_token_kv_block_sparse_attention_with_paged_kv_cache,
)
from flashinfer.attention.prims_ts.variants.q_token_kv_block_sparse_metadata.metadata import (
    build_metadata as build_prims_ts_q_token_kv_block_sparse_metadata,
    get_metadata_output_shapes as get_prims_ts_q_token_kv_block_sparse_metadata_output_shapes,
    get_workspace_layout,
    get_workspace_layout_from_tensors,
    validate_wide_metadata_fits,
)
from flashinfer.decode import (
    make_q_token_kv_block_sparse_qo_indptr as make_prims_ts_q_token_kv_block_sparse_qo_indptr,
    suggest_q_token_kv_block_sparse_group_size as suggest_prims_ts_q_token_kv_block_sparse_group_size,
    validate_q_token_kv_block_sparse_group_size,
)
from flashinfer.utils import get_compute_capability
from tests.attention.test_helpers.test_helpers import tensor_at_unmapped_boundary


# The sparse attention specialization targets SM100/SM103/SM107. Metadata-only tests
# below remain CUDA-wide; even workspace sizing can enter the attention resolver.
_REQUIRES_PRIMS_TS_ATTENTION = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)),
    reason="QToken-KvBlock-Sparse-Attention tests require SM100, SM103 or SM107",
)


_DECODE_MODULES = (decode_package, decode_launch, decode_plan, decode_validation)


def _patch_decode(monkeypatch, name, value):
    """Patch a helper in every split module that looks it up."""
    patched = False
    for module in _DECODE_MODULES:
        if hasattr(module, name):
            monkeypatch.setattr(module, name, value)
            patched = True
    assert patched, name


@_REQUIRES_PRIMS_TS_ATTENTION
@pytest.mark.parametrize(
    "head_dim,group_size", ((128, 1), (192, 1), (192, 4), (256, 8))
)
def test_packed_fp8_query_allocation_boundary_graph(head_dim, group_size):
    """Partial final routes must not load beyond the physical Q allocation."""
    torch.manual_seed(914)
    tokens, heads, page_size = group_size + 1, 16, 16
    offsets = torch.tensor([0, group_size, tokens], dtype=torch.int32, device="cuda")
    table = torch.tensor([[1, 0]], dtype=torch.int32, device="cuda")
    positions = torch.arange(tokens, dtype=torch.int64, device="cuda")
    owners = torch.zeros(tokens, dtype=torch.int32, device="cuda")
    ids = torch.full((tokens, 2), -1, dtype=torch.int32, device="cuda")
    ids[positions >= 7, 0] = 0
    cache = (torch.randn(2, 1, page_size, head_dim * 2, device="cuda") * 0.25).to(
        torch.float8_e4m3fn
    )
    key, value = cache[..., :head_dim], cache[..., head_dim:]
    host_key, host_value = key.float().cpu(), value.float().cpu()
    with tensor_at_unmapped_boundary(
        (tokens, heads, head_dim), torch.float8_e4m3fn
    ) as query:
        query.copy_(torch.randn(query.shape, device="cuda") * 0.25)
        host_query = query.float().cpu()
        output = torch.empty(query.shape, dtype=torch.bfloat16, device="cuda")
        workspace = torch.empty(
            get_q_token_kv_block_sparse_workspace_size(
                query,
                key,
                table,
                block_topk=2,
                max_seq_len_kv=32,
                qo_indptr=offsets,
                group_size=group_size,
                kv_block_size=8,
                split_kv=False,
                out_dtype=output.dtype,
            ),
            dtype=torch.uint8,
            device="cuda",
        )
        wrapper = QTokenKvBlockSparsePagedTSWrapper()
        wrapper.plan(
            device="cuda",
            workspace_buffer=workspace,
            batch_size=2,
            group_size=group_size,
            num_qo_heads=heads,
            num_kv_heads=1,
            head_dim=head_dim,
            kv_block_size=8,
            page_size=page_size,
            block_topk=2,
            max_seq_len_kv=32,
            packed_query=True,
            split_kv=False,
            q_dtype=query.dtype,
            out_dtype=output.dtype,
        )

        def run():
            wrapper.run(
                query,
                (key, value),
                table,
                ids,
                owners,
                positions,
                qo_indptr=offsets,
                out=output,
            )

        def reference(q):
            expected = torch.empty(q.shape, dtype=torch.float32)
            for token in range(tokens):
                k = host_key[1, 0, : token + 1]
                v = host_value[1, 0, : token + 1]
                expected[token] = (q[token] @ k.T * head_dim**-0.5).softmax(-1) @ v
            return expected

        run()
        torch.testing.assert_close(
            output.float().cpu(), reference(host_query), atol=0.03, rtol=0.03
        )
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        query.copy_((-host_query).to(query.dtype))
        output.fill_(float("nan"))
        graph.replay()
        torch.testing.assert_close(
            output.float().cpu(), reference(-host_query), atol=0.03, rtol=0.03
        )

        if head_dim == 192 and group_size == 4:
            # Generic packed decode uses the same physically bounded Q map.
            from flashinfer.attention.prims_ts import BatchDecodePagedTSWrapper

            window_wrapper = BatchDecodePagedTSWrapper()
            window_wrapper.plan(
                query.device,
                2,
                heads,
                1,
                head_dim,
                page_size,
                32,
                max_q_len=group_size,
                packed_query=True,
                q_dtype=query.dtype,
                out_dtype=torch.float16,
                mask_type="causal",
                window_left=7,
            )
            window_output = torch.empty_like(query, dtype=torch.float16)
            window_table = table.repeat(2, 1)
            lengths = torch.full((2,), 32, dtype=torch.int32, device=query.device)

            def run_window():
                window_wrapper.run(
                    query,
                    (key, value),
                    lengths,
                    window_table,
                    qo_indptr=offsets,
                    out=window_output,
                    validate=False,
                )

            expected = torch.empty_like(host_query)
            full_key = torch.cat((host_key[1, 0], host_key[0, 0]))
            full_value = torch.cat((host_value[1, 0], host_value[0, 0]))
            for row in range(tokens):
                visible = 32 - group_size + row + 1 if row < group_size else 32
                k = full_key[visible - 8 : visible]
                v = full_value[visible - 8 : visible]
                expected[row] = (-host_query[row] @ k.T * head_dim**-0.5).softmax(
                    -1
                ) @ v
            run_window()
            torch.testing.assert_close(
                window_output.float().cpu(), expected, atol=0.03, rtol=0.03
            )
            window_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(window_graph):
                run_window()
            window_output.fill_(float("nan"))
            window_graph.replay()
            torch.testing.assert_close(
                window_output.float().cpu(), expected, atol=0.03, rtol=0.03
            )


def get_prims_ts_q_token_kv_block_sparse_workspace_size(
    query: torch.Tensor,
    k_cache: torch.Tensor,
    block_table: torch.Tensor,
    *,
    block_topk: int,
    max_seq_len_kv: int,
    out_dtype: torch.dtype | None = None,
    qo_indptr: torch.Tensor | None = None,
    group_size: int = 1,
    sparse_block_size: int = 4,
    split_kv: bool = True,
) -> int:
    """Adapt internal accuracy cases to the renamed public workspace API."""

    return get_q_token_kv_block_sparse_workspace_size(
        query,
        k_cache,
        block_table,
        block_topk=block_topk,
        max_seq_len_kv=max_seq_len_kv,
        out_dtype=out_dtype,
        qo_indptr=qo_indptr,
        group_size=group_size,
        kv_block_size=sparse_block_size,
        split_kv=split_kv,
    )


def prims_ts_q_token_kv_block_sparse_attention(
    query: torch.Tensor,
    paged_kv_cache: tuple[torch.Tensor, torch.Tensor],
    block_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_request: torch.Tensor,
    query_positions: torch.Tensor,
    workspace_buffer: torch.Tensor,
    *,
    max_seq_len_kv: int,
    bmm1_scale: float | None = None,
    bmm2_scale: float = 1.0,
    out: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    qo_indptr: torch.Tensor | None = None,
    group_size: int = 1,
    sparse_block_size: int = 4,
    split_kv: bool = True,
) -> torch.Tensor:
    """Adapt internal accuracy cases to the renamed public eager API."""

    return q_token_kv_block_sparse_attention_with_paged_kv_cache(
        query,
        paged_kv_cache,
        block_table,
        block_indices,
        token_to_request,
        query_positions,
        workspace_buffer,
        max_seq_len_kv=max_seq_len_kv,
        group_size=group_size,
        kv_block_size=sparse_block_size,
        sm_scale=bmm1_scale,
        v_scale=bmm2_scale,
        out=out,
        out_dtype=out_dtype,
        qo_indptr=qo_indptr,
        split_kv=split_kv,
    )


def test_q_token_kv_block_sparse_apis_are_available_from_flashinfer_decode() -> None:
    import flashinfer.decode as public_decode

    public_names = (
        "QTokenKvBlockSparsePagedTSWrapper",
        "get_q_token_kv_block_sparse_max_workspace_size",
        "get_q_token_kv_block_sparse_workspace_size",
        "make_q_token_kv_block_sparse_qo_indptr",
        "q_token_kv_block_sparse_attention_with_paged_kv_cache",
        "suggest_q_token_kv_block_sparse_group_size",
        "validate_q_token_kv_block_sparse_group_size",
    )

    for name in public_names:
        assert getattr(public_decode, name) is not None

    # Keep the retired spellings here to catch accidental compatibility aliases.
    for legacy_name in (
        "PrimsTSQSAPlan",
        "get_prims_ts_qsa_workspace_size",
        "prepare_prims_ts_qsa_attention",
        "prims_ts_qsa_attention",
    ):
        assert not hasattr(public_decode, legacy_name)


def test_q_token_kv_block_sparse_wrapper_matches_plan_run_grammar() -> None:
    plan_parameters = inspect.signature(
        QTokenKvBlockSparsePagedTSWrapper.plan
    ).parameters
    assert tuple(plan_parameters) == (
        "self",
        "batch_size",
        "num_qo_heads",
        "num_kv_heads",
        "head_dim",
        "kv_block_size",
        "page_size",
        "block_topk",
        "max_seq_len_kv",
        "device",
        "workspace_buffer",
        "group_size",
        "packed_query",
        "split_kv",
        "partial_o_dtype",
        "share_pattern_across_kv_heads",
        "count_current_block_in_topk",
        "balanced_scheduler",
        "mask_type",
        "q_dtype",
        "kv_dtype",
        "out_dtype",
        "sm_scale",
        "v_scale",
        "enable_pdl",
        "tuning",
    )
    assert plan_parameters["tuning"].kind is inspect.Parameter.KEYWORD_ONLY
    assert plan_parameters["tuning"].default is None
    run_parameters = inspect.signature(QTokenKvBlockSparsePagedTSWrapper.run).parameters
    assert tuple(run_parameters) == (
        "self",
        "q",
        "paged_kv_cache",
        "block_table",
        "indexer_block_ids",
        "token_to_request",
        "query_positions",
        "seq_lens",
        "qo_indptr",
        "sm_scale",
        "v_scale",
        "out",
        "validate",
        "kv_scale_factors",
    )
    assert run_parameters["validate"].default is True
    assert run_parameters["validate"].kind is inspect.Parameter.KEYWORD_ONLY
    assert run_parameters["token_to_request"].default is None
    assert run_parameters["query_positions"].default is None


@pytest.mark.parametrize(
    "api",
    (
        get_q_token_kv_block_sparse_max_workspace_size,
        get_q_token_kv_block_sparse_workspace_size,
        q_token_kv_block_sparse_attention_with_paged_kv_cache,
    ),
)
def test_q_token_kv_block_sparse_public_apis_expose_kv_block_size(api: object) -> None:
    parameter = inspect.signature(api).parameters["kv_block_size"]
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
    assert parameter.default == 4


@pytest.mark.parametrize(
    "api",
    (
        QTokenKvBlockSparsePagedTSWrapper.plan,
        get_q_token_kv_block_sparse_workspace_size,
        q_token_kv_block_sparse_attention_with_paged_kv_cache,
        make_prims_ts_q_token_kv_block_sparse_qo_indptr,
        validate_q_token_kv_block_sparse_group_size,
    ),
)
def test_q_token_kv_block_sparse_group_size_defaults_to_one(api: object) -> None:
    parameters = inspect.signature(api).parameters
    assert parameters["group_size"].kind is inspect.Parameter.KEYWORD_ONLY
    assert parameters["group_size"].default == 1
    assert "seq_len_q" not in parameters
    assert "max_q_len" not in parameters


def test_q_token_kv_block_sparse_default_routes_do_not_group_queries() -> None:
    offsets = make_prims_ts_q_token_kv_block_sparse_qo_indptr(
        torch.tensor((0, 3, 5), dtype=torch.int32), 8, device="cpu"
    )
    torch.testing.assert_close(offsets, torch.arange(9, dtype=torch.int32))


@pytest.mark.parametrize(
    "api",
    (
        get_q_token_kv_block_sparse_max_workspace_size,
        get_q_token_kv_block_sparse_workspace_size,
        q_token_kv_block_sparse_attention_with_paged_kv_cache,
    ),
)
def test_q_token_kv_block_sparse_apis_require_static_max_seq_len_kv(
    api: object,
) -> None:
    parameter = inspect.signature(api).parameters["max_seq_len_kv"]
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
    assert parameter.default is inspect.Parameter.empty


@pytest.mark.parametrize(
    ("request_offsets", "num_query_tokens", "group_size", "expected"),
    (
        ((0, 8), 8, 4, (0, 4, 8)),
        ((0, 1, 8), 8, 4, (0, 1, 5, 8)),
        (tuple(range(9)), 8, 4, tuple(range(9))),
        # CUDA-graph padding is a separate route and cannot fill the final
        # partial route of the last real request.
        ((0, 5), 8, 4, (0, 4, 5, 8)),
        ((0, 5, 8), 10, 3, (0, 3, 5, 8, 10)),
        # Query grouping is independent of sparse_block_size=4: Q5/MTP4
        # partitions eighty fixed-width rows into sixteen routes.
        ((0, 80), 80, 5, tuple(range(0, 81, 5))),
    ),
)
def test_q_token_kv_block_sparse_packed_route_count_respects_requests_and_query_group_size(
    request_offsets: tuple[int, ...],
    num_query_tokens: int,
    group_size: int,
    expected: tuple[int, ...],
) -> None:
    actual = make_prims_ts_q_token_kv_block_sparse_qo_indptr(
        torch.tensor(request_offsets, dtype=torch.int32),
        num_query_tokens,
        group_size=group_size,
        device="cpu",
    )
    assert tuple(actual.tolist()) == expected


def test_q_token_kv_block_sparse_suggested_group_supports_partial_packed_routes() -> (
    None
):
    group_size = suggest_prims_ts_q_token_kv_block_sparse_group_size(
        batch_size=2,
        seq_len_q=5,
        selected_seq_len_kv=2051,
        num_qo_heads=12,
        num_kv_heads=1,
        multi_processor_count=1,
    )
    assert group_size == 5
    actual = make_prims_ts_q_token_kv_block_sparse_qo_indptr(
        torch.tensor((0, 5, 8), dtype=torch.int32),
        8,
        group_size=group_size,
        device="cpu",
    )
    assert tuple(actual.tolist()) == (0, 5, 8)


def test_q_token_kv_block_sparse_block_size_default_matches_explicit_four() -> None:
    assert get_prims_ts_q_token_kv_block_sparse_metadata_output_shapes(20, 512, 4) == (
        get_prims_ts_q_token_kv_block_sparse_metadata_output_shapes(
            20,
            512,
            4,
            sparse_block_size=4,
        )
    )
    assert get_prims_ts_q_token_kv_block_sparse_metadata_output_shapes(20, 512, 1) == (
        (20, 513),
        (20, 0),
        (20,),
    )
    assert get_prims_ts_q_token_kv_block_sparse_metadata_output_shapes(20, 512, 4) == (
        (5, 4 * 513),
        (5, 513),
        (5,),
    )


@pytest.mark.parametrize("sparse_block_size", (0, -4, 3, 6))
def test_q_token_kv_block_sparse_block_size_must_be_positive_power_of_two(
    sparse_block_size: int,
) -> None:
    with pytest.raises(ValueError, match="positive power of two"):
        get_prims_ts_q_token_kv_block_sparse_metadata_output_shapes(
            4,
            8,
            4,
            sparse_block_size=sparse_block_size,
        )


@pytest.mark.parametrize("sparse_block_size", (None, True, 4.0, "4"))
def test_q_token_kv_block_sparse_block_size_must_be_integer(
    sparse_block_size: object,
) -> None:
    with pytest.raises(TypeError, match="must be an integer"):
        get_prims_ts_q_token_kv_block_sparse_metadata_output_shapes(
            4,
            8,
            4,
            sparse_block_size=sparse_block_size,  # type: ignore[arg-type]
        )


def test_q_token_kv_block_sparse_metadata_grids_launch_under_enable_pdl() -> None:
    """Every metadata grid, including each bitmap instantiation (word rank,
    summary walk, entry map), waits for the preceding grid at entry and is
    launched through the PDL launcher rather than a plain <<<>>> launch."""
    import pathlib
    import re

    header = (
        pathlib.Path(__file__).resolve().parents[2]
        / "include/flashinfer/attention/prims_ts/q_token_kv_block_sparse_metadata.cuh"
    ).read_text()
    kernels = re.findall(r"__global__[^{]*\{\s*\n\s*(\S+)", header)
    assert len(kernels) == 3
    assert all(first == "WaitForPdlPrimary(params);" for first in kernels)
    assert "<<<" not in header
    assert header.count("LaunchQTokenKvBlockSparseMetadataKernel<PositionType>(") == 4


@pytest.mark.parametrize("enable_pdl", (1, "yes"))
def test_q_token_kv_block_sparse_metadata_validates_enable_pdl_without_routes(
    monkeypatch: pytest.MonkeyPatch, enable_pdl: object
) -> None:
    """A metadata build with no route still rejects a non-bool ``enable_pdl``."""
    from flashinfer.attention.prims_ts.variants.q_token_kv_block_sparse_metadata import (
        metadata as q_token_metadata,
    )

    # CPU tensors stand in for CUDA ones; the tensor checks are not under test.
    monkeypatch.setattr(
        q_token_metadata, "validate_metadata_inputs", lambda *_args: None
    )
    no_rows = torch.empty(0, dtype=torch.int32)
    with pytest.raises(TypeError, match="enable_pdl must be a bool or None"):
        build_prims_ts_q_token_kv_block_sparse_metadata(
            no_rows.view(0, 2),
            torch.zeros((1, 4), dtype=torch.int32),
            no_rows,
            no_rows,
            group_size=1,
            storage_page_size=4,
            max_seq_len_kv=16,
            enable_pdl=enable_pdl,  # type: ignore[arg-type]
        )


def test_q_token_kv_block_sparse_standalone_metadata_builders_default_to_plain_launch() -> (
    None
):
    """A standalone metadata build launches without PDL unless asked.

    Its caller may launch its own PDL consumer that reads the outputs before
    that consumer's wait; only an explicit ``enable_pdl`` (``None`` resolves to
    device support) opts the build into the early release.
    """
    import inspect

    from flashinfer.attention.prims_ts.variants.q_token_kv_block_sparse_metadata import (
        metadata,
    )

    for builder in (metadata.build_plan_metadata, metadata.build_metadata):
        assert inspect.signature(builder).parameters["enable_pdl"].default is False


@pytest.mark.parametrize("sparse_block_size", (1, 2, 256))
def test_q_token_kv_block_sparse_unsupported_power_of_two_block_sizes(
    sparse_block_size: int,
) -> None:
    with pytest.raises(NotImplementedError, match="sparse_block_size must be"):
        get_prims_ts_q_token_kv_block_sparse_metadata_output_shapes(
            4,
            8,
            4,
            sparse_block_size=sparse_block_size,
        )


@pytest.mark.parametrize(
    "api",
    (
        prepare_prims_ts_q_token_kv_block_sparse_attention,
        prims_ts_q_token_kv_block_sparse_attention,
    ),
)
def test_q_token_kv_block_sparse_attention_apis_reject_malformed_cache_rank(
    api: object,
) -> None:
    """Cache validation must report the public shape contract, not IndexError."""

    query = torch.empty((1, 1, 1, 12, 256), dtype=torch.bfloat16)
    malformed_cache = torch.empty((1, 256), dtype=torch.bfloat16)
    block_indices = torch.empty((1, 1), dtype=torch.int32)
    block_table = torch.empty((1, 1), dtype=torch.int32)
    token_to_request = torch.empty((1,), dtype=torch.int32)
    query_positions = torch.empty((1,), dtype=torch.int64)
    workspace = torch.empty((1,), dtype=torch.uint8)

    with pytest.raises(ValueError, match=r"K and V cache tensors must have shape"):
        api(  # type: ignore[operator]
            query,
            (malformed_cache, malformed_cache),
            block_indices,
            block_table,
            token_to_request,
            query_positions,
            workspace,
            out=torch.empty_like(query),
            max_seq_len_kv=1,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_q_token_kv_block_sparse_workspace_size_rejects_signed_locator_overflow() -> (
    None
):
    """Plain page locators must remain nonnegative signed Int32 values."""

    sparse_block_size = 4
    storage_page_size = 16
    max_encoded_locators = 1 << 31
    oversized_num_pages = (
        max_encoded_locators // (storage_page_size // sparse_block_size) + 1
    )
    cache_storage = torch.empty(1, dtype=torch.bfloat16, device="cuda")
    oversized_cache = torch.as_strided(
        cache_storage,
        (oversized_num_pages, 1, storage_page_size, 256),
        (0, 0, 0, 0),
    )
    query = torch.empty((1, 1, 4, 12, 256), dtype=torch.bfloat16, device="cuda")
    block_table = torch.empty((1, 1), dtype=torch.int32, device="cuda")

    with pytest.raises(
        NotImplementedError,
        match=r"signed int32.*limit is 2147483648",
    ):
        get_prims_ts_q_token_kv_block_sparse_workspace_size(
            query,
            oversized_cache,
            block_table,
            group_size=query.shape[2],
            block_topk=1,
            max_seq_len_kv=block_table.shape[1] * storage_page_size,
        )


@_REQUIRES_PRIMS_TS_ATTENTION
def test_unified_q_token_kv_block_sparse_workspace_8k_q_128k_kv_owns_metadata_outputs() -> (
    None
):
    layout = get_workspace_layout(
        8192,
        512,
        2048,
        64,
        4,
        max_seq_len_kv=8192,
        num_qo_heads=24,
        num_kv_heads=2,
        head_dim=256,
        q_dtype=torch.bfloat16,
        kv_dtype=torch.bfloat16,
        out_dtype=torch.bfloat16,
        device="cuda",
        num_query_groups=2048,
        packed_query=True,
        split_kv=False,
    )

    # The 128K physical cache reservation is not the per-request model bound.
    page_capacity = min(4 * 513, 8192 // 4)
    membership_words = (page_capacity + 3) // 4
    assert layout.q_token_kv_block_sparse_page_indices_shape == (2048, page_capacity)
    assert layout.q_token_kv_block_sparse_page_indices_bytes == 2048 * page_capacity * 4
    assert layout.q_token_kv_block_sparse_page_memberships_shape == (
        2048,
        membership_words,
    )
    assert (
        layout.q_token_kv_block_sparse_page_memberships_bytes
        == 2048 * membership_words * 4
    )
    assert not layout.uses_split_kv
    assert layout.total_bytes == (
        layout.attention_workspace_byte_offset + layout.attention_scratch_bytes
    )

    workspace = torch.empty(layout.total_bytes, dtype=torch.uint8, device="cuda")
    views = layout.bind(workspace)
    assert views.q_token_kv_block_sparse_page_indices.shape == (2048, page_capacity)
    assert views.q_token_kv_block_sparse_page_indices.data_ptr() == workspace.data_ptr()
    assert views.q_token_kv_block_sparse_page_indices.numel() == 2048 * page_capacity
    assert views.q_token_kv_block_sparse_page_memberships.shape == (
        2048,
        membership_words,
    )
    assert views.q_token_kv_block_sparse_page_memberships.data_ptr() == (
        workspace.data_ptr()
        + layout.q_token_kv_block_sparse_page_memberships_byte_offset
    )
    assert (
        views.q_token_kv_block_sparse_page_memberships.numel()
        == 2048 * membership_words
    )
    assert views.seq_lens.numel() == 2048
    assert views.seq_lens.data_ptr() == (
        workspace.data_ptr() + layout.seq_lens_byte_offset
    )
    assert views.attention_workspace_buffer.data_ptr() == (
        workspace.data_ptr() + layout.attention_workspace_byte_offset
    )
    assert views.attention_workspace_buffer.numel() == layout.attention_scratch_bytes
    assert (
        views.q_token_kv_block_sparse_page_indices.data_ptr()
        + views.q_token_kv_block_sparse_page_indices.numel()
        * views.q_token_kv_block_sparse_page_indices.element_size()
        <= views.q_token_kv_block_sparse_page_memberships.data_ptr()
    )
    assert (
        views.q_token_kv_block_sparse_page_memberships.data_ptr()
        + views.q_token_kv_block_sparse_page_memberships.numel()
        * views.q_token_kv_block_sparse_page_memberships.element_size()
        <= views.seq_lens.data_ptr()
    )
    assert (
        views.seq_lens.data_ptr()
        + views.seq_lens.numel() * views.seq_lens.element_size()
        <= views.attention_workspace_buffer.data_ptr()
    )


@_REQUIRES_PRIMS_TS_ATTENTION
def test_packed_q_token_kv_block_sparse_workspace_size_accepts_cpu_route_offsets() -> (
    None
):
    query = torch.empty((8, 12, 256), dtype=torch.bfloat16, device="cuda")
    k_cache = torch.empty((64, 1, 16, 256), dtype=torch.bfloat16, device="cuda")
    block_table = torch.empty((2, 64), dtype=torch.int32, device="cuda")
    cpu_qo_indptr = torch.tensor((0, 4, 5, 8), dtype=torch.int32)

    workspace_bytes = get_prims_ts_q_token_kv_block_sparse_workspace_size(
        query,
        k_cache,
        block_table,
        block_topk=8,
        max_seq_len_kv=block_table.shape[1] * k_cache.shape[2],
        qo_indptr=cpu_qo_indptr,
        group_size=4,
    )

    assert workspace_bytes > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_packed_q_token_kv_block_sparse_workspace_size_rejects_int64_route_offsets() -> (
    None
):
    query = torch.empty((8, 12, 256), dtype=torch.bfloat16, device="cuda")
    k_cache = torch.empty((64, 1, 16, 256), dtype=torch.bfloat16, device="cuda")
    block_table = torch.empty((2, 64), dtype=torch.int32, device="cuda")

    with pytest.raises(ValueError, match="int32"):
        get_prims_ts_q_token_kv_block_sparse_workspace_size(
            query,
            k_cache,
            block_table,
            block_topk=8,
            max_seq_len_kv=block_table.shape[1] * k_cache.shape[2],
            qo_indptr=torch.tensor((0, 4, 5, 8), dtype=torch.int64),
            group_size=4,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("query_shape", ((2, 12, 256), (2, 4, 12, 256)))
def test_q_token_kv_block_sparse_workspace_size_rejects_legacy_fixed_layouts(
    query_shape: tuple[int, ...],
) -> None:
    query = torch.empty(query_shape, dtype=torch.bfloat16, device="cuda")
    k_cache = torch.empty((64, 1, 16, 256), dtype=torch.bfloat16, device="cuda")
    block_table = torch.empty((2, 64), dtype=torch.int32, device="cuda")

    with pytest.raises(ValueError, match="fixed.*B,Nq"):
        get_prims_ts_q_token_kv_block_sparse_workspace_size(
            query,
            k_cache,
            block_table,
            group_size=query.shape[2],
            block_topk=8,
            max_seq_len_kv=block_table.shape[1] * k_cache.shape[2],
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_fixed_q_token_kv_block_sparse_workspace_size_rejects_mismatched_group_size() -> (
    None
):
    query = torch.empty((2, 1, 4, 12, 256), dtype=torch.bfloat16, device="cuda")
    k_cache = torch.empty((64, 1, 16, 256), dtype=torch.bfloat16, device="cuda")
    block_table = torch.empty((2, 64), dtype=torch.int32, device="cuda")

    with pytest.raises(ValueError, match="group_size must match"):
        get_prims_ts_q_token_kv_block_sparse_workspace_size(
            query,
            k_cache,
            block_table,
            block_topk=8,
            max_seq_len_kv=block_table.shape[1] * k_cache.shape[2],
            group_size=2,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("packed_query", (False, True))
def test_q_token_kv_block_sparse_workspace_size_enforces_q128_group_capacity(
    packed_query: bool,
) -> None:
    group_size = 8
    num_qo_heads = 24
    if packed_query:
        query = torch.empty(
            (group_size, num_qo_heads, 256),
            dtype=torch.bfloat16,
            device="cuda",
        )
        q_kwargs = {
            "qo_indptr": torch.tensor((0, group_size), dtype=torch.int32),
            "group_size": group_size,
        }
    else:
        query = torch.empty(
            (1, 1, group_size, num_qo_heads, 256),
            dtype=torch.bfloat16,
            device="cuda",
        )
        q_kwargs = {"group_size": group_size}
    k_cache = torch.empty((64, 1, 16, 256), dtype=torch.bfloat16, device="cuda")
    block_table = torch.empty((1, 64), dtype=torch.int32, device="cuda")

    with pytest.raises(ValueError, match="TileQ128/head capacity"):
        get_prims_ts_q_token_kv_block_sparse_workspace_size(
            query,
            k_cache,
            block_table,
            block_topk=8,
            max_seq_len_kv=block_table.shape[1] * k_cache.shape[2],
            **q_kwargs,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_packed_q_token_kv_block_sparse_metadata_rejects_int64_route_offsets() -> None:
    blocks, table, requests, positions, storage_page_size = _make_case(4, 8)

    with pytest.raises(ValueError, match="int32"):
        build_prims_ts_q_token_kv_block_sparse_metadata(
            blocks,
            table,
            requests,
            positions,
            group_size=4,
            storage_page_size=storage_page_size,
            max_seq_len_kv=table.shape[1] * storage_page_size,
            qo_indptr=torch.tensor((0, 4, 8), dtype=torch.int64, device="cuda"),
        )


def _reference(
    block_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_request: torch.Tensor,
    query_positions: torch.Tensor,
    storage_page_size: int,
    group_size: int,
    qo_indptr: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    device = block_indices.device
    blocks = block_indices.cpu()
    table = block_table.cpu()
    requests = token_to_request.cpu()
    positions = query_positions.cpu()
    rows, block_topk = blocks.shape
    if qo_indptr is None:
        assert rows % group_size == 0
        route_offsets = list(range(0, rows + 1, group_size))
    else:
        route_offsets = [int(value) for value in qo_indptr.cpu().tolist()]
    groups = len(route_offsets) - 1
    page_capacity = group_size * (block_topk + 1)
    q_token_kv_block_sparse_page_indices = torch.full(
        (groups, page_capacity), -1, dtype=torch.int32
    )
    membership_words = 0 if group_size == 1 else (page_capacity + 3) // 4
    q_token_kv_block_sparse_page_memberships = torch.zeros(
        (groups, membership_words), dtype=torch.int32
    )
    seq_lens = torch.ones(groups, dtype=torch.int32)
    subpages_per_storage_page = storage_page_size // 4

    for group in range(groups):
        first_row = route_offsets[group]
        group_end = route_offsets[group + 1]
        group_query_len = group_end - first_row
        if group_query_len == 0:
            continue
        request = int(requests[first_row].item())
        first_position = int(positions[first_row].item())
        valid = 0 <= request < table.shape[0]
        for q_index in range(group_query_len):
            row = first_row + q_index
            valid &= int(requests[row].item()) == request
            valid &= int(positions[row].item()) == first_position + q_index
        if not valid:
            continue

        if group_size == 1:
            visible_tokens = first_position + 1
            complete_pages = min(visible_tokens // 4, block_topk)
            tail_tokens = visible_tokens % 4
            live_blocks = [int(value) for value in blocks[first_row, :complete_pages]]
            if tail_tokens:
                live_blocks.append(visible_tokens // 4)
            seq_lens[group] = complete_pages * 4 + tail_tokens
            for rank, logical_block in enumerate(live_blocks):
                logical_token = logical_block * 4
                storage_page, token_offset = divmod(logical_token, storage_page_size)
                physical_page = int(table[request, storage_page].item())
                q_token_kv_block_sparse_page_indices[group, rank] = (
                    physical_page * subpages_per_storage_page + token_offset // 4
                )
            continue

        membership_by_block: dict[int, int] = {}
        for q_index in range(group_query_len):
            row = first_row + q_index
            visible_tokens = int(positions[row].item()) + 1
            complete_pages = min(visible_tokens // 4, block_topk)
            for logical_block_tensor in blocks[row, :complete_pages]:
                logical_block = int(logical_block_tensor.item())
                if not 0 <= logical_block < visible_tokens // 4:
                    continue
                membership_by_block[logical_block] = membership_by_block.get(
                    logical_block, 0
                ) | (1 << q_index)
            if visible_tokens % 4:
                tail_block = visible_tokens // 4
                membership_by_block[tail_block] = membership_by_block.get(
                    tail_block, 0
                ) | (1 << q_index)

        for rank, (logical_block, membership) in enumerate(
            sorted(membership_by_block.items())
        ):
            logical_token = logical_block * 4
            storage_page, token_offset = divmod(logical_token, storage_page_size)
            physical_page = int(table[request, storage_page].item())
            locator = physical_page * subpages_per_storage_page + token_offset // 4
            q_token_kv_block_sparse_page_indices[group, rank] = locator
            # Assign bytes directly: Q8 can set the sign bit of an Int32 word.
            q_token_kv_block_sparse_page_memberships.view(torch.uint8)[group, rank] = (
                membership
            )
        last_tail = (int(positions[group_end - 1].item()) + 1) % 4
        tail_padding = 0 if last_tail == 0 else 4 - last_tail
        seq_lens[group] = max(
            len(membership_by_block) * 4 - tail_padding,
            1,
        )

    return (
        q_token_kv_block_sparse_page_indices.to(device),
        q_token_kv_block_sparse_page_memberships.to(device),
        seq_lens.to(device),
    )


def _assert_metadata_matches(
    actual: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    expected: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    query_major_memberships: bool = False,
) -> None:
    """Compare the observable live route prefix of compact QToken-KvBlock-Sparse-Attention metadata."""

    actual_indices, actual_memberships, actual_seq_lens = actual
    expected_indices, expected_memberships, expected_seq_lens = expected
    if query_major_memberships:
        # Normalize private query bitplanes to the public per-page bytes.
        planes = actual_memberships.reshape(actual_memberships.shape[0], -1, 8).to(
            torch.int64
        )
        bits = torch.arange(32, device=actual_memberships.device)
        queries = torch.arange(8, device=actual_memberships.device)
        page_bytes = (
            (((planes[..., None] >> bits) & 1) << queries[None, None, :, None])
            .sum(2)
            .to(torch.uint8)
            .reshape(actual_memberships.shape[0], -1)
        )
        for row, length in enumerate(actual_seq_lens.cpu().tolist()):
            pages = (length + 3) // 4
            assert torch.all(page_bytes[row, pages : (pages + 31) // 32 * 32] == 0)
        actual_indices = actual_indices[:, : expected_indices.shape[1]]
        # Public membership words include padding when capacity is not /4.
        actual_memberships = (
            page_bytes[:, : expected_memberships.shape[1] * 4]
            .contiguous()
            .view(torch.int32)
        )
    assert actual_indices.shape == expected_indices.shape
    assert actual_memberships.shape == expected_memberships.shape
    torch.testing.assert_close(actual_seq_lens, expected_seq_lens)
    for group in range(expected_seq_lens.numel()):
        live_pages = (int(expected_seq_lens[group].item()) + 3) // 4
        torch.testing.assert_close(
            actual_indices[group, :live_pages],
            expected_indices[group, :live_pages],
        )
        if expected_memberships.shape[1] > 0:
            # Attention loads whole words, including the last word's padding.
            live_words = (live_pages + 3) // 4
            torch.testing.assert_close(
                actual_memberships[group, :live_words],
                expected_memberships[group, :live_words],
            )


def _make_case(group_size: int, block_topk: int, storage_page_size: int = 16):
    groups = 2
    rows = groups * group_size
    base_position = 4 * block_topk - 1
    positions = torch.tensor(
        [
            base_position + q_index
            for _group in range(groups)
            for q_index in range(group_size)
        ],
        dtype=torch.int64,
        device="cuda",
    )
    requests = torch.arange(groups, dtype=torch.int32, device="cuda").repeat_interleave(
        group_size
    )
    base_blocks = torch.arange(block_topk, dtype=torch.int32, device="cuda")
    blocks = torch.stack(
        [torch.roll(base_blocks, row % 7) for row in range(rows)]
    ).contiguous()
    table_width = max(64, (4 * block_topk + 64) // storage_page_size)
    block_table = torch.arange(
        groups * table_width, dtype=torch.int32, device="cuda"
    ).reshape(groups, table_width)
    return blocks, block_table, requests, positions, storage_page_size


@_REQUIRES_PRIMS_TS_ATTENTION
@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float8_e4m3fn))
def test_q1_page_prefix_and_causal_tail_graph(dtype):
    """Replay Q1 attention across two producer warps and a strided row boundary."""
    torch.manual_seed(7193)
    rows, topk, page_size, context, dim = 2, 65, 16, 272, 256
    query = (torch.randn(rows, 1, 1, 12, dim, device="cuda") * 0.25).to(dtype)
    cache_shape = (rows * context // page_size, 1, page_size, dim)
    k = (torch.randn(cache_shape, device="cuda") * 0.25).to(dtype)
    v = (torch.randn(cache_shape, device="cuda") * 0.25).to(dtype)
    table = torch.randperm(cache_shape[0], device="cuda", dtype=torch.int32).reshape(
        rows, -1
    )
    # Non-16-byte row pitch; only the causal prefix will ever be initialized.
    blocks = torch.empty(rows, topk + 1, device="cuda", dtype=torch.int32)[:, :topk]
    requests = torch.arange(rows, device="cuda", dtype=torch.int32)
    positions = torch.zeros(rows, device="cuda", dtype=torch.int64)
    out = torch.empty_like(query, dtype=torch.bfloat16)
    workspace = torch.empty(
        get_prims_ts_q_token_kv_block_sparse_workspace_size(
            query,
            k,
            table,
            group_size=query.shape[2],
            block_topk=topk,
            max_seq_len_kv=context,
            out_dtype=out.dtype,
        ),
        device="cuda",
        dtype=torch.uint8,
    )
    wrapper = QTokenKvBlockSparsePagedTSWrapper()
    wrapper.plan(
        rows,
        12,
        1,
        dim,
        4,
        page_size,
        topk,
        context,
        device=query.device,
        workspace_buffer=workspace,
        q_dtype=dtype,
        out_dtype=out.dtype,
    )

    def run():
        wrapper.run(query, (k, v), table, blocks, requests, positions, out=out)

    # A tail-only route must not touch the initially uninitialized raw array.
    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for visible in (1, 3, 4, 127, 129, 259, 263, 267, 5):
        for row in range(rows):
            length = max(1, visible - row)
            count = min(length // 4, topk)
            blocks[row, :count].copy_(
                torch.arange(count, device="cuda", dtype=torch.int32)
            )
            positions[row] = length - 1
        out.fill_(torch.nan)
        graph.replay()
        for row in range(rows):
            length = max(1, visible - row)
            selected = torch.cat(
                (
                    torch.arange(min(length // 4, topk) * 4, device="cuda"),
                    torch.arange(length // 4 * 4, length, device="cuda"),
                )
            )
            keys = k[table[row].long(), 0].reshape(-1, dim)[selected].float()
            values = v[table[row].long(), 0].reshape(-1, dim)[selected].float()
            expected = (
                torch.softmax(query[row, 0, 0].float() @ keys.T * dim**-0.5, dim=-1)
                @ values
            )
            torch.testing.assert_close(
                out[row, 0, 0].float(), expected, rtol=0.02, atol=0.02
            )


def _make_sort_union_case(group_size: int, packed: bool):
    """Build one route usable with the qualified 64/128-word pack buckets."""

    storage_page_size = 1600
    full_rows = group_size * 2
    rows = full_rows - 1 if packed else full_rows
    requests = torch.tensor(
        [0] * group_size + [1] * (rows - group_size),
        dtype=torch.int32,
        device="cuda",
    )
    positions = torch.tensor(
        [4107 + index for index in range(group_size)]
        + [4107 + index for index in range(rows - group_size)],
        dtype=torch.int64,
        device="cuda",
    )
    base_blocks = torch.arange(512, dtype=torch.int32, device="cuda")
    blocks = torch.stack(
        [(base_blocks + 97 * (row % group_size)) % 1000 for row in range(rows)]
    ).contiguous()
    block_table = (
        torch.arange(12, dtype=torch.int32, device="cuda").reshape(2, 6) * 3 + 7
    )
    qo_indptr = None
    if packed:
        qo_indptr = torch.tensor(
            [0, group_size, rows],
            dtype=torch.int32,
            device="cuda",
        )
    return (
        blocks,
        block_table,
        requests,
        positions,
        storage_page_size,
        qo_indptr,
    )


def _make_wide_sort_union_case(
    group_size: int,
    packed: bool,
    max_seq_len_kv: int,
):
    """Build sparse routes spanning one or more causal pack tiles."""

    storage_page_size = 1600
    full_rows = group_size * 2
    rows = full_rows - 1 if packed else full_rows
    requests = torch.tensor(
        [0] * group_size + [1] * (rows - group_size),
        dtype=torch.int32,
        device="cuda",
    )
    first_position = max_seq_len_kv - group_size - 1
    positions = torch.tensor(
        [first_position + index for index in range(group_size)]
        + [first_position + index for index in range(rows - group_size)],
        dtype=torch.int64,
        device="cuda",
    )
    logical_block_bound = (max_seq_len_kv + 3) // 4
    block_ranks = torch.arange(512, dtype=torch.int32, device="cuda")
    blocks = torch.stack(
        [
            (block_ranks * 61 + row * 193) % (logical_block_bound - 1)
            for row in range(rows)
        ]
    ).contiguous()
    table_width = (max_seq_len_kv + storage_page_size - 1) // storage_page_size
    block_table = (
        torch.arange(2 * table_width, dtype=torch.int32, device="cuda")
        .reshape(2, table_width)
        .mul(3)
        .add(7)
    )
    qo_indptr = None
    if packed:
        qo_indptr = torch.tensor(
            [0, group_size, rows],
            dtype=torch.int32,
            device="cuda",
        )
    return (
        blocks,
        block_table,
        requests,
        positions,
        storage_page_size,
        qo_indptr,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize(
    ("group_size", "packed", "max_seq_len_kv"),
    ((2, False, 8192), (3, True, 9600), (8, False, 8192), (8, True, 9600)),
)
def test_q_token_kv_block_sparse_sort_union_matches_reference(
    group_size: int,
    packed: bool,
    max_seq_len_kv: int,
) -> None:
    (
        blocks,
        table,
        requests,
        positions,
        storage_page_size,
        qo_indptr,
    ) = _make_sort_union_case(group_size, packed)
    output_shapes = get_prims_ts_q_token_kv_block_sparse_metadata_output_shapes(
        blocks.shape[0],
        blocks.shape[1],
        group_size,
        num_query_groups=2,
    )
    outputs = tuple(
        torch.full(shape, -7, dtype=torch.int32, device="cuda")
        for shape in output_shapes
    )
    actual = build_prims_ts_q_token_kv_block_sparse_metadata(
        blocks,
        table,
        requests,
        positions,
        group_size=group_size,
        storage_page_size=storage_page_size,
        max_seq_len_kv=max_seq_len_kv,
        qo_indptr=qo_indptr,
        out=outputs,
    )
    expected = _reference(
        blocks,
        table,
        requests,
        positions,
        storage_page_size,
        group_size,
        qo_indptr,
    )
    _assert_metadata_matches(actual, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize(
    ("group_size", "packed", "max_seq_len_kv"),
    (
        (4, False, 16_385),
        (3, True, 128 * 1024),
        (8, False, 128 * 1024),
        # Bit maps, dynamic-SMEM opt-in, and the bounded-sort fallback.
        (4, False, 1024 * 1024 + 1),
        (2, True, 4 * 1024 * 1024),
        (5, False, 4 * 1024 * 1024),
        (8, False, 8 * 1024 * 1024),
    ),
)
def test_q_token_kv_block_sparse_sort_union_wide_context_matches_reference(
    group_size: int,
    packed: bool,
    max_seq_len_kv: int,
) -> None:
    (
        blocks,
        table,
        requests,
        positions,
        storage_page_size,
        qo_indptr,
    ) = _make_wide_sort_union_case(group_size, packed, max_seq_len_kv)
    outputs = tuple(
        torch.full(shape, -7, dtype=torch.int32, device="cuda")
        for shape in get_prims_ts_q_token_kv_block_sparse_metadata_output_shapes(
            blocks.shape[0],
            blocks.shape[1],
            group_size,
            num_query_groups=2,
        )
    )
    actual = build_prims_ts_q_token_kv_block_sparse_metadata(
        blocks,
        table,
        requests,
        positions,
        group_size=group_size,
        storage_page_size=storage_page_size,
        max_seq_len_kv=max_seq_len_kv,
        qo_indptr=qo_indptr,
        out=outputs,
    )
    expected = _reference(
        blocks,
        table,
        requests,
        positions,
        storage_page_size,
        group_size,
        qo_indptr,
    )
    _assert_metadata_matches(actual, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize(
    ("group_size", "packed", "max_seq_len_kv"),
    (
        (16, False, 128 * 1024),
        (32, True, 256 * 1024),
        # The O(1) word-rank array would lower occupancy (G16) or not fit
        # (G16 at 4M, G32 at 2M): the kernel walks the word summaries instead.
        (16, False, 1024 * 1024 + 1),
        (16, True, 4 * 1024 * 1024),
        (32, False, 2 * 1024 * 1024),
    ),
)
def test_wide_group_sort_union_long_context_matches_reference(
    group_size: int,
    packed: bool,
    max_seq_len_kv: int,
) -> None:
    """G16/G32 bit-map unions over long prefixes match a host reference, plane by plane."""

    try:
        validate_wide_metadata_fits(
            group_size, max_seq_len_kv, 4, torch.cuda.current_device()
        )
    except ValueError as error:
        pytest.skip(str(error))
    (
        blocks,
        table,
        requests,
        positions,
        storage_page_size,
        qo_indptr,
    ) = _make_wide_sort_union_case(group_size, packed, max_seq_len_kv)
    outputs = tuple(
        torch.full(shape, -7, dtype=torch.int32, device="cuda")
        for shape in get_prims_ts_q_token_kv_block_sparse_metadata_output_shapes(
            blocks.shape[0],
            blocks.shape[1],
            group_size,
            num_query_groups=2,
        )
    )
    indices, memberships, seq_lens = build_prims_ts_q_token_kv_block_sparse_metadata(
        blocks,
        table,
        requests,
        positions,
        group_size=group_size,
        storage_page_size=storage_page_size,
        max_seq_len_kv=max_seq_len_kv,
        qo_indptr=qo_indptr,
        out=outputs,
    )
    blocks_host = blocks.cpu()
    table_host = table.cpu()
    positions_host = positions.cpu()
    requests_host = requests.cpu()
    rows, block_topk = blocks_host.shape
    route_offsets = (
        [0, group_size, rows] if qo_indptr is None else qo_indptr.cpu().tolist()
    )
    planes = (group_size + 7) // 8
    plane_bytes = memberships.shape[1] // planes * 4
    membership_bytes = memberships.cpu().contiguous().view(torch.uint8)
    indices_host = indices.cpu()
    seq_lens_host = seq_lens.cpu()
    subpages_per_storage_page = storage_page_size // 4
    for group in range(2):
        first_row, group_end = route_offsets[group], route_offsets[group + 1]
        membership_by_block: dict[int, int] = {}
        for q_index in range(group_end - first_row):
            row = first_row + q_index
            visible_tokens = int(positions_host[row]) + 1
            complete_pages = min(visible_tokens // 4, block_topk)
            for logical_block in blocks_host[row, :complete_pages].tolist():
                if 0 <= logical_block < visible_tokens // 4:
                    membership_by_block[logical_block] = membership_by_block.get(
                        logical_block, 0
                    ) | (1 << q_index)
            if visible_tokens % 4:
                tail_block = visible_tokens // 4
                membership_by_block[tail_block] = membership_by_block.get(
                    tail_block, 0
                ) | (1 << q_index)
        union = sorted(membership_by_block.items())
        last_tail = (int(positions_host[group_end - 1]) + 1) % 4
        tail_padding = 0 if last_tail == 0 else 4 - last_tail
        assert int(seq_lens_host[group]) == max(len(union) * 4 - tail_padding, 1)
        for rank, (logical_block, membership) in enumerate(union):
            storage_page, token_offset = divmod(logical_block * 4, storage_page_size)
            request = int(requests_host[first_row])
            locator = (
                int(table_host[request, storage_page]) * subpages_per_storage_page
                + token_offset // 4
            )
            assert int(indices_host[group, rank]) == locator, (group, rank)
            for plane in range(planes):
                assert (
                    int(membership_bytes[group, plane * plane_bytes + rank])
                    == (membership >> (8 * plane)) & 0xFF
                ), (group, rank, plane)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("group_size", range(2, 9))
@pytest.mark.parametrize("packed", (False, True))
def test_query_major_memberships_graph(group_size: int, packed: bool) -> None:
    """Check eight-slot masks, ragged/inert routes and mask-tile boundaries."""
    from flashinfer.attention.prims_ts.variants.q_token_kv_block_sparse_metadata.metadata import (
        prepare_metadata_plan,
    )

    # The two context bounds exercise shared-map and bounded-sort producers.
    context = 8 * 1024 * 1024 if packed else 8192
    page_size, topk = 1600, 32
    lengths = [group_size, 1, 0, group_size - 1] if packed else [group_size] * 4
    offsets = list(accumulate(lengths, initial=0))
    rows = offsets[-1]
    qo_indptr = (
        torch.tensor(offsets, dtype=torch.int32, device="cuda") if packed else None
    )
    requests = torch.zeros(rows, dtype=torch.int32, device="cuda")
    requests[offsets[-2] :] = -1  # Inert, addressable sentinel route.
    positions = torch.tensor(
        [context - group_size - 1 + q for length in lengths for q in range(length)],
        dtype=torch.int64 if packed else torch.int32,
        device="cuda",
    )
    table = (
        torch.arange(
            (context + page_size - 1) // page_size, dtype=torch.int32, device="cuda"
        )
        .flip(0)[None]
        .contiguous()
    )
    blocks = torch.zeros((rows, topk), dtype=torch.int32, device="cuda")
    capacity = (group_size * (topk + 1) + 31) // 32 * 32
    indices = torch.empty((4, capacity), dtype=torch.int32, device="cuda")
    members = torch.empty((4, capacity // 4), dtype=torch.int32, device="cuda")
    seq_lens = torch.empty(4, dtype=torch.int32, device="cuda")
    plan = prepare_metadata_plan(
        blocks,
        table,
        requests,
        positions,
        indices,
        members,
        seq_lens,
        group_size=group_size,
        storage_page_size=page_size,
        max_seq_len_kv=context,
        qo_indptr=qo_indptr,
        query_major_memberships=True,
    )
    plan.run(blocks, table, requests, positions)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        plan.run(blocks, table, requests, positions)

    tail_blocks = {
        (position + 1) // 4
        for position in positions[:group_size].cpu().tolist()
        if (position + 1) % 4
    }
    for union_pages in (31, 32, 33):
        # Duplicated selections leave an exact 31/32/33-fragment first union.
        selected = union_pages - len(tail_blocks)
        blocks.copy_(torch.arange(topk, device="cuda") % selected)
        members.fill_(-1)  # Replay must zero unused slots and final tile bits.
        graph.replay()
        expected = _reference(
            blocks, table, requests, positions, page_size, group_size, qo_indptr
        )
        assert (int(seq_lens[0]) + 3) // 4 == union_pages
        planes = members.reshape(4, -1, 8).to(torch.int64)
        bits = torch.arange(32, device="cuda")
        queries = torch.arange(8, device="cuda")
        page_bytes = (
            (((planes[..., None] >> bits) & 1) << queries[None, None, :, None])
            .sum(2)
            .to(torch.uint8)
            .reshape(4, -1)
        )
        for row, length in enumerate(seq_lens.cpu().tolist()):
            live_pages = (length + 3) // 4
            tiles = (live_pages + 31) // 32
            assert torch.all(planes[row, :tiles, lengths[row] :] == 0)
            assert torch.all(page_bytes[row, live_pages : tiles * 32] == 0)
        columns = expected[0].shape[1]
        words = expected[1].shape[1]
        _assert_metadata_matches(
            (
                indices[:, :columns],
                page_bytes[:, : words * 4].contiguous().view(torch.int32),
                seq_lens,
            ),
            expected,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_q_token_kv_block_sparse_ignores_nonlive_indexer_entries() -> None:
    """Run under initcheck to detect grouped prefetch of an unwritten suffix."""
    group_size, topk, page_size = 5, 512, 16
    # Live prefixes are [0, 0, 0, 1, 1]. Leave the suffix unwritten so initcheck
    # catches speculative reads even if later masking preserves the result.
    blocks = torch.empty((group_size, topk), dtype=torch.int32, device="cuda")
    blocks[3:, 0] = 0
    table = torch.zeros((1, 1), dtype=torch.int32, device="cuda")
    requests = torch.zeros(group_size, dtype=torch.int32, device="cuda")
    positions = torch.arange(group_size, dtype=torch.int32, device="cuda")
    actual = build_prims_ts_q_token_kv_block_sparse_metadata(
        blocks,
        table,
        requests,
        positions,
        group_size=group_size,
        storage_page_size=page_size,
        max_seq_len_kv=page_size,
    )
    expected = _reference(
        torch.zeros_like(blocks, device="cpu"),
        table.cpu(),
        requests.cpu(),
        positions.cpu(),
        page_size,
        group_size,
        None,
    )
    _assert_metadata_matches(actual, tuple(tensor.to("cuda") for tensor in expected))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_q_token_kv_block_sparse_sort_union_emits_partial_causal_tail() -> None:
    """Emit the partial causal tail after the sorted selected-page union."""

    group_size = 5
    max_seq_len_kv = 16_385
    sparse_block_size = 4
    storage_page_size = 16
    block_topk = 512
    logical_block_bound = (max_seq_len_kv + sparse_block_size - 1) // sparse_block_size
    assert (logical_block_bound + 31) // 32 == 2 * 64 + 1
    block_ranks = torch.arange(block_topk, dtype=torch.int32, device="cuda")
    blocks = torch.stack(
        [
            (block_ranks * 61 + row * 193) % (logical_block_bound - 1)
            for row in range(group_size)
        ]
    ).contiguous()
    table_width = (max_seq_len_kv + storage_page_size - 1) // storage_page_size
    table = torch.arange(table_width, dtype=torch.int32, device="cuda").unsqueeze(0)
    requests = torch.zeros(group_size, dtype=torch.int32, device="cuda")
    positions = torch.arange(
        max_seq_len_kv - group_size,
        max_seq_len_kv,
        dtype=torch.int64,
        device="cuda",
    )
    outputs = tuple(
        torch.full(shape, -7, dtype=torch.int32, device="cuda")
        for shape in get_prims_ts_q_token_kv_block_sparse_metadata_output_shapes(
            group_size,
            block_topk,
            group_size,
            sparse_block_size=sparse_block_size,
        )
    )

    actual = build_prims_ts_q_token_kv_block_sparse_metadata(
        blocks,
        table,
        requests,
        positions,
        group_size=group_size,
        storage_page_size=storage_page_size,
        max_seq_len_kv=max_seq_len_kv,
        sparse_block_size=sparse_block_size,
        out=outputs,
    )
    expected = _reference(
        blocks,
        table,
        requests,
        positions,
        storage_page_size,
        group_size,
    )
    _assert_metadata_matches(actual, expected)

    live_pages = (int(actual[2][0].item()) + sparse_block_size - 1) // sparse_block_size
    final_slot = live_pages - 1
    assert int(actual[0][0, final_slot].item()) == logical_block_bound - 1
    assert int(actual[1].view(torch.uint8)[0, final_slot].item()) == 1 << (
        group_size - 1
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize(("group_size", "packed"), ((3, True), (8, False)))
def test_q_token_kv_block_sparse_sort_union_graph_replay_is_exact(
    group_size: int,
    packed: bool,
) -> None:
    """Rebuild exact metadata as a captured route shrinks and grows."""

    max_seq_len_kv = 128 * 1024
    storage_page_size = 16
    rows = group_size - 1 if packed else group_size
    qo_indptr = (
        torch.tensor((0, rows), dtype=torch.int32, device="cuda") if packed else None
    )
    groups = 1
    block_topk = 512
    requests = torch.zeros(rows, dtype=torch.int32, device="cuda")
    block_ranks = torch.arange(block_topk, dtype=torch.int32, device="cuda")

    def make_blocks(logical_block_bound: int) -> torch.Tensor:
        return torch.stack(
            [
                (block_ranks * 61 + row * 193) % logical_block_bound
                for row in range(rows)
            ]
        ).contiguous()

    short_first_position = 8192 - rows + 1
    short_positions = torch.arange(
        short_first_position,
        short_first_position + rows,
        dtype=torch.int64,
        device="cuda",
    )
    long_positions = torch.arange(
        max_seq_len_kv - rows,
        max_seq_len_kv,
        dtype=torch.int64,
        device="cuda",
    )
    short_blocks = make_blocks(short_first_position // 4)
    long_blocks = make_blocks(max_seq_len_kv // 4 - 1)
    positions = short_positions.clone()
    blocks = short_blocks.clone()
    table_width = (max_seq_len_kv + storage_page_size - 1) // storage_page_size
    table = torch.arange(table_width, dtype=torch.int32, device="cuda").unsqueeze(0)
    outputs = tuple(
        torch.empty(shape, dtype=torch.int32, device="cuda")
        for shape in get_prims_ts_q_token_kv_block_sparse_metadata_output_shapes(
            rows,
            block_topk,
            group_size,
            num_query_groups=groups,
        )
    )

    def run() -> None:
        build_prims_ts_q_token_kv_block_sparse_metadata(
            blocks,
            table,
            requests,
            positions,
            group_size=group_size,
            storage_page_size=storage_page_size,
            max_seq_len_kv=max_seq_len_kv,
            qo_indptr=qo_indptr,
            out=outputs,
        )

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()

    blocks.copy_(long_blocks)
    positions.copy_(long_positions)
    graph.replay()
    torch.cuda.synchronize()
    _assert_metadata_matches(
        outputs,
        _reference(
            blocks,
            table,
            requests,
            positions,
            storage_page_size,
            group_size,
            qo_indptr,
        ),
    )

    blocks.copy_(short_blocks)
    positions.copy_(short_positions)
    graph.replay()
    torch.cuda.synchronize()
    _assert_metadata_matches(
        outputs,
        _reference(
            blocks,
            table,
            requests,
            positions,
            storage_page_size,
            group_size,
            qo_indptr,
        ),
    )

    blocks.copy_(long_blocks)
    positions.copy_(long_positions)
    graph.replay()
    torch.cuda.synchronize()
    _assert_metadata_matches(
        outputs,
        _reference(
            blocks,
            table,
            requests,
            positions,
            storage_page_size,
            group_size,
            qo_indptr,
        ),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_grouped_q_token_kv_block_sparse_masks_blocks_beyond_small_logical_bound() -> (
    None
):
    """Ignore IDs above an actual-sequence bound despite a wide block table."""

    group_size = 2
    storage_page_size = 16
    max_seq_len_kv = 2051
    logical_block_bound = (max_seq_len_kv + 3) // 4
    blocks = torch.tensor(
        (
            (0, logical_block_bound - 1, logical_block_bound, 543),
            (0, logical_block_bound - 1, logical_block_bound, 543),
        ),
        dtype=torch.int32,
        device="cuda",
    )
    table = torch.arange(1024, dtype=torch.int32, device="cuda").unsqueeze(0)
    requests = torch.zeros(group_size, dtype=torch.int32, device="cuda")
    positions = torch.tensor((2049, 2050), dtype=torch.int64, device="cuda")
    outputs = tuple(
        torch.full(shape, -7, dtype=torch.int32, device="cuda")
        for shape in get_prims_ts_q_token_kv_block_sparse_metadata_output_shapes(
            blocks.shape[0],
            blocks.shape[1],
            group_size,
        )
    )

    (
        q_token_kv_block_sparse_page_indices,
        q_token_kv_block_sparse_page_memberships,
        seq_lens,
    ) = build_prims_ts_q_token_kv_block_sparse_metadata(
        blocks,
        table,
        requests,
        positions,
        group_size=group_size,
        storage_page_size=storage_page_size,
        max_seq_len_kv=max_seq_len_kv,
        out=outputs,
    )

    torch.testing.assert_close(
        q_token_kv_block_sparse_page_indices[0, :2],
        torch.tensor((0, logical_block_bound - 1), dtype=torch.int32, device="cuda"),
    )
    torch.testing.assert_close(
        q_token_kv_block_sparse_page_memberships.view(torch.uint8)[0, :2],
        torch.full((2,), 0b11, dtype=torch.uint8, device="cuda"),
    )
    torch.testing.assert_close(
        seq_lens,
        torch.tensor((7,), dtype=torch.int32, device="cuda"),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("packed", (False, True))
def test_grouped_q_token_kv_block_sparse_rejects_selected_blocks_beyond_each_query_causal_prefix(
    packed: bool,
) -> None:
    """Do not admit a future complete block through the selected-index list."""

    group_size = 4
    block_topk = 8
    storage_page_size = 16
    max_seq_len_kv = 128
    blocks = torch.tensor(
        (
            (0, 4, 5, 6, -1, -1, -1, -1),
            (0, 4, 5, 6, -1, -1, -1, -1),
            (0, 4, 5, 6, -1, -1, -1, -1),
            (0, 4, 5, 6, 7, -1, -1, -1),
        ),
        dtype=torch.int32,
        device="cuda",
    )
    table = torch.arange(
        max_seq_len_kv // storage_page_size,
        dtype=torch.int32,
        device="cuda",
    ).unsqueeze(0)
    requests = torch.zeros(group_size, dtype=torch.int32, device="cuda")
    positions = torch.tensor((20, 21, 22, 23), dtype=torch.int64, device="cuda")
    qo_indptr = (
        torch.tensor((0, group_size), dtype=torch.int32, device="cuda")
        if packed
        else None
    )
    outputs = tuple(
        torch.full(shape, -7, dtype=torch.int32, device="cuda")
        for shape in get_prims_ts_q_token_kv_block_sparse_metadata_output_shapes(
            group_size,
            block_topk,
            group_size,
            num_query_groups=1,
        )
    )

    actual = build_prims_ts_q_token_kv_block_sparse_metadata(
        blocks,
        table,
        requests,
        positions,
        group_size=group_size,
        storage_page_size=storage_page_size,
        max_seq_len_kv=max_seq_len_kv,
        qo_indptr=qo_indptr,
        out=outputs,
    )
    expected = _reference(
        blocks,
        table,
        requests,
        positions,
        storage_page_size,
        group_size,
        qo_indptr,
    )

    _assert_metadata_matches(actual, expected)
    torch.testing.assert_close(
        actual[0][0, :3],
        torch.tensor((0, 4, 5), dtype=torch.int32, device="cuda"),
    )
    torch.testing.assert_close(
        actual[1].view(torch.uint8)[0, :3],
        torch.full((3,), 0b1111, dtype=torch.uint8, device="cuda"),
    )
    torch.testing.assert_close(
        actual[2],
        torch.tensor((12,), dtype=torch.int32, device="cuda"),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("max_num_storage_pages", (64, 1024))
def test_grouped_q_token_kv_block_sparse_empty_union_publishes_positive_seq_len(
    max_num_storage_pages: int,
) -> None:
    """Keep both grouped pack implementations inside the positive-length ABI."""

    group_size = 4
    block_topk = 8
    storage_page_size = 16
    blocks = torch.full((1, block_topk), -1, dtype=torch.int32, device="cuda")
    table = torch.zeros(
        (1, max_num_storage_pages),
        dtype=torch.int32,
        device="cuda",
    )
    requests = torch.zeros(1, dtype=torch.int32, device="cuda")
    # One packed partial group ending exactly on a page boundary has no
    # implicit causal-tail page. Invalid selected IDs therefore form a valid
    # zero-union stress case.
    positions = torch.tensor((3,), dtype=torch.int64, device="cuda")
    qo_indptr = torch.tensor((0, 1), dtype=torch.int32, device="cuda")
    outputs = tuple(
        torch.empty(shape, dtype=torch.int32, device="cuda")
        for shape in get_prims_ts_q_token_kv_block_sparse_metadata_output_shapes(
            blocks.shape[0],
            block_topk,
            group_size,
            num_query_groups=1,
        )
    )
    for tensor in outputs:
        tensor.fill_(0x55555555)

    (
        q_token_kv_block_sparse_page_indices,
        q_token_kv_block_sparse_page_memberships,
        seq_lens,
    ) = build_prims_ts_q_token_kv_block_sparse_metadata(
        blocks,
        table,
        requests,
        positions,
        group_size=group_size,
        storage_page_size=storage_page_size,
        max_seq_len_kv=table.shape[1] * storage_page_size,
        qo_indptr=qo_indptr,
        out=outputs,
    )

    torch.testing.assert_close(seq_lens, torch.ones_like(seq_lens))
    torch.testing.assert_close(
        q_token_kv_block_sparse_page_indices[:, 0],
        torch.full_like(q_token_kv_block_sparse_page_indices[:, 0], -1),
    )
    torch.testing.assert_close(
        q_token_kv_block_sparse_page_memberships.view(torch.uint8)[:, 0],
        torch.zeros_like(
            q_token_kv_block_sparse_page_memberships.view(torch.uint8)[:, 0]
        ),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_q_token_kv_block_sparse_sort_union_cuda_graph_reloads_and_invalidates() -> (
    None
):
    (
        blocks,
        table,
        requests,
        positions,
        storage_page_size,
        _,
    ) = _make_sort_union_case(5, False)
    output_shapes = get_prims_ts_q_token_kv_block_sparse_metadata_output_shapes(
        blocks.shape[0], blocks.shape[1], 5
    )
    outputs = tuple(
        torch.empty(shape, dtype=torch.int32, device="cuda") for shape in output_shapes
    )
    outputs[1].fill_(0x5A5A5A5A)

    def run() -> None:
        build_prims_ts_q_token_kv_block_sparse_metadata(
            blocks,
            table,
            requests,
            positions,
            group_size=5,
            storage_page_size=storage_page_size,
            max_seq_len_kv=table.shape[1] * storage_page_size,
            out=outputs,
        )

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()

    table.add_(101)
    graph.replay()
    torch.cuda.synchronize()
    expected = _reference(blocks, table, requests, positions, storage_page_size, 5)
    _assert_metadata_matches(outputs, expected)

    valid_positions = positions.clone()
    # Both endpoints and interior lanes must reject out-of-range Int64 values
    # before any subtraction or expected-position arithmetic can overflow.
    for row, value in (
        (0, torch.iinfo(torch.int64).min),
        (4, torch.iinfo(torch.int64).max),
        (2, torch.iinfo(torch.int64).max),
    ):
        positions.copy_(valid_positions)
        positions[row] = value
        graph.replay()
        torch.cuda.synchronize()
        assert outputs[2][0].item() == 1
        assert outputs[0][0, 0].item() == -1
    positions.copy_(valid_positions)

    positions[2].add_(1)
    graph.replay()
    torch.cuda.synchronize()
    assert outputs[2][0].item() == 1
    assert outputs[0][0, 0].item() == -1

    # Restore a valid group and grow its live union. Every newly observable
    # page index and membership word must be produced by this replay; bytes
    # beyond the rounded live word prefix remain intentionally unspecified.
    positions[2].sub_(1)
    blocks[2].add_(16)
    graph.replay()
    torch.cuda.synchronize()
    expected = _reference(blocks, table, requests, positions, storage_page_size, 5)
    _assert_metadata_matches(outputs, expected)


def _fixed_q_token_kv_block_sparse_shape(
    num_routes: int,
    group_size: int,
    num_qo_heads: int = 12,
    head_dim: int = 256,
) -> tuple[int, int, int, int, int]:
    """Return the canonical fixed decode shape [B, Nq, G, Hq, D]."""

    return (num_routes, 1, group_size, num_qo_heads, head_dim)


def _as_lower_level_decode_view(tensor: torch.Tensor) -> torch.Tensor:
    """Flatten canonical fixed QToken-KvBlock-Sparse-Attention route axes without copying storage."""

    flattened = tensor.flatten(0, 1)
    return flattened.squeeze(1) if tensor.shape[2] == 1 else flattened


def _run_private_q_token_kv_block_sparse_decode(
    query: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    q_token_kv_block_sparse_page_indices: torch.Tensor,
    q_token_kv_block_sparse_page_memberships: torch.Tensor,
    seq_lens: torch.Tensor,
    max_seq_len: int,
    group_size: int,
    out: torch.Tensor,
) -> torch.Tensor:
    """Exercise the lower-level QToken-KvBlock-Sparse-Attention route without exposing it publicly."""

    from flashinfer.attention.prims_ts.variants.decode.plan import (
        prepare_batch_decode_plan,
    )
    from flashinfer.attention.prims_ts.variants.decode.launch import (
        resolve_decode_workspace_layout,
    )

    layout = resolve_decode_workspace_layout(
        int(query.shape[0]),
        int(query.shape[-2]),
        int(k_cache.shape[1]),
        int(query.shape[-1]),
        4,
        max_seq_len,
        group_size,
        query.dtype,
        k_cache.dtype,
        v_cache.dtype,
        out.dtype,
        "HND",
        "causal",
        False,
        -1,
        int(k_cache.shape[2]),
        query.device,
        use_q_token_kv_block_sparse_route=True,
    )
    workspace = torch.zeros(layout.total_bytes, dtype=torch.uint8, device=query.device)
    if group_size == 1:
        assert q_token_kv_block_sparse_page_memberships.shape == (
            q_token_kv_block_sparse_page_indices.shape[0],
            0,
        )
    plan, prepared_out = prepare_batch_decode_plan(
        query,
        (k_cache, v_cache),
        workspace,
        q_token_kv_block_sparse_page_indices,
        seq_lens,
        max_seq_len,
        seq_len_q=group_size,
        qo_indptr=None,
        max_q_len=None,
        out=out,
        out_dtype=out.dtype,
        mask_type="causal",
        window_left=-1,
        kv_layout="HND",
        page_size=4,
        use_q_token_kv_block_sparse_route=True,
        q_token_kv_block_sparse_page_memberships=(
            q_token_kv_block_sparse_page_memberships if group_size > 1 else None
        ),
    )
    return plan.run(query, (k_cache, v_cache), out=prepared_out)


@_REQUIRES_PRIMS_TS_ATTENTION
@pytest.mark.parametrize(
    ("group_size", "num_qo_heads", "segment_memberships", "expected_keeps"),
    (
        (2, 8, (0b01, 0b10, 0b11, 0b01, 0b10), False),
        (2, 12, (0b01, 0b10, 0b11, 0b01, 0b10), True),
        (4, 12, (0b0001, 0b0010, 0b0100, 0b1111, 0b1000), True),
    ),
)
def test_grouped_split_q_token_kv_block_sparse_memberships_cross_kv128_boundaries(
    group_size: int,
    num_qo_heads: int,
    segment_memberships: tuple[int, ...],
    expected_keeps: bool,
) -> None:
    """Keep split-local membership addressing aligned to each KV128 tile.

    Every 32 page-four locators form one KV128 tile.  Using a different
    membership mask in each tile makes a split that restarts the membership
    pointer, or applies the locator stride to membership words, visibly route
    pages to the wrong query.  Eight-head Q2 (16 rows) covers the production
    SwapsMmaAb path; twelve-head Q2 and Q4 (24 and 48 rows) cover KeepsMmaAb,
    which D256 BF16 takes beyond 16 rows. All resolve to a separate-reduction
    split-KV launch.
    """

    batch_size = 1
    num_kv_heads = 1
    head_dim = 256
    sparse_page_size = 4
    storage_page_size = 16
    pages_per_kv128 = 128 // sparse_page_size
    num_q_token_kv_block_sparse_pages = len(segment_memberships) * pages_per_kv128
    max_seq_len = num_q_token_kv_block_sparse_pages * sparse_page_size

    decode_launch.resolve_decode_launch_spec.cache_clear()
    spec = decode_launch.resolve_decode_launch_spec(
        torch.cuda.current_device(),
        batch_size,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        sparse_page_size,
        max_seq_len,
        group_size,
        "bfloat16",
        "bfloat16",
        "bfloat16",
        "bfloat16",
        "HND",
        "causal",
        False,
        -1,
        storage_page_size,
        True,
        False,
    )
    assert spec.config.use_keeps_mma_ab is expected_keeps
    # D256 takes SwapsMmaAb only up to 16 rows (Q8/Q16 tiles): on GB300 a Swaps
    # Q32 tile measured 10-110% slower than the Keeps Q64 tile at every dtype
    # (``SWAPS_MAX_ROWS_D256``), so 24 and 48 rows take Keeps Q64.
    assert spec.config.tile_size_q == (64 if expected_keeps else 16)
    # The exact first-wave fanout is device-capacity dependent; this test only
    # requires a real multi-split launch to exercise split-local addressing.
    assert spec.config.splits_kv == spec.config.max_splits_kv
    assert spec.config.splits_kv > 1
    assert spec.config.use_separate_reduction_kernel

    q_token_kv_block_sparse_page_indices = torch.arange(
        num_q_token_kv_block_sparse_pages, dtype=torch.int32, device="cuda"
    ).unsqueeze(0)
    membership_bytes = torch.tensor(
        [
            membership
            for membership in segment_memberships
            for _ in range(pages_per_kv128)
        ],
        dtype=torch.uint8,
        device="cuda",
    ).unsqueeze(0)
    assert membership_bytes.shape[1] % 4 == 0
    q_token_kv_block_sparse_page_memberships = membership_bytes.contiguous().view(
        torch.int32
    )
    seq_lens = torch.full((batch_size,), max_seq_len, dtype=torch.int32, device="cuda")

    query = torch.zeros(
        batch_size,
        group_size,
        num_qo_heads,
        head_dim,
        dtype=torch.bfloat16,
        device="cuda",
    )
    num_storage_pages = (
        num_q_token_kv_block_sparse_pages * sparse_page_size // storage_page_size
    )
    k_cache = torch.zeros(
        num_storage_pages,
        num_kv_heads,
        storage_page_size,
        head_dim,
        dtype=torch.bfloat16,
        device="cuda",
    )
    # Each page-four locator owns a distinct vector, repeated for its four
    # tokens.  With Q=K=0, each query output is the exact mean of the vectors
    # selected by that query's membership bit.
    torch.manual_seed(1771 + group_size)
    page_values = torch.randn(
        num_q_token_kv_block_sparse_pages,
        head_dim,
        dtype=torch.float32,
        device="cuda",
    )
    v_cache = (
        page_values.to(torch.bfloat16)
        .unsqueeze(1)
        .expand(-1, sparse_page_size, -1)
        .reshape(num_storage_pages, num_kv_heads, storage_page_size, head_dim)
        .contiguous()
    )
    output = torch.empty_like(query)
    _run_private_q_token_kv_block_sparse_decode(
        query,
        k_cache,
        v_cache,
        q_token_kv_block_sparse_page_indices,
        q_token_kv_block_sparse_page_memberships,
        seq_lens,
        max_seq_len,
        group_size,
        output,
    )
    torch.cuda.synchronize()

    reference = torch.empty_like(output, dtype=torch.float32)
    for query_index in range(group_size):
        selected_pages = (membership_bytes[0] & (1 << query_index)).bool()
        assert selected_pages.any()
        selected_mean = page_values[selected_pages].mean(dim=0)
        reference[0, query_index] = selected_mean.unsqueeze(0).expand(num_qo_heads, -1)
    torch.testing.assert_close(output.float(), reference, rtol=2e-2, atol=2e-2)


@_REQUIRES_PRIMS_TS_ATTENTION
@pytest.mark.parametrize("group_size", (1, 2, 4, 5))
def test_q_token_kv_block_sparse_attention_hides_workspace_metadata(
    monkeypatch: pytest.MonkeyPatch,
    group_size: int,
) -> None:
    blocks, table, requests, positions, storage_page_size = _make_case(group_size, 8)
    num_routes = table.shape[0]
    num_qo_heads = 12
    head_dim = 256
    query_shape = _fixed_q_token_kv_block_sparse_shape(
        num_routes, group_size, num_qo_heads, head_dim
    )
    query = torch.zeros(query_shape, dtype=torch.bfloat16, device="cuda")
    num_physical_pages = int(table.max().item()) + 1
    k_cache = torch.zeros(
        num_physical_pages,
        1,
        storage_page_size,
        head_dim,
        dtype=torch.bfloat16,
        device="cuda",
    )
    v_cache = torch.zeros_like(k_cache)
    workspace_bytes = get_prims_ts_q_token_kv_block_sparse_workspace_size(
        query,
        k_cache,
        table,
        group_size=query.shape[2],
        block_topk=blocks.shape[1],
        max_seq_len_kv=table.shape[1] * storage_page_size,
        out_dtype=torch.bfloat16,
    )
    workspace_layout = get_workspace_layout(
        blocks.shape[0],
        blocks.shape[1],
        table.shape[1],
        storage_page_size,
        group_size,
        max_seq_len_kv=table.shape[1] * storage_page_size,
        num_qo_heads=num_qo_heads,
        num_kv_heads=1,
        head_dim=head_dim,
        q_dtype=torch.bfloat16,
        kv_dtype=torch.bfloat16,
        out_dtype=torch.bfloat16,
        device="cuda",
    )
    workspace = torch.empty(workspace_bytes, dtype=torch.uint8, device="cuda")
    views = workspace_layout.bind(workspace)
    output = torch.empty_like(query)
    calls: dict[str, object] = {}

    class FakeAttentionPlan:
        direct_q1_inputs = ()
        flat_locator_heads = 1
        flat_kv_scales = False
        uses_route_order = False

        def check_kv(self, kv_cache, kv_scale_factors=None):
            return (*kv_cache, *(kv_scale_factors or ()))

        def run_unchecked(
            self,
            actual_query: torch.Tensor,
            out: torch.Tensor,
            scale_qk: float,
            scale_v: float,
            direct_q1_inputs=None,
            **_launch_overrides,
        ) -> torch.Tensor:
            expected_query = _as_lower_level_decode_view(query)
            expected_output = _as_lower_level_decode_view(output)
            assert actual_query.shape == expected_query.shape
            assert actual_query.data_ptr() == expected_query.data_ptr()
            assert out.shape == expected_output.shape
            assert out.data_ptr() == expected_output.data_ptr()
            assert scale_qk == pytest.approx(head_dim**-0.5)
            assert scale_v == 1.0
            return out

    def fake_prepare(
        actual_query: torch.Tensor,
        _paged_kv_cache: tuple[torch.Tensor, torch.Tensor],
        scratch_buffer: torch.Tensor,
        q_token_kv_block_sparse_page_indices: torch.Tensor,
        actual_seq_lens: torch.Tensor,
        _max_seq_len: int,
        **kwargs,
    ) -> tuple[FakeAttentionPlan, torch.Tensor]:
        calls["scratch"] = scratch_buffer
        calls["page_indices"] = q_token_kv_block_sparse_page_indices
        expected_query = _as_lower_level_decode_view(query)
        expected_output = _as_lower_level_decode_view(output)
        assert actual_query.shape == expected_query.shape
        assert actual_query.data_ptr() == expected_query.data_ptr()
        assert (
            q_token_kv_block_sparse_page_indices.data_ptr()
            == views.q_token_kv_block_sparse_page_indices.data_ptr()
        )
        q_token_kv_block_sparse_page_memberships = kwargs[
            "q_token_kv_block_sparse_page_memberships"
        ]
        if group_size == 1:
            assert q_token_kv_block_sparse_page_memberships is None
            assert views.q_token_kv_block_sparse_page_memberships.shape == (
                num_routes,
                0,
            )
        else:
            assert isinstance(q_token_kv_block_sparse_page_memberships, torch.Tensor)
            assert (
                q_token_kv_block_sparse_page_memberships.data_ptr()
                == views.q_token_kv_block_sparse_page_memberships.data_ptr()
            )
        assert actual_seq_lens.data_ptr() == views.seq_lens.data_ptr()
        assert kwargs["out"].shape == expected_output.shape
        assert kwargs["out"].data_ptr() == expected_output.data_ptr()
        assert scratch_buffer.data_ptr() == (
            workspace.data_ptr() + workspace_layout.attention_workspace_byte_offset
        )
        return FakeAttentionPlan(), expected_output

    _patch_decode(
        monkeypatch,
        "prepare_batch_decode_plan",
        fake_prepare,
    )
    assert (
        prims_ts_q_token_kv_block_sparse_attention(
            query,
            (k_cache, v_cache),
            blocks,
            table,
            requests,
            positions,
            workspace,
            group_size=query.shape[2],
            out=output,
            max_seq_len_kv=table.shape[1] * storage_page_size,
        )
        is output
    )

    expected = _reference(
        blocks,
        table,
        requests,
        positions,
        storage_page_size,
        group_size,
    )
    q_token_kv_block_sparse_page_indices = calls["page_indices"]
    scratch = calls["scratch"]
    assert isinstance(q_token_kv_block_sparse_page_indices, torch.Tensor)
    assert isinstance(scratch, torch.Tensor)
    _assert_metadata_matches(
        (
            q_token_kv_block_sparse_page_indices,
            views.q_token_kv_block_sparse_page_memberships,
            views.seq_lens,
        ),
        expected,
        query_major_memberships=workspace_layout.query_major_memberships,
    )
    assert scratch.data_ptr() > q_token_kv_block_sparse_page_indices.data_ptr()


@_REQUIRES_PRIMS_TS_ATTENTION
@pytest.mark.parametrize("group_size", (1, 4))
def test_q_token_kv_block_sparse_fixed_5d_layout_flattens_route_axes_without_copy(
    monkeypatch: pytest.MonkeyPatch,
    group_size: int,
) -> None:
    blocks, table, requests, positions, storage_page_size = _make_case(group_size, 8)
    batch_size = 2
    groups_per_request = 1
    query = torch.zeros(
        batch_size,
        groups_per_request,
        group_size,
        12,
        256,
        dtype=torch.bfloat16,
        device="cuda",
    )
    output = torch.empty_like(query)
    k_cache = torch.zeros(
        int(table.max().item()) + 1,
        1,
        storage_page_size,
        256,
        dtype=torch.bfloat16,
        device="cuda",
    )
    v_cache = torch.zeros_like(k_cache)
    workspace = torch.empty(
        get_prims_ts_q_token_kv_block_sparse_workspace_size(
            query,
            k_cache,
            table,
            group_size=query.shape[2],
            block_topk=blocks.shape[1],
            max_seq_len_kv=table.shape[1] * storage_page_size,
            out_dtype=output.dtype,
        ),
        dtype=torch.uint8,
        device="cuda",
    )
    calls: dict[str, torch.Tensor] = {}

    class FakeAttentionPlan:
        direct_q1_inputs = ()
        flat_locator_heads = 1
        flat_kv_scales = False
        uses_route_order = False

        def check_kv(self, kv_cache, kv_scale_factors=None):
            return (*kv_cache, *(kv_scale_factors or ()))

        def run_unchecked(
            self,
            actual_query: torch.Tensor,
            out: torch.Tensor,
            scale_qk: float,
            scale_v: float,
            direct_q1_inputs=None,
            **_launch_overrides,
        ) -> torch.Tensor:
            expected_shape = (
                (batch_size, 12, 256)
                if group_size == 1
                else (batch_size, group_size, 12, 256)
            )
            assert actual_query.shape == expected_shape
            assert out.shape == actual_query.shape
            assert actual_query.data_ptr() == query.data_ptr()
            assert out.data_ptr() == output.data_ptr()
            assert scale_qk == pytest.approx(256**-0.5)
            assert scale_v == pytest.approx(0.25)
            out.fill_(3)
            calls["query"] = actual_query
            return out

    def fake_prepare(
        actual_query: torch.Tensor,
        _paged_kv_cache: tuple[torch.Tensor, torch.Tensor],
        _scratch_buffer: torch.Tensor,
        *_args: object,
        **kwargs: object,
    ) -> tuple[FakeAttentionPlan, torch.Tensor]:
        actual_output = kwargs["out"]
        assert isinstance(actual_output, torch.Tensor)
        expected_shape = (
            (batch_size, 12, 256)
            if group_size == 1
            else (batch_size, group_size, 12, 256)
        )
        assert actual_query.shape == expected_shape
        assert actual_output.shape == actual_query.shape
        assert actual_query.data_ptr() == query.data_ptr()
        assert actual_output.data_ptr() == output.data_ptr()
        return FakeAttentionPlan(), actual_output

    _patch_decode(
        monkeypatch,
        "prepare_batch_decode_plan",
        fake_prepare,
    )
    result = prims_ts_q_token_kv_block_sparse_attention(
        query,
        (k_cache, v_cache),
        blocks,
        table,
        requests,
        positions,
        workspace,
        group_size=query.shape[2],
        bmm2_scale=0.25,
        out=output,
        max_seq_len_kv=table.shape[1] * storage_page_size,
    )
    assert result is output
    assert "query" in calls
    assert torch.all(output == 3)


@_REQUIRES_PRIMS_TS_ATTENTION
@pytest.mark.parametrize("group_size", (1, 4))
def test_prepared_q_token_kv_block_sparse_fixed_5d_plan_flattens_runtime_views(
    monkeypatch: pytest.MonkeyPatch,
    group_size: int,
) -> None:
    blocks, table, requests, positions, storage_page_size = _make_case(group_size, 8)
    query = torch.zeros(2, 1, group_size, 12, 256, dtype=torch.bfloat16, device="cuda")
    output = torch.empty_like(query)
    k_cache = torch.zeros(
        int(table.max().item()) + 1,
        1,
        storage_page_size,
        256,
        dtype=torch.bfloat16,
        device="cuda",
    )
    v_cache = torch.zeros_like(k_cache)
    workspace = torch.empty(
        get_prims_ts_q_token_kv_block_sparse_workspace_size(
            query,
            k_cache,
            table,
            group_size=query.shape[2],
            block_topk=blocks.shape[1],
            max_seq_len_kv=table.shape[1] * storage_page_size,
            out_dtype=output.dtype,
        ),
        dtype=torch.uint8,
        device="cuda",
    )
    calls: dict[str, bool] = {}

    class FakeAttentionPlan:
        direct_q1_inputs = ()
        flat_locator_heads = 1
        flat_kv_scales = False
        uses_route_order = False

        def check_kv(self, kv_cache, kv_scale_factors=None):
            return (*kv_cache, *(kv_scale_factors or ()))

        def run_unchecked(
            self,
            actual_query: torch.Tensor,
            actual_output: torch.Tensor,
            _scale_qk: float,
            _scale_v: float,
            direct_q1_inputs=None,
            **_launch_overrides,
        ) -> torch.Tensor:
            expected_shape = (
                (2, 12, 256) if group_size == 1 else (2, group_size, 12, 256)
            )
            assert actual_query.shape == expected_shape
            assert actual_output.shape == actual_query.shape
            assert actual_query.data_ptr() == query.data_ptr()
            assert actual_output.data_ptr() == output.data_ptr()
            actual_output.fill_(4)
            calls["ran"] = True
            return actual_output

    def fake_prepare(
        actual_query: torch.Tensor,
        _cache: tuple[torch.Tensor, torch.Tensor],
        _attention_workspace: torch.Tensor,
        *_args: object,
        **kwargs: object,
    ) -> tuple[FakeAttentionPlan, torch.Tensor]:
        actual_output = kwargs["out"]
        assert isinstance(actual_output, torch.Tensor)
        expected_shape = (2, 12, 256) if group_size == 1 else (2, group_size, 12, 256)
        assert actual_query.shape == expected_shape
        assert actual_output.shape == actual_query.shape
        return FakeAttentionPlan(), actual_output

    _patch_decode(
        monkeypatch,
        "prepare_batch_decode_plan",
        fake_prepare,
    )
    plan = prepare_prims_ts_q_token_kv_block_sparse_attention(
        query,
        (k_cache, v_cache),
        blocks,
        table,
        requests,
        positions,
        workspace,
        group_size=query.shape[2],
        out=output,
        max_seq_len_kv=table.shape[1] * storage_page_size,
    )
    assert (
        plan.run(
            query,
            blocks,
            table,
            requests,
            positions,
            kv_tensors=(k_cache, v_cache),
            out=output,
        )
        is output
    )
    assert calls["ran"] is True
    assert torch.all(output == 4)


@_REQUIRES_PRIMS_TS_ATTENTION
@pytest.mark.parametrize("requested_group_size", (None, 1, 3, 8))
def test_q_token_kv_block_sparse_fixed_decode_matches_packed_prefill_layout(
    requested_group_size: int | None,
) -> None:
    group_size = 1 if requested_group_size is None else requested_group_size
    group_kwargs = {} if requested_group_size is None else {"group_size": group_size}
    blocks, table, requests, positions, storage_page_size = _make_case(group_size, 8)
    routes = table.shape[0]
    torch.manual_seed(42)
    fixed_query = torch.randn(
        _fixed_q_token_kv_block_sparse_shape(routes, group_size),
        dtype=torch.bfloat16,
        device="cuda",
    )
    packed_query = fixed_query.reshape(blocks.shape[0], 12, 256)
    qo_indptr = torch.arange(
        0,
        blocks.shape[0] + 1,
        group_size,
        dtype=torch.int32,
        device="cuda",
    )
    k_cache = torch.randn(
        int(table.max().item()) + 1,
        1,
        storage_page_size,
        256,
        dtype=torch.bfloat16,
        device="cuda",
    )
    v_cache = torch.randn_like(k_cache)

    def run(
        query: torch.Tensor,
        *,
        packed_qo_indptr: torch.Tensor | None = None,
    ) -> torch.Tensor:
        output = torch.empty_like(query)
        workspace = torch.empty(
            get_prims_ts_q_token_kv_block_sparse_workspace_size(
                query,
                k_cache,
                table,
                block_topk=blocks.shape[1],
                max_seq_len_kv=table.shape[1] * storage_page_size,
                out_dtype=output.dtype,
                qo_indptr=packed_qo_indptr,
                **group_kwargs,
            ),
            dtype=torch.uint8,
            device="cuda",
        )
        return prims_ts_q_token_kv_block_sparse_attention(
            query,
            (k_cache, v_cache),
            blocks,
            table,
            requests,
            positions,
            workspace,
            out=output,
            max_seq_len_kv=table.shape[1] * storage_page_size,
            qo_indptr=packed_qo_indptr,
            **group_kwargs,
        )

    fixed_output = run(fixed_query)
    packed_output = run(packed_query, packed_qo_indptr=qo_indptr)
    torch.testing.assert_close(fixed_output.reshape_as(packed_output), packed_output)


@_REQUIRES_PRIMS_TS_ATTENTION
@pytest.mark.parametrize(("seq_len_q", "group_size"), ((3, 2), (5, 3)))
def test_q_token_kv_block_sparse_fixed_decode_supports_padded_final_route(
    seq_len_q: int, group_size: int
) -> None:
    """Caller-selected G may pad a shorter final route with semantic dummy rows."""
    live_rows = seq_len_q
    blocks, table, requests, positions, storage_page_size = _make_case(group_size, 8)
    rows = math.ceil(seq_len_q / group_size) * group_size
    blocks = blocks[:rows].clone()
    table = table[:1].clone()
    requests = torch.zeros(rows, dtype=torch.int32, device="cuda")
    positions = torch.arange(
        int(positions[0].item()),
        int(positions[0].item()) + rows,
        dtype=torch.int64,
        device="cuda",
    )
    torch.manual_seed(2026)
    fixed_query = torch.randn(
        1,
        rows // group_size,
        group_size,
        12,
        256,
        dtype=torch.bfloat16,
        device="cuda",
    )
    packed_query = fixed_query.reshape(rows, 12, 256)[:live_rows].contiguous()
    qo_indptr = torch.tensor(
        (0, group_size, live_rows), dtype=torch.int32, device="cuda"
    )
    k_cache = torch.randn(
        int(table.max().item()) + 1,
        1,
        storage_page_size,
        256,
        dtype=torch.bfloat16,
        device="cuda",
    )
    v_cache = torch.randn_like(k_cache)

    def run(
        query: torch.Tensor,
        actual_blocks: torch.Tensor,
        actual_requests: torch.Tensor,
        actual_positions: torch.Tensor,
        *,
        packed_qo_indptr: torch.Tensor | None = None,
    ) -> torch.Tensor:
        output = torch.empty_like(query)
        workspace = torch.empty(
            get_prims_ts_q_token_kv_block_sparse_workspace_size(
                query,
                k_cache,
                table,
                block_topk=blocks.shape[1],
                max_seq_len_kv=table.shape[1] * storage_page_size,
                out_dtype=output.dtype,
                qo_indptr=packed_qo_indptr,
                group_size=group_size,
            ),
            dtype=torch.uint8,
            device="cuda",
        )
        return prims_ts_q_token_kv_block_sparse_attention(
            query,
            (k_cache, v_cache),
            actual_blocks,
            table,
            actual_requests,
            actual_positions,
            workspace,
            out=output,
            max_seq_len_kv=table.shape[1] * storage_page_size,
            qo_indptr=packed_qo_indptr,
            group_size=group_size,
        )

    fixed_output = run(fixed_query, blocks, requests, positions)
    packed_output = run(
        packed_query,
        blocks[:live_rows],
        requests[:live_rows],
        positions[:live_rows],
        packed_qo_indptr=qo_indptr,
    )
    assert torch.isfinite(fixed_output).all()
    torch.testing.assert_close(
        fixed_output.reshape(rows, 12, 256)[:live_rows],
        packed_output,
        rtol=1e-2,
        atol=1e-2,
    )


@_REQUIRES_PRIMS_TS_ATTENTION
def test_q_token_kv_block_sparse_fixed_multiple_query_groups_match_packed_layout() -> (
    None
):
    """Fixed [B,Nq,G,Hq,D] preserves route order when Nq is greater than one."""

    group_size = 4
    groups_per_request = 2
    blocks, table, _, _, storage_page_size = _make_case(group_size, 8)
    batch_size = table.shape[0]
    block_topk = blocks.shape[1]
    blocks = (
        blocks.reshape(batch_size, group_size, block_topk)
        .repeat_interleave(groups_per_request, dim=0)
        .reshape(batch_size * groups_per_request * group_size, block_topk)
        .contiguous()
    )
    requests = torch.arange(batch_size, dtype=torch.int32, device="cuda")
    requests = requests.repeat_interleave(groups_per_request * group_size)
    base_position = 4 * block_topk - 1
    positions = (
        torch.arange(
            groups_per_request * group_size,
            dtype=torch.int64,
            device="cuda",
        )
        .repeat(batch_size)
        .add_(base_position)
    )
    torch.manual_seed(31415)
    fixed_query = torch.randn(
        batch_size,
        groups_per_request,
        group_size,
        12,
        256,
        dtype=torch.bfloat16,
        device="cuda",
    )
    packed_query = fixed_query.reshape(-1, 12, 256)
    qo_indptr = torch.arange(
        0,
        packed_query.shape[0] + 1,
        group_size,
        dtype=torch.int32,
        device="cuda",
    )
    k_cache = torch.randn(
        int(table.max().item()) + 1,
        1,
        storage_page_size,
        256,
        dtype=torch.bfloat16,
        device="cuda",
    )
    v_cache = torch.randn_like(k_cache)

    def run(
        query: torch.Tensor,
        *,
        packed_qo_indptr: torch.Tensor | None = None,
    ) -> torch.Tensor:
        output = torch.empty_like(query)
        workspace = torch.empty(
            get_prims_ts_q_token_kv_block_sparse_workspace_size(
                query,
                k_cache,
                table,
                block_topk=block_topk,
                max_seq_len_kv=table.shape[1] * storage_page_size,
                out_dtype=output.dtype,
                qo_indptr=packed_qo_indptr,
                group_size=group_size,
            ),
            dtype=torch.uint8,
            device="cuda",
        )
        return prims_ts_q_token_kv_block_sparse_attention(
            query,
            (k_cache, v_cache),
            blocks,
            table,
            requests,
            positions,
            workspace,
            out=output,
            max_seq_len_kv=table.shape[1] * storage_page_size,
            qo_indptr=packed_qo_indptr,
            group_size=group_size,
        )

    fixed_output = run(fixed_query)
    packed_output = run(packed_query, packed_qo_indptr=qo_indptr)
    torch.testing.assert_close(fixed_output.reshape_as(packed_output), packed_output)


@_REQUIRES_PRIMS_TS_ATTENTION
@pytest.mark.parametrize(
    ("group_size", "dtype"),
    (
        (1, torch.bfloat16),
        (2, torch.bfloat16),
        (4, torch.bfloat16),
        (5, torch.bfloat16),
        (8, torch.float8_e4m3fn),
    ),
)
def test_prepared_q_token_kv_block_sparse_plan_keeps_metadata_and_attention_scratch_disjoint(
    monkeypatch: pytest.MonkeyPatch,
    group_size: int,
    dtype: torch.dtype,
) -> None:
    blocks, table, requests, positions, storage_page_size = _make_case(group_size, 8)
    num_routes = table.shape[0]
    query_shape = _fixed_q_token_kv_block_sparse_shape(num_routes, group_size)
    query = torch.zeros(query_shape, dtype=dtype, device="cuda")
    k_cache = torch.zeros(
        int(table.max().item()) + 1,
        1,
        storage_page_size,
        256,
        dtype=dtype,
        device="cuda",
    )
    v_cache = torch.zeros_like(k_cache)
    output = torch.empty_like(query, dtype=torch.bfloat16)
    layout = get_workspace_layout(
        blocks.shape[0],
        blocks.shape[1],
        table.shape[1],
        storage_page_size,
        group_size,
        max_seq_len_kv=table.shape[1] * storage_page_size,
        num_qo_heads=12,
        num_kv_heads=1,
        head_dim=256,
        q_dtype=query.dtype,
        kv_dtype=k_cache.dtype,
        out_dtype=output.dtype,
        device="cuda",
    )
    workspace = torch.full(
        (layout.total_bytes,), 0xA5, dtype=torch.uint8, device="cuda"
    )
    views = layout.bind(workspace)
    calls: dict[str, object] = {}

    class FakeAttentionPlan:
        direct_q1_inputs = ()
        flat_locator_heads = 1
        flat_kv_scales = False
        uses_route_order = False

        def check_kv(self, kv_cache, kv_scale_factors=None):
            return (*kv_cache, *(kv_scale_factors or ()))

        def run_unchecked(
            self,
            actual_query: torch.Tensor,
            actual_output: torch.Tensor,
            scale_qk: float,
            scale_v: float,
            direct_q1_inputs=None,
            **_launch_overrides,
        ) -> torch.Tensor:
            expected_query = _as_lower_level_decode_view(query)
            assert actual_query.shape == expected_query.shape
            assert actual_query.stride() == expected_query.stride()
            assert actual_output.shape == expected_query.shape
            assert actual_output.stride() == expected_query.stride()
            assert scale_qk == pytest.approx(256**-0.5)
            assert scale_v == 1.0
            actual_output.zero_()
            calls["ran"] = True
            calls["query_ptr"] = actual_query.data_ptr()
            calls["output_ptr"] = actual_output.data_ptr()
            return actual_output

    def fake_prepare(
        actual_query: torch.Tensor,
        _cache: tuple[torch.Tensor, torch.Tensor],
        attention_workspace: torch.Tensor,
        *_args: object,
        **kwargs: object,
    ) -> tuple[FakeAttentionPlan, torch.Tensor]:
        expected_query = _as_lower_level_decode_view(query)
        assert actual_query.shape == expected_query.shape
        assert actual_query.data_ptr() == expected_query.data_ptr()
        assert attention_workspace.data_ptr() == (
            workspace.data_ptr() + layout.attention_workspace_byte_offset
        )
        actual_output = kwargs["out"]
        assert isinstance(actual_output, torch.Tensor)
        assert kwargs["query_major_memberships"] == layout.query_major_memberships
        return FakeAttentionPlan(), actual_output

    _patch_decode(
        monkeypatch,
        "prepare_batch_decode_plan",
        fake_prepare,
    )
    plan = prepare_prims_ts_q_token_kv_block_sparse_attention(
        query,
        (k_cache, v_cache),
        blocks,
        table,
        requests,
        positions,
        workspace,
        group_size=query.shape[2],
        out=output,
        max_seq_len_kv=table.shape[1] * storage_page_size,
    )
    views.attention_workspace_buffer.fill_(0x5A)
    assert (
        plan.run(
            query,
            blocks,
            table,
            requests,
            positions,
            kv_tensors=(k_cache, v_cache),
            out=output,
        )
        is output
    )
    torch.cuda.synchronize()
    assert calls["ran"] is True
    assert torch.all(views.attention_workspace_buffer == 0x5A)
    assert (
        plan.metadata_plan.q_token_kv_block_sparse_page_indices.data_ptr()
        == views.q_token_kv_block_sparse_page_indices.data_ptr()
    )
    assert (
        plan.metadata_plan.q_token_kv_block_sparse_page_memberships.data_ptr()
        == views.q_token_kv_block_sparse_page_memberships.data_ptr()
    )
    assert plan.metadata_plan.seq_lens.data_ptr() == views.seq_lens.data_ptr()
    expected = _reference(
        blocks,
        table,
        requests,
        positions,
        storage_page_size,
        group_size,
    )
    _assert_metadata_matches(
        (
            views.q_token_kv_block_sparse_page_indices,
            views.q_token_kv_block_sparse_page_memberships,
            views.seq_lens,
        ),
        expected,
        query_major_memberships=layout.query_major_memberships,
    )

    replacement_query = query.clone()
    replacement_blocks = blocks.clone()
    replacement_table = table.clone()
    replacement_requests = requests.clone()
    replacement_positions = positions.clone()
    replacement_output = torch.empty_like(output)
    assert (
        plan.run(
            replacement_query,
            replacement_blocks,
            replacement_table,
            replacement_requests,
            replacement_positions,
            kv_tensors=(k_cache, v_cache),
            out=replacement_output,
        )
        is replacement_output
    )
    assert calls["query_ptr"] == replacement_query.data_ptr()
    assert calls["output_ptr"] == replacement_output.data_ptr()

    valid_args = (
        replacement_query,
        replacement_blocks,
        replacement_table,
        replacement_requests,
        replacement_positions,
    )
    invalid_inputs = (
        ("query", (replacement_query[:-1], *valid_args[1:])),
        ("block_indices", (valid_args[0], replacement_blocks[:-1], *valid_args[2:])),
        (
            "block_table",
            (
                valid_args[0],
                valid_args[1],
                replacement_table[:-1],
                *valid_args[3:],
            ),
        ),
        (
            "token_to_request",
            (
                valid_args[0],
                valid_args[1],
                valid_args[2],
                replacement_requests[:-1],
                valid_args[4],
            ),
        ),
        (
            "query_positions",
            (
                valid_args[0],
                valid_args[1],
                valid_args[2],
                valid_args[3],
                replacement_positions[:-1],
            ),
        ),
        ("out", valid_args),
    )
    for name, args in invalid_inputs:
        invalid_out = replacement_output[:-1] if name == "out" else replacement_output
        with pytest.raises(ValueError, match=name):
            plan.run(*args, kv_tensors=(k_cache, v_cache), out=invalid_out)

    wrong_stride_query = torch.empty(
        (
            *replacement_query.shape[:-2],
            replacement_query.shape[-1],
            replacement_query.shape[-2],
        ),
        dtype=replacement_query.dtype,
        device=replacement_query.device,
    ).transpose(-1, -2)
    with pytest.raises(ValueError, match="strides"):
        plan.run(
            wrong_stride_query,
            *valid_args[1:],
            kv_tensors=(k_cache, v_cache),
            out=replacement_output,
        )

    misaligned_query = torch.empty(
        replacement_query.numel() + 1,
        dtype=replacement_query.dtype,
        device=replacement_query.device,
    )[1:].view(replacement_query.shape)
    assert misaligned_query.data_ptr() % 16
    with pytest.raises(ValueError, match="16-byte aligned"):
        plan.run(
            misaligned_query,
            *valid_args[1:],
            kv_tensors=(k_cache, v_cache),
            out=replacement_output,
        )

    misaligned_output = torch.empty(
        replacement_output.numel() + 1,
        dtype=replacement_output.dtype,
        device=replacement_output.device,
    )[1:].view(replacement_output.shape)
    assert misaligned_output.data_ptr() % 16
    with pytest.raises(ValueError, match="16-byte aligned"):
        plan.run(*valid_args, kv_tensors=(k_cache, v_cache), out=misaligned_output)


@_REQUIRES_PRIMS_TS_ATTENTION
def test_prepared_packed_q_token_kv_block_sparse_does_not_materialize_route_offsets_on_host(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    group_size = 4
    blocks, table, requests, positions, storage_page_size = _make_case(group_size, 8)
    query = torch.zeros((8, 12, 256), dtype=torch.bfloat16, device="cuda")
    k_cache = torch.zeros(
        int(table.max().item()) + 1,
        1,
        storage_page_size,
        256,
        dtype=torch.bfloat16,
        device="cuda",
    )
    output = torch.empty_like(query)
    route_offsets = make_prims_ts_q_token_kv_block_sparse_qo_indptr(
        torch.tensor((0, 5, 8), dtype=torch.int32),
        8,
        group_size=group_size,
    )
    qo_indptr = route_offsets.to("cuda")
    workspace = torch.empty(
        get_prims_ts_q_token_kv_block_sparse_workspace_size(
            query,
            k_cache,
            table,
            block_topk=blocks.shape[1],
            max_seq_len_kv=table.shape[1] * storage_page_size,
            qo_indptr=qo_indptr,
            group_size=group_size,
        ),
        dtype=torch.uint8,
        device="cuda",
    )

    def fake_get_compiled_decode(
        _compile_spec: object,
    ) -> tuple[object, object]:
        return lambda *_args: None, None

    _patch_decode(
        monkeypatch,
        "get_compiled_decode",
        fake_get_compiled_decode,
    )
    original_to = torch.Tensor.to
    original_cpu = torch.Tensor.cpu
    original_tolist = torch.Tensor.tolist

    def reject_qo_indptr_host_copy(
        tensor: torch.Tensor, *args: object, **kwargs: object
    ) -> torch.Tensor:
        if tensor is qo_indptr and (args == ("cpu",) or kwargs.get("device") == "cpu"):
            raise AssertionError(
                "prepared QToken-KvBlock-Sparse-Attention must not copy qo_indptr to the host"
            )
        return original_to(tensor, *args, **kwargs)

    def reject_qo_indptr_cpu(tensor: torch.Tensor) -> torch.Tensor:
        if tensor is qo_indptr:
            raise AssertionError(
                "prepared QToken-KvBlock-Sparse-Attention must not copy qo_indptr to the host"
            )
        return original_cpu(tensor)

    def reject_qo_indptr_tolist(tensor: torch.Tensor) -> list[object]:
        if tensor is qo_indptr:
            raise AssertionError(
                "prepared QToken-KvBlock-Sparse-Attention must not materialize qo_indptr values"
            )
        return original_tolist(tensor)

    monkeypatch.setattr(torch.Tensor, "to", reject_qo_indptr_host_copy)
    monkeypatch.setattr(torch.Tensor, "cpu", reject_qo_indptr_cpu)
    monkeypatch.setattr(torch.Tensor, "tolist", reject_qo_indptr_tolist)
    prepare_prims_ts_q_token_kv_block_sparse_attention(
        query,
        (k_cache, k_cache),
        blocks,
        table,
        requests,
        positions,
        workspace,
        out=output,
        max_seq_len_kv=table.shape[1] * storage_page_size,
        qo_indptr=qo_indptr,
        group_size=group_size,
    )


@_REQUIRES_PRIMS_TS_ATTENTION
@pytest.mark.parametrize("group_size", (1, 2, 4, 5))
def test_prepared_q_token_kv_block_sparse_plan_replays_without_counter_reset(
    group_size: int,
) -> None:
    blocks, table, requests, positions, storage_page_size = _make_case(
        group_size,
        512,
    )
    query_shape = _fixed_q_token_kv_block_sparse_shape(table.shape[0], group_size)
    torch.manual_seed(4117 + group_size)
    query = torch.randn(query_shape, dtype=torch.bfloat16, device="cuda")
    k_cache = torch.randn(
        int(table.max().item()) + 1,
        1,
        storage_page_size,
        256,
        dtype=torch.bfloat16,
        device="cuda",
    )
    v_cache = torch.randn_like(k_cache)
    output = torch.empty_like(query)
    layout = get_workspace_layout(
        blocks.shape[0],
        blocks.shape[1],
        table.shape[1],
        storage_page_size,
        group_size,
        max_seq_len_kv=table.shape[1] * storage_page_size,
        num_qo_heads=12,
        num_kv_heads=1,
        head_dim=256,
        q_dtype=query.dtype,
        kv_dtype=k_cache.dtype,
        out_dtype=output.dtype,
        device="cuda",
    )
    workspace = torch.full(
        (layout.total_bytes,),
        0x55,
        dtype=torch.uint8,
        device="cuda",
    )
    plan = prepare_prims_ts_q_token_kv_block_sparse_attention(
        query,
        (k_cache, v_cache),
        blocks,
        table,
        requests,
        positions,
        workspace,
        group_size=query.shape[2],
        out=output,
        max_seq_len_kv=table.shape[1] * storage_page_size,
    )

    def run() -> None:
        plan.run(
            query,
            blocks,
            table,
            requests,
            positions,
            kv_tensors=(k_cache, v_cache),
            out=output,
        )

    run()
    torch.cuda.synchronize()
    reference = output.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(output, reference, rtol=1e-2, atol=1e-2)
    if layout.uses_split_kv:
        assert not torch.count_nonzero(
            plan.attention_plan.workspace.split_kv_counter
        ).item()


@_REQUIRES_PRIMS_TS_ATTENTION
def test_prepared_q_token_kv_block_sparse_bf16_q1_tileq8_split8_matches_oracle_and_graph(
    monkeypatch,
) -> None:
    """Exercise the production low-grid Q1 policy and its PDL reducer."""

    batch_size = 16
    num_qo_heads = 6
    num_kv_heads = 1
    head_dim = 256
    block_topk = 512
    sparse_block_size = 4
    storage_page_size = 16
    context_length = block_topk * sparse_block_size + 3
    storage_pages_per_request = (
        context_length + storage_page_size - 1
    ) // storage_page_size

    device_index = torch.cuda.current_device()
    decode_launch.resolve_decode_launch_spec.cache_clear()
    spec = decode_launch.resolve_decode_launch_spec(
        device_index,
        batch_size,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        sparse_block_size,
        context_length,
        1,
        "bfloat16",
        "bfloat16",
        "bfloat16",
        "bfloat16",
        "HND",
        "causal",
        False,
        -1,
        storage_page_size,
        True,
        True,
    )
    assert not spec.config.use_variable_seqlens_q
    assert spec.config.tile_size_q == 8
    assert not spec.config.use_keeps_mma_ab
    assert spec.config.tile_size_kv == 128
    assert spec.config.splits_kv == spec.config.max_splits_kv == 8
    assert spec.config.use_separate_reduction_kernel
    assert spec.config.use_pdl

    standalone_spec = decode_launch.resolve_decode_launch_spec(
        device_index,
        batch_size,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        sparse_block_size,
        context_length,
        1,
        "bfloat16",
        "bfloat16",
        "bfloat16",
        "bfloat16",
        "HND",
        "causal",
        False,
        -1,
        storage_page_size,
        True,
        False,
    )
    assert standalone_spec.config.uses_q_token_kv_block_sparse_page_route
    assert not standalone_spec.config.use_pdl

    torch.manual_seed(8117)
    query = (
        torch.randn(
            batch_size,
            1,
            1,
            num_qo_heads,
            head_dim,
            dtype=torch.bfloat16,
            device="cuda",
        )
        * 0.25
    )
    num_storage_pages = batch_size * storage_pages_per_request
    k_cache = (
        torch.randn(
            num_storage_pages,
            num_kv_heads,
            storage_page_size,
            head_dim,
            dtype=torch.bfloat16,
            device="cuda",
        )
        * 0.25
    )
    v_cache = torch.randn_like(k_cache) * 0.25
    block_table = torch.arange(
        num_storage_pages,
        dtype=torch.int32,
        device="cuda",
    ).reshape(batch_size, storage_pages_per_request)
    block_indices = torch.arange(
        block_topk,
        dtype=torch.int32,
        device="cuda",
    ).repeat(batch_size, 1)
    token_to_request = torch.arange(
        batch_size,
        dtype=torch.int32,
        device="cuda",
    )
    query_positions = torch.full(
        (batch_size,),
        context_length - 1,
        dtype=torch.int64,
        device="cuda",
    )
    output = torch.empty_like(query)
    workspace = torch.empty(
        get_prims_ts_q_token_kv_block_sparse_workspace_size(
            query,
            k_cache,
            block_table,
            group_size=query.shape[2],
            block_topk=block_topk,
            max_seq_len_kv=block_table.shape[1] * storage_page_size,
            out_dtype=output.dtype,
        ),
        dtype=torch.uint8,
        device="cuda",
    )
    plan = prepare_prims_ts_q_token_kv_block_sparse_attention(
        query,
        (k_cache, v_cache),
        block_indices,
        block_table,
        token_to_request,
        query_positions,
        workspace,
        group_size=query.shape[2],
        out=output,
        max_seq_len_kv=block_table.shape[1] * storage_page_size,
    )

    plan.run(
        query,
        block_indices,
        block_table,
        token_to_request,
        query_positions,
        kv_tensors=(k_cache, v_cache),
        out=output,
    )
    torch.cuda.synchronize()

    def unexpected_metadata(*args, **kwargs):
        raise AssertionError("G1 must not launch a separate metadata kernel")

    monkeypatch.setattr(type(plan.metadata_plan), "run", unexpected_metadata)

    def reference_for_context(visible_tokens: int) -> torch.Tensor:
        reference = torch.empty_like(query, dtype=torch.float32)
        scale = head_dim**-0.5
        for request in range(batch_size):
            page_ids = block_table[request].long()
            k = k_cache[page_ids, 0].reshape(-1, head_dim)[:visible_tokens].float()
            v = v_cache[page_ids, 0].reshape(-1, head_dim)[:visible_tokens].float()
            q = query[request, 0, 0].float()
            reference[request, 0, 0] = torch.softmax(q @ k.T * scale, dim=-1) @ v
        return reference

    reference = reference_for_context(context_length)
    torch.testing.assert_close(output.float(), reference, rtol=1e-2, atol=1e-2)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        plan.run(
            query,
            block_indices,
            block_table,
            token_to_request,
            query_positions,
            kv_tensors=(k_cache, v_cache),
            out=output,
        )
    # Contract the runtime union from all five configured splits to two.
    # The three pruned CTAs must acquire metadata, tear down TMEM, release the
    # reducer, and retire without entering TaskManager. Then expand to five
    # again to prove the captured graph does not retain stale split state.
    short_context_length = 259
    query_positions.fill_(short_context_length - 1)
    output.fill_(torch.nan)
    graph.replay()
    torch.cuda.synchronize()
    short_reference = reference_for_context(short_context_length)
    torch.testing.assert_close(output.float(), short_reference, rtol=1e-2, atol=1e-2)
    assert not torch.count_nonzero(
        plan.attention_plan.workspace.split_kv_counter
    ).item()

    query_positions.fill_(context_length - 1)
    output.fill_(torch.nan)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(output.float(), reference, rtol=1e-2, atol=1e-2)


@_REQUIRES_PRIMS_TS_ATTENTION
@pytest.mark.parametrize("rows", (1, 2))
@pytest.mark.parametrize("num_kv_heads", (1, 2))
def test_prepared_q_token_kv_block_sparse_fp8_q1_small_cuda_graph(
    rows: int, num_kv_heads: int
) -> None:
    """Cover tiny fixed Q1 decode graph buckets."""

    block_topk = 512
    num_qo_heads = 12 * num_kv_heads
    head_dim = 256
    storage_page_size = 1600
    blocks, table, requests, positions, _ = _make_case(1, block_topk, storage_page_size)
    blocks = blocks[:rows].contiguous()
    requests = requests[:rows].contiguous()
    positions = positions[:rows].contiguous()
    table = table[:rows].contiguous()

    torch.manual_seed(4189 + rows)
    query = (
        torch.randn(
            _fixed_q_token_kv_block_sparse_shape(rows, 1, num_qo_heads, head_dim),
            dtype=torch.bfloat16,
            device="cuda",
        )
        .mul_(0.25)
        .to(torch.float8_e4m3fn)
    )
    k_cache = (
        torch.randn(
            int(table.max().item()) + 1,
            num_kv_heads,
            storage_page_size,
            head_dim,
            dtype=torch.bfloat16,
            device="cuda",
        )
        .mul_(0.25)
        .to(torch.float8_e4m3fn)
    )
    v_cache = (
        torch.randn_like(k_cache, dtype=torch.bfloat16)
        .mul_(0.25)
        .to(torch.float8_e4m3fn)
    )
    output = torch.empty(query.shape, dtype=torch.bfloat16, device="cuda")
    workspace = torch.empty(
        get_prims_ts_q_token_kv_block_sparse_workspace_size(
            query,
            k_cache,
            table,
            group_size=query.shape[2],
            block_topk=block_topk,
            max_seq_len_kv=table.shape[1] * storage_page_size,
            out_dtype=output.dtype,
        ),
        dtype=torch.uint8,
        device="cuda",
    )
    plan = prepare_prims_ts_q_token_kv_block_sparse_attention(
        query,
        (k_cache, v_cache),
        blocks,
        table,
        requests,
        positions,
        workspace,
        group_size=query.shape[2],
        out=output,
        max_seq_len_kv=table.shape[1] * storage_page_size,
    )

    def run() -> None:
        plan.run(
            query,
            blocks,
            table,
            requests,
            positions,
            kv_tensors=(k_cache, v_cache),
            out=output,
        )

    run()
    torch.cuda.synchronize()
    reference = output.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    assert torch.isfinite(output).all()
    torch.testing.assert_close(output, reference, rtol=1e-2, atol=1e-2)

    # Move through S16's full, partial and short active prefixes without
    # recapture. A separately computed FP32 result guards against stale
    # partials, counters, and tail locators when the captured fanout is fixed.
    for visible in (2051, 259, 2048):
        positions.fill_(visible - 1)
        blocks.copy_(torch.arange(block_topk, device="cuda", dtype=torch.int32))
        output.fill_(torch.nan)
        graph.replay()
        expected = torch.empty_like(output, dtype=torch.float32)
        for row in range(rows):
            pages = table[row].long()
            for head in range(num_kv_heads):
                head_slice = slice(head * 12, (head + 1) * 12)
                k = k_cache[pages, head].reshape(-1, head_dim)[:visible].float()
                v = v_cache[pages, head].reshape(-1, head_dim)[:visible].float()
                q = query[row, 0, 0, head_slice].float()
                expected[row, 0, 0, head_slice] = (
                    torch.softmax(q @ k.T * head_dim**-0.5, dim=-1) @ v
                )
        torch.testing.assert_close(output.float(), expected, rtol=0.02, atol=0.02)


@_REQUIRES_PRIMS_TS_ATTENTION
@pytest.mark.parametrize("group_size", (4, 5))
def test_prepared_q_token_kv_block_sparse_fp8_grouped_tp4_bs256_cuda_graph(
    group_size: int,
) -> None:
    """Match TP4 vLLM MTP3/MTP4 graph geometries with a prepared QToken-KvBlock-Sparse-Attention plan."""

    batch_size = 256
    block_topk = 512
    num_qo_heads = 6
    head_dim = 256
    storage_page_size = 1600
    max_storage_pages = 88
    context_length = 8192
    rows = batch_size * group_size
    max_seq_len = group_size * (block_topk + 1) * 4

    torch.manual_seed(9425)
    query = (
        torch.randn(
            batch_size,
            1,
            group_size,
            num_qo_heads,
            head_dim,
            dtype=torch.bfloat16,
            device="cuda",
        )
        .mul_(0.25)
        .to(torch.float8_e4m3fn)
    )
    raw_query = _as_lower_level_decode_view(query)
    k_cache = (
        torch.randn(
            max_storage_pages,
            1,
            storage_page_size,
            head_dim,
            dtype=torch.bfloat16,
            device="cuda",
        )
        .mul_(0.25)
        .to(torch.float8_e4m3fn)
    )
    v_cache = (
        torch.randn_like(k_cache, dtype=torch.bfloat16)
        .mul_(0.25)
        .to(torch.float8_e4m3fn)
    )
    block_table = torch.arange(
        max_storage_pages, dtype=torch.int32, device="cuda"
    ).repeat(batch_size, 1)
    token_to_request = torch.arange(
        batch_size, dtype=torch.int32, device="cuda"
    ).repeat_interleave(group_size)
    query_positions = (
        torch.arange(
            context_length - group_size,
            context_length,
            dtype=torch.int64,
            device="cuda",
        )
        .repeat(batch_size)
        .contiguous()
    )
    base_blocks = torch.arange(block_topk, dtype=torch.int32, device="cuda")
    block_indices = torch.stack(
        [torch.roll(base_blocks, row % 7) for row in range(rows)]
    ).contiguous()

    raw_metadata_shapes = get_prims_ts_q_token_kv_block_sparse_metadata_output_shapes(
        rows, block_topk, group_size
    )
    raw_page_indices, raw_page_memberships, raw_seq_lens = tuple(
        torch.empty(shape, dtype=torch.int32, device="cuda")
        for shape in raw_metadata_shapes
    )
    build_prims_ts_q_token_kv_block_sparse_metadata(
        block_indices,
        block_table,
        token_to_request,
        query_positions,
        group_size=group_size,
        storage_page_size=storage_page_size,
        max_seq_len_kv=max_storage_pages * storage_page_size,
        out=(raw_page_indices, raw_page_memberships, raw_seq_lens),
    )
    raw_output = torch.empty(raw_query.shape, dtype=torch.bfloat16, device="cuda")
    _run_private_q_token_kv_block_sparse_decode(
        raw_query,
        k_cache,
        v_cache,
        raw_page_indices,
        raw_page_memberships,
        raw_seq_lens,
        max_seq_len,
        group_size,
        raw_output,
    )

    combined_bytes = get_prims_ts_q_token_kv_block_sparse_workspace_size(
        query,
        k_cache,
        block_table,
        group_size=query.shape[2],
        block_topk=block_topk,
        max_seq_len_kv=max_storage_pages * storage_page_size,
        out_dtype=torch.bfloat16,
    )
    combined_workspace = torch.empty(combined_bytes, dtype=torch.uint8, device="cuda")
    prepared_output = torch.empty(query.shape, dtype=torch.bfloat16, device="cuda")
    plan = prepare_prims_ts_q_token_kv_block_sparse_attention(
        query,
        (k_cache, v_cache),
        block_indices,
        block_table,
        token_to_request,
        query_positions,
        combined_workspace,
        group_size=query.shape[2],
        out=prepared_output,
        max_seq_len_kv=max_storage_pages * storage_page_size,
    )
    assert plan.metadata_plan.enable_pdl is True

    def run() -> None:
        plan.run(
            query,
            block_indices,
            block_table,
            token_to_request,
            query_positions,
            kv_tensors=(k_cache, v_cache),
            out=prepared_output,
        )

    run()
    torch.cuda.synchronize()
    torch.testing.assert_close(
        _as_lower_level_decode_view(prepared_output),
        raw_output,
        rtol=1e-2,
        atol=1e-2,
    )

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(
        _as_lower_level_decode_view(prepared_output),
        raw_output,
        rtol=1e-2,
        atol=1e-2,
    )

    # vLLM captures a fixed 1,024-token graph bucket even when only a short
    # live prefix belongs to requests. Exercise the same static graph with
    # almost every grouped route marked inert; metadata must publish the invalid-row
    # sentinel without letting attention dereference it.
    active_groups = 3
    token_to_request[active_groups * group_size :].zero_()
    query_positions[active_groups * group_size :].fill_(-1)
    raw_output.fill_(torch.nan)
    prepared_output.fill_(torch.nan)
    build_prims_ts_q_token_kv_block_sparse_metadata(
        block_indices,
        block_table,
        token_to_request,
        query_positions,
        group_size=group_size,
        storage_page_size=storage_page_size,
        max_seq_len_kv=max_storage_pages * storage_page_size,
        out=(raw_page_indices, raw_page_memberships, raw_seq_lens),
    )
    _run_private_q_token_kv_block_sparse_decode(
        raw_query,
        k_cache,
        v_cache,
        raw_page_indices,
        raw_page_memberships,
        raw_seq_lens,
        max_seq_len,
        group_size,
        raw_output,
    )
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(
        plan.metadata_plan.seq_lens[active_groups:],
        torch.ones_like(plan.metadata_plan.seq_lens[active_groups:]),
    )
    assert torch.isfinite(prepared_output).all()
    torch.testing.assert_close(
        _as_lower_level_decode_view(prepared_output),
        raw_output,
        rtol=1e-2,
        atol=1e-2,
    )


@_REQUIRES_PRIMS_TS_ATTENTION
def test_q_token_kv_block_sparse_attention_unified_workspace_matches_two_step_cuda_graph() -> (
    None
):
    group_size = 4
    block_topk = 512
    blocks, table, requests, positions, storage_page_size = _make_case(
        group_size,
        block_topk,
    )
    num_routes = table.shape[0]
    num_qo_heads = 12
    head_dim = 256
    torch.manual_seed(9231)
    query = torch.randn(
        _fixed_q_token_kv_block_sparse_shape(
            num_routes, group_size, num_qo_heads, head_dim
        ),
        dtype=torch.bfloat16,
        device="cuda",
    )
    raw_query = _as_lower_level_decode_view(query)
    num_physical_pages = int(table.max().item()) + 1
    k_cache = torch.randn(
        num_physical_pages,
        1,
        storage_page_size,
        head_dim,
        dtype=torch.bfloat16,
        device="cuda",
    )
    v_cache = torch.randn_like(k_cache)

    unified_bytes = get_prims_ts_q_token_kv_block_sparse_workspace_size(
        query,
        k_cache,
        table,
        group_size=query.shape[2],
        block_topk=block_topk,
        max_seq_len_kv=table.shape[1] * storage_page_size,
        out_dtype=torch.bfloat16,
    )
    unified_workspace = torch.full(
        (unified_bytes,),
        0x55,
        dtype=torch.uint8,
        device="cuda",
    )
    unified_layout = get_workspace_layout(
        blocks.shape[0],
        block_topk,
        table.shape[1],
        storage_page_size,
        group_size,
        max_seq_len_kv=table.shape[1] * storage_page_size,
        num_qo_heads=num_qo_heads,
        num_kv_heads=1,
        head_dim=head_dim,
        q_dtype=query.dtype,
        kv_dtype=k_cache.dtype,
        out_dtype=torch.bfloat16,
        device="cuda",
    )
    unified_views = unified_layout.bind(unified_workspace)
    unified_output = torch.empty_like(query)
    prims_ts_q_token_kv_block_sparse_attention(
        query,
        (k_cache, v_cache),
        blocks,
        table,
        requests,
        positions,
        unified_workspace,
        group_size=query.shape[2],
        out=unified_output,
        max_seq_len_kv=table.shape[1] * storage_page_size,
    )

    metadata_shapes = get_prims_ts_q_token_kv_block_sparse_metadata_output_shapes(
        blocks.shape[0],
        block_topk,
        group_size,
    )
    raw_metadata = tuple(
        torch.empty(shape, dtype=torch.int32, device="cuda")
        for shape in metadata_shapes
    )
    build_prims_ts_q_token_kv_block_sparse_metadata(
        blocks,
        table,
        requests,
        positions,
        group_size=group_size,
        storage_page_size=storage_page_size,
        max_seq_len_kv=table.shape[1] * storage_page_size,
        out=raw_metadata,
    )
    max_seq_len = group_size * (block_topk + 1) * 4
    raw_output = torch.empty_like(raw_query)
    _run_private_q_token_kv_block_sparse_decode(
        raw_query,
        k_cache,
        v_cache,
        raw_metadata[0],
        raw_metadata[1],
        raw_metadata[2],
        max_seq_len,
        group_size,
        raw_output,
    )
    torch.cuda.synchronize()
    _assert_metadata_matches(
        (
            unified_views.q_token_kv_block_sparse_page_indices,
            unified_views.q_token_kv_block_sparse_page_memberships,
            unified_views.seq_lens,
        ),
        (
            raw_metadata[0][
                :, : unified_views.q_token_kv_block_sparse_page_indices.shape[1]
            ],
            raw_metadata[1][
                :, : unified_views.q_token_kv_block_sparse_page_memberships.shape[1]
            ],
            raw_metadata[2],
        ),
        query_major_memberships=unified_layout.query_major_memberships,
    )
    torch.testing.assert_close(
        _as_lower_level_decode_view(unified_output),
        raw_output,
        rtol=1e-2,
        atol=1e-2,
    )

    graph_output = torch.empty_like(query)
    graph_wrapper = QTokenKvBlockSparsePagedTSWrapper()
    graph_wrapper.plan(
        num_routes,
        num_qo_heads,
        1,
        head_dim,
        4,
        storage_page_size,
        block_topk,
        table.shape[1] * storage_page_size,
        group_size=group_size,
        device=query.device,
        workspace_buffer=unified_workspace,
        q_dtype=query.dtype,
        kv_dtype=k_cache.dtype,
        out_dtype=graph_output.dtype,
    )
    # Preparing always validates, so validate=False works on the first run.
    graph_wrapper.run(
        query,
        (k_cache, v_cache),
        table,
        blocks,
        requests,
        positions,
        out=graph_output,
        validate=False,
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_wrapper.run(
            query,
            (k_cache, v_cache),
            table,
            blocks,
            requests,
            positions,
            out=graph_output,
            validate=False,
        )
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(
        _as_lower_level_decode_view(graph_output),
        raw_output,
        rtol=1e-2,
        atol=1e-2,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("group_size", (1, 2, 4, 5))
@pytest.mark.parametrize("block_topk", (8, 512))
@pytest.mark.parametrize("storage_page_size", (4, 16, 256))
def test_q_token_kv_block_sparse_metadata_matches_reference(
    group_size: int,
    block_topk: int,
    storage_page_size: int,
) -> None:
    blocks, table, requests, positions, _ = _make_case(
        group_size, block_topk, storage_page_size
    )
    output_shapes = get_prims_ts_q_token_kv_block_sparse_metadata_output_shapes(
        blocks.shape[0], block_topk, group_size
    )
    outputs = tuple(
        torch.full(shape, -7, dtype=torch.int32, device="cuda")
        for shape in output_shapes
    )
    actual = build_prims_ts_q_token_kv_block_sparse_metadata(
        blocks,
        table,
        requests,
        positions,
        group_size=group_size,
        storage_page_size=storage_page_size,
        max_seq_len_kv=table.shape[1] * storage_page_size,
        out=outputs,
    )
    expected = _reference(
        blocks, table, requests, positions, storage_page_size, group_size
    )
    _assert_metadata_matches(actual, expected)


@_REQUIRES_PRIMS_TS_ATTENTION
@pytest.mark.parametrize(("group_size", "num_qo_heads"), ((8, 12),))
@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float8_e4m3fn))
def test_grouped_q_token_kv_block_sparse_physical_sparse_pages_match_torch_reference(
    group_size: int, num_qo_heads: int, dtype: torch.dtype
) -> None:
    """Check both score-row halves, all membership bits, and causal tails."""

    block_topk = 64
    head_dim = 256
    positions = torch.arange(1023, 1023 + group_size, dtype=torch.int64, device="cuda")
    requests = torch.zeros(group_size, dtype=torch.int32, device="cuda")
    blocks = torch.arange(block_topk, dtype=torch.int32, device="cuda").repeat(
        group_size, 1
    )
    # Each query owns a distinct selected page, including q7's 0x80 membership.
    blocks[:, -1] = torch.arange(64, 64 + group_size, dtype=torch.int32, device="cuda")
    table = torch.arange(384, dtype=torch.int32, device="cuda").unsqueeze(0)
    torch.manual_seed(9527)
    query = torch.randn(
        1,
        1,
        group_size,
        num_qo_heads,
        head_dim,
        dtype=torch.bfloat16,
        device="cuda",
    ).to(dtype)
    k_cache = torch.randn(384, 1, 4, head_dim, dtype=torch.bfloat16, device="cuda").to(
        dtype
    )
    v_cache = torch.randn(384, 1, 4, head_dim, dtype=torch.bfloat16, device="cuda").to(
        dtype
    )
    output = torch.empty_like(query, dtype=torch.bfloat16)
    # Poison metadata padding so the consumer cannot accidentally interpret
    # unspecified bytes beyond the live membership prefix as valid pages.
    workspace = torch.full(
        (
            get_prims_ts_q_token_kv_block_sparse_workspace_size(
                query,
                k_cache,
                table,
                group_size=query.shape[2],
                block_topk=block_topk,
                max_seq_len_kv=table.shape[1] * k_cache.shape[2],
                out_dtype=output.dtype,
            ),
        ),
        0xFF,
        dtype=torch.uint8,
        device="cuda",
    )
    prims_ts_q_token_kv_block_sparse_attention(
        query,
        (k_cache, v_cache),
        blocks,
        table,
        requests,
        positions,
        workspace,
        group_size=query.shape[2],
        out=output,
        max_seq_len_kv=table.shape[1] * k_cache.shape[2],
    )
    reference = torch.empty_like(output, dtype=torch.float32)
    for query_idx, position in enumerate(positions.tolist()):
        visible_tokens = position + 1
        full_pages = min(visible_tokens // 4, block_topk)
        pages = blocks[query_idx, :full_pages].tolist()
        token_chunks = [k_cache[page, 0].float() for page in pages]
        value_chunks = [v_cache[page, 0].float() for page in pages]
        tail_tokens = visible_tokens % 4
        if tail_tokens:
            tail_page = visible_tokens // 4
            token_chunks.append(k_cache[tail_page, 0, :tail_tokens].float())
            value_chunks.append(v_cache[tail_page, 0, :tail_tokens].float())
        keys = torch.cat(token_chunks).unsqueeze(1).expand(-1, num_qo_heads, -1)
        values = torch.cat(value_chunks).unsqueeze(1).expand(-1, num_qo_heads, -1)
        scores = (
            torch.einsum("hd,thd->ht", query[0, 0, query_idx].float(), keys)
            / head_dim**0.5
        )
        probability = torch.softmax(scores, dim=-1)
        reference[0, 0, query_idx] = torch.einsum("ht,thd->hd", probability, values)

    tolerance = 5e-2 if dtype == torch.float8_e4m3fn else 2e-2
    torch.testing.assert_close(
        output.float(), reference, rtol=tolerance, atol=tolerance
    )


def _interleave_v_scale_factors(scales: torch.Tensor) -> torch.Tensor:
    """Reorder ``[pages, Hkv, page_size, D/16]`` V scales into TRT-LLM's
    four-token interleaved order."""

    pages, heads, page_size, groups = scales.shape
    return (
        scales.reshape(pages, heads, page_size // 4, 4, 4, groups // 4)
        .permute(0, 1, 2, 4, 5, 3)
        .reshape(scales.shape)
        .contiguous()
    )


def dequantize_nvfp4_reference(
    payload: torch.Tensor, scales: torch.Tensor
) -> torch.Tensor:
    """Decode E2M1 bytes (even element in the low nibble) with per-16 E4M3 scales."""

    lut = torch.tensor(
        (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
        + (-0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0),
        device=payload.device,
    )
    nibbles = torch.stack((payload & 0x0F, payload >> 4), dim=-1).flatten(-2)
    return lut[nibbles.long()] * scales.float().repeat_interleave(16, dim=-1)


@_REQUIRES_PRIMS_TS_ATTENTION
@pytest.mark.parametrize(
    ("query_dtype", "interleaved_scales", "launch", "cache_layout", "geometry"),
    (
        (torch.bfloat16, True, "split", "flat", (4, 5)),
        (torch.float8_e4m3fn, True, "split", "flat", (4, 5)),
        (torch.float8_e4m3fn, False, "split", "flat", (4, 5)),
        (torch.float8_e4m3fn, True, "full-wave", "flat", (4, 5)),
        (torch.float8_e4m3fn, True, "full-wave", "page4", (4, 5)),
        (torch.float8_e4m3fn, True, "full-wave", "block64", (4, 5)),
        (torch.float8_e4m3fn, True, "split", "block8", (4, 5)),
        (torch.float8_e4m3fn, True, "full-wave", "kv-pair", (4, 5)),
        (torch.float8_e4m3fn, True, "split", "flat", (16, 4)),
        (torch.float8_e4m3fn, True, "split", "flat", (16, 5)),
        (torch.float8_e4m3fn, True, "full-wave", "flat", (16, 8)),
        (torch.bfloat16, True, "split", "flat", (16, 4)),
        (torch.bfloat16, True, "split", "flat", (16, 5)),
        (torch.bfloat16, True, "full-wave", "flat", (16, 8)),
        (torch.float8_e4m3fn, False, "split", "flat", (16, 4)),
        (torch.float8_e4m3fn, False, "full-wave", "flat", (16, 8)),
        (torch.bfloat16, False, "split", "flat", (16, 4)),
        (torch.bfloat16, False, "split", "nhd-view", (16, 5)),
        (torch.float8_e4m3fn, True, "split", "nhd-view", (16, 5)),
        (torch.float8_e4m3fn, True, "full-wave", "block8-heads2", (4, 5)),
        (torch.bfloat16, True, "split", "block8-heads2", (16, 4)),
        (torch.float8_e4m3fn, True, "packed", "flat", (4, 1)),
        (torch.float8_e4m3fn, True, "packed", "flat", (4, 4)),
        (torch.float8_e4m3fn, True, "packed", "flat", (8, 4)),
        (torch.float8_e4m3fn, False, "packed", "flat", (4, 4)),
        (torch.float8_e4m3fn, True, "packed", "flat", (4, 5)),
        (torch.bfloat16, True, "packed", "flat", (4, 4)),
    ),
    ids=(
        "bf16-rows",
        "fp8-rows",
        "fp8-scale-tensors",
        "fp8-rows-full-wave",
        "fp8-rows-full-wave-page4",
        "fp8-rows-full-wave-block64",
        "fp8-rows-block8",
        "fp8-rows-full-wave-kv-pair",
        "fp8-rows-gqa16-g4",
        "fp8-rows-gqa16-g5",
        "fp8-rows-gqa16-g8-full-wave",
        "bf16-rows-gqa16-g4",
        "bf16-rows-gqa16-g5",
        "bf16-rows-gqa16-g8-full-wave",
        "fp8-scale-tensors-gqa16-g4",
        "fp8-scale-tensors-gqa16-g8-full-wave",
        "bf16-scale-tensors-gqa16-g4",
        "bf16-scale-tensors-nhd-gqa16-g5",
        "fp8-rows-nhd-gqa16-g5",
        "fp8-rows-full-wave-block8-heads2",
        "bf16-rows-block8-heads2-gqa16-g4",
        "fp8-rows-packed-g1",
        "fp8-rows-packed-g4",
        "fp8-rows-packed-gqa8-g4",
        "fp8-scale-tensors-packed-g4",
        "fp8-rows-packed-g5",
        "bf16-rows-packed-g4",
    ),
)
def test_grouped_q_token_kv_block_sparse_nvfp4_kv_matches_dequantized_reference(
    query_dtype: torch.dtype,
    interleaved_scales: bool,
    launch: str,
    cache_layout: str,
    geometry: tuple[int, int],
) -> None:
    """Attend packed NVFP4 K/V and compare with the dequantized cache.

    BF16 Q runs the exact BF16 transform; FP8 Q rounds the transformed
    operands to E4M3. Rows either interleave each token's scales after its
    payload or pass separate scale tensors (V scales in TRT-LLM's 4-token
    interleaved order). At four Q heads per KV head, G5 launches run the
    Keeps recipe fed by the NVFP4 transform task (FP8 tiles for FP8 Q, BF16
    tiles for BF16 Q), split along KV (``split``: two requests) or at one
    wave (``full-wave``) of (request, KV head) tiles.

    The Keeps raw ring loads four flat page-fragment rows per TMA gather4.
    Other caches take one tiled copy per fragment: without flat rows
    (``page4``: no storage subpages; ``kv-pair``: K/V views of one
    ``[pages, 2, ...]`` tensor; ``nhd-view``: two KV heads stored token-major
    and passed, like their scale tensors, as transposed HND views), with
    fewer than four fragments per KV tile (``block64``), or with fragments
    wider than one gather4 box (``block8``: 8 x 144 bytes; ``block8-heads2``
    also checks the second KV head's coordinates). Separate scale tensors
    stage 128-byte SW128 payload rows and a separate scale stage; compact
    scale tensors gather four fragments' scale rows per TMA gather4, and the
    transposed ``nhd-view`` scales keep one copy per fragment.

    ``packed`` passes the same queries as packed ``[total_q, Hq, D]`` rows
    with ``qo_indptr``: FP8 Q up to G4 with at most 16 Q rows per KV head runs
    the TMEM-transformed Swaps recipe; FP8 G4 with 32 rows (eight Q heads per
    KV head), FP8 G5 and BF16 Q run the Keeps transform.

    ``geometry`` is (Q heads per KV head, G). Sixteen Q heads per KV head
    give 64-128 Q rows per group, more than any Swaps Q tile holds, so G4
    runs Keeps Q64 and G5/G8 run Keeps Q128 with the NVFP4 transform, which
    writes E4M3 tiles for FP8 Q and exact BF16 tiles for BF16 Q.
    """

    from flashinfer.attention.prims_ts.variants.decode.kernel.config import (
        get_max_active_clusters_for_cluster_size,
    )

    head_dim = 256
    heads_q_per_kv, group_size = geometry
    num_kv_heads = 2 if cache_layout in ("nhd-view", "block8-heads2") else 1
    num_qo_heads = heads_q_per_kv * num_kv_heads
    block_size, block_topk, page_size = {
        "flat": (4, 64, 16),
        "kv-pair": (4, 64, 16),
        "nhd-view": (4, 64, 16),
        "page4": (4, 64, 4),
        "block64": (64, 8, 128),
        "block8": (8, 32, 16),
        "block8-heads2": (8, 32, 16),
    }[cache_layout]
    num_pages = 1536 // page_size
    num_requests = {
        "split": 2,
        "packed": 2,
        "full-wave": get_max_active_clusters_for_cluster_size(1),
    }[launch]
    generator = torch.Generator(device="cuda").manual_seed(2027)
    positions = torch.arange(
        1023, 1023 + group_size, dtype=torch.int64, device="cuda"
    ).repeat(num_requests)
    requests = torch.arange(
        num_requests, dtype=torch.int32, device="cuda"
    ).repeat_interleave(group_size)
    # Each query token owns a distinct final block, as in the reference test.
    blocks = torch.arange(block_topk, dtype=torch.int32, device="cuda").repeat(
        num_requests * group_size, 1
    )
    blocks[:, -1] = (
        torch.arange(
            block_topk, block_topk + group_size, dtype=torch.int32, device="cuda"
        )
    ).repeat(num_requests)
    # Requests share one shuffled page order and therefore one cache.
    table = (
        torch.randperm(num_pages, generator=generator, device="cuda")
        .to(torch.int32)
        .repeat(num_requests, 1)
    )
    shape = (num_pages, num_kv_heads, page_size)
    payload = [
        torch.randint(
            0, 256, (*shape, head_dim // 2), generator=generator, device="cuda"
        ).to(torch.uint8)
        for _ in range(2)
    ]
    scales = [
        (torch.rand((*shape, head_dim // 16), generator=generator, device="cuda") / 2)
        .add(0.05)
        .to(torch.float8_e4m3fn)
        for _ in range(2)
    ]
    if interleaved_scales:
        caches = tuple(
            torch.cat((data, scale.view(torch.uint8)), dim=-1).contiguous()
            for data, scale in zip(payload, scales, strict=True)
        )
        if cache_layout == "kv-pair":
            pair = torch.stack(caches, dim=1)
            caches = (pair[:, 0], pair[:, 1])
        if cache_layout == "nhd-view":
            caches = tuple(
                cache.transpose(1, 2).contiguous().transpose(1, 2) for cache in caches
            )
        kv_scale_factors = None
    else:
        caches = tuple(payload)
        kv_scale_factors = (scales[0], _interleave_v_scale_factors(scales[1]))
        if cache_layout == "nhd-view":
            caches, kv_scale_factors = (
                tuple(
                    tensor.transpose(1, 2).contiguous().transpose(1, 2)
                    for tensor in tensors
                )
                for tensors in (caches, kv_scale_factors)
            )
    query = torch.randn(
        (num_requests, 1, group_size, num_qo_heads, head_dim),
        generator=generator,
        device="cuda",
    ).to(torch.bfloat16)
    query = query.to(query_dtype)
    run_query, qo_indptr = query, None
    if launch == "packed":
        run_query = query.reshape(num_requests * group_size, num_qo_heads, head_dim)
        qo_indptr = torch.arange(
            0,
            num_requests * group_size + 1,
            group_size,
            dtype=torch.int32,
            device="cuda",
        )
    output = torch.empty(run_query.shape, dtype=torch.bfloat16, device="cuda")
    max_seq_len_kv = num_pages * page_size
    workspace = torch.zeros(
        get_q_token_kv_block_sparse_workspace_size(
            run_query,
            caches[0],
            table,
            block_topk=block_topk,
            max_seq_len_kv=max_seq_len_kv,
            out_dtype=output.dtype,
            qo_indptr=qo_indptr,
            group_size=group_size,
            kv_block_size=block_size,
        ),
        dtype=torch.uint8,
        device="cuda",
    )
    q_token_kv_block_sparse_attention_with_paged_kv_cache(
        run_query,
        caches,
        table,
        blocks,
        requests,
        positions,
        workspace,
        max_seq_len_kv=max_seq_len_kv,
        group_size=group_size,
        kv_block_size=block_size,
        out=output,
        qo_indptr=qo_indptr,
        kv_scale_factors=kv_scale_factors,
    )
    output = output.view(query.shape)

    keys, values = (
        dequantize_nvfp4_reference(data, scale)
        for data, scale in zip(payload, scales, strict=True)
    )
    tolerance = 5e-2 if query_dtype == torch.float8_e4m3fn else 2e-2
    for request in (0, num_requests - 1):
        for group_idx in range(group_size):
            token = request * group_size + group_idx
            visible = int(positions[token]) + 1
            selected = blocks[token, : min(visible // block_size, block_topk)].long()
            token_ids = (
                selected[:, None] * block_size + torch.arange(block_size, device="cuda")
            ).flatten()
            if visible % block_size:
                token_ids = torch.cat(
                    (
                        token_ids,
                        torch.arange(
                            visible - visible % block_size, visible, device="cuda"
                        ),
                    )
                )
            pages = table[request, token_ids // page_size].long()
            slots = token_ids % page_size
            for kv_head in range(num_kv_heads):
                heads = slice(kv_head * heads_q_per_kv, (kv_head + 1) * heads_q_per_kv)
                scores = (
                    query[request, 0, group_idx, heads].float()
                    @ keys[pages, kv_head, slots].T
                ) / head_dim**0.5
                reference = (
                    torch.softmax(scores, dim=-1) @ values[pages, kv_head, slots]
                )
                torch.testing.assert_close(
                    output[request, 0, group_idx, heads].float(),
                    reference,
                    rtol=tolerance,
                    atol=tolerance,
                )


@_REQUIRES_PRIMS_TS_ATTENTION
@pytest.mark.parametrize("split_kv", (True, False))
@pytest.mark.parametrize(
    ("kv_dtype", "head_dim"),
    ((torch.bfloat16, 128), (torch.bfloat16, 256), (torch.uint8, 256)),
    ids=("bf16-d128", "bf16-d256", "nvfp4-d256"),
)
@pytest.mark.parametrize(
    (
        "num_qo_heads",
        "num_kv_heads",
        "group_size",
        "block_size",
        "page_size",
        "share_pattern",
    ),
    (
        (4, 1, 16, 4, 64, True),
        (4, 1, 32, 4, 64, True),
        (16, 2, 16, 4, 64, True),
        (2, 1, 32, 4, 64, True),
        # One Q head per KV head: rows 16-63 of the Keeps Q64 tile are padding,
        # read through the preloaded (4-token) and on-demand (8-token) paths.
        (1, 1, 16, 4, 64, True),
        (1, 1, 16, 8, 8, True),
        # 32-token blocks on 4-token pages: 4-token fragments, one membership
        # byte each, which G16/G32 support.
        (4, 1, 16, 32, 4, True),
        # Per-KV-head patterns: each head's planes stay inside its own row
        # (Keeps Q64 and Q128 tiles).
        (8, 2, 16, 4, 64, False),
        (16, 2, 16, 4, 64, False),
    ),
)
def test_wide_group_packed_attention_matches_reference(
    num_qo_heads: int,
    num_kv_heads: int,
    group_size: int,
    block_size: int,
    page_size: int,
    share_pattern: bool,
    kv_dtype: torch.dtype,
    head_dim: int,
    split_kv: bool,
) -> None:
    """G16/G32 routes (two/four page-major membership planes) match FP32.

    Every query of each route, including a short tail route, is compared.
    Each query takes half of its blocks from a pool shared by the route and
    half privately, so the memberships differ per query and per plane.
    """

    block_topk = 64 if block_size == 4 else 16
    generator = torch.Generator(device="cuda").manual_seed(
        group_size * 131 + num_qo_heads
    )
    prefix, num_queries = 1100, 3 * group_size + 5
    seq_len = prefix + num_queries
    num_pages = (seq_len + page_size - 1) // page_size
    table = (
        torch.randperm(num_pages, generator=generator, device="cuda")
        .to(torch.int32)
        .view(1, num_pages)
    )
    shape = (num_pages, num_kv_heads, page_size)
    if kv_dtype == torch.bfloat16:
        caches = tuple(
            torch.randn((*shape, head_dim), generator=generator, device="cuda").to(
                torch.bfloat16
            )
            for _ in range(2)
        )
        kv_scale_factors = None
        keys, values = (cache.float() for cache in caches)
    else:
        caches = tuple(
            torch.randint(
                0, 256, (*shape, head_dim // 2), generator=generator, device="cuda"
            ).to(torch.uint8)
            for _ in range(2)
        )
        scales = [
            (
                torch.rand((*shape, head_dim // 16), generator=generator, device="cuda")
                / 2
            )
            .add(0.05)
            .to(torch.float8_e4m3fn)
            for _ in range(2)
        ]
        kv_scale_factors = (scales[0], _interleave_v_scale_factors(scales[1]))
        keys, values = (
            dequantize_nvfp4_reference(data, scale)
            for data, scale in zip(caches, scales, strict=True)
        )
    positions = torch.arange(prefix, seq_len, dtype=torch.int32, device="cuda")
    # One selection per query and KV head; a shared pattern keeps head 0's.
    blocks = torch.full(
        (num_queries, num_kv_heads, block_topk), -1, dtype=torch.int32, device="cuda"
    )
    for kv_head in range(num_kv_heads):
        pool = torch.randperm(prefix // block_size, generator=generator, device="cuda")[
            : 2 * block_topk
        ]
        for token in range(num_queries):
            bound = (int(positions[token]) + 1) // block_size
            shared = pool[
                torch.randperm(pool.numel(), generator=generator, device="cuda")[
                    : block_topk // 2
                ]
            ]
            private = torch.randperm(bound, generator=generator, device="cuda")
            private = private[~torch.isin(private, shared)][
                : block_topk - shared.numel()
            ]
            selected = torch.cat((shared, private))
            blocks[token, kv_head, : selected.numel()] = selected.to(torch.int32)
    if share_pattern:
        blocks = blocks[:, :1].expand(-1, num_kv_heads, -1)
    run_blocks = blocks[:, 0].contiguous() if share_pattern else blocks.contiguous()
    query = torch.randn(
        (num_queries, num_qo_heads, head_dim), generator=generator, device="cuda"
    ).to(torch.bfloat16)
    requests = torch.zeros(num_queries, dtype=torch.int32, device="cuda")
    qo_indptr = make_prims_ts_q_token_kv_block_sparse_qo_indptr(
        torch.tensor([0, num_queries], dtype=torch.int32),
        num_queries,
        group_size=group_size,
        device="cuda",
    )
    workspace = torch.zeros(
        get_q_token_kv_block_sparse_workspace_size(
            query,
            caches[0],
            table,
            block_topk=block_topk,
            max_seq_len_kv=seq_len,
            out_dtype=torch.bfloat16,
            qo_indptr=qo_indptr,
            group_size=group_size,
            kv_block_size=block_size,
            split_kv=split_kv,
            share_pattern_across_kv_heads=share_pattern,
        ),
        dtype=torch.uint8,
        device="cuda",
    )
    wrapper = QTokenKvBlockSparsePagedTSWrapper()
    wrapper.plan(
        qo_indptr.numel() - 1,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        block_size,
        page_size,
        block_topk,
        seq_len,
        device="cuda",
        workspace_buffer=workspace,
        group_size=group_size,
        packed_query=True,
        split_kv=split_kv,
        share_pattern_across_kv_heads=share_pattern,
        q_dtype=torch.bfloat16,
        kv_dtype=kv_dtype,
        out_dtype=torch.bfloat16,
    )
    output = torch.empty_like(query)
    wrapper.run(
        query,
        caches,
        table,
        run_blocks,
        requests,
        positions,
        qo_indptr=qo_indptr,
        out=output,
        kv_scale_factors=kv_scale_factors,
    )

    keys, values = (
        tensor[table[0].long()]
        .permute(0, 2, 1, 3)
        .reshape(num_pages * page_size, num_kv_heads, head_dim)
        for tensor in (keys, values)
    )
    heads_q_per_kv = num_qo_heads // num_kv_heads
    for token in range(num_queries):
        visible = int(positions[token]) + 1
        tail = torch.arange(visible - visible % block_size, visible, device="cuda")
        for kv_head in range(num_kv_heads):
            selected = blocks[token, kv_head]
            live = selected[selected >= 0].long()
            token_ids = torch.cat(
                (
                    (
                        live[:, None] * block_size
                        + torch.arange(block_size, device="cuda")
                    ).flatten(),
                    tail,
                )
            )
            heads = slice(kv_head * heads_q_per_kv, (kv_head + 1) * heads_q_per_kv)
            scores = query[token, heads].float() @ keys[token_ids, kv_head].T
            reference = (scores / head_dim**0.5).softmax(-1) @ values[
                token_ids, kv_head
            ]
            error = (output[token, heads].float() - reference).norm() / reference.norm()
            assert error < 0.01, (token, token % group_size, kv_head, float(error))


@_REQUIRES_PRIMS_TS_ATTENTION
@pytest.mark.parametrize(
    ("kv_dtype", "head_dim"),
    ((torch.bfloat16, 128), (torch.uint8, 256)),
    ids=("bf16-d128", "nvfp4-d256"),
)
def test_persistent_routes_run_longest_first(
    kv_dtype: torch.dtype, head_dim: int
) -> None:
    """``balanced_scheduler=True`` takes persistent routes longest first.

    The metadata kernel's last CTA writes ``route_order`` (a permutation of
    the routes by descending KV128 tiles) and rearms its counter; attention
    maps CLC index i to ``route_order[i]``. Two requests with different
    prefixes, and per-route selection windows (every query fills its required
    indexer prefix), give routes of different lengths; every query of every
    route (including short tail routes) matches FP32, and later runs reuse
    the rearmed counter and rewrite the order (poisoned before each). These
    37 routes fit in one wave, so the default (``None``) leaves the order
    off. Their K/V fits in L2, so every route is ordered; the third run
    reorders only the 8 shortest routes (as when K/V exceeds L2), and the
    others keep index order.
    """

    num_qo_heads, num_kv_heads, group_size, block_size, page_size = 16, 1, 4, 4, 64
    block_topk = 64
    generator = torch.Generator(device="cuda").manual_seed(4093)
    prefixes, counts = (300, 1800), (61, 83)
    seq_lens = [p + c for p, c in zip(prefixes, counts, strict=True)]
    pages_per_request = (max(seq_lens) + page_size - 1) // page_size
    table = (
        torch.randperm(2 * pages_per_request, generator=generator, device="cuda")
        .to(torch.int32)
        .view(2, pages_per_request)
    )
    shape = (2 * pages_per_request, num_kv_heads, page_size)
    if kv_dtype == torch.bfloat16:
        caches = tuple(
            torch.randn((*shape, head_dim), generator=generator, device="cuda").to(
                torch.bfloat16
            )
            for _ in range(2)
        )
        kv_scale_factors = None
        keys, values = (cache.float() for cache in caches)
    else:
        caches = tuple(
            torch.randint(
                0, 256, (*shape, head_dim // 2), generator=generator, device="cuda"
            ).to(torch.uint8)
            for _ in range(2)
        )
        scales = [
            (
                torch.rand((*shape, head_dim // 16), generator=generator, device="cuda")
                / 2
            )
            .add(0.05)
            .to(torch.float8_e4m3fn)
            for _ in range(2)
        ]
        kv_scale_factors = (scales[0], _interleave_v_scale_factors(scales[1]))
        keys, values = (
            dequantize_nvfp4_reference(data, scale)
            for data, scale in zip(caches, scales, strict=True)
        )

    num_queries = sum(counts)
    positions = torch.cat(
        [
            torch.arange(p, p + c, dtype=torch.int32, device="cuda")
            for p, c in zip(prefixes, counts, strict=True)
        ]
    )
    requests = torch.cat(
        [
            torch.full((c,), r, dtype=torch.int32, device="cuda")
            for r, c in enumerate(counts)
        ]
    )
    blocks = torch.full((num_queries, block_topk), -1, dtype=torch.int32, device="cuda")
    for token in range(num_queries):
        bound = (int(positions[token]) + 1) // block_size
        take = min(bound, block_topk)
        # The queries of one route pick from the same recent window, whose
        # width varies by route: overlap, and so the union, differs per route.
        request = int(requests[token])
        route = (token - (counts[0] if request else 0)) // group_size
        window = min(bound, block_topk + (97 * route + 31 * request) % (3 * block_topk))
        chosen = (
            bound
            - window
            + torch.randperm(window, generator=generator, device="cuda")[:take]
        )
        blocks[token, :take] = chosen.to(torch.int32)
    query = torch.randn(
        (num_queries, num_qo_heads, head_dim), generator=generator, device="cuda"
    ).to(torch.bfloat16)
    qo_indptr = make_prims_ts_q_token_kv_block_sparse_qo_indptr(
        torch.tensor([0, counts[0], num_queries], dtype=torch.int32),
        num_queries,
        group_size=group_size,
        device="cuda",
    )
    workspace = torch.full(
        (
            get_q_token_kv_block_sparse_workspace_size(
                query,
                caches[0],
                table,
                block_topk=block_topk,
                max_seq_len_kv=max(seq_lens),
                out_dtype=torch.bfloat16,
                qo_indptr=qo_indptr,
                group_size=group_size,
                kv_block_size=block_size,
                split_kv=False,
            ),
        ),
        0xFF,
        dtype=torch.uint8,
        device="cuda",
    )
    # Only shared patterns take the order, so per-head patterns reserve no
    # route-order region, even with one KV head.
    for share, route_order_bytes in ((True, 4 * (qo_indptr.numel() - 1)), (False, 0)):
        layout = get_workspace_layout_from_tensors(
            query,
            caches[0],
            table,
            block_topk,
            max_seq_len_kv=max(seq_lens),
            out_dtype=torch.bfloat16,
            qo_indptr=qo_indptr,
            group_size=group_size,
            sparse_block_size=block_size,
            split_kv=False,
            share_pattern_across_kv_heads=share,
        )
        assert layout.route_order_bytes == route_order_bytes, share

    def plan(balanced_scheduler):
        wrapper = QTokenKvBlockSparsePagedTSWrapper()
        wrapper.plan(
            qo_indptr.numel() - 1,
            num_qo_heads,
            num_kv_heads,
            head_dim,
            block_size,
            page_size,
            block_topk,
            max(seq_lens),
            device="cuda",
            workspace_buffer=workspace,
            group_size=group_size,
            packed_query=True,
            split_kv=False,
            balanced_scheduler=balanced_scheduler,
            q_dtype=torch.bfloat16,
            kv_dtype=kv_dtype,
            out_dtype=torch.bfloat16,
        )
        return wrapper

    single_wave = plan(None)
    single_wave.run(
        query,
        caches,
        table,
        blocks,
        requests,
        positions,
        qo_indptr=qo_indptr,
        kv_scale_factors=kv_scale_factors,
    )
    assert single_wave.prepared_plan.metadata_plan.route_order is None

    wrapper = plan(True)
    for run in range(3):  # run 1 reuses the rearmed counter; run 2 has a short tail
        if run == 2:
            prepared = wrapper.prepared_plan
            wrapper.prepared_plan = dataclasses.replace(
                prepared,
                metadata_plan=dataclasses.replace(
                    prepared.metadata_plan, route_order_tail=8
                ),
            )
        output = torch.full_like(query, float("nan"))
        if run:
            # Poison the published order: a stale one fails the checks below.
            wrapper.prepared_plan.metadata_plan.route_order.fill_(-1)
        wrapper.run(
            query,
            caches,
            table,
            blocks,
            requests,
            positions,
            qo_indptr=qo_indptr,
            out=output,
            kv_scale_factors=kv_scale_factors,
        )
        torch.cuda.synchronize()

        metadata = wrapper.prepared_plan.metadata_plan
        assert metadata.route_order is not None
        routes = qo_indptr.numel() - 1
        order = metadata.route_order.cpu()
        assert sorted(order.tolist()) == list(range(routes))
        tail = routes if metadata.route_order_tail == 0 else metadata.route_order_tail
        head, ordered = order[: routes - tail], order[routes - tail :]
        all_tiles = (metadata.seq_lens.cpu() + 127) // 128
        tiles = all_tiles[ordered.long()]
        assert bool((tiles[:-1] >= tiles[1:]).all()), tiles.tolist()
        assert bool((head[:-1] < head[1:]).all()), head.tolist()
        if head.numel():
            # The tail holds the shortest routes; one tile bucket may straddle.
            assert int(all_tiles[head.long()].min()) >= int(tiles.max())
        assert int(metadata.route_order_counter.item()) == 0

        for token in range(num_queries):
            request = int(requests[token])
            visible = int(positions[token]) + 1
            tail = torch.arange(visible - visible % block_size, visible, device="cuda")
            selected = blocks[token]
            live = selected[selected >= 0].long()
            token_ids = torch.cat(
                (
                    (
                        live[:, None] * block_size
                        + torch.arange(block_size, device="cuda")
                    ).flatten(),
                    tail,
                )
            )
            pages = table[request, token_ids // page_size].long()
            slots = token_ids % page_size
            scores = query[token].float() @ keys[pages, 0, slots].T
            reference = (scores / head_dim**0.5).softmax(-1) @ values[pages, 0, slots]
            error = (output[token].float() - reference).norm() / reference.norm()
            assert error < 0.01, (token, float(error))


@_REQUIRES_PRIMS_TS_ATTENTION
def test_wide_group_rejects_metadata_map_beyond_shared_memory() -> None:
    """G32 over a 64M-token model prefix has no metadata map that fits SMEM;
    workspace sizing (and plan) rejects it instead of failing at run."""

    page_size, max_seq_len_kv = 4096, 64 * 1024 * 1024
    query = torch.empty((32, 4, 256), dtype=torch.bfloat16, device="cuda")
    cache = torch.empty((1, 1, page_size, 256), dtype=torch.bfloat16, device="cuda")
    table = torch.zeros(
        (1, max_seq_len_kv // page_size), dtype=torch.int32, device="cuda"
    )
    qo_indptr = torch.tensor([0, 32], dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError, match="shared memory"):
        get_q_token_kv_block_sparse_workspace_size(
            query,
            cache,
            table,
            block_topk=64,
            max_seq_len_kv=max_seq_len_kv,
            out_dtype=torch.bfloat16,
            qo_indptr=qo_indptr,
            group_size=32,
            kv_block_size=4,
        )


def test_wide_group_suggestion_for_long_nvfp4_prefill() -> None:
    """Long packed NVFP4 prefill takes a two/four-plane group where it pays:
    4/1 heads over a 64K context (G16) or from an empty prefix (G32); 16/2
    heads over 64K keep G8. Fixed-shape queries never get G16/G32, which
    ``plan`` rejects for them."""

    suggest = suggest_prims_ts_q_token_kv_block_sparse_group_size
    packed = dict(nvfp4_kv=True, packed_query=True)
    long_4_1 = suggest(1, 4096, 2051, 4, 1, 148, seq_len_kv=65536 + 4096, **packed)
    fresh_4_1 = suggest(1, 4096, 2051, 4, 1, 148, seq_len_kv=4096, **packed)
    long_16_2 = suggest(1, 2048, 2051, 16, 2, 148, seq_len_kv=65536 + 2048, **packed)
    short = suggest(1, 4, 2051, 16, 2, 148, seq_len_kv=65536 + 4, **packed)
    assert (long_4_1, fresh_4_1, long_16_2) == (32, 32, 16) and short <= 4
    assert suggest(1, 4096, 2051, 4, 1, 148, seq_len_kv=4096, nvfp4_kv=True) <= 8


def test_group_suggestion_caps_route_unions_at_causal_context() -> None:
    """Routes of a prefill from a short prefix see only their own context.

    The expected union of each route is capped at the KV length its last
    query sees and averaged over the request's routes (checked against a
    direct mean). Sixteen Q heads per KV head from an empty prefix then
    take G8 (one TileQ128 per eight queries, GB300: 136 us vs 169 us for
    G4 at 4096 queries), where a single request-length cap preferred G4.
    """

    from flashinfer.attention.prims_ts.variants.q_token_kv_block_sparse_metadata.selection import (
        mean_route_union_tokens,
    )

    for prefix in (0, 100, 4000, 65536):
        for seq_len_q in (1, 7, 100, 4096):
            for group_size in (1, 4, 8, 32):
                for union in (1, 2051, 4241):
                    routes = -(-seq_len_q // group_size)
                    capped = [
                        min(union, prefix + min((r + 1) * group_size, seq_len_q))
                        for r in range(routes)
                    ]
                    expected = max(1, -(-sum(capped) // routes))
                    assert (
                        mean_route_union_tokens(
                            union, group_size, seq_len_q, prefix + seq_len_q
                        )
                        == expected
                    )

    suggest = suggest_prims_ts_q_token_kv_block_sparse_group_size
    packed = dict(nvfp4_kv=True, packed_query=True)
    assert suggest(1, 4096, 2051, 16, 1, 152, seq_len_kv=4096, **packed) == 8


def test_group_suggestion_follows_nvfp4_layout_and_wide_head_groups() -> None:
    """Interleaved NVFP4 rows have their own latency constants.

    GB300 (balanced scheduler), 128/8 Q/KV heads, 1024 queries over a 64K
    prefix: separate scales run G4 in 580 us (G8: 622 us), interleaved rows
    G8 in 608 us (G4: 637 us). With 32 Q heads per KV head, TileQ128 already
    forms at G4: 4096 queries over a 32K prefix take G4 (424/406 us
    separate/rows) over G2 (456/499 us), which a slower-growing union
    estimate preferred.
    """

    suggest = suggest_prims_ts_q_token_kv_block_sparse_group_size
    packed = dict(nvfp4_kv=True, packed_query=True)
    for interleaved, group_size in ((False, 8), (True, 8)):
        assert (
            suggest(
                1,
                1024,
                2051,
                128,
                8,
                152,
                seq_len_kv=65536 + 1024,
                nvfp4_interleaved_kv=interleaved,
                **packed,
            )
            == group_size
        )
    for interleaved in (False, True):
        assert (
            suggest(
                1,
                4096,
                2051,
                32,
                1,
                152,
                seq_len_kv=32768 + 4096,
                nvfp4_interleaved_kv=interleaved,
                **packed,
            )
            == 4
        )
    with pytest.raises(TypeError, match="nvfp4_interleaved_kv"):
        suggest(1, 4, 2051, 16, 1, 152, nvfp4_interleaved_kv=1, **packed)


def test_wide_group_suggestion_needs_small_blocks() -> None:
    """Keeps lanes read four blocks per G16/G32 membership word, so blocks
    wider than 16 tokens keep the suggestion at G8 or below."""

    for block_size in (32, 64):
        group_size = suggest_prims_ts_q_token_kv_block_sparse_group_size(
            1,
            4096,
            2048 + block_size - 1,
            4,
            1,
            148,
            kv_block_size=block_size,
            nvfp4_kv=True,
            packed_query=True,
        )
        assert group_size <= 8


@_REQUIRES_PRIMS_TS_ATTENTION
@pytest.mark.parametrize(
    ("dtype", "kv_heads", "share_pattern", "multi_wave"),
    [
        (dtype, heads, shared, False)
        for dtype in (torch.bfloat16, torch.float8_e4m3fn)
        for heads, shared in ((1, True), (2, True), (2, False), (4, True), (4, False))
    ]
    + [
        pytest.param(torch.float8_e4m3fn, 1, True, True, id="fp8-multi-wave-shared"),
        pytest.param(torch.bfloat16, 1, True, True, id="bf16-multi-wave-shared"),
        pytest.param(torch.float8_e4m3fn, 2, False, True, id="fp8-multi-wave-per-head"),
    ],
)
def test_grouped_cache_stride_rebinding_graph(
    dtype: torch.dtype, kv_heads: int, share_pattern: bool, multi_wave: bool
) -> None:
    """Compact and padded page strides must not share incompatible TensorMaps.

    Padded caches with different strides, page counts, contents and storage
    share one preparation, as layers' caches do; a compact-cache preparation
    rejects them.
    """
    torch.manual_seed(82173)
    group, dim, page, context, topk = 8, 256, 20, 1280, 16
    heads = 12 * kv_heads
    request_lengths = (9, 11)
    if multi_wave:
        # Exercise persistent work discovery and the flat FP8 issuer without
        # making every dtype/head combination a large-grid test.
        num_requests = (
            torch.cuda.get_device_properties("cuda").multi_processor_count // kv_heads
            + 1
        )
        request_lengths = tuple(7 + i % 2 for i in range(num_requests))
        context = 320
    rows, pages = sum(request_lengths), context // page
    query = torch.randn(rows, heads, dim, device="cuda", dtype=torch.bfloat16).to(dtype)
    cache = tuple(
        torch.randn(
            2 * pages, kv_heads, page, dim, device="cuda", dtype=torch.bfloat16
        ).to(query.dtype)
        for _ in range(2)
    )
    padded, padded_wider = (
        tuple(
            torch.randn(
                num_pages,
                kv_heads,
                page + pad,
                dim,
                device="cuda",
                dtype=torch.bfloat16,
            ).to(query.dtype)[:, :, :page]
            for _ in range(2)
        )
        for pad, num_pages in ((4, 3 * pages), (8, 4 * pages))
    )
    assert not any(t.is_contiguous() for t in (*padded, *padded_wider))
    if multi_wave:
        table = torch.stack(
            [
                torch.randperm(2 * pages, device="cuda", dtype=torch.int32)[:pages]
                for _ in request_lengths
            ]
        )
    else:
        table = torch.randperm(2 * pages, device="cuda", dtype=torch.int32).view(
            2, pages
        )
    requests = torch.tensor(
        [
            request
            for request, count in enumerate(request_lengths)
            for _ in range(count)
        ],
        device="cuda",
        dtype=torch.int32,
    )
    positions = torch.cat(
        [
            torch.arange(context - count, context, device="cuda")
            for count in request_lengths
        ]
    )
    candidates = min(256, context // 4 - group)
    blocks = (
        torch.rand(rows, 1 if share_pattern else kv_heads, candidates, device="cuda")
        .argsort(-1)[..., :topk]
        .to(torch.int32)
        .contiguous()
    )
    if share_pattern:
        blocks = blocks[:, 0].contiguous()
    qo_indptr = make_prims_ts_q_token_kv_block_sparse_qo_indptr(
        torch.tensor(list(accumulate((0, *request_lengths))), dtype=torch.int32),
        rows,
        group_size=group,
        device=query.device,
    )
    output = torch.empty_like(query, dtype=torch.bfloat16)
    workspace = torch.empty(
        get_q_token_kv_block_sparse_workspace_size(
            query,
            cache[0],
            table,
            block_topk=topk,
            max_seq_len_kv=context,
            out_dtype=output.dtype,
            qo_indptr=qo_indptr,
            group_size=group,
            split_kv=False,
            share_pattern_across_kv_heads=share_pattern,
        ),
        device="cuda",
        dtype=torch.uint8,
    )

    def planned_wrapper() -> QTokenKvBlockSparsePagedTSWrapper:
        wrapper = QTokenKvBlockSparsePagedTSWrapper()
        wrapper.plan(
            qo_indptr.numel() - 1,
            heads,
            kv_heads,
            dim,
            4,
            page,
            topk,
            context,
            group_size=group,
            device=query.device,
            workspace_buffer=workspace,
            packed_query=True,
            split_kv=False,
            q_dtype=query.dtype,
            out_dtype=output.dtype,
            share_pattern_across_kv_heads=share_pattern,
        )
        return wrapper

    wrapper = planned_wrapper()
    tokens = torch.arange(context, device="cuda")
    physical = table[requests.long()[:, None], tokens[None, :] // page].long()
    head = torch.arange(kv_heads, device="cuda")

    def check(bound_cache):
        keys, values = (
            t[physical[:, :, None], head, (tokens[None, :] % page)[:, :, None]].float()
            for t in bound_cache
        )
        per_head = blocks[:, None, :] if share_pattern else blocks
        visible = (tokens[None, None, :, None] // 4 == per_head[:, :, None, :]).any(-1)
        visible |= tokens[None, None, :] // 4 == (positions[:, None, None] + 1) // 4
        visible &= tokens[None, None, :] <= positions[:, None, None]
        scores = (
            torch.einsum(
                "qhrd,qthd->qhrt", query.float().view(rows, kv_heads, 12, dim), keys
            )
            * dim**-0.5
        )
        scores.masked_fill_(~visible[:, :, None, :], -torch.inf)
        expected = torch.einsum(
            "qhrt,qthd->qhrd", scores.softmax(-1), values
        ).reshape_as(output)
        tolerance = 0.02 if dtype == torch.bfloat16 else 0.05
        torch.testing.assert_close(
            output.float(), expected, rtol=tolerance, atol=tolerance
        )

    for bound_cache in (cache, padded, padded_wider, cache):
        if bound_cache is padded:
            # Flat K/V TensorMaps and compact storage are compiled in: a plan
            # prepared for compact caches rejects padded ones, so plan again.
            # The padded plan serves compact caches too (final iteration).
            attention_plan = wrapper.prepared_plan.attention_plan
            if attention_plan.flat_kv or attention_plan.kv_cache_layout is not None:
                with pytest.raises(ValueError, match="prepared for"):
                    wrapper.run(
                        query,
                        padded,
                        table,
                        blocks,
                        requests,
                        positions,
                        qo_indptr=qo_indptr,
                        out=output,
                    )
            wrapper = planned_wrapper()

        # padded_wider differs from padded only in strides and page count, which
        # validate=False may change.
        def run(cache_view=bound_cache, validate=bound_cache is not padded_wider):
            wrapper.run(
                query,
                cache_view,
                table,
                blocks,
                requests,
                positions,
                qo_indptr=qo_indptr,
                out=output,
                validate=validate,
            )

        run()
        check(bound_cache)
        if bound_cache is padded:
            padded_plan = wrapper.prepared_plan
        elif bound_cache is padded_wider:
            assert wrapper.prepared_plan is padded_plan
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        blocks.add_(1).remainder_(candidates)
        positions.sub_(4)
        output.fill_(torch.nan)
        graph.replay()
        check(bound_cache)

    # A fresh wrapper may prepare inside capture once this configuration ran
    # eagerly on the workspace (frameworks rebuild metadata after warmup).
    fresh = planned_wrapper()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fresh.run(
            query,
            cache,
            table,
            blocks,
            requests,
            positions,
            qo_indptr=qo_indptr,
            out=output,
        )
    output.fill_(torch.nan)
    graph.replay()
    check(cache)

    blocks.fill_(-1)
    positions.fill_(-1)
    output.fill_(torch.nan)
    graph.replay()
    assert torch.count_nonzero(output).item() == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_packed_q_token_kv_block_sparse_metadata_handles_partial_request_groups() -> (
    None
):
    group_size = 4
    block_topk = 8
    storage_page_size = 16
    request_lengths = (5, 3)
    rows = sum(request_lengths)
    qo_indptr = torch.tensor([0, 4, 5, 8], dtype=torch.int32, device="cuda")
    requests = torch.tensor([0] * 5 + [1] * 3, dtype=torch.int32, device="cuda")
    positions = torch.tensor(
        [31 + index for index in range(5)] + [47 + index for index in range(3)],
        dtype=torch.int64,
        device="cuda",
    )
    base_blocks = torch.arange(block_topk, dtype=torch.int32, device="cuda")
    blocks = torch.stack(
        [torch.roll(base_blocks, row % 3) for row in range(rows)]
    ).contiguous()
    table = torch.arange(2 * 64, dtype=torch.int32, device="cuda").reshape(2, 64)
    groups = qo_indptr.numel() - 1
    output_shapes = get_prims_ts_q_token_kv_block_sparse_metadata_output_shapes(
        rows,
        block_topk,
        group_size,
        num_query_groups=groups,
    )
    outputs = tuple(
        torch.empty(shape, dtype=torch.int32, device="cuda") for shape in output_shapes
    )
    actual = build_prims_ts_q_token_kv_block_sparse_metadata(
        blocks,
        table,
        requests,
        positions,
        group_size=group_size,
        storage_page_size=storage_page_size,
        max_seq_len_kv=table.shape[1] * storage_page_size,
        qo_indptr=qo_indptr,
        out=outputs,
    )
    expected = _reference(
        blocks,
        table,
        requests,
        positions,
        storage_page_size,
        group_size,
        qo_indptr,
    )
    _assert_metadata_matches(actual, expected)


@_REQUIRES_PRIMS_TS_ATTENTION
@pytest.mark.parametrize("group_size", (3, 8))
def test_packed_q_token_kv_block_sparse_groups_match_packed_q1_attention(
    group_size: int,
) -> None:
    block_topk = 512
    storage_page_size = 16
    rows = 8
    num_query_heads = 12
    head_dim = 256
    route_offsets = [0]
    for request_begin, request_end in ((0, 5), (5, 8)):
        route_begin = request_begin
        while route_begin < request_end:
            route_begin = min(route_begin + group_size, request_end)
            route_offsets.append(route_begin)
    qo_indptr = torch.tensor(route_offsets, dtype=torch.int32, device="cuda")
    q1_qo_indptr = torch.arange(rows + 1, dtype=torch.int32, device="cuda")
    requests = torch.tensor([0] * 5 + [1] * 3, dtype=torch.int32, device="cuda")
    positions = torch.tensor(
        [2047 + index for index in range(5)] + [2047 + index for index in range(3)],
        dtype=torch.int64,
        device="cuda",
    )
    base_blocks = torch.arange(block_topk, dtype=torch.int32, device="cuda")
    blocks = torch.stack(
        [torch.roll(base_blocks, row % 3) for row in range(rows)]
    ).contiguous()
    table = torch.arange(2 * 129, dtype=torch.int32, device="cuda").reshape(2, 129)
    if group_size in (3, 5):
        decode_launch.resolve_decode_launch_spec.cache_clear()
        split_spec = decode_launch.resolve_decode_launch_spec(
            torch.cuda.current_device(),
            qo_indptr.numel() - 1,
            num_query_heads,
            1,
            head_dim,
            4,
            group_size * (block_topk + 1) * 4,
            group_size,
            "bfloat16",
            "bfloat16",
            "bfloat16",
            "bfloat16",
            "HND",
            "causal",
            True,
            -1,
            storage_page_size,
            True,
            True,
        )
        # These packed routes fit in one wave, so this case qualifies the
        # metadata acquire with the now layout-independent split selection.
        assert split_spec.config.use_variable_seqlens_q
        assert split_spec.config.use_pdl
    # Zero Q/K makes softmax exactly uniform. Comparing the grouped result to
    # Q1 then checks route membership and packed output placement without
    # conflating them with different accumulation recurrences.
    query = torch.zeros(
        rows,
        num_query_heads,
        head_dim,
        dtype=torch.bfloat16,
        device="cuda",
    )
    k_cache = torch.zeros(
        int(table.max().item()) + 1,
        1,
        storage_page_size,
        head_dim,
        dtype=torch.bfloat16,
        device="cuda",
    )
    v_cache = (
        torch.arange(k_cache.shape[0], dtype=torch.float32, device="cuda")
        .div(k_cache.shape[0])
        .to(query.dtype)
        .view(-1, 1, 1, 1)
        .expand_as(k_cache)
        .contiguous()
    )
    packed_output = torch.empty_like(query)
    q1_output = torch.empty_like(query)
    packed_workspace = torch.empty(
        get_prims_ts_q_token_kv_block_sparse_workspace_size(
            query,
            k_cache,
            table,
            block_topk=block_topk,
            max_seq_len_kv=table.shape[1] * storage_page_size,
            out_dtype=query.dtype,
            qo_indptr=qo_indptr,
            group_size=group_size,
        ),
        dtype=torch.uint8,
        device="cuda",
    )
    q1_workspace = torch.empty(
        get_prims_ts_q_token_kv_block_sparse_workspace_size(
            query,
            k_cache,
            table,
            block_topk=block_topk,
            max_seq_len_kv=table.shape[1] * storage_page_size,
            out_dtype=query.dtype,
            qo_indptr=q1_qo_indptr,
            group_size=1,
        ),
        dtype=torch.uint8,
        device="cuda",
    )
    prims_ts_q_token_kv_block_sparse_attention(
        query,
        (k_cache, v_cache),
        blocks,
        table,
        requests,
        positions,
        packed_workspace,
        max_seq_len_kv=table.shape[1] * storage_page_size,
        qo_indptr=qo_indptr,
        group_size=group_size,
        out=packed_output,
    )
    prims_ts_q_token_kv_block_sparse_attention(
        query,
        (k_cache, v_cache),
        blocks,
        table,
        requests,
        positions,
        q1_workspace,
        max_seq_len_kv=table.shape[1] * storage_page_size,
        qo_indptr=q1_qo_indptr,
        group_size=1,
        out=q1_output,
    )
    prepared_output = torch.empty_like(query)
    prepared_workspace = torch.empty_like(packed_workspace)
    plan = prepare_prims_ts_q_token_kv_block_sparse_attention(
        query,
        (k_cache, v_cache),
        blocks,
        table,
        requests,
        positions,
        prepared_workspace,
        max_seq_len_kv=table.shape[1] * storage_page_size,
        qo_indptr=qo_indptr,
        group_size=group_size,
        out=prepared_output,
    )

    def run_prepared() -> None:
        plan.run(
            query,
            blocks,
            table,
            requests,
            positions,
            kv_tensors=(k_cache, v_cache),
            out=prepared_output,
        )

    run_prepared()
    torch.cuda.synchronize()
    torch.testing.assert_close(prepared_output, packed_output, rtol=0, atol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run_prepared()
    prepared_output.fill_(torch.nan)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(prepared_output, packed_output, rtol=0, atol=0)

    if group_size in (3, 5):
        original_positions = positions.clone()
        original_q1_output = q1_output.clone()
        positions.copy_(
            torch.tensor(
                [258 + index for index in range(5)]
                + [386 + index for index in range(3)],
                dtype=positions.dtype,
                device=positions.device,
            )
        )
        prims_ts_q_token_kv_block_sparse_attention(
            query,
            (k_cache, v_cache),
            blocks,
            table,
            requests,
            positions,
            q1_workspace,
            max_seq_len_kv=table.shape[1] * storage_page_size,
            qo_indptr=q1_qo_indptr,
            group_size=1,
            out=q1_output,
        )
        prepared_output.fill_(torch.nan)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(
            prepared_output,
            q1_output,
            rtol=2e-2,
            atol=2e-2,
        )
        positions.copy_(original_positions)
        prepared_output.fill_(torch.nan)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(prepared_output, packed_output, rtol=0, atol=0)
        q1_output.copy_(original_q1_output)

    for row, request in enumerate(requests.tolist()):
        selected_v = v_cache[table[request, :128].long()].reshape(-1, head_dim)
        tail_tokens = (int(positions[row].item()) + 1) % 4
        if tail_tokens:
            tail_v = v_cache[table[request, 128].long(), 0, :tail_tokens]
            selected_v = torch.cat((selected_v, tail_v), dim=0)
        expected = (
            selected_v.float()
            .mean(dim=0)
            .to(query.dtype)
            .expand(num_query_heads, head_dim)
        )
        torch.testing.assert_close(
            packed_output[row],
            expected,
            rtol=2e-2,
            atol=2e-2,
            msg=lambda message, row=row: (
                f"packed QToken-KvBlock-Sparse-Attention row {row}: {message}"
            ),
        )
        torch.testing.assert_close(
            q1_output[row],
            expected,
            rtol=2e-2,
            atol=2e-2,
            msg=lambda message, row=row: (
                f"Q1 QToken-KvBlock-Sparse-Attention row {row}: {message}"
            ),
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_q1_graph_replay_overwrites_newly_live_page_indices() -> None:
    group_size = 1
    block_topk = 512
    blocks, table, requests, positions, storage_page_size = _make_case(
        group_size, block_topk
    )
    output_shapes = get_prims_ts_q_token_kv_block_sparse_metadata_output_shapes(
        blocks.shape[0], block_topk, group_size
    )
    outputs = tuple(
        torch.full(shape, 0x12345, dtype=torch.int32, device="cuda")
        for shape in output_shapes
    )

    def run() -> None:
        build_prims_ts_q_token_kv_block_sparse_metadata(
            blocks,
            table,
            requests,
            positions,
            group_size=group_size,
            storage_page_size=storage_page_size,
            max_seq_len_kv=table.shape[1] * storage_page_size,
            out=outputs,
        )

    # Capture with a short live prefix, then grow to the maximum 513-page Q1
    # route. Dead suffix values are intentionally unspecified; newly-live
    # values must always be overwritten on replay.
    positions.fill_(31)
    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()

    outputs[0].fill_(0x12345)
    positions.fill_(4 * block_topk + 2)
    graph.replay()
    torch.cuda.synchronize()
    expected = _reference(
        blocks, table, requests, positions, storage_page_size, group_size
    )
    assert outputs[1].shape == (blocks.shape[0], 0)
    _assert_metadata_matches(outputs, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("group_size", (3, 8))
def test_grouped_metadata_cuda_graph_reloads_inputs(group_size: int) -> None:
    blocks, table, requests, positions, storage_page_size = _make_case(group_size, 8)
    long_positions = positions.clone()
    num_groups = blocks.shape[0] // group_size
    short_positions = (
        torch.arange(group_size, dtype=torch.int64, device="cuda")
        .repeat(num_groups)
        .add_(7)
    )
    positions.copy_(short_positions)
    output_shapes = get_prims_ts_q_token_kv_block_sparse_metadata_output_shapes(
        blocks.shape[0], blocks.shape[1], group_size
    )
    outputs = tuple(
        torch.empty(shape, dtype=torch.int32, device="cuda") for shape in output_shapes
    )

    def run() -> None:
        build_prims_ts_q_token_kv_block_sparse_metadata(
            blocks,
            table,
            requests,
            positions,
            group_size=group_size,
            storage_page_size=storage_page_size,
            max_seq_len_kv=table.shape[1] * storage_page_size,
            out=outputs,
        )

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    outputs[0].fill_(0x12345)
    outputs[1].fill_(0x12345)
    positions.copy_(long_positions)
    blocks.add_(16)
    graph.replay()
    torch.cuda.synchronize()
    expected = _reference(
        blocks, table, requests, positions, storage_page_size, group_size
    )
    _assert_metadata_matches(outputs, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize(
    ("group_size", "max_seq_len_kv", "block_topk", "long_start_position"),
    (
        # A smaller top-k route.
        (4, 1024, 64, 255),
        # A maximum top-k Q5 route.
        (5, 8192, 512, 2047),
    ),
)
def test_grouped_metadata_cuda_graph_reloads_positions(
    group_size: int,
    max_seq_len_kv: int,
    block_topk: int,
    long_start_position: int,
) -> None:
    """The sort-union kernel reloads shorter and longer graph inputs."""

    storage_page_size = 16
    blocks = torch.arange(block_topk, dtype=torch.int32, device="cuda").repeat(
        group_size, 1
    )
    table_width = (max_seq_len_kv + storage_page_size - 1) // storage_page_size
    table = torch.arange(table_width, dtype=torch.int32, device="cuda").unsqueeze(0)
    requests = torch.zeros(group_size, dtype=torch.int32, device="cuda")
    long_positions = torch.arange(
        long_start_position,
        long_start_position + group_size,
        dtype=torch.int64,
        device="cuda",
    )
    short_positions = torch.arange(
        31,
        31 + group_size,
        dtype=torch.int64,
        device="cuda",
    )
    positions = long_positions.clone()
    outputs = tuple(
        torch.empty(shape, dtype=torch.int32, device="cuda")
        for shape in get_prims_ts_q_token_kv_block_sparse_metadata_output_shapes(
            blocks.shape[0],
            block_topk,
            group_size,
        )
    )

    def run() -> None:
        build_prims_ts_q_token_kv_block_sparse_metadata(
            blocks,
            table,
            requests,
            positions,
            group_size=group_size,
            storage_page_size=storage_page_size,
            max_seq_len_kv=max_seq_len_kv,
            out=outputs,
        )

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()

    # Poison outputs, then contract to a much shorter causal prefix.
    positions.copy_(short_positions)
    for output in outputs:
        output.fill_(0x12345)
    graph.replay()
    torch.cuda.synchronize()
    expected = _reference(
        blocks, table, requests, positions, storage_page_size, group_size
    )
    _assert_metadata_matches(outputs, expected)

    # Growing the same captured plan must also reload the longer positions.
    positions.copy_(long_positions)
    for output in outputs:
        output.fill_(0x12345)
    graph.replay()
    torch.cuda.synchronize()
    expected = _reference(
        blocks, table, requests, positions, storage_page_size, group_size
    )
    _assert_metadata_matches(outputs, expected)


@_REQUIRES_PRIMS_TS_ATTENTION
@pytest.mark.parametrize("group_size", (1, 4, 8))
@pytest.mark.parametrize("dim", (128, 192))
@pytest.mark.parametrize("count_current_block_in_topk", (True, False))
@pytest.mark.parametrize("context,topk,split_kv", ((32, 2, False), (4128, 512, True)))
@pytest.mark.parametrize(
    "dtype", (torch.bfloat16, torch.float8_e4m3fn), ids=("bf16", "fp8")
)
def test_current_block_budget_matches_reference_and_graph(
    group_size: int,
    dim: int,
    count_current_block_in_topk: bool,
    context: int,
    topk: int,
    split_kv: bool,
    dtype: torch.dtype,
) -> None:
    """Completion of the current block must not change the historical budget."""
    _check_current_block_budget_case(
        group_size, dim, count_current_block_in_topk, context, topk, split_kv, dtype
    )


def _check_current_block_budget_case(
    group_size,
    dim,
    count_current_block_in_topk,
    context,
    topk,
    split_kv,
    dtype,
    output_dtype=torch.bfloat16,
    kv_dtype=None,
):
    torch.manual_seed(19)
    device = "cuda"
    heads, kv_heads, page_size, block_size = 32, 2, 16, 8
    tokens = max(4, group_size)
    kv_dtype = dtype if kv_dtype is None else kv_dtype
    # FP8 Q quantizes the query and the probabilities; an FP8 cache under BF16
    # Q is expanded exactly, so only its K/V dequantization scales apply.
    fp8 = dtype == torch.float8_e4m3fn
    fp8_kv = kv_dtype == torch.float8_e4m3fn
    q_scale = 0.5 if fp8 else 1.0
    k_scale, v_scale = (0.25, 2.0) if fp8_kv else (1.0, 1.0)
    # FP8 also quantizes probabilities; bound local errors and global L2.
    atol, rtol = (0.05, 0.05) if fp8 else (0.003, 0.02)
    start = 22 if context == 32 else 4102
    positions = torch.arange(start, start + tokens, device=device, dtype=torch.int64)
    requests = torch.zeros(tokens, device=device, dtype=torch.int32)
    pages = context // page_size
    table = torch.arange(pages - 1, -1, -1, device=device, dtype=torch.int32)[None]
    storage = torch.randn(pages, page_size, kv_heads, 2 * dim, device=device).bfloat16()
    storage[..., :dim].div_(k_scale)
    storage[..., dim:].div_(v_scale)
    cache = storage.to(kv_dtype).transpose(1, 2)
    key, value = cache[..., :dim], cache[..., dim:]
    q = torch.randn(tokens, heads, dim, device=device).bfloat16()
    q = (q / q_scale).to(dtype)
    ids = torch.empty(tokens, kv_heads, topk, device=device, dtype=torch.int32)
    # Keep the oracle independent of GPU GEMM precision and sanitizer tracking.
    host_q, host_key, host_value = (x.float().cpu() for x in (q, key, value))
    host_table = table.cpu()
    expected = torch.empty(q.shape, dtype=output_dtype)
    for token, position in enumerate(positions.tolist()):
        eligible = (position + int(count_current_block_in_topk)) // block_size
        for head in range(kv_heads):
            # Distinct provider selections once more than topk blocks exist.
            chosen = list(range(eligible))
            if head:
                chosen.reverse()
            chosen = chosen[:topk]
            ids[token, head, : len(chosen)] = torch.tensor(chosen, device=device)
            visible = [j for block in chosen for j in range(block * 8, block * 8 + 8)]
            if not count_current_block_in_topk or (position + 1) % block_size:
                visible.extend(range(position // 8 * 8, position + 1))
            indices = torch.tensor(visible)
            physical = host_table[0, indices // page_size].long()
            k = host_key[physical, head, indices % page_size]
            v = host_value[physical, head, indices % page_size]
            hs = slice(head * (heads // kv_heads), (head + 1) * (heads // kv_heads))
            scores = host_q[token, hs] @ k.T * (dim**-0.5 * q_scale * k_scale)
            expected[token, hs] = (scores.softmax(-1) @ v) * v_scale
    expected = expected.to(device)
    fixed_q = q.view(1, tokens // group_size, group_size, heads, dim)
    workspace_size = get_q_token_kv_block_sparse_workspace_size(
        fixed_q,
        key,
        table,
        group_size=group_size,
        block_topk=topk,
        max_seq_len_kv=context,
        kv_block_size=block_size,
        out_dtype=output_dtype,
        split_kv=split_kv,
        share_pattern_across_kv_heads=False,
        count_current_block_in_topk=count_current_block_in_topk,
    )
    workspace = torch.empty(workspace_size, dtype=torch.uint8, device=device)
    wrapper = QTokenKvBlockSparsePagedTSWrapper()
    wrapper.plan(
        batch_size=tokens // group_size,
        group_size=group_size,
        num_qo_heads=heads,
        num_kv_heads=kv_heads,
        head_dim=dim,
        kv_block_size=block_size,
        page_size=page_size,
        block_topk=topk,
        max_seq_len_kv=context,
        device=device,
        workspace_buffer=workspace,
        q_dtype=dtype,
        kv_dtype=kv_dtype,
        out_dtype=output_dtype,
        split_kv=split_kv,
        share_pattern_across_kv_heads=False,
        count_current_block_in_topk=count_current_block_in_topk,
    )
    out = torch.empty_like(fixed_q, dtype=output_dtype)

    def run():
        return wrapper.run(
            fixed_q,
            (key, value),
            table,
            ids,
            requests,
            positions,
            out=out,
            sm_scale=dim**-0.5 * q_scale * k_scale,
            v_scale=v_scale,
        )

    run()
    torch.cuda.synchronize()
    torch.testing.assert_close(out.reshape_as(expected), expected, atol=atol, rtol=rtol)
    if fp8:
        difference = out.reshape_as(expected).float() - expected.float()
        assert difference.norm() <= 0.05 * expected.float().norm().clamp_min(1e-6)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(out.reshape_as(expected), expected, atol=atol, rtol=rtol)
    if fp8:
        difference = out.reshape_as(expected).float() - expected.float()
        assert difference.norm() <= 0.05 * expected.float().norm().clamp_min(1e-6)


@_REQUIRES_PRIMS_TS_ATTENTION
@pytest.mark.parametrize("query_len,group_size", ((1, 1), (4, 1), (4, 4)))
@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float8_e4m3fn))
def test_fixed_query_lengths_match_explicit_metadata_and_replay(
    query_len, group_size, dtype
):
    """Derive request/position metadata, including live/inactive graph transitions."""
    torch.manual_seed(827)
    batch, heads, kv_heads, dim, context, page_size, topk = 3, 16, 2, 192, 128, 16, 8
    q = (
        torch.randn(
            batch, query_len // group_size, group_size, heads, dim, device="cuda"
        )
        * 0.2
    ).to(dtype)
    pages = batch * context // page_size
    cache = (torch.randn(pages, kv_heads, page_size, 2 * dim, device="cuda") * 0.2).to(
        dtype
    )
    key, value = cache[..., :dim], cache[..., dim:]
    table = torch.randperm(pages, device="cuda", dtype=torch.int32).view(batch, -1)
    ids = torch.empty(
        batch * query_len, kv_heads, topk, device="cuda", dtype=torch.int32
    )
    requests = torch.empty(batch * query_len, device="cuda", dtype=torch.int32)
    positions = torch.empty(batch * query_len, device="cuda", dtype=torch.int64)
    length_dtype = (
        torch.int64 if query_len == 4 and dtype == torch.bfloat16 else torch.int32
    )
    seq_lens = torch.empty(batch, device="cuda", dtype=length_dtype)
    actual = torch.empty_like(q, dtype=torch.bfloat16)
    expected = torch.empty_like(actual)

    def make_wrapper():
        workspace = torch.empty(
            get_q_token_kv_block_sparse_workspace_size(
                q,
                key,
                table,
                group_size=group_size,
                block_topk=topk,
                max_seq_len_kv=context,
                kv_block_size=8,
                split_kv=True,
                share_pattern_across_kv_heads=False,
                count_current_block_in_topk=False,
                out_dtype=torch.bfloat16,
            ),
            dtype=torch.uint8,
            device="cuda",
        )
        wrapper = QTokenKvBlockSparsePagedTSWrapper()
        wrapper.plan(
            batch * query_len // group_size,
            heads,
            kv_heads,
            dim,
            8,
            page_size,
            topk,
            context,
            device="cuda",
            workspace_buffer=workspace,
            group_size=group_size,
            q_dtype=dtype,
            out_dtype=torch.bfloat16,
            split_kv=True,
            share_pattern_across_kv_heads=False,
            count_current_block_in_topk=False,
        )
        return wrapper

    explicit, derived = make_wrapper(), make_wrapper()

    def update(lengths):
        host_ids = torch.full(ids.shape, -1, dtype=torch.int32)
        host_positions, host_requests = [], []
        for request, length in enumerate(lengths):
            for offset in range(query_len):
                row = request * query_len + offset
                position = length - query_len + offset if length > 0 else -1
                host_positions.append(position)
                host_requests.append(request if length > 0 else -1)
                for head in range(kv_heads):
                    history = max(position // 8, 0)
                    count = min(topk, history)
                    host_ids[row, head, :count] = torch.randperm(history)[:count]
        ids.copy_(host_ids)
        requests.copy_(torch.tensor(host_requests, dtype=torch.int32))
        positions.copy_(torch.tensor(host_positions, dtype=torch.int64))
        seq_lens.copy_(torch.tensor(lengths, dtype=length_dtype))

    def run():
        return derived.run(q, (key, value), table, ids, seq_lens=seq_lens, out=actual)

    update((124, 117, 0))
    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for lengths in ((124, 117, 0), (128, 93, 64), (-1, 127, 120)):
        update(lengths)
        actual.fill_(0.25)
        expected.fill_(0.25)
        explicit.run(q, (key, value), table, ids, requests, positions, out=expected)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(actual, expected, atol=0.003, rtol=0.02)

    # Eager calls may replace metadata storage without changing its ABI.
    replacement_lengths = seq_lens.clone()
    seq_lens.zero_()
    actual.fill_(0.25)
    derived.run(q, (key, value), table, ids, seq_lens=replacement_lengths, out=actual)
    torch.testing.assert_close(actual, expected, atol=0.003, rtol=0.02)


@_REQUIRES_PRIMS_TS_ATTENTION
def test_sparse_d192_full_head_stage(monkeypatch) -> None:
    """A full D192 stage preserves the output of the partial-band pipeline."""
    from dataclasses import replace
    from flashinfer.attention.prims_ts.variants.q_token_kv_block_sparse_metadata import (
        selection as policy,
    )

    select = policy.select_sparse_launch

    def full_head_stage(**kwargs):
        selected = select(**kwargs)
        assert kwargs["head_dim"] == 192 and selected.use_keeps_mma_ab
        return replace(selected, head_dim_per_stage_kv=192)

    monkeypatch.setattr(policy, "select_sparse_launch", full_head_stage)
    # The normal public path caches launch selection independently of the policy helper.
    from flashinfer.attention.prims_ts.variants.decode.launch import (
        resolve_decode_launch_spec,
    )

    resolve_decode_launch_spec.cache_clear()
    try:
        _check_current_block_budget_case(4, 192, False, 32, 2, False, torch.bfloat16)
    finally:
        resolve_decode_launch_spec.cache_clear()


@_REQUIRES_PRIMS_TS_ATTENTION
@pytest.mark.parametrize("dtype", (torch.float16, torch.float8_e4m3fn))
def test_sparse_d192_fp16_output(dtype):
    """Sparse D192 FP16 output matches the independent oracle through reduction."""
    _check_current_block_budget_case(
        4, 192, False, 4128, 512, True, dtype, output_dtype=torch.float16
    )


@_REQUIRES_PRIMS_TS_ATTENTION
@pytest.mark.parametrize(
    ("group_size", "count_current_block_in_topk", "split_kv"),
    ((1, True, True), (1, False, False), (4, True, True)),
)
def test_bf16_q_fp8_kv_follows_the_current_block_budget(
    group_size, count_current_block_in_topk, split_kv
):
    """BF16 Q over E4M3 K/V on the shared budget grid: explicit metadata and views.

    Sliced K/V views of one storage tensor, per-head block patterns, request
    and position metadata instead of ``seq_lens``, 8-token fragments, both
    current-block modes and the K/V dequantization scales, as the FP8 Q/K/V
    grid runs them; the BF16 tolerances apply because the cache is expanded
    exactly. G4 over 16 heads per KV head fills the Q64 tile with grouped
    tokens.
    """
    _check_current_block_budget_case(
        group_size,
        256,
        count_current_block_in_topk,
        4128,
        512,
        split_kv,
        torch.bfloat16,
        kv_dtype=torch.float8_e4m3fn,
    )


def _bf16_q_fp8_kv_case(
    *,
    heads_q: int,
    heads_kv: int,
    seq_lens: list[int],
    k_scale: float,
    v_scale: float,
    seed: int,
    block_size: int = 4,
    block_topk: int = 512,
    page_size: int = 64,
    head_dim: int = 256,
    context: int = 8192,
):
    """BF16 queries over an E4M3 HND cache with shuffled physical pages.

    Stored values are ``real / scale`` rounded to E4M3, so the kernel's
    ``sm_scale = head_dim**-0.5 * k_scale`` and ``v_scale`` reproduce the real
    attention. Each request selects ``min(block_topk, visible)`` distinct
    completed blocks in random order, ``-1`` padded, plus the causal tail.
    """
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(seed)
    rows = len(seq_lens)
    pages_per_request = context // page_size
    total_pages = rows * pages_per_request
    fp8 = torch.float8_e4m3fn

    def stored(shape, scale):
        # Generated in BF16: the 64-request cases would otherwise hold two
        # 1 GB FP32 temporaries per tensor.
        real = torch.randn(
            shape, device=device, generator=generator, dtype=torch.bfloat16
        )
        return (real * (0.5 / scale)).to(fp8)

    k_logical = stored((rows, context, heads_kv, head_dim), k_scale)
    v_logical = stored((rows, context, heads_kv, head_dim), v_scale)
    query = (
        torch.randn((rows, heads_q, head_dim), device=device, generator=generator) * 0.5
    ).to(torch.bfloat16)
    page_of = torch.randperm(total_pages, device=device, generator=generator).view(
        rows, pages_per_request
    )

    def paged(logical):
        cache = torch.empty(
            (total_pages, heads_kv, page_size, head_dim), dtype=fp8, device=device
        )
        cache[page_of.reshape(-1)] = (
            logical.view(rows, pages_per_request, page_size, heads_kv, head_dim)
            .permute(0, 1, 3, 2, 4)
            .reshape(total_pages, heads_kv, page_size, head_dim)
        )
        return cache

    lengths = torch.tensor(seq_lens, dtype=torch.int32, device=device)
    ids = torch.full((rows, block_topk), -1, dtype=torch.int32, device=device)
    for row, length in enumerate(seq_lens):
        chosen = torch.randperm(
            length // block_size, device=device, generator=generator
        )
        chosen = chosen[:block_topk]
        ids[row, : chosen.numel()] = chosen.int()
    return dict(
        heads_q=heads_q,
        heads_kv=heads_kv,
        head_dim=head_dim,
        block_size=block_size,
        block_topk=block_topk,
        page_size=page_size,
        context=context,
        k_logical=k_logical,
        v_logical=v_logical,
        query=query,
        k_cache=paged(k_logical),
        v_cache=paged(v_logical),
        block_table=page_of.to(torch.int32),
        seq_lens=lengths,
        ids=ids,
        k_scale=k_scale,
        v_scale=v_scale,
    )


def _bf16_q_fp8_kv_reference(case) -> torch.Tensor:
    """FP32 attention of every query head over its selected blocks and tail."""
    heads_q, heads_kv = case["heads_q"], case["heads_kv"]
    ratio = heads_q // heads_kv
    block_size, head_dim = case["block_size"], case["head_dim"]
    rows = case["query"].shape[0]
    expected = torch.zeros(
        (rows, heads_q, head_dim), dtype=torch.float32, device=case["query"].device
    )
    for row in range(rows):
        length = int(case["seq_lens"][row])
        if length <= 0:
            continue
        selected = case["ids"][row]
        selected = selected[selected >= 0].long()
        tokens = (
            selected[:, None] * block_size
            + torch.arange(block_size, device=selected.device)
        ).reshape(-1)
        tail = torch.arange(
            (length // block_size) * block_size, length, device=tokens.device
        )
        tokens = torch.cat((tokens, tail))
        for head in range(heads_kv):
            keys = case["k_logical"][row, tokens, head].float() * case["k_scale"]
            values = case["v_logical"][row, tokens, head].float() * case["v_scale"]
            queries = case["query"][row, head * ratio : (head + 1) * ratio].float()
            scores = queries @ keys.T * head_dim**-0.5
            expected[row, head * ratio : (head + 1) * ratio] = (
                scores.softmax(-1) @ values
            )
    return expected


def _plan_bf16_q_fp8_kv_wrapper(case, *, kv_dtype, k_cache, split_kv):
    rows = case["query"].shape[0]
    query = case["query"].view(rows, 1, 1, case["heads_q"], case["head_dim"])
    workspace = torch.empty(
        get_q_token_kv_block_sparse_workspace_size(
            query,
            k_cache,
            case["block_table"],
            block_topk=case["block_topk"],
            max_seq_len_kv=case["context"],
            out_dtype=torch.bfloat16,
            group_size=1,
            kv_block_size=case["block_size"],
            split_kv=split_kv,
        ),
        dtype=torch.uint8,
        device=query.device,
    )
    wrapper = QTokenKvBlockSparsePagedTSWrapper()
    wrapper.plan(
        rows,
        case["heads_q"],
        case["heads_kv"],
        case["head_dim"],
        case["block_size"],
        case["page_size"],
        case["block_topk"],
        case["context"],
        device=query.device,
        workspace_buffer=workspace,
        group_size=1,
        packed_query=False,
        split_kv=split_kv,
        q_dtype=torch.bfloat16,
        kv_dtype=kv_dtype,
        out_dtype=torch.bfloat16,
    )
    out = torch.empty_like(query, dtype=torch.bfloat16)
    return wrapper, workspace, query, out


_BF16_Q_FP8_KV_LENGTHS = [
    1,
    2,
    3,
    4,
    5,
    63,
    64,
    65,
    127,
    128,
    2047,
    2048,
    2049,
    2052,
    4096,
    8191,
    8192,
    3000,
]


@_REQUIRES_PRIMS_TS_ATTENTION
@pytest.mark.parametrize(
    ("heads_q", "heads_kv", "rows", "split_kv", "k_scale", "v_scale", "block_size"),
    (
        (3, 1, 4, True, 1.0, 1.0, 4),
        (3, 1, 18, True, 0.25, 2.0, 4),
        (3, 1, 18, False, 1.0, 1.0, 64),
        (3, 1, 64, False, 1.0, 1.0, 4),
        (6, 1, 18, True, 0.25, 2.0, 4),
        (12, 1, 18, True, 1.0, 1.0, 4),
        (24, 2, 18, True, 0.25, 2.0, 4),
        (24, 2, 64, False, 1.0, 1.0, 4),
        (64, 1, 8, True, 0.25, 2.0, 4),
    ),
)
def test_q_token_kv_block_sparse_bf16_q_fp8_kv_matches_upcast_reference(
    heads_q, heads_kv, rows, split_kv, k_scale, v_scale, block_size
):
    """BF16 Q over E4M3 K/V matches the BF16 route over the upcast cache.

    The kernel expands each raw E4M3 band exactly into BF16 (KeepsMmaAb band
    transform), so against the FP32 reference it carries the BF16 route's
    error. Against the BF16 route planned on ``k_cache.to(bfloat16)`` it is
    bit-identical where that route also takes Keeps (more than 16 Q rows per
    KV head) and otherwise, where that route takes Swaps, differs by BF16
    rounding of intermediate values, with or without split-KV. The head
    ratios run from 3 to 64 Q rows per KV head (the full Q64 tile) and the
    K/V fragments are 4 or 64 tokens (the latter leaves loader warps idle).
    Rows cover tail-only requests, exact block multiples, fewer blocks than
    the top-k budget (``-1`` padded ids) and full budgets; a CUDA graph
    replays the route on new queries, lengths and ids, and an inactive
    request (length 0) publishes a zero output like every inert QToken route.
    """
    lengths = [
        _BF16_Q_FP8_KV_LENGTHS[i % len(_BF16_Q_FP8_KV_LENGTHS)] for i in range(rows)
    ]
    if rows >= 64:
        lengths = [8191 - (i % 7) for i in range(rows)]
        lengths[: len(_BF16_Q_FP8_KV_LENGTHS)] = _BF16_Q_FP8_KV_LENGTHS
    case = _bf16_q_fp8_kv_case(
        heads_q=heads_q,
        heads_kv=heads_kv,
        seq_lens=lengths,
        k_scale=k_scale,
        v_scale=v_scale,
        seed=rows * 131 + heads_q,
        block_size=block_size,
    )
    head_dim = case["head_dim"]
    sm_scale = head_dim**-0.5 * k_scale
    expected = _bf16_q_fp8_kv_reference(case)

    wrapper, _, query, out = _plan_bf16_q_fp8_kv_wrapper(
        case, kv_dtype=torch.float8_e4m3fn, k_cache=case["k_cache"], split_kv=split_kv
    )
    caches = (case["k_cache"], case["v_cache"])
    args = (query, caches, case["block_table"], case["ids"])
    wrapper.run(
        args[0],
        args[1],
        args[2],
        args[3],
        seq_lens=case["seq_lens"],
        sm_scale=sm_scale,
        v_scale=v_scale,
        out=out,
    )
    torch.cuda.synchronize()
    actual = out.view(rows, heads_q, head_dim).float()
    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)

    # The BF16 route over the exactly upcast cache is the numerics contract.
    k_up, v_up = case["k_cache"].to(torch.bfloat16), case["v_cache"].to(torch.bfloat16)
    bf16_wrapper, _, bf16_query, bf16_out = _plan_bf16_q_fp8_kv_wrapper(
        case, kv_dtype=torch.bfloat16, k_cache=k_up, split_kv=split_kv
    )
    bf16_wrapper.run(
        bf16_query,
        (k_up, v_up),
        case["block_table"],
        case["ids"],
        seq_lens=case["seq_lens"],
        sm_scale=sm_scale,
        out=bf16_out,
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(
        actual,
        bf16_out.view(rows, heads_q, head_dim).float() * v_scale,
        atol=1e-2,
        rtol=1e-2,
    )

    # Graph replay follows new queries, lengths and ids; an inactive request
    # publishes a zero output.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        wrapper.run(
            args[0],
            args[1],
            args[2],
            args[3],
            seq_lens=case["seq_lens"],
            sm_scale=sm_scale,
            v_scale=v_scale,
            out=out,
        )
    generator = torch.Generator(device="cuda").manual_seed(rows + 7)
    case["query"].copy_(
        (torch.randn(case["query"].shape, device="cuda", generator=generator) * 0.5).to(
            torch.bfloat16
        )
    )
    new_lengths = [min(length + 1, case["context"]) for length in lengths]
    new_lengths[0] = 0
    case["seq_lens"].copy_(torch.tensor(new_lengths, dtype=torch.int32, device="cuda"))
    case["ids"].fill_(-1)
    for row, length in enumerate(new_lengths):
        # Only completed blocks are selectable; a request shorter than one
        # block (or inactive) keeps every id at -1 and is tail-only.
        chosen = torch.randperm(
            length // case["block_size"], device="cuda", generator=generator
        )
        chosen = chosen[: case["block_topk"]]
        case["ids"][row, : chosen.numel()] = chosen.int()
    out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    replayed = out.view(rows, heads_q, head_dim).float()
    expected = _bf16_q_fp8_kv_reference(case)
    assert torch.count_nonzero(replayed[0]).item() == 0
    torch.testing.assert_close(replayed[1:], expected[1:], atol=2e-2, rtol=2e-2)


@_REQUIRES_PRIMS_TS_ATTENTION
def test_q_token_kv_block_sparse_fp8_kv_rejects_scale_factors_and_fp16_query():
    """E4M3 K/V carry per-tensor scales through sm_scale/v_scale only, with BF16 Q."""
    case = _bf16_q_fp8_kv_case(
        heads_q=3, heads_kv=1, seq_lens=[2051, 35], k_scale=1.0, v_scale=1.0, seed=3
    )
    wrapper, _, query, out = _plan_bf16_q_fp8_kv_wrapper(
        case, kv_dtype=torch.float8_e4m3fn, k_cache=case["k_cache"], split_kv=True
    )
    scales = torch.ones(
        (*case["k_cache"].shape[:3], case["head_dim"] // 16),
        dtype=torch.float8_e4m3fn,
        device="cuda",
    )
    with pytest.raises(
        ValueError, match="kv_scale_factors are accepted only with packed NVFP4"
    ):
        wrapper.run(
            query,
            (case["k_cache"], case["v_cache"]),
            case["block_table"],
            case["ids"],
            seq_lens=case["seq_lens"],
            out=out,
            kv_scale_factors=(scales, scales),
        )
    with pytest.raises(ValueError, match="BF16 Q with FP8 E4M3 K/V"):
        get_q_token_kv_block_sparse_workspace_size(
            query.to(torch.float16),
            case["k_cache"],
            case["block_table"],
            block_topk=case["block_topk"],
            max_seq_len_kv=case["context"],
            out_dtype=torch.float16,
            group_size=1,
            kv_block_size=case["block_size"],
            split_kv=True,
        )


def _global_scale_qtoken_case(
    scales, *, group_size=1, packed=False, split_kv=False, dtype=torch.bfloat16
):
    generator = torch.Generator(device="cuda").manual_seed(42)
    rows = 2 if packed else group_size
    shape = (rows, 8, 128) if packed else (1, 1, rows, 8, 128)
    q = (torch.randn(shape, device="cuda", generator=generator) * 0.5).to(dtype)
    k = (torch.randn((2, 1, 16, 128), device="cuda", generator=generator) * 0.5).to(
        dtype
    )
    v = torch.randn(k.shape, device="cuda", generator=generator).to(dtype)
    table = torch.tensor([[0, 1]], dtype=torch.int32, device="cuda")
    blocks = (
        torch.arange(4, dtype=torch.int32, device="cuda").expand(rows, 4).contiguous()
    )
    requests = torch.zeros(rows, dtype=torch.int32, device="cuda")
    positions = torch.arange(15, 15 + rows, dtype=torch.int64, device="cuda")
    offsets = (
        torch.arange(rows + 1, dtype=torch.int32, device="cuda") if packed else None
    )
    out = torch.empty_like(q, dtype=torch.bfloat16)
    workspace = torch.empty(
        get_q_token_kv_block_sparse_workspace_size(
            q,
            k,
            table,
            block_topk=4,
            group_size=group_size,
            max_seq_len_kv=32,
            out_dtype=out.dtype,
            split_kv=split_kv,
            qo_indptr=offsets,
        ),
        dtype=torch.uint8,
        device="cuda",
    )
    wrapper = QTokenKvBlockSparsePagedTSWrapper()
    wrapper.plan(
        rows if packed else 1,
        8,
        1,
        128,
        4,
        16,
        4,
        32,
        device=q.device,
        workspace_buffer=workspace,
        group_size=group_size,
        packed_query=packed,
        split_kv=split_kv,
        q_dtype=dtype,
        out_dtype=out.dtype,
        sm_scale=scales[0],
        v_scale=scales[1],
    )

    def run(**kwargs):
        wrapper.run(
            q,
            (k, v),
            table,
            blocks,
            requests,
            positions,
            qo_indptr=offsets,
            out=out,
            **kwargs,
        )

    def check(sm_scale, output_scale):
        for row in range(rows):
            length = 16 + row
            keys = k[:, 0].reshape(-1, 128)[:length].float()
            vals = v[:, 0].reshape(-1, 128)[:length].float()
            scores = q.reshape(rows, 8, 128)[row].float() @ keys.T
            if dtype == torch.float8_e4m3fn:
                # One tile: round P to E4M3 while retaining the FP32 denominator.
                scale = torch.tensor(sm_scale * math.log2(math.e), device="cuda")
                maximum = scores.amax(-1, keepdim=True)
                bias = torch.addcmul(
                    torch.full_like(maximum, math.log2(448.0)), maximum, -scale
                )
                probabilities = torch.addcmul(bias, scores, scale).exp2()
                weights = probabilities.to(dtype).float() / probabilities.sum(
                    -1, keepdim=True
                )
                expected = weights @ vals * output_scale
                torch.testing.assert_close(
                    out.reshape(rows, 8, 128)[row].float(),
                    expected,
                    atol=0.01,
                    rtol=0.03,
                )
            else:
                expected = (scores * sm_scale).softmax(-1) @ vals * output_scale
                torch.testing.assert_close(
                    out.reshape(rows, 8, 128)[row].float(),
                    expected,
                    atol=0.02,
                    rtol=0.05,
                )

    return wrapper, run, check, offsets, out


@_REQUIRES_PRIMS_TS_ATTENTION
def test_qtoken_global_scales_graph_replay():
    scale = torch.tensor(0.125, device="cuda")
    _, run, check, _, _ = _global_scale_qtoken_case(
        (scale, 0.75),
        group_size=4,
        dtype=torch.float8_e4m3fn,
    )
    run()
    check(0.125, 0.75)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    scale.fill_(0.1875)
    graph.replay()
    check(0.1875, 0.75)
    run(sm_scale=torch.tensor([0.0625], device="cuda"))
    check(0.0625, 0.75)
    run()
    check(0.1875, 0.75)


@_REQUIRES_PRIMS_TS_ATTENTION
@pytest.mark.parametrize("updated_scale", (0, 1), ids=("qk", "v"))
def test_qtoken_persistent_direct_q1_pdl_scales(updated_scale):
    from tests.utils.test_helpers.pdl import late_store

    values = (0.125, 0.75)
    scales = tuple(torch.tensor(value, device="cuda") for value in values)
    wrapper, run, check, _, _ = _global_scale_qtoken_case(scales)
    run()
    check(*values)
    assert wrapper.prepared_plan.attention_plan.direct_q1_inputs
    assert wrapper.prepared_plan.attention_plan.compiled_reducer is None
    scale = scales[updated_scale]
    changed = list(values)
    changed[updated_scale] *= 1.5
    late_store(scale, changed[updated_scale])
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        late_store(scale, changed[updated_scale])
        run()
    for _ in range(2):
        scale.fill_(changed[updated_scale] * 4)
        graph.replay()
        check(*changed)


@_REQUIRES_PRIMS_TS_ATTENTION
def test_qtoken_direct_q1_pdl_query_offsets():
    from tests.utils.test_helpers.pdl import late_store

    wrapper, run, check, offsets, out = _global_scale_qtoken_case(
        (0.125, 0.75),
        packed=True,
        split_kv=True,
    )
    run()
    check(0.125, 0.75)
    assert wrapper.prepared_plan.attention_plan.direct_q1_inputs
    late_store(offsets[2:], 2)
    torch.cuda.synchronize()

    def produce_and_run():
        late_store(offsets[2:], 2)
        run()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        produce_and_run()
    for execute in (produce_and_run, graph.replay):
        # A stale offset makes the second route empty, so an early read prunes it.
        offsets[2:].fill_(1)
        out.fill_(torch.nan)
        execute()
        check(0.125, 0.75)


@_REQUIRES_PRIMS_TS_ATTENTION
def test_nvfp4_prims_split_cap_and_non_nvfp4_policy() -> None:
    """Verify NVFP4 prims >32-split rejection/cap and non-NVFP4 policy isolation."""
    from dataclasses import replace

    import cutlass

    from flashinfer.attention.prims_ts.variants.decode.kernel.config import (
        FmhaDecodeConfig,
    )
    from flashinfer.attention.prims_ts.variants.decode.kernel.device.kv_transform import (
        has_direct_bf16_fp4_fp8_cvt,
    )
    from flashinfer.attention.prims_ts.variants.decode.launch import (
        make_decode_compile_spec,
        resolve_decode_launch_spec,
        uses_nvfp4_prims_scratch,
    )
    from flashinfer.attention.prims_ts.variants.q_token_kv_block_sparse_metadata.prims import (
        supports_nvfp4_prims,
    )

    device_index = torch.cuda.current_device()
    # 1. Non-NVFP4 BF16-Q QToken plans must keep their resolved split count and
    # must NOT inherit the NVFP4 runtime_split_kv=True / splits_kv=32 pin.
    bf16_kv_spec = resolve_decode_launch_spec(
        batch_size=2,
        num_qo_heads=16,
        num_kv_heads=1,
        head_dim=256,
        page_size=4,
        max_kv_len=4096,
        seq_len_q=4,
        q_dtype_key="bfloat16",
        k_dtype_key="bfloat16",
        v_dtype_key="bfloat16",
        out_dtype_key="bfloat16",
        kv_layout="HND",
        mask_type="causal",
        packed_query=True,
        window_left=-1,
        storage_page_size=16,
        device_index=device_index,
        use_q_token_kv_block_sparse_route=True,
        use_pdl=False,
        split_kv=True,
        share_pattern_across_kv_heads=True,
    )
    assert not bf16_kv_spec.config.runtime_split_kv
    assert bf16_kv_spec.config.splits_kv == bf16_kv_spec.requested_splits

    # 2. NVFP4-KV QToken split plan: pinned runtime path caps requested_splits <= 32,
    # non-NVFP4 K/V dtypes (e.g. FP8 K/V) are excluded from uses_nvfp4_prims_scratch,
    # and any non-pinned config with splits_kv > 32 is rejected by supports_nvfp4_prims.
    nvfp4_spec = resolve_decode_launch_spec(
        batch_size=1,
        num_qo_heads=16,
        num_kv_heads=1,
        head_dim=256,
        page_size=4,
        max_kv_len=65536,
        seq_len_q=4,
        q_dtype_key="bfloat16",
        k_dtype_key="float4_e2m1fn",
        v_dtype_key="float4_e2m1fn",
        out_dtype_key="bfloat16",
        kv_layout="HND",
        mask_type="causal",
        packed_query=True,
        window_left=-1,
        storage_page_size=16,
        device_index=device_index,
        use_q_token_kv_block_sparse_route=True,
        use_pdl=False,
        split_kv=True,
        share_pattern_across_kv_heads=True,
    )
    assert not uses_nvfp4_prims_scratch(
        replace(
            nvfp4_spec.config,
            k_dtype=cutlass.Float8E4M3FN,
            v_dtype=cutlass.Float8E4M3FN,
        ),
        256,
    )
    if nvfp4_spec.config.use_split_kv and has_direct_bf16_fp4_fp8_cvt():
        assert nvfp4_spec.config.runtime_split_kv
        assert nvfp4_spec.requested_splits is not None
        assert nvfp4_spec.requested_splits <= 32
        assert nvfp4_spec.config.splits_kv <= 32

    def make_fixed_split_compile(fanout: int):
        fixed_cfg = replace(
            nvfp4_spec.config,
            use_split_kv=True,
            use_persistent_scheduler=False,
            use_cluster_smem_reduction=False,
            use_separate_reduction_kernel=True,
            splits_kv=fanout,
            max_splits_kv=fanout,
            runtime_split_kv=False,
            use_nvfp4_interleaved_kv=True,
        )
        fixed_spec = replace(nvfp4_spec, config=fixed_cfg, requested_splits=fanout)
        fixed_compile = make_decode_compile_spec(
            fixed_spec,
            device_index=device_index,
            num_qo_heads=16,
            num_kv_heads=1,
            head_dim=256,
            page_size=4,
            q_dtype_key="bfloat16",
            k_dtype_key="float4_e2m1fn",
            v_dtype_key="float4_e2m1fn",
            out_dtype_key="bfloat16",
            q_token_sparse_block_size=4,
            kv_cache_layout="HND",
        )
        return fixed_compile, FmhaDecodeConfig(**dict(fixed_compile.config_items))

    at_cap_compile, at_cap_cfg = make_fixed_split_compile(32)
    over_cap_compile, over_cap_cfg = make_fixed_split_compile(40)
    if has_direct_bf16_fp4_fp8_cvt():
        # Positive control: exact same fixture is accepted at 32 fixed splits,
        # isolating the 32-split ceiling when fanout increases to 40.
        assert supports_nvfp4_prims(at_cap_compile, at_cap_cfg)
        assert not supports_nvfp4_prims(over_cap_compile, over_cap_cfg)
    else:
        assert not supports_nvfp4_prims(at_cap_compile, at_cap_cfg)
        assert not supports_nvfp4_prims(over_cap_compile, over_cap_cfg)

    # 3. Water-filling split-KV scratch scales with device SM count (e.g. 212-SM
    # Rubin / SM107 with 64 NVFP4 G4 routes and 17 KV128 tiles -> 192 slots).
    from unittest.mock import patch

    with (
        patch(
            "flashinfer.attention.prims_ts.variants.decode.launch.get_device_sm_count",
            return_value=212,
        ),
        patch(
            "flashinfer.attention.prims_ts.variants.decode.kernel.config."
            "get_max_active_clusters_for_cluster_size",
            return_value=212,
        ),
    ):
        wf_212_spec = resolve_decode_launch_spec(
            batch_size=64,
            num_qo_heads=16,
            num_kv_heads=1,
            head_dim=256,
            page_size=4,
            max_kv_len=17 * 128,
            seq_len_q=4,
            q_dtype_key="bfloat16",
            k_dtype_key="float4_e2m1fn",
            v_dtype_key="float4_e2m1fn",
            out_dtype_key="bfloat16",
            kv_layout="HND",
            mask_type="causal",
            packed_query=True,
            window_left=-1,
            storage_page_size=16,
            device_index=device_index,
            use_q_token_kv_block_sparse_route=True,
            use_pdl=False,
            split_kv=True,
            share_pattern_across_kv_heads=True,
        )
    if wf_212_spec.config.use_split_kv and has_direct_bf16_fp4_fp8_cvt():
        assert wf_212_spec.scratch_shapes[0][0] >= 212
        assert wf_212_spec.scratch_shapes[1][0] >= 212


@_REQUIRES_PRIMS_TS_ATTENTION
@pytest.mark.parametrize(
    (
        "case_name",
        "heads_q_per_kv",
        "num_kv_heads",
        "fixed_seqlens",
        "split_kv",
        "threshold",
    ),
    (
        ("fixed-seqlens-g1", 16, 2, True, True, None),
        ("fixed-seqlens-g1-t16", 16, 2, True, True, 16.0),
        ("packed-g1-h32-split", 32, 1, False, True, None),
        ("packed-g1-h12-split", 12, 1, False, True, None),
    ),
    ids=(
        "fixed-seqlens-g1",
        "fixed-seqlens-g1-t16",
        "packed-g1-h32-split",
        "packed-g1-h12-split",
    ),
)
def test_nvfp4_prims_direct_q1_fixed_seqlens_and_wide_head_groups(
    case_name: str,
    heads_q_per_kv: int,
    num_kv_heads: int,
    fixed_seqlens: bool,
    split_kv: bool,
    threshold: float | None,
) -> None:
    """Validate direct-G1 NVFP4 fixed-seqlens, 32-head Q64, and 12-head DSMEM split reduction."""
    _ = case_name
    head_dim = 256
    block_size = 4
    page_size = 16
    block_topk = 256
    num_requests = 4 if fixed_seqlens else 2
    num_pages = 256
    num_qo_heads = heads_q_per_kv * num_kv_heads
    generator = torch.Generator(device="cuda").manual_seed(2031)

    shape = (num_pages, num_kv_heads, page_size)
    payload = [
        torch.randint(
            0, 256, (*shape, head_dim // 2), generator=generator, device="cuda"
        ).to(torch.uint8)
        for _ in range(2)
    ]
    scales = [
        (torch.rand((*shape, head_dim // 16), generator=generator, device="cuda") / 2)
        .add(0.05)
        .to(torch.float8_e4m3fn)
        for _ in range(2)
    ]
    caches = tuple(
        torch.cat((data, scale.view(torch.uint8)), dim=-1).contiguous()
        for data, scale in zip(payload, scales, strict=True)
    )
    table = (
        torch.randperm(num_pages, generator=generator, device="cuda")
        .to(torch.int32)
        .repeat(num_requests, 1)
    )
    kv_lengths = torch.tensor(
        [1029 + 17 * r for r in range(num_requests)], dtype=torch.int64, device="cuda"
    )
    blocks = torch.arange(block_topk, dtype=torch.int32, device="cuda").repeat(
        num_requests, 1
    )
    query = torch.randn(
        (num_requests, num_qo_heads, head_dim),
        generator=generator,
        device="cuda",
        dtype=torch.bfloat16,
    )
    max_seq_len_kv = num_pages * page_size

    if fixed_seqlens:
        run_query = query.view(num_requests, 1, 1, num_qo_heads, head_dim)
        qo_indptr = None
        token_to_request = None
        query_positions = None
        seq_lens = kv_lengths
    else:
        run_query = query
        qo_indptr = torch.arange(num_requests + 1, dtype=torch.int32, device="cuda")
        token_to_request = torch.arange(num_requests, dtype=torch.int32, device="cuda")
        query_positions = kv_lengths - 1
        seq_lens = None

    output = torch.empty(run_query.shape, dtype=torch.bfloat16, device="cuda")
    workspace = torch.zeros(
        get_q_token_kv_block_sparse_workspace_size(
            run_query,
            caches[0],
            table,
            block_topk=block_topk,
            max_seq_len_kv=max_seq_len_kv,
            out_dtype=output.dtype,
            qo_indptr=qo_indptr,
            group_size=1,
            kv_block_size=block_size,
            split_kv=split_kv,
        ),
        dtype=torch.uint8,
        device="cuda",
    )
    q_token_kv_block_sparse_attention_with_paged_kv_cache(
        run_query,
        caches,
        table,
        blocks,
        token_to_request,
        query_positions,
        workspace,
        max_seq_len_kv=max_seq_len_kv,
        group_size=1,
        kv_block_size=block_size,
        out=output,
        qo_indptr=qo_indptr,
        seq_lens=seq_lens,
        split_kv=split_kv,
        tuning=None
        if threshold is None
        else AttentionTuning(softmax_rescale_threshold_log2=threshold),
    )

    keys, values = (
        dequantize_nvfp4_reference(data, scale)
        for data, scale in zip(payload, scales, strict=True)
    )
    out_flat = output.reshape(num_requests, num_qo_heads, head_dim)
    for req in range(num_requests):
        visible = int(kv_lengths[req])
        selected = blocks[req, : min(visible // block_size, block_topk)].long()
        token_ids = (
            selected[:, None] * block_size + torch.arange(block_size, device="cuda")
        ).flatten()
        if visible % block_size:
            token_ids = torch.cat(
                (
                    token_ids,
                    torch.arange(
                        visible - visible % block_size, visible, device="cuda"
                    ),
                )
            )
        pages = table[req, token_ids // page_size].long()
        slots = token_ids % page_size
        for kv_head in range(num_kv_heads):
            heads = slice(kv_head * heads_q_per_kv, (kv_head + 1) * heads_q_per_kv)
            scores = query[req, heads].float() @ keys[pages, kv_head, slots].T
            probs = torch.softmax(scores * (head_dim**-0.5), dim=-1)
            expected = (probs @ values[pages, kv_head, slots]).to(torch.bfloat16)
            torch.testing.assert_close(
                out_flat[req, heads].float(),
                expected.float(),
                atol=2e-2,
                rtol=2e-2,
            )


@_REQUIRES_PRIMS_TS_ATTENTION
@pytest.mark.parametrize("split_kv", (False, True), ids=("unsplit", "split"))
def test_nvfp4_prims_direct_q1_invalid_and_empty_routes(split_kv: bool) -> None:
    """Validate direct-G1 NVFP4 bounds checks for empty routes, OOB requests, and Int64 positions."""
    head_dim = 256
    block_size = 4
    page_size = 16
    block_topk = 64
    heads_q_per_kv = 16
    num_kv_heads = 1
    num_pages = 128
    num_requests = 2
    max_seq_len_kv = num_pages * page_size
    generator = torch.Generator(device="cuda").manual_seed(2032)

    shape = (num_pages, num_kv_heads, page_size)
    payload = [
        torch.randint(
            0, 256, (*shape, head_dim // 2), generator=generator, device="cuda"
        ).to(torch.uint8)
        for _ in range(2)
    ]
    scales = [
        (torch.rand((*shape, head_dim // 16), generator=generator, device="cuda") / 2)
        .add(0.05)
        .to(torch.float8_e4m3fn)
        for _ in range(2)
    ]
    caches = tuple(
        torch.cat((data, scale.view(torch.uint8)), dim=-1).contiguous()
        for data, scale in zip(payload, scales, strict=True)
    )
    table = (
        torch.randperm(num_pages, generator=generator, device="cuda")
        .to(torch.int32)
        .repeat(num_requests, 1)
    )
    # 4 routes over 4 packed query rows:
    #   route 0 -> row 0 (valid)
    #   route 1 -> empty [1, 1) (inactive route; must not touch row 3 sentinel)
    #   route 2 -> row 1 (OOB token_to_request == num_requests -> zero output)
    #   route 3 -> row 2 (Int64 position == (1 << 32) + 5 >= model_len -> zero output)
    query = torch.randn(
        (4, heads_q_per_kv, head_dim),
        generator=generator,
        device="cuda",
        dtype=torch.bfloat16,
    )
    qo_indptr = torch.tensor([0, 1, 1, 2, 3], dtype=torch.int32, device="cuda")
    token_to_request = torch.tensor(
        [0, num_requests, 1, 0], dtype=torch.int32, device="cuda"
    )
    query_positions = torch.tensor(
        [515, 515, (1 << 32) + 5, 515], dtype=torch.int64, device="cuda"
    )
    blocks = torch.arange(block_topk, dtype=torch.int32, device="cuda").repeat(4, 1)
    output = torch.full_like(query, float("nan"))
    workspace = torch.zeros(
        get_q_token_kv_block_sparse_workspace_size(
            query,
            caches[0],
            table,
            block_topk=block_topk,
            max_seq_len_kv=max_seq_len_kv,
            out_dtype=output.dtype,
            qo_indptr=qo_indptr,
            group_size=1,
            kv_block_size=block_size,
            split_kv=split_kv,
        ),
        dtype=torch.uint8,
        device="cuda",
    )
    q_token_kv_block_sparse_attention_with_paged_kv_cache(
        query,
        caches,
        table,
        blocks,
        token_to_request,
        query_positions,
        workspace,
        max_seq_len_kv=max_seq_len_kv,
        group_size=1,
        kv_block_size=block_size,
        out=output,
        qo_indptr=qo_indptr,
        split_kv=split_kv,
    )

    keys, values = (
        dequantize_nvfp4_reference(data, scale)
        for data, scale in zip(payload, scales, strict=True)
    )
    visible = 516
    selected = blocks[0, : min(visible // block_size, block_topk)].long()
    token_ids = (
        selected[:, None] * block_size + torch.arange(block_size, device="cuda")
    ).flatten()
    pages = table[0, token_ids // page_size].long()
    slots = token_ids % page_size
    scores = query[0].float() @ keys[pages, 0, slots].T
    expected0 = (
        torch.softmax(scores * (head_dim**-0.5), dim=-1) @ values[pages, 0, slots]
    ).to(torch.bfloat16)
    torch.testing.assert_close(
        output[0].float(), expected0.float(), atol=2e-2, rtol=2e-2
    )
    torch.testing.assert_close(output[1], torch.zeros_like(output[1]))
    torch.testing.assert_close(output[2], torch.zeros_like(output[2]))
    assert torch.isnan(output[3]).all()


@_REQUIRES_PRIMS_TS_ATTENTION
def test_nvfp4_prims_direct_q1_fixed_query_len_cache_reuse() -> None:
    """Validate fixed-G1 seq_lens reuse across (B, Nq) = (2, 1) then (1, 2) sharing one cache key."""
    head_dim = 256
    block_size = 4
    page_size = 16
    block_topk = 64
    heads_q_per_kv = 16
    num_kv_heads = 1
    num_pages = 128
    max_seq_len_kv = num_pages * page_size
    generator = torch.Generator(device="cuda").manual_seed(2033)

    shape = (num_pages, num_kv_heads, page_size)
    payload = [
        torch.randint(
            0, 256, (*shape, head_dim // 2), generator=generator, device="cuda"
        ).to(torch.uint8)
        for _ in range(2)
    ]
    scales = [
        (torch.rand((*shape, head_dim // 16), generator=generator, device="cuda") / 2)
        .add(0.05)
        .to(torch.float8_e4m3fn)
        for _ in range(2)
    ]
    caches = tuple(
        torch.cat((data, scale.view(torch.uint8)), dim=-1).contiguous()
        for data, scale in zip(payload, scales, strict=True)
    )
    keys, values = (
        dequantize_nvfp4_reference(data, scale)
        for data, scale in zip(payload, scales, strict=True)
    )

    # First populate the compiled cache with (B=2, Nq=1), then immediately run
    # (B=1, Nq=2) which shares the exact same DirectQ1CompileSpec cache key.
    for batch_size, fixed_q_len, kv_lens in (
        (2, 1, [1029, 1046]),
        (1, 2, [1029]),
    ):
        total_q = batch_size * fixed_q_len
        table = (
            torch.randperm(num_pages, generator=generator, device="cuda")
            .to(torch.int32)
            .repeat(batch_size, 1)
        )
        seq_lens = torch.tensor(kv_lens, dtype=torch.int64, device="cuda")
        blocks = torch.arange(block_topk, dtype=torch.int32, device="cuda").repeat(
            total_q, 1
        )
        query = torch.randn(
            (batch_size, fixed_q_len, 1, heads_q_per_kv, head_dim),
            generator=generator,
            device="cuda",
            dtype=torch.bfloat16,
        )
        output = torch.empty_like(query)
        workspace = torch.zeros(
            get_q_token_kv_block_sparse_workspace_size(
                query,
                caches[0],
                table,
                block_topk=block_topk,
                max_seq_len_kv=max_seq_len_kv,
                out_dtype=output.dtype,
                group_size=1,
                kv_block_size=block_size,
                split_kv=True,
            ),
            dtype=torch.uint8,
            device="cuda",
        )
        q_token_kv_block_sparse_attention_with_paged_kv_cache(
            query,
            caches,
            table,
            blocks,
            None,
            None,
            workspace,
            max_seq_len_kv=max_seq_len_kv,
            group_size=1,
            kv_block_size=block_size,
            out=output,
            seq_lens=seq_lens,
            split_kv=True,
        )
        out_flat = output.reshape(total_q, heads_q_per_kv, head_dim)
        q_flat = query.reshape(total_q, heads_q_per_kv, head_dim)
        for row in range(total_q):
            req = row // fixed_q_len
            tok_in_req = row % fixed_q_len
            visible = kv_lens[req] - fixed_q_len + tok_in_req + 1
            selected = blocks[row, : min(visible // block_size, block_topk)].long()
            token_ids = (
                selected[:, None] * block_size + torch.arange(block_size, device="cuda")
            ).flatten()
            if visible % block_size:
                token_ids = torch.cat(
                    (
                        token_ids,
                        torch.arange(
                            visible - visible % block_size, visible, device="cuda"
                        ),
                    )
                )
            pages = table[req, token_ids // page_size].long()
            slots = token_ids % page_size
            scores = q_flat[row].float() @ keys[pages, 0, slots].T
            expected = (
                torch.softmax(scores * (head_dim**-0.5), dim=-1)
                @ values[pages, 0, slots]
            ).to(torch.bfloat16)
            torch.testing.assert_close(
                out_flat[row].float(),
                expected.float(),
                atol=2e-2,
                rtol=2e-2,
            )


def test_q_token_kv_block_sparse_workspace_size_scalar_overload_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scalar and tensor overloads reject mixed/incomplete calls and match arguments."""
    from types import SimpleNamespace

    from flashinfer.attention.prims_ts.variants import (
        q_token_kv_block_sparse_metadata as q_token_pkg,
    )

    recorded: list[tuple[str, tuple[object, ...], dict[str, object]]] = []

    def fake_from_scalars(*args, **kwargs):
        recorded.append(("scalar", args, kwargs))
        return SimpleNamespace(total_bytes=4096)

    def fake_from_tensors(*args, **kwargs):
        recorded.append(("tensor", args, kwargs))
        return SimpleNamespace(total_bytes=2048)

    monkeypatch.setattr(
        q_token_pkg, "get_workspace_layout_from_scalars", fake_from_scalars
    )
    monkeypatch.setattr(
        q_token_pkg, "get_workspace_layout_from_tensors", fake_from_tensors
    )

    # Positional and keyword scalar forms dispatch to get_workspace_layout_from_scalars.
    assert (
        get_q_token_kv_block_sparse_workspace_size(
            4,
            16,
            2,
            256,
            16,
            block_topk=8,
            max_seq_len_kv=1024,
            q_dtype=torch.bfloat16,
            kv_dtype=torch.uint8,
            out_dtype=torch.bfloat16,
            packed_query=True,
            group_size=4,
            split_kv=False,
        )
        == 4096
    )
    assert (
        get_q_token_kv_block_sparse_workspace_size(
            batch_size=4,
            num_qo_heads=16,
            num_kv_heads=2,
            head_dim=256,
            page_size=16,
            block_topk=8,
            max_seq_len_kv=1024,
            q_dtype=torch.bfloat16,
            kv_dtype=torch.uint8,
            out_dtype=torch.bfloat16,
            packed_query=True,
            group_size=4,
            split_kv=False,
        )
        == 4096
    )
    assert recorded[0] == recorded[1]

    dummy = torch.empty(1)
    assert (
        get_q_token_kv_block_sparse_workspace_size(
            dummy, dummy, dummy, block_topk=8, max_seq_len_kv=1024
        )
        == 2048
    )
    assert (
        get_q_token_kv_block_sparse_workspace_size(
            q=dummy, k_cache=dummy, block_table=dummy, block_topk=8, max_seq_len_kv=1024
        )
        == 2048
    )
    assert recorded[2] == recorded[3]

    with pytest.raises(TypeError, match="cannot mix tensor and scalar"):
        get_q_token_kv_block_sparse_workspace_size(
            dummy,
            dummy,
            dummy,
            block_topk=8,
            max_seq_len_kv=1024,
            q_dtype=torch.bfloat16,
        )
    with pytest.raises(TypeError, match="cannot mix tensor and scalar"):
        get_q_token_kv_block_sparse_workspace_size(
            4, 16, 2, 256, 16, block_topk=8, max_seq_len_kv=1024, qo_indptr=dummy
        )
    with pytest.raises(TypeError, match="missing required scalar"):
        get_q_token_kv_block_sparse_workspace_size(
            batch_size=4, num_qo_heads=16, block_topk=8, max_seq_len_kv=1024
        )
    with pytest.raises(TypeError, match="multiple values"):
        get_q_token_kv_block_sparse_workspace_size(
            4, 16, 2, 256, 16, batch_size=4, block_topk=8, max_seq_len_kv=1024
        )
    with pytest.raises(TypeError, match="requires either"):
        get_q_token_kv_block_sparse_workspace_size(block_topk=8, max_seq_len_kv=1024)

    with pytest.raises(TypeError, match="split_kv must be a bool or None"):
        get_q_token_kv_block_sparse_max_workspace_size(
            64,
            8,
            16,
            2,
            128,
            16,
            block_topk=8,
            max_seq_len_kv=256,
            split_kv="yes",  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="group_sizes must be non-empty"):
        get_q_token_kv_block_sparse_max_workspace_size(
            64,
            8,
            16,
            2,
            128,
            16,
            block_topk=8,
            max_seq_len_kv=256,
            group_sizes=(),
        )


@_REQUIRES_PRIMS_TS_ATTENTION
def test_q_token_kv_block_sparse_scalar_max_workspace_and_shared_tail() -> None:
    """Scalar sizing matches tensor sizing; max_workspace_size bounds all plans
    and anchors every plan's tail control state to identical shared-buffer bytes."""
    device = torch.device("cuda", torch.cuda.current_device())
    num_qo_heads, num_kv_heads, head_dim = 16, 2, 256
    page_size, kv_block_size, block_topk, max_seq_len_kv = 16, 4, 16, 4096
    max_num_tokens, max_num_requests = 128, 32

    for q_dtype, kv_dtype, out_dtype in (
        (torch.bfloat16, torch.bfloat16, torch.bfloat16),
        (torch.float8_e4m3fn, torch.float8_e4m3fn, torch.bfloat16),
        (torch.bfloat16, torch.uint8, torch.bfloat16),
    ):
        cache_dim = (
            head_dim // 2 + head_dim // 16 if kv_dtype == torch.uint8 else head_dim
        )
        k_stub = torch.empty(1, dtype=kv_dtype, device=device).expand(
            1, num_kv_heads, page_size, cache_dim
        )
        table_stub = torch.empty(1, dtype=torch.int32, device=device).expand(
            1, max_seq_len_kv // page_size
        )

        # Packed & fixed scalar sizing must match tensor sizing byte-for-byte.
        for packed_query, group_size, routes, split_kv in (
            (True, 1, 8, True),
            (True, 8, 16, False),
            (False, 4, 8, True),
        ):
            if packed_query:
                q_stub = torch.empty(1, dtype=q_dtype, device=device).expand(
                    routes * group_size, num_qo_heads, head_dim
                )
                qo_indptr = torch.empty(routes + 1, dtype=torch.int32, device=device)
            else:
                q_stub = torch.empty(1, dtype=q_dtype, device=device).expand(
                    routes, 1, group_size, num_qo_heads, head_dim
                )
                qo_indptr = None
            tensor_bytes = get_q_token_kv_block_sparse_workspace_size(
                q_stub,
                k_stub,
                table_stub,
                block_topk=block_topk,
                max_seq_len_kv=max_seq_len_kv,
                out_dtype=out_dtype,
                qo_indptr=qo_indptr,
                group_size=group_size,
                kv_block_size=kv_block_size,
                split_kv=split_kv,
            )
            scalar_bytes = get_q_token_kv_block_sparse_workspace_size(
                routes,
                num_qo_heads,
                num_kv_heads,
                head_dim,
                page_size,
                block_topk=block_topk,
                max_seq_len_kv=max_seq_len_kv,
                device=device,
                q_dtype=q_dtype,
                kv_dtype=kv_dtype,
                out_dtype=out_dtype,
                packed_query=packed_query,
                group_size=group_size,
                kv_block_size=kv_block_size,
                split_kv=split_kv,
            )
            assert scalar_bytes == tensor_bytes

        max_bytes = get_q_token_kv_block_sparse_max_workspace_size(
            max_num_tokens,
            max_num_requests,
            num_qo_heads,
            num_kv_heads,
            head_dim,
            page_size,
            block_topk=block_topk,
            max_seq_len_kv=max_seq_len_kv,
            device=device,
            q_dtype=q_dtype,
            kv_dtype=kv_dtype,
            out_dtype=out_dtype,
            kv_block_size=kv_block_size,
            packed_query=True,
        )
        assert max_bytes % 256 == 0
        shared_buf = torch.zeros(max_bytes, dtype=torch.uint8, device=device)

        # Verify shared tail-state alignment and non-overlap across prefill/decode plans.
        attn_views = []
        metadata_ends = []
        for group_size in (1, 4, 8):
            segments = min(max_num_requests + 1, max_num_tokens)
            max_routes = segments + (max_num_tokens - segments) // group_size
            for split_kv in (False, True):
                for routes in (1, 4, 16, min(32, max_routes), max_routes):
                    layout = get_workspace_layout(
                        routes * group_size,
                        block_topk,
                        max_seq_len_kv // page_size,
                        page_size,
                        group_size,
                        max_seq_len_kv=max_seq_len_kv,
                        num_qo_heads=num_qo_heads,
                        num_kv_heads=num_kv_heads,
                        head_dim=head_dim,
                        q_dtype=q_dtype,
                        kv_dtype=kv_dtype,
                        out_dtype=out_dtype,
                        device=device,
                        num_query_groups=routes,
                        packed_query=True,
                        sparse_block_size=kv_block_size,
                        split_kv=split_kv,
                    )
                    assert layout.total_bytes <= max_bytes
                    ws_views = layout.bind(shared_buf)
                    spec = decode_launch.resolve_decode_launch_spec(
                        device.index,
                        routes,
                        num_qo_heads,
                        num_kv_heads,
                        head_dim,
                        math.gcd(kv_block_size, page_size),
                        layout.max_seq_len,
                        group_size,
                        str(q_dtype).removeprefix("torch."),
                        "float4_e2m1fn"
                        if kv_dtype == torch.uint8
                        else str(kv_dtype).removeprefix("torch."),
                        "float4_e2m1fn"
                        if kv_dtype == torch.uint8
                        else str(kv_dtype).removeprefix("torch."),
                        str(out_dtype).removeprefix("torch."),
                        "HND",
                        "causal",
                        True,
                        -1,
                        page_size,
                        use_q_token_kv_block_sparse_route=True,
                        use_pdl=False,
                        split_kv=split_kv,
                    )
                    attn_layout = decode_launch.make_decode_workspace_layout(
                        spec.scratch_shapes,
                        out_dtype,
                        use_separate_reduction_kernel=spec.config.use_separate_reduction_kernel,
                        use_split_kv=spec.config.use_split_kv,
                        scratch_reserve=spec.scratch_reserve,
                    )
                    attn_views.append(
                        decode_launch.bind_decode_workspace(
                            ws_views.attention_workspace_buffer, attn_layout
                        )
                    )
                    metadata_ends.append(
                        shared_buf.data_ptr() + layout.attention_workspace_byte_offset
                    )

        assert len({v.cu_seqlens_q.data_ptr() for v in attn_views}) == 1
        assert len({v.attention_sinks.data_ptr() for v in attn_views}) == 1
        assert len({v.split_kv_counter.data_ptr() for v in attn_views}) == 1
        assert len({v.route_order_counter.data_ptr() for v in attn_views}) == 1
        state_begin = min(
            t.data_ptr()
            for v in attn_views
            for t in (
                v.cu_seqlens_q,
                v.attention_sinks,
                v.split_kv_counter,
                v.route_order_counter,
            )
        )
        for v, meta_end in zip(attn_views, metadata_ends, strict=True):
            assert meta_end <= state_begin
            for partial in (v.partial_o, v.partial_stats):
                assert partial.data_ptr() + partial.nbytes <= state_begin


def test_qtoken_precision_planning(monkeypatch):
    """Inspect the real planner and both cache keys without a CUDA launch."""
    from contextlib import nullcontext

    from flashinfer.attention.prims_ts.variants.decode.kernel import config
    from flashinfer.attention.prims_ts.variants.q_token_kv_block_sparse_metadata import (
        prims,
    )

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (10, 3))
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(
        config, "get_max_active_clusters_for_cluster_size", lambda size: 152
    )
    monkeypatch.setattr(decode_launch, "get_device_sm_count", lambda device: 148)
    monkeypatch.setattr("flashinfer.utils.get_device_sm_count", lambda device: 148)
    # Avoid retaining a mock-device plan in the process-wide policy cache.
    resolve = decode_launch.resolve_decode_launch_spec.__wrapped__
    kwargs = dict(
        device_index=0,
        batch_size=2,
        num_qo_heads=16,
        num_kv_heads=2,
        head_dim=256,
        page_size=4,
        max_kv_len=2052,
        seq_len_q=1,
        q_dtype_key="bfloat16",
        k_dtype_key="float4_e2m1fn",
        v_dtype_key="float4_e2m1fn",
        out_dtype_key="bfloat16",
        kv_layout="HND",
        mask_type="causal",
        packed_query=False,
        window_left=-1,
        storage_page_size=64,
        use_q_token_kv_block_sparse_route=True,
    )
    plain = resolve(**kwargs)
    wide = resolve(**kwargs, fp32_partial_o=True)
    assert not plain.config.fp32_partial_o
    assert wide.config.fp32_partial_o and not wide.config.runtime_split_kv
    assert not decode_launch.uses_nvfp4_prims_scratch(wide.config, 256)
    assert "fp32_partial_o" not in dict(plain.config.compile_signature())
    assert dict(wide.config.compile_signature())["fp32_partial_o"]
    cs = decode_launch.make_decode_compile_spec(
        wide,
        device_index=0,
        num_qo_heads=16,
        num_kv_heads=2,
        head_dim=256,
        page_size=4,
        q_dtype_key="bfloat16",
        k_dtype_key="float4_e2m1fn",
        v_dtype_key="float4_e2m1fn",
        out_dtype_key="bfloat16",
    )
    assert not prims.supports_nvfp4_prims(cs, wide.config)
    assert dict(decode_launch.decode_reducer_compile_spec(cs).config_items)[
        "fp32_partial_o"
    ]
    # Changing the anchor affects the producer, not normalized BF16 PV
    # partials. The intermediate storage type still distinguishes reducers.
    default_cfg = wide.config
    exact = dataclasses.replace(default_cfg, softmax_rescale_threshold_log2=0.0)
    deferred = dataclasses.replace(default_cfg, softmax_rescale_threshold_log2=8.0)
    assert exact.compile_signature() == default_cfg.compile_signature()
    assert deferred.compile_signature() != exact.compile_signature()
    deferred_cs = dataclasses.replace(
        cs,
        config_items=tuple(
            dict(cs.config_items, softmax_rescale_threshold_log2=8.0).items()
        ),
    )
    assert deferred_cs != cs
    assert decode_launch.decode_reducer_compile_spec(
        deferred_cs
    ) == decode_launch.decode_reducer_compile_spec(cs)
    narrow_cs = dataclasses.replace(
        cs,
        config_items=tuple((k, v) for k, v in cs.config_items if k != "fp32_partial_o"),
    )
    assert decode_launch.decode_reducer_compile_spec(
        narrow_cs
    ) != decode_launch.decode_reducer_compile_spec(cs)
    # FP8 PV's sink LSE includes the P quantization scale.
    from cutlass import Float8E4M3FN

    fp8_items = dict(
        narrow_cs.config_items,
        q_dtype=Float8E4M3FN,
        use_attention_sinks=True,
        softmax_rescale_threshold_log2=8.0,
    )
    fp8_cs = dataclasses.replace(deferred_cs, config_items=tuple(fp8_items.items()))
    assert (
        dict(decode_launch.decode_reducer_compile_spec(fp8_cs).config_items)[
            "softmax_rescale_threshold_log2"
        ]
        == 8.0
    )
    assert (
        prims.make_nvfp4_prims_config(cs, plain.config).softmax_rescale_threshold_log2
        == 0.0
    )
    for override in (
        {"seq_len_q": 8},
        {"split_kv": False},
        {"num_kv_heads": 1},
        {"storage_page_size": 16},
        {"packed_query": True},
        {"share_pattern_across_kv_heads": False},
    ):
        with pytest.raises(ValueError, match="partial_o_dtype"):
            resolve(**(kwargs | override), fp32_partial_o=True)

    for flag, default in (("partial_o_dtype", None), ("tuning", None)):
        for op in (
            QTokenKvBlockSparsePagedTSWrapper.plan,
            q_token_kv_block_sparse_attention_with_paged_kv_cache,
        ):
            assert inspect.signature(op).parameters[flag].default is default


def test_qtoken_partial_dtype_validation():
    from flashinfer.attention.prims_ts.common.tensors import use_fp32_partials

    assert not use_fp32_partials(None)
    assert use_fp32_partials(torch.float32)
    with pytest.raises(TypeError, match="partial_o_dtype"):
        use_fp32_partials(True)
    with pytest.raises(ValueError, match="partial_o_dtype"):
        use_fp32_partials(torch.float16)


def test_qtoken_partial_storage_does_not_change_stats():
    args = (((2, 2, 16, 8, 256), (2, 2, 16, 8), (1, 1, 1)), torch.bfloat16)
    opts = dict(use_separate_reduction_kernel=True, use_split_kv=True)
    regular = decode_launch.make_decode_workspace_layout(*args, **opts)
    wide = decode_launch.make_decode_workspace_layout(
        *args, **opts, fp32_partial_o=True
    )
    assert wide.partial_o.dtype == torch.float32
    assert regular.partial_o.dtype == torch.bfloat16
    assert wide.partial_stats.dtype == regular.partial_stats.dtype == torch.float32
    assert wide.total_bytes - regular.total_bytes == 2 * 2 * 16 * 8 * 256 * 2
    with pytest.raises(ValueError, match="separate reduction"):
        decode_launch.make_decode_workspace_layout(
            *args, use_separate_reduction_kernel=False, fp32_partial_o=True
        )


@_REQUIRES_PRIMS_TS_ATTENTION
@pytest.mark.parametrize(
    ("group", "split", "mixed_strides", "pages"),
    [
        (1, True, False, 33),
        (1, True, True, 33),
        (1, False, False, 33),
        (8, False, True, 33),
        (1, True, False, 8),
    ],
)
def test_qtoken_nvfp4_precision_graph(group, split, mixed_strides, pages):
    """Retain the planned ABI while the physical page order changes."""
    if get_compute_capability(torch.device("cuda")) != (10, 3):
        pytest.skip("FP32 partial output requires SM103")
    rng = torch.Generator(device="cuda").manual_seed(97)
    shape = (pages, 2, 64)
    topk = min(512, pages * 16)
    k, v = [
        torch.randint(
            0, 256, (*shape, 128), generator=rng, device="cuda", dtype=torch.uint8
        )
        for _ in range(2)
    ]
    ks, vs = [
        (torch.rand((*shape, 16), generator=rng, device="cuda") * 0.15 + 0.05).to(
            torch.float8_e4m3fn
        )
        for _ in range(2)
    ]
    if mixed_strides:
        k, v, ks = (x.transpose(1, 2).contiguous().transpose(1, 2) for x in (k, v, ks))
    sf = (ks, _interleave_v_scale_factors(vs))
    rows = 2 * group
    q = torch.randn((rows, 16, 256), generator=rng, device="cuda", dtype=torch.bfloat16)
    indptr = None
    if group == 1:
        q = q.view(2, 1, 1, 16, 256)
    else:
        indptr = torch.tensor([0, group, rows], device="cuda", dtype=torch.int32)
    table = torch.arange(pages, device="cuda", dtype=torch.int32).repeat(2, 1)
    indices = torch.arange(topk, device="cuda", dtype=torch.int32).repeat(rows, 1)
    requests = torch.zeros(rows, dtype=torch.int32, device="cuda")
    lengths = [2048, 2050] if group == 1 else list(range(2049 - rows, 2049))
    if pages == 8:
        lengths = [512, 512]
    positions = torch.tensor(lengths, dtype=torch.int32, device="cuda") - 1
    fixed_lengths = None
    if group == 1 and not mixed_strides:
        fixed_lengths = positions + 1
        requests, positions = None, None
    out = torch.empty_like(q)
    wrapper = QTokenKvBlockSparsePagedTSWrapper()
    opts = dict(
        block_topk=topk,
        max_seq_len_kv=pages * 64,
        group_size=group,
        split_kv=split,
        partial_o_dtype=torch.float32 if split else None,
    )
    size = get_q_token_kv_block_sparse_workspace_size(
        q, k, table, qo_indptr=indptr, **opts
    )
    assert size == get_q_token_kv_block_sparse_workspace_size(
        2,
        16,
        2,
        256,
        64,
        device=q.device,
        q_dtype=q.dtype,
        kv_dtype=k.dtype,
        packed_query=group > 1,
        **opts,
    )
    if split:
        assert size <= get_q_token_kv_block_sparse_max_workspace_size(
            2,
            2,
            16,
            2,
            256,
            64,
            block_topk=topk,
            max_seq_len_kv=pages * 64,
            q_dtype=q.dtype,
            kv_dtype=k.dtype,
            packed_query=False,
            group_sizes=(1,),
            split_kv=True,
            partial_o_dtype=torch.float32,
            device=q.device,
        )
    mem = torch.zeros(size, dtype=torch.uint8, device="cuda")
    wrapper.plan(
        2,
        16,
        2,
        256,
        4,
        64,
        device=q.device,
        workspace_buffer=mem,
        q_dtype=q.dtype,
        kv_dtype=k.dtype,
        packed_query=group > 1,
        **opts,
    )

    def run():
        return wrapper.run(
            q,
            (k, v),
            table,
            indices,
            requests,
            positions,
            kv_scale_factors=sf,
            seq_lens=fixed_lengths,
            qo_indptr=indptr,
            out=out,
        )

    def check():
        cache = []
        for payload, scales in ((k, ks), (v, vs)):
            pages = dequantize_nvfp4_reference(payload, scales)[table[0].long()]
            cache.append(pages.transpose(1, 2).reshape(-1, 2, 256).double())
        for i, n in enumerate(lengths):
            keys, values = (x[:n].repeat_interleave(8, dim=1) for x in cache)
            logits = (
                torch.einsum("hd,nhd->hn", q.view(rows, 16, 256)[i].double(), keys) / 16
            )
            ref = torch.einsum("hn,nhd->hd", logits.softmax(-1), values)
            assert torch.linalg.vector_norm(
                out.view(rows, 16, 256)[i].double() - ref
            ) < 0.01 * torch.linalg.vector_norm(ref)

    run()
    plan = wrapper.prepared_plan.attention_plan
    assert (plan.compiled_reducer is not None) == split
    if split:
        part = plan.workspace.partial_o
        if pages == 8:
            assert part.shape[2] == plan.requested_splits == 4
        assert part.dtype == plan.workspace.partial_stats.dtype == torch.float32
        # Poison unused slots so only published rows can demonstrate FP32 precision.
        part.fill_(float("nan"))
        plan.workspace.partial_stats.fill_(float("nan"))
        run()
        active = plan.workspace.partial_stats.isfinite()
        assert active[:, :, :2].all()
        live = part[active]
        assert live.isfinite().all()
        assert (live != live.bfloat16().float()).any()
    check()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    table.copy_(table.flip(1))
    if pages == 8:
        # The plan keeps four partials. Replay with fewer live KV tiles
        # on both rows so stale data cannot leak through the compact reducer.
        lengths[:] = [128, 256]
        indices[0, 32:] = -1
        indices[1, 64:] = -1
        fixed_lengths.copy_(torch.tensor(lengths, device=q.device, dtype=torch.int32))
    graph.replay()
    check()


@_REQUIRES_PRIMS_TS_ATTENTION
def test_qtoken_nvfp4_late_maximum_below_margin():
    """Cancellation makes rounding before vs after a late rebase observable."""
    if get_compute_capability(torch.device("cuda")) != (10, 3):
        pytest.skip("Requires SM103 QToken attention")
    # With the default 1/16 scale the two scores differ by 0.69140625.
    # exp(delta) rounds to 2 in BF16. With a deferred anchor V=-2 and
    # V=+1 cancel. Rebasing scales the earlier numerator in FP32 instead.
    q = torch.zeros((2, 1, 1, 16, 256), dtype=torch.bfloat16, device="cuda")
    q[..., 0] = 11.0625
    k = torch.zeros((8, 2, 64, 128), device="cuda", dtype=torch.uint8)
    k[4:, :, :, 0] = 0x02
    v = torch.full_like(k, 0xCC)
    v[4:] = 0x22
    sf = torch.ones((8, 2, 64, 16), device="cuda").to(torch.float8_e4m3fn)
    pages = torch.arange(8, device="cuda", dtype=torch.int32)
    # Reverse the second row so one row sees the larger score last.
    table = torch.stack((pages, pages.flip(0)))
    selected = torch.arange(128, dtype=torch.int32, device="cuda").repeat(2, 1)
    lengths = torch.full((2,), 512, dtype=torch.int32, device="cuda")
    opts = dict(block_topk=128, max_seq_len_kv=512, group_size=1, split_kv=False)
    size = get_q_token_kv_block_sparse_workspace_size(q, k, table, **opts)

    def compute(threshold):
        wrapper = QTokenKvBlockSparsePagedTSWrapper()
        wrapper.plan(
            2,
            16,
            2,
            256,
            4,
            64,
            device=q.device,
            q_dtype=q.dtype,
            kv_dtype=k.dtype,
            workspace_buffer=torch.empty(size, dtype=torch.uint8, device=q.device),
            tuning=None
            if threshold is None
            else AttentionTuning(softmax_rescale_threshold_log2=threshold),
            **opts,
        )
        out = torch.empty_like(q)
        wrapper.run(
            q,
            (k, v),
            table,
            selected,
            None,
            None,
            seq_lens=lengths,
            kv_scale_factors=(sf, _interleave_v_scale_factors(sf)),
            out=out,
        )
        assert wrapper.prepared_plan.attention_plan.compiled_reducer is None
        return out.float()

    default, strict, deferred = compute(None), compute(0.0), compute(8.0)
    assert torch.equal(default, strict)
    assert torch.isfinite(strict).all() and torch.isfinite(deferred).all()
    assert deferred.abs().max() < 1e-4
    exact = (math.exp(11.0625 / 16) - 2) / (math.exp(11.0625 / 16) + 1)
    # Reverse traversal may swap the two rows. All heads and channels of
    # the late-maximum row must see the correction, not just one element.
    lo, hi = strict.view(2, -1).sort(dim=0).values
    torch.testing.assert_close(lo, torch.full_like(lo, exact), rtol=0, atol=1e-4)
    assert hi.abs().max() < 1e-4
    assert (deferred - strict).abs().max() > 5e-4
