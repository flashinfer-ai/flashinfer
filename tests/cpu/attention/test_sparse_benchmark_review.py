# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the FlashInfer project

import importlib
from pathlib import Path

import pytest
import torch


@pytest.fixture
def benchmark(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "benchmarks"))
    entry = importlib.import_module("flashinfer_benchmark")
    sparse = importlib.import_module("routines.sparse_attention")
    utils = importlib.import_module("routines.flashinfer_benchmark_utils")
    monkeypatch.setattr(sparse, "get_device", lambda args: torch.device("cpu"))
    monkeypatch.setattr(sparse, "get_compute_capability", lambda device: (10, 0))
    monkeypatch.setattr(utils, "get_compute_capability", lambda device: (10, 0))
    monkeypatch.setattr(sparse, "_time", lambda *args, **kwargs: [1.0])
    return entry.parse_args, sparse, utils


def test_msa_page_size_is_fixed_for_paged_and_absent_for_flat(benchmark):
    parse, sparse, _ = benchmark
    for layout, page_size in (("flat", 0), ("paged", 128), ("packed", 128)):
        args = parse(["--routine", "MSASparseDecode", "--kv_layout", layout])
        row = sparse._record(args, "cudsl", [1.0])
        assert row.get("page_size", args.page_size) == page_size
    with pytest.raises(ValueError, match="--page_size"):
        parse(
            [
                "--routine",
                "MSASparseDecode",
                "--kv_layout",
                "paged",
                "--page_size",
                "64",
            ]
        )
    assert parse(["--routine", "paged_mqa_logits"]).page_size == 64


@pytest.mark.parametrize(
    "flags",
    [
        ["--no-causal"],
        ["--topk", "1"],
    ],
)
def test_unsupported_trtllm_msa_masks_are_skipped_before_allocating(benchmark, flags):
    parse, sparse, _ = benchmark
    args = parse(
        [
            "--routine",
            "MSASparseDecode",
            "--s_qo",
            "3",
            "--s_kv",
            "2049",
            "--kv_layout",
            "paged",
            "--backends",
            "trtllm-gen",
            *flags,
        ]
    )
    assert sparse._msa_decline(args, "trtllm-gen", (10, 0))


def test_msa_and_trtllm_mask_the_same_cache_tokens_across_a_page_boundary(
    benchmark, monkeypatch
):
    parse, sparse, _ = benchmark
    args = parse(
        [
            "--routine",
            "MSASparseDecode",
            "--s_qo",
            "3",
            "--s_kv",
            "2049",
            "--kv_layout",
            "paged",
            "--backends",
            "cudsl",
            "trtllm-gen",
            "--refcheck",
            "--num_qo_heads",
            "4",
            "--num_kv_heads",
            "1",
        ]
    )
    # The input generator chose pages 0–14 and 16 before the fix. The causal
    # query span crosses pages 15 and 16, so dropping page 15 disagrees with
    # TRT-LLM's mask, which operates on compacted positions.
    scores = torch.tensor([*[0.5] * 15, 0.0, 0.0]).view(1, 1, 17)
    monkeypatch.setattr(sparse.torch, "rand", lambda *args, **kwargs: scores.clone())
    first_query_positions = {}

    def positions_for(pages):
        return torch.tensor(
            [
                position
                for page in pages.tolist()
                for position in range(page * 128, min((page + 1) * 128, 2049))
            ]
        )

    def msa_run(q, k, v, q2k, **kwargs):
        positions = positions_for(q2k[0, 0])
        first_query_positions["msa"] = positions[positions <= 2049 - 3]
        return torch.stack(
            [(positions <= 2049 - 3 + offset).sum() for offset in range(3)]
        ).float()

    def trtllm_run(*, block_tables, seq_lens, **kwargs):
        positions = positions_for(block_tables[0, 0])
        first_query_positions["trtllm"] = positions[: seq_lens[0, 0] - 3 + 1]
        return (seq_lens[0, 0] - 3 + torch.arange(1, 4)).float()

    monkeypatch.setattr(
        sparse.flashinfer.msa_ops, "msa_sparse_decode_attention", msa_run
    )
    monkeypatch.setattr(
        sparse.flashinfer.decode, "trtllm_batch_decode_with_kv_cache", trtllm_run
    )
    rows = sparse.run_sparse_attention_test(args)
    assert [row["backend"] for row in rows] == ["cudsl", "trtllm-gen"]
    assert torch.equal(first_query_positions["msa"], first_query_positions["trtllm"])


@pytest.mark.parametrize(
    "cc,backend",
    [((10, 0), "cutile"), ((12, 0), "vsa_sm120_blk64"), ((12, 1), "vsa_sm120_blk64")],
)
def test_block_sparse_default_uses_device_backend(benchmark, monkeypatch, cc, backend):
    parse, sparse, utils = benchmark
    monkeypatch.setattr(sparse, "get_compute_capability", lambda device: cc)
    monkeypatch.setattr(utils, "get_compute_capability", lambda device: cc)
    args = parse(["--routine", "BlockSparseAttentionWrapper"])
    assert sparse._resolve_backends(args, torch.device("cpu")) == [backend]


def test_paged_mqa_row_reports_draft_length(benchmark, monkeypatch):
    parse, sparse, _ = benchmark
    monkeypatch.setattr(sparse, "_mqa_inputs", lambda *args: ((None, None), 1, {}))
    monkeypatch.setattr(
        sparse.flashinfer,
        "compute_paged_mqa_logits_schedule",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        sparse.flashinfer, "fp8_paged_mqa_logits", lambda *args, **kwargs: None
    )
    args = parse(["--routine", "paged_mqa_logits", "--next_n", "2", "--s_kv", "128"])
    (row,) = sparse.run_sparse_attention_test(args)
    assert row["s_qo"] == row["total_q"] == 2


def test_block_sparse_row_reports_dtype_of_timed_kv(benchmark, monkeypatch):
    parse, sparse, _ = benchmark

    class Wrapper:
        def __init__(self, *args, **kwargs):
            pass

        def plan(self, *args, **kwargs):
            assert kwargs["kv_data_type"] is torch.float16

        def run(self, q, k, v):
            assert k.dtype is v.dtype is torch.float16

    monkeypatch.setattr(
        sparse.flashinfer.sparse, "BlockSparseAttentionWrapper", Wrapper
    )
    args = parse(
        [
            "--routine",
            "BlockSparseAttentionWrapper",
            "--q_dtype",
            "float16",
            "--s_qo",
            "64",
            "--s_kv",
            "64",
            "--num_qo_heads",
            "1",
            "--num_kv_heads",
            "1",
        ]
    )
    (row,) = sparse.run_sparse_attention_test(args)
    assert row["kv_dtype"] == "float16"
