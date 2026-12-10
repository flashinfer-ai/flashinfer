# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse

import pytest
import torch

from benchmarks.routines import topk_varlen as benchmark


@pytest.fixture
def run_case(monkeypatch):
    monkeypatch.setattr(benchmark, "get_device", lambda _: torch.device("cpu"))
    monkeypatch.setattr(benchmark, "get_compute_capability", lambda _: (10, 0))
    monkeypatch.setattr(benchmark, "bench_gpu_time", lambda **_: [1.0])

    def run(*options, backend=None):
        if backend is None:
            backend = _short_row_topk
        backend.is_backend_supported = lambda *_: True
        monkeypatch.setattr(benchmark.flashinfer, "top_k_varlen", backend)
        parser = argparse.ArgumentParser()
        parser.set_defaults(
            routine="top_k_varlen",
            verbose=0,
            refcheck=True,
            allow_output_mismatch=False,
            generate_repro_command=False,
            dry_run_iters=0,
            num_iters=1,
            use_cupti=False,
            output_path="unused.csv",
            case_tag="",
        )
        args = benchmark.parse_topk_varlen_args(
            [
                "--backends",
                "gvr_2",
                "--batch_size",
                "2",
                "--max_seq_len",
                "512",
                *options,
            ],
            parser,
        )
        return benchmark.run_topk_varlen_test(args)

    return run


def _short_row_topk(
    logits,
    seq_lens,
    top_k,
    *,
    row_starts=None,
    page_table=None,
    page_size=None,
    compress_ratio=1,
    next_n=1,
    return_values=False,
    **_,
):
    # Every valid position fits in the result in these fixtures. Pad with -1
    # for indices and arbitrary scores, which vary across real backends.
    indices = torch.full((logits.shape[0], top_k), -1, dtype=torch.int32)
    values = logits.new_full(indices.shape, 123) if return_values else None
    for row in range(logits.shape[0]):
        if row_starts is None:
            request, query_position = divmod(row, next_n)
            length = (int(seq_lens[request]) - next_n + query_position + 1) // (
                compress_ratio
            )
            start = 0
        else:
            request = row
            length = int(seq_lens[row])
            start = int(row_starts[row])
        columns = torch.arange(length)
        if page_table is None:
            indices[row, :length] = columns.int()
        else:
            slots = page_table[request, columns // page_size] * page_size
            indices[row, :length] = (slots + columns % page_size).int()
        if values is not None:
            values[row, :length] = logits[row, start : start + length]
    return indices, values


def test_prefill_rejects_index_hidden_by_clamping(run_case):
    def invalid_index(*args, **kwargs):
        indices, values = _short_row_topk(*args, **kwargs)
        indices[0, -1] = 512
        return indices, values

    with pytest.raises(AssertionError, match="output mismatch"):
        run_case(
            "--topk_mode",
            "prefill",
            "--batch_size",
            "1",
            "--chunk_len",
            "1",
            backend=invalid_index,
        )


def test_refcheck_rejects_duplicate_index_with_tied_scores(run_case, monkeypatch):
    monkeypatch.setattr(
        benchmark.torch, "randn", lambda *shape, **kwargs: torch.zeros(*shape, **kwargs)
    )

    def duplicate_index(*args, **kwargs):
        indices, values = _short_row_topk(*args, **kwargs)
        indices[0, 1] = indices[0, 0]
        return indices, values

    with pytest.raises(AssertionError, match="output mismatch"):
        run_case(backend=duplicate_index)


@pytest.mark.parametrize("mode", ("decode", "prefill"))
def test_refcheck_validates_returned_scores(run_case, mode):
    def invalid_score(*args, **kwargs):
        indices, values = _short_row_topk(*args, **kwargs)
        values[0, 0] = float("inf")
        return indices, values

    options = ("--chunk_len", "1") if mode == "prefill" else ()
    with pytest.raises(AssertionError, match="output mismatch"):
        run_case(
            "--topk_mode", mode, "--return_values", *options, backend=invalid_score
        )


def test_decode_refcheck_pads_narrow_reference(run_case):
    rows = run_case("--max_seq_len", "16", "--compress_ratio", "4", "--return_values")
    assert len(rows) == 1


def test_paged_decode_rejects_slot_owned_by_another_request(run_case):
    def wrong_owner(*args, **kwargs):
        indices, values = _short_row_topk(*args, **kwargs)
        indices[1, 0] = kwargs["page_table"][1, 0] * kwargs["page_size"]
        return indices, values

    options = ("--page_size", "16", "--next_n", "2")
    assert len(run_case(*options)) == 1
    with pytest.raises(AssertionError, match="output mismatch"):
        run_case(*options, backend=wrong_owner)


@pytest.mark.parametrize(
    "options,flag",
    (
        (("--chunk_len", "1"), "--chunk_len"),
        (
            (
                "--topk_mode",
                "prefill",
                "--chunk_len",
                "1",
                "--seq_len_distribution",
                "random",
            ),
            "--seq_len_distribution",
        ),
    ),
)
def test_rejects_flags_that_do_not_apply_to_mode(run_case, options, flag):
    with pytest.raises(ValueError, match=flag):
        run_case(*options)


@pytest.mark.parametrize("mode", ("decode", "prefill"))
def test_bandwidth_counts_returned_scores(run_case, mode):
    options = ("--chunk_len", "1") if mode == "prefill" else ()
    [indices_only] = run_case("--topk_mode", mode, *options)
    [with_scores] = run_case("--topk_mode", mode, "--return_values", *options)
    added_bytes = (with_scores["tb_per_sec"] - indices_only["tb_per_sec"]) * 1e9
    assert added_bytes == pytest.approx(2 * 512 * 4)
