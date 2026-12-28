"""CPU tests for the SM90 CUB-vs-native top-k dispatch thresholds. No GPU needed:
the helpers only look at the call shape."""

import itertools

import pytest
import torch

from flashinfer.topk import (
    TopKTieBreak,
    is_cub_page_table_transform_beneficial as page_table,
    is_cub_ragged_transform_beneficial as ragged,
)

NONE, SMALL = TopKTieBreak.NONE, TopKTieBreak.SMALL


@pytest.fixture(autouse=True)
def not_capturing(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)


def transform(fn, num_rows, d, dtype, tie_break, graph, sm90):
    return fn(None, num_rows, d, dtype, tie_break, graph, False, sm90=sm90)


@pytest.mark.parametrize(
    "fn, num_rows, d, dtype, tie_break, graph, expected_sm90",
    [
        # graphed ragged: 128+ rows win at small d with tie-break, and long rows
        # keep winning past 256 rows (prefill-sized batches)
        (ragged, 256, 2048, torch.bfloat16, SMALL, True, True),
        (ragged, 4096, 65536, torch.bfloat16, NONE, True, True),
        (ragged, 4096, 65536, torch.float32, SMALL, True, True),
        (ragged, 4096, 16384, torch.float32, SMALL, True, False),
        # Keep the 32K crossover for smaller batches on H100 PCIe.
        (ragged, 64, 16384, torch.bfloat16, NONE, True, False),
        (ragged, 64, 16384, torch.float32, NONE, True, False),
        (ragged, 64, 32768, torch.float32, NONE, True, True),
        # At prefill sizes the 16-bit tie-break path needs 64K for causal lengths.
        (ragged, 4096, 32768, torch.bfloat16, SMALL, True, False),
        (ragged, 4096, 65536, torch.bfloat16, SMALL, True, True),
        # Long fp32 rows keep CUB for small k even at 128+ rows.
        (page_table, 128, 262144, torch.float32, NONE, True, True),
        (page_table, 128, 131072, torch.float32, NONE, True, False),
        (page_table, 16, 16384, torch.float32, NONE, True, True),
        (page_table, 16, 32768, torch.float16, NONE, True, True),
        (page_table, 256, 2048, torch.float32, SMALL, True, True),
        (page_table, 64, 16384, torch.bfloat16, SMALL, True, True),
        # eager transforms keep the existing thresholds
        (ragged, 64, 65536, torch.float32, NONE, False, True),
        (page_table, 1, 32768, torch.float32, NONE, False, True),
    ],
)
def test_sm90_transform_thresholds(
    fn, num_rows, d, dtype, tie_break, graph, expected_sm90
):
    assert transform(fn, num_rows, d, dtype, tie_break, graph, True) == expected_sm90


@pytest.mark.parametrize(
    "fn, num_rows, d, dtype, tie_break, graph, expected",
    [
        (page_table, 64, 32768, torch.float32, NONE, True, True),
        (page_table, 128, 32768, torch.float32, NONE, True, False),
        (page_table, 256, 2048, torch.float32, SMALL, True, False),
        (page_table, 32, 32768, torch.bfloat16, NONE, False, True),
        (ragged, 256, 65536, torch.bfloat16, NONE, True, True),
        (ragged, 4096, 65536, torch.bfloat16, NONE, True, False),
        (ragged, 64, 65536, torch.float32, NONE, False, True),
        (ragged, 128, 65536, torch.float32, NONE, False, False),
    ],
)
def test_non_sm90_transform_thresholds(
    fn, num_rows, d, dtype, tie_break, graph, expected
):
    for kwargs in ({}, {"sm90": False}):
        assert (
            fn(None, num_rows, d, dtype, tie_break, graph, False, **kwargs) == expected
        )


@pytest.mark.parametrize(
    "fn, rows, d",
    [(page_table, 16, 16384), (ragged, 4096, 65536)],
)
def test_sm90_stream_capture(monkeypatch, fn, rows, d):
    # Actual stream capture must use the same thresholds as graph-safe mode.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert transform(fn, rows, d, torch.float32, NONE, False, True)
    assert not transform(fn, rows, d, torch.float32, NONE, False, False)


def test_sm90_keeps_cub_for_tie_break_with_large_k():
    # The native tie-break path cannot serve k > 2048: wherever the existing rules
    # route such a call to CUB, the SM90 rules must too. The transform helpers do
    # not see k, so any tie-break shape they sent to CUB must stay there.
    for num_rows, d, dtype in itertools.product(
        (1, 16, 64, 128, 256, 512, 4096),
        (2048, 8192, 16384, 32768, 65536, 131072, 262144, 524288),
        (torch.float32, torch.bfloat16, torch.float16),
    ):
        for fn, graph in itertools.product(
            (
                page_table,
                ragged,
            ),
            (False, True),
        ):
            if transform(fn, num_rows, d, dtype, SMALL, graph, False):
                assert transform(fn, num_rows, d, dtype, SMALL, graph, True)
