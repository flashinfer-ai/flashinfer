"""CPU tests for the SM90 CUB-vs-native top-k dispatch thresholds. No GPU needed:
the helpers only look at the call shape."""

import itertools

import pytest
import torch

from flashinfer.topk import (
    TopKTieBreak,
    is_cub_page_table_transform_beneficial,
    is_cub_ragged_transform_beneficial,
    is_cub_topk_beneficial,
)

NONE, SMALL = TopKTieBreak.NONE, TopKTieBreak.SMALL


@pytest.fixture(autouse=True)
def not_capturing(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)


def topk(num_rows, d, k, dtype, tie_break, sm90):
    return is_cub_topk_beneficial(
        None, num_rows, d, k, dtype, tie_break, False, False, sm90=sm90
    )


def transform(fn, num_rows, d, dtype, tie_break, graph, sm90):
    return fn(None, num_rows, d, dtype, tie_break, graph, False, sm90=sm90)


@pytest.mark.parametrize(
    "fn, num_rows, d, dtype, tie_break, graph, expected_sm90",
    [
        # graphed ragged: 128+ rows win at small d with tie-break, and long rows
        # keep winning past 256 rows (prefill-sized batches)
        (
            is_cub_ragged_transform_beneficial,
            256,
            2048,
            torch.bfloat16,
            SMALL,
            True,
            True,
        ),
        (
            is_cub_ragged_transform_beneficial,
            4096,
            65536,
            torch.bfloat16,
            NONE,
            True,
            True,
        ),
        (
            is_cub_ragged_transform_beneficial,
            4096,
            65536,
            torch.float32,
            SMALL,
            True,
            True,
        ),
        (
            is_cub_ragged_transform_beneficial,
            4096,
            16384,
            torch.float32,
            SMALL,
            True,
            False,
        ),
        (
            is_cub_ragged_transform_beneficial,
            16,
            16384,
            torch.bfloat16,
            NONE,
            True,
            True,
        ),
        # graphed page table: 128+ fp32 rows stay native at long d without
        # tie-break, 256 fp32 rows take CUB at small d with tie-break
        (
            is_cub_page_table_transform_beneficial,
            128,
            262144,
            torch.float32,
            NONE,
            True,
            False,
        ),
        (
            is_cub_page_table_transform_beneficial,
            256,
            2048,
            torch.float32,
            SMALL,
            True,
            True,
        ),
        (
            is_cub_page_table_transform_beneficial,
            64,
            16384,
            torch.bfloat16,
            SMALL,
            True,
            True,
        ),
        # eager transforms keep the existing thresholds
        (
            is_cub_ragged_transform_beneficial,
            64,
            65536,
            torch.float32,
            NONE,
            False,
            True,
        ),
        (
            is_cub_page_table_transform_beneficial,
            1,
            32768,
            torch.float32,
            NONE,
            False,
            True,
        ),
    ],
)
def test_sm90_transform_thresholds(
    fn, num_rows, d, dtype, tie_break, graph, expected_sm90
):
    assert transform(fn, num_rows, d, dtype, tie_break, graph, True) == expected_sm90


@pytest.mark.parametrize(
    "num_rows, d, k, dtype, tie_break, expected_sm90",
    [
        (128, 32768, 2048, torch.bfloat16, NONE, True),
        (128, 16384, 2048, torch.float32, NONE, True),
        (256, 16384, 2048, torch.float32, NONE, False),
        (256, 262144, 2048, torch.bfloat16, SMALL, False),
        (128, 524288, 2048, torch.float16, NONE, False),
        # k >= 4096 keeps the existing rules
        (128, 65536, 4096, torch.float32, NONE, True),
        # calibrated through k = 4096; above that the existing rules decide
        (128, 16384, 4096, torch.float32, NONE, True),
        (128, 16384, 8192, torch.float32, NONE, False),
        (128, 32768, 8192, torch.bfloat16, NONE, False),
    ],
)
def test_sm90_topk_eager_thresholds(num_rows, d, k, dtype, tie_break, expected_sm90):
    assert topk(num_rows, d, k, dtype, tie_break, True) == expected_sm90


@pytest.mark.parametrize(
    "num_rows, d, k, dtype, tie_break, graph, expected",
    [
        # existing (B200-calibrated) decisions at threshold boundaries
        (128, 8192, 2048, torch.float32, NONE, False, True),
        (128, 16384, 2048, torch.float32, NONE, False, False),
        (128, 131072, 2049, torch.float16, SMALL, False, True),
        (256, 131072, 2048, torch.bfloat16, SMALL, False, True),
        (256, 131072, 2048, torch.float16, SMALL, False, False),
        (128, 65536, 4096, torch.float32, NONE, False, True),
        (128, 32768, 2048, torch.float32, NONE, True, True),
        (128, 32768, 2048, torch.bfloat16, NONE, True, False),
    ],
)
def test_non_sm90_topk_thresholds(num_rows, d, k, dtype, tie_break, graph, expected):
    # sm90=False is the default and keeps the existing decisions
    for kwargs in ({}, {"sm90": False}):
        assert (
            is_cub_topk_beneficial(
                None, num_rows, d, k, dtype, tie_break, graph, False, **kwargs
            )
            == expected
        )


@pytest.mark.parametrize(
    "fn, num_rows, d, dtype, tie_break, graph, expected",
    [
        (
            is_cub_page_table_transform_beneficial,
            64,
            32768,
            torch.float32,
            NONE,
            True,
            True,
        ),
        (
            is_cub_page_table_transform_beneficial,
            128,
            32768,
            torch.float32,
            NONE,
            True,
            False,
        ),
        (
            is_cub_page_table_transform_beneficial,
            256,
            2048,
            torch.float32,
            SMALL,
            True,
            False,
        ),
        (
            is_cub_page_table_transform_beneficial,
            32,
            32768,
            torch.bfloat16,
            NONE,
            False,
            True,
        ),
        (
            is_cub_ragged_transform_beneficial,
            256,
            65536,
            torch.bfloat16,
            NONE,
            True,
            True,
        ),
        (
            is_cub_ragged_transform_beneficial,
            4096,
            65536,
            torch.bfloat16,
            NONE,
            True,
            False,
        ),
        (
            is_cub_ragged_transform_beneficial,
            64,
            65536,
            torch.float32,
            NONE,
            False,
            True,
        ),
        (
            is_cub_ragged_transform_beneficial,
            128,
            65536,
            torch.float32,
            NONE,
            False,
            False,
        ),
    ],
)
def test_non_sm90_transform_thresholds(
    fn, num_rows, d, dtype, tie_break, graph, expected
):
    for kwargs in ({}, {"sm90": False}):
        assert (
            fn(None, num_rows, d, dtype, tie_break, graph, False, **kwargs) == expected
        )


def test_sm90_keeps_existing_rules_above_calibrated_k():
    for num_rows, d, dtype, tie_break in itertools.product(
        (1, 16, 64, 128, 256, 512, 4096),
        (2048, 8192, 16384, 32768, 65536, 131072, 262144, 524288),
        (torch.float32, torch.bfloat16, torch.float16),
        (NONE, SMALL),
    ):
        for k in (4097, 8192):
            assert topk(num_rows, d, k, dtype, tie_break, True) == topk(
                num_rows, d, k, dtype, tie_break, False
            )


def test_sm90_keeps_cub_for_tie_break_with_large_k():
    # The native tie-break path cannot serve k > 2048: wherever the existing rules
    # route such a call to CUB, the SM90 rules must too. The transform helpers do
    # not see k, so any tie-break shape they sent to CUB must stay there.
    for num_rows, d, dtype in itertools.product(
        (1, 16, 64, 128, 256, 512, 4096),
        (2048, 8192, 16384, 32768, 65536, 131072, 262144, 524288),
        (torch.float32, torch.bfloat16, torch.float16),
    ):
        for k in (2049, 3072, 4096, 8192):
            if topk(num_rows, d, k, dtype, SMALL, False):
                assert topk(num_rows, d, k, dtype, SMALL, True)
        for fn, graph in itertools.product(
            (
                is_cub_page_table_transform_beneficial,
                is_cub_ragged_transform_beneficial,
            ),
            (False, True),
        ):
            if transform(fn, num_rows, d, dtype, SMALL, graph, False):
                assert transform(fn, num_rows, d, dtype, SMALL, graph, True)
