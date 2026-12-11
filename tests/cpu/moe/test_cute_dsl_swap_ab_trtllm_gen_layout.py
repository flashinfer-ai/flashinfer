"""Host-side check of the swap-AB finalize's TRT-LLM-gen column order.

No GPU work: the order must invert TRT-LLM-gen's weight-row shuffle as defined
by FlashInfer's own shuffle helper.
"""

import pytest
import torch

cutlass = pytest.importorskip("cutlass")

from flashinfer.fused_moe.cute_dsl.blackwell.moe_finalize import (
    _TRTLLM_GEN_COLUMN_SOURCE,
)
from flashinfer.utils import get_shuffle_matrix_a_row_indices


@pytest.mark.cpu_only
def test_finalize_column_order_inverts_the_trtllm_gen_shuffle():
    # Row n of a shuffled 32-row block holds natural row stored[n].
    stored = get_shuffle_matrix_a_row_indices(torch.empty(32, 1), epilogue_tile_m=128)
    assert tuple(torch.argsort(stored).tolist()) == _TRTLLM_GEN_COLUMN_SOURCE
