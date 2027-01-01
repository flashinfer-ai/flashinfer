# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from flashinfer.testing import (
    attention_flops,
    attention_flops_with_actual_seq_lens,
    attention_tflops_per_sec,
)


@pytest.mark.parametrize("q_len,kv_len,vo_dim", [(4, 2, 64), (2, 4, 64), (2, 2, 128)])
def test_non_causal_attention_flops(q_len, kv_len, vo_dim):
    expected = 2 * q_len * kv_len * 8 * (64 + vo_dim)
    args = (1, q_len, kv_len, 64, vo_dim, 8)
    assert attention_flops(*args, causal=False) == expected
    actual = attention_flops_with_actual_seq_lens(
        torch.tensor([q_len]), torch.tensor([kv_len]), 64, vo_dim, 8, causal=False
    )
    assert actual.item() == expected
    assert attention_tflops_per_sec(*args, causal=False, time=2.0) == pytest.approx(
        expected / 2e9
    )


def test_causal_attention_flops_rejects_longer_query():
    with pytest.raises(ValueError, match="for causal attention"):
        attention_flops(1, 4, 2, 64, 64, 8, causal=True)
