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

``cake_gdp_prefill_conv_l2norm`` against a PyTorch reference (causal conv1d with SiLU in FP32 from each sequence's
window, rounded to BF16, then the head split and the q / k L2 norm), over each kernel's token range, both conv state
layouts and the conv input at its row's start or past other columns.  The outputs match within a BF16 step; the conv
states match bit for bit, and nothing else in the state pages is written.
"""

import pytest
import torch
import torch.nn.functional as F

from flashinfer.cake_gdp import (
    cake_gdp_prefill_conv_l2norm,
    cake_gdp_prefill_conv_l2norm_warmup,
    is_cake_gdp_prefill_conv_l2norm_supported,
)
from flashinfer.cake_gdp_backend import _conv_l2norm as m

STATE_LEN = 3 + 7  # positions per slot: the conv's 3 and room for 7 draft tokens
PAD_SLOT = -1
NULL_SLOT = 0

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not is_cake_gdp_prefill_conv_l2norm_supported(
        torch.device("cuda"), m.HEADS, 64, 128, 4, m.ROW_STRIDE, torch.bfloat16
    ),
    reason="needs SM100 or SM103",
)


def _bits_equal(x: torch.Tensor, y: torch.Tensor) -> bool:
    return x.shape == y.shape and torch.equal(
        x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8)
    )


def _case(lengths, dim_first, column, seed):
    """(pages, operands): the conv input as a slice of projection rows, the conv state of page-strided slots
    ([slots, CHANNELS, STATE_LEN] in either layout) and a block-table column of slots.  Empty sequences sit on the
    pad slot."""
    device = torch.device("cuda")
    torch.manual_seed(seed)
    dim, stride = m.CHANNELS, m.ROW_STRIDE
    num_tokens, nseq = sum(lengths), len(lengths)
    rows = torch.randn(num_tokens, stride, device=device).to(torch.bfloat16)
    x = rows[:, column : column + dim]
    weight = (torch.randn(dim, 4, device=device) * 0.5).to(torch.bfloat16)
    # Each page holds the conv state and then other state.
    num_slots, size = nseq + 4, dim * STATE_LEN
    pages = torch.randn(num_slots, size + 4096, device=device).to(torch.bfloat16)
    if dim_first:
        conv_state = pages[:, :size].view(num_slots, dim, STATE_LEN)
    else:
        conv_state = pages[:, :size].view(num_slots, STATE_LEN, dim).transpose(1, 2)
    table = torch.zeros(nseq, 3, dtype=torch.int32, device=device)
    table[:, 1] = (
        torch.randperm(num_slots - 1, device=device)[:nseq].to(torch.int32) + 1
    )
    table[torch.tensor(lengths, device=device) == 0, 1] = PAD_SLOT
    has_initial_state = torch.rand(nseq, device=device) < 0.5
    query_start_loc = (
        torch.tensor([0, *lengths]).cumsum(0).to(device=device, dtype=torch.int32)
    )
    return pages, (
        x,
        weight,
        conv_state,
        table[:, 1],
        has_initial_state,
        query_start_loc,
    )


def _reference(
    x,
    weight,
    conv_state,
    cache_indices,
    has_initial_state,
    query_start_loc,
    null_slot=-1,
):
    """(value, key, query) and the updated conv state, computed sequence by sequence."""
    conv_state = conv_state.clone()
    out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    w = weight.float()
    starts = query_start_loc.tolist()
    for b, slot in enumerate(cache_indices.tolist()):
        start, end = starts[b], starts[b + 1]
        if end == start:
            continue
        live = slot >= 0 and slot != null_slot
        window = torch.zeros(x.size(1), 3, device=x.device)
        if live and bool(has_initial_state[b]):
            window = conv_state[slot, :, :3].float()
        seq = torch.cat([window, x[start:end].float().t()], dim=1)  # [C, 3 + L]
        out[start:end] = F.silu(
            F.conv1d(seq[None], w[:, None, :], groups=x.size(1))[0]
        ).t()
        if live:
            conv_state[slot, :, :3] = seq[:, -3:].to(conv_state.dtype)
    conv = out.to(torch.bfloat16).float()
    nv, nk, nq = m.HEADS
    value, key, query = conv.split([nv * 64, nk * 128, nq * 128], dim=-1)

    def l2norm(t, heads):
        t = t.reshape(-1, heads, 128)
        return t * torch.rsqrt(t.square().sum(-1, keepdim=True) + 1e-6)

    return (value.reshape(-1, nv, 64), l2norm(key, nk), l2norm(query, nq)), conv_state


def _assert_close(actual: torch.Tensor, want: torch.Tensor) -> None:
    # Within a BF16 step of the exact form, up to a few elements.
    actual, want = actual.float(), want.float()
    assert actual.shape == want.shape and bool(actual.isfinite().all())
    close = (actual - want).abs() <= 1e-2 + 1e-2 * want.abs()
    assert close.float().mean().item() >= 0.99


@pytest.mark.parametrize(
    "lengths",
    [
        (1,),
        (3,),
        (37,),
        (160,),
        (161,),
        (448,),
        (449,),
        (2176,),
        (8192,),
        (544,) * 4,
        (1, 2, 3, 4, 5, 100),
        (3000, 5, 1, 2000, 2, 64),
        (64,) * 40,
        (0, 5, 0, 700),
    ],
)
@pytest.mark.parametrize("dim_first", [False, True])
@pytest.mark.parametrize("column", [0, 2560])
def test_conv_l2norm_matches_reference(lengths, dim_first, column):
    pages, operands = _case(lengths, dim_first, column, seed=sum(lengths))
    conv_state = operands[2]
    before = pages.clone()
    expected, expected_state = _reference(*operands)
    got = cake_gdp_prefill_conv_l2norm(*operands)
    for actual, want in zip(got, expected, strict=True):
        _assert_close(actual, want)
    assert _bits_equal(conv_state, expected_state)
    # Positions past the conv window and the rest of each page are untouched.
    size = m.CHANNELS * STATE_LEN
    assert _bits_equal(pages[:, size:], before[:, size:])
    before_state = before.as_strided(conv_state.shape, conv_state.stride())
    assert _bits_equal(conv_state[..., 3:], before_state[..., 3:])


def test_conv_l2norm_skips_the_null_slot():
    """A sequence on the null slot leaves that slot alone; the other sequences are unaffected."""
    _, operands = _case((50, 60), dim_first=False, column=2560, seed=1)
    x, weight, conv_state, cache_indices, has_initial_state, query_start_loc = operands
    cache_indices[0] = NULL_SLOT
    expected, expected_state = _reference(*operands, null_slot=NULL_SLOT)
    got = cake_gdp_prefill_conv_l2norm(*operands, null_slot=NULL_SLOT)
    for actual, want in zip(got, expected, strict=True):
        _assert_close(actual[50:], want[50:])
    assert _bits_equal(conv_state, expected_state)


def test_conv_l2norm_empty_step():
    _, operands = _case((0,), dim_first=False, column=0, seed=2)
    value, key, query = cake_gdp_prefill_conv_l2norm(*operands)
    assert (
        value.shape == (0, 120, 64)
        and key.shape == (0, 120, 128)
        and query.shape == (0, 40, 128)
    )


def test_conv_l2norm_rejects_other_row_strides():
    _, operands = _case((8,), dim_first=False, column=0, seed=3)
    x = operands[0].contiguous()
    with pytest.raises(ValueError, match="strides"):
        cake_gdp_prefill_conv_l2norm(x, *operands[1:])


def test_warmup_and_support():
    cake_gdp_prefill_conv_l2norm_warmup(torch.device("cuda"))
    device = torch.device("cuda")
    args = (m.HEADS, 64, 128, 4, m.ROW_STRIDE, torch.bfloat16)
    assert is_cake_gdp_prefill_conv_l2norm_supported(device, *args)
    assert not is_cake_gdp_prefill_conv_l2norm_supported(device, (8, 8, 4), *args[1:])
    assert not is_cake_gdp_prefill_conv_l2norm_supported(
        device, *args[:-1], torch.float16
    )
