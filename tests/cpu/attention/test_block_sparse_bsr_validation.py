"""CPU checks of the BSR pattern validation in ``BlockSparseAttentionWrapper.plan``.

The FA2/FA3 path views K/V as ``N // C`` pages and uses ``indices`` directly as
page indices, so a block index outside ``[0, N // C)`` must be rejected at plan
time instead of reaching the kernel as an out-of-bounds page read.
"""

import pytest
import torch

from flashinfer import sparse

# M = 32 query rows in R = 16 row blocks, N = 64 keys in C = 16 column blocks:
# MB = 2, NB = 4, valid block indices are 0..3.
M, N, R, C = 32, 64, 16, 16


def _plan(indptr, indices, m=M, n=N, r=R, c=C):
    workspace = torch.empty(1024 * 1024, dtype=torch.uint8)
    wrapper = sparse.BlockSparseAttentionWrapper(workspace, backend="fa2")
    wrapper.plan(
        torch.tensor(indptr, dtype=torch.int32),
        torch.tensor(indices, dtype=torch.int32),
        m,
        n,
        r,
        c,
        1,  # num_qo_heads
        1,  # num_kv_heads
        64,  # head_dim
    )


@pytest.mark.parametrize(
    "indices",
    [
        [0, 4],  # == NB: one page past the end of K/V
        [3, 4],
        [-1, 0],  # negative page index
    ],
)
def test_plan_rejects_out_of_range_block_indices(indices):
    with pytest.raises(ValueError, match="indices out of bound"):
        _plan([0, 1, 2], indices)


@pytest.mark.parametrize("indptr", [[0, 2], [0, 1, 1, 2]])
def test_plan_rejects_indptr_with_wrong_row_count(indptr):
    with pytest.raises(ValueError, match="indptr must have"):
        _plan(indptr, [0, 1])


def test_plan_rejects_n_not_divisible_by_c():
    with pytest.raises(ValueError, match="divisible by C"):
        _plan([0, 1, 2], [0, 1], n=N + 8)


@pytest.mark.parametrize(
    "indptr, indices, m",
    [
        ([0, 1, 2], [0, 3], M),  # largest valid index NB - 1
        ([0, 0, 0], [], M),  # empty pattern
        ([0, 2, 4, 5], [0, 1, 2, 3, 3], M + 1),  # partial last row block
    ],
)
def test_valid_bsr_layout_is_accepted(indptr, indices, m):
    sparse._check_bsr_layout(
        torch.tensor(indptr, dtype=torch.int32),
        torch.tensor(indices, dtype=torch.int32),
        m,
        N,
        R,
        C,
    )
