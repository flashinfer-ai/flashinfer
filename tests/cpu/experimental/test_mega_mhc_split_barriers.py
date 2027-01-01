"""CPU checks for the split_barriers / launch_epochs pairing of mega mHC plans (#10436)."""

import gc

import pytest
import torch

from flashinfer.experimental.deepgemm_mega_mhc.mega_mhc import (
    SPLIT_BARRIER_WORDS,
    _claim_launch_epochs,
    _claim_split_barriers,
)


class _Plan:
    """Stand-in for MegaMHCPlan: the claim registries hold weak references."""


def _claim_pair(plan, split_barriers, launch_epochs, grid):
    # Same order as MegaMHCPlan.__init__.
    _claim_split_barriers(plan, split_barriers, launch_epochs)
    _claim_launch_epochs(plan, launch_epochs, grid)


def test_claim_split_barriers_requires_shared_launch_epochs():
    barriers = torch.zeros((SPLIT_BARRIER_WORDS,), dtype=torch.uint64)
    epochs_a = torch.zeros((148,), dtype=torch.uint64)
    epochs_b = torch.zeros((148,), dtype=torch.uint64)

    plan_a = _Plan()
    _claim_pair(plan_a, barriers, epochs_a, grid=148)

    # Shared barriers with separate epochs: refused while plan_a is alive.
    with pytest.raises(ValueError, match="must also share launch_epochs"):
        _claim_pair(_Plan(), barriers, epochs_b, grid=148)

    # Sharing both barriers and epochs on the same grid is accepted.
    plan_b = _Plan()
    _claim_pair(plan_b, barriers, epochs_a, grid=148)

    # Shared epochs on a different grid stay refused by _claim_launch_epochs.
    with pytest.raises(ValueError, match="must launch the same grid"):
        _claim_pair(_Plan(), barriers, epochs_a, grid=64)

    del plan_a, plan_b
    gc.collect()


def test_claim_split_barriers_released_once_owners_are_collected():
    barriers = torch.zeros((SPLIT_BARRIER_WORDS,), dtype=torch.uint64)
    epochs_a = torch.zeros((148,), dtype=torch.uint64)
    epochs_b = torch.zeros((148,), dtype=torch.uint64)

    plan_a = _Plan()
    _claim_pair(plan_a, barriers, epochs_a, grid=148)
    with pytest.raises(ValueError, match="must also share launch_epochs"):
        _claim_split_barriers(_Plan(), barriers, epochs_b)

    del plan_a
    gc.collect()

    # No live plan holds the barriers any more, so new epochs may be paired.
    plan_c = _Plan()
    _claim_pair(plan_c, barriers, epochs_b, grid=148)


def test_claim_split_barriers_requires_whole_storage():
    epochs = torch.zeros((148,), dtype=torch.uint64)
    backing = torch.zeros((SPLIT_BARRIER_WORDS + 8,), dtype=torch.uint64)

    for view in (backing[8:], backing[:SPLIT_BARRIER_WORDS]):
        assert view.shape == (SPLIT_BARRIER_WORDS,)
        with pytest.raises(ValueError, match="must own its whole storage"):
            _claim_split_barriers(_Plan(), view, epochs)
