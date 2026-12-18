# SPDX-License-Identifier: Apache-2.0
"""Metadata-only eligibility checks, including unsupported cross-products."""

import pytest
import torch

from flashinfer.experimental.gdn_factorized_triton import _eligible


def case(n=2048, h=8):
    def buf(*shape, dtype=torch.bfloat16):
        return torch.empty(shape, dtype=dtype, device="meta")

    pool = buf(4, 2 * h, 128, 128)
    return dict(
        q=buf(n, h, 128),
        k=buf(n, h, 128),
        v=buf(n, 2 * h, 128),
        g=buf(n, 2 * h, dtype=torch.float32),
        beta=buf(n, 2 * h, dtype=torch.float32),
        seq=buf(2, dtype=torch.int32),
        pool=pool,
        dest=pool,
        read=buf(1, dtype=torch.int64),
        write=buf(1, dtype=torch.int32),
        out=buf(n, 2 * h, 128),
        checks=None,
        starts=None,
        slots=None,
        capability=(12, 0),
        scale=128**-0.5,
        every=0,
        prefix_lens=None,
        normalize=False,
        use_cp=False,
        linear=True,
    )


@pytest.mark.parametrize("n", [2047, 2048, 2113, 16384, 16385])
@pytest.mark.parametrize("h", [8, 16, 24])
@pytest.mark.parametrize("sm", [(8, 0), (8, 9), (9, 0), (12, 0), (12, 1)])
def test_boundary(n, h, sm):
    inputs = case(n, h)
    inputs["capability"] = sm
    assert _eligible(**inputs) == (
        sm in ((8, 9), (12, 0)) and h in (8, 16) and 2048 <= n <= 16384
    )


@pytest.mark.parametrize(
    "change",
    [
        {"normalize": True},
        {"use_cp": True},
        {"linear": False},
        {"scale": 0.5},
        {"write": None},
        {"read": None},
        {"beta": None},
        {"g": None},
        {"dest": None},
        {"seq": torch.empty(3, device="meta", dtype=torch.int32)},
        {"g": torch.empty(2048, 16, device="meta", dtype=torch.bfloat16)},
        {
            "v": torch.empty(
                2048, 128, 16, device="meta", dtype=torch.bfloat16
            ).transpose(1, 2)
        },
        {"dest": torch.empty(4, 16, 128, 128, device="meta", dtype=torch.bfloat16)},
    ],
)
def test_decline(change):
    assert not _eligible(**(case() | change))


def test_sparse_contract():
    inputs = case()
    padded = torch.empty(4, 17, 128, 128, device="meta", dtype=torch.bfloat16)[:, :16]
    slots = torch.empty(4, device="meta", dtype=torch.int32)
    inputs.update(
        pool=padded,
        dest=padded,
        checks=padded,
        slots=slots,
        starts=slots[:1],
        every=512,
    )
    assert _eligible(**inputs)
    for change in (
        {"capability": (8, 9)},
        {"prefix_lens": slots[:1]},
        {"starts": None},
        {"slots": slots[:3]},
        {"every": 0},
        {"checks": None},
    ):
        assert not _eligible(**(inputs | change))
