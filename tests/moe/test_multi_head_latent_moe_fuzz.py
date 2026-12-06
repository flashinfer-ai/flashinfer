# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Randomised configurations of the public multi-head latent MoE op (``backend="auto"``) against the PyTorch reference.

Every case draws T in [0, 5000], H in [1, 12], E in [4, 512], K in [1, min(8, E)], D in {64, 128, 256, 512}, I a multiple of
128 in [128, 3072] and a bias skew, keeps only shapes the CuTe DSL backend of this GPU implements (``auto`` must
not fall back to another backend), and checks: no crash, finite output, the oracle error criterion and the top-k agreement of
``test_multi_head_latent_moe._check``, and a bitwise identical rerun.

- ``MHL_MOE_FUZZ_NUM``: number of cases (default 20; 160 with ``MHL_MOE_SLOW=1``)
- ``MHL_MOE_FUZZ_SEED``: seed of the configuration draw (default 0)

The default tier draws E, I and K from small pools so that the per-shape kernel compilations stay shared across cases; the
slow tier draws them from the full ranges. Sizes are capped so that the fp64 oracle (cost ~ T*H*K*D*I) and the weights
(H*E*3*D*I bf16) stay cheap.
"""

import math
import os
import random

import pytest
import torch

from flashinfer.fused_moe.multi_head_latent_moe import api

from . import multi_head_latent_moe_reference as ref
from .test_multi_head_latent_moe import ARCH, SLOW, _check, _op, _poison_allocator

NUM = int(os.environ.get("MHL_MOE_FUZZ_NUM", 160 if SLOW else 20))
SEED = int(os.environ.get("MHL_MOE_FUZZ_SEED", 0))
WEIGHT_BYTES = (4 if SLOW else 1.5) * 2**30
ORACLE_MACS = 1.5e11 if SLOW else 2.5e10  # T*H*K*D*I

pytestmark = pytest.mark.skipif(
    ARCH is None,
    reason="needs an SM90, SM100 or SM120 / SM121 GPU with nvidia-cutlass-dsl",
)


def _draw(rng):
    dim = rng.choice([64, 128, 256, 512])
    if SLOW:
        inter = 128 * rng.randint(1, 24)
        experts = (
            rng.randint(4, 256) if rng.random() < 0.8 else rng.randint(257, 512)
        )  # E > 256: router limit today
        top_k = rng.randint(1, min(8, experts))
    else:
        inter = rng.choice([128, 256, 384, 1280, 3072])
        experts = rng.choice([4, 8, 37, 64, 128, 200, 256, 384, 512])
        top_k = rng.choice([k for k in (1, 2, 4, 6, 8) if k <= experts])
    heads = rng.randint(1, 12)
    tokens = 0 if rng.random() < 0.05 else int(math.exp(rng.uniform(0, math.log(5000))))
    bias_scale = rng.choice([0.0, 0.01, 0.3, 3.0])
    return dict(
        tokens=tokens,
        heads=heads,
        dim=dim,
        inter=inter,
        experts=experts,
        top_k=top_k,
        bias_scale=bias_scale,
    )


def _configs():
    if ARCH is None:
        return []
    rng = random.Random(SEED)
    out = []
    for _ in range(200 * max(NUM, 1)):
        if len(out) == NUM:
            break
        c = _draw(rng)
        if not api._supports(
            ARCH, c["dim"], c["inter"], c["experts"], torch.device("cuda")
        ):
            continue  # auto would not use the CuTe DSL backend of this GPU for this shape
        while (
            c["heads"] * c["experts"] * 3 * c["dim"] * c["inter"] * 2 > WEIGHT_BYTES
            and c["heads"] > 1
        ):
            c["heads"] -= 1
        if c["heads"] * c["experts"] * 3 * c["dim"] * c["inter"] * 2 > WEIGHT_BYTES:
            continue
        macs = c["heads"] * c["top_k"] * c["dim"] * c["inter"]
        c["tokens"] = min(c["tokens"], int(ORACLE_MACS // macs))
        out.append(c)
    return out


def _id(c):
    return "T{tokens}H{heads}D{dim}I{inter}E{experts}K{top_k}b{bias_scale}".format(**c)


CONFIGS = _configs()


@pytest.mark.parametrize(
    "case", range(len(CONFIGS)), ids=[f"{i}-{_id(c)}" for i, c in enumerate(CONFIGS)]
)
def test_fuzz(case):
    c = CONFIGS[case]
    problem = ref.make_problem_on(
        "cuda",
        c["heads"],
        c["tokens"],
        c["dim"],
        c["inter"],
        c["experts"],
        seed=SEED * 1000 + case,
        bias_scale=c["bias_scale"],
    )
    x, gate, bias, w_gate, w_up, w_down = problem
    weights = api.prepare_weights(w_gate, w_up, w_down, gate, backend="auto")
    assert weights.backend == ARCH
    first = _op(x, weights, bias, c["top_k"])
    _check(problem, *first, c["top_k"])
    if (
        case % 4 == 3
    ):  # every 4th case reruns on a poisoned caching allocator (reads of unwritten memory)
        _poison_allocator(0xFF)
    again = _op(x, weights, bias, c["top_k"])
    for a, b in zip(first, again, strict=True):
        assert torch.equal(a, b), "rerun differs"
    # device-state probe: an illegal memory access in the op surfaces here instead of in a later, unrelated case
    probe = torch.arange(1024, device="cuda", dtype=torch.float32).sum()
    assert float(probe) == 1023 * 1024 / 2
