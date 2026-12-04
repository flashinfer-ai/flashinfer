# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""The launch module of the GDN class gdn.bf16.c64: what its entries refuse and what its first use leaves behind."""

import pytest
import torch

import flashinfer
from flashinfer.batch_invariant.gdn import pool as gdn_pool
from flashinfer.batch_invariant.gdn import spec
from flashinfer.batch_invariant.gdn.pool import get_pool
from flashinfer.utils import get_compute_capability

D = 128
HQ, HV = 4, 8


def _supported():
    if not torch.cuda.is_available():
        return False
    if int((torch.version.cuda or "0").split(".")[0]) < 13:
        return False
    return tuple(get_compute_capability(torch.device("cuda"))) in spec.GDN_ARCHS


pytestmark = pytest.mark.skipif(
    not _supported(),
    reason="the class gdn.bf16.c64 needs SM100 / SM103 / SM107 and CUDA 13",
)


def _inputs(L, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)

    def randn(*shape):
        return torch.randn(*shape, generator=gen, device="cuda")

    q, k, v = (randn(L, h, D).to(torch.bfloat16) for h in (HQ, HQ, HV))
    g = -torch.nn.functional.softplus(randn(L, HV) - 6.0)
    return (q, k, v, g, torch.sigmoid(randn(L, HV))), randn(HV, D, D) * 0.1


def _i32(values):
    return torch.tensor(values, dtype=torch.int32, device="cuda")


def _reference(x, s0):
    q, k, v, g, beta = x
    return flashinfer.chunk_gated_delta_rule(
        q, k, v, g, beta, initial_state=s0[None].clone(), cu_seqlens=_i32([0, q.shape[0]]),
        use_qk_l2norm_in_kernel=True, backend="flashinfer", use_cp=False, gate_domain="log",
    )  # fmt: skip


def _bi(pool, slots, x):
    q, k, v, g, beta = x
    return flashinfer.chunk_gated_delta_rule(
        q, k, v, g, beta, initial_state=pool, state_indices=_i32(slots),
        cu_seqlens=_i32(list(range(len(slots) + 1))) if len(slots) > 1 else None,
        use_qk_l2norm_in_kernel=True, gate_domain="log", batch_invariant=True,
    )  # fmt: skip


def _cut(x, a, b):
    return tuple(t[a:b] for t in x)


def _strided(t):
    wide = torch.zeros((2 * t.shape[0], *t.shape[1:]), dtype=t.dtype, device=t.device)
    return wide[::2]


CASES = {
    "out_fewer_rows": lambda a: a.update(out=a["out"][:1]),
    "out_fewer_heads": lambda a: a.update(out=a["out"][:, : HV // 2].contiguous()),
    "head_dim_64": lambda a: a.update(
        {n: a[n][..., :64].contiguous() for n in ("q", "k", "v", "out")}
    ),
    "g_fewer_rows": lambda a: a.update(g=a["g"][:1]),
    "q_strided_rows": lambda a: a.update(q=_strided(a["q"])),
    "kn_too_small": lambda a: a.update(kn=a["kn"][:1]),
    "nv_rows_strided": lambda a: a.update(nv_rows=_strided(a["nv_rows"])),
    "cnt_strided": lambda a: a.update(cnt=_strided(a["cnt"])),
    "pool_larger_than_side": lambda a: a.update(
        state=torch.zeros(a["cnt"].shape[0] + 2, HV, D, D, device="cuda")
    ),
    "scale_tensor": lambda a: a.update(scale=torch.tensor(D**-0.5, device="cuda")),
}
NAMES = ("q", "k", "v", "g", "beta", "slots", "out", "state", "state_bf16", "cnt", "ring_l", "ring_b", "kn",
         "m_rows", "x_rows", "vks_rows", "nv_rows", "scale")  # fmt: skip


@pytest.mark.parametrize("case", sorted(CASES))
def test_step_entry_refuses_what_it_cannot_index(case):
    """The entry under the nvcc module's name raises before launching, and nothing is written."""
    x, s0 = _inputs(4, 3)
    pool = torch.zeros(3, HV, D, D, device="cuda")
    pool[:2] = s0
    _bi(pool, [0, 1], _cut(x, 0, 2))
    gp = get_pool(pool, HQ)
    q, k, v, g, beta = _cut(x, 2, 4)
    out = torch.full_like(v, 7.0)
    args = dict(
        zip(
            NAMES,
            (q, k, v, g, beta, _i32([0, 1]), out, pool, *gp._side(), D**-0.5),
            strict=True,
        )
    )
    CASES[case](args)
    before = [t.clone() for t in (pool, out, *gp._side())]
    with pytest.raises((RuntimeError, TypeError)):
        gdn_pool._module().gdn_batch_invariant_decode_step(*(args[n] for n in NAMES))
    torch.cuda.synchronize()
    for t, b in zip((pool, out, *gp._side()), before, strict=True):
        assert torch.equal(t, b)


def test_state_kept_for_another_storage_is_not_used():
    """State registered under an address is dropped when the pool found there is another storage (a pool that was
    resized leaves its old address registered until its storage object dies)."""
    x, s0 = _inputs(3, 5)
    ref = _reference(x, s0)
    small = torch.zeros(2, HV, D, D, device="cuda")
    small[0] = s0
    assert torch.equal(_bi(small, [0], _cut(x, 0, 1)), ref[0:1])
    stale = get_pool(small, HQ)
    big = torch.zeros(8, HV, D, D, device="cuda")
    big[5] = s0
    gdn_pool._POOLS[gdn_pool.pool_key(big)] = stale
    guard = torch.full((1 << 20,), 0x5A, dtype=torch.uint8, device="cuda")
    rows = [_bi(big, [5], _cut(x, t, t + 1)) for t in range(3)]
    assert torch.equal(torch.cat(rows), ref)
    assert get_pool(big, HQ) is not stale and get_pool(big, HQ).slots >= 8
    assert bool((guard == 0x5A).all())
    assert get_pool(small, HQ) is stale
    gdn_pool._POOLS.pop(gdn_pool.pool_key(big), None)


def test_first_launches_write_nothing_of_the_callers():
    from flashinfer.batch_invariant.gdn import step

    x, s0 = _inputs(3, 9)
    ref = _reference(x, s0)
    pool = torch.zeros(2, HV, D, D, device="cuda")
    pool[1] = s0
    assert torch.equal(_bi(pool, [1], _cut(x, 0, 1)), ref[0:1])
    gp = get_pool(pool, HQ)
    before = [t.clone() for t in (pool, *gp._side())]
    dev = pool.device
    step._launch_on_no_slot(dev, step._KEYS[dev])
    torch.cuda.synchronize()
    for t, b in zip((pool, *gp._side()), before, strict=True):
        assert torch.equal(t, b)
    assert torch.equal(_bi(pool, [1], _cut(x, 1, 2)), ref[1:2])
