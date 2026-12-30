# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tree-structured speculative verify on the state-updating ``recurrent_kda`` path."""

import os
import subprocess
import sys
import warnings

import pytest
import torch

import flashinfer
from flashinfer.kda_decode import recurrent_kda as recurrent_kda_decode
from flashinfer.utils import get_compute_capability

from tests.gdn.test_helpers.spec_tree import TREES, batch_parents

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or get_compute_capability(torch.device("cuda"))[0] != 10,
    reason="recurrent_kda requires SM100-family GPUs",
)

H = 4
HV = 8
D = 128
T = 8
STATE_DTYPES = [torch.float32, torch.bfloat16]


def _make_inputs(n, seed, t=T, num_slots=None):
    gen = torch.Generator(device="cuda").manual_seed(seed)

    def rnd(*shape, scale=1.0):
        x = torch.randn(*shape, device="cuda", generator=gen) * scale
        return x.to(torch.bfloat16)

    q = rnd(1, n * t, H, D)
    k = rnd(1, n * t, H, D)
    v = rnd(1, n * t, HV, D)
    g = (-torch.rand(1, n * t, HV, D, device="cuda", generator=gen) * 0.3).to(
        torch.bfloat16
    )
    beta = torch.rand(1, n * t, HV, device="cuda", generator=gen).to(torch.bfloat16)
    cu = torch.arange(0, n * t + 1, t, dtype=torch.int32, device="cuda")
    num_slots = num_slots or n * t + 3
    return dict(q=q, k=k, v=v, g=g, beta=beta, cu_seqlens=cu), num_slots, gen


def _make_pool(num_slots, dtype, gen):
    pool = torch.randn(num_slots, HV, D, D, device="cuda", generator=gen) * 0.1
    return pool.to(dtype)


def _slots(n, t=T, offset=1):
    return (torch.arange(n * t, dtype=torch.int32, device="cuda") + offset).reshape(
        n, t
    )


def _node_step(state, qt, kt, vt, gt, bt):
    """One delta-rule step in fp64: ``state`` is ``[HV, V, K]``."""
    scale = D**-0.5
    qn = qt / torch.sqrt((qt * qt).sum(-1, keepdim=True) + 1e-6) * scale
    kn = kt / torch.sqrt((kt * kt).sum(-1, keepdim=True) + 1e-6)
    qn = qn.repeat_interleave(HV // H, 0)
    kn = kn.repeat_interleave(HV // H, 0)
    state = state * torch.exp(gt)[:, None, :]
    pred = torch.einsum("hvk,hk->hv", state, kn)
    state = state + bt[:, None, None] * (vt - pred)[:, :, None] * kn[:, None, :]
    out = torch.einsum("hvk,hk->hv", state, qn)
    return state, out


def _reference(inp, pool0, slots, parents, n, t=T, root_state=None):
    """fp64 per-node ancestor replay: returns outputs ``[n*t, HV, V]`` and states."""
    f = lambda x: x.double()  # noqa: E731
    q, k, v, g, beta = (f(inp[x][0]) for x in ("q", "k", "v", "g", "beta"))
    outs = torch.zeros(n * t, HV, D, dtype=torch.float64, device="cuda")
    states = {}
    for i in range(n):
        init = (
            root_state[i]
            if root_state is not None
            else f(pool0[int(slots[i, 0])]).clone()
        )
        post = {}
        for j in range(t):
            p = int(parents[i][j])
            if slots[i, j] < 0 or (j > 0 and p not in post):
                continue
            src = init if j == 0 else post[p]
            idx = i * t + j
            post[j], outs[idx] = _node_step(
                src, q[idx], k[idx], v[idx], g[idx], beta[idx]
            )
            states[(i, j)] = post[j]
    return outs, states


def _run(inp, pool, slots, parents, api=flashinfer.recurrent_kda, **extra):
    kwargs = dict(
        **inp,
        initial_state=pool,
        ssm_state_indices=slots,
        num_spec_tokens=slots.shape[1] - 1,
        use_gate_in_kernel=False,
        verify_parents=parents,
    )
    kwargs.update(extra)
    out, _ = api(**kwargs)
    return out


def _rel(a, b):
    return ((a.double() - b.double()).abs().max() / b.double().abs().max()).item()


@pytest.mark.parametrize("state_dtype", STATE_DTYPES)
@pytest.mark.parametrize("name", list(TREES))
def test_tree_matches_ancestor_replay_oracle(name, state_dtype):
    n = 3
    inp, num_slots, gen = _make_inputs(n, seed=11)
    pool = _make_pool(num_slots, state_dtype, gen)
    pool0 = pool.clone()
    slots = _slots(n)
    parents = batch_parents(TREES[name], n, device="cuda")
    out = _run(inp, pool, slots, parents)
    ref_out, ref_states = _reference(inp, pool0, slots, parents.tolist(), n)
    tol = 2e-2 if state_dtype == torch.bfloat16 else 1e-2
    assert _rel(out[0], ref_out) < tol
    state_tol = 3e-2 if state_dtype == torch.bfloat16 else 1e-4
    for (i, j), st in ref_states.items():
        assert _rel(pool[int(slots[i, j])], st) < state_tol, (i, j)


def test_tree_differs_from_chain_where_it_forks():
    n = 2
    inp, num_slots, gen = _make_inputs(n, seed=12)
    pool = _make_pool(num_slots, torch.float32, gen)
    slots = _slots(n)
    chain = _run(inp, pool.clone(), slots, None)
    tree = _run(inp, pool.clone(), slots, batch_parents(TREES["star"], n, "cuda"))
    assert not torch.equal(chain, tree)
    same = [0, 1]
    for row in range(n):
        base = row * T
        assert torch.equal(chain[0, base : base + 2], tree[0, base : base + 2]), same


@pytest.mark.parametrize("state_dtype", STATE_DTYPES)
def test_chain_parents_are_bit_identical_to_no_parents(state_dtype):
    n = 3
    inp, num_slots, gen = _make_inputs(n, seed=13)
    pool = _make_pool(num_slots, state_dtype, gen)
    slots = _slots(n)
    pool_a, pool_b = pool.clone(), pool.clone()
    out_a = _run(inp, pool_a, slots, None)
    out_b = _run(inp, pool_b, slots, batch_parents(TREES["chain"], n, "cuda"))
    assert torch.equal(out_a, out_b)
    assert torch.equal(pool_a, pool_b)


def test_root_parent_zero_equals_root_parent_minus_one():
    n = 2
    inp, num_slots, gen = _make_inputs(n, seed=14)
    pool = _make_pool(num_slots, torch.float32, gen)
    slots = _slots(n)
    tree = list(TREES["topk4_depth2"])
    zero_root = [0] + tree[1:]
    pool_a, pool_b = pool.clone(), pool.clone()
    out_a = _run(inp, pool_a, slots, batch_parents(tree, n, "cuda"))
    out_b = _run(inp, pool_b, slots, batch_parents(zero_root, n, "cuda"))
    assert torch.equal(out_a, out_b)
    assert torch.equal(pool_a, pool_b)


@pytest.mark.parametrize("state_dtype", STATE_DTYPES)
def test_commit_of_an_accepted_leaf_seeds_the_next_round(state_dtype):
    n = 3
    inp, num_slots, gen = _make_inputs(n, seed=15)
    pool = _make_pool(num_slots, state_dtype, gen)
    pool0 = pool.clone()
    slots = _slots(n)
    tree = TREES["topk2_depth4"]
    parents = batch_parents(tree, n, "cuda")
    _run(inp, pool, slots, parents)
    _, states = _reference(inp, pool0, slots, parents.tolist(), n)

    accepted_leaf = torch.tensor([7, 4, 0], dtype=torch.int32, device="cuda")
    inp2, _, _ = _make_inputs(n, seed=16)
    out2 = _run(
        inp2,
        pool,
        slots,
        None,
        num_accepted_tokens=accepted_leaf + 1,
    )
    root_state = [states[(i, int(accepted_leaf[i]))] for i in range(n)]
    pool_ref = pool0.clone()
    ref_out, _ = _reference(
        inp2, pool_ref, slots, [list(range(-1, T - 1))] * n, n, root_state=root_state
    )
    tol = 3e-2 if state_dtype == torch.bfloat16 else 1e-2
    assert _rel(out2[0], ref_out) < tol


def test_tree_round_after_commit_with_accepted_tokens():
    n = 3
    inp, num_slots, gen = _make_inputs(n, seed=23)
    pool = _make_pool(num_slots, torch.float32, gen)
    pool0 = pool.clone()
    slots = _slots(n)
    parents = batch_parents(TREES["topk2_depth4"], n, "cuda")
    _run(inp, pool, slots, parents)
    _, states = _reference(inp, pool0, slots, parents.tolist(), n)
    leaf = torch.tensor([7, 4, 3], dtype=torch.int32, device="cuda")
    inp2, _, _ = _make_inputs(n, seed=24)
    parents2 = batch_parents(TREES["lopsided"], n, "cuda")
    out2 = _run(inp2, pool, slots, parents2, num_accepted_tokens=leaf + 1)
    root_state = [states[(i, int(leaf[i]))] for i in range(n)]
    ref_out, ref_states = _reference(
        inp2, pool0, slots, parents2.tolist(), n, root_state=root_state
    )
    assert _rel(out2[0], ref_out) < 1e-2
    for i in range(n):
        for j in range(T):
            assert _rel(pool[int(slots[i, j])], ref_states[(i, j)]) < 1e-4, (i, j)


def test_random_trees_at_t16_match_the_oracle():
    import random

    rng = random.Random(7)
    n, t = 4, 16
    inp, num_slots, gen = _make_inputs(n, seed=25, t=t)
    for _ in range(3):
        pool = _make_pool(num_slots, torch.float32, gen)
        pool0 = pool.clone()
        slots = _slots(n, t)
        tree = [-1] + [rng.randrange(0, i) for i in range(1, t)]
        parents = batch_parents(tree, n, "cuda")
        out = _run(inp, pool, slots, parents)
        ref_out, ref_states = _reference(inp, pool0, slots, parents.tolist(), n, t=t)
        assert _rel(out[0], ref_out) < 1e-2, tree
        for i in range(n):
            for j in range(t):
                assert _rel(pool[int(slots[i, j])], ref_states[(i, j)]) < 1e-4, tree


def test_minus_one_below_the_root_continues_from_the_previous_token():
    n = 2
    inp, num_slots, gen = _make_inputs(n, seed=26)
    pool = _make_pool(num_slots, torch.float32, gen)
    slots = _slots(n)
    base = [-1, 0, 1, 1, 3, 3, 5, 2]
    marked = [-1, 0, -1, 1, 3, 3, 5, 2]
    out_marked = _run(inp, pool.clone(), slots, batch_parents(marked, n, "cuda"))
    out_chain_edge = _run(inp, pool.clone(), slots, batch_parents(base, n, "cuda"))
    assert torch.equal(out_marked, out_chain_edge)


@pytest.mark.parametrize("bad", [(3, 3), (4, 6), (6, 7)])
def test_out_of_range_parent_continues_from_the_previous_token(bad):
    n = 2
    inp, num_slots, gen = _make_inputs(n, seed=28)
    pool = _make_pool(num_slots, torch.float32, gen)
    slots = _slots(n)
    node, parent = bad
    base = [-1, 0, 1, 1, 3, 3, 5, 2]
    broken = list(base)
    broken[node] = parent
    fixed = list(base)
    fixed[node] = node - 1
    pool_a, pool_b = pool.clone(), pool.clone()
    out_a = _run(inp, pool_a, slots, batch_parents(broken, n, "cuda"))
    out_b = _run(inp, pool_b, slots, batch_parents(fixed, n, "cuda"))
    assert torch.equal(out_a, out_b)
    assert torch.equal(pool_a, pool_b)


def test_parent_with_slot_minus_one_continues_from_the_previous_token():
    n = 2
    inp, num_slots, gen = _make_inputs(n, seed=29)
    pool = _make_pool(num_slots, torch.float32, gen)
    slots = _slots(n).clone()
    slots[:, 2] = -1
    tree = [-1, 0, 1, 0, 3, 2, 5, 6]
    chain_edge = [-1, 0, 1, 0, 3, 4, 5, 6]
    pool_a, pool_b = pool.clone(), pool.clone()
    out_a = _run(inp, pool_a, slots, batch_parents(tree, n, "cuda"))
    out_b = _run(inp, pool_b, slots, batch_parents(chain_edge, n, "cuda"))
    assert torch.equal(out_a, out_b)
    assert torch.equal(pool_a, pool_b)


def test_non_tensor_parents_raise_type_error():
    n = 1
    inp, num_slots, gen = _make_inputs(n, seed=27)
    pool = _make_pool(num_slots, torch.float32, gen)
    with pytest.raises(TypeError):
        _run(inp, pool, _slots(n), list(TREES["chain"]))


def test_padded_rows_and_inactive_nodes_stay_in_bounds():
    n = 4
    inp, num_slots, gen = _make_inputs(n, seed=17)
    pool = _make_pool(num_slots, torch.float32, gen)
    slots = _slots(n).clone()
    slots[1, :] = -1
    slots[2, 3] = -1
    slots[2, 6:] = -1
    parents = batch_parents(TREES["lopsided"], n, "cuda")
    used = {int(s) for s in slots.flatten().tolist() if s >= 0}
    canary = pool.clone()
    out = _run(inp, pool, slots, parents)
    torch.cuda.synchronize()
    for slot in range(num_slots):
        if slot not in used:
            assert torch.equal(pool[slot], canary[slot]), slot
    assert torch.equal(out[0, T : 2 * T], torch.zeros_like(out[0, T : 2 * T]))
    pool0 = canary
    ref_out, ref_states = _reference(inp, pool0, slots, parents.tolist(), n)
    assert {j for i, j in ref_states if i == 2} == {0, 1, 2}
    for (i, j), st in ref_states.items():
        assert _rel(out[0, i * T + j], ref_out[i * T + j]) < 1e-2, (i, j)
        assert _rel(pool[int(slots[i, j])], st) < 1e-4, (i, j)


def test_batched_spec_form_matches_the_oracle():
    n = 3
    inp, _, gen = _make_inputs(n, seed=18)
    pool = _make_pool(n * T, torch.float32, gen)
    pool0 = pool.clone()
    parents = batch_parents(TREES["fork_at_root"], n, "cuda")
    out, _ = flashinfer.recurrent_kda(
        inp["q"].reshape(n, T, H, D),
        inp["k"].reshape(n, T, H, D),
        inp["v"].reshape(n, T, HV, D),
        inp["g"].reshape(n, T, HV, D),
        inp["beta"].reshape(n, T, HV),
        initial_state=pool,
        num_spec_tokens=T - 1,
        use_gate_in_kernel=False,
        verify_parents=parents,
    )
    slots = torch.arange(n * T, dtype=torch.int32).reshape(n, T)
    ref_out, _ = _reference(inp, pool0, slots, parents.tolist(), n)
    assert _rel(out.reshape(n * T, HV, D), ref_out) < 1e-2


def test_deprecated_decode_facade_accepts_verify_parents():
    n = 2
    inp, num_slots, gen = _make_inputs(n, seed=19)
    pool = _make_pool(num_slots, torch.float32, gen)
    slots = _slots(n)
    parents = batch_parents(TREES["star"], n, "cuda")
    out_new = _run(inp, pool.clone(), slots, parents)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        out_old = _run(inp, pool.clone(), slots, parents, api=recurrent_kda_decode)
    assert torch.equal(out_new, out_old)


def test_unsupported_combinations_raise():
    n = 2
    inp, num_slots, gen = _make_inputs(n, seed=20)
    pool = _make_pool(num_slots, torch.float32, gen)
    slots = _slots(n)
    parents = batch_parents(TREES["star"], n, "cuda")
    with pytest.raises(ValueError, match="verify_parents"):
        _run(inp, pool, slots, parents, backend="cake")
    with pytest.raises(ValueError, match="verify_parents"):
        _run(inp, pool, slots, parents, disable_state_update=True)
    with pytest.raises(ValueError, match="verify_parents"):
        _run(inp, pool, slots, parents, num_spec_tokens=None)
    with pytest.raises(TypeError, match="int32"):
        _run(inp, pool, slots, parents.long())
    with pytest.raises(ValueError, match="shape"):
        _run(inp, pool, slots, parents[:, :-1].contiguous())
    with pytest.raises(ValueError, match="shape"):
        _run(inp, pool, slots, parents[:1].contiguous())
    with pytest.raises(flashinfer.batch_invariant.BatchInvariantUnsupportedError):
        _run(inp, pool, slots, parents, batch_invariant=True)


_CHILD = """
import torch, flashinfer
n, T, H, HV, D = 1, 4, 4, 8, 128
q = torch.randn(1, n*T, H, D, device='cuda').bfloat16()
k = torch.randn(1, n*T, H, D, device='cuda').bfloat16()
v = torch.randn(1, n*T, HV, D, device='cuda').bfloat16()
g = (-torch.rand(1, n*T, HV, D, device='cuda')*0.3).bfloat16()
beta = torch.rand(1, n*T, HV, device='cuda').bfloat16()
pool = torch.zeros(8, HV, D, D, device='cuda')
cu = torch.arange(0, n*T+1, T, dtype=torch.int32, device='cuda')
slots = torch.arange(1, n*T+1, dtype=torch.int32, device='cuda').reshape(n, T)
parents = torch.tensor([[PARENTS]], dtype=torch.int32, device='cuda')
flashinfer.recurrent_kda(q, k, v, g, beta, initial_state=pool, cu_seqlens=cu,
    ssm_state_indices=slots, num_spec_tokens=T-1, use_gate_in_kernel=False,
    verify_parents=parents)
torch.cuda.synchronize()
"""


def _run_child_with_validation(parents):
    env = dict(os.environ, FLASHINFER_VALIDATE_VERIFY_PARENTS="1")
    code = _CHILD.replace("PARENTS", ",".join(str(p) for p in parents))
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=900,
        env=env,
    )


def test_validation_flag_accepts_trees_and_rejects_bad_parents():
    good = _run_child_with_validation([-1, 0, 0, 1])
    assert good.returncode == 0, good.stdout + good.stderr
    for bad_parents in ([-1, 2, 1, 2], [-1, 0, -1, 1]):
        bad = _run_child_with_validation(bad_parents)
        combined = bad.stdout + bad.stderr
        assert bad.returncode != 0, combined
        assert any(
            marker in combined
            for marker in (
                "device-side assert",
                "CUDA error",
                "CUDA Error Code: 710",
                "_assert_async_cuda_kernel",
            )
        ), combined
