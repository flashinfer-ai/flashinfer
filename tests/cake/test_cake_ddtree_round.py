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
"""GPU behavior of ``flashinfer.cake_ddtree_round`` against the plain-torch
reference in ``cake_ddtree_round_reference``.

- Tree build alone: integer outputs exact and ``node_score`` within float32
  accumulation order (``atol 1e-4``, ``rtol 1e-6``) on random proposals whose
  every decision gap is at least ``GAP``.
- Greedy accept alone: forced trees accepting 1 to 16 rows; every output and
  every committed state byte exact, the GDN states within ``1e-5``.
- Whole round, full depth (every layer writes its residual): two rounds run
  to run and as CUDA-graph replays bitwise equal; the tree exactly the
  reference tree of the draft's outputs and the commit exactly the reference
  commit of the verify's outputs.
- A round after a lone draft launch bitwise equal to the round without it.
- Whole round at the owner's shapes against the float32 reference, on the
  model whose base layers and draft layers 1-4 write no residual: every
  layer still runs, and the reference follows the kernels to rounding.  At
  full depth it does not: a W4A4 network turns one rounding difference into
  a flipped E2M1 activation code, the next layer's inputs move and more codes
  flip, so a float32 reference and the kernels drift apart layer by layer.
"""

from __future__ import annotations

import gc
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
import cake_ddtree_round_reference as ref  # noqa: E402

TARGETS = ("sm_110a", "sm_120a", "sm_121a")


def _target():
    if not torch.cuda.is_available():
        return None
    from flashinfer.cake_ddtree_round import target_for

    try:
        return target_for(0)
    except RuntimeError:
        return None


pytestmark = pytest.mark.skipif(
    _target() not in TARGETS,
    reason="cake_ddtree_round ships for sm_110a, sm_120a, sm_121a",
)

OWNER_SHAPES = [(32, 4096), (32, 8192), (64, 4096), (64, 8192)]
CAPACITY = 8320  # base_len + n_tree <= capacity for every owner shape; a multiple of 64
ACCEPTED = 5  # the previous round's accepted rows of the random state

# The whole-round comparisons with the float32 reference run on the model
# whose base layers write no residual and whose draft layers 1-4 write none
# (``reference_model``): at full depth one rounding difference flips 4-bit
# activation codes and the two diverge.  Bounds: twice the largest error
# measured on RTX 5090, GB10 and Thor at the owner's shapes (max |y - r| /
# max |r| for tensors, absolute logits for the two shortfalls), raised to a
# floor where that is smaller: 2**-10 for half-precision tensors, 2**-20 for
# float32 ones and 1e-2 logits (logits are ~20 in magnitude) for the argmax.
WRITING_BASE_LAYERS = 0
WRITING_DRAFT_LAYERS = 1
TOL = {
    "top16_shortfall": 0.93,  # measured 0.4602
    "unary_at_id": 1.75,  # measured 0.8743
    "z16": 0.041,  # measured 0.02010
    "draft_kv": 0.011,  # measured 0.005199
    "argmax_shortfall": 1e-2,  # measured 0
    "tap_tree": 2**-10,  # measured 0
    "kv_tree": 2**-10,  # measured 4.284e-4
    "conv_x_tree": 2**-10,  # measured 0
    "stash_kNorm": 2**-20,  # measured 7.142e-8
    "stash_gamma": 3.4e-4,  # measured 1.695e-4
    "stash_beta": 4.2e-4,  # measured 2.078e-4
    "stash_v": 2**-10,  # measured 0
}


def _host():
    import flashinfer.cake_ddtree_round as host

    return host


@pytest.fixture(autouse=True)
def _float32_matmul():
    """The reference's float32 products in IEEE float32, not TF32: PyTorch
    containers set ``TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1``, which runs them in
    TF32 unless ``allow_tf32`` is cleared."""
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    yield
    torch.backends.cuda.matmul.allow_tf32 = previous


class _Models:
    """The module's random model from seed 0, at full depth or reduced (the
    output projections of base layers 0-63 and draft layers 1-4 zero, see
    ``make_model``), one at a time: a request for the other variant drops the
    held model before it builds the new one.  No test changes a model, so the
    tests run in any order and the process never holds two models."""

    def __init__(self) -> None:
        self.reduced: bool | None = None
        self.model: tuple | None = None

    def get(self, reduced: bool | None) -> tuple:
        """The model, ``reduced`` or not; ``None`` takes the held one."""
        if reduced is None:
            reduced = bool(self.reduced)
        if self.reduced != reduced:
            self.reduced, self.model = None, None
            gc.collect()
            host = _host()
            self.model = ref.make_model(
                capacity=CAPACITY,
                seed=0,
                gx_width=(host._gx_width("draft"), host._gx_width("verify")),
                writing_base_layers=WRITING_BASE_LAYERS if reduced else None,
                writing_draft_layers=WRITING_DRAFT_LAYERS if reduced else None,
            )
            self.reduced = reduced
        return self.model


@pytest.fixture(scope="module")
def models():
    return _Models()


@pytest.fixture
def model(models):
    """The full-depth model: every layer writes its residual."""
    return models.get(reduced=False)


# ---------------------------------------------------------------------------
# Tree build alone
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_tree", [32, 64])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_tree_build(n_tree, seed):
    host = _host()
    dev = torch.device("cuda", 0)
    base_len = [17, 4095, 8191][seed]
    inp, want = ref.draw_build_inputs(ref.HEAD_VOCAB, seed, n_tree, 4, base_len)
    i32 = dict(dtype=torch.int32, device=dev)
    out = {
        "node_token": torch.full((64,), 7, **i32),
        "node_parent": torch.full((64,), 7, **i32),
        "node_depth": torch.full((64,), 7, **i32),
        "verify_pos": torch.full((64,), 7, **i32),
        "node_score": torch.full((64,), 7.0, dtype=torch.float32, device=dev),
        "anc_mask": torch.full((64, 2), 7, **i32),
        "valid_count": torch.full((1,), 7, **i32),
    }
    values = {
        "support_ids": inp["support_ids"], "unary_values": inp["unary_values"],
        "selector_z": inp["selector_z"], "anchor_token": torch.tensor([inp["anchor_token"]], **i32),
        "base_len": torch.tensor([base_len], **i32), "pred_codebook": inp["pred"], "succ_codebook": inp["succ"],
        "n_tree": n_tree, **out, "cand_token": None, "cand_logp": None, "cand_state": None,
    }  # fmt: skip
    host._prepare_stage("build", values, n_tree=n_tree, device=dev)()
    torch.cuda.synchronize()
    assert int(out["valid_count"][0]) == want.valid_count
    for k in ("node_token", "node_parent", "node_depth", "verify_pos", "anc_mask"):
        torch.testing.assert_close(
            out[k].cpu(), getattr(want, k).cpu(), rtol=0, atol=0, msg=k
        )
    torch.testing.assert_close(
        out["node_score"].cpu(), want.node_score.cpu(), rtol=1e-6, atol=1e-4
    )


# ---------------------------------------------------------------------------
# Greedy accept alone
# ---------------------------------------------------------------------------


def _accept_inputs(
    n_tree: int, nodes: int, accept: int, seed: int, base_len: int, capacity: int
):
    dev = torch.device("cuda", 0)
    gen = torch.Generator(device=dev).manual_seed(seed)
    host = _host()
    tree, argmax = ref.forced_tree(nodes, accept, seed, base_len, 1000, device=dev)
    nan = float("nan")

    def rnd(shape, dtype=torch.float16):
        return torch.randn(shape, generator=gen, device=dev).to(dtype)

    stash = dict(
        kNorm=torch.nn.functional.normalize(torch.randn((ref.GDN_LAYERS, 64, ref.NK, ref.DK), generator=gen, device=dev), dim=-1),
        gamma=torch.rand((ref.GDN_LAYERS, 64, ref.NV), generator=gen, device=dev) * 0.5 + 0.5,
        beta=torch.rand((ref.GDN_LAYERS, 64, ref.NV), generator=gen, device=dev),
        v=rnd((ref.GDN_LAYERS, 64, ref.NV, ref.DV)),
    )  # fmt: skip
    kv = torch.full(
        (ref.ATTN_LAYERS, 2, 4, capacity, 256), nan, dtype=torch.float16, device=dev
    )
    kv[:, :, :, :base_len] = rnd((ref.ATTN_LAYERS, 2, 4, base_len, 256))
    state = {
        "kv_cache": kv,
        "gdn_state": torch.rand(
            (ref.GDN_LAYERS, ref.NV, ref.DK, ref.DV), generator=gen, device=dev
        )
        * 2
        - 1,
        "conv_state": rnd((ref.GDN_LAYERS, ref.CONV_DIM, ref.CONV_WIDTH)),
        "tap_hidden": rnd((16, ref.TAP_DIM)),
        "base_len": torch.tensor([base_len], dtype=torch.int32, device=dev),
        "accepted_count": torch.tensor([-1], dtype=torch.int32, device=dev),
        "anchor_token": torch.tensor([-1], dtype=torch.int32, device=dev),
    }
    rows = {
        "tap_tree": rnd((64, ref.TAP_DIM)),
        "kv_tree": rnd((ref.ATTN_LAYERS, 2, 4, 64, 256)),
        "conv_x_tree": rnd((ref.GDN_LAYERS, 64, ref.CONV_DIM)),
        "gdn_stash": ref.pack_gdn_stash(stash),
    }
    assert rows["gdn_stash"].shape[-1] == host.STASH_CELL
    return tree, argmax, stash, state, rows


@pytest.mark.parametrize("n_tree", [32, 64])
@pytest.mark.parametrize("accept", [1, 7, 16])
def test_tree_accept(n_tree, accept):
    host = _host()
    dev = torch.device("cuda", 0)
    nodes = n_tree
    base_len = 4096 + accept
    capacity = 4096 + 128
    tree, argmax, stash, state, rows = _accept_inputs(
        n_tree, nodes, accept, 7 * accept + n_tree, base_len, capacity
    )
    want = ref.tree_accept(tree.node_token, tree.node_parent, argmax, tree.valid_count, rows["tap_tree"],
                           rows["kv_tree"], stash, rows["conv_x_tree"], state["kv_cache"], state["gdn_state"],
                           state["conv_state"], state["tap_hidden"], base_len)  # fmt: skip
    i32 = dict(dtype=torch.int32, device=dev)
    outs = {"accept_idx": torch.full((16,), 7, **i32), "out_tokens": torch.full((17,), 7, **i32),
            "ticket": torch.zeros((1,), **i32)}  # fmt: skip
    values = {
        "node_token": tree.node_token, "node_parent": tree.node_parent, "node_argmax": argmax,
        "valid_count": torch.tensor([tree.valid_count], **i32), **rows, **state, **outs, "C": capacity,
    }  # fmt: skip
    host._prepare_stage("accept", values, n_tree=n_tree, device=dev)()
    torch.cuda.synchronize()
    A = int(want["accepted_count"][0])
    assert accept == A
    for k in (
        "kv_cache",
        "conv_state",
        "tap_hidden",
        "base_len",
        "accepted_count",
        "anchor_token",
    ):
        assert torch.equal(state[k].view(torch.uint8), want[k].view(torch.uint8)), k
    assert torch.equal(outs["accept_idx"], want["accept_idx"])
    assert torch.equal(outs["out_tokens"][:A], want["out_tokens"][:A])
    assert int(outs["ticket"][0]) == 0
    torch.testing.assert_close(state["gdn_state"], want["gdn_state"], rtol=0, atol=1e-5)


# ---------------------------------------------------------------------------
# Whole round
# ---------------------------------------------------------------------------


def _round(model, n_tree: int, state: dict):
    host = _host()
    draft, base, codebooks = model
    ws = host.allocate_workspace(n_tree, state["kv_cache"].device)
    rnd = host.prepare(draft, base, codebooks, state, ws, n_tree=n_tree, vocab=ref.HEAD_VOCAB,
                       mask_token=ref.MASK_TOKEN)  # fmt: skip
    return rnd, ws


def _bytes_equal(a: dict, b: dict) -> list:
    """The keys whose tensors differ in any byte."""
    return [
        k
        for k in a
        if not torch.equal(
            a[k].contiguous().view(torch.uint8), b[k].contiguous().view(torch.uint8)
        )
    ]


def _outputs(ws: dict) -> list:
    return [k for k in ws if k.startswith(("tree.", "accept.")) or k in (
        "draft.support_ids", "draft.unary_values", "draft.z16", "verify.node_argmax", "verify.tap_tree",
        "verify.kv_tree", "verify.conv_x_tree", "verify.gdn_stash")]  # fmt: skip


def _check_build(
    ws: dict, state0: dict, codebooks: dict, n_tree: int, base_len: int
) -> int:
    """The tree is the reference tree of the draft's outputs (exact where every decision gap is at least GAP)."""
    dev = ws["tree.valid_count"].device
    t = ref.tree_build(ws["draft.support_ids"], ws["draft.unary_values"], ws["draft.z16"][: ref.ROWS],
                       int(state0["anchor_token"][0]), base_len, codebooks["pred_codebook"],
                       codebooks["succ_codebook"], n_tree, 4)  # fmt: skip
    tree = {k[5:]: v for k, v in ws.items() if k.startswith("tree.")}
    vc = int(tree["valid_count"][0])
    assert 1 <= vc <= n_tree
    if t.rank_gap >= ref.GAP and t.choice_gap >= ref.GAP:
        assert vc == t.valid_count
        for k in ("node_token", "node_parent", "node_depth", "verify_pos", "anc_mask"):
            assert torch.equal(tree[k], getattr(t, k).to(dev)), k
        torch.testing.assert_close(
            tree["node_score"], t.node_score.to(dev), rtol=1e-6, atol=1e-4
        )
    return vc


def _check_accept(ws: dict, state: dict, state0: dict, base_len: int, vc: int) -> None:
    """The commit is exactly the reference commit of the verify's outputs (GDN states within 1e-5)."""
    st = ref.unpack_stash(ws["verify.gdn_stash"])
    want = ref.tree_accept(ws["tree.node_token"], ws["tree.node_parent"], ws["verify.node_argmax"], vc,
                           ws["verify.tap_tree"], ws["verify.kv_tree"], st, ws["verify.conv_x_tree"],
                           state0["kv_cache"], state0["gdn_state"], state0["conv_state"], state0["tap_hidden"],
                           base_len)  # fmt: skip
    A = int(want["accepted_count"][0])
    for k in (
        "kv_cache",
        "conv_state",
        "tap_hidden",
        "base_len",
        "accepted_count",
        "anchor_token",
    ):
        assert torch.equal(state[k].view(torch.uint8), want[k].view(torch.uint8)), k
    assert torch.equal(ws["accept.accept_idx"], want["accept_idx"])
    assert torch.equal(ws["accept.out_tokens"][:A], want["out_tokens"][:A])
    torch.testing.assert_close(state["gdn_state"], want["gdn_state"], rtol=0, atol=1e-5)


def _reduced(model) -> bool:
    """Whether any output projection the reduced model zeroes is zero."""
    draft, base, _ = model
    return not all(
        bool(t.any())
        for t in (
            base["mix_W"][WRITING_BASE_LAYERS],
            base["down_W"][WRITING_BASE_LAYERS],
            draft["o_W"][WRITING_DRAFT_LAYERS],
            draft["down_W"][WRITING_DRAFT_LAYERS],
        )
    )


@pytest.mark.parametrize("n_tree", [32, 64])
def test_round_repeat_and_graph(model, n_tree):
    """The full-depth model (every layer writes its residual): two rounds
    eagerly, twice from the same state, and as replays of one captured CUDA
    graph, every state and output byte equal after each round; the first
    round's tree and commit exactly the references of its draft and verify
    outputs."""
    assert not _reduced(model), "the model fixture is not at full depth"
    _, _, codebooks = model
    base_len = 4096
    state0 = ref.make_state(
        capacity=CAPACITY, base_len=base_len, accepted=ACCEPTED, seed=11 + n_tree
    )
    runs = []
    for mode in ("eager", "eager", "graph"):
        state = {k: v.clone() for k, v in state0.items()}
        rnd, ws = _round(model, n_tree, state)
        snaps = []
        if mode == "graph":
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            g = torch.cuda.CUDAGraph()
            with torch.cuda.stream(side), torch.cuda.graph(g, stream=side):
                rnd.run()
            torch.cuda.current_stream().wait_stream(side)
            torch.cuda.synchronize()
            assert not _bytes_equal(state, state0), "the capture launched work"
        for r in range(2):
            if mode == "graph":
                g.replay()
            else:
                rnd.run()
            torch.cuda.synchronize()
            outputs = {k: ws[k] for k in _outputs(ws)}
            if not runs:  # the first eager run is the record
                if r == 0:
                    vc = _check_build(ws, state0, codebooks, n_tree, base_len)
                    _check_accept(ws, state, state0, base_len, vc)
                snaps.append(
                    (
                        {k: v.clone() for k, v in state.items()},
                        {k: v.clone() for k, v in outputs.items()},
                    )
                )
            else:
                s0, w0 = runs[0][r]
                assert not _bytes_equal(s0, state), f"{mode} round {r}: state differs"
                assert not _bytes_equal(w0, outputs), (
                    f"{mode} round {r}: outputs differ"
                )
        runs.append(snaps)
        del rnd, ws, state
    assert (
        int(runs[0][1][0]["base_len"][0]) > int(runs[0][0][0]["base_len"][0]) > base_len
    )


@pytest.mark.parametrize("n_tree", [32, 64])
def test_draft_then_run(model, n_tree):
    """A round after a lone ``draft()`` equals the round without it, every
    state and output byte.  The draft's barriers count arrivals and never
    reset: a draft that finds its words at the grid size passes every barrier
    at once and reads its phase buffers before they are written.  The lone
    draft runs on another anchor and other taps, so its phase buffers hold
    other values than the round's draft writes, and such a read changes the
    round's bytes."""
    base_len = 4096
    state0 = ref.make_state(
        capacity=CAPACITY, base_len=base_len, accepted=ACCEPTED, seed=21 + n_tree
    )
    state = {k: v.clone() for k, v in state0.items()}
    rnd, ws = _round(model, n_tree, state)
    rnd.run()
    torch.cuda.synchronize()
    want_state = {k: v.clone() for k, v in state.items()}
    want = {k: ws[k].clone() for k in _outputs(ws)}

    for k, v in state0.items():
        state[k].copy_(v)
    state["anchor_token"].copy_((state0["anchor_token"] + 1) % ref.HEAD_VOCAB)
    state["tap_hidden"][:ACCEPTED].neg_()
    rnd.draft()
    torch.cuda.synchronize()
    assert _bytes_equal({"z16": ws["draft.z16"]}, {"z16": want["draft.z16"]}), (
        "the lone draft wrote the round's selector rows"
    )

    for k, v in state0.items():
        state[k].copy_(v)
    rnd.run()
    torch.cuda.synchronize()
    assert not _bytes_equal(want_state, state), "state differs after draft() + run()"
    outputs = {k: ws[k] for k in _outputs(ws)}
    assert not _bytes_equal(want, outputs), "outputs differ after draft() + run()"


@pytest.fixture
def reference_model(models):
    """The reduced model, with the output projections of base layers 0-63 and
    draft layers 1-4 zero: every program still runs every layer, and the
    float32 reference follows the kernels to rounding (see ``make_model``)."""
    return models.get(reduced=True)


@pytest.mark.parametrize("n_tree,base_len", OWNER_SHAPES)
def test_round(reference_model, n_tree, base_len):
    draft, base, codebooks = reference_model
    dev = torch.device("cuda", 0)
    state0 = ref.make_state(
        capacity=CAPACITY, base_len=base_len, accepted=ACCEPTED, seed=base_len + n_tree
    )
    state = {k: v.clone() for k, v in state0.items()}
    rnd, ws = _round(reference_model, n_tree, state)
    rnd.run()
    torch.cuda.synchronize()

    # Draft: each proposed id within TOL["top16_shortfall"] of the reference's
    # 16th logit, each unary value the reference logit of its id within
    # TOL["unary_at_id"], the selector rows and the appended K / V within
    # their relative bounds, every other ring slot untouched.
    d = ref.draft_reference(
        draft, state0, mask_token=ref.MASK_TOKEN, logit_mult=1.0, logit_softcap=0.0
    )
    ids = ws["draft.support_ids"].long()
    assert bool(((ids >= 0) & (ids < ref.HEAD_VOCAB)).all())
    assert all(len(set(row)) == ref.TOPS for row in ids.tolist())
    at_ids = torch.gather(d["logits"], 1, ids)
    uv = ws["draft.unary_values"]
    assert bool((uv[:, :-1] >= uv[:, 1:]).all())
    assert float((d["logits_top17"][:, 15:16] - at_ids).max()) <= TOL["top16_shortfall"]
    assert float((uv - at_ids).abs().max()) <= TOL["unary_at_id"]
    assert ref.rel_err(ws["draft.z16"][: ref.ROWS], d["z16"]) <= TOL["z16"]
    slots = d["delta_slots"]
    assert (
        ref.rel_err(state["draft_kv"][:, :, :, slots], d["draft_kv"][:, :, :, slots])
        <= TOL["draft_kv"]
    )
    keep = torch.ones(ref.WINDOW, dtype=torch.bool, device=dev)
    keep[slots] = False
    assert torch.equal(state["draft_kv"][:, :, :, keep].view(torch.int16),
                       state0["draft_kv"][:, :, :, keep].view(torch.int16))  # fmt: skip
    del d, at_ids

    vc = _check_build(ws, state0, codebooks, n_tree, base_len)

    # Verify: each row's argmax within TOL["argmax_shortfall"] of the
    # reference's top logit; the tree rows' taps, K / V, conv inputs and GDN
    # stash within their relative bounds.
    tree = {k[5:]: v for k, v in ws.items() if k.startswith("tree.")}
    v = ref.verify_reference(base, state0, tree, vc)
    am = ws["verify.node_argmax"][:vc].long()
    assert bool(((am >= 0) & (am < ref.HEAD_VOCAB)).all())
    shortfall = v["logits"].amax(-1) - torch.gather(v["logits"], 1, am[:, None])[:, 0]
    assert float(shortfall.max()) <= TOL["argmax_shortfall"]
    assert ref.rel_err(ws["verify.tap_tree"][:vc], v["tap_tree"]) <= TOL["tap_tree"]
    a_sl, g_sl = sorted(v["kv_tree"]), sorted(v["conv_x_tree"])
    kv_ref = torch.stack([torch.stack(v["kv_tree"][a]) for a in a_sl])
    kv_y = ws["verify.kv_tree"][:, :, :, :vc].permute(0, 1, 3, 2, 4)
    assert ref.rel_err(kv_y, kv_ref) <= TOL["kv_tree"]
    conv_ref = torch.stack([v["conv_x_tree"][g] for g in g_sl])
    assert ref.rel_err(ws["verify.conv_x_tree"][:, :vc], conv_ref) <= TOL["conv_x_tree"]
    stash = ref.unpack_stash(ws["verify.gdn_stash"][:, :vc])
    for f in ("kNorm", "gamma", "beta", "v"):
        assert (
            ref.rel_err(stash[f], torch.stack([v["stash"][g][f] for g in g_sl]))
            <= TOL[f"stash_{f}"]
        ), f
    del v, kv_ref, conv_ref

    _check_accept(ws, state, state0, base_len, vc)


def test_prepare_refuses_bad_tensors(models):
    host = _host()
    draft, base, codebooks = models.get(reduced=None)  # either model's tensors
    dev = torch.device("cuda", 0)
    state = ref.make_state(capacity=CAPACITY, base_len=4096, accepted=ACCEPTED)
    ws = host.allocate_workspace(32, dev)
    kw = dict(n_tree=32, vocab=ref.HEAD_VOCAB, mask_token=ref.MASK_TOKEN)
    with pytest.raises(ValueError, match="layer_gx"):
        host.prepare(
            draft,
            dict(base, layer_gx=base["layer_gx"].double()),
            codebooks,
            state,
            ws,
            **kw,
        )
    with pytest.raises(ValueError, match="bar"):
        host.prepare(draft, base, codebooks, state, dict(ws, bar=ws["bar"][1:]), **kw)
    with pytest.raises(ValueError, match="must be contiguous"):
        host.prepare(
            draft,
            dict(base, layer_gx=base["layer_gx"].t().contiguous().t()),
            codebooks,
            state,
            ws,
            **kw,
        )
    norm = base["final_norm"]
    shifted = torch.empty((norm.numel() + 8,), dtype=norm.dtype, device=dev)[1:]
    shifted = shifted[: norm.numel()].view(norm.shape).copy_(norm)
    with pytest.raises(ValueError, match="must be 16-byte aligned"):
        host.prepare(draft, dict(base, final_norm=shifted), codebooks, state, ws, **kw)
    with pytest.raises(ValueError, match="n_tree"):
        host.prepare(draft, base, codebooks, state, ws, **{**kw, "n_tree": 48})
