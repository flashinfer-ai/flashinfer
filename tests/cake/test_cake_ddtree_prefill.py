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
"""GPU behavior of ``flashinfer.cake_ddtree_prefill`` against
``prefill_reference`` in ``cake_ddtree_round_reference``, on the round tests'
model whose base layers and draft layers 1-4 write no residual (every layer
still runs; see ``test_cake_ddtree_round``), with the ``g_x`` of each grouped
linear set equal (the checkpoint's are).

- Prefill vs the float32 reference from a garbage state (NaN K / V, ring and
  taps; random GDN states and conv windows; scalars -1), at prompt lengths
  around the chunk and the 16-row tap boundaries: K / V rows ``[0, P)`` within
  ``2**-10`` rms of their maximum (an NVFP4 code may move one step where the
  kernels' f16 value and the reference's straddle a rounding boundary), the
  written ring slots within ``0.011``, ``tap_hidden[:A0]`` within ``2**-10``,
  ``base_len``, ``accepted_count`` exact, the anchor equal or a near tie of the
  reference logits, finite GDN states and conv windows, and every byte outside
  the written ranges unchanged.
- Two prefills of one prompt bitwise equal (run to run).
- Decode rounds after the prefill (``flashinfer.cake_ddtree_round``, tree size
  32): the emitted tokens equal those of the kernel rounds from the reference
  prefill's state up to a near tie.
"""

from __future__ import annotations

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
    reason="cake_ddtree_prefill ships for sm_110a, sm_120a, sm_121a",
)

CAPACITY = 8320
NEAR_TIE = 2e-2
BOUND_KV_RMS = 2**-10
BOUND_TAP = 2**-10
BOUND_DRAFT_KV = 0.011
# (P, chunk): one row, the conv window's first rows, the 16-row tap boundary,
# chunk boundaries at a small chunk and the target's default chunk with a tail
CASES = [
    (1, None),
    (3, None),
    (5, 4),
    (17, None),
    (65, 64),
    (200, 64),
    (2049, 1024),
    (2064, None),
]
ROUNDS = 8


@pytest.fixture(autouse=True)
def _float32_matmul():
    """The reference's float32 products in IEEE float32, not TF32: PyTorch
    containers set ``TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1``, which runs them in
    TF32 unless ``allow_tf32`` is cleared."""
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    yield
    torch.backends.cuda.matmul.allow_tf32 = previous


@pytest.fixture(scope="module")
def model():
    import flashinfer.cake_ddtree_round as host

    draft, base, books = ref.make_model(
        capacity=CAPACITY,
        seed=0,
        gx_width=(host._gx_width("draft"), host._gx_width("verify")),
        writing_base_layers=0,
        writing_draft_layers=1,
    )
    L = base["layer_kind"].shape[0]
    # one activation feeds each grouped linear: its g_x are equal
    base["layer_gx"][:L, 1] = base["layer_gx"][:L, 0]
    base["layer_gx"][:L, 2] = base["layer_gx"][:L, 0]
    base["layer_gx"][:L, 5] = base["layer_gx"][:L, 4]
    draft["layer_gx"][:-1, 3] = draft["layer_gx"][:-1, 2]
    return draft, base, books


def _garbage_state(seed: int, dev) -> dict:
    g = torch.Generator(device=dev).manual_seed(seed)
    nan = torch.tensor(0x7E00, dtype=torch.int16).view(torch.float16).item()
    i32 = dict(dtype=torch.int32, device=dev)
    return {
        "kv_cache": torch.full((ref.ATTN_LAYERS, 2, ref.KV_HEADS, CAPACITY, ref.HEAD_DIM), nan,
                               dtype=torch.float16, device=dev),
        "gdn_state": torch.rand((ref.GDN_LAYERS, ref.NV, ref.DK, ref.DV), generator=g, device=dev) * 2 - 1,
        "conv_state": torch.randn((ref.GDN_LAYERS, ref.CONV_DIM, ref.CONV_WIDTH), generator=g, device=dev).half(),
        "draft_kv": torch.full((5, 2, 8, ref.WINDOW, 128), nan, dtype=torch.float16, device=dev),
        "tap_hidden": torch.full((ref.AMAX, ref.TAP_DIM), nan, dtype=torch.float16, device=dev),
        "base_len": torch.full((1,), -1, **i32),
        "accepted_count": torch.full((1,), -1, **i32),
        "anchor_token": torch.full((1,), -1, **i32),
    }  # fmt: skip


def _same(a, b) -> bool:
    return torch.equal(
        a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
    )


def _prompt(P: int, dev) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(7000 + P)
    return torch.randint(0, ref.HEAD_VOCAB, (P,), generator=gen, dtype=torch.int64).to(
        dev
    )


def _prefill(model, state, ids, chunk):
    from flashinfer import cake_ddtree_prefill as pf

    draft, base, _ = model
    run = pf.prepare_prefill(
        base, draft, state, _workspace(chunk, ids.device), chunk=chunk
    )
    facts = run.run(ids)
    torch.cuda.synchronize()
    return run, facts


_WS: dict = {}


def _workspace(chunk, dev):
    from flashinfer import cake_ddtree_prefill as pf

    chunk = chunk or pf.DEFAULT_CHUNK[_target()]
    if chunk not in _WS:
        _WS.clear()
        torch.cuda.empty_cache()
        _WS[chunk] = pf.allocate_prefill_workspace(chunk, dev)
    return _WS[chunk]


@pytest.mark.parametrize("P,chunk", CASES)
def test_prefill_matches_the_reference(model, P, chunk):
    draft, base, _ = model
    dev = torch.device("cuda", 0)
    ids = _prompt(P, dev)
    s0 = _garbage_state(P, dev)
    sr = {k: v.clone() for k, v in s0.items()}
    info = ref.prefill_reference(base, draft, sr, ids)
    sp = {k: v.clone() for k, v in s0.items()}
    _, facts = _prefill(model, sp, ids, chunk)
    A0, slots = info["A0"], info["slots"]
    assert (facts["P"], facts["A0"], facts["lo"]) == (P, A0, info["lo"])
    kvp, kvr = sp["kv_cache"][:, :, :, :P], sr["kv_cache"][:, :, :, :P]
    assert torch.isfinite(kvp).all()
    assert ref.rms_rel_err(kvp, kvr) <= BOUND_KV_RMS
    assert _same(sp["kv_cache"][:, :, :, P:], s0["kv_cache"][:, :, :, P:])
    assert (
        torch.isfinite(sp["gdn_state"]).all() and torch.isfinite(sp["conv_state"]).all()
    )
    if slots.numel():
        assert (
            ref.rel_err(sp["draft_kv"][:, :, :, slots], sr["draft_kv"][:, :, :, slots])
            <= BOUND_DRAFT_KV
        )
    keep = torch.ones(ref.WINDOW, dtype=torch.bool, device=dev)
    keep[slots] = False
    assert _same(sp["draft_kv"][:, :, :, keep], s0["draft_kv"][:, :, :, keep])
    assert ref.rel_err(sp["tap_hidden"][:A0], sr["tap_hidden"][:A0]) <= BOUND_TAP
    assert _same(sp["tap_hidden"][A0:], s0["tap_hidden"][A0:])
    assert int(sp["base_len"][0]) == P and int(sp["accepted_count"][0]) == A0
    anchor, logits = int(sp["anchor_token"][0]), info["logits"]
    assert anchor == info["anchor"] or float(logits.max() - logits[anchor]) <= NEAR_TIE


def test_run_to_run_bitwise(model):
    dev = torch.device("cuda", 0)
    ids = _prompt(2049, dev)
    s0 = _garbage_state(1, dev)
    s1 = {k: v.clone() for k, v in s0.items()}
    s2 = {k: v.clone() for k, v in s0.items()}
    _prefill(model, s1, ids, 1024)
    _prefill(model, s2, ids, 1024)
    for k in s0:
        assert _same(s1[k], s2[k]), k


def _kernel_rounds(model, state, rounds):
    import flashinfer.cake_ddtree_round as host

    draft, base, books = model
    ws = host.allocate_workspace(32, state["kv_cache"].device)
    rnd = host.prepare(
        draft,
        base,
        books,
        state,
        ws,
        n_tree=32,
        vocab=ref.HEAD_VOCAB,
        mask_token=ref.MASK_TOKEN,
    )
    stream = [int(state["anchor_token"][0])]
    for _ in range(rounds):
        rnd.run()
        torch.cuda.synchronize()
        A = int(state["accepted_count"][0])
        stream += ws["accept.out_tokens"][:A].tolist()
    return stream


@pytest.mark.parametrize("P", [65, 2049])
def test_prefill_then_rounds(model, P):
    draft, base, _ = model
    dev = torch.device("cuda", 0)
    ids = _prompt(P, dev)
    s0 = _garbage_state(P, dev)
    sr = {k: v.clone() for k, v in s0.items()}
    info = ref.prefill_reference(base, draft, sr, ids)
    sp = {k: v.clone() for k, v in s0.items()}
    _prefill(model, sp, ids, None)
    kp = _kernel_rounds(model, sp, ROUNDS)
    kr = _kernel_rounds(model, sr, ROUNDS)
    n = min(len(kp), len(kr))
    if kp[:n] != kr[:n]:
        first = next(i for i in range(n) if kp[i] != kr[i])
        # a divergence in the first token sits at a near tie of the reference prefill's logits
        assert first == 0, (first, kp, kr)
        logits = info["logits"]
        assert float(logits.max() - logits[kp[0]]) <= NEAR_TIE
