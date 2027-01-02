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

SM90 deterministic BF16 decode tactics.
"""

import pytest
import torch

from tests.moe.test_cute_dsl_bf16_moe import (
    cute_dsl_available,
    make_random_topk,
    ref_moe,
    sm90_required,
)

pytestmark = [cute_dsl_available, sm90_required]


@pytest.mark.parametrize("experts,hidden,inter", [(128, 2048, 768), (64, 3584, 2560)])
@pytest.mark.parametrize("tokens", [5, 8, 9, 16])
def test_m16_replay(experts, hidden, inter, tokens):
    """Change the number of active tiles after capture, including one full tile."""
    pytest.importorskip("triton")
    from flashinfer.fused_moe.cute_dsl.sm90_contiguous_gather_grouped_gemm_act_fusion import (
        interleave_up_gate_sm90,
    )
    from flashinfer.fused_moe.cute_dsl.sm90_fused_moe import (
        cute_dsl_fused_moe_bf16 as moe,
    )
    from flashinfer.fused_moe.cute_dsl.sm90_tuner import _M16_TACTICS

    torch.manual_seed(42)

    def rand(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16) * 0.125

    x = rand(tokens, hidden)
    ids, scales = make_random_topk(experts, tokens, 8)
    w = rand(experts, 2 * inter, hidden)
    w1 = interleave_up_gate_sm90(w)
    w2 = rand(experts, hidden, inter)
    out = torch.empty_like(x)

    def run(tactic):
        return moe(
            x,
            ids,
            scales,
            w1,
            w2,
            num_experts=experts,
            top_k=8,
            use_fused_finalize=False,
            moe_output=out,
            tactic=tactic,
            enable_pdl=tokens % 2 == 0,
        )

    for tactic in _M16_TACTICS:
        new_ids, new_scales = make_random_topk(experts, tokens, 8)
        ids.copy_(new_ids)
        scales.copy_(new_scales)
        expected = run(-1).clone()
        assert run(tactic) is out
        torch.testing.assert_close(out, expected, atol=0, rtol=0)
        if tokens == 8:
            torch.testing.assert_close(
                out.float(), ref_moe(x, ids, scales, w, w2), atol=0.3, rtol=0.05
            )
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run(tactic)
        ids.copy_(torch.arange(8, device=x.device))
        scales[:, 0].zero_()
        scales.div_(scales.sum(1, keepdim=True))
        x.neg_()
        expected = run(-1).clone()
        for _ in range(2):
            out.fill_(float("nan"))
            graph.replay()
            assert torch.equal(out, expected)


def test_m16_tactic_guards(monkeypatch):
    pytest.importorskip("triton")
    from flashinfer.fused_moe.cute_dsl import sm90_tuner
    from flashinfer.fused_moe.cute_dsl.sm90_tuner import (
        _M16_TACTICS,
        CuteDslFusedMoESm90Runner,
        DEFAULT_SM90_MOE_TACTIC,
    )

    def runner(**kw):
        return CuteDslFusedMoESm90Runner(
            lambda *a, **k: k["tile_size"],
            128,
            8,
            kw.pop("local", 128),
            use_fused_finalize=kw.pop("fused", False),
            **kw,
        )

    def empty(*shape, dtype=torch.bfloat16):
        return torch.empty(shape, device="cuda", dtype=dtype)

    w1, w2 = empty(128, 1536, 2048), empty(128, 2048, 768)

    def inputs(t):
        return [
            empty(t, 2048),
            empty(t, 8, dtype=torch.int32),
            empty(t, 8, dtype=torch.float32),
            w1,
            w2,
            empty(t, 2048),
        ]

    r = runner()
    # A cached M16 selection must also honor the small-bucket device guard.
    with monkeypatch.context() as m:
        m.setattr(sm90_tuner, "get_device_name", lambda device: "NVIDIA H200")
        for n in (5, 8):
            small = inputs(n)
            assert not set(_M16_TACTICS).intersection(r.get_valid_tactics(small, None))
            assert r(small, tactic=_M16_TACTICS[0]) == DEFAULT_SM90_MOE_TACTIC[0]
        assert set(_M16_TACTICS).issubset(r.get_valid_tactics(inputs(9), None))
        m.setattr(sm90_tuner, "get_device_name", lambda device: "NVIDIA H100 80GB HBM3")
        for n in (5, 8):
            assert set(_M16_TACTICS).issubset(r.get_valid_tactics(inputs(n), None))

    args = inputs(16)
    valid = r.get_valid_tactics(args, None)
    ranked = r.rank_tactics_heuristic(args, None, valid)
    assert set(_M16_TACTICS).issubset(ranked[:4])
    assert len(set(ranked)) == len(ranked) == len(valid)
    assert r(args, tactic=-1) == DEFAULT_SM90_MOE_TACTIC[0]
    # Simulate a cache hit after the call contract changed.
    tactic = _M16_TACTICS[0]
    for other in (
        runner(fused=True),
        runner(local=64),
        runner(swiglu_alpha=0.5),
        runner(situ_beta=1.0),
    ):
        assert tactic not in other.get_valid_tactics(args, None)
        assert other(args, tactic=tactic) == DEFAULT_SM90_MOE_TACTIC[0]
    for n in (1, 4, 17):
        assert r(inputs(n), tactic=tactic) == DEFAULT_SM90_MOE_TACTIC[0]
    assert (
        r(args, tactic=tactic, intermediate_buffer=empty(128 * 128, 768))
        == DEFAULT_SM90_MOE_TACTIC[0]
    )
    args[0] = empty(2048, 16).T
    assert r(args, tactic=tactic) == DEFAULT_SM90_MOE_TACTIC[0]
