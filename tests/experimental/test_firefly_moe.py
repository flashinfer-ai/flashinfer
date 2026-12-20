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

The experimental Firefly backend (``flashinfer.experimental.firefly``) through
``MoELayer`` with ``FireflyNvfp4Config``: NVFP4 MoE outputs (per-token and
per-tensor activations) against an FP32 torch reference that dequantizes the
same weights and inputs and rounds the intermediate as the kernels do (BF16,
then NVFP4: block scales only, or a per-token scale as well on the M <= 4 path
of 512 <= I <= 768). The reference
takes its reciprocals from the hardware rcp.approx.ftz, as the kernels do (a
correctly rounded division moves about 1e-5 of the values across an E2M1
boundary, enough to double the error), so the relative RMSE is about 0.0025
(fused finalize: BF16 additions in any order, about 0.004).
"""

from __future__ import annotations

import math
import warnings

import pytest
import torch
import triton
import triton.language as tl

from flashinfer.fused_moe import (
    BackendOptions,
    ExecutionConfig,
    ExpertConfig,
    FireflyNvfp4Config,
    GeGLU,
    MoEActivationPack,
    MoEConfig,
    MoEFinalizeConfig,
    MoELayer,
    MoEWeightPack,
    QuantConfig,
    QuantFormat,
    ReLU2,
    RoutingConfig,
    RoutingInputMode,
    SwiGLU,
)
from flashinfer.utils import get_compute_capability

pytest.importorskip("cutlass")


def _supported_arch() -> bool:
    if not torch.cuda.is_available():
        return False
    major, minor = get_compute_capability(torch.device("cuda"))
    return major * 10 + minor in (100, 103, 107)


pytestmark = pytest.mark.skipif(
    not _supported_arch(), reason="Firefly needs SM100 / SM103 / SM107"
)

E2M1_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _e2m1_round(x: torch.Tensor) -> torch.Tensor:
    """Round to E2M1 (nearest, ties to even, saturating at 6), keeping sign."""
    levels = torch.tensor(E2M1_LEVELS, device=x.device)
    bounds = (levels[1:] + levels[:-1]) / 2
    mag = x.abs().clamp_max(6.0).contiguous()
    code = torch.bucketize(mag, bounds)
    tie = mag == bounds[code.clamp_max(len(bounds) - 1)]
    code = code + (tie & (code % 2 == 1)).long()
    return levels[code] * torch.sign(x)


@triton.jit
def _rcp_kernel(src, dst, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(src + i, mask=i < n, other=1.0)
    r = tl.inline_asm_elementwise(
        "rcp.approx.ftz.f32 $0, $1;",
        "=f,f",
        [v],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    tl.store(dst + i, r, mask=i < n)


def _rcp(t: torch.Tensor) -> torch.Tensor:
    """Elementwise rcp.approx.ftz.f32, the reciprocal the kernels use."""
    t = t.contiguous().float()
    out = torch.empty_like(t)
    if t.numel():
        _rcp_kernel[(triton.cdiv(t.numel(), 1024),)](t, out, t.numel(), BLOCK=1024)
    return out


def _quantize_rows(x: torch.Tensor, per_token: bool):
    """NVFP4 of rows [M, K] as the kernels round: row scale gs = amax * (1 /
    2688) with ``per_token`` (else 1), encode = rcp(gs), block scale sf =
    e4m3(encode * (bmax * (1 / 6))), values e2m1(x * rcp(sf * gs)). Returns the
    dequantized rows, the E2M1 values, the block scales and the row scales."""
    xf = x.float()
    m, k = xf.shape
    amax = xf.abs().amax(1)
    if per_token:
        gs = amax * torch.tensor(1.0 / 2688.0, device=x.device)
        enc = torch.where(amax > 0, _rcp(gs), torch.zeros_like(gs))
    else:
        gs = enc = torch.ones_like(amax)
    blocks = xf.reshape(m, k // 16, 16)
    bmax = blocks.abs().amax(-1)
    sixth = torch.tensor(1.0 / 6.0, device=x.device)
    sf = (enc[:, None] * (bmax * sixth)).to(torch.float8_e4m3fn)
    sff = sf.float()
    inv = torch.where(sff > 0, _rcp(sff * gs[:, None]), torch.zeros_like(sff))
    vals = _e2m1_round(blocks * inv[..., None])
    deq = (vals * sff[..., None] * gs[:, None, None]).reshape(m, k)
    return deq, vals.reshape(m, k), sf, gs


def _pack_e2m1(vals: torch.Tensor) -> torch.Tensor:
    """E2M1 values [M, K] -> uint8 [M, K/2], the even element in the low nibble."""
    levels = torch.tensor(E2M1_LEVELS, device=vals.device)
    code = (vals.abs()[..., None] == levels).float().argmax(-1)
    code = code + 8 * (vals < 0).long()
    return (code[:, 0::2] | (code[:, 1::2] << 4)).to(torch.uint8)


def _quantize_input(x: torch.Tensor, per_token: bool = True):
    """The activation pack's tensors: per-token (row scales amax / 2688) or
    per-tensor (unit global scale; the row scales returned are all 1)."""
    deq, vals, sf, gs = _quantize_rows(x, per_token=per_token)
    return deq, _pack_e2m1(vals), sf, gs.float()


def _dequant_experts(w: torch.Tensor) -> torch.Tensor:
    """BF16 experts [E, N, K] quantized as the weight view does (one global
    scale per expert from its amax, block scales e4m3(bmax / 6 * scale)),
    dequantized to FP32."""
    from flashinfer.experimental.firefly.weights import quantize_expert_weights

    q, sf, gscale = quantize_expert_weights(w)
    lo, hi = (q & 0xF).long(), (q >> 4).long()
    codes = torch.stack([lo, hi], -1).reshape(*q.shape[:-1], -1)
    levels = torch.tensor(E2M1_LEVELS, device=w.device)
    vals = levels[codes & 7] * torch.where(codes & 8 > 0, -1.0, 1.0)
    e, n, k = vals.shape
    s = sf.view(torch.float8_e4m3fn).float().reshape(e, n, k // 16)
    return (vals.reshape(e, n, k // 16, 16) * s[..., None]).reshape(
        e, n, k
    ) * gscale.reshape(e, 1, 1)


def _activation_ref(act, h: torch.Tensor, inter: int) -> torch.Tensor:
    from flashinfer.experimental.firefly.activation import as_activation

    if not act.is_gated:
        return torch.relu(h) ** 2
    up, gate = h[:, :inter], h[:, inter:]
    return as_activation(act).torch_ref(gate, up)


def _reference(x_deq, ids, wts, w1, w2, act, inter, mid_per_token, offset=0):
    """FP32 output: per route, act(x @ w1_e^T) rounded to BF16 then NVFP4,
    times w2_e^T, times the route weight; ids outside the local experts add
    nothing."""
    out = torch.zeros(x_deq.shape[0], w2.shape[1], device=x_deq.device)
    local = w1.shape[0]
    for e in ids.unique().tolist():
        le = e - offset
        if not 0 <= le < local:
            continue
        token, slot = torch.where(ids == e)
        mid = _activation_ref(act, x_deq[token] @ w1[le].T, inter).bfloat16()
        mid_q = _quantize_rows(mid, per_token=mid_per_token)[0]
        out.index_add_(0, token, (mid_q @ w2[le].T) * wts[token, slot, None].float())
    return out


def _rel_rmse(out: torch.Tensor, ref: torch.Tensor) -> float:
    return ((out.float() - ref).pow(2).mean() / ref.pow(2).mean()).sqrt().item()


def _setup(num_experts, top_k, hidden, inter, act, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    rows = 2 * inter if act.is_gated else inter
    w1 = (
        torch.randn((num_experts, rows, hidden), generator=g, device="cuda") * 0.02
    ).bfloat16()
    w2 = (
        torch.randn((num_experts, hidden, inter), generator=g, device="cuda") * 0.02
    ).bfloat16()
    view = FireflyNvfp4Config.prepare_weights(
        w1,
        w2,
        num_local_experts=num_experts,
        hidden_size=hidden,
        intermediate_size=inter,
        activation=act,
    )
    pack = MoEWeightPack()
    pack.prepare_for("firefly_nvfp4", view)
    return g, pack, _dequant_experts(w1), _dequant_experts(w2)


def _layer(
    num_experts, top_k, inter, act, max_tokens, fused=False, per_token=True, **experts
):
    config = MoEConfig(
        routing=RoutingConfig(num_experts=num_experts, top_k=top_k),
        quant=QuantConfig(
            weight=QuantFormat.NVFP4,
            activation=QuantFormat.NVFP4,
            per_token_scale=per_token,
        ),
        experts=ExpertConfig(intermediate_size=inter, **experts),
        activation=act,
        finalize=MoEFinalizeConfig(use_fused_finalize=fused),
        execution=ExecutionConfig(tune_max_num_tokens=max_tokens),
        backend=BackendOptions(candidates=(FireflyNvfp4Config(),)),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return MoELayer(config)


def _inputs(
    g, m, hidden, num_experts, top_k, weights_dtype=torch.float32, per_token=True
):
    """Dequantized input, q, sf, gs (None for per-tensor), ids, weights."""
    x = torch.randn((m, hidden), generator=g, device="cuda").bfloat16()
    x_deq, q, sf, gs = _quantize_input(x, per_token)
    logits = torch.randn((m, num_experts), generator=g, device="cuda")
    wts, ids = torch.sigmoid(logits).topk(top_k, dim=-1)
    return x_deq, q, sf, gs if per_token else None, ids.int(), wts.to(weights_dtype)


def _mid_per_token(layer, m, hidden, weights_dtype=torch.float32) -> bool:
    moe = layer.runners[0]._moes[hidden]
    return not moe.plan(m, weights_dtype).mid_unit


CASES = [
    # (num_experts, top_k, hidden, inter, activation, batch sizes)
    pytest.param(32, 8, 1024, 768, SwiGLU(), (1, 3, 64, 1024, 2048), id="swiglu"),
    pytest.param(16, 4, 1024, 640, ReLU2(), (2, 200, 4096), id="relu2-ntail"),
    pytest.param(
        16,
        2,
        2048,
        1024,
        SwiGLU(alpha=1.702, beta=1.0, limit=7.0),
        (1, 32),
        id="swiglu-oa",
    ),
    pytest.param(16, 4, 1024, 512, GeGLU(), (4, 96), id="geglu"),
]


PER_TOKEN = [
    pytest.param(True, id="per-token"),
    pytest.param(False, id="per-tensor"),
]


@pytest.mark.parametrize("per_token", PER_TOKEN)
@pytest.mark.parametrize("fused", [False, True], ids=["unfused", "fused"])
@pytest.mark.parametrize("num_experts,top_k,hidden,inter,act,ms", CASES)
def test_firefly_matches_reference(
    num_experts, top_k, hidden, inter, act, ms, fused, per_token
):
    g, pack, w1, w2 = _setup(num_experts, top_k, hidden, inter, act)
    layer = _layer(
        num_experts, top_k, inter, act, max(ms), fused=fused, per_token=per_token
    )
    for m in ms:
        x_deq, q, sf, gs, ids, wts = _inputs(
            g, m, hidden, num_experts, top_k, per_token=per_token
        )
        act_pack = MoEActivationPack(
            hidden_states_q=q,
            hidden_states_scale=sf,
            topk_ids=ids,
            topk_weights=wts,
            per_token_scale=gs,
        )
        out = layer(act_pack, pack)
        assert layer.winner_backend == "firefly_nvfp4"
        assert out.shape == (m, hidden) and out.dtype == torch.bfloat16
        ref = _reference(
            x_deq, ids, wts, w1, w2, act, inter, _mid_per_token(layer, m, hidden)
        )
        err = _rel_rmse(out, ref)
        assert torch.isfinite(out).all()
        assert err < (0.0065 if fused else 0.005), f"M={m}: relative RMSE {err}"
        if not fused:
            assert torch.equal(out, layer(act_pack, pack)), f"M={m}: not deterministic"


@pytest.mark.parametrize("fused", [False, True], ids=["unfused", "fused"])
def test_firefly_configs_sharing_a_process(fused):
    """Layers that differ only in E or top_k, used alternately in one process, each
    get kernels compiled for their own configuration (the compiled kernels are
    cached per process)."""
    hidden, inter, act, ms = 1024, 768, SwiGLU(), (4, 64, 768)
    configs = [(64, 8), (128, 8), (64, 6)]
    setups = {c: _setup(c[0], c[1], hidden, inter, act) for c in configs}
    layers = {c: _layer(c[0], c[1], inter, act, max(ms), fused=fused) for c in configs}
    for m in ms:
        for (num_experts, top_k), (g, pack, w1, w2) in setups.items():
            layer = layers[(num_experts, top_k)]
            x_deq, q, sf, gs, ids, wts = _inputs(g, m, hidden, num_experts, top_k)
            out = layer(
                MoEActivationPack(
                    hidden_states_q=q,
                    hidden_states_scale=sf,
                    topk_ids=ids,
                    topk_weights=wts,
                    per_token_scale=gs,
                ),
                pack,
            )
            ref = _reference(
                x_deq, ids, wts, w1, w2, act, inter, _mid_per_token(layer, m, hidden)
            )
            err = _rel_rmse(out, ref)
            assert err < (0.0065 if fused else 0.005), (
                f"E={num_experts} top_k={top_k} M={m}: relative RMSE {err}"
            )


@pytest.mark.parametrize(
    "num_experts,top_k,hidden,inter,act,ms",
    [
        pytest.param(
            32, 8, 1024, 768, SwiGLU(), (1, 3, 16, 64, 512, 2048), id="swiglu"
        ),
        pytest.param(16, 4, 1024, 640, ReLU2(), (2, 200, 4096), id="relu2-ntail"),
    ],
)
def test_firefly_per_tensor_equals_unit_row_scales(
    num_experts, top_k, hidden, inter, act, ms
):
    """Per-tensor activations give the per-token kernels' output for the same
    values with every row scale 1, bit for bit (no row scale is loaded or
    multiplied; 1 * x is exact)."""
    g, pack, _, _ = _setup(num_experts, top_k, hidden, inter, act)
    per_tensor = _layer(num_experts, top_k, inter, act, max(ms), per_token=False)
    per_token = _layer(num_experts, top_k, inter, act, max(ms))
    for m in ms:
        _, q, sf, _, ids, wts = _inputs(
            g, m, hidden, num_experts, top_k, per_token=False
        )
        ones = torch.ones(m, dtype=torch.float32, device="cuda")
        out = per_tensor(
            MoEActivationPack(
                hidden_states_q=q,
                hidden_states_scale=sf,
                topk_ids=ids,
                topk_weights=wts,
            ),
            pack,
        )
        ref = per_token(
            MoEActivationPack(
                hidden_states_q=q,
                hidden_states_scale=sf,
                topk_ids=ids,
                topk_weights=wts,
                per_token_scale=ones,
            ),
            pack,
        )
        assert torch.equal(out, ref), f"M={m}"


@pytest.mark.parametrize("per_token", PER_TOKEN)
@pytest.mark.parametrize("fused", [False, True], ids=["unfused", "fused"])
def test_firefly_skipped_routes_and_expert_parallelism(fused, per_token):
    """Ids outside this rank's experts (negative, other ranks', >= E) add
    nothing; BF16 route weights are read as given; the unpacked mode works;
    the direct, short and long batches, fused and unfused."""
    num_experts, top_k, hidden, inter, act = 32, 4, 1024, 512, SwiGLU()
    offset, local = 8, 16
    g, pack, w1, w2 = _setup(local, top_k, hidden, inter, act)
    layer = _layer(
        num_experts,
        top_k,
        inter,
        act,
        2048,
        fused=fused,
        per_token=per_token,
        local_expert_offset=offset,
        local_num_experts=local,
    )
    for m in (3, 256, 2048):
        x_deq, q, sf, gs, ids, wts = _inputs(
            g,
            m,
            hidden,
            num_experts,
            top_k,
            weights_dtype=torch.bfloat16,
            per_token=per_token,
        )
        ids[::5, 0] = -1
        ids[1::7, 1] = num_experts + 3
        act_pack = MoEActivationPack(
            hidden_states_q=q,
            hidden_states_scale=sf,
            topk_ids=ids,
            topk_weights=wts,
            per_token_scale=gs,
            routing_input_mode=RoutingInputMode.UnpackedPrecomputed,
        )
        out = layer(act_pack, pack)
        ref = _reference(
            x_deq,
            ids,
            wts,
            w1,
            w2,
            act,
            inter,
            _mid_per_token(layer, m, hidden, torch.bfloat16),
            offset=offset,
        )
        assert _rel_rmse(out, ref) < (0.0065 if fused else 0.005), f"M={m}"


@pytest.mark.parametrize("per_token", PER_TOKEN)
@pytest.mark.parametrize("fused", [False, True], ids=["unfused", "fused"])
@pytest.mark.parametrize(
    "hidden,inter", [(512, 1024), (4352, 1024), (2048, 768), (8448, 768)]
)
def test_firefly_direct_input_routing(fused, per_token, hidden, inter):
    """Rebind inputs for a partial first or second load, with a nonzero
    expert offset and a token without any local routes."""
    m, top_k, act = 3, 4, SwiGLU()
    offset, local = 4, 8
    g, pack, w1, w2 = _setup(local, top_k, hidden, inter, act)
    layer = _layer(
        16,
        top_k,
        inter,
        act,
        m,
        fused=fused,
        per_token=per_token,
        local_expert_offset=offset,
        local_num_experts=local,
    )
    for dtype in (torch.float16, torch.bfloat16, torch.float16):
        x, q, sf, gs, ids, wts = _inputs(
            g, m, hidden, 16, top_k, weights_dtype=dtype, per_token=per_token
        )
        ids[0] = -1
        wts[0] = float("nan")
        ids[1] = torch.tensor([3, 4, 11, 12], device=ids.device)
        out = layer(_act_pack(q, sf, gs, ids, wts), pack)
        plan = layer.runners[0]._moes[hidden].plan(m, dtype)
        inline = hidden <= 8192
        assert plan.sched.direct and plan.mid_unit == (inter == 1024)
        assert plan.desc_of["gu"][0].inline_input == inline
        assert len(plan.launches) == (2 if fused else 3) + int(not inline)
        ref = _reference(
            x, ids, wts, w1, w2, act, inter, not plan.mid_unit, offset=offset
        )
        assert out[0].count_nonzero() == 0
        assert _rel_rmse(out, ref) < (0.0065 if fused else 0.005)


@pytest.mark.parametrize("per_token", PER_TOKEN)
@pytest.mark.parametrize(
    "hidden,inter,top_k,ms",
    [
        pytest.param(1024, 512, 4, (2, 48), id="per-token-mid-and-grouped"),
        # Both GEMMs refill exactly one slot after their prologues.
        pytest.param(1536, 1280, 4, (1,), id="direct-one-refill"),
        # 16 K tiles in gate/up and 12 in down. Both stage rings wrap more
        # than once, and their last tiles use different slots.
        pytest.param(4096, 3072, 4, (1,), id="direct-stage-reuse"),
        # The direct gate/up still uses the input-copy kernel above 8192.
        pytest.param(8448, 1024, 4, (1,), id="direct-input-copy"),
        # 640 down CTAs use compact activation scales on SM100 and SM103.
        pytest.param(8192, 2048, 10, (1,), id="direct-compact-down"),
    ],
)
def test_firefly_cuda_graph_replay(per_token, hidden, inter, top_k, ms):
    """A graph captured after the first call replays new inputs correctly."""
    num_experts, act = 16, SwiGLU()
    g, pack, w1, w2 = _setup(num_experts, top_k, hidden, inter, act)
    for m in ms:
        layer = _layer(num_experts, top_k, inter, act, m, per_token=per_token)
        x_deq, q, sf, gs, ids, wts = _inputs(
            g, m, hidden, num_experts, top_k, per_token=per_token
        )
        act_pack = MoEActivationPack(
            hidden_states_q=q,
            hidden_states_scale=sf,
            topk_ids=ids,
            topk_weights=wts,
            per_token_scale=gs,
        )
        layer(act_pack, pack)  # plans and compiles outside the capture
        if m <= 4:
            moe = layer.runners[0]._moes[hidden]
            plan = moe.plan(m, wts.dtype)
            if top_k == 10:
                # The compact case targets a specific range of CTA counts per SM.
                if not _sm107() and moe.sms in (148, 152):
                    assert plan.sched.direct and plan.sched.down.stages == 2
                    assert plan.desc_of["dn"][0].compact_sf
            else:
                assert plan.sched.direct
            if plan.sched.direct:
                gu, a, sf_a, _, _ = plan.desc_of["gu"]
                inline = hidden <= 8192
                assert gu.inline_input == inline
                assert (a is None) == (sf_a is None) == inline
                assert len(plan.launches) == (3 if inline else 4)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = layer(act_pack, pack)
        for _ in range(2):
            x_deq, q2, sf2, gs2, ids2, wts2 = _inputs(
                g, m, hidden, num_experts, top_k, per_token=per_token
            )
            for dst, src in ((q, q2), (sf, sf2), (gs, gs2), (ids, ids2), (wts, wts2)):
                if dst is not None:
                    dst.copy_(src)
            graph.replay()
            torch.cuda.synchronize()
            ref = _reference(
                x_deq, ids, wts, w1, w2, act, inter, _mid_per_token(layer, m, hidden)
            )
            assert _rel_rmse(out, ref) < 0.005


@pytest.mark.parametrize("sms", [148, 152])
def test_firefly_direct_gate_up_stages(sms):
    """Keep the existing direct dispatch limits when using a shallower gate/up."""
    from flashinfer.experimental.firefly.schedule import direct_unit_stages

    def stages(inter, hidden=4096, m=1):
        return direct_unit_stages(m, 2 * inter, 8, hidden, sms, 228 * 1024)

    # Three, then four resident CTAs per SM. The latter needs two stages.
    assert stages(3328) == 3  # 416 CTAs
    assert stages(4096) == 2  # 512 CTAs
    assert stages(5120) == 0  # 640 CTAs exceed the direct limit
    assert stages(4096, hidden=5120) == 0  # down needs a second wave
    assert stages(2048, hidden=2048, m=2) == 0  # same CTA counts, two tokens


@pytest.mark.parametrize("sms", [148, 152])
def test_firefly_direct_down_compact_scales(sms):
    """Spend the fifth slot when it fits a single token's down in one wave."""
    from flashinfer.experimental.firefly.schedule import compact_direct_down

    def compact(top_k, hidden, inter=2048, m=1):
        return compact_direct_down(m, 2 * inter, top_k, hidden, sms, 228 * 1024)

    full = 5 * sms * 128 // 10  # hidden at five CTAs per SM for top_k 10
    assert compact(10, 8192)  # 640 CTAs
    assert not compact(8, 9216)  # 576 CTAs already fit
    assert compact(10, full)  # exactly one compact wave
    assert not compact(10, full + 128)  # a second wave either way
    assert not compact(10, 8192, inter=768)
    assert not compact(10, 8192, m=2)


def test_firefly_direct_shared_memory():
    """Check the direct occupancy estimates against the aligned, compiled layouts."""
    from flashinfer.experimental.firefly import moe as fm

    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    sms = (212,) if _sm107() else (148, 152)
    if props.multi_processor_count not in sms:
        pytest.skip("Direct stage boundaries for 148, 152 or 212 SMs")

    # Compile plans without expert weights. Check both input paths and a
    # regular three-stage down on SM107, where compact scales stay off.
    cases = [(2048, 768, 8), (8448, 2048, 8)]
    if _sm107():
        cases.extend(
            [(512, 1024, 4), (8192, 512, 8), (8192, 2048, 8), (7680, 1536, 15)]
        )
    else:
        cases.extend([(8192, 8192, 4), (8192, 2048, 10)])
    for hidden, inter, top_k in cases:
        moe = fm.CuteMoE(16, top_k, hidden, inter, max_tokens=1)
        assert moe.plan(1).sched.direct
        gu, dn = [
            op for op, _ in _plan_launches(moe, 1) if isinstance(op, fm.DirectGemm)
        ]
        assert gu.inline_input == (hidden <= 8192)
        assert dn.compact_sf == (top_k == 10)
        if inter == 8192:
            assert gu.stages == 2
        if top_k == 15:
            assert dn.stages == 3
        for op in (gu, dn):
            stage_bytes = 21504 if op.compact_sf else 22528
            # Include the driver's 1 KiB per CTA in the occupancy budget.
            assert op.storage.size_in_bytes() + 1024 <= stage_bytes * op.stages + 2048


def test_firefly_config():
    from flashinfer.fused_moe import api

    assert eval(repr(FireflyNvfp4Config()), vars(api)) == FireflyNvfp4Config()
    assert all(FireflyNvfp4Config.supported(a) for a in (100, 103, 107))
    assert not FireflyNvfp4Config.supported(90)
    assert not FireflyNvfp4Config.supported(120)


@pytest.mark.parametrize(
    "quant_kwargs",
    [
        pytest.param(
            {"per_token_scale": True, "swizzled_scale_factors": True}, id="swizzled"
        ),
        pytest.param(
            {"per_token_scale": False, "swizzled_scale_factors": True},
            id="swizzled-per-tensor",
        ),
    ],
)
def test_firefly_rejects_unsupported(quant_kwargs):
    config = MoEConfig(
        routing=RoutingConfig(num_experts=16, top_k=4),
        quant=QuantConfig(
            weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4, **quant_kwargs
        ),
        experts=ExpertConfig(intermediate_size=512),
        backend=BackendOptions(candidates=(FireflyNvfp4Config(),)),
    )
    with pytest.raises(RuntimeError):
        MoELayer(config)


def test_firefly_per_tensor_contract():
    """per_token_scale=None is per-tensor; a per-tensor layer rejects a pack
    with per-token scales, a per-token one a pack without them."""
    num_experts, top_k, hidden, inter, act = 16, 4, 1024, 512, SwiGLU()
    g, pack, w1, w2 = _setup(num_experts, top_k, hidden, inter, act)
    layer = _layer(num_experts, top_k, inter, act, 8, per_token=None)
    x_deq, q, sf, gs, ids, wts = _inputs(
        g, 8, hidden, num_experts, top_k, per_token=False
    )
    out = layer(
        MoEActivationPack(
            hidden_states_q=q, hidden_states_scale=sf, topk_ids=ids, topk_weights=wts
        ),
        pack,
    )
    ref = _reference(
        x_deq, ids, wts, w1, w2, act, inter, _mid_per_token(layer, 8, hidden)
    )
    assert _rel_rmse(out, ref) < 0.005
    ones = torch.ones(8, dtype=torch.float32, device="cuda")
    with pytest.raises(ValueError):
        layer(
            MoEActivationPack(
                hidden_states_q=q,
                hidden_states_scale=sf,
                topk_ids=ids,
                topk_weights=wts,
                per_token_scale=ones,
            ),
            pack,
        )
    with pytest.raises(ValueError):
        _layer(num_experts, top_k, inter, act, 8)(
            MoEActivationPack(
                hidden_states_q=q,
                hidden_states_scale=sf,
                topk_ids=ids,
                topk_weights=wts,
            ),
            pack,
        )


def test_firefly_rejects_4over6():
    from flashinfer import NVFP44Over6Config

    config = MoEConfig(
        routing=RoutingConfig(num_experts=16, top_k=4),
        quant=QuantConfig(
            weight=QuantFormat.NVFP4,
            activation=QuantFormat.NVFP4,
            per_token_scale=True,
            nvfp4_4over6=NVFP44Over6Config(),
        ),
        experts=ExpertConfig(intermediate_size=512),
        backend=BackendOptions(candidates=(FireflyNvfp4Config(),)),
    )
    with pytest.raises(RuntimeError):
        MoELayer(config)
    w = torch.zeros((16, 1024, 1024), dtype=torch.bfloat16, device="cuda")
    with pytest.raises(NotImplementedError):
        FireflyNvfp4Config.prepare_weights(
            w,
            w[:, :, :512].contiguous(),
            num_local_experts=16,
            hidden_size=1024,
            intermediate_size=512,
            nvfp4_4over6=NVFP44Over6Config(),
        )


def test_firefly_index_less_device():
    """MoELayer(device=torch.device("cuda")) (no index) runs on the current device."""
    num_experts, top_k, hidden, inter, act = 16, 4, 1024, 512, SwiGLU()
    g, pack, w1, w2 = _setup(num_experts, top_k, hidden, inter, act)
    config = MoEConfig(
        routing=RoutingConfig(num_experts=num_experts, top_k=top_k),
        quant=QuantConfig(
            weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4, per_token_scale=True
        ),
        experts=ExpertConfig(intermediate_size=inter),
        activation=act,
        execution=ExecutionConfig(tune_max_num_tokens=8),
        backend=BackendOptions(candidates=(FireflyNvfp4Config(),)),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        layer = MoELayer(config, device=torch.device("cuda"))
    x_deq, q, sf, gs, ids, wts = _inputs(g, 8, hidden, num_experts, top_k)
    out = layer(
        MoEActivationPack(
            hidden_states_q=q,
            hidden_states_scale=sf,
            topk_ids=ids,
            topk_weights=wts,
            per_token_scale=gs,
        ),
        pack,
    )
    ref = _reference(
        x_deq, ids, wts, w1, w2, act, inter, _mid_per_token(layer, 8, hidden)
    )
    assert _rel_rmse(out, ref) < 0.005


def _act_pack(q, sf, gs, ids, wts):
    return MoEActivationPack(
        hidden_states_q=q,
        hidden_states_scale=sf,
        topk_ids=ids,
        topk_weights=wts,
        per_token_scale=gs,
    )


def test_firefly_rejects_inputs_off_device():
    """Input tensors on the host (or on another GPU) are rejected with
    ValueError before any kernel is launched; the layer stays usable."""
    num_experts, top_k, hidden, inter, act = 16, 4, 1024, 512, SwiGLU()
    g, pack, w1, w2 = _setup(num_experts, top_k, hidden, inter, act)
    layer = _layer(num_experts, top_k, inter, act, 8)
    x_deq, q, sf, gs, ids, wts = _inputs(g, 8, hidden, num_experts, top_k)
    host = [t.cpu() for t in (q, sf, gs, ids, wts)]
    with pytest.raises(ValueError):
        layer(_act_pack(*host), pack)
    out = layer(_act_pack(q, sf, gs, ids, wts), pack)
    moe = layer.runners[0]._moes[hidden]
    view = pack.get_view("firefly_nvfp4")
    for i in range(5):  # one tensor off the device, the direct CuteMoE call
        args = [q, sf, gs, ids, wts]
        args[i] = args[i].cpu()
        with pytest.raises(ValueError):
            moe(args[0], args[1], args[2], view, topk_ids=args[3], topk_weights=args[4])
    with pytest.raises(ValueError):
        moe(q, sf, gs, view, topk_ids=ids, topk_weights=wts, out=out.cpu())
    if torch.cuda.device_count() > 1:
        other = torch.device("cuda", 1 - q.device.index)
        with pytest.raises(ValueError):
            layer(_act_pack(*(t.to(other) for t in (q, sf, gs, ids, wts))), pack)
    torch.cuda.synchronize()  # no asynchronous fault left behind
    ref = _reference(
        x_deq, ids, wts, w1, w2, act, inter, _mid_per_token(layer, 8, hidden)
    )
    assert _rel_rmse(layer(_act_pack(q, sf, gs, ids, wts), pack), ref) < 0.005


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_firefly_device_other_than_current():
    """MoELayer(device=cuda:1) runs on cuda:1 while cuda:0 is current (eager),
    and a CUDA graph captured on cuda:1 replays new inputs correctly."""
    num_experts, top_k, hidden, inter, act = 16, 4, 1024, 512, SwiGLU()
    dev = torch.device("cuda", 1)
    with torch.cuda.device(dev):
        g, pack, w1, w2 = _setup(num_experts, top_k, hidden, inter, act)
    config = MoEConfig(
        routing=RoutingConfig(num_experts=num_experts, top_k=top_k),
        quant=QuantConfig(
            weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4, per_token_scale=True
        ),
        experts=ExpertConfig(intermediate_size=inter),
        activation=act,
        execution=ExecutionConfig(tune_max_num_tokens=2048),
        backend=BackendOptions(candidates=(FireflyNvfp4Config(),)),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        layer = MoELayer(config, device=dev)
    for m in (2, 48, 2048):  # direct, short and long batches
        with torch.cuda.device(dev):
            x_deq, q, sf, gs, ids, wts = _inputs(g, m, hidden, num_experts, top_k)
        with torch.cuda.device(0):
            out = layer(_act_pack(q, sf, gs, ids, wts), pack)
        assert out.device == dev
        with torch.cuda.device(
            dev
        ):  # the reference's Triton kernel on the tensors' device
            ref = _reference(
                x_deq, ids, wts, w1, w2, act, inter, _mid_per_token(layer, m, hidden)
            )
            assert _rel_rmse(out, ref) < 0.005, f"M={m}"
    m = 48
    with torch.cuda.device(dev):
        x_deq, q, sf, gs, ids, wts = _inputs(g, m, hidden, num_experts, top_k)
        graph = torch.cuda.CUDAGraph()
        # a capture stream on this device: torch.cuda.graph's default capture stream is shared by all graphs and
        # lives on the device of the first capture in the process
        with torch.cuda.graph(graph, stream=torch.cuda.Stream(dev)):
            out = layer(_act_pack(q, sf, gs, ids, wts), pack)
        for _ in range(2):
            x_deq, q2, sf2, gs2, ids2, wts2 = _inputs(g, m, hidden, num_experts, top_k)
            for dst, src in ((q, q2), (sf, sf2), (gs, gs2), (ids, ids2), (wts, wts2)):
                dst.copy_(src)
            graph.replay()
            torch.cuda.synchronize(dev)
            ref = _reference(
                x_deq, ids, wts, w1, w2, act, inter, _mid_per_token(layer, m, hidden)
            )
            assert _rel_rmse(out, ref) < 0.005


@pytest.mark.parametrize("local", [4, 1])
def test_firefly_expert_parallel_top_k_above_local_experts(local):
    """Expert parallelism with more route slots (top_k) than local experts:
    the direct, short and long batches."""
    num_experts, top_k, hidden, inter, act = 32, 8, 1024, 512, SwiGLU()
    offset = 8
    g, pack, w1, w2 = _setup(local, top_k, hidden, inter, act)
    layer = _layer(
        num_experts,
        top_k,
        inter,
        act,
        1024,
        local_expert_offset=offset,
        local_num_experts=local,
    )
    for m in (2, 8, 64, 1024):
        x_deq, q, sf, gs, ids, wts = _inputs(g, m, hidden, num_experts, top_k)
        out = layer(_act_pack(q, sf, gs, ids, wts), pack)
        ref = _reference(
            x_deq,
            ids,
            wts,
            w1,
            w2,
            act,
            inter,
            _mid_per_token(layer, m, hidden),
            offset=offset,
        )
        if (
            ref.abs().max() == 0
        ):  # (one local expert: possibly no route of the batch is this rank's)
            assert torch.count_nonzero(out) == 0, f"M={m}"
        else:
            assert _rel_rmse(out, ref) < 0.005, f"M={m}"


@pytest.mark.parametrize("fused", [False, True], ids=["unfused", "fused"])
def test_firefly_relu2_n_tail_wide_hidden(fused):
    """ReLU2 with 256 not dividing I at H = 4096: the long batches' gate/up
    takes the 1-CTA kernel (its N tail) where the CTA-pair rule would apply."""
    num_experts, top_k, hidden, inter, act = 8, 8, 4096, 640, ReLU2()
    g, pack, w1, w2 = _setup(num_experts, top_k, hidden, inter, act)
    layer = _layer(num_experts, top_k, inter, act, 1024, fused=fused)
    for m in (64, 1024):
        x_deq, q, sf, gs, ids, wts = _inputs(g, m, hidden, num_experts, top_k)
        out = layer(_act_pack(q, sf, gs, ids, wts), pack)
        ref = _reference(
            x_deq, ids, wts, w1, w2, act, inter, _mid_per_token(layer, m, hidden)
        )
        assert torch.isfinite(out).all()
        assert _rel_rmse(out, ref) < (0.0065 if fused else 0.005), f"M={m}"


def test_firefly_situ_rejects_invalid_scales():
    """SiTU scales must be positive and finite (linear_scale None: no clamp),
    checked when the activation is built, not at the first kernel trace."""
    from flashinfer.experimental.firefly.activation import parse

    for spec in (
        "situ:gate_scale=0",
        "situ:gate_scale=-4",
        "situ:gate_scale=inf",
        "situ:linear_scale=0",
        "situ:linear_scale=nan",
    ):
        with pytest.raises(ValueError):
            parse(spec)
    assert parse("situ:linear_scale=none").linear_scale is None


def test_firefly_skips_unsupported_hidden_size():
    """A pack whose hidden size Firefly cannot run (H % 256 != 0) drops the
    candidate before packing: with no other candidate the layer reports that
    no backend accepts the inputs."""
    num_experts, top_k, hidden, inter, act = 16, 4, 1024, 512, SwiGLU()
    _, pack, _, _ = _setup(num_experts, top_k, hidden, inter, act)
    layer = _layer(num_experts, top_k, inter, act, 8)
    m, h = 8, 1152
    q = torch.zeros((m, h // 2), dtype=torch.uint8, device="cuda")
    sf = torch.zeros((m, h // 16), dtype=torch.float8_e4m3fn, device="cuda")
    gs = torch.ones(m, device="cuda")
    ids = torch.arange(top_k, dtype=torch.int32, device="cuda").repeat(m, 1)
    wts = torch.full((m, top_k), 0.25, device="cuda")
    with pytest.raises(NotImplementedError):
        layer(_act_pack(q, sf, gs, ids, wts), pack)


def test_firefly_rechecks_weight_layout():
    """A weight view whose tensor shares storage with a checked one but has
    another layout is checked again (and rejected)."""
    num_experts, top_k, hidden, inter, act = 16, 4, 1024, 512, SwiGLU()
    g, pack, _, _ = _setup(num_experts, top_k, hidden, inter, act)
    layer = _layer(num_experts, top_k, inter, act, 8)
    _, q, sf, gs, ids, wts = _inputs(g, 8, hidden, num_experts, top_k)
    layer(_act_pack(q, sf, gs, ids, wts), pack)
    moe = layer.runners[0]._moes[hidden]
    bad = dict(pack.get_view("firefly_nvfp4"))
    bad["w1"] = bad["w1"].transpose(1, 2)
    with pytest.raises(ValueError):
        moe(q, sf, gs, bad, topk_ids=ids, topk_weights=wts)


def test_firefly_failed_capture_keeps_arguments_consistent():
    """A capture that fails on new weights' missing direct descriptors leaves
    the plan's launch arguments matching the weights of its last call."""
    num_experts, top_k, hidden, inter, act = 16, 4, 1024, 512, SwiGLU()
    g, pack, w1, w2 = _setup(num_experts, top_k, hidden, inter, act)
    _, pack_b, _, _ = _setup(num_experts, top_k, hidden, inter, act, seed=1)
    layer = _layer(num_experts, top_k, inter, act, 8)
    view, view_b = pack.get_view("firefly_nvfp4"), pack_b.get_view("firefly_nvfp4")
    x_deq, q, sf, gs, ids, wts = _inputs(g, 2, hidden, num_experts, top_k)
    layer(_act_pack(q, sf, gs, ids, wts), pack)  # M = 2: the direct GEMMs
    moe = layer.runners[0]._moes[hidden]
    _, q1, sf1, gs1, ids1, wts1 = _inputs(g, 1, hidden, num_experts, top_k)
    moe(q1, sf1, gs1, view_b, topk_ids=ids1, topk_weights=wts1)  # B checked at M = 1
    graph = torch.cuda.CUDAGraph()
    with (
        pytest.raises(RuntimeError),
        torch.cuda.graph(graph, stream=torch.cuda.Stream(q.device)),
    ):
        moe(q, sf, gs, view_b, topk_ids=ids, topk_weights=wts)
    out = moe(q, sf, gs, view, topk_ids=ids, topk_weights=wts)
    ref = _reference(
        x_deq, ids, wts, w1, w2, act, inter, _mid_per_token(layer, 2, hidden)
    )
    assert _rel_rmse(out, ref) < 0.005


def test_firefly_preparation_builds_direct_descriptors():
    """The runner's preparation (no launch) also builds the direct GEMMs'
    descriptors of the packed weights, so the batch size can be captured."""
    num_experts, top_k, hidden, inter, act = 16, 4, 1024, 512, SwiGLU()
    g, pack, w1, w2 = _setup(num_experts, top_k, hidden, inter, act)
    layer = _layer(num_experts, top_k, inter, act, 8)
    runner = layer.runners[0]
    x_deq, q, sf, gs, ids, wts = _inputs(g, 2, hidden, num_experts, top_k)
    inputs = runner.pack_inputs(_act_pack(q, sf, gs, ids, wts), pack)
    runner.forward(inputs, do_preparation=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.Stream(q.device)):
        out = runner.forward(inputs)
    graph.replay()
    torch.cuda.synchronize()
    ref = _reference(
        x_deq, ids, wts, w1, w2, act, inter, _mid_per_token(layer, 2, hidden)
    )
    assert _rel_rmse(out, ref) < 0.005


@pytest.mark.parametrize("fused", [False, True], ids=["unfused", "fused"])
def test_firefly_repeated_expert_ids_stay_in_bounds(fused):
    """Tokens naming one expert in every slot, outside the contract (a token's
    ids must name distinct experts; not checked, the result is unspecified), on
    a short batch that lists each expert's routes (block_m <= 32): memory
    safety only. Nothing is read or written past the list (the routes past it
    are dropped), the output is finite and the next call is correct."""
    num_experts, top_k, hidden, inter, act = 16, 4, 1024, 512, SwiGLU()
    g, pack, w1, w2 = _setup(num_experts, top_k, hidden, inter, act)
    layer = _layer(num_experts, top_k, inter, act, 64, fused=fused)
    m = 64
    x_deq, q, sf, gs, ids, wts = _inputs(g, m, hidden, num_experts, top_k)
    rep = torch.full_like(ids, num_experts - 1)
    out = layer(_act_pack(q, sf, gs, rep, wts), pack)
    torch.cuda.synchronize()
    assert torch.isfinite(out).all()
    out = layer(_act_pack(q, sf, gs, ids, wts), pack)
    ref = _reference(
        x_deq, ids, wts, w1, w2, act, inter, _mid_per_token(layer, m, hidden)
    )
    assert _rel_rmse(out, ref) < (0.0065 if fused else 0.005)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_firefly_prepare_weights_on_device_other_than_current():
    """prepare_weights(device=cuda:1) with cuda:0 current puts every tensor of
    the view on cuda:1."""
    num_experts, hidden, inter = 8, 1024, 512
    dev = torch.device("cuda", 1)
    gen = torch.Generator(device=dev).manual_seed(0)
    w1 = (
        torch.randn((num_experts, 2 * inter, hidden), generator=gen, device=dev) * 0.02
    ).bfloat16()
    w2 = (
        torch.randn((num_experts, hidden, inter), generator=gen, device=dev) * 0.02
    ).bfloat16()
    with torch.cuda.device(0):
        view = FireflyNvfp4Config.prepare_weights(
            w1,
            w2,
            num_local_experts=num_experts,
            hidden_size=hidden,
            intermediate_size=inter,
            activation=SwiGLU(),
            device=dev,
        )
    for name, t in view.items():
        if isinstance(t, torch.Tensor):
            assert t.device == dev, name


@pytest.mark.parametrize("fused", [False, True], ids=["unfused", "fused"])
def test_firefly_top_k_32(fused):
    """top_k = 32, the largest supported, on the direct, short and long batches.
    The fused finalize adds each route into the BF16 output, one BF16 rounding
    per add, so its error grows with top_k as expected: relative RMSE about
    0.004 at top_k 8, 0.006 at 22 and 0.007 at 32 (FlashInfer's cute_dsl fused
    finalize gives the same numbers); hence its own bound here. The unfused
    finalize sums in FP32 and rounds once at any top_k."""
    num_experts, top_k, hidden, inter, act = 64, 32, 1024, 512, SwiGLU()
    g, pack, w1, w2 = _setup(num_experts, top_k, hidden, inter, act)
    layer = _layer(num_experts, top_k, inter, act, 1024, fused=fused)
    for m in (2, 64, 1024):
        x_deq, q, sf, gs, ids, wts = _inputs(g, m, hidden, num_experts, top_k)
        out = layer(_act_pack(q, sf, gs, ids, wts), pack)
        ref = _reference(
            x_deq, ids, wts, w1, w2, act, inter, _mid_per_token(layer, m, hidden)
        )
        assert _rel_rmse(out, ref) < (0.008 if fused else 0.005), f"M={m}"


def test_firefly_plan_built_inside_capture():
    """A batch size first seen inside a CUDA graph capture: building its plan
    writes nothing to the device, so a call before any replay is correct (the
    long batches' fused gate/up reads M from memory to zero the output rows)."""
    num_experts, top_k, hidden, inter, act = 8, 8, 1024, 512, SwiGLU()
    g, pack, w1, w2 = _setup(num_experts, top_k, hidden, inter, act)
    layer = _layer(num_experts, top_k, inter, act, 1100, fused=True)
    _, q, sf, gs, ids, wts = _inputs(g, 64, hidden, num_experts, top_k)
    layer(
        _act_pack(q, sf, gs, ids, wts), pack
    )  # constructs the CuteMoE outside the capture
    moe = layer.runners[0]._moes[hidden]
    view = pack.get_view("firefly_nvfp4")
    m = 1100  # the long batches
    x_deq, q, sf, gs, ids, wts = _inputs(g, m, hidden, num_experts, top_k)
    out = torch.randn((m, hidden), device="cuda").bfloat16()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.Stream(q.device)):
        moe(q, sf, gs, view, topk_ids=ids, topk_weights=wts, out=out)
    out = torch.randn(
        (m, hidden), device="cuda"
    ).bfloat16()  # not zeroed: the kernels zero it
    moe(q, sf, gs, view, topk_ids=ids, topk_weights=wts, out=out)
    ref = _reference(
        x_deq, ids, wts, w1, w2, act, inter, _mid_per_token(layer, m, hidden)
    )
    assert _rel_rmse(out, ref) < 0.0065


def test_firefly_construction_inside_capture_raises():
    """The CuteMoE's construction (the layer's first call: its workspace is
    allocated and zeroed) inside a CUDA graph capture raises instead of
    recording fills that would run only at a replay."""
    from flashinfer.experimental.firefly.moe import CuteMoE

    graph = torch.cuda.CUDAGraph()
    with (
        pytest.raises(RuntimeError),
        torch.cuda.graph(graph, stream=torch.cuda.Stream("cuda")),
    ):
        CuteMoE(8, 8, 1024, 512, max_tokens=64)


def test_firefly_rejects_misaligned_weight_view():
    """FP4 weights at an address 16- but not 32-byte aligned (a view into a
    larger buffer) are rejected by the weight check: the grouped GEMMs read
    them 32-byte aligned."""
    num_experts, top_k, hidden, inter, act = 16, 4, 1024, 512, SwiGLU()
    g, pack, _, _ = _setup(num_experts, top_k, hidden, inter, act)
    layer = _layer(num_experts, top_k, inter, act, 8)
    _, q, sf, gs, ids, wts = _inputs(g, 8, hidden, num_experts, top_k)
    layer(_act_pack(q, sf, gs, ids, wts), pack)
    moe = layer.runners[0]._moes[hidden]
    view = dict(pack.get_view("firefly_nvfp4"))
    w1 = view["w1"]
    n = w1.numel() * w1.element_size()
    raw = torch.empty(n + 64, dtype=torch.uint8, device=w1.device)
    off = (16 - raw.data_ptr()) % 32
    moved = raw[off : off + n].view(w1.dtype).view(w1.shape)
    moved.copy_(w1)
    assert moved.data_ptr() % 32 == 16
    view["w1"] = moved
    with pytest.raises(ValueError):
        moe(q, sf, gs, view, topk_ids=ids, topk_weights=wts)


def test_firefly_gated_i_odd_multiple_of_128_long_unfused():
    """A gated I with 256 not dividing it (I % 256 == 128), I >= 4096, on the
    long batches' unfused weight-major CTA-pair down: its K tiles stay 128 (no
    K tail for K 256)."""
    num_experts, top_k, hidden, inter, act = 16, 4, 4096, 4224, SwiGLU()
    g, pack, w1, w2 = _setup(num_experts, top_k, hidden, inter, act)
    layer = _layer(num_experts, top_k, inter, act, 2048)
    m = 2048
    x_deq, q, sf, gs, ids, wts = _inputs(g, m, hidden, num_experts, top_k)
    out = layer(_act_pack(q, sf, gs, ids, wts), pack)
    ref = _reference(
        x_deq, ids, wts, w1, w2, act, inter, _mid_per_token(layer, m, hidden)
    )
    assert _rel_rmse(out, ref) < 0.005


def test_firefly_layers_share_one_workspace():
    """The layers of one configuration share one CuteMoE (one workspace),
    allocated on the first forward, not when the inputs are packed; another
    configuration gets its own."""
    num_experts, top_k, hidden, inter, act = 16, 4, 1024, 512, SwiGLU()
    g, pack, w1, w2 = _setup(num_experts, top_k, hidden, inter, act)
    a = _layer(num_experts, top_k, inter, act, 64)
    b = _layer(num_experts, top_k, inter, act, 64)
    other = _layer(num_experts, top_k, inter, act, 128)
    x_deq, q, sf, gs, ids, wts = _inputs(g, 64, hidden, num_experts, top_k)
    a.runners[0].pack_inputs(_act_pack(q, sf, gs, ids, wts), pack)
    assert not a.runners[0]._moes  # nothing allocated by packing
    outs = [layer(_act_pack(q, sf, gs, ids, wts), pack) for layer in (a, b, other)]
    ref = _reference(x_deq, ids, wts, w1, w2, act, inter, _mid_per_token(a, 64, hidden))
    for out in outs:
        assert _rel_rmse(out, ref) < 0.005
    assert a.runners[0]._moes[hidden] is b.runners[0]._moes[hidden]
    assert other.runners[0]._moes[hidden] is not a.runners[0]._moes[hidden]


def _locality_domains() -> bool:
    """A GPU with two locality domains (SM107, and SM100 / SM103 where the
    driver reports two), where the locality tests run;
    there the SM -> domain probe must succeed (``_require_probe``), not skip
    them."""
    from flashinfer.experimental.firefly import locality

    return locality.supported()


def _sm107() -> bool:
    """An sm_107a GPU (Rubin): its die schedule (``schedule_die.DieRules``, sm_107a's
    decisions); SM100 / SM103 with two locality domains take its SM100 / SM103 ones."""
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 7)


def _require_probe():
    from flashinfer.experimental.firefly import locality

    assert locality.sm_table() is not None, (
        "the SM -> locality domain probe failed on a GPU with two domains"
    )


def _plan_launches(moe, m, weights=None):
    """The launches of ``moe``'s plan for M=m with these weights (FP32 routing
    weights, as ``_inputs``; without weights the ordinary layout's plan, built
    here if not yet): (kernel object, argument specs), the kernel objects found
    by their compiled functions. This relies on moe._COMPILED mapping each key
    to (op, compiled function); a cache hit reuses the original op."""
    from flashinfer.experimental.firefly import moe as fm

    local = fm.ORDINARY if weights is None else moe._weights(weights)[2]
    plan = moe.plan(m, torch.float32, local)
    ops = {id(compiled): op for op, compiled in fm._COMPILED.values()}
    return [(ops[id(compiled)], specs) for compiled, specs in plan.launches]


def _gemms(moe, m, weights):
    """The grouped GEMMs (gate/up, then down) of that plan."""
    return [
        op
        for op, _ in _plan_launches(moe, m, weights)
        if type(op).__name__ == "GroupedGemm"
    ]


def test_firefly_die_w256_low_band():
    """SM103 by die: neither w256 GEMM below the token-major gate/up pairs (128-130 routes per expert); SM100 and
    SM103 without the dies keep them."""
    from flashinfer.experimental.firefly.schedule import Rules
    from flashinfer.experimental.firefly.schedule_die import DieRules

    sm103, sm100 = DieRules(False, 232448, True), DieRules(False, 232448)
    rules = Rules()
    # (topk, experts, H, I, the token-major pairs' first M): DeepSeek V3, DeepSeek-V4.1 Flash, Qwen3.8-2.4T
    for topk, experts, h, i, start in (
        (8, 256, 7168, 2048, 4169),
        (6, 384, 5120, 2304, 8339),
        (10, 512, 8192, 2048, 6671),
    ):
        m = 128 * experts // topk
        assert sm103.w256_low_band(m, topk, experts)
        assert sm103.w256_low_band(start - 1, topk, experts)
        assert not sm103.w256_low_band(start, topk, experts)
        assert not sm100.w256_low_band(m, topk, experts)

        def w256(die_rules, die):
            return rules.w256(
                m,
                topk,
                h,
                i,
                experts,
                two=False,
                gated=True,
                fused=False,
                die_w1=die,
                die_w2=die,
                die_rules=die_rules,
            )

        assert w256(sm100, True) == (True, True)
        assert w256(sm103, False) == (True, True)
        assert w256(sm103, True) == (False, False)


@pytest.mark.parametrize("arch", ["sm100", "sm103", "sm107"])
def test_firefly_workspace_covers_layer_layouts(arch):
    """The workspace holds what every layout of the two layers needs, under each architecture's rules with two
    locality domains (host-side sizing only). ``localize_weights`` keeps a layer ordinary where its split allocation
    falls back, so one GEMM can run by die without the other: then the down can need a pair table that neither the
    ordinary nor the split weights need (SM103, DeepSeek V3 at M = 4096), or a larger one (sm_107a)."""
    import itertools

    from flashinfer.experimental.firefly import moe as fm
    from flashinfer.experimental.firefly import schedule_sm107 as rubin
    from flashinfer.experimental.firefly.schedule import Rules
    from flashinfer.experimental.firefly.schedule_die import DieRules

    layouts = [fm.WeightLayout(*b) for b in itertools.product((False, True), repeat=4)]
    sm107 = arch == "sm107"
    # DeepSeek V3, GLM-5.3-Flash: the batches around 128 and 144-160 routes per expert
    for e, top_k, h, i in ((256, 8, 7168, 2048), (288, 8, 4096, 2048)):
        layer = fm.CuteMoE(e, top_k, h, i, max_tokens=5300)
        layer.sm107 = sm107
        layer.rules = rubin.Rules() if sm107 else Rules()
        layer.die_rules = DieRules(sm107, layer.cta_smem, arch == "sm103")
        for m in range(3800, 5300):
            have = layer._sizes(m)
            for local in layouts:
                for k, v in layer._sizes_of(m, local).items():
                    assert v <= have.get(k, 0), (m, local, k, v, have.get(k, 0))


def test_firefly_w256_rotation_scope():
    """Leave single-row experts and mixed pair counts near a boundary in the original order; else the
    pair rows most experts have."""
    from flashinfer.experimental.firefly.schedule import rotate_w256

    # 22 routes per token, 512 experts. The mean crosses 256 and 512 near 5958 and 11916 tokens.
    for m in (4096, 6144, 6732, 10929, 12288, 12991):
        assert rotate_w256(m, 22, 512) == 0
    for m in (6733, 8192, 10928):
        assert rotate_w256(m, 22, 512) == 2
    for m in (12992, 13312, 14336, 16384):
        assert rotate_w256(m, 22, 512) == 3
    assert rotate_w256(10240, 8, 256) == 2


def test_firefly_w256_rotation():
    """Compare the kernel's stateless step with the closed form for each pair rank."""
    from flashinfer.experimental.firefly.gemm import _w256_next, _w256_rotation

    assert _w256_rotation(0, 4, 2) == (0, 0, 0)
    for rows in (2, 3, 4):
        for g in (1, 2, 3, 4, 36, 37, 38, 39, 40, 50, 52, 53, 54, 55, 56, 74, 76, 106):
            for width in (1, 3, 4, 8, 9, 10, 14, 16, 18, 28, 32):
                params = _w256_rotation(g, width, rows)
                u = math.gcd(g, width)
                d = math.gcd(g // u, rows)
                q = rows * width // (u * d)
                # the original order already balances the period exactly when d == 1
                assert (params[1] == 0) == (d == 1)
                for rank in range(g):
                    visits = [0] * rows
                    j = rank
                    for i in range(q * d):
                        shift = u * (i // q) if d > 1 else 0
                        assert j == i * g + (rank + shift) % g
                        visits[j // width % rows] += 1
                        nxt = _w256_next(j, params)
                        assert nxt > j
                        j = nxt
                    # Equal work for costs repeating every `rows` pair rows.
                    assert visits == [width // u] * rows


@pytest.mark.parametrize("groups", [(76,), (36, 40), (39, 37), (38, 38), (56, 50)])
def test_firefly_w256_rotation_coverage(groups):
    """A partial last wave can end different ranks early. Cover both lists exactly once."""
    from flashinfer.experimental.firefly.gemm import (
        GroupedGemm,
        _w256_next,
        _w256_rotation,
    )
    from flashinfer.experimental.firefly.locality import SmTable

    table = SmTable((), tuple(2 * g for g in groups)) if len(groups) == 2 else None
    for width in (1, 4, 9, 14, 18):
        op = GroupedGemm(
            256 * width * len(groups),
            2048,
            128,
            128,
            256,
            5,
            False,
            two_cta=True,
            w256=True,
            x_gather=True,
            x_sf_gather=3,
            unit_a_gs=True,
            die=table,
            wsplit=64 if table else 0,
        )
        op.set_w256_grid(2 * sum(groups), 3)
        steps = tuple(_w256_rotation(g, width, 3) for g in groups)
        assert op.rotation == (steps if any(u for _, u, _ in steps) else ())
        rows = {0, 1, 127}
        for g in groups:
            for n in (g, 2 * g, 7 * g):
                rows.update(((n - 1) // width, n // width, n // width + 1))
        for count in rows:
            size = count * width
            seen = set()
            for die, g in enumerate(groups):
                for rank in range(g):
                    j = rank
                    while j < size:
                        row, col = divmod(j, width)
                        tile = (row * len(groups) + die) * width + col
                        assert tile not in seen
                        seen.add(tile)
                        j = _w256_next(j, op.rotation[die]) if op.rotation else j + g
            assert seen == set(range(size * len(groups)))


@pytest.mark.skipif(_sm107(), reason="SM100 / SM103 gate/up pairing rules")
@pytest.mark.parametrize(
    "act,fused,per_token",
    [
        pytest.param(SwiGLU(), False, True, id="swiglu"),
        pytest.param(SwiGLU(), True, True, id="swiglu-fused"),
        pytest.param(
            SwiGLU(alpha=1.702, beta=1.0, limit=7.0), False, True, id="swiglu-oa"
        ),
        pytest.param(GeGLU(), False, False, id="geglu-per-tensor"),
    ],
)
def test_firefly_gate_up_weight_major_pairs(act, fused, per_token, monkeypatch):
    """The long batches' gate/up CTA pairs weight-major over each pair's live
    rows (``Rules.gate_up_w256``, SM100 / SM103), with the pair rule forced at
    this small shape: the bits of the token-major pairs (unfused) and the
    reference, at M = 1024 (SelectExperts' atomic offsets: the gate/up zeroes
    the counts) and M = 6144 (ScanCounts), expert row counts around multiples
    of 128 (pairs with an empty or partial second block)."""
    from flashinfer.experimental.firefly import moe as fm, schedule as sched

    monkeypatch.setattr(sched, "two_cta_gate_up", lambda *a, **k: True)
    num_experts, top_k, hidden, inter = 32, 8, 1024, 768
    g = torch.Generator(device="cuda").manual_seed(0)
    w1_bf, w2_bf = _bf16_experts(g, num_experts, top_k, hidden, inter)
    view = FireflyNvfp4Config.prepare_weights(
        w1_bf,
        w2_bf,
        num_local_experts=num_experts,
        hidden_size=hidden,
        intermediate_size=inter,
        activation=act,
    )
    w1, w2 = _dequant_experts(w1_bf), _dequant_experts(w2_bf)
    ms = (1024, 6144)
    inputs = [
        _inputs(g, m, hidden, num_experts, top_k, per_token=per_token) for m in ms
    ]
    outs = {}
    for w256 in (True, False):
        monkeypatch.setattr(sched.Rules, "gate_up_w256", lambda self, v=w256: v)
        # (the workspace sizes are cached per configuration; the rule, hence the rows' padding, changed)
        monkeypatch.setattr(fm, "_SIZES", {})
        moe = fm.CuteMoE(
            num_experts,
            top_k,
            hidden,
            inter,
            max_tokens=max(ms),
            use_fused_finalize=fused,
            activation=act,
            per_token_scale=per_token,
        )
        for m, (x_deq, q, sf, gs, ids, wts) in zip(ms, inputs, strict=True):
            out = moe(q, sf, gs, view, topk_ids=ids, topk_weights=wts)
            gate_up = _gemms(moe, m, view)[0]
            assert gate_up.two_cta and gate_up.w256 == w256, f"M={m}"
            ref = _reference(x_deq, ids, wts, w1, w2, act, inter, False)
            err = _rel_rmse(out, ref)
            assert err < (0.0065 if fused else 0.005), f"M={m} w256={w256}: {err}"
            outs[w256, m] = out
    if not fused:
        for m in ms:
            assert torch.equal(outs[True, m], outs[False, m]), f"M={m}"


def test_firefly_split_tile_matches_split_layout():
    """``locality.split_tile`` names the tile of the split layout ``[2, E, N /
    2, ...]`` that holds each tile of the ordinary layout (128- and 256-row
    tiles)."""
    from flashinfer.experimental.firefly.locality import split_tile

    for e, n in ((3, 512), (5, 1536), (2, 2048)):
        rows = torch.arange(e * n).view(e, n)
        split = rows.view(e, 2, n // 2).transpose(0, 1).reshape(-1)
        for tile in (128, 256):
            nt = n // tile
            for w in range(e * nt):
                s = split_tile(w, nt, e)
                assert torch.equal(
                    split[s * tile : (s + 1) * tile],
                    rows.view(-1)[w * tile : (w + 1) * tile],
                ), (e, n, tile, w)


def test_firefly_localize_falls_back(monkeypatch):
    """Without two locality domains ``localize_weights`` keeps the weights as
    they are, in either mode, without probing the SM table; an unknown mode
    raises. The experts would split otherwise (the 4 MiB threshold of
    ``split_layout`` forced off), so the fallback is that of the domains."""
    from flashinfer.experimental.firefly import (
        locality,
        schedule_die as sdie,
        weights,
    )

    def no_probe(device=None):
        raise AssertionError("sm_table probed without two locality domains")

    monkeypatch.setattr(locality, "supported", lambda device=None: False)
    monkeypatch.setattr(locality, "sm_table", no_probe)
    monkeypatch.setattr(sdie, "DIE_LARGE_EXPERT", 0)
    num_experts, hidden, inter, act = 4, 512, 256, SwiGLU()
    assert sdie.split_layout(2 * inter * hidden // 2, hidden * inter // 2)
    w1 = torch.randn((num_experts, 2 * inter, hidden), device="cuda").bfloat16()
    w2 = torch.randn((num_experts, hidden, inter), device="cuda").bfloat16()
    kw = dict(
        num_local_experts=num_experts,
        hidden_size=hidden,
        intermediate_size=inter,
        activation=act,
    )
    for mode in (True, "copy", "split"):
        view = FireflyNvfp4Config.prepare_weights(w1, w2, localize=mode, **kw)
        assert view["w1"].dim() == 3 and view["w2"].dim() == 3
        assert "w1d" not in view and "w2d" not in view
    kw2 = weights.view_weights(view)
    assert all(a is b for a, b in zip(weights.localize_weights(kw2), kw2, strict=True))
    with pytest.raises(ValueError):
        weights.localize_weights(kw2, "auto")


@pytest.mark.skipif(
    not torch.cuda.is_available() or not _locality_domains(),
    reason="needs a GPU with two locality domains",
)
@pytest.mark.parametrize("fused", [False, True], ids=["unfused", "fused"])
def test_firefly_split_weights(fused, monkeypatch):
    """The split layout as the only copy (``prepare_weights(localize="split")``):
    small experts keep the ordinary layout; with the threshold forced, the
    direct path over the split layout (M=1), the grouped path instead of it
    (M=4, ``split_direct``), the short batches (M=64: by die on SM107, off-die
    on SM100 / SM103) and a long batch (M=2048: off-die on SM107, by die on
    SM100 / SM103, ``DieRules``) give the bits of the ordinary layout (unfused)
    and the reference."""
    from flashinfer.experimental.firefly import (
        locality,
        moe as fm,
        schedule_die as sdie,
    )

    _require_probe()
    num_experts, top_k, hidden, inter, act = 32, 8, 1024, 1024, SwiGLU()
    g = torch.Generator(device="cuda").manual_seed(0)
    w1_bf = (
        torch.randn((num_experts, 2 * inter, hidden), generator=g, device="cuda") * 0.02
    ).bfloat16()
    w2_bf = (
        torch.randn((num_experts, hidden, inter), generator=g, device="cuda") * 0.02
    ).bfloat16()
    kw = dict(
        num_local_experts=num_experts,
        hidden_size=hidden,
        intermediate_size=inter,
        activation=act,
    )
    plain = FireflyNvfp4Config.prepare_weights(w1_bf, w2_bf, **kw)
    # 1.5 MiB experts: the ordinary layout (split_layout)
    small = FireflyNvfp4Config.prepare_weights(w1_bf, w2_bf, localize="split", **kw)
    assert small["w1"].dim() == 3 and "w1d" not in small
    monkeypatch.setattr(sdie, "DIE_LARGE_EXPERT", 0)
    view = FireflyNvfp4Config.prepare_weights(w1_bf, w2_bf, localize="split", **kw)
    assert "w1d" not in view and "w2d" not in view
    for k in ("w1", "w1_sf", "w2", "w2_sf"):
        assert view[k].dim() == 4 and locality.is_split(view[k]), k
        e, n = plain[k[:2]].shape[:2]
        assert torch.equal(
            view[k].transpose(0, 1).reshape(-1),
            plain[k].reshape(e, n, -1).reshape(-1),
        ), k
    w1, w2 = _dequant_experts(w1_bf), _dequant_experts(w2_bf)
    moe = fm.CuteMoE(
        num_experts, top_k, hidden, inter, max_tokens=2048, use_fused_finalize=fused
    )
    local = moe._weights(view)[2]
    assert local == (True, True, True, True)
    for m in (1, 4, 64, 2048):
        x_deq, q, sf, gs, ids, wts = _inputs(g, m, hidden, num_experts, top_k)
        out = moe(q, sf, gs, view, topk_ids=ids, topk_weights=wts)
        mid_pt = not moe.plan(m, torch.float32, local).mid_unit
        ref = _reference(x_deq, ids, wts, w1, w2, act, inter, mid_pt)
        assert _rel_rmse(out, ref) < (0.0065 if fused else 0.005), f"M={m}"
        if not fused:
            base = moe(q, sf, gs, plain, topk_ids=ids, topk_weights=wts)
            assert torch.equal(out, base), f"M={m}"
    assert moe.plan(1, torch.float32, local).sched.direct
    assert not moe.plan(4, torch.float32, local).sched.direct
    assert any(
        type(op).__name__ == "DirectGemm" and op.wsplit
        for op, _ in _plan_launches(moe, 1, view)
    )
    if not fused:
        long_ops = _gemms(moe, 2048, view)
        if _sm107():  # the long batch's GEMMs off-die over the split layout
            assert any(op.wsplit and not op.die for op in long_ops)
        else:  # SM100 / SM103: the long batches by die
            assert long_ops and all(op.wsplit and op.die for op in long_ops)
            assert not any(op.die for op in _gemms(moe, 64, view))


@pytest.mark.skipif(
    not torch.cuda.is_available() or not _locality_domains(),
    reason="needs a GPU with two locality domains (to make split weights)",
)
def test_firefly_split_weights_without_die_rules(monkeypatch):
    """Split-layout weights copied out of their dies' memory (the layout kept,
    the placement lost) on a GPU without die rules (no two locality domains
    reported: ``CuteMoE.die_rules`` None): the kernels only address the split
    layout, and the direct path (M=1) and a short batch (M=32) give the bits
    of the ordinary weights."""
    from flashinfer.experimental.firefly import moe as fm, schedule_die as sdie

    _require_probe()
    num_experts, top_k, hidden, inter = 32, 8, 1024, 1024
    g = torch.Generator(device="cuda").manual_seed(0)
    w1_bf, w2_bf = _bf16_experts(g, num_experts, top_k, hidden, inter)
    kw = dict(
        num_local_experts=num_experts,
        hidden_size=hidden,
        intermediate_size=inter,
        activation=SwiGLU(),
    )
    plain = FireflyNvfp4Config.prepare_weights(w1_bf, w2_bf, **kw)
    monkeypatch.setattr(sdie, "DIE_LARGE_EXPERT", 0)  # the split layout here
    view = FireflyNvfp4Config.prepare_weights(w1_bf, w2_bf, localize="split", **kw)
    copied = {k: v.clone() if torch.is_tensor(v) else v for k, v in view.items()}
    moe = fm.CuteMoE(num_experts, top_k, hidden, inter, max_tokens=64)
    moe.die_rules = None  # as where the driver reports no two locality domains
    local = moe._weights(copied)[2]
    assert local == (False, False, True, True)
    assert moe.plan(1, torch.float32, local).sched.direct
    assert not moe.plan(32, torch.float32, local).sched.direct
    for m in (1, 32):
        _, q, sf, gs, ids, wts = _inputs(g, m, hidden, num_experts, top_k)
        out = moe(q, sf, gs, copied, topk_ids=ids, topk_weights=wts)
        base = moe(q, sf, gs, plain, topk_ids=ids, topk_weights=wts)
        assert torch.equal(out, base), f"M={m}"


@pytest.mark.skipif(
    not _sm107(), reason="the long batches' PDL is sm_107a's (long_pdl)"
)
@pytest.mark.parametrize("fused", [False, True], ids=["unfused", "fused"])
def test_firefly_long_batch_pdl(fused):
    """sm_107a at H > 1024 (``schedule_sm107.long_pdl``): a long batch's
    gate/up triggers its dependents early (``trigger_early``) and its 1-CTA
    down launches with PDL, the fused (token-major) one with its TMA descriptor
    copies in the other half of ``tmaps``. Graph replays of new inputs match
    the reference and, unfused, the bits of the same kernels launched without
    PDL (``enable_pdl=False``)."""
    from flashinfer.experimental.firefly import moe as fm

    # 64 routes per expert: a long batch, with a 1-CTA down fused and unfused (the
    # weight-major CTA pair down from 128)
    num_experts, top_k, hidden, inter, act, m = 128, 8, 2048, 768, SwiGLU(), 1024
    g = torch.Generator(device="cuda").manual_seed(0)
    w1_bf, w2_bf = _bf16_experts(g, num_experts, top_k, hidden, inter)
    view = FireflyNvfp4Config.prepare_weights(
        w1_bf,
        w2_bf,
        num_local_experts=num_experts,
        hidden_size=hidden,
        intermediate_size=inter,
        activation=act,
    )
    w1, w2 = _dequant_experts(w1_bf), _dequant_experts(w2_bf)
    kw = dict(max_tokens=m, use_fused_finalize=fused)
    moe = fm.CuteMoE(num_experts, top_k, hidden, inter, **kw)
    nopdl = fm.CuteMoE(num_experts, top_k, hidden, inter, enable_pdl=False, **kw)
    assert not moe.plan(m, torch.float32).sched.launch_pdl  # a long batch
    gate_up, down = _gemms(moe, m, view)
    assert not down.two_cta, "a 1-CTA down at this shape"
    assert gate_up.trigger_early and down.launch_pdl
    if fused:
        assert down.token_major and moe._tmaps(down) is not moe._tmaps(gate_up)
    x_deq, q, sf, gs, ids, wts = _inputs(g, m, hidden, num_experts, top_k)
    moe(
        q, sf, gs, view, topk_ids=ids, topk_weights=wts
    )  # (compiled outside the capture)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = moe(q, sf, gs, view, topk_ids=ids, topk_weights=wts)
    for _ in range(3):
        x_deq, q2, sf2, gs2, ids2, wts2 = _inputs(g, m, hidden, num_experts, top_k)
        for dst, src in ((q, q2), (sf, sf2), (gs, gs2), (ids, ids2), (wts, wts2)):
            dst.copy_(src)
        graph.replay()
        torch.cuda.synchronize()
        mid_pt = not moe.plan(m, torch.float32).mid_unit
        ref = _reference(x_deq, ids, wts, w1, w2, act, inter, mid_pt)
        assert _rel_rmse(out, ref) < (0.0065 if fused else 0.005)
        if not fused:
            base = nopdl(q, sf, gs, view, topk_ids=ids, topk_weights=wts)
            assert torch.equal(out, base)


@pytest.mark.skipif(not _sm107(), reason="SM107 short-batch rules")
@pytest.mark.parametrize("inter,limit", [(2048, 24), (4096, 22)])
def test_firefly_sm107_short_tiles(inter, limit):
    """At M <= 1024 the last bm32 batch depends on the intermediate width."""
    from flashinfer.experimental.firefly import moe as fm

    last = limit * 32
    layer = fm.CuteMoE(256, 8, 4096, inter, max_tokens=last + 1)
    assert layer._geometry(last)["bm"] == 32
    assert layer._geometry(last + 1)["bm"] == 64


@pytest.mark.skipif(
    not _sm107() or not _locality_domains(),
    reason="needs SM107 with two locality domains",
)
@pytest.mark.parametrize("fused", [False, True], ids=["unfused", "fused"])
def test_firefly_sm107_w256_dispatch(fused):
    """Check the low and high intervals, their gap, and both layouts on one layer.
    The high interval uses the unfused down's padding limit for either finalize.
    ReLU2's gate/up never runs weight-major, its down only in the low interval
    where the gate/up pairs. An expert-parallel rank counts the routes per
    expert over all experts, so its plans match the whole layer's."""
    from flashinfer.experimental.firefly import moe as fm

    _require_probe()
    e, top_k, h, i = 64, 8, 4096, 2048
    kw = dict(max_tokens=3072, use_fused_finalize=fused, per_token_scale=False)
    layer = fm.CuteMoE(e, top_k, h, i, **kw)
    relu2 = fm.CuteMoE(e, top_k, h, i, activation=ReLU2(), **kw)
    rank = fm.CuteMoE(
        e, top_k, h, i, local_expert_offset=16, local_num_experts=16, **kw
    )
    split = fm.WeightLayout(True, True, True, True)
    for rpe, low, high in (
        (128, False, False),
        (144, True, False),
        (240, True, False),
        (241, False, False),
        (287, False, False),
        (288, False, True),
        (320, False, True),
        (384, False, False),
    ):
        m = rpe * e // top_k
        plain = layer._geometry(m)
        local = layer._geometry(m, split)
        assert not plain["w256"]
        assert local["w256"] == high
        assert plain["down_w256"] == ((low or high) and not fused)
        assert local["down_w256"] == (high and not fused)
        for g in (relu2._geometry(m), relu2._geometry(m, split)):
            assert not g["w256"]
            assert not g["down_w256"] or (low and not fused)
        g = relu2._geometry(m)
        assert g["down_w256"] == (low and not fused and g["two"])
        if rpe == 144:
            assert g["two"]  # (the case where ReLU2's down runs weight-major)
        for ref, lay in ((plain, None), (local, split)):
            g = rank._geometry(m) if lay is None else rank._geometry(m, lay)
            assert (g["w256"], g["down_w256"]) == (ref["w256"], ref["down_w256"])

    # Exercise the padded unit-scale buffer and both GEMMs at R = 320.
    m = 2560
    g = torch.Generator(device="cuda").manual_seed(0)
    w1, w2 = _bf16_experts(g, e, top_k, h, i)
    view = FireflyNvfp4Config.prepare_weights(
        w1,
        w2,
        num_local_experts=e,
        hidden_size=h,
        intermediate_size=i,
        activation=SwiGLU(),
        localize=True,
    )
    x, q, sf, gs, ids, wts = _inputs(g, m, h, e, top_k, per_token=False)
    out = layer(q, sf, gs, view, topk_ids=ids, topk_weights=wts)
    gate_up, down = _gemms(layer, m, view)
    assert gate_up.die and gate_up.w256 and gate_up.k128 and gate_up.w_l2_256
    assert down.w256 == (not fused) and down.token_major == fused
    assert not down.launch_pdl and not gate_up.trigger_early
    ref = _reference(
        x, ids, wts, _dequant_experts(w1), _dequant_experts(w2), SwiGLU(), i, False
    )
    assert _rel_rmse(out, ref) < 0.005


@pytest.mark.skipif(not _sm107(), reason="K-128 MMAs and long-batch PDL need SM107")
def test_firefly_w256_k128_tails(monkeypatch):
    """Exercise both scale layouts of a K-128 MMA and the 128-row pair table
    in either GEMM. At this shape the usual down is 1-CTA with PDL. A w256
    down must also suppress the gate/up's early trigger when it uses the table."""
    from flashinfer.experimental.firefly import moe as fm, schedule_sm107 as rubin

    counts = (1, 127, 128, 129, 255, 256, 257, 383)
    top_k, hidden, inter, act, m = 8, 1536, 1024, SwiGLU(), sum(counts)
    num_experts = len(counts) * top_k
    g = torch.Generator(device="cuda").manual_seed(0)
    w1, w2 = _bf16_experts(g, num_experts, top_k, hidden, inter)
    view = FireflyNvfp4Config.prepare_weights(
        w1,
        w2,
        num_local_experts=num_experts,
        hidden_size=hidden,
        intermediate_size=inter,
        activation=act,
    )
    x_deq, q, sf, gs, ids, wts = _inputs(g, m, hidden, num_experts, top_k)
    groups = torch.arange(num_experts, device="cuda", dtype=ids.dtype).view(-1, top_k)
    ids.copy_(groups.repeat_interleave(torch.tensor(counts, device="cuda"), dim=0))
    ref = _reference(
        x_deq, ids, wts, _dequant_experts(w1), _dequant_experts(w2), act, inter, False
    )
    base = None
    for gu, dn in ((False, False), (True, False), (False, True), (True, True)):
        monkeypatch.setattr(
            rubin.Rules, "w256", lambda self, *args, v=(gu, dn), **kw: v
        )
        monkeypatch.setattr(fm, "_SIZES", {})  # padding and pair table change
        moe = fm.CuteMoE(num_experts, top_k, hidden, inter, max_tokens=m)
        out = moe(q, sf, gs, view, topk_ids=ids, topk_weights=wts)
        gate_up, down = _gemms(moe, m, view)
        assert gate_up.k128 and down.k128
        assert gate_up.w256 == gu and down.w256 == dn
        assert gate_up.pair_table == (gu and not dn)
        assert down.pair_table == (dn and not gu)
        assert gate_up.trigger_early == down.launch_pdl == (not dn)
        if base is None:
            assert _rel_rmse(out, ref) < 0.005
            base = out
        else:
            assert torch.equal(out, base), (gu, dn)


@pytest.mark.skipif(
    not _sm107() or not _locality_domains(),
    reason="needs SM107 with two locality domains (its die schedule)",
)
@pytest.mark.parametrize("fused", [False, True], ids=["unfused", "fused"])
def test_firefly_localized_weights(fused, monkeypatch):
    """Split copies of the weights on the dies' memory
    (``prepare_weights(localize="copy")``): the direct, short (by die and not)
    and long batches (by die: 1-CTA, and with the CTA-pair rules forced at
    this small shape, the token-major pairs and the weight-major pair down)
    give the bits of weights without them (unfused) and the reference, through
    the layer and through ``CuteMoE``."""
    from flashinfer.experimental.firefly import (
        locality,
        moe as fm,
        schedule as sched,
        schedule_die as sdie,
        schedule_sm107 as rubin,
    )

    _require_probe()
    # the die schedule at this small shape (short and long batches)
    monkeypatch.setattr(sdie, "DIE_MIN_BYTES", 0)
    monkeypatch.setattr(sdie, "DIE_MIN_BYTES_BM64", 0)
    monkeypatch.setattr(sdie, "DIE_LONG_H", 0)
    num_experts, top_k, hidden, inter, act = 32, 8, 1024, 1024, SwiGLU()
    g = torch.Generator(device="cuda").manual_seed(0)
    w1_bf = (
        torch.randn((num_experts, 2 * inter, hidden), generator=g, device="cuda") * 0.02
    ).bfloat16()
    w2_bf = (
        torch.randn((num_experts, hidden, inter), generator=g, device="cuda") * 0.02
    ).bfloat16()
    kw = dict(
        num_local_experts=num_experts,
        hidden_size=hidden,
        intermediate_size=inter,
        activation=act,
    )
    view = FireflyNvfp4Config.prepare_weights(w1_bf, w2_bf, localize="copy", **kw)
    plain = FireflyNvfp4Config.prepare_weights(w1_bf, w2_bf, **kw)
    for k in ("w1", "w1_sf", "w2", "w2_sf"):
        d = view[k[:2] + "d" + k[2:]]
        assert d.dim() == 4 and locality.is_split(d), k
        e, n = view[k[:2]].shape[:2]
        assert torch.equal(
            d.transpose(0, 1).reshape(-1), plain[k].reshape(e, n, -1).reshape(-1)
        ), k
    w1, w2 = _dequant_experts(w1_bf), _dequant_experts(w2_bf)
    moe = fm.CuteMoE(
        num_experts, top_k, hidden, inter, max_tokens=4096, use_fused_finalize=fused
    )
    for m in (1, 3, 16, 256, 4096):
        x_deq, q, sf, gs, ids, wts = _inputs(g, m, hidden, num_experts, top_k)
        out = moe(q, sf, gs, view, topk_ids=ids, topk_weights=wts)
        mid_pt = not moe.plan(m, torch.float32, moe._weights(view)[2]).mid_unit
        ref = _reference(x_deq, ids, wts, w1, w2, act, inter, mid_pt)
        assert _rel_rmse(out, ref) < (0.0065 if fused else 0.005), f"M={m}"
        if not fused:
            base = moe(q, sf, gs, plain, topk_ids=ids, topk_weights=wts)
            assert torch.equal(out, base), f"M={m}"
    ops = [op for m in (1, 3, 16, 256, 4096) for op in _gemms(moe, m, view) if op.die]
    assert any(op.wsplit == num_experts and not op.token_major for op in ops)
    assert any(op.token_major and not op.two_cta for op in ops)
    if fused:
        # the long batches' 1-CTA down by die with the stages of sm_107a's whole
        # shared memory (die_long_down_smem)
        assert any(
            op.token_major and not op.two_cta and op.smem_bytes() > moe.cta_smem
            for op in ops
        )
    # the short batches by die with the stages of sm_107a's whole shared memory
    # (die_cta_smem, forced at this H)
    monkeypatch.setattr(sdie, "DIE_SMEM_H", 0)
    monkeypatch.setattr(sdie, "DIE_SMEM_H_FUSED", 0)
    mo = fm.CuteMoE(
        num_experts, top_k, hidden, inter, max_tokens=256, use_fused_finalize=fused
    )
    for m in (16, 256):
        x_deq, q, sf, gs, ids, wts = _inputs(g, m, hidden, num_experts, top_k)
        out = mo(q, sf, gs, view, topk_ids=ids, topk_weights=wts)
        ref = _reference(x_deq, ids, wts, w1, w2, act, inter, False)
        assert _rel_rmse(out, ref) < (0.0065 if fused else 0.005), f"327 KB M={m}"
        if not fused:
            base = mo(q, sf, gs, plain, topk_ids=ids, topk_weights=wts)
            assert torch.equal(out, base), f"327 KB M={m}"
    assert any(
        op.die and op.smem_bytes() > mo.cta_smem
        for m in (16, 256)
        for op in _gemms(mo, m, view)
    )
    # the long batches' CTA pairs by die: the pair rules forced (gate/up pairs and
    # the token-major pair down; unfused also the weight-major pair down)
    m = 4096
    x_deq, q, sf, gs, ids, wts = _inputs(g, m, hidden, num_experts, top_k)
    ref = _reference(x_deq, ids, wts, w1, w2, act, inter, False)
    cases = [("pairs", True, True, False)]
    if not fused:
        cases.append(("wm2", False, False, True))
    for name, gu2, dp, wm2 in cases:
        monkeypatch.setattr(rubin, "two_cta_gate_up", lambda *a, v=gu2, **k: v)
        monkeypatch.setattr(rubin, "down_pairs", lambda *a, v=dp, **k: v)
        monkeypatch.setattr(sched, "down_pairs", lambda *a, v=dp, **k: v)
        monkeypatch.setattr(fm, "two_cta_down", lambda *a, v=wm2, **k: v)
        # the workspace sizes follow the (forced) schedule: not the cached ones
        monkeypatch.setattr(fm, "_SIZES", {})
        mo = fm.CuteMoE(
            num_experts, top_k, hidden, inter, max_tokens=4096, use_fused_finalize=fused
        )
        out = mo(q, sf, gs, view, topk_ids=ids, topk_weights=wts)
        assert _rel_rmse(out, ref) < (0.0065 if fused else 0.005), name
        if not fused:
            base = mo(q, sf, gs, plain, topk_ids=ids, topk_weights=wts)
            assert torch.equal(out, base), name
        # this plan's down GEMM: by die as CTA pairs, token-major ("pairs") or
        # weight-major ("wm2")
        down = _gemms(mo, m, view)[-1]
        assert down.die and down.two_cta and down.token_major == dp, name
        if dp:
            # two N tiles per pair tile (wide_down_pairs): by die at H % 1024
            # unfused, H % 2048 fused (one here); the ordinary weights at
            # H % 1024 (the same bits, unfused, above)
            assert down.wide == (not fused), name
            plain_down = _gemms(mo, m, plain)[-1]
            assert plain_down.token_major and plain_down.two_cta and plain_down.wide
            assert not plain_down.die
    # through the layer (the runner passes the split copies: the CuteMoE call
    # sees both projections' copies on their dies' memory, which the output
    # alone does not show, the ordinary weights giving the same bits)
    layouts = []
    weights_of = fm.CuteMoE._weights

    def spy(self, weights):
        r = weights_of(self, weights)
        layouts.append(r[2])
        return r

    monkeypatch.setattr(fm.CuteMoE, "_weights", spy)
    pack = MoEWeightPack()
    pack.prepare_for("firefly_nvfp4", view)
    layer = _layer(num_experts, top_k, inter, act, 256, fused=fused)
    x_deq, q, sf, gs, ids, wts = _inputs(g, 256, hidden, num_experts, top_k)
    out = layer(_act_pack(q, sf, gs, ids, wts), pack)
    ref = _reference(x_deq, ids, wts, w1, w2, act, inter, False)
    assert _rel_rmse(out, ref) < (0.0065 if fused else 0.005)
    assert layouts and layouts[-1] == fm.WeightLayout(True, True, False, False)


def _bf16_experts(g, num_experts, top_k, hidden, inter, gated=True):
    rows = 2 * inter if gated else inter
    w1 = (
        torch.randn((num_experts, rows, hidden), generator=g, device="cuda") * 0.02
    ).bfloat16()
    w2 = (
        torch.randn((num_experts, hidden, inter), generator=g, device="cuda") * 0.02
    ).bfloat16()
    return w1, w2


@pytest.mark.skipif(
    _sm107() or not _locality_domains(),
    reason="needs an SM100 / SM103 GPU with two locality domains",
)
@pytest.mark.parametrize("fused", [False, True], ids=["unfused", "fused"])
def test_firefly_die_rules_sm100(fused, monkeypatch):
    """SM100 / SM103 with two locality domains (``schedule_die.DieRules``):
    over split copies (``localize="copy"``) the direct path and the short
    batches read the ordinary weights and the long batches run both GEMMs by
    die (unfused the down GEMM as w256 pairs, ``Rules.down_w256``; with the
    CTA-pair rules forced the gate/up pairs and the token-major pair down,
    unfused also the weight-major pair down and the w256 down); a
    non-gated gate/up over the split layout runs by die below
    ``DIE_GU_NONGATED_RPE`` routes per expert and off-die from there. The
    outputs are the ordinary weights' bits (unfused) and match the
    reference."""
    from flashinfer.experimental.firefly import (
        moe as fm,
        schedule as sched,
        schedule_die as sdie,
    )

    _require_probe()
    tol = 0.0065 if fused else 0.005
    # the die schedule and the split layout at these small experts
    monkeypatch.setattr(sdie, "DIE_LARGE_EXPERT", 0)

    def check(moe, view, plain, m, w1, w2, act, inter, num_experts, top_k, hidden):
        x_deq, q, sf, gs, ids, wts = _inputs(g, m, hidden, num_experts, top_k)
        out = moe(q, sf, gs, view, topk_ids=ids, topk_weights=wts)
        mid_pt = not moe.plan(m, torch.float32, moe._weights(view)[2]).mid_unit
        ref = _reference(x_deq, ids, wts, w1, w2, act, inter, mid_pt)
        assert _rel_rmse(out, ref) < tol, f"M={m}"
        if not fused:
            base = moe(q, sf, gs, plain, topk_ids=ids, topk_weights=wts)
            assert torch.equal(out, base), f"M={m}"
        return _gemms(moe, m, view)

    # gated: split copies
    num_experts, top_k, hidden, inter, act = 32, 8, 1024, 1024, SwiGLU()
    g = torch.Generator(device="cuda").manual_seed(0)
    w1_bf, w2_bf = _bf16_experts(g, num_experts, top_k, hidden, inter)
    kw = dict(
        num_local_experts=num_experts,
        hidden_size=hidden,
        intermediate_size=inter,
        activation=act,
    )
    view = FireflyNvfp4Config.prepare_weights(w1_bf, w2_bf, localize="copy", **kw)
    plain = FireflyNvfp4Config.prepare_weights(w1_bf, w2_bf, **kw)
    assert "w1d" in view and "w2d" in view
    w1, w2 = _dequant_experts(w1_bf), _dequant_experts(w2_bf)
    args = (w1, w2, act, inter, num_experts, top_k, hidden)
    moe = fm.CuteMoE(
        num_experts, top_k, hidden, inter, max_tokens=2048, use_fused_finalize=fused
    )
    assert isinstance(moe.die_rules, sdie.DieRules) and not moe.die_rules.sm107
    for m in (1, 16, 256):  # the direct path and short batches: ordinary weights
        ops = check(moe, view, plain, m, *args)
        assert not any(op.die or op.wsplit for op in ops), m
    # (M=1 has no grouped GEMM: its two direct GEMMs read the ordinary weights)
    direct = [
        op
        for op, _ in _plan_launches(moe, 1, view)
        if type(op).__name__ == "DirectGemm"
    ]
    assert len(direct) == 2 and not any(op.wsplit for op in direct)
    ops = check(moe, view, plain, 2048, *args)  # a long batch: by die
    assert not moe.plan(2048, torch.float32, moe._weights(view)[2]).sched.launch_pdl
    assert len(ops) == 2 and all(op.die and op.wsplit for op in ops)
    # the long batch's CTA pairs by die (pair rules forced; unfused also the w256 down)
    cases = [("pairs", True, True, False, False)]
    if not fused:
        cases += [
            ("wm2", False, False, True, False),
            ("w256", True, False, False, True),
        ]
    for name, gu2, dp, wm2, dw in cases:
        monkeypatch.setattr(sched, "two_cta_gate_up", lambda *a, v=gu2, **k: v)
        monkeypatch.setattr(sched, "down_pairs", lambda *a, v=dp, **k: v)
        monkeypatch.setattr(fm, "two_cta_down", lambda *a, v=wm2, **k: v)
        monkeypatch.setattr(sched.Rules, "down_w256", lambda self, *a, v=dw: v)
        monkeypatch.setattr(fm, "_SIZES", {})  # the workspace of the forced schedule
        mo = fm.CuteMoE(
            num_experts, top_k, hidden, inter, max_tokens=2048, use_fused_finalize=fused
        )
        gate_up, down = check(mo, view, plain, 2048, *args)
        assert gate_up.die and gate_up.two_cta == gu2, name
        assert down.die and down.two_cta and down.token_major == dp, name
        assert down.w256 == dw, name
    monkeypatch.undo()
    # non-gated (ReLU2) over the split layout: 64 routes per expert by die, 128 off-die
    monkeypatch.setattr(sdie, "DIE_LARGE_EXPERT", 0)
    num_experts, act = 128, ReLU2()
    w1_bf = (
        torch.randn((num_experts, inter, hidden), generator=g, device="cuda") * 0.02
    ).bfloat16()
    w2_bf = (
        torch.randn((num_experts, hidden, inter), generator=g, device="cuda") * 0.02
    ).bfloat16()
    kw.update(num_local_experts=num_experts, activation=act)
    view = FireflyNvfp4Config.prepare_weights(w1_bf, w2_bf, localize="split", **kw)
    plain = FireflyNvfp4Config.prepare_weights(w1_bf, w2_bf, **kw)
    assert view["w1"].dim() == 4 and view["w2"].dim() == 4
    w1, w2 = _dequant_experts(w1_bf), _dequant_experts(w2_bf)
    args = (w1, w2, act, inter, num_experts, top_k, hidden)
    moe = fm.CuteMoE(
        num_experts,
        top_k,
        hidden,
        inter,
        max_tokens=2048,
        use_fused_finalize=fused,
        activation=act,
    )
    assert sdie.DIE_GU_NONGATED_RPE == 128
    for m, gu_die in ((1024, True), (2048, False)):  # 64 / 128 routes per expert
        assert not moe.plan(m, torch.float32, moe._weights(view)[2]).sched.launch_pdl
        gate_up, down = check(moe, view, plain, m, *args)
        assert gate_up.wsplit and gate_up.die == gu_die, m
        assert down.wsplit and down.die, m


@pytest.mark.skipif(
    not torch.cuda.is_available() or not _locality_domains(),
    reason="needs a GPU with two locality domains",
)
def test_firefly_die_pair_rank_slots(monkeypatch):
    """CTA pairs by die each take a rank slot in their claims block
    (``schedule_die.pair_claim_words``): the weight-major pair down by die
    of localize="copy" at M=1536, E=64, top_k=8, H=2048, I=768 (unfused) runs
    two CTAs per SM, more than 120 pairs on SM107, and gives the bits of the
    ordinary weights."""
    from flashinfer.experimental.firefly import moe as fm, schedule_die as sdie

    _require_probe()
    # SM100 / SM103 (DieRules): by die at these 2.25 MiB experts
    monkeypatch.setattr(sdie, "DIE_LARGE_EXPERT", 0)
    num_experts, top_k, hidden, inter, act, m = 64, 8, 2048, 768, SwiGLU(), 1536
    g = torch.Generator(device="cuda").manual_seed(0)
    w1_bf, w2_bf = _bf16_experts(g, num_experts, top_k, hidden, inter)
    kw = dict(
        num_local_experts=num_experts,
        hidden_size=hidden,
        intermediate_size=inter,
        activation=act,
    )
    view = FireflyNvfp4Config.prepare_weights(w1_bf, w2_bf, localize="copy", **kw)
    plain = FireflyNvfp4Config.prepare_weights(w1_bf, w2_bf, **kw)
    moe = fm.CuteMoE(num_experts, top_k, hidden, inter, max_tokens=m)
    x_deq, q, sf, gs, ids, wts = _inputs(g, m, hidden, num_experts, top_k)
    out = moe(q, sf, gs, view, topk_ids=ids, topk_weights=wts)
    plan = moe.plan(m, torch.float32, moe._weights(view)[2])
    op, specs = [
        x for x in _plan_launches(moe, m, view) if type(x[0]).__name__ == "GroupedGemm"
    ][-1]
    pairs = specs[-1].value // 2  # the launch's grid, in CTA pairs
    assert op.die and op.two_cta and not op.token_major
    assert pairs > 120 or moe.sms <= 120
    assert 8 + pairs <= sdie.pair_claim_words(moe.sms)
    w1, w2 = _dequant_experts(w1_bf), _dequant_experts(w2_bf)
    ref = _reference(x_deq, ids, wts, w1, w2, act, inter, not plan.mid_unit)
    assert _rel_rmse(out, ref) < 0.005
    assert torch.equal(out, moe(q, sf, gs, plain, topk_ids=ids, topk_weights=wts))


@pytest.mark.skipif(
    not torch.cuda.is_available() or not _locality_domains(),
    reason="needs a GPU with two locality domains",
)
@pytest.mark.parametrize("w256", [False, True], ids=["token-major", "w256"])
def test_firefly_split_down_after_gate_up_pairs(w256, monkeypatch):
    """The split layout as the only copy (``localize=True``) where a long
    batch's gate/up runs as CTA pairs by die (unfused, M=1536, E=64, top_k=8,
    H=8192, I=512: 6 MiB experts), with the bits of the ordinary weights.
    Token-major pairs (sm_107a; SM100 / SM103 where ``DieRules.gate_up_w256``
    is false), their rows padded to 256: the down runs 1-CTA off-die over the
    split layout and skips the pairs' empty row blocks in its static order (no
    claims). Weight-major pairs (SM100 / SM103), over the pair table: the rows
    padded to 128, the down by die."""
    from flashinfer.experimental.firefly import moe as fm, schedule_die as sdie

    _require_probe()
    if w256 and _sm107():
        pytest.skip("sm_107a keeps token-major pairs at I = 512")
    if not w256:
        monkeypatch.setattr(sdie.DieRules, "gate_up_w256", lambda self, *a: False)
        monkeypatch.setattr(fm, "_SIZES", {})  # (cached per configuration)
    num_experts, top_k, hidden, inter, act, m = 64, 8, 8192, 512, SwiGLU(), 1536
    g = torch.Generator(device="cuda").manual_seed(0)
    w1_bf, w2_bf = _bf16_experts(g, num_experts, top_k, hidden, inter)
    kw = dict(
        num_local_experts=num_experts,
        hidden_size=hidden,
        intermediate_size=inter,
        activation=act,
    )
    view = FireflyNvfp4Config.prepare_weights(w1_bf, w2_bf, localize=True, **kw)
    assert view["w1"].dim() == 4 and view["w2"].dim() == 4
    plain = FireflyNvfp4Config.prepare_weights(w1_bf, w2_bf, **kw)
    moe = fm.CuteMoE(num_experts, top_k, hidden, inter, max_tokens=m)
    x_deq, q, sf, gs, ids, wts = _inputs(g, m, hidden, num_experts, top_k)
    out = moe(q, sf, gs, view, topk_ids=ids, topk_weights=wts)
    gate_up, down = _gemms(moe, m, view)
    assert gate_up.two_cta and gate_up.die and gate_up.w256 == w256
    if w256:
        assert gate_up.pair_table and not down.two_cta and down.die
        assert not down.skip_empty
    else:
        assert gate_up.token_major
        assert not down.two_cta and not down.die and down.wsplit
        assert down.skip_empty and not down.claim_tiles
    w1, w2 = _dequant_experts(w1_bf), _dequant_experts(w2_bf)
    ref = _reference(x_deq, ids, wts, w1, w2, act, inter, False)
    assert _rel_rmse(out, ref) < 0.005
    assert torch.equal(out, moe(q, sf, gs, plain, topk_ids=ids, topk_weights=wts))


@pytest.mark.skipif(_sm107(), reason="SM100 / SM103 down pairing rules")
@pytest.mark.parametrize(
    "hidden,num_experts,m,table",
    [
        pytest.param(2048, 64, 1536, True, id="1cta-gate-up"),
        pytest.param(5120, 32, 1024, False, id="w256-gate-up"),
    ],
)
@pytest.mark.parametrize("per_token", [True, False], ids=["per-token", "per-tensor"])
def test_firefly_down_weight_major_pairs(
    hidden, num_experts, m, table, per_token, monkeypatch
):
    """The long batches' unfused down GEMM as weight-major variable-N CTA pairs
    (``Rules.down_w256``, ``GroupedGemm(w256=True)``; top_k=8, I=1024): over the
    pair table after a 1-CTA gate/up (rows padded to 128, 192 routes per expert),
    over the 256-row pairs as they are after the w256 gate/up pairs (H=5120, 256
    routes per expert). The reference's values, and the bits of the down GEMM the
    rules give without it."""
    from flashinfer.experimental.firefly import moe as fm, schedule as sched

    top_k, inter, act = 8, 1024, SwiGLU()
    g = torch.Generator(device="cuda").manual_seed(0)
    w1_bf, w2_bf = _bf16_experts(g, num_experts, top_k, hidden, inter)
    view = FireflyNvfp4Config.prepare_weights(
        w1_bf,
        w2_bf,
        num_local_experts=num_experts,
        hidden_size=hidden,
        intermediate_size=inter,
        activation=act,
    )
    x_deq, q, sf, gs, ids, wts = _inputs(
        g, m, hidden, num_experts, top_k, per_token=per_token
    )
    outs = {}
    for w256 in (True, False):
        if not w256:
            monkeypatch.setattr(sched.Rules, "down_w256", lambda self, *a: False)
        monkeypatch.setattr(fm, "_SIZES", {})  # (cached per configuration)
        moe = fm.CuteMoE(
            num_experts, top_k, hidden, inter, max_tokens=m, per_token_scale=per_token
        )
        outs[w256] = moe(q, sf, gs, view, topk_ids=ids, topk_weights=wts)
        down = _gemms(moe, m, view)[1]
        assert down.w256 == w256
        if w256:
            assert down.x_rows and down.pair_table == table
    w1, w2 = _dequant_experts(w1_bf), _dequant_experts(w2_bf)
    ref = _reference(x_deq, ids, wts, w1, w2, act, inter, False)
    assert _rel_rmse(outs[True], ref) < 0.005
    assert torch.equal(outs[True], outs[False])


@pytest.mark.skipif(_sm107(), reason="SM100 / SM103 down pairing rules")
@pytest.mark.parametrize("act", [SwiGLU(), ReLU2()], ids=["swiglu", "relu2"])
def test_firefly_down_weight_major_pair_tails(act, monkeypatch):
    """The w256 down GEMM over uneven experts (top_k=8, H=2048, I=1024, groups
    of eight experts with 0, 1, 127, 0, 128, 129, 255, 256, 257, 382 or 383
    and 1 rows: empty experts before full ones, single-block experts followed
    by other experts, one row at the end), with the pair rules forced at two
    batch sizes of one object: at M=1537 the gate/up as CTA pairs (w256 when
    gated, token-major for ReLU2) and the down over their 256-row padding; at
    M=1536 a 1-CTA gate/up and the down over the pair table (rows padded to
    128). Alternating on one object (the workspace shared) gives the bits of
    the plans without the w256 down, and the reference. The rule itself keeps
    the w256 down off with the fused finalize and where 256 does not divide
    I."""
    from flashinfer.experimental.firefly import moe as fm, schedule as sched

    top_k, hidden, inter = 8, 2048, 1024
    head = (0, 1, 127, 0, 128, 129, 255, 256, 257)
    counts = {1537: head + (383, 1), 1536: head + (382, 1)}
    num_experts = len(head + (0, 0)) * top_k
    pair_m = 1537
    rules = sched.Rules()
    assert rules.down_w256(pair_m, top_k, inter, num_experts, False)
    assert not rules.down_w256(pair_m, top_k, inter, num_experts, True)
    assert not rules.down_w256(pair_m, top_k, inter + 128, num_experts, False)

    g = torch.Generator(device="cuda").manual_seed(0)
    w1_bf, w2_bf = _bf16_experts(g, num_experts, top_k, hidden, inter, act.is_gated)
    view = FireflyNvfp4Config.prepare_weights(
        w1_bf,
        w2_bf,
        num_local_experts=num_experts,
        hidden_size=hidden,
        intermediate_size=inter,
        activation=act,
    )
    w1, w2 = _dequant_experts(w1_bf), _dequant_experts(w2_bf)
    groups = torch.arange(num_experts, device="cuda", dtype=torch.int32).view(-1, top_k)
    inputs = {}
    for m, c in counts.items():
        x_deq, q, sf, gs, ids, wts = _inputs(g, m, hidden, num_experts, top_k)
        ids.copy_(groups.repeat_interleave(torch.tensor(c, device="cuda"), dim=0))
        inputs[m] = (x_deq, q, sf, gs, ids, wts)

    def build(down):
        pairs = lambda m: m == pair_m  # noqa: E731
        monkeypatch.setattr(
            sched.Rules, "two_cta_gate_up", lambda self, m, *a: pairs(m)
        )
        monkeypatch.setattr(
            sched.Rules,
            "w256",
            lambda self, m, *a, gated, **k: (gated and pairs(m), down),
        )
        monkeypatch.setattr(fm, "_SIZES", {})  # (the rows' padding changed)
        return fm.CuteMoE(
            num_experts, top_k, hidden, inter, max_tokens=pair_m, activation=act
        )

    base = build(False)
    want = {}
    for m, (x_deq, q, sf, gs, ids, wts) in inputs.items():
        want[m] = base(q, sf, gs, view, topk_ids=ids, topk_weights=wts)
        ref = _reference(x_deq, ids, wts, w1, w2, act, inter, False)
        assert _rel_rmse(want[m], ref) < 0.005, f"M={m}"
    moe = build(True)
    for m in (pair_m, 1536, pair_m, 1536):
        _, q, sf, gs, ids, wts = inputs[m]
        out = moe(q, sf, gs, view, topk_ids=ids, topk_weights=wts)
        assert torch.equal(out, want[m]), f"M={m}"
        gate_up, down = _gemms(moe, m, view)
        assert gate_up.two_cta == (m == pair_m), f"M={m}"
        assert gate_up.w256 == (act.is_gated and m == pair_m), f"M={m}"
        assert down.w256 and down.x_rows and down.pair_table == (m != pair_m)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not _locality_domains(),
    reason="needs a GPU with two locality domains",
)
def test_firefly_layouts_alternate_on_one_object():
    """One ``CuteMoE`` (as ``shared_moe`` gives the layers of a shape) called
    in turn with the ordinary weights, the split layout on the dies' memory,
    split copies next to the ordinary weights and split weights cloned off the
    dies' memory (unfused, M=1824, E=64, top_k=8, H=4096, I=1024: 6 MiB
    experts, about 228 routes per expert), and with every route invalid: each
    call gives the bits of a fresh object over the ordinary weights (zeros for
    the invalid routes). The layouts' plans differ: on SM100 / SM103 the
    ordinary weights' gate/up pairs run weight-major (w256) while by die the
    nearly full pairs stay token-major (``DieRules.gate_up_w256``), and the
    down GEMM runs as w256 pairs over both (by die over the split layout);
    the shared workspace serves both."""
    from flashinfer.experimental.firefly import moe as fm

    _require_probe()
    num_experts, top_k, hidden, inter, act, m = 64, 8, 4096, 1024, SwiGLU(), 1824
    g = torch.Generator(device="cuda").manual_seed(0)
    w1_bf, w2_bf = _bf16_experts(g, num_experts, top_k, hidden, inter)
    kw = dict(
        num_local_experts=num_experts,
        hidden_size=hidden,
        intermediate_size=inter,
        activation=act,
    )
    plain = FireflyNvfp4Config.prepare_weights(w1_bf, w2_bf, **kw)
    split = FireflyNvfp4Config.prepare_weights(w1_bf, w2_bf, localize=True, **kw)
    copy = FireflyNvfp4Config.prepare_weights(w1_bf, w2_bf, localize="copy", **kw)
    cloned = {k: v.clone() if torch.is_tensor(v) else v for k, v in split.items()}
    x_deq, q, sf, gs, ids, wts = _inputs(g, m, hidden, num_experts, top_k)
    invalid = torch.full_like(ids, num_experts)
    want = fm.CuteMoE(num_experts, top_k, hidden, inter, max_tokens=m)(
        q, sf, gs, plain, topk_ids=ids, topk_weights=wts
    )
    w1, w2 = _dequant_experts(w1_bf), _dequant_experts(w2_bf)
    ref = _reference(x_deq, ids, wts, w1, w2, act, inter, False)
    assert _rel_rmse(want, ref) < 0.005
    moe = fm.CuteMoE(num_experts, top_k, hidden, inter, max_tokens=m)
    for weights, route in (
        (plain, ids),
        (split, ids),
        (copy, ids),
        (cloned, ids),
        (split, invalid),
        (plain, invalid),
        (split, ids),
        (plain, ids),
    ):
        out = moe(q, sf, gs, weights, topk_ids=route, topk_weights=wts)
        if route is invalid:
            assert not out.any()
        else:
            assert torch.equal(out, want)
    if not _sm107():
        gate_up, down = _gemms(moe, m, plain)
        assert gate_up.w256 and not gate_up.die and down.w256 and not down.die
        gate_up, down = _gemms(moe, m, split)
        assert gate_up.two_cta and gate_up.token_major and gate_up.die
        assert down.w256 and down.die


@pytest.mark.skipif(_sm107(), reason="SM100 / SM103 gate/up pairing rules")
@pytest.mark.parametrize("hidden", [8192, 8448])
def test_firefly_gate_up_weight_major_pairs_wide_hidden(hidden, monkeypatch):
    """The long batches' gate/up pairs chosen by the rules themselves (E=64,
    top_k=8, M=1536: 192 routes per expert) at the widest test hidden size and
    past it (H = 8192, 8448: 32 and 33 column groups of BlockScales, the latter
    not a multiple of its warps): weight-major, with the reference's values and
    the bits of the token-major pairs (``Rules.gate_up_w256`` off)."""
    from flashinfer.experimental.firefly import moe as fm, schedule as sched

    num_experts, top_k, inter, act, m = 64, 8, 768, SwiGLU(), 1536
    g = torch.Generator(device="cuda").manual_seed(0)
    w1_bf, w2_bf = _bf16_experts(g, num_experts, top_k, hidden, inter)
    view = FireflyNvfp4Config.prepare_weights(
        w1_bf,
        w2_bf,
        num_local_experts=num_experts,
        hidden_size=hidden,
        intermediate_size=inter,
        activation=act,
    )
    x_deq, q, sf, gs, ids, wts = _inputs(g, m, hidden, num_experts, top_k)
    outs = {}
    for w256 in (True, False):
        monkeypatch.setattr(sched.Rules, "gate_up_w256", lambda self, v=w256: v)
        monkeypatch.setattr(fm, "_SIZES", {})  # (cached per configuration)
        moe = fm.CuteMoE(num_experts, top_k, hidden, inter, max_tokens=m)
        outs[w256] = moe(q, sf, gs, view, topk_ids=ids, topk_weights=wts)
        gate_up = _gemms(moe, m, view)[0]
        assert gate_up.two_cta and gate_up.w256 == w256
    w1, w2 = _dequant_experts(w1_bf), _dequant_experts(w2_bf)
    ref = _reference(x_deq, ids, wts, w1, w2, act, inter, False)
    assert _rel_rmse(outs[True], ref) < 0.005
    assert torch.equal(outs[True], outs[False])


@pytest.mark.skipif(
    _sm107() or not torch.cuda.is_available() or not _locality_domains(),
    reason="needs an SM100 / SM103 GPU with two locality domains (to make split weights)",
)
def test_firefly_split_weights_without_die_rules_long_pairs(monkeypatch):
    """Split-layout weights copied out of their dies' memory (the layout kept,
    the placement lost) without die rules, in a long batch whose gate/up runs as
    CTA pairs: the weight-major pairs over the split layout (``wsplit``, not by
    die) give the bits of the ordinary weights."""
    from flashinfer.experimental.firefly import moe as fm, schedule_die as sdie

    _require_probe()
    num_experts, top_k, hidden, inter, act, m = 64, 8, 4096, 768, SwiGLU(), 1536
    g = torch.Generator(device="cuda").manual_seed(0)
    w1_bf, w2_bf = _bf16_experts(g, num_experts, top_k, hidden, inter)
    kw = dict(
        num_local_experts=num_experts,
        hidden_size=hidden,
        intermediate_size=inter,
        activation=act,
    )
    plain = FireflyNvfp4Config.prepare_weights(w1_bf, w2_bf, **kw)
    monkeypatch.setattr(sdie, "DIE_LARGE_EXPERT", 0)  # the split layout here
    view = FireflyNvfp4Config.prepare_weights(w1_bf, w2_bf, localize="split", **kw)
    copied = {k: v.clone() if torch.is_tensor(v) else v for k, v in view.items()}
    moe = fm.CuteMoE(num_experts, top_k, hidden, inter, max_tokens=m)
    moe.die_rules = None  # as where the driver reports no two locality domains
    local = moe._weights(copied)[2]
    assert local == (False, False, True, True)
    _, q, sf, gs, ids, wts = _inputs(g, m, hidden, num_experts, top_k)
    out = moe(q, sf, gs, copied, topk_ids=ids, topk_weights=wts)
    gate_up = _gemms(moe, m, copied)[0]
    assert gate_up.w256 and gate_up.wsplit and not gate_up.die
    assert torch.equal(out, moe(q, sf, gs, plain, topk_ids=ids, topk_weights=wts))


def test_firefly_check_weights_scale_views():
    """``weights.check_weights``: the weight's layout decides. An ordinary
    weight's block scales may be any view of the right size (here 4-D); a split
    weight ``[2, E, N / 2, K / 2]`` needs split scales."""
    from flashinfer.experimental.firefly import weights as fw

    num_experts, hidden, inter, act = 4, 512, 256, SwiGLU()
    g = torch.Generator(device="cuda").manual_seed(0)
    w1_bf, w2_bf = _bf16_experts(g, num_experts, 1, hidden, inter)
    view = FireflyNvfp4Config.prepare_weights(
        w1_bf,
        w2_bf,
        num_local_experts=num_experts,
        hidden_size=hidden,
        intermediate_size=inter,
        activation=act,
    )
    w = fw.view_weights(view)
    fw.check_weights(
        w._replace(w1_sf=w.w1_sf.unsqueeze(0), w2_sf=w.w2_sf.unsqueeze(0)),
        num_experts,
        hidden,
        inter,
    )
    n1 = 2 * inter
    split_w1 = (
        w.w1.view(num_experts, 2, n1 // 2, hidden // 2).transpose(0, 1).contiguous()
    )
    with pytest.raises(ValueError, match="split shapes"):
        fw.check_weights(w._replace(w1=split_w1), num_experts, hidden, inter)


def test_firefly_prepare_view_releases_dropped_weights_first(monkeypatch):
    """Weight preparation releases the memory of localized weights dropped on
    its device before it quantizes the new ones (a reload under memory
    pressure)."""
    from flashinfer.experimental.firefly import locality, weights as fw

    order = []

    class _Stop(Exception):
        pass

    def quantize(*args, **kwargs):
        order.append("quantize")
        raise _Stop

    monkeypatch.setattr(
        locality, "release_deferred", lambda device=None: order.append(device)
    )
    monkeypatch.setattr(fw, "prepare_weights", quantize)
    e, h, i, dev = 2, 256, 128, torch.device("cuda", 0)
    with pytest.raises(_Stop):
        fw.prepare_view(
            torch.zeros(e, 2 * i, h, dtype=torch.bfloat16),
            torch.zeros(e, h, i, dtype=torch.bfloat16),
            num_local_experts=e,
            hidden_size=h,
            intermediate_size=i,
            activation=SwiGLU(),
            device=dev,
        )
    assert order == [dev, "quantize"]


@pytest.mark.skipif(
    not _sm107() or not _locality_domains(),
    reason="needs SM107 with two locality domains (its die schedule)",
)
def test_firefly_die_claims_uneven_dies(monkeypatch):
    """Tile claiming per die where the dies' CTA counts differ: the larger
    die's ranks past half its list have no static second tile, so they never
    claim (an SM table forced to 12 / the rest of the SMs; 512 gate/up tiles,
    claiming forced by a smaller ``CLAIM_BYTES``). The launch still leaves its
    counters at zero (the last of the CTAs that count resets them), so a second
    call gives the same bits, those of the ordinary weights."""
    from flashinfer.experimental.firefly import (
        locality,
        moe as fm,
        schedule as sched,
        schedule_die as sdie,
    )

    _require_probe()
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    n0 = 12
    mask = [0] * (locality.SM_IDS // 32)
    for sm in range(n0, locality.SM_IDS):
        mask[sm // 32] |= 1 << (sm % 32)
    table = locality.SmTable(tuple(mask), (n0, sms - n0))
    monkeypatch.setattr(locality, "sm_table", lambda device=None: table)
    monkeypatch.setattr(sdie, "DIE_LARGE_EXPERT", 0)  # the split layout
    monkeypatch.setattr(sched, "CLAIM_BYTES", 65536)  # claiming from sms tiles
    num_experts, top_k, hidden, inter, act, m = 32, 8, 1024, 1024, SwiGLU(), 4
    g = torch.Generator(device="cuda").manual_seed(0)
    w1_bf, w2_bf = _bf16_experts(g, num_experts, top_k, hidden, inter)
    kw = dict(
        num_local_experts=num_experts,
        hidden_size=hidden,
        intermediate_size=inter,
        activation=act,
    )
    view = FireflyNvfp4Config.prepare_weights(w1_bf, w2_bf, localize="split", **kw)
    assert view["w1"].dim() == 4
    plain = FireflyNvfp4Config.prepare_weights(w1_bf, w2_bf, **kw)
    moe = fm.CuteMoE(num_experts, top_k, hidden, inter, max_tokens=m)
    x_deq, q, sf, gs, _, wts = _inputs(g, m, hidden, num_experts, top_k)
    # every expert once: 32 row blocks of 2 I / 128 = 16 N tiles
    ids = torch.arange(m * top_k, dtype=torch.int32, device="cuda").view(m, top_k)
    out = moe(q, sf, gs, view, topk_ids=ids, topk_weights=wts)
    torch.cuda.synchronize()
    assert not moe.ws.bufs["claims"].any()
    gate_up, specs = next(
        x for x in _plan_launches(moe, m, view) if type(x[0]).__name__ == "GroupedGemm"
    )
    grid, tiles = specs[-1].value, num_experts * (2 * inter // 128)
    g0 = gate_up._die_g0(grid)
    assert gate_up.die and not gate_up.token_major and not gate_up.two_cta
    assert tiles > 2 * grid and 0 < gate_up.claim_tiles <= tiles  # claiming
    assert 2 * max(g0, grid - g0) > tiles // 2  # CTAs without a second tile
    assert torch.equal(moe(q, sf, gs, view, topk_ids=ids, topk_weights=wts), out)
    assert torch.equal(out, moe(q, sf, gs, plain, topk_ids=ids, topk_weights=wts))
    w1, w2 = _dequant_experts(w1_bf), _dequant_experts(w2_bf)
    ref = _reference(x_deq, ids, wts, w1, w2, act, inter, False)
    assert _rel_rmse(out, ref) < 0.005


def test_firefly_failed_launch_zeroes_counters():
    """A call whose gate/up launch raises after the routing kernels were
    queued (a long batch with atomic offsets: SelectExperts adds up the
    experts' totals, which the gate/up zeroes) leaves the workspace's counters
    at zero, so the next call on the object gives the bits of its first call
    and of a fresh object."""
    from flashinfer.experimental.firefly import moe as fm, schedule as sched

    num_experts, top_k, hidden, inter, act, m = 32, 8, 1024, 1024, SwiGLU(), 2048
    assert sched.atomic_offsets(m, True)
    g = torch.Generator(device="cuda").manual_seed(0)
    w1_bf, w2_bf = _bf16_experts(g, num_experts, top_k, hidden, inter)
    view = FireflyNvfp4Config.prepare_weights(
        w1_bf,
        w2_bf,
        num_local_experts=num_experts,
        hidden_size=hidden,
        intermediate_size=inter,
        activation=act,
    )
    moe = fm.CuteMoE(num_experts, top_k, hidden, inter, max_tokens=m)
    x_deq, q, sf, gs, ids, wts = _inputs(g, m, hidden, num_experts, top_k)
    out = moe(q, sf, gs, view, topk_ids=ids, topk_weights=wts)
    launches = _plan_launches(moe, m, view)
    names = [type(op).__name__ for op, _ in launches]
    i = names.index("GroupedGemm")
    assert "ScanCounts" not in names[:i] and launches[i][0].token_major
    plan = moe.plan(m, torch.float32, moe._weights(view)[2])
    compiled, specs = plan.launches[i]

    def fail(*args):
        raise RuntimeError("injected launch failure")

    plan.launches[i] = (fail, specs)
    try:
        with pytest.raises(RuntimeError, match="injected"):
            moe(q, sf, gs, view, topk_ids=ids, topk_weights=wts)
    finally:
        plan.launches[i] = (compiled, specs)
    torch.cuda.synchronize()
    for name in fm._Workspace.COUNTERS:
        assert name not in moe.ws.bufs or not moe.ws.bufs[name].any(), name
    assert torch.equal(moe(q, sf, gs, view, topk_ids=ids, topk_weights=wts), out)
    fresh = fm.CuteMoE(num_experts, top_k, hidden, inter, max_tokens=m)
    assert torch.equal(fresh(q, sf, gs, view, topk_ids=ids, topk_weights=wts), out)


def test_firefly_scan_and_atomic_batches_share_workspace():
    """Long batches above ``ATOMIC_OFFSETS_M`` place their chunks through
    ``ScanCounts`` (8 warps per CTA), those up to it through SelectExperts'
    atomic totals; alternating on one ``CuteMoE`` (one workspace) they give the
    reference and the bits of a fresh object."""
    from flashinfer.experimental.firefly import moe as fm, schedule as sched

    num_experts, top_k, hidden, inter, act = 32, 8, 1024, 1024, SwiGLU()
    big, small = 2 * sched.ATOMIC_OFFSETS_M, sched.ATOMIC_OFFSETS_M // 2
    assert not sched.atomic_offsets(big, True) and sched.atomic_offsets(small, True)
    g = torch.Generator(device="cuda").manual_seed(0)
    w1_bf, w2_bf = _bf16_experts(g, num_experts, top_k, hidden, inter)
    view = FireflyNvfp4Config.prepare_weights(
        w1_bf,
        w2_bf,
        num_local_experts=num_experts,
        hidden_size=hidden,
        intermediate_size=inter,
        activation=act,
    )
    w1, w2 = _dequant_experts(w1_bf), _dequant_experts(w2_bf)
    moe = fm.CuteMoE(num_experts, top_k, hidden, inter, max_tokens=big)
    inputs = {m: _inputs(g, m, hidden, num_experts, top_k) for m in (big, small)}
    first = {}
    for m in (big, small, big, small):
        x_deq, q, sf, gs, ids, wts = inputs[m]
        out = moe(q, sf, gs, view, topk_ids=ids, topk_weights=wts)
        if m in first:
            assert torch.equal(out, first[m]), f"M={m}"
            continue
        first[m] = out
        ref = _reference(x_deq, ids, wts, w1, w2, act, inter, False)
        assert _rel_rmse(out, ref) < 0.005, f"M={m}"
        fresh = fm.CuteMoE(num_experts, top_k, hidden, inter, max_tokens=big)
        assert torch.equal(
            out, fresh(q, sf, gs, view, topk_ids=ids, topk_weights=wts)
        ), f"M={m}"
    names = [type(op).__name__ for op, _ in _plan_launches(moe, big, view)]
    assert "ScanCounts" in names
    assert "ScanCounts" not in [
        type(op).__name__ for op, _ in _plan_launches(moe, small, view)
    ]
