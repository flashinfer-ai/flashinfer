"""FP4 MoE on SM8x on the packed weights of prepare_sm80_nvfp4_weights and
prepare_sm80_mxfp4_weights: the flat APIs (cutlass, TRT-LLM routed and from logits,
CuTe-DSL) and the unified MoELayer against a dequantized reference and each other."""

from dataclasses import replace
from functools import partial

import pytest
import torch
import torch.nn.functional as F

import flashinfer
from flashinfer import SfLayout
from flashinfer import fused_moe as fm
from flashinfer.fused_moe import api
from flashinfer.fused_moe.w4a16_moe_sm80 import _sm80_moe
from flashinfer.fused_moe.prepare import (
    _SM80_WIDE_SCALE_PAD,
    W4A16_SM80_TACTICS,
    _mxfp4_scales_fit,
    _mxfp4_scales_to_u5,
    _sm80_pack_weights,
    _sm80_wide_scales,
    _w4a16_sm80_geometry,
)
from flashinfer.quantization.fp4_quantization import mxfp4_quantize
from flashinfer.quantization.nvfp4_quantization_utils import (
    NVFP44Over6Config,
    nvfp4_4over6_cache_key,
    nvfp4_per_token_scale_inv,
)
from flashinfer.utils import get_compute_capability
from tests.moe.utils import compute_reference_activation, powlu_ref
from tests.quantization.test_helpers.utils_fp4 import cast_from_fp4

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or get_compute_capability(torch.device("cuda"))[0] != 8,
    reason="SM80 NVFP4 MoE runs on SM8x",
)

E, H, I, K = 8, 512, 256, 2
RECIPES = [None, NVFP44Over6Config()]
TOKENS = [1, 37, 300]


def _dq_mx(codes, sf):
    """MXFP4 codes under linear E8M0 scales, dequantized."""
    return cast_from_fp4(codes) * torch.exp2(sf.float() - 127).repeat_interleave(32, -1)


def _fp4(codes, sf, scale):
    """NVFP4 codes under linear E4M3 scales (uint8) and a scale, dequantized."""
    sf8 = sf.view(torch.float8_e4m3fn).float().repeat_interleave(16, -1)
    return cast_from_fp4(codes) * sf8 * scale


def _quant(x, gs, nvfp4_4over6_config=None):
    """NVFP4 codes, linear E4M3 scales (uint8) and the dequantized x, under gs [1]."""
    codes, sf = flashinfer.fp4_quantize(
        x, gs, 16, is_sf_swizzled_layout=False, nvfp4_4over6=nvfp4_4over6_config
    )
    codes, sf = codes.view(torch.uint8), sf.view(torch.uint8).reshape(len(x), -1)
    return codes, sf, _fp4(codes, sf, 1) / gs


def _base(nvfp4_4over6_config=None):
    """The per-token base inverse scale (FP32 [1]) of the recipe."""
    return torch.tensor([nvfp4_per_token_scale_inv(nvfp4_4over6_config)], device="cuda")


def _quant_pt(x, nvfp4_4over6_config=None):
    """Per token (the CUDA quantizer): codes, scales, token scales, dequantized x."""
    codes, sf, s = flashinfer.nvfp4_quantize(
        x, _base(nvfp4_4over6_config), SfLayout.layout_linear, backend="cuda",
        per_token_activation=True, nvfp4_4over6=nvfp4_4over6_config,
    )  # fmt: skip
    codes, sf = codes.view(torch.uint8), sf.view(torch.uint8).reshape(len(x), -1)
    return codes, sf, s, _fp4(codes, sf, s[:, None])


def _prep_mx(w1, s1, w2, s2, act):
    """The packed weights of MXFP4 weights, as r1, w1_g, r2 and w2_g."""
    rec = fm.prepare_sm80_mxfp4_weights(
        w1, s1, w2, s2, activation_type=act, num_local_experts=len(w1),
        hidden_size=H, intermediate_size=I,
    )  # fmt: skip
    return dict(zip(("r1", "w1_g", "r2", "w2_g"), rec.values(), strict=True))


def _model(gated, mx=False, experts=E):
    """Random weights as NVFP4 (one global scale per expert) or MXFP4 (E8M0 scales),
    their dequantization and packed weights."""
    torch.manual_seed(0)
    act = fm.ActivationType.Swiglu if gated else fm.ActivationType.Relu2
    m, u8 = {"act": act, "gated": gated}, {"dtype": torch.uint8, "device": "cuda"}
    for n, rows, cols in (("w1", I * (1 + gated), H), ("w2", H, I)):
        if mx:
            w = torch.randint(256, (experts, rows, cols // 2), **u8)
            sf = torch.randint(118, 124, (experts, rows, cols // 32), **u8)
            m[n], m[n + "_sf"], m[n + "_deq"] = w, sf, _dq_mx(w, sf)
        else:
            w = torch.randn(experts, rows, cols, device="cuda") / 10
            gs = 448 * 6 / w.abs().amax((1, 2))
            q = [_quant(w[e].bfloat16(), gs[e : e + 1]) for e in range(experts)]
            parts = (torch.stack(v) for v in zip(*q, strict=True))
            m[n], m[n + "_sf"], m[n + "_deq"] = parts
            m[n + "_g"] = 1 / gs  # the dequantizing global scale
    if mx:
        m.update(_prep_mx(m["w1"], m["w1_sf"], m["w2"], m["w2_sf"], act))
    else:
        f8 = torch.float8_e4m3fn
        rec = fm.prepare_sm80_nvfp4_weights(
            m["w1"], m["w1_sf"].view(f8), m["w1_g"], m["w2"], m["w2_sf"].view(f8),
            m["w2_g"], activation_type=act, num_local_experts=experts,
            hidden_size=H, intermediate_size=I,
        )  # fmt: skip
        m["r1"], m["r2"] = rec["w1"], rec["w2"]
    return m


def _reference(
    m, xr, ids, weights, gemm2_input, act=lambda g, u: F.silu(g) * u, gemm1_bf16=True
):
    """The top-k sum from the dequantized input xr, quantizing GEMM2's input by gemm2_input."""
    tokens, top_k = ids.shape
    y = torch.zeros(tokens * top_k, H, device=xr.device)
    flat = ids.flatten()
    for e in range(len(m["w1"])):
        sel = (flat == e).nonzero().squeeze(1)
        if sel.numel():
            h = xr[sel // top_k] @ m["w1_deq"][e].T
            if gemm1_bf16:  # the GEMM1 output in BF16
                h = h.bfloat16().float()
            a = act(h[:, I:], h[:, :I]) if m["gated"] else F.relu(h).square()
            y[sel] = gemm2_input(a.bfloat16()) @ m["w2_deq"][e].T
    return (y.view(tokens, top_k, H) * weights.float()[..., None]).sum(1)


# 3e-2 for a quantized GEMM2 input: quantizing the activation from FP32 (the kernels) or from
# BF16 (the references) flips codes at rounding boundaries about this far apart.
def _close(out, ref, tol=3e-2):
    err = (out.float() - ref).norm() / ref.norm()
    assert err < tol, f"relative error {err:.4f}"


def _eq(a, b):
    torch.testing.assert_close(a, b, atol=0, rtol=0)


def _inputs(tokens):
    x = torch.randn(tokens, H, device="cuda").bfloat16()
    w, ids = torch.topk(torch.randn(tokens, E, device="cuda").softmax(-1), K)
    return x, ids.int(), (w / w.sum(-1, keepdim=True)).float()


def _a12(x, e4m3=448):
    """W4A4 input global scales: GEMM1's from x's amax, GEMM2's fixed."""
    a2 = torch.tensor([e4m3 * 6 / 128.0], device="cuda")
    return e4m3 * 6 / x.float().abs().amax().view(1), a2


def _scales(m, sl=...):
    return [m["r1"][sl], m["w1_g"][sl], m["r2"][sl], m["w2_g"][sl]]


def _trt_all(m, x, x_scale, ids, weights, s1, s_gate, s2, **kw):
    """TRT-LLM's routed MoE: all its outputs; ``local`` experts at ``offset``, ``inter``
    the (padded) intermediate size and ``num_experts`` those of the routing."""
    b1, b2 = kw.pop("gemm1_bias", None), kw.pop("gemm2_bias", None)
    return fm.trtllm_fp4_block_scale_routed_moe(
        (ids, weights), None, x, x_scale, m["w1"], m["r1"], b1, None, None, None,
        m["w2"], m["r2"], b2, s1, s_gate, s2, kw.pop("num_experts", E), ids.shape[1],
        None, None, kw.pop("inter", I), kw.pop("offset", 0),
        kw.pop("local", m["r1"].shape[0]), None, activation_type=m["act"].value, **kw,
    )  # fmt: skip


def _trt(*args, **kw):
    return _trt_all(*args, **kw)[0]


def _cutlass(m, x, ids, weights, scales, sl=..., **kw):  # sl: EP's local experts
    return fm.cutlass_fused_moe(
        x, ids, weights, m["w1"][sl].view(torch.long), m["w2"][sl].view(torch.long),
        torch.bfloat16, scales, activation_type=m["act"], **kw,
    )[0]  # fmt: skip


def _cute(m, x, xsf, ids, weights, a1, in2, a2, **kw):
    return flashinfer.cute_dsl_fused_moe(
        x, xsf, ids, weights, m["w1"], m["r1"], a1, in2, m["w2"], m["r2"], a2, E, K,
        activation_type=m["act"].value, **kw,
    )  # fmt: skip


@pytest.mark.parametrize("gated", [True, False])
@pytest.mark.parametrize("tokens", TOKENS)
def test_w4a16(gated, tokens):
    m = _model(gated)
    x, ids, weights = _inputs(tokens)
    ref = _reference(m, x.float(), ids, weights, lambda a: a.float())
    out = _cutlass(m, x, ids, weights, _scales(m))
    _close(out, ref)
    _eq(_trt(m, x, None, ids, weights, None, m["w1_g"], m["w2_g"]), out)
    g1, g2 = m["w1_g"], m["w2_g"]
    _eq(_cute(m, x, None, ids, weights, g1, None, g2, quant_mode="w4a16"), out)


@pytest.mark.parametrize("nvfp4_4over6_config", RECIPES, ids=nvfp4_4over6_cache_key)
@pytest.mark.parametrize("gated", [True, False])
@pytest.mark.parametrize("tokens", TOKENS)
def test_w4a4(nvfp4_4over6_config, gated, tokens):
    """BF16 input quantized inside and NVFP4 codes (linear and 128x4 scales) agree. The
    4over6 config is cutlass's (TRT-LLM's and CuTe-DSL's are per token)."""
    m = _model(gated)
    x, ids, weights = _inputs(tokens)
    a1, a2 = _a12(x, nvfp4_4over6_config.e4m3_max if nvfp4_4over6_config else 448)
    codes, sf, xr = _quant(x, a1, nvfp4_4over6_config)
    ref = _reference(
        m, xr, ids, weights, lambda a: _quant(a, a2, nvfp4_4over6_config)[2]
    )
    al1, al2 = m["w1_g"] / a1, m["w2_g"] / a2
    scales = [a1, m["r1"], al1, a2, m["r2"], al2]
    out = _cutlass(m, x, ids, weights, scales, nvfp4_4over6=nvfp4_4over6_config)
    _close(out, ref)
    if nvfp4_4over6_config:  # the recipe reached the kernel
        plain = _cutlass(m, x, ids, weights, scales, nvfp4_4over6=None)
        assert not torch.equal(plain, out)
        return
    swizzled = flashinfer.fp4_quantize(x, a1, 16)[1].view(torch.uint8)
    s1 = a2 * al1 if gated else a2.repeat(E)
    on_codes = partial(_cutlass, m, codes, ids, weights, scales)
    _eq(on_codes(input_sf=sf, swizzled_input_sf=False), out)
    _eq(on_codes(input_sf=swizzled), out)
    _eq(_trt(m, x, a1, ids, weights, s1, al1, al2), out)
    _eq(_trt(m, codes, sf.view(torch.float8_e4m3fn), ids, weights, s1, al1, al2), out)
    _eq(_cute(m, codes, sf.unsqueeze(-1), ids, weights, al1, a2, al2), out)


@pytest.mark.parametrize("nvfp4_4over6_config", RECIPES, ids=nvfp4_4over6_cache_key)
@pytest.mark.parametrize("gated", [True, False])
@pytest.mark.parametrize("tokens", TOKENS)
def test_per_token(nvfp4_4over6_config, gated, tokens):
    """Per token: TRT-LLM NVFP4 codes, TRT-LLM BF16 (writing the token scales) and CuTe-DSL
    agree, GEMM2 quantizing its rows under the recipe's base inverse scale (SM100's scalars:
    gated output1_scale_scalar the gate's, else ones)."""
    m = _model(gated)
    x, ids, weights = _inputs(tokens)
    codes, sf, s, xr = _quant_pt(x, nvfp4_4over6_config)
    ref = _reference(
        m, xr, ids, weights, lambda a: _quant_pt(a, nvfp4_4over6_config)[3]
    )
    g1, g2, base, sf8 = (
        m["w1_g"],
        m["w2_g"],
        _base(nvfp4_4over6_config),
        sf.view(torch.float8_e4m3fn),
    )
    args = (ids, weights, g1 if gated else torch.ones(E, device="cuda"), g1, g2)
    kw = {"per_token_scale": s, "nvfp4_4over6": nvfp4_4over6_config}
    out = _trt(m, codes, sf8, *args, **kw)
    _close(out, ref)
    written = torch.empty_like(s)
    _eq(_trt(m, x, base, *args, **{**kw, "per_token_scale": written}), out)
    _eq(written, s)
    _eq(_cute(m, codes, sf.unsqueeze(-1), ids, weights, g1, base, g2, **kw), out)
    if nvfp4_4over6_config:  # the recipe reached the kernels
        assert not torch.equal(
            _trt(m, codes, sf8, *args, per_token_scale=s, nvfp4_4over6=None), out
        )


@pytest.mark.parametrize("gated", [True, False])
def test_tactics(gated):
    """Every SM80 W4A16 tactic."""
    m = _model(gated)
    x, ids, weights = _inputs(300)
    ref = _reference(m, x.float(), ids, weights, lambda a: a.float())
    for tactic in W4A16_SM80_TACTICS:
        out = x.new_empty(300, H)
        inputs = [x, ids, weights, m["r1"], m["w1_g"], m["r2"], m["w2_g"], out]
        _sm80_moe(inputs, I, gated, 8192, tactic)
        _close(out, ref)


@pytest.mark.parametrize("gated", [True, False])
def test_expert_parallel(gated):
    """Each rank's output is the full one with the other ranks' experts weighted 0."""
    m = _model(gated)
    x, ids, weights = _inputs(37)
    half, g1, g2 = E // 2, m["w1_g"], m["w2_g"]
    for rank in range(2):
        sl = slice(rank * half, (rank + 1) * half)
        local = (ids >= sl.start) & (ids < sl.stop)
        full = _trt(m, x, None, ids, weights * local, None, g1, g2)
        ep = _cutlass(m, x, ids, weights, _scales(m, sl), sl, ep_size=2, ep_rank=rank)
        sub = {k: m[k][sl] for k in ("w1", "r1", "w2", "r2", "w1_g", "w2_g")}
        trt = _trt(
            {**m, **sub}, x, None, ids, weights, None, g1[sl], g2[sl],
            offset=sl.start, local=half,
        )  # fmt: skip
        _eq(ep, full)
        _eq(trt, full)


def test_alltoall():
    """cutlass with enable_alltoall leaves the rows without a local expert as they were."""
    m = _model(True)
    half = E // 2
    x, ids, weights = _inputs(37)
    sl = slice(half, E)  # rank 1 of 2
    scales = _scales(m, sl)

    def run(**kw):
        return _cutlass(m, x, ids, weights, scales, sl, ep_size=2, ep_rank=1, **kw)

    ep = run()
    out = torch.full_like(ep, 7.0)
    run(output=out, enable_alltoall=True)
    local = (ids >= half).any(1)
    assert local.any() and not local.all()
    _eq(out[local], ep[local])
    assert (out[~local] == 7).all()


def test_wrapper_hidden_size():
    """The wrapper's SM80 path runs the functional API and rejects a w2 whose rows are
    not its hidden_size."""
    m = _model(True)
    x, ids, weights = _inputs(1)
    g1, g2 = m["w1_g"], m["w2_g"]
    args = (x, None, ids, weights, m["w1"], m["r1"], g1, None, m["w2"], m["r2"], g2)
    out = flashinfer.CuteDslMoEWrapper(E, K, H, I, quant_mode="w4a16").run(*args)
    _eq(out, _cute(m, x, None, ids, weights, g1, None, g2, quant_mode="w4a16"))
    with pytest.raises(ValueError, match="hidden_size"):
        flashinfer.CuteDslMoEWrapper(E, K, 2 * H, I, quant_mode="w4a16").run(*args)


@pytest.mark.parametrize("gated", [True, False])
def test_valid_sizes(gated):
    """Hidden states, biases and LoRA delta padded past the packed weights' valid sizes, as on
    SM100: the output and the (zero-padded) activation are the unpadded run's."""
    m = _model(gated)
    tokens, hp, ip, g = 37, H + 128, I + 64, 2 if gated else 1
    x, ids, weights = _inputs(tokens)
    b1 = torch.randn(E, g * I, device="cuda") / 10
    b2 = torch.randn(E, H, device="cuda") / 10
    lora = pad_lora = None  # the LoRA delta: gated only, as on SM100
    if gated:
        lora = torch.randn(tokens, K, 2 * I, device="cuda").bfloat16() / 10
        pad_lora = F.pad(lora.view(tokens, K, 2, I), (0, ip - I)).flatten(2)
    args = (m, x, None, ids, weights, None, m["w1_g"], m["w2_g"])
    base = _trt_all(*args, gemm1_bias=b1, gemm2_bias=b2, gemm1_lora_delta=lora)
    padded = _trt_all(
        m, F.pad(x, (0, hp - H)), *args[2:], inter=ip,
        gemm1_bias=F.pad(b1.view(E, g, I), (0, ip - I)).flatten(1),
        gemm2_bias=F.pad(b2, (0, hp - H)), gemm1_lora_delta=pad_lora,
        valid_hidden_size=H, valid_intermediate_size=I,
    )  # fmt: skip
    _eq(padded[0], base[0])
    if gated:
        _eq(padded[2][:, :I], base[2])
        assert padded[2].shape[1] == ip and not padded[2][:, I:].any()


@pytest.mark.parametrize("width", [H - 128, H - 2])
def test_narrow_output(width):
    """Without valid sizes a narrower output receives the leading columns, as on SM100."""
    m = _model(True)
    x, ids, weights = _inputs(37)
    args = (m, x, None, ids, weights, None, m["w1_g"], m["w2_g"])
    buf = torch.full((37, H), 7.0, device="cuda", dtype=torch.bfloat16)
    out = _trt(*args, output=buf[:, :width])
    _eq(out, _trt(*args)[:, :width])
    assert out.data_ptr() == buf.data_ptr() and (buf[:, width:] == 7).all()


def test_fc2_input_out():
    """Per token, GEMM2's NVFP4 input as SM100's fc2_input_out (padded intermediate size):
    the local entries decode to the rows GEMM2 ran on, the others zero; a buffer off the
    device is refused before any is written."""
    m = _model(False)
    tokens, half, ip = 37, E // 2, I + 64
    x, ids, weights = _inputs(tokens)
    codes, sf, s, _ = _quant_pt(x)
    sub = {**m, "r1": m["r1"][:half], "r2": m["r2"][:half]}
    fo = [torch.full((tokens + 3, K, ip // n), 9, dtype=torch.uint8, device="cuda")
          for n in (2, 16)] + [torch.full((tokens + 3, K), 9.0, device="cuda")]  # fmt: skip

    def run(fo, g=m["w1_g"][:half], **kw):
        return _trt(
            sub, codes, sf.view(torch.float8_e4m3fn), ids, weights,
            torch.ones(half, device="cuda"), g, m["w2_g"][:half], num_experts=E, local=half,
            inter=ip, valid_intermediate_size=I, per_token_scale=s, fc2_input_out=fo, **kw,
        )  # fmt: skip

    out = run(fo)
    local = ids < half
    assert local.any() and not local.all()
    assert all(t[tokens:].eq(9).all() for t in fo)  # rows past the tokens untouched
    rows = _fp4(fo[0][:tokens, :, : I // 2], fo[1][:tokens, :, : I // 16], fo[2][:tokens, :, None])  # fmt: skip
    assert not rows[~local].any() and not fo[0][:tokens][~local].any()
    y = torch.zeros(tokens, K, H, device="cuda")
    for e in range(half):
        y[ids == e] = rows[ids == e] @ m["w2_deq"][e].T
    _close(out, (y * weights[..., None]).sum(1), 1e-2)
    full = [t.clone().fill_(9) for t in fo]  # every expert local, routed in the kernel
    fm.trtllm_fp4_block_scale_moe(
        torch.randn(tokens, E, device="cuda"), None, codes, sf.view(torch.float8_e4m3fn),
        m["w1"], m["r1"], None, None, None, None, m["w2"], m["r2"], None,
        torch.ones(E, device="cuda"), m["w1_g"], m["w2_g"], E, K, None, None, ip, 0, E, None,
        routing_method_type=fm.RoutingMethodType.Renormalize.value, activation_type=m["act"].value,
        valid_intermediate_size=I, per_token_scale=s, fc2_input_out=full,
    )  # fmt: skip
    assert (
        not full[0][:tokens, :, I // 2 :].any()
        and not full[1][:tokens, :, I // 16 :].any()
    )
    assert full[2][:tokens].ne(0).all() and full[0][:tokens, :, : I // 2].any(2).all()
    bad = [t.clone().fill_(9) for t in fo]
    bad[2] = bad[2].cpu()  # one off the device
    with pytest.raises(ValueError, match="input's device"):
        run(bad)
    assert all(t.eq(9).all() for t in bad)  # refused before any is written


def test_deferred_finalize_and_shared_experts():
    """A fused shared expert is the explicit extra expert of weight 1; deferred, the rows,
    weights and ids sum to the finalized output."""
    m = _model(True, experts=E + 1)
    tokens = 37
    x, ids, weights = _inputs(tokens)
    args = (m, x, None, ids, weights, None, m["w1_g"], m["w2_g"])
    method = fm.RoutingMethodType.DeepSeekV3.value
    shared = _trt(
        *args, local=E, routing_method_type=method, num_fused_shared_experts=1
    )
    ids1 = torch.cat((ids, torch.full_like(ids[:, :1], E)), 1)
    w1 = torch.cat((weights, torch.ones_like(weights[:, :1])), 1)
    args1 = (m, x, None, ids1, w1, None, m["w1_g"], m["w2_g"])
    explicit = _trt(*args1, num_experts=E + 1)
    _eq(shared, explicit)
    y, w, idx = _trt_all(*args1, num_experts=E + 1, do_finalize=False)
    summed = (y[idx.long()].view(tokens, K + 1, H).float() * w[..., None]).sum(1)
    _close(explicit, summed, 1e-2)


def test_zero_tokens():
    """No tokens on codes with linear scales: cutlass and TRT-LLM (routed and from logits)
    NVFP4 and MXFP8, CuTe-DSL W4A4 and W4A8, TRT-LLM with a LoRA delta and with
    fc2_input_out."""
    m, mx = _model(True), _model(True, mx=True)
    _, ids, weights = _inputs(0)
    g1, g2, mg1, mg2 = m["w1_g"], m["w2_g"], mx["w1_g"], mx["w2_g"]
    # NVFP4 codes [0, H / 2] under [0, H / 16] scales, MXFP8 [0, H] under [0, H / 32]
    codes, x8, sf, sf8 = (
        torch.empty(0, n, device="cuda", dtype=torch.uint8)
        for n in (H // 2, H, H // 16, H // 32)
    )
    x8, one = x8.view(torch.float8_e4m3fn), torch.ones(1, device="cuda")
    lin = {"input_sf": sf, "swizzled_input_sf": False}
    logits = torch.empty(0, E, device="cuda")
    outs = [
        _cutlass(m, codes, ids, weights, [one, m["r1"], g1, one, m["r2"], g2], **lin),
        _cutlass(mx, x8, ids, weights, _scales(mx), input_sf=sf8,
                 swizzled_input_sf=False, use_mxfp8_act_scaling=True),
        _trt(m, codes, sf, ids, weights, g1, g1, g2),
        _trt(mx, x8, sf8, ids, weights, None, mg1, mg2),
        fm.trtllm_fp4_block_scale_moe(
            logits, None, codes, sf, m["w1"], m["r1"], None, None, None, None, m["w2"],
            m["r2"], None, g1, g1, g2, E, K, None, None, I, 0, E, None,
            routing_method_type=fm.RoutingMethodType.Renormalize.value,
        )[0],
        _cute(m, codes, sf, ids, weights, g1, one, g2, quant_mode="w4a4"),
        _cute(mx, x8, sf8, ids, weights, mg1, None, mg2, quant_mode="w4a8"),
    ]  # fmt: skip
    lora = torch.empty(0, K, 2 * I, device="cuda", dtype=torch.bfloat16)
    lo = _trt_all(m, codes, sf, ids, weights, g1, g1, g2, gemm1_lora_delta=lora)
    fo = [torch.empty(0, K, n, dtype=torch.uint8, device="cuda") for n in (I // 2, I // 16)]  # fmt: skip
    outs.append(_trt(
        m, codes, sf, ids, weights, torch.ones(E, device="cuda"), g1, g2,
        per_token_scale=torch.empty(0, device="cuda"), fc2_input_out=[*fo, torch.empty(0, K, device="cuda")],
    ))  # fmt: skip
    assert all(o.shape == (0, H) for o in [*outs, lo[0]]) and lo[2].shape == (0, I)


@pytest.mark.parametrize("tokens", TOKENS)
def test_from_logits(tokens):
    """Routing in the kernel: the slots, and with a replay buffer the gathered ids."""
    m = _model(True)
    x = torch.randn(tokens, H, device="cuda").bfloat16()
    logits = torch.randn(tokens, E, device="cuda")

    def run(**kw):
        return fm.trtllm_fp4_block_scale_moe(
            logits, None, x, None, m["w1"], m["r1"], None, None, None, None, m["w2"],
            m["r2"], None, None, m["w1_g"], m["w2_g"], E, K, None, None, I, 0, E, None,
            routing_method_type=fm.RoutingMethodType.Renormalize.value, **kw,
        )[0]  # fmt: skip

    replay = torch.empty(tokens, K, dtype=torch.int16, device="cuda")
    slots = run()
    _eq(slots, run(routing_replay_out=replay))
    ids = torch.topk(logits, K).indices
    assert torch.equal(replay.long().sort(1).values, ids.sort(1).values)
    weights = torch.gather(logits, 1, replay.long()).softmax(-1)
    _close(slots, _reference(m, x.float(), replay, weights, lambda a: a.float()), 2e-2)


def _mxfp8(a):
    """MXFP8 codes (uint8), linear E8M0 scales and the dequantized a."""
    b = a.float().unflatten(-1, (-1, 32))
    e = torch.ceil(torch.log2(b.abs().amax(-1, keepdim=True) / 448)).clamp(-127, 127)
    q = (b / torch.exp2(e)).to(torch.float8_e4m3fn)
    deq = (q.float() * torch.exp2(e)).flatten(-2)
    return q.flatten(-2).view(torch.uint8), (e.squeeze(-1) + 127).to(torch.uint8), deq


@pytest.mark.parametrize("gated", [True, False])
@pytest.mark.parametrize("tokens", TOKENS)
def test_mxfp4(gated, tokens):
    """MXFP8 input (linear and 128x4 scales, GEMM2's input MXFP8): cutlass, TRT-LLM and
    CuTe-DSL W4A8 agree. BF16 input: TRT-LLM and cutlass."""
    m = _model(gated, mx=True)
    x, ids, weights = _inputs(tokens)
    codes, sf, xr = _mxfp8(x)
    # The SM80 GEMM1 applies the activation to its FP32 accumulator and rounds that to BF16.
    ref = _reference(m, xr, ids, weights, lambda a: _mxfp8(a)[2], gemm1_bf16=False)
    x8, scales = codes.view(torch.float8_e4m3fn), _scales(m)
    g1, g2 = m["w1_g"], m["w2_g"]
    on_x8 = partial(_cutlass, m, x8, ids, weights, scales, use_mxfp8_act_scaling=True)
    out = on_x8(input_sf=sf, swizzled_input_sf=False)
    _close(out, ref)
    _eq(on_x8(input_sf=flashinfer.block_scale_interleave(sf)), out)
    _eq(_trt(m, x8, sf, ids, weights, None, g1, g2), out)
    _eq(_cute(m, x8, sf, ids, weights, g1, None, g2, quant_mode="w4a8"), out)
    trt = _trt(m, x, None, ids, weights, None, g1, g2)
    _close(trt, _reference(m, x.float(), ids, weights, lambda a: a.float()), 2e-2)
    out16 = fm.cutlass_fused_moe(
        x, ids, weights, m["w1"], m["w2"], torch.bfloat16, scales,
        use_w4_group_scaling=True, activation_type=m["act"],
    )[0]  # fmt: skip
    _eq(out16, trt)


@pytest.mark.parametrize("gated", [True, False])
def test_mxfp4_fp8_per_tensor(gated):
    """FP8 input under one scale, GEMM2's input FP8 under q2: cutlass and TRT-LLM agree."""
    m = _model(gated, mx=True)
    x, ids, weights = _inputs(37)
    q1, q2 = 448 / x.float().abs().amax(), torch.tensor([4.0], device="cuda")
    x8 = (x.float() * q1).to(torch.float8_e4m3fn)

    def fp8(a):
        return (a.float() * q2).clamp(-448, 448).to(torch.float8_e4m3fn).float() / q2

    ref = _reference(m, x8.float() / q1, ids, weights, fp8)
    a1, a2 = m["w1_g"] / q1, m["w2_g"] / q2
    out = _cutlass(m, x8, ids, weights, [m["r1"], a1, q2, m["r2"], a2])
    _close(out, ref)
    s1 = q2 * a1 if gated else q2.repeat(E)  # SM100's: gated over the gate half's alpha
    _eq(_trt(m, x8, None, ids, weights, s1, a1, a2), out)
    if not gated:  # one for all experts
        _eq(_trt(m, x8, None, ids, weights, q2, a1, a2), out)


@pytest.mark.parametrize("mode", ["w4a16", "mxfp8", "per_token"])
def test_mxfp4_split_range(mode):
    """Gated halves 120 binades apart, the gate's above: the linear half runs under its own
    global scale from its first product, as in the expert whose gate shares its scale (the
    gate's inputs zero, its bias 1 in output units, so both run the same activation)."""
    torch.manual_seed(0)
    act, tokens = fm.ActivationType.Swiglu, 37
    w1 = torch.randint(256, (E, 2 * I, H // 2), dtype=torch.uint8, device="cuda")
    w1[:, I:, 16:] = 0  # the gate half: its first block only
    w2 = torch.randint(256, (E, H, I // 2), dtype=torch.uint8, device="cuda")
    s2 = torch.randint(118, 124, (E, H, I // 32), dtype=torch.uint8, device="cuda")
    models = []
    for top in (247, 127):  # the gate's block 2^120, else as the linear half's
        s1 = torch.full((E, 2 * I, H // 32), 127, dtype=torch.uint8, device="cuda")
        s1[:, I:, 0] = top
        models.append({"w1": w1, "w2": w2, "act": act, **_prep_mx(w1, s1, w2, s2, act)})
    split, joint = models
    assert split["w1_g"].shape == (E, 2) and joint["w1_g"].shape == (E,)
    assert torch.equal(split["w1_g"][:, 0], joint["w1_g"])  # the linear half's
    x, ids, weights = _inputs(tokens)
    x = (x.float() * 1024).bfloat16()
    x[:, :32] = 0  # the gate's inputs
    outs = []
    for m in models:
        gate = m["w1_g"].view(E, -1)[:, -1]
        b1 = torch.zeros(E, 2 * I, device="cuda")
        # 1 in output units: per token the bias runs under the gate's global scale
        b1[:, I:] = 1 / gate[:, None] if mode == "per_token" else 1
        kw = {}
        if mode == "w4a16":
            args = (x, None, ids, weights, None)
        elif mode == "mxfp8":
            codes, sf, _ = _mxfp8(x)
            args = (codes.view(torch.float8_e4m3fn), sf, ids, weights, None)
        else:
            args = (x, _base(), ids, weights, gate)
            kw["per_token_scale"] = torch.empty(tokens, device="cuda")
        outs.append(_trt(m, *args, m["w1_g"], m["w2_g"], gemm1_bias=b1, **kw))
    assert outs[1].isfinite().all() and outs[1].abs().amax() > 0
    _eq(outs[0], outs[1])


def _wide_model(gated):
    """MXFP4 weights whose block scales span 40 binades in FC1 and 80 in FC2 per expert, more
    than the narrow encoding's 30. FC1's 32 rows (up and gate alike) of one FC2 K block share a
    scale 2^(b - 127), and FC2's block takes 2^(-13 - 2 (b - 127)) (the byte 368 - 2 b; ReLU2
    and SwiGLU square it), so every block adds the same magnitude to the output: a block decoded
    wrongly shows."""
    torch.manual_seed(0)
    act = fm.ActivationType.Swiglu if gated else fm.ActivationType.Relu2
    base = torch.randint(101, 139, (E, I // 32), device="cuda")
    base[:, 0], base[:, 1] = 100, 139  # the span
    b1 = base.repeat(1, 1 + gated).repeat_interleave(32, 1)[:, :, None]  # [E, rows, 1]
    noise = torch.randint(0, 3, (E, I * (1 + gated), H // 32), device="cuda")
    s1 = (b1 + noise).to(torch.uint8)
    s2 = (368 - 2 * base)[:, None, :].expand(E, H, I // 32).contiguous().to(torch.uint8)
    u8 = {"dtype": torch.uint8, "device": "cuda"}
    w1 = torch.randint(256, (E, I * (1 + gated), H // 2), **u8)
    w2 = torch.randint(256, (E, H, I // 2), **u8)
    m = {"act": act, "gated": gated, "w1": w1, "w2": w2, "w1_sf": s1, "w2_sf": s2}
    m["w1_deq"], m["w2_deq"] = _dq_mx(w1, s1), _dq_mx(w2, s2)
    return m | _prep_mx(w1, s1, w2, s2, act)


@pytest.mark.parametrize("gated", [True, False])
def test_mxfp4_wide_scales(gated):
    """An expert beyond 30 binades of block scales takes the BF16-exponent encoding of every
    layer's weights: 127 binades, the narrow encoding's alphas (2^(top - 135)), 128 bytes more per
    expert. The output matches the dequantized weights, the same weights narrow-encoded (where
    they fit) bit for bit; FP16 input and more than 127 binades raise."""
    m = _wide_model(gated)
    rows1 = I * (1 + gated)
    assert _sm80_wide_scales(m["r1"], rows1, H, gated)
    narrow = (
        _w4a16_sm80_geometry(n, k, g, compact=True)[3]
        for n, k, g in ((rows1, H, gated), (H, I, 0))
    )
    extra = [t.shape[1] - n for t, n in zip((m["r1"], m["r2"]), narrow, strict=True)]
    assert extra == [_SM80_WIDE_SCALE_PAD] * 2
    assert all(
        t.shape[1] % 128 == 0 for t in (m["r1"], m["r2"])
    )  # every expert's weights on 128 B lines
    for sf, g in ((m["w1_sf"], m["w1_g"]), (m["w2_sf"], m["w2_g"])):
        assert torch.equal(g, torch.exp2(sf.flatten(1).amax(1).float() - 135))
    x, ids, weights = _inputs(37)
    g1, g2 = m["w1_g"], m["w2_g"]
    out = _trt(m, x, None, ids, weights, None, g1, g2)
    _close(out, _reference(m, x.float(), ids, weights, lambda a: a.float()), 2e-2)
    # Compact + wide matches legacy + wide bit for bit.
    leg_wide = {}
    for name, g in (("1", gated), ("2", False)):
        u5, _ = _mxfp4_scales_to_u5(
            m["w" + name], m["w" + name + "_sf"], 1, wide=True, compact=False
        )
        leg_wide["r" + name] = _sm80_pack_weights(
            m["w" + name], u5, g, u5=True, wide=True, compact=False
        )
    _eq(_trt(m | leg_wide, x, None, ids, weights, None, g1, g2), out)
    codes, sf, xr = _mxfp8(x)
    x8 = codes.view(torch.float8_e4m3fn)
    ref8 = _reference(m, xr, ids, weights, lambda a: _mxfp8(a)[2], gemm1_bf16=False)
    out8 = _trt(m, x8, sf, ids, weights, None, g1, g2)
    _close(out8, ref8)
    _eq(_cute(m, x8, sf, ids, weights, g1, None, g2, quant_mode="w4a8"), out8)
    with pytest.raises(ValueError, match="FP16 activations take at most 30 binades"):
        fm.cutlass_fused_moe(
            x.half(), ids, weights, m["w1"], m["w2"],
            torch.float16, _scales(m), use_w4_group_scaling=True, activation_type=m["act"],
        )  # fmt: skip
    s = m["w1_sf"].clone()
    s[0, 0, 0], s[0, 1, 0] = 1, 254
    with pytest.raises(ValueError, match="127 binades"):
        _prep_mx(m["w1"], s, m["w2"], m["w2_sf"], m["act"])


@pytest.mark.parametrize("gated", [True, False])
def test_mxfp4_narrow_scales_unchanged(gated):
    """Within 30 binades the packed weights keep the narrow encoding: their size, and the same
    output as the BF16-exponent encoding of the same scales."""
    m = _model(gated, mx=True)
    rows1 = I * (1 + gated)
    assert not _sm80_wide_scales(m["r1"], rows1, H, gated)
    assert m["r1"].shape[1] == _w4a16_sm80_geometry(rows1, H, gated, compact=True)[3]
    assert m["r2"].shape[1] == _w4a16_sm80_geometry(H, I, False, compact=True)[3]
    x, ids, weights = _inputs(37)
    g1, g2 = m["w1_g"], m["w2_g"]
    base = _trt(m, x, None, ids, weights, None, g1, g2)
    for compact in (True, False):
        wide = {}
        for name, g in (("1", gated), ("2", False)):
            u5, alpha = _mxfp4_scales_to_u5(
                m["w" + name], m["w" + name + "_sf"], 1, wide=True, compact=compact
            )
            assert torch.equal(alpha.view(-1), m[f"w{name}_g"])
            wide["r" + name] = _sm80_pack_weights(
                m["w" + name], u5, g, u5=True, wide=True, compact=compact
            )
        _eq(_trt(m | wide, x, None, ids, weights, None, g1, g2), base)


@pytest.mark.parametrize("wide, binades", [(False, 30), (True, 127)])
def test_mxfp4_scale_encoding_range(wide, binades):
    """An expert's nonzero block scales fit the encoding at exactly its binades; one more binade
    raises (and so selects the next encoding), a zero block holds no scale."""
    w = torch.full((1, 1, 32), 0x11, dtype=torch.uint8, device="cuda")
    for span, fits in ((binades, True), (binades + 1, False)):
        sf = torch.tensor([[[100, 100 + span - 1]]], dtype=torch.uint8, device="cuda")
        assert _mxfp4_scales_fit(w, sf, 1, wide) == fits
        if fits:
            _mxfp4_scales_to_u5(w, sf, 1, wide)
        else:
            with pytest.raises(ValueError, match=f"more than {binades} binades"):
                _mxfp4_scales_to_u5(w, sf, 1, wide)
    w[..., 16:] = 0  # the far block is zero: its scale is no part of the range
    assert _mxfp4_scales_fit(w, sf, 1, wide)


QF = fm.QuantFormat
NV, MX, BF16 = QF.NVFP4, QF.MXFP4, QF.BF16
SWIGLU = fm.SwiGLU()
# (weight, activation, per token, activation function): every FP4 pair under SwiGLU, NVFP4
# per token and PowLU, which TRT-LLM has no kernel for
CASES = [(NV, NV, False, SWIGLU), (NV, BF16, False, SWIGLU), (NV, NV, True, SWIGLU)]
CASES += [(NV, NV, False, fm.PowLU(limit=4.0))]
CASES += [(MX, a, False, SWIGLU) for a in (QF.MXFP8, BF16, MX)]


def _mxfp4(a):
    """The dequantized MXFP4 a of the TRT-LLM quantizer."""
    codes, sf = mxfp4_quantize(a.bfloat16(), sfLayout=SfLayout.layout_linear)
    return _dq_mx(codes.view(torch.uint8), sf.view(torch.uint8).reshape(len(a), -1))


@pytest.mark.parametrize(
    "case",
    CASES,
    ids=lambda c: f"{c[0].name}x{c[1].name}{'-pt' * c[2]}-{type(c[3]).__name__}",
)
@pytest.mark.parametrize("tokens", [1, 37])
def test_unified_moe_sm80(case, tokens):
    weight, act_format, per_token, activation = case
    torch.manual_seed(0)
    x, ids, weights = _inputs(tokens)
    xs, extra = None, {}
    xr, gemm2_input = x.float(), lambda a: a.float()
    if weight is NV:
        m, key = _model(True), "sm80_nvfp4"
        w4a16 = act_format is BF16
        backend = api.SM80Nvfp4Bf16Config() if w4a16 else api.SM80Nvfp4Config()
        sf1, sf2 = (m[k].view(torch.float8_e4m3fn) for k in ("w1_sf", "w2_sf"))
        view = backend.prepare_weights(
            m["w1"], sf1, m["w1_g"], m["w2"], sf2, m["w2_g"], num_local_experts=E,
            hidden_size=H, intermediate_size=I, activation=activation,
        )  # fmt: skip
        if per_token:  # NVFP4 codes under token scales, the input global scales unread
            (x, xs, pt, xr), gemm2_input = _quant_pt(x), lambda a: _quant_pt(a)[3]
            extra = {"per_token_scale": pt}
        elif w4a16:  # the routing weights in BF16, as TRT-LLM's unpacked
            weights = weights.bfloat16()
            extra = {"routing_input_mode": fm.RoutingInputMode.UnpackedPrecomputed}
        else:  # BF16 input under the input global scales
            g1, g2 = _a12(x)
            view.update(w1_input_global_scale=g1, w2_input_global_scale=g2)
            xr, gemm2_input = _quant(x, g1)[2], lambda a: _quant(a, g2)[2]
    else:
        m, backend = _model(True, mx=True), api.SM80Mxfp4Config()
        key = "sm80_mxfp4"
        view = backend.prepare_weights(
            m["w1"], m["w1_sf"], m["w2"], m["w2_sf"], num_local_experts=E,
            hidden_size=H, intermediate_size=I, activation=activation,
        )  # fmt: skip
        if act_format is QF.MXFP8:
            codes, xs, xr = _mxfp8(x)
            x, gemm2_input = codes.view(torch.float8_e4m3fn), lambda a: _mxfp8(a)[2]
        elif act_format is MX:  # quantized inside, GEMM2's input too
            xr, gemm2_input = _mxfp4(x), _mxfp4
    pack = fm.MoEWeightPack()
    pack.prepare_for(key, view)
    config = fm.MoEConfig(
        routing=fm.RoutingConfig(
            num_experts=E, top_k=K, method=fm.RoutingMethodType.Default
        ),
        quant=fm.QuantConfig(
            weight=weight, activation=act_format, per_token_scale=per_token
        ),
        experts=fm.ExpertConfig(intermediate_size=I, local_num_experts=None),
        activation=activation,
        backend=fm.BackendOptions(candidates=(backend,)),
        execution=fm.ExecutionConfig(tune_max_num_tokens=tokens),
    )
    act = fm.MoEActivationPack(
        hidden_states_q=x, hidden_states_scale=xs, topk_ids=ids, topk_weights=weights,
        **extra,
    )  # fmt: skip
    layer = fm.MoELayer(config, device=torch.device("cuda"))
    out = layer(act, pack)

    def act_fn(g, u):  # PowLU's branches clamped to its limit
        if not isinstance(activation, fm.PowLU):
            return compute_reference_activation(
                torch.cat((u, g), -1), activation, I
            ).float()
        lim = activation.limit
        return powlu_ref(g, activation.m).clamp(max=lim) * u.float().clamp(-lim, lim)

    # Tactics take GEMM1's output in FP32 or BF16 into GEMM2's quantized input, and the
    # codes that this flips cost up to 7e-2 under MXFP4's E8M0 scales: the closer reference.
    refs = [
        _reference(m, xr, ids, weights, gemm2_input, act_fn, b) for b in (True, False)
    ]
    _close(out, min(refs, key=lambda r: (out.float() - r).norm()))
    # The default backends hold the SM80 ones; the pack, their view only
    default = fm.MoELayer(
        replace(config, backend=api._DEFAULT_BACKEND), torch.device("cuda")
    )
    _eq(default(act, pack), out)
    if case is CASES[0]:  # a captured graph reads the view's scales on every replay
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            replayed = layer(act, pack)
        graph.replay()
        _eq(replayed, out)
        pack.get_view(key)["w2_global_scale"].mul_(2)  # updated in place, as on SM100
        graph.replay()
        _eq(replayed, layer(act, pack))
        assert not torch.equal(replayed, out)


def _pack_mx_pair(w1, s1, w2, s2, act):
    """Build both compact and legacy packed weights for the same MXFP4 tensors."""
    gated = act.is_gated
    try:
        u1_c, a1 = fm.prepare._mxfp4_scales_to_u5(w1, s1, 1, compact=True)
        u1_l, _ = fm.prepare._mxfp4_scales_to_u5(w1, s1, 1, compact=False)
    except ValueError:
        if not gated:
            raise
        u1_c, a1 = fm.prepare._mxfp4_scales_to_u5(w1, s1, 2, compact=True)
        u1_l, _ = fm.prepare._mxfp4_scales_to_u5(w1, s1, 2, compact=False)
    u2_c, a2 = fm.prepare._mxfp4_scales_to_u5(w2, s2, 1, compact=True)
    u2_l, _ = fm.prepare._mxfp4_scales_to_u5(w2, s2, 1, compact=False)
    a1 = a1.view(len(w1), -1).squeeze(-1).contiguous()
    a2 = a2.view(len(w2)).contiguous()
    r1_c = fm.prepare._sm80_pack_weights(w1, u1_c, gated, u5=True, compact=True)
    r1_l = fm.prepare._sm80_pack_weights(w1, u1_l, gated, u5=True, compact=False)
    r2_c = fm.prepare._sm80_pack_weights(w2, u2_c, False, u5=True, compact=True)
    r2_l = fm.prepare._sm80_pack_weights(w2, u2_l, False, u5=True, compact=False)
    return (r1_c, a1, r2_c, a2), (r1_l, a1, r2_l, a2)


@pytest.mark.parametrize(
    "gated,h,i",
    [
        (True, 512, 256),
        (False, 512, 256),
        (True, 320, 192),
        (False, 320, 192),
        (True, 192, 64),
        (False, 192, 64),
        (False, 192, 32),
    ],
)
def test_mxfp4_compact_matches_legacy_bitwise(gated, h, i):
    """Compact MXFP4 packing (one U5 byte per 32 weights) saves 512 B/tile and is bit-identical
    to legacy packing across full K, K tail <= 64, gated/non-gated, and every tactic."""
    torch.manual_seed(7)
    experts, top_k = 4, 2
    act = fm.ActivationType.Swiglu if gated else fm.ActivationType.Relu2
    rows1 = i * (2 if gated else 1)
    u8 = {"dtype": torch.uint8, "device": "cuda"}
    w1 = torch.randint(256, (experts, rows1, h // 2), **u8)
    s1 = torch.randint(118, 124, (experts, rows1, h // 32), **u8)
    w2 = torch.randint(256, (experts, h, i // 2), **u8)
    s2 = torch.randint(118, 124, (experts, h, i // 32), **u8)
    api_rec = fm.prepare_sm80_mxfp4_weights(
        w1, s1, w2, s2, activation_type=act, num_local_experts=experts,
        hidden_size=h, intermediate_size=i,
    )  # fmt: skip
    (r1_c, a1, r2_c, a2), (r1_l, _, r2_l, _) = _pack_mx_pair(w1, s1, w2, s2, act)
    assert torch.equal(api_rec["w1"], r1_c) and torch.equal(api_rec["w2"], r2_c)
    g1_c = fm.prepare._w4a16_sm80_geometry(rows1, h, gated, compact=True)
    g1_l = fm.prepare._w4a16_sm80_geometry(rows1, h, gated, compact=False)
    g2_c = fm.prepare._w4a16_sm80_geometry(h, i, False, compact=True)
    g2_l = fm.prepare._w4a16_sm80_geometry(h, i, False, compact=False)
    assert r1_c.shape == (experts, g1_c[3]) and r1_l.shape == (experts, g1_l[3])
    assert r2_c.shape == (experts, g2_c[3]) and r2_l.shape == (experts, g2_l[3])
    assert r1_c.shape[1] < r1_l.shape[1] and r2_c.shape[1] < r2_l.shape[1]
    assert (r1_l.shape[1] - r1_c.shape[1]) % 512 == 0
    assert (r2_l.shape[1] - r2_c.shape[1]) % 512 == 0

    for tokens in (1, 37, 140):
        x = torch.randn(tokens, h, dtype=torch.bfloat16, device="cuda") / 4
        ids = torch.randint(experts, (tokens, top_k), dtype=torch.int32, device="cuda")
        weights = torch.randn(tokens, top_k, device="cuda").softmax(-1)
        out = torch.empty(tokens, h, dtype=torch.bfloat16, device="cuda")
        for tactic in W4A16_SM80_TACTICS:
            oc = _sm80_moe(
                [x, ids, weights, r1_c, a1, r2_c, a2, out.clone()],
                i, gated, tokens, tactic=tactic,
            )  # fmt: skip
            ol = _sm80_moe(
                [x, ids, weights, r1_l, a1, r2_l, a2, out.clone()],
                i, gated, tokens, tactic=tactic,
            )  # fmt: skip
            assert torch.equal(oc, ol), (
                f"mismatch gated={gated} h={h} i={i} t={tokens} tactic={tactic}"
            )
            # Also verify finalize=False (returns [tokens * top_k, h])
            oc_u = _sm80_moe(
                [x, ids, weights, r1_c, a1, r2_c, a2, None],
                i, gated, tokens, tactic=tactic,
            )  # fmt: skip
            ol_u = _sm80_moe(
                [x, ids, weights, r1_l, a1, r2_l, a2, None],
                i, gated, tokens, tactic=tactic,
            )  # fmt: skip
            assert torch.equal(oc_u, ol_u)

    # Reject wrong packed width and mixed-format rejection is handled per-matrix.
    bad = r1_c[:, :-16].contiguous()
    with pytest.raises(ValueError, match="packed weights"):
        _sm80_moe(
            [x, ids, weights, bad, a1, r2_c, a2, out.clone()],
            i, gated, tokens, tactic=W4A16_SM80_TACTICS[0],
        )  # fmt: skip
    # NVFP4 path must reject compact-shaped weights instead of reading them as K/32.
    with pytest.raises(ValueError, match="packed weights"):
        _sm80_moe(
            [x, ids, weights, r1_c, a1, r2_c, a2, out.clone()],
            i, gated, tokens, tactic=W4A16_SM80_TACTICS[0], allow_compact=False,
        )  # fmt: skip
    # Mixed r1/r2 (both directions) work cleanly because each GEMM selects its own module.
    mix_tactic = W4A16_SM80_TACTICS[3]
    ol_mix = _sm80_moe(
        [x, ids, weights, r1_l, a1, r2_l, a2, out.clone()],
        i, gated, tokens, tactic=mix_tactic,
    )  # fmt: skip
    om_cl = _sm80_moe(
        [x, ids, weights, r1_c, a1, r2_l, a2, out.clone()],
        i, gated, tokens, tactic=mix_tactic,
    )  # fmt: skip
    om_lc = _sm80_moe(
        [x, ids, weights, r1_l, a1, r2_c, a2, out.clone()],
        i, gated, tokens, tactic=mix_tactic,
    )  # fmt: skip
    assert torch.equal(om_cl, ol_mix) and torch.equal(om_lc, ol_mix)
    # MXFP8 activation path (extension module compiled with compact scales).
    codes, sf, _ = _mxfp8(x)
    x8 = codes.view(torch.float8_e4m3fn)
    m_c = {
        "w1": w1,
        "w2": w2,
        "r1": r1_c,
        "r2": r2_c,
        "w1_g": a1,
        "w2_g": a2,
        "act": act,
    }
    m_l = {
        "w1": w1,
        "w2": w2,
        "r1": r1_l,
        "r2": r2_l,
        "w1_g": a1,
        "w2_g": a2,
        "act": act,
    }
    assert torch.equal(
        _trt(m_c, x8, sf, ids, weights, None, a1, a2, inter=i, num_experts=experts),
        _trt(m_l, x8, sf, ids, weights, None, a1, a2, inter=i, num_experts=experts),
    )
    # compact=True requires u5=True.
    with pytest.raises(ValueError, match="u5=True"):
        fm.prepare._sm80_pack_weights(w1, s1, gated, u5=False, compact=True)


@pytest.mark.parametrize("i", [96, 128])
def test_mxfp4_compact_f16_and_long_tail(i):
    """FP16 (distinct kF16 U5 decoder), 64 < K % 128 < 128 tails (i=96), and full-K kVS (i=128)
    stay bit-identical to legacy, and public NVFP4 rejects compact-shaped packed weights."""
    torch.manual_seed(19)
    experts, top_k, tokens, h, gated = 4, 2, 37, 224, False
    act = fm.ActivationType.Relu2
    rows1 = i
    u8 = {"dtype": torch.uint8, "device": "cuda"}
    w1 = torch.randint(256, (experts, rows1, h // 2), **u8)
    s1 = torch.randint(120, 126, (experts, rows1, h // 32), **u8)
    w2 = torch.randint(256, (experts, h, i // 2), **u8)
    s2 = torch.randint(120, 126, (experts, h, i // 32), **u8)
    (r1_c, a1, r2_c, a2), (r1_l, _, r2_l, _) = _pack_mx_pair(w1, s1, w2, s2, act)
    ids = torch.randint(experts, (tokens, top_k), dtype=torch.int32, device="cuda")
    weights = torch.randn(tokens, top_k, device="cuda").softmax(-1)
    # Cover SC==1, SC==2, and SC==4 (both !kVS (64, 3, 4) and kVS (64, 3, 5)) on FP16 and BF16.
    tactics = (
        W4A16_SM80_TACTICS[0],
        W4A16_SM80_TACTICS[3],
        W4A16_SM80_TACTICS[8],
        W4A16_SM80_TACTICS[10],
        W4A16_SM80_TACTICS[-1],
    )
    for dtype in (torch.bfloat16, torch.float16):
        x = torch.randn(tokens, h, dtype=dtype, device="cuda") / 4
        out = torch.empty(tokens, h, dtype=dtype, device="cuda")
        for tactic in tactics:
            oc = _sm80_moe(
                [x, ids, weights, r1_c, a1, r2_c, a2, out.clone()],
                i, gated, tokens, tactic=tactic,
            )  # fmt: skip
            ol = _sm80_moe(
                [x, ids, weights, r1_l, a1, r2_l, a2, out.clone()],
                i, gated, tokens, tactic=tactic,
            )  # fmt: skip
            assert torch.equal(oc, ol), f"mismatch dtype={dtype} tactic={tactic}"
    # Public cutlass_fused_moe NVFP4 path must reject compact-shaped weights.
    x = torch.randn(tokens, h, dtype=torch.bfloat16, device="cuda") / 4
    with pytest.raises(ValueError, match="packed weights"):
        fm.cutlass_fused_moe(
            input=x,
            token_selected_experts=ids,
            token_final_scales=weights,
            fc1_expert_weights=w1.view(torch.int64),
            fc2_expert_weights=w2.view(torch.int64),
            output_dtype=torch.bfloat16,
            quant_scales=[r1_c, a1, r2_c, a2],
            activation_type=act,
            use_packed_weights=False,
        )


@pytest.mark.parametrize("gated", [True, False])
def test_mxfp4_compact_pt8_and_humming(gated):
    """Per-tensor FP8 (pt8) and Humming-style dynamic FP8 per-token/row paths stay bit-identical
    between compact and legacy MXFP4 packing."""
    torch.manual_seed(23)
    experts, top_k, tokens, h, i = 4, 2, 37, 256, 128
    act = fm.ActivationType.Swiglu if gated else fm.ActivationType.Relu2
    rows1 = i * (2 if gated else 1)
    u8 = {"dtype": torch.uint8, "device": "cuda"}
    w1 = torch.randint(256, (experts, rows1, h // 2), **u8)
    s1 = torch.randint(118, 124, (experts, rows1, h // 32), **u8)
    w2 = torch.randint(256, (experts, h, i // 2), **u8)
    s2 = torch.randint(118, 124, (experts, h, i // 32), **u8)
    (r1_c, a1, r2_c, a2), (r1_l, _, r2_l, _) = _pack_mx_pair(w1, s1, w2, s2, act)
    x = torch.randn(tokens, h, dtype=torch.bfloat16, device="cuda") / 4
    ids = torch.randint(experts, (tokens, top_k), dtype=torch.int32, device="cuda")
    weights = torch.randn(tokens, top_k, device="cuda").softmax(-1)
    m_c = {
        "w1": w1,
        "w2": w2,
        "r1": r1_c,
        "r2": r2_c,
        "w1_g": a1,
        "w2_g": a2,
        "act": act,
    }
    m_l = {
        "w1": w1,
        "w2": w2,
        "r1": r1_l,
        "r2": r2_l,
        "w1_g": a1,
        "w2_g": a2,
        "act": act,
    }
    # Per-tensor FP8 (pt8): quant_scales = [r1, a1/q1, q2, r2, a2/q2]
    q1, q2 = 448 / x.float().abs().amax(), torch.tensor([4.0], device="cuda")
    x8 = (x.float() * q1).to(torch.float8_e4m3fn)
    out_c = _cutlass(m_c, x8, ids, weights, [r1_c, a1 / q1, q2, r2_c, a2 / q2])
    out_l = _cutlass(m_l, x8, ids, weights, [r1_l, a1 / q1, q2, r2_l, a2 / q2])
    assert torch.equal(out_c, out_l)
    # Humming-style FP8 (use_wfp4afp8_humming=True): BF16 x, quant_scales = [r1, a1, s_q, r2, a2]
    s_q = torch.ones(experts, dtype=torch.float32, device="cuda")
    hum_c = fm.cutlass_fused_moe(
        x,
        ids,
        weights,
        w1,
        w2,
        torch.bfloat16,
        [r1_c, a1, s_q, r2_c, a2],
        activation_type=act,
        use_w4_group_scaling=True,
        use_wfp4afp8_humming=True,
    )[0]
    hum_l = fm.cutlass_fused_moe(
        x,
        ids,
        weights,
        w1,
        w2,
        torch.bfloat16,
        [r1_l, a1, s_q, r2_l, a2],
        activation_type=act,
        use_w4_group_scaling=True,
        use_wfp4afp8_humming=True,
    )[0]
    assert hum_c.isfinite().all() and hum_c.abs().amax() > 0
    assert torch.equal(hum_c, hum_l)


def test_mxfp4_compact_runner_warmup(monkeypatch):
    """Public SM80Mxfp4Config + MoELayer runner emits compact width and warms up compact module
    in _build()."""
    from flashinfer.fused_moe import w4a16_moe_sm80 as w4a16_mod

    m = _model(True, mx=True)
    backend = api.SM80Mxfp4Config()
    view = backend.prepare_weights(
        m["w1"], m["w1_sf"], m["w2"], m["w2_sf"], num_local_experts=E,
        hidden_size=H, intermediate_size=I, activation=SWIGLU,
    )  # fmt: skip
    assert (
        view["w1"].shape[1]
        == fm.prepare._w4a16_sm80_geometry(2 * I, H, True, compact=True)[3]
    )
    assert (
        view["w2"].shape[1]
        == fm.prepare._w4a16_sm80_geometry(H, I, False, compact=True)[3]
    )
    calls = []
    orig_mod = w4a16_mod._w4a16_moe_sm80_module

    def spy(*args, **kwargs):
        calls.append(kwargs.get("compact", False))
        return orig_mod(*args, **kwargs)

    monkeypatch.setattr(w4a16_mod, "_w4a16_moe_sm80_module", spy)
    pack = fm.MoEWeightPack()
    pack.prepare_for("sm80_mxfp4", view)
    config = fm.MoEConfig(
        routing=fm.RoutingConfig(
            num_experts=E, top_k=K, method=fm.RoutingMethodType.Default
        ),
        quant=fm.QuantConfig(weight=MX, activation=BF16),
        experts=fm.ExpertConfig(intermediate_size=I, local_num_experts=None),
        activation=SWIGLU,
        backend=fm.BackendOptions(candidates=(backend,)),
        execution=fm.ExecutionConfig(tune_max_num_tokens=16),
    )
    layer = fm.MoELayer(config, device=torch.device("cuda"))
    # _build() ran during construction or first forward; ensure compact=True is warmed up.
    x, ids, weights = _inputs(16)
    act = fm.MoEActivationPack(
        hidden_states_q=x, hidden_states_scale=None, topk_ids=ids, topk_weights=weights
    )
    out = layer(act, pack)
    assert True in calls
    _close(out, _reference(m, x.float(), ids, weights, lambda a: a.float()), 2e-2)


def _view_runner(weight, device, gated=True):
    """The SM80 runner of `weight` under BF16 activations, built only to check a view."""
    config = fm.MoEConfig(
        routing=fm.RoutingConfig(
            num_experts=E, top_k=K, method=fm.RoutingMethodType.Default
        ),
        quant=fm.QuantConfig(weight=weight, activation=BF16),
        experts=fm.ExpertConfig(intermediate_size=I, local_num_experts=None),
        activation=SWIGLU if gated else fm.ReLU2(),
    )
    cls = fm.SM80Mxfp4Runner if weight is MX else fm.SM80Nvfp4Bf16Runner
    return cls(config, torch.device(device))


def _view_pack(runner, view):
    pack = fm.MoEWeightPack()
    pack.prepare_for(runner.backend_key, view)
    return pack


@pytest.mark.parametrize("weight", [NV, MX])
@pytest.mark.parametrize("shape", [(), (7,)])
def test_packed_view_rank_raises_shape_error(weight, shape):
    """A w1 that is no [experts, bytes] matrix is a shape error of the view, whichever bytes
    it might hold: the packed weights' encoding is read off matrices only."""
    runner = _view_runner(weight, "cpu")
    view = {"hidden_size": H, "intermediate_size": I, "gated": True}
    view["w1"] = torch.zeros(shape, dtype=torch.uint8)
    with pytest.raises(ValueError, match="w1 must be contiguous"):
        runner._packed_weight_view(_view_pack(runner, view), H)


@pytest.mark.parametrize("gated", [True, False])
def test_wide_packed_view_is_mxfp4_only(gated):
    """Block scales beyond 30 binades come with MXFP4 weights alone: the NVFP4 W4A16 kernels
    are narrow, so wide packed weights under NVFP4 raise rather than read as garbage."""
    m = _wide_model(gated)
    view = {"hidden_size": H, "intermediate_size": I, "gated": gated}
    view |= {k: m[v] for k, v in (("w1", "r1"), ("w2", "r2"))}
    view |= {"w1_global_scale": m["w1_g"], "w2_global_scale": m["w2_g"]}
    mx = _view_runner(MX, "cuda", gated)
    assert mx._packed_weight_view(_view_pack(mx, view), H) is view
    nv = _view_runner(NV, "cuda", gated)
    with pytest.raises(ValueError, match="w1 must be contiguous"):
        nv._packed_weight_view(_view_pack(nv, view), H)
