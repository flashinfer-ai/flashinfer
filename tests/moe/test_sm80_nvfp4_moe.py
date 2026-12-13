"""FP4 MoE below SM100 (SM80 to SM90) on the packed weights of prepare_sm80_nvfp4_weights and
prepare_sm80_mxfp4_weights: the flat APIs (cutlass, TRT-LLM routed and from logits,
CuTe-DSL) against a dequantized reference and against each other."""

from functools import partial

import pytest
import torch
import torch.nn.functional as F

import flashinfer
from flashinfer import SfLayout
from flashinfer import fused_moe as fm
from flashinfer.fused_moe.w4a16_moe_sm80 import _sm80_moe
from flashinfer.fused_moe.w4a16_prepare_sm80 import W4A16_SM80_TACTICS
from flashinfer.quantization.nvfp4_quantization_utils import (
    NVFP44Over6Config,
    nvfp4_4over6_cache_key,
    nvfp4_per_token_scale_inv,
)
from flashinfer.utils import get_compute_capability
from tests.quantization.test_helpers.utils_fp4 import cast_from_fp4

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or get_compute_capability(torch.device("cuda"))[0] not in (8, 9),
    reason="SM80 NVFP4 MoE runs on SM80 to SM90",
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


def _cute16(m, x, ids, weights, **kw):
    g1, g2 = m["w1_g"], m["w2_g"]
    return _cute(m, x, None, ids, weights, g1, None, g2, quant_mode="w4a16", **kw)


@pytest.mark.parametrize("gated", [True, False])
@pytest.mark.parametrize("tokens", TOKENS)
def test_w4a16(gated, tokens):
    m = _model(gated)
    x, ids, weights = _inputs(tokens)
    ref = _reference(m, x.float(), ids, weights, lambda a: a.float())
    out = _cutlass(m, x, ids, weights, _scales(m))
    _close(out, ref)
    _eq(_trt(m, x, None, ids, weights, None, m["w1_g"], m["w2_g"]), out)
    _eq(_cute16(m, x, ids, weights), out)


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
        assert not torch.equal(_cutlass(m, x, ids, weights, scales), out)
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
        assert not torch.equal(_trt(m, codes, sf8, *args, per_token_scale=s), out)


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
        with pytest.raises(ValueError, match="gemm1_lora_delta"):  # SM100's top_k slots
            _trt(*args, gemm1_lora_delta=lora[:, :1].contiguous())
    with pytest.raises(NotImplementedError, match="valid sizes"):  # not the default
        _trt(*args, valid_intermediate_size=0)


@pytest.mark.parametrize("width", [H - 128, H - 2])
def test_narrow_output(width):
    """Without valid sizes a narrower TRT-LLM output receives the leading columns, as on
    SM100. An output on another device, an output, input or packed weight one off 16 B, a
    CuTe-DSL output of other rows or type and routing of other shapes (CuTe-DSL, TRT-LLM,
    cutlass) are refused."""
    m = _model(True)
    tokens = 37
    x, ids, weights = _inputs(tokens)
    args = (m, x, None, ids, weights, None, m["w1_g"], m["w2_g"])
    buf = torch.full((tokens, H), 7.0, device="cuda", dtype=torch.bfloat16)
    out = _trt(*args, output=buf[:, :width])
    _eq(out, _trt(*args)[:, :width])
    assert out.data_ptr() == buf.data_ptr() and (buf[:, width:] == 7).all()
    off = x.new_empty(tokens * H + 1)[1:].view(tokens, H)  # one element off 16 B
    with pytest.raises(RuntimeError, match="16 B aligned"):
        _trt(*args, output=off)
    for bad in (buf.cpu(), buf[:, :width].cpu()):  # full width or narrower
        with pytest.raises(ValueError, match="input's device"):
            _trt(*args, output=bad)
    with pytest.raises(
        RuntimeError, match="act and packed weights must be 16 B aligned"
    ):
        _trt(m, off.copy_(x), *args[2:])
    r1 = m["r1"].new_empty(m["r1"].numel() + 1)[1:].view(m["r1"].shape).copy_(m["r1"])
    with pytest.raises(
        RuntimeError, match="act and packed weights must be 16 B aligned"
    ):
        _trt({**m, "r1": r1}, *args[1:])
    with pytest.raises(ValueError, match="num_tokens, top_k"):
        _trt(m, x, None, ids[1:], weights[1:], *args[5:])
    with pytest.raises(ValueError, match="num_tokens, top_k"):
        _cutlass(m, x, ids[1:], weights[1:], _scales(m))
    for bad in (x.new_empty(tokens + 1, H), x.new_empty(tokens, H, dtype=torch.half)):
        with pytest.raises(ValueError, match="moe_output"):
            _cute16(m, x, ids, weights, moe_output=bad)
    for bad in ((ids[1:], weights[1:]), (ids, weights[:, :1])):
        with pytest.raises(ValueError, match="num_tokens, top_k"):
            _cute16(m, x, *bad)


def test_fc2_input_out():
    """Per token, GEMM2's NVFP4 input as SM100's fc2_input_out, in buffers of a padded
    intermediate size: the local entries decode to the rows GEMM2 ran on, the others
    zero; a buffer off the device is refused before any is written."""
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
    bad = [t.clone().fill_(9) for t in fo]
    with pytest.raises(ValueError, match="BF16 or FP16"):  # the SM80 kernels' check
        run(bad, output=torch.empty(tokens, H, device="cuda"))
    with pytest.raises(ValueError, match="alphas FP32"):  # GEMM1's, before the zeroing
        run(bad, m["w1_g"][:half].half())
    wide = torch.empty(tokens, 2 * H, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(ValueError, match="contiguous"):  # GEMM2's, before row_quant's
        run(bad, output=wide[:, ::2])
    with pytest.raises(ValueError, match="three tensors"):  # SM100's
        run(bad + [bad[2].clone()])
    assert all(t.eq(9).all() for t in bad)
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
    for bad in ((ids, weights[:, :1]), (ids.long(), weights), (ids, weights.half())):
        with pytest.raises(
            ValueError, match="num_tokens, top_k"
        ):  # as SM100's launcher
            _trt_all(m, x, None, *bad, *args[5:], local=E, do_finalize=False)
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
    CuTe-DSL W4A8 agree. BF16 input: TRT-LLM and, below SM90 (SM90 runs its CUTLASS W4A16
    kernels), cutlass."""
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
    if get_compute_capability(x.device)[0] < 9:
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
    for bad in (s1[:2], s1[:, None]):  # SM100's [local_num_experts]
        with pytest.raises(ValueError, match="output1_scale_scalar"):
            _trt(m, x8, None, ids, weights, bad, a1, a2)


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
