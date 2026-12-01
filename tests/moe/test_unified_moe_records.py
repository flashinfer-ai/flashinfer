"""The unified MoELayer on the records backends (SM80 to SM90): each FP4 pair, NVFP4 per
token and an activation beyond TRT-LLM's against the dequantized reference of
tests/moe/test_records_nvfp4_moe.py."""

from dataclasses import replace

import pytest
import torch

from flashinfer import fused_moe as fm
from flashinfer.fused_moe import api
from flashinfer.quantization.fp4_quantization import mxfp4_quantize
from flashinfer.tllm_enums import SfLayout
from flashinfer.utils import get_compute_capability
from tests.moe.test_records_nvfp4_moe import (
    E, H, I, K, _a12, _close, _dq_mx, _eq, _inputs, _model, _mxfp8, _quant, _quant_pt,
    _reference,
)  # fmt: skip
from tests.moe.utils import compute_reference_activation, powlu_ref

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or get_compute_capability(torch.device("cuda"))[0] not in (8, 9),
    reason="records MoE runs on SM80 to SM90",
)

QF = fm.QuantFormat
NV, MX, BF16 = QF.NVFP4, QF.MXFP4, QF.BF16
SWIGLU = fm.SwiGLU()
# (weight, activation, per token, activation function): every FP4 pair under SwiGLU, NVFP4
# per token and PowLU, which TRT-LLM has no kernel for
CASES = [(NV, NV, False, SWIGLU), (NV, BF16, False, SWIGLU), (NV, NV, True, SWIGLU)]
CASES += [(NV, NV, False, fm.PowLU(limit=4.0))]
CASES += [(MX, a, False, SWIGLU) for a in (QF.MXFP8, BF16, MX)]


def _act(g, u, a):
    """SwiGLU or PowLU a of the gate g and linear u (PowLU's branches clamped to its limit)."""
    if not isinstance(a, fm.PowLU):
        return compute_reference_activation(torch.cat((u, g), -1), a, I).float()
    return powlu_ref(g, a.m).clamp(max=a.limit) * u.float().clamp(-a.limit, a.limit)


def _mxfp4(a):
    """The dequantized MXFP4 a of the TRT-LLM quantizer."""
    codes, sf = mxfp4_quantize(a.bfloat16(), sfLayout=SfLayout.layout_linear)
    return _dq_mx(codes.view(torch.uint8), sf.view(torch.uint8).reshape(len(a), -1))


def _nvfp4_view(backend, m, activation, scales):
    """The NVFP4 records view of m, with the input global scales of W4A4."""
    sf1, sf2 = (m[k].view(torch.float8_e4m3fn) for k in ("w1_sf", "w2_sf"))
    view = backend.prepare_weights(
        m["w1"], sf1, m["w1_g"], m["w2"], sf2, m["w2_g"], num_local_experts=E,
        hidden_size=H, intermediate_size=I, activation=activation,
    )  # fmt: skip
    if scales:
        view.update(w1_input_global_scale=scales[0], w2_input_global_scale=scales[1])
    return view


@pytest.mark.parametrize(
    "case",
    CASES,
    ids=lambda c: f"{c[0].name}x{c[1].name}{'-pt' * c[2]}-{type(c[3]).__name__}",
)
@pytest.mark.parametrize("tokens", [1, 37])
def test_records_unified(case, tokens):
    weight, act_format, per_token, activation = case
    torch.manual_seed(0)
    x, ids, weights = _inputs(tokens)
    xs, extra, scales = None, {}, None
    xr, gemm2_input = x.float(), lambda a: a.float()
    if weight is NV:
        m, key = _model(True), "records_nvfp4"
        w4a16 = act_format is BF16
        backend = api.RecordsNvfp4Bf16Config() if w4a16 else api.RecordsNvfp4Config()
        if per_token:  # NVFP4 codes under token scales, the input global scales unread
            (x, xs, pt, xr), gemm2_input = _quant_pt(x), lambda a: _quant_pt(a)[3]
            extra = {"per_token_scale": pt}
        elif w4a16:  # the routing weights in BF16, as TRT-LLM's unpacked
            weights = weights.bfloat16()
            extra = {"routing_input_mode": fm.RoutingInputMode.UnpackedPrecomputed}
        else:  # BF16 input under the input global scales
            scales = _a12(x)
            xr, gemm2_input = _quant(x, scales[0])[2], lambda a: _quant(a, scales[1])[2]
        view = _nvfp4_view(backend, m, activation, scales)
    else:
        m, backend = _model(True, mx=True), api.RecordsMxfp4Config()
        key = "records_mxfp4"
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
    # Tactics take GEMM1's output in FP32 or BF16 into GEMM2's quantized input, and the
    # codes that this flips cost up to 7e-2 under MXFP4's E8M0 scales: the closer reference.
    refs = [
        _reference(
            m, xr, ids, weights, gemm2_input, lambda g, u: _act(g, u, activation), b
        )
        for b in (True, False)
    ]
    _close(out, min(refs, key=lambda r: (out.float() - r).norm()))
    # The default backends hold the records ones; the pack, their view only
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
