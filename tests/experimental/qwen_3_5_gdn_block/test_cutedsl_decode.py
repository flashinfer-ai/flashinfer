# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""GPU (SM100): the cutedsl decode backend against the pure-torch reference of the whole fused chain, at the
Qwen3.8-27B (48 V heads) and Qwen3.6-35B-A3B (32 V heads) geometries, with both conv pool layouts, both input forms
(``hidden`` + ``ba_weight``: the BA-projection kernel; ``ba``: the ba-input kernel), both output types (one call writes
either the BF16 normed value or its FP8 quantization) and both output gates (SiLU(z), sigmoid(z)); and the ba-input
kernel's path per batch size (the BS 1-2 and BS 3-4 optimizations: BS 1-4 at 35B, 1-3 at 27B on a 148-SM B200).

Tolerances are the FROST decode test's: FP8 bytes agree on more than 99.9% of the live outputs, the BF16 normed value
within 2^-6 relative + 1e-3, the conv state bitwise, written SSM slots within 1e-4 of the FP64 recurrence and every
other slot untouched; padding tokens' outputs are zero; the FP8 output of one call equals the static quantization of the
BF16 value another call on the same inputs wrote, bitwise.
"""

import pytest
import torch

from flashinfer.qwen_3_5_gdn_block import (
    Qwen35GdnGeometry,
    prepare_qwen_3_5_gdn_block,
    qwen_3_5_gdn_block_decode,
    qwen_3_5_gdn_block_support,
)
from tests.experimental.qwen_3_5_gdn_block.reference import (
    QWEN36_35B_A3B,
    QWEN38_27B,
    ba_projection,
    make_case,
    quant_fp8,
    reference,
    same_bytes,
)

BACKEND = "cutedsl"
GEOMETRIES = {"27b": QWEN38_27B, "35b": QWEN36_35B_A3B}
# BS 1-4: one (token, v_head) per claim (q / k history tickets; the ba-input kernel: the BS 1-2 or BS 3-4
# optimization, see test_small_batch_paths); 8, 16, 64, 128: whole (token, qk_head) claims; 32: whole (token, qk_head)
# claims and, on a 148-SM B200, a last round of single (token, v_head) claims
BATCH_SIZES = [1, 2, 3, 4, 8, 16, 32, 64, 128]
# input form: hidden + ba_weight (False) or b and a precomputed in ba (True)
BA_INPUT = pytest.mark.parametrize("ba_input", [False, True], ids=["hidden", "ba"])


@pytest.fixture
def device():
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA device (SM100)")
    dev = torch.device("cuda", torch.cuda.current_device())
    if torch.cuda.get_device_capability(dev) != (10, 0):
        pytest.skip("requires sm_100 (cc 10.0)")
    sup = qwen_3_5_gdn_block_support(
        dev, Qwen35GdnGeometry(**QWEN38_27B), "decode", backend=BACKEND
    )
    if not sup.served:
        pytest.skip(f"cutedsl is not served here: {sup.reason}")
    return dev


def _tensors(case, ssm, conv, ba_input=False, out_scale=True):
    ba_operands = (
        dict(hidden=None, ba_weight=None, ba=ba_projection(case))
        if ba_input
        else dict(hidden=case.hidden, ba_weight=case.ba_weight)
    )
    return dict(
        qkv=case.qkv,
        z=case.z,
        **ba_operands,
        A_log=case.A_log,
        dt_bias=case.dt_bias,
        ssm_state=ssm,
        state_indices=case.state_indices,
        norm_weight=case.norm_weight,
        out_scale=case.out_scale if out_scale else None,
        conv_state=conv,
        conv_weight=case.conv_weight,
    )


def _outputs(geometry, batch_size, dev):
    """An FP8 and a BF16 output, for two calls."""
    shape = (batch_size, geometry["num_v_heads"], geometry["head_v_dim"])
    return (
        torch.empty(shape, dtype=torch.float8_e4m3fn, device=dev),
        torch.empty(shape, dtype=torch.bfloat16, device=dev),
    )


def _run_both(case, ba_input, g, batch_size, device, run):
    """Two calls on the same inputs, one per output type: ``run(tensors, out)`` -> its return value. Returns
    ``(q, y, (ssm, conv) of the FP8 call, (ssm, conv) of the BF16 call)``."""
    q, y = _outputs(g, batch_size, device)
    states = []
    for out in (q, y):
        ssm, conv = case.ssm_state.clone(), case.conv_state.clone()
        tensors = _tensors(case, ssm, conv, ba_input, out_scale=out is q)
        assert run(tensors, out) is out
        states.append((ssm, conv))
    torch.cuda.synchronize()
    return q, y, states[0], states[1]


def _check(case, q, y, fp8_states, bf16_states, output_gate="silu"):
    ref_y, ref_q, ref_ssm, ref_conv, live = reference(case, "decode", output_gate)
    diff = (y.float() - ref_y.float()).abs()
    bad = diff > ref_y.float().abs() * 2**-6 + 1e-3
    assert not bad.any(), (int(bad.sum()), float(diff.max()))
    assert same_bytes(q[live], ref_q[live]) > 0.999
    assert torch.equal(
        q.view(torch.uint8), quant_fp8(y, case.out_scale).view(torch.uint8)
    )
    assert not q[~live].view(torch.uint8).any() and not y[~live].any()
    written = torch.zeros(case.ssm_state.shape[0], dtype=torch.bool, device=y.device)
    written[case.state_indices[case.state_indices > 0].long()] = True
    for ssm, conv in (fp8_states, bf16_states):
        assert torch.equal(conv, ref_conv)
        assert torch.equal(ssm[~written], case.ssm_state[~written])
        err = float((ssm[written] - ref_ssm[written]).abs().max())
        assert err < 1e-4, err


def _decode(g, output_gate="silu"):
    geometry = Qwen35GdnGeometry(**g, output_gate=output_gate)
    return lambda tensors, out: qwen_3_5_gdn_block_decode(
        **tensors, geometry=geometry, out=out, backend=BACKEND
    )


@BA_INPUT
@pytest.mark.parametrize(
    "conv_dim_first", [False, True], ids=["channel_last", "dim_first"]
)
@pytest.mark.parametrize("batch_size", BATCH_SIZES)
@pytest.mark.parametrize("model", list(GEOMETRIES))
def test_decode_matches_reference(device, model, batch_size, conv_dim_first, ba_input):
    g = GEOMETRIES[model]
    case = make_case(
        batch_size,
        1,
        seed=batch_size,
        device=device,
        form="decode",
        conv_dim_first=conv_dim_first,
        g=g,
    )
    _check(case, *_run_both(case, ba_input, g, batch_size, device, _decode(g)))


@BA_INPUT
@pytest.mark.parametrize(
    "batch_size",
    [1, 4, 32],
    ids=["bs1", "bs4", "bs32"],
)
@pytest.mark.parametrize("model", list(GEOMETRIES))
def test_decode_sigmoid_gate(device, model, batch_size, ba_input):
    """Qwen4's output gate: y = bf16(core inv_rms w sigmoid(z))."""
    g = GEOMETRIES[model]
    case = make_case(
        batch_size, 1, seed=200 + batch_size, device=device, form="decode", g=g
    )
    _check(
        case,
        *_run_both(case, ba_input, g, batch_size, device, _decode(g, "sigmoid")),
        output_gate="sigmoid",
    )


@BA_INPUT
@pytest.mark.parametrize("model", list(GEOMETRIES))
def test_decode_fp32_params_plan_output(device, model, ba_input):
    """FP32 dt_bias and norm weight (another plan), no out: the plan's own FP8 output."""
    g = GEOMETRIES[model]
    case = make_case(
        4,
        1,
        seed=7,
        device=device,
        form="decode",
        param_dtypes=(torch.float32, torch.float32, torch.float32),
        g=g,
    )
    ssm, conv = case.ssm_state.clone(), case.conv_state.clone()
    q = qwen_3_5_gdn_block_decode(
        **_tensors(case, ssm, conv, ba_input),
        geometry=Qwen35GdnGeometry(**g),
        backend=BACKEND,
    )
    torch.cuda.synchronize()
    assert q.dtype == torch.float8_e4m3fn
    ref_y, ref_q, ref_ssm, ref_conv, live = reference(case, "decode")
    assert same_bytes(q[live], ref_q[live]) > 0.999
    assert not q[~live].view(torch.uint8).any()
    assert torch.equal(conv, ref_conv)


@BA_INPUT
@pytest.mark.parametrize(
    "batch_size",
    [1, 4, 32],
    ids=["bs1", "bs4", "bs32"],
)
@pytest.mark.parametrize("model", list(GEOMETRIES))
def test_decode_cuda_graph_replay_matches_eager(device, model, batch_size, ba_input):
    """Eager then graph replay, per output type: the q / k history tickets are back to 0 after every launch."""
    g = GEOMETRIES[model]
    case = make_case(batch_size, 1, seed=11, device=device, form="decode", g=g)
    plan = prepare_qwen_3_5_gdn_block(
        "decode",
        geometry=Qwen35GdnGeometry(**g),
        device=device,
        requests=batch_size,
        backend=BACKEND,
        ba_input=ba_input,
    )
    eager = _run_both(
        case, ba_input, g, batch_size, device, lambda t, out: plan.run(**t, out=out)
    )

    def captured(tensors, out):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            plan.run(**tensors, out=out)
        graph.replay()
        return out

    replayed = _run_both(case, ba_input, g, batch_size, device, captured)
    assert torch.equal(eager[0].view(torch.uint8), replayed[0].view(torch.uint8))
    assert torch.equal(eager[1], replayed[1])
    for a, b in zip(eager[2] + eager[3], replayed[2] + replayed[3], strict=True):
        assert torch.equal(a, b)
    _check(case, *replayed)


_KERNELS: dict = {}


def _host(device, model, ba_input):
    """One host object per (model, kernel)."""
    from flashinfer.experimental.qwen_3_5_gdn_block.backends.cutedsl import gdn

    key = (model, ba_input)
    if key not in _KERNELS:
        g = Qwen35GdnGeometry(**GEOMETRIES[model])
        if ba_input:
            _KERNELS[key] = gdn.CuteDslGdnBaInput(device, g.norm_eps, g.num_v_heads)
        else:
            _KERNELS[key] = gdn.CuteDslGdn(device, g.norm_eps, g.num_v_heads, g.d_model)
    return _KERNELS[key]


@pytest.mark.parametrize("model", list(GEOMETRIES))
def test_small_batch_paths(device, model):
    """The ba-input kernel's path per batch size on a 148-SM B200: pair tiles (the BS 1-2 optimization) while two CTAs
    per (token, v_head) fit (35B: BS 1-2, 27B: BS 1), direct state (the BS 3-4 optimization) while one does (35B: BS
    3-4, 27B: BS 2-3), the state ring above; the BA-projection kernel always the state ring."""
    if torch.cuda.get_device_properties(device).multi_processor_count != 148:
        pytest.skip("the batch-size limits below are for 148 SMs")
    pair_sizes, direct_sizes = {"35b": ({1, 2}, {1, 2, 3, 4}), "27b": ({1}, {1, 2, 3})}[
        model
    ]
    ba_input_kernel = _host(device, model, True)
    projection_kernel = _host(device, model, False)
    for batch_size in range(1, 9):
        assert ba_input_kernel.pair(batch_size) == (batch_size in pair_sizes), (
            batch_size
        )
        assert ba_input_kernel.direct(batch_size) == (batch_size in direct_sizes), (
            batch_size
        )
        assert not projection_kernel.direct(batch_size)
        assert not projection_kernel.pair(batch_size)
