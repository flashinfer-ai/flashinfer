# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""GPU (SM100): the cutedsl decode backend against the pure-torch reference of the whole fused chain, at the
Qwen3.8-27B (48 V heads) and Qwen3.6-35B-A3B (32 V heads) geometries, with both conv pool layouts, both input forms
(``hidden`` + ``ba_weight``: the BA-projection kernel; ``ba``: the ba-input kernel), both output types (one call writes
either the BF16 normed value or its FP8 quantization) and both output gates (SiLU(z), sigmoid(z)); and the ba-input
kernel's small-row paths (direct state, pair tiles: rows 1-4 at 35B, 1-3 at 27B on a 148-SM B200): which path each row count
takes, and pair tiles against direct state on one CTA.

Tolerances are the FROST decode test's: FP8 bytes agree on more than 99.9% of the live outputs, the BF16 normed value
within 2^-6 relative + 1e-3, the conv state bitwise, written SSM slots within 1e-4 of the FP64 recurrence and every
other slot untouched; padding rows are zero; the FP8 output of one call equals the static quantization of the BF16
value another call on the same inputs wrote, bitwise.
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
# 1-4: one unit per claim (q / k history tickets; the ba-input kernel: pair tiles or direct state, see
# test_small_row_paths); 8, 16, 64, 128: item claims; 32: item claims and, on a 148-SM B200, a last round of one-unit
# claims
ROWS = [1, 2, 3, 4, 8, 16, 32, 64, 128]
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


def _outputs(geometry, rows, dev):
    """An FP8 and a BF16 output, for two calls."""
    shape = (rows, geometry["num_v_heads"], geometry["head_v_dim"])
    return (
        torch.empty(shape, dtype=torch.float8_e4m3fn, device=dev),
        torch.empty(shape, dtype=torch.bfloat16, device=dev),
    )


def _run_both(case, ba_input, g, rows, device, run):
    """Two calls on the same inputs, one per output type: ``run(tensors, out)`` -> its return value. Returns
    ``(q, y, (ssm, conv) of the FP8 call, (ssm, conv) of the BF16 call)``."""
    q, y = _outputs(g, rows, device)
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
@pytest.mark.parametrize("rows", ROWS)
@pytest.mark.parametrize("model", list(GEOMETRIES))
def test_decode_matches_reference(device, model, rows, conv_dim_first, ba_input):
    g = GEOMETRIES[model]
    case = make_case(
        rows,
        1,
        seed=rows,
        device=device,
        form="decode",
        conv_dim_first=conv_dim_first,
        g=g,
    )
    _check(case, *_run_both(case, ba_input, g, rows, device, _decode(g)))


@BA_INPUT
@pytest.mark.parametrize(
    "rows", [1, 4, 32], ids=["pair_tiles", "unit_claims", "mixed_claims"]
)
@pytest.mark.parametrize("model", list(GEOMETRIES))
def test_decode_sigmoid_gate(device, model, rows, ba_input):
    """Qwen4's output gate: y = bf16(core inv_rms w sigmoid(z))."""
    g = GEOMETRIES[model]
    case = make_case(rows, 1, seed=200 + rows, device=device, form="decode", g=g)
    _check(
        case,
        *_run_both(case, ba_input, g, rows, device, _decode(g, "sigmoid")),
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
    "rows", [1, 4, 32], ids=["pair_tiles", "unit_claims", "mixed_claims"]
)
@pytest.mark.parametrize("model", list(GEOMETRIES))
def test_decode_cuda_graph_replay_matches_eager(device, model, rows, ba_input):
    """Eager then graph replay, per output type: the q / k history tickets are back to 0 after every launch."""
    g = GEOMETRIES[model]
    case = make_case(rows, 1, seed=11, device=device, form="decode", g=g)
    plan = prepare_qwen_3_5_gdn_block(
        "decode",
        geometry=Qwen35GdnGeometry(**g),
        device=device,
        requests=rows,
        backend=BACKEND,
        ba_input=ba_input,
    )
    eager = _run_both(
        case, ba_input, g, rows, device, lambda t, out: plan.run(**t, out=out)
    )

    def captured(tensors, out):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            plan.run(**tensors, out=out)
        graph.replay()
        return out

    replayed = _run_both(case, ba_input, g, rows, device, captured)
    assert torch.equal(eager[0].view(torch.uint8), replayed[0].view(torch.uint8))
    assert torch.equal(eager[1], replayed[1])
    for a, b in zip(eager[2] + eager[3], replayed[2] + replayed[3], strict=True):
        assert torch.equal(a, b)
    _check(case, *replayed)


_KERNELS: dict = {}


def _host(device, model, ba_input, pair_tiles=True):
    """One host object per (model, kernel, pair tiles), so each compiles once for the whole module."""
    from flashinfer.experimental.qwen_3_5_gdn_block.backends.cutedsl import gdn

    key = (model, ba_input, pair_tiles)
    if key not in _KERNELS:
        g = Qwen35GdnGeometry(**GEOMETRIES[model])
        if ba_input:
            _KERNELS[key] = gdn.CuteDslGdnBaInput(
                device, g.norm_eps, g.num_v_heads, pair_tiles=pair_tiles
            )
        else:
            _KERNELS[key] = gdn.CuteDslGdn(device, g.norm_eps, g.num_v_heads, g.d_model)
    return _KERNELS[key]


def _run_host(kernel, case, ba_operands, out_scale, out):
    """Compile (once per binding) and run a host object on clones of the case's pools; returns (ssm, conv)."""
    ssm, conv = case.ssm_state.clone(), case.conv_state.clone()
    args = (
        case.qkv,
        case.z,
        *ba_operands,
        conv,
        case.conv_weight,
        ssm,
        case.state_indices,
        case.A_log,
        case.dt_bias,
        case.norm_weight,
        out_scale,
        out,
    )
    kernel.compile(*args)
    kernel(*args)
    return ssm, conv


@pytest.mark.parametrize("model", list(GEOMETRIES))
def test_small_row_paths(device, model):
    """The ba-input kernel's path per row count on a 148-SM B200: pair tiles while two CTAs per unit fit (35B: 1-2
    rows, 27B: 1), direct state while one does (35B: 3-4, 27B: 2-3), the state ring above; the BA-projection kernel
    always the state ring."""
    if torch.cuda.get_device_properties(device).multi_processor_count != 148:
        pytest.skip("the row-count limits below are for 148 SMs")
    pair_rows, direct_rows = {"35b": ({1, 2}, {1, 2, 3, 4}), "27b": ({1}, {1, 2, 3})}[
        model
    ]
    ba_input_kernel = _host(device, model, True)
    projection_kernel = _host(device, model, False)
    for rows in range(1, 9):
        assert ba_input_kernel.pair(rows) == (rows in pair_rows), rows
        assert ba_input_kernel.direct(rows) == (rows in direct_rows), rows
        assert not projection_kernel.direct(rows) and not projection_kernel.pair(rows)


@pytest.mark.parametrize("rows", [1, 2])
@pytest.mark.parametrize("model", list(GEOMETRIES))
def test_pair_tiles_match_one_cta(device, model, rows):
    """Pair tiles against direct state on one CTA (the ba-input kernel with pair tiles off), per output type: the SSM
    and conv pools bit for bit; the outputs within one BF16 ulp (FP8: >99.9% of the bytes), since the pair's norm adds
    its two 64-output halves' sums of squares where one CTA sums all 128 outputs in one butterfly."""
    g = GEOMETRIES[model]
    pair_kernel = _host(device, model, True)
    if not pair_kernel.pair(rows):
        pytest.skip(f"{rows} rows do not take pair tiles at {model} on this GPU")
    case = make_case(rows, 1, seed=300 + rows, device=device, form="decode", g=g)
    ba = (ba_projection(case),)
    results = []
    for kernel in (pair_kernel, _host(device, model, True, pair_tiles=False)):
        q, y = _outputs(g, rows, device)
        states = [
            _run_host(kernel, case, ba, out_scale, out)
            for out_scale, out in ((case.out_scale, q), (None, y))
        ]
        results.append((q, y, states))
    torch.cuda.synchronize()
    (pair_q, pair_y, pair_states), (one_q, one_y, one_states) = results
    for (pair_ssm, pair_conv), (one_ssm, one_conv) in zip(
        pair_states, one_states, strict=True
    ):
        assert torch.equal(pair_ssm.view(torch.int32), one_ssm.view(torch.int32))
        assert torch.equal(pair_conv.view(torch.int16), one_conv.view(torch.int16))
    diff = (pair_y.float() - one_y.float()).abs()
    assert not (diff > one_y.float().abs() * 2**-7).any(), float(diff.max())
    assert same_bytes(pair_q, one_q) > 0.999
