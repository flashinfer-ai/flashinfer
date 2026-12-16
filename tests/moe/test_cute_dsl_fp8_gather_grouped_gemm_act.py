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

Tests for the SM90 FP8 MoE GEMM1 (gather grouped GEMM + gated activation + per-row
FP8 quantization of the output).
"""

import importlib

import pytest
import torch

from flashinfer.cute_dsl.utils import is_cute_dsl_available
from flashinfer.tllm_enums import ActivationType
from flashinfer.utils import get_compute_capability

cute_dsl_available = pytest.mark.skipif(
    not is_cute_dsl_available(), reason="Requires cute-dsl (nvidia-cutlass-dsl)"
)


def is_sm90():
    if not torch.cuda.is_available():
        return False
    return get_compute_capability(torch.device("cuda"))[0] == 9


sm90_required = pytest.mark.skipif(not is_sm90(), reason="Requires SM90 (Hopper) GPU")

OP_MODULE = (
    "flashinfer.fused_moe.cute_dsl.sm90_fp8_contiguous_gather_grouped_gemm_act_fusion"
)
TILE_M = 128
FP8 = torch.float8_e4m3fn
FP8_MAX = 448.0
SCALE_FLOOR = 1.0 / (FP8_MAX * 512.0)
# The kernel's floor, 1 / (448 * 512) divided in FP32 with round-to-nearest.
SCALE_FLOOR_FP32 = (
    torch.tensor(1.0, dtype=torch.float32)
    / torch.tensor(FP8_MAX * 512.0, dtype=torch.float32)
).item()
# Dequantized a2 vs the FP32 h: the E4M3 rounding of a2 (about 2^-4 relative per
# element) dominates. Measured on H100 over the parametrized shapes, three seeds each:
# at most 0.026 over all rows and 0.036 for a single row above the scale floor.
MAX_REL_L2 = 4e-2
ROW_MAX_REL_L2 = 5e-2
# a2_scale vs max|bf16(h_ref)| / 448: Hopper's fast FP8 accumulation (no periodic
# promotion) moves single outputs by up to about 2 % at H = 1024 (torch._scaled_mm with
# use_fast_accum=True deviates alike), plus BF16 steps. Measured at most 0.8 % on H100.
SCALE_RTOL = 3e-2
# The chain's BF16 output, element-wise: measured within 0.0072 * (1 + |ref|) on H100
# (three seeds).
CHAIN_ATOL = CHAIN_RTOL = 2e-2
# Element-wise errors cannot tell the reference apart from one without the per-row FP8
# requantization of h (0.0074), so the chain also checks the relative L2 error: measured
# at most 0.0098, against at least 0.024 without the requantization.
CHAIN_MAX_REL_L2 = 1.5e-2
# Written to the expert and row-limit entries of inactive tiles.
INACTIVE_TILE_POISON = 2**30
GEGLU_TANH = ActivationType.GegluTanh.value
SWIGLU = ActivationType.Swiglu.value
# A case without an "activation_type" entry calls the op without the argument (its
# default, GeGLU-tanh).
both_activations = pytest.mark.parametrize(
    "activation_type",
    [pytest.param(GEGLU_TANH, id="geglu_tanh"), pytest.param(SWIGLU, id="swiglu")],
)


@pytest.fixture(autouse=True)
def _exact_fp32_matmul():
    """FP32 references without TF32 (the previous precision is restored after each
    test)."""
    previous_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    yield
    torch.set_float32_matmul_precision(previous_precision)


def _op():
    return importlib.import_module(
        OP_MODULE
    ).sm90_fp8_contiguous_gather_grouped_gemm_act_fusion


def _quantize_per_token(x):
    """Per-token FP8: scale = max(amax / 448, 1 / (448 * 512)), x8 = e4m3(x / scale),
    computed independently."""
    amax = x.float().abs().amax(dim=1)
    scale = torch.clamp(amax / FP8_MAX, min=SCALE_FLOOR)
    x8 = (x.float() / scale[:, None]).clamp(-FP8_MAX, FP8_MAX).to(FP8)
    return x8.contiguous(), scale.contiguous()


def _interleave_up_gate(w):
    """Rows [gate; up] along dim 1 -> [up 0:32, gate 0:32, up 32:64, ...] (the kernel's
    weight and scale order), with the BF16 GEMM1's helper."""
    from flashinfer.fused_moe.cute_dsl.sm90_contiguous_gather_grouped_gemm_act_fusion import (
        interleave_up_gate_sm90,
    )

    if w.dtype == FP8:
        return interleave_up_gate_sm90(w.view(torch.uint8)).view(FP8)
    if w.dim() == 2:  # per-row scales [E, 2I]
        return interleave_up_gate_sm90(w[..., None])[..., 0]
    return interleave_up_gate_sm90(w)


def _gelu_tanh(g):
    return 0.5 * g * (1 + torch.tanh(0.7978845608028654 * (g + 0.044715 * g**3)))


def _silu(g):
    return g * torch.sigmoid(g)


def _activation(case):
    """The reference activation of a case."""
    return _silu if case.get("activation_type", GEGLU_TANH) == SWIGLU else _gelu_tanh


def _route(ids, weights, num_experts, top_k):
    """moe_sort's maps for ``ids``, with hostile values in the entries the op may read but
    must mask out: the token map of padding rows, and the expert and row-limit entries of
    inactive tiles (moe_sort leaves those uninitialized). Returns the maps and the valid
    rows."""
    from flashinfer.fused_moe.cute_dsl.moe_utils import moe_sort

    t2e, t2lim, _, p2e, _, nvt = moe_sort(
        ids,
        weights,
        num_experts=num_experts,
        top_k=top_k,
        local_expert_offset=0,
        num_local_experts=num_experts,
        tile_tokens_dim=TILE_M,
    )
    n_active = int(nvt.item())
    permuted_m = t2e.numel() * TILE_M
    rows = torch.arange(permuted_m, device="cuda")
    tile = rows // TILE_M
    valid = (tile < n_active) & (rows < t2lim.long()[tile.clamp(max=t2e.numel() - 1)])
    t2e, t2lim, p2e = t2e.clone(), t2lim.clone(), p2e.clone()
    t2e[n_active:] = INACTIVE_TILE_POISON
    t2lim[n_active:] = INACTIVE_TILE_POISON
    p2e[~valid] = torch.randint(
        -(2**31), 2**31 - 1, (int((~valid).sum()),), device="cuda"
    ).int()
    return (t2e, t2lim, p2e, nvt), valid


def _build_case(
    num_tokens,
    hidden,
    inter,
    num_experts,
    top_k,
    seed=0,
    x=None,
    ids=None,
    activation_type=None,
):
    """Route with moe_sort (random routing, or the expert ``ids`` given) and build FP8
    inputs; see ``_route`` for the poisoned map entries. ``activation_type`` is passed
    to the op when given."""
    torch.manual_seed(seed)
    if x is None:
        x = torch.randn(num_tokens, hidden, device="cuda") * 1.5
    x8, x_scale = _quantize_per_token(x.to(torch.bfloat16))
    w_gate_up = (
        (torch.randn(num_experts, 2 * inter, hidden, device="cuda") * 2)
        .clamp_(-8, 8)
        .to(FP8)
    )
    s_gate_up = torch.rand(num_experts, 2 * inter, device="cuda") * 0.002 + 0.002
    if ids is None:
        ids = (
            torch.rand(num_tokens, num_experts, device="cuda")
            .topk(top_k, dim=1)
            .indices.int()
        )
    weights = torch.rand(num_tokens, top_k, device="cuda")
    maps, valid = _route(ids, weights, num_experts, top_k)
    case = dict(
        x8=x8,
        x_scale=x_scale,
        w1=_interleave_up_gate(w_gate_up),
        w1_scale=_interleave_up_gate(s_gate_up),
        w_gate_up=w_gate_up,
        s_gate_up=s_gate_up,
        maps=maps,
        ids=ids,
        weights=weights,
        valid=valid,
        top_k=top_k,
        inter=inter,
    )
    if activation_type is not None:
        case["activation_type"] = activation_type
    return case


def _run(case, a2=None, a2_scale=None):
    permuted_m, inter = case["maps"][2].numel(), case["inter"]
    if a2 is None:  # garbage-filled, on the inputs' device: every row must be written
        device = case["x8"].device
        a2 = torch.full(
            (permuted_m, inter), 0x7F, dtype=torch.uint8, device=device
        ).view(FP8)
        a2_scale = torch.full((permuted_m,), float("nan"), device=device)
    activation = {}
    if "activation_type" in case:
        activation["activation_type"] = case["activation_type"]
    _op()(
        case["x8"],
        case["x_scale"],
        case["w1"],
        case["w1_scale"],
        *case["maps"],
        a2,
        a2_scale,
        topk=case["top_k"],
        **activation,
    )
    return a2, a2_scale


def _reference(case):
    """FP32 h of the valid rows from the un-interleaved [gate; up] weights, and the
    expected per-row scale."""
    t2e, _, p2e, _ = case["maps"]
    inter, top_k = case["inter"], case["top_k"]
    h = torch.zeros(p2e.numel(), inter, device="cuda")
    rows = case["valid"].nonzero().flatten()
    expert = t2e.long()[rows // TILE_M]
    token = p2e.long()[rows] // top_k
    for e in torch.unique(expert).tolist():
        r, t = rows[expert == e], token[expert == e]
        xa = case["x8"][t].float() * case["x_scale"][t, None]
        w = case["w_gate_up"][e].float() * case["s_gate_up"][e][:, None]
        v = xa @ w.T
        h[r] = _activation(case)(v[:, :inter]) * v[:, inter:]
    amax = h.to(torch.bfloat16).float().abs().amax(dim=1)
    scale = torch.where(
        case["valid"], torch.clamp(amax / FP8_MAX, min=SCALE_FLOOR), 0.0
    )
    return h, scale


def _rel_l2(out, ref):
    denom = ref.norm().item()
    err = (out.float() - ref).norm().item()
    return err / denom if denom > 0 else err


def _check(case, a2, a2_scale):
    h_ref, scale_ref = _reference(case)
    valid = case["valid"]
    deq = a2.float() * a2_scale[:, None]
    assert _rel_l2(deq[valid], h_ref[valid]) <= MAX_REL_L2
    # Row by row, so a few wrong rows cannot hide in the global norm; the rows are
    # selected by the reference scale, so a wrong scale cannot exempt a row.
    above = valid & (scale_ref > SCALE_FLOOR_FP32)
    if above.any():
        row_err = (deq[above] - h_ref[above]).norm(dim=1) / h_ref[above].norm(dim=1)
        assert row_err.max().item() <= ROW_MAX_REL_L2
    # Rows at the floor hold |h| <= 448 x the floor: an absolute bound of the E4M3 half
    # step there (16 x the floor) plus the accumulation and BF16 error of h.
    at_floor = valid & (scale_ref <= SCALE_FLOOR_FP32)
    if at_floor.any():
        floor_err = (deq[at_floor] - h_ref[at_floor]).abs().max().item()
        assert floor_err <= 32 * SCALE_FLOOR_FP32
    # the largest |h| of every row the op scaled above the floor maps to 448
    produced = valid & (a2_scale > SCALE_FLOOR_FP32)
    if produced.any():
        assert (a2[produced].float().abs().amax(dim=1) == FP8_MAX).all()
    assert torch.allclose(a2_scale[valid], scale_ref[valid], rtol=SCALE_RTOL, atol=0.0)
    assert (a2.view(torch.uint8)[~valid] == 0).all()
    assert (a2_scale[~valid] == 0).all()


@cute_dsl_available
@sm90_required
@pytest.mark.parametrize(
    "num_tokens,hidden,inter,num_experts,top_k",
    [
        pytest.param(257, 1040, 352, 8, 2, id="k_tail_n_tail192"),
        pytest.param(300, 1024, 32, 4, 2, id="narrow_n_only"),
        pytest.param(300, 1024, 416, 4, 2, id="n_tail64"),
        pytest.param(300, 1024, 448, 4, 2, id="n_tail128"),
        pytest.param(512, 2048, 768, 16, 4, id="one_warp_per_row"),
        pytest.param(200, 1024, 2048, 4, 2, id="multi_warp_rows"),
        pytest.param(1000, 512, 256, 64, 8, id="many_experts_full_n"),
        pytest.param(1, 1024, 352, 8, 2, id="single_token"),
        pytest.param(300, 1024, 352, 1, 1, id="single_expert"),
    ],
)
@both_activations
def test_matches_reference(
    num_tokens, hidden, inter, num_experts, top_k, activation_type
):
    case = _build_case(
        num_tokens, hidden, inter, num_experts, top_k, activation_type=activation_type
    )
    _check(case, *_run(case))


@cute_dsl_available
@sm90_required
def test_activation_types_give_different_results():
    """The tolerance of _check tells the two activations apart: each result fails the
    other activation's reference."""
    torch.manual_seed(0)
    # Gates of order 1, where the two activations differ by tens of percent.
    x = torch.randn(300, 1024, device="cuda") * 6
    for activation_type, other in ((GEGLU_TANH, SWIGLU), (SWIGLU, GEGLU_TANH)):
        case = _build_case(300, 1024, 352, 8, 2, x=x, activation_type=activation_type)
        a2, a2_scale = _run(case)
        _check(case, a2, a2_scale)
        h_other, _ = _reference(dict(case, activation_type=other))
        valid = case["valid"]
        deq = a2.float() * a2_scale[:, None]
        assert _rel_l2(deq[valid], h_other[valid]) > 2 * MAX_REL_L2


@cute_dsl_available
@sm90_required
def test_swiglu_h_for_negative_and_large_gates(monkeypatch):
    """The BF16 workspace h of SwiGLU against exact gates and ups: one nonzero x element
    per token and weights that are short binary fractions make gate and up exact in
    FP32. Rows: small negative gates, large negative gates down to -96 (exp(-g)
    overflows below about -88.7; the exact |h| is below 1e-36 there), gates of both
    signs around 0, and large gates of both signs."""
    module = importlib.import_module(OP_MODULE)
    captured = {}
    run_fc1 = module._run_fc1

    def capturing_run_fc1(*args):
        captured["h"] = args[-1]
        return run_fc1(*args)

    monkeypatch.setattr(module, "_run_fc1", capturing_run_fc1)
    num_tokens, hidden, inter = 4, 1024, 128
    col = torch.arange(inter, device="cuda")
    gate = torch.stack(
        [
            -0.25 * (1 + col % 16),
            -8.0 * (1 + col % 12),
            0.5 * (col % 16 - 8),
            torch.where(col % 2 == 0, 1.0, -1.0) * 8.0 * (1 + col % 8),
        ]
    )
    up = torch.where(col % 3 == 0, -1.0, 1.0) * (1 + (col % 8) / 8)
    w_gate_up = torch.zeros(1, 2 * inter, hidden, device="cuda")
    w_gate_up[0, :inter, :num_tokens] = gate.T
    w_gate_up[0, inter:, :num_tokens] = up[:, None]
    w_gate_up = w_gate_up.to(FP8)
    assert torch.equal(w_gate_up[0, :inter, :num_tokens].float(), gate.T)
    s_gate_up = torch.ones(1, 2 * inter, device="cuda")
    x8 = torch.zeros(num_tokens, hidden, device="cuda")
    x8[torch.arange(num_tokens), torch.arange(num_tokens)] = 1.0
    ids = torch.zeros(num_tokens, 1, dtype=torch.int32, device="cuda")
    weights = torch.ones(num_tokens, 1, device="cuda")
    maps, valid = _route(ids, weights, 1, 1)
    case = dict(
        x8=x8.to(FP8),
        x_scale=torch.ones(num_tokens, device="cuda"),
        w1=_interleave_up_gate(w_gate_up),
        w1_scale=_interleave_up_gate(s_gate_up),
        w_gate_up=w_gate_up,
        s_gate_up=s_gate_up,
        maps=maps,
        ids=ids,
        weights=weights,
        valid=valid,
        top_k=1,
        inter=inter,
        activation_type=SWIGLU,
    )
    a2, a2_scale = _run(case)
    torch.cuda.synchronize()
    h = captured["h"].float()
    h_ref = (_silu(gate.double()) * up.double()).float()
    p2e = maps[2].long()
    for t in range(num_tokens):
        (row,) = (valid & (p2e == t)).nonzero().flatten().tolist()
        # One BF16 step is at most 2^-7 of the value; 1e-30 covers the gates whose exact
        # h is far below the smallest FP8 scale.
        bound = 2.0**-6 * h_ref[t].abs() + 1e-30
        assert ((h[row] - h_ref[t]).abs() <= bound).all()
    _check(case, a2, a2_scale)


@cute_dsl_available
@sm90_required
def test_bitwise_reproducible():
    case = _build_case(513, 1024, 352, 16, 4)
    a2, s = _run(case)
    a2b, sb = _run(case)
    assert torch.equal(a2.view(torch.uint8), a2b.view(torch.uint8))
    assert torch.equal(s, sb)


@cute_dsl_available
@sm90_required
def test_zero_and_small_rows_use_the_scale_floor():
    """A token of zeros and a token whose h is nonzero but below 448 times the floor:
    both rows get exactly the floor scale, and the small row's values survive
    quantization."""
    torch.manual_seed(0)
    x = torch.randn(64, 1024, device="cuda")
    x[3] = 0.0
    x[5] *= 0.02
    case = _build_case(64, 1024, 352, 4, 1, x=x)
    a2, a2_scale = _run(case)
    p2e = case["maps"][2].long()
    rows = {}
    for token in (3, 5):
        found = (case["valid"] & (p2e == token)).nonzero().flatten().tolist()
        assert len(found) == 1
        rows[token] = found[0]
        assert a2_scale[rows[token]].item() == SCALE_FLOOR_FP32
    # the zero row quantizes to zeros (of either sign)
    assert (a2[rows[3]].float() == 0).all()
    h_ref, _ = _reference(case)
    small = h_ref[rows[5]]
    assert (
        0 < small.to(torch.bfloat16).float().abs().max().item() < SCALE_FLOOR * FP8_MAX
    )
    deq = a2[rows[5]].float() * a2_scale[rows[5]]
    assert _rel_l2(deq, small) <= MAX_REL_L2
    _check(case, a2, a2_scale)


# E4M3 values r in [1/8, 1] for which 448 r is itself an E4M3 value or lies at least a
# quarter of a step from an E4M3 rounding midpoint (selected offline), so the kernel's
# approximate reciprocal cannot change the code of 448 r.
EXACT_UP_VALUES = (
    0.125,
    0.140625,
    0.15625,
    0.21875,
    0.234375,
    0.25,
    0.28125,
    0.3125,
    0.4375,
    0.46875,
    0.5,
    0.5625,
    0.625,
    0.875,
    0.9375,
    1.0,
)
# Up-row scale of one column whose h, relative to the row maximum, is 0.41095... before
# and 0.41015625 after BF16 rounding: 448 times these lie on either side of the E4M3
# midpoint 184, so the column's code is 176 only if the quotient uses the rounded h
# (192 otherwise), with margins far above the reciprocal's error (selected offline).
BF16_SENSITIVE_UP_SCALE = 0.10273871570825577
BF16_SENSITIVE_COLUMN = 1


@cute_dsl_available
@sm90_required
def test_requantization_matches_exact_codes():
    """An exact case for the BF16 rounding of h and the per-row requantization. Each token
    has one nonzero x element and the weights are short binary fractions, so h is exact
    in FP32, and gates of 32 to 128 saturate tanh (GeGLU-tanh gives gate * up). Every h
    carries a factor (1 + 2^-10) that its BF16 rounding removes: the scale must be
    max|bf16(h)| / 448 exactly (the unrounded maximum gives a 0.1 % larger scale), and
    every E4M3 code of bf16(h) / scale is known. One column's code also depends on
    whether the quotient uses the rounded h."""
    num_tokens, hidden, inter = 8, 1024, 128
    up_values = torch.tensor(EXACT_UP_VALUES, device="cuda")
    col = torch.arange(inter, device="cuda")
    w_gate_up = torch.zeros(1, 2 * inter, hidden, device="cuda")
    s_gate_up = torch.empty(1, 2 * inter, device="cuda")
    s_gate_up[0, :inter] = 16.0
    s_gate_up[0, inter:] = 0.25 + 2.0**-12
    gate = torch.empty(num_tokens, device="cuda")
    for t in range(num_tokens):
        gate_weight = 2.0 ** (1 + t % 3)
        gate[t] = gate_weight * 16.0
        w_gate_up[0, :inter, t] = gate_weight
        sign = torch.where((col + t) % 3 == 0, -1.0, 1.0)
        w_gate_up[0, inter:, t] = sign * up_values[(col + 3 * t) % len(EXACT_UP_VALUES)]
    w_gate_up[0, inter + BF16_SENSITIVE_COLUMN, :num_tokens] = 1.0
    s_gate_up[0, inter + BF16_SENSITIVE_COLUMN] = BF16_SENSITIVE_UP_SCALE
    w_gate_up = w_gate_up.to(FP8)
    x8 = torch.zeros(num_tokens, hidden, device="cuda")
    x8[torch.arange(num_tokens), torch.arange(num_tokens)] = 1.0
    ids = torch.zeros(num_tokens, 1, dtype=torch.int32, device="cuda")
    weights = torch.ones(num_tokens, 1, device="cuda")
    maps, valid = _route(ids, weights, 1, 1)
    case = dict(
        x8=x8.to(FP8),
        x_scale=torch.ones(num_tokens, device="cuda"),
        w1=_interleave_up_gate(w_gate_up),
        w1_scale=_interleave_up_gate(s_gate_up),
        w_gate_up=w_gate_up,
        s_gate_up=s_gate_up,
        maps=maps,
        ids=ids,
        weights=weights,
        valid=valid,
        top_k=1,
        inter=inter,
    )
    a2, a2_scale = _run(case)
    # h is exact in FP32 by construction; the kernel divides in FP32 with
    # round-to-nearest, like the division here.
    up = w_gate_up[0, inter:, :num_tokens].float().T * s_gate_up[0, inter:]
    h = up * gate[:, None]
    h_bf16 = h.to(torch.bfloat16).float()
    expected_scale = h_bf16.abs().amax(dim=1) / FP8_MAX
    assert (expected_scale != h.abs().amax(dim=1) / FP8_MAX).all()
    expected = (h_bf16.double() / expected_scale.double()[:, None]).float().to(FP8)
    unrounded = (h.double() / expected_scale.double()[:, None]).float().to(FP8)
    lane = BF16_SENSITIVE_COLUMN
    assert (expected[:, lane].float() == 176).all()
    assert (unrounded[:, lane].float() == 192).all()
    p2e = maps[2].long()
    for t in range(num_tokens):
        (row,) = (valid & (p2e == t)).nonzero().flatten().tolist()
        assert a2_scale[row].item() == expected_scale[t].item()
        assert torch.equal(a2[row].view(torch.uint8), expected[t].view(torch.uint8))
    _check(case, a2, a2_scale)


@cute_dsl_available
@sm90_required
def test_odd_active_tile_count_with_poisoned_inactive_tiles():
    """Three active tiles: the last (2, 1) cluster's second CTA has no tile of its own,
    and the inactive tile's map entries hold hostile values. Two experts with every
    route on expert 0 leave one of moe_sort's four tiles inactive."""
    ids = torch.zeros(300, 1, dtype=torch.int32, device="cuda")
    case = _build_case(300, 1024, 352, 2, 1, ids=ids)
    t2e, _, _, nvt = case["maps"]
    n_active = int(nvt.item())
    assert n_active == 3 and t2e.numel() == 4
    assert (t2e[n_active:] == INACTIVE_TILE_POISON).all()
    _check(case, *_run(case))


def _empty_case(num_tokens, permuted_m, inter=352, hidden=1024, num_experts=4, top_k=2):
    """Synthetic maps with no active tile (num_non_exiting_tiles = 0)."""
    n_tiles = permuted_m // TILE_M
    maps = (
        torch.zeros(n_tiles, dtype=torch.int32, device="cuda"),
        torch.zeros(n_tiles, dtype=torch.int32, device="cuda"),
        torch.full((permuted_m,), 7, dtype=torch.int32, device="cuda"),
        torch.zeros(1, dtype=torch.int32, device="cuda"),
    )
    x8, x_scale = _quantize_per_token(
        torch.randn(num_tokens, hidden, device="cuda").to(torch.bfloat16)
    )
    w1 = torch.zeros(num_experts, 2 * inter, hidden, device="cuda").to(FP8)
    return dict(
        x8=x8,
        x_scale=x_scale,
        w1=w1,
        w1_scale=torch.ones(num_experts, 2 * inter, device="cuda"),
        maps=maps,
        valid=torch.zeros(permuted_m, dtype=torch.bool, device="cuda"),
        top_k=top_k,
        inter=inter,
    )


@cute_dsl_available
@sm90_required
def test_all_tiles_inactive_gives_zeros():
    a2, a2_scale = _run(_empty_case(64, 4 * TILE_M))
    assert (a2.view(torch.uint8) == 0).all() and (a2_scale == 0).all()


@cute_dsl_available
@sm90_required
def test_empty_problems_launch_nothing(monkeypatch):
    module = importlib.import_module(OP_MODULE)

    def no_launch(*args, **kwargs):
        raise AssertionError("an empty problem must not launch")

    monkeypatch.setattr(module, "_run_fc1", no_launch)
    # no token: every row is padding, outputs are zeroed
    a2, a2_scale = _run(_empty_case(0, 2 * TILE_M))
    assert (a2.view(torch.uint8) == 0).all() and (a2_scale == 0).all()
    # no permuted row
    a2, a2_scale = _run(_empty_case(16, 0))
    assert a2.shape == (0, 352) and a2_scale.shape == (0,)


@cute_dsl_available
@sm90_required
def test_token_count_changes_reuse_the_compiled_kernel(monkeypatch):
    """GEMM1 compiles once for the first token count and is reused for the others (the
    process-wide cache is swapped for an empty one and restored afterwards)."""
    module = importlib.import_module(OP_MODULE)
    monkeypatch.setattr(module, "_gather_kernel_cache", {})
    gemm1_compiles = []
    cute_compile = module.cute.compile

    def counting_compile(*args, **kwargs):
        kernel = getattr(args[0], "__self__", None)
        if isinstance(kernel, module.Sm90Fp8ContiguousGatherGroupedGemmActFusionKernel):
            gemm1_compiles.append(kernel)
        return cute_compile(*args, **kwargs)

    monkeypatch.setattr(module.cute, "compile", counting_compile)
    for num_tokens in (100, 300, 1):
        case = _build_case(num_tokens, 1024, 352, 8, 2, seed=num_tokens)
        _check(case, *_run(case))
    assert len(gemm1_compiles) == 1
    assert len(module._gather_kernel_cache) == 1


@cute_dsl_available
@sm90_required
def test_activation_types_alternate_in_one_process(monkeypatch):
    """GeGLU-tanh, SwiGLU, then GeGLU-tanh again on one shape: each call matches its
    reference, the third repeats the first bitwise, GEMM1 has one compiled kernel per
    activation and the row quantization one in all (caches swapped for empty ones and
    restored afterwards)."""
    module = importlib.import_module(OP_MODULE)
    monkeypatch.setattr(module, "_gather_kernel_cache", {})
    monkeypatch.setattr(module, "_row_quant_cache", {})
    results = []
    base_case = _build_case(300, 1024, 352, 8, 2)  # one routing for all three calls
    for activation_type in (GEGLU_TANH, SWIGLU, GEGLU_TANH):
        case = dict(base_case, activation_type=activation_type)
        a2, a2_scale = _run(case)
        _check(case, a2, a2_scale)
        results.append((a2, a2_scale))
    assert torch.equal(results[0][0].view(torch.uint8), results[2][0].view(torch.uint8))
    assert torch.equal(results[0][1], results[2][1])
    assert not torch.equal(
        results[0][0].view(torch.uint8), results[1][0].view(torch.uint8)
    )
    assert len(module._gather_kernel_cache) == 2
    assert len(module._row_quant_cache) == 1


@cute_dsl_available
@sm90_required
@pytest.mark.parametrize(
    "activation_type",
    [
        pytest.param(ActivationType.Relu2.value, id="relu2"),
        pytest.param(ActivationType.Silu.value, id="silu_not_gated"),
        pytest.param(99, id="not_an_activation"),
    ],
)
@pytest.mark.parametrize("empty", [False, True], ids=["with_rows", "no_rows"])
def test_rejects_unsupported_activation_types(activation_type, empty):
    """Also checked when there is nothing to launch."""
    case = _empty_case(16, 0) if empty else _build_case(64, 1024, 352, 4, 2)
    case["activation_type"] = activation_type
    with pytest.raises(ValueError, match="(?i)activation"):
        _run(case)


def _record_launches(monkeypatch, module, clear_caches=False):
    """Make every kernel the op launches record (current device, stream), and every
    compile its current device; returns (compile_devices, launches). ``clear_caches``
    drops the compiled kernels first."""
    compile_devices, launches = [], []

    def recorded(kernel):
        def launch(*args, **kwargs):
            stream = kwargs.get("stream", args[-1] if args else None)
            launches.append((torch.cuda.current_device(), int(stream)))
            return kernel(*args, **kwargs)

        return launch

    cute_compile = module.cute.compile
    kernel_module = module.Sm90Fp8ContiguousGatherGroupedGemmActFusionKernel.__module__

    def recording_compile(*args, **kwargs):
        if type(getattr(args[0], "__self__", args[0])).__module__ != kernel_module:
            # not one of the op's kernels (e.g. CUTLASS's occupancy probe): compile it
            # untouched
            return cute_compile(*args, **kwargs)
        compile_devices.append(torch.cuda.current_device())
        return recorded(cute_compile(*args, **kwargs))

    for cache in ("_gather_kernel_cache", "_row_quant_cache"):
        kernels = {} if clear_caches else getattr(module, cache)
        monkeypatch.setattr(module, cache, {k: recorded(v) for k, v in kernels.items()})
    monkeypatch.setattr(module.cute, "compile", recording_compile)
    return compile_devices, launches


@cute_dsl_available
@sm90_required
@both_activations
def test_cuda_graph_replay(activation_type):
    """One capture, three replays with new inputs and routing (active tiles high -> low
    -> high): each replay matches an eager call bitwise."""
    num_tokens, hidden, inter, num_experts, top_k = 1024, 1024, 352, 16, 2
    concentrated = (
        torch.tensor([[0, 1]], dtype=torch.int32, device="cuda")
        .expand(num_tokens, top_k)
        .contiguous()
    )
    shape = (num_tokens, hidden, inter, num_experts, top_k)
    cases = [
        _build_case(*shape, seed=0, activation_type=activation_type),
        _build_case(*shape, seed=1, ids=concentrated, activation_type=activation_type),
        _build_case(*shape, seed=2, activation_type=activation_type),
    ]
    # moe_sort sizes P from T, top_k and E only, so one capture serves all three
    # routings.
    assert len({case["maps"][2].numel() for case in cases}) == 1
    active = [int(case["maps"][3].item()) for case in cases]
    assert active[1] == num_tokens * top_k // TILE_M  # experts 0 and 1, full tiles
    assert min(active[0], active[2]) > active[1]
    static = {k: v.clone() for k, v in cases[0].items() if isinstance(v, torch.Tensor)}
    static_case = dict(
        cases[0], **static, maps=tuple(m.clone() for m in cases[0]["maps"])
    )
    permuted_m = static_case["maps"][2].numel()
    a2 = torch.empty(permuted_m, inter, dtype=FP8, device="cuda")
    a2_scale = torch.empty(permuted_m, device="cuda")
    _run(static_case, a2, a2_scale)  # compile outside the capture
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _run(static_case, a2, a2_scale)
    for case in cases:
        for name in ("x8", "x_scale", "w1", "w1_scale"):
            static_case[name].copy_(case[name])
        for dst, src in zip(static_case["maps"], case["maps"], strict=True):
            dst.copy_(src)
        graph.replay()
        eager_a2, eager_scale = _run(case)
        torch.cuda.synchronize()
        assert torch.equal(a2.view(torch.uint8), eager_a2.view(torch.uint8))
        assert torch.equal(a2_scale, eager_scale)


@cute_dsl_available
@sm90_required
def test_two_streams_run_independently(monkeypatch):
    """Two calls with separate inputs and outputs on two side streams: each launches
    both kernels on its own stream and matches the result of a call on the default
    stream."""
    module = importlib.import_module(OP_MODULE)
    case_a = _build_case(700, 1024, 352, 8, 2, seed=3)
    case_b = _build_case(300, 1024, 352, 8, 2, seed=4)
    ref_a, ref_b = _run(case_a), _run(case_b)
    _, launches = _record_launches(monkeypatch, module)
    side_a, side_b = torch.cuda.Stream(), torch.cuda.Stream()
    side_a.wait_stream(torch.cuda.current_stream())
    side_b.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side_a):
        out_a = _run(case_a)
    with torch.cuda.stream(side_b):
        out_b = _run(case_b)
    torch.cuda.synchronize()
    device = torch.cuda.current_device()
    assert (
        launches
        == [(device, side_a.cuda_stream)] * 2 + [(device, side_b.cuda_stream)] * 2
    )
    for out, ref in ((out_a, ref_a), (out_b, ref_b)):
        assert torch.equal(out[0].view(torch.uint8), ref[0].view(torch.uint8))
        assert torch.equal(out[1], ref[1])


def _two_sm90_gpus():
    return (
        torch.cuda.is_available()
        and torch.cuda.device_count() >= 2
        and all(get_compute_capability(torch.device("cuda", i))[0] == 9 for i in (0, 1))
    )


@cute_dsl_available
@pytest.mark.skipif(not _two_sm90_gpus(), reason="Requires two SM90 GPUs")
def test_runs_on_the_tensors_device_and_stream(monkeypatch):
    """Tensors on cuda:1 while cuda:0 is current: both kernels compile on cuda:1 and
    launch on cuda:1's current stream. On cuda:0 the row quantization is reused, and so
    is GEMM1 unless cuda:0's GEMM1 grid size differs."""
    module = importlib.import_module(OP_MODULE)
    compile_devices, launches = _record_launches(monkeypatch, module, clear_caches=True)
    with torch.cuda.device(1):
        case = _build_case(300, 1024, 352, 8, 2)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side), torch.cuda.device(0):
        out = _run(case)
    side.synchronize()
    with torch.cuda.device(0):
        case0 = _build_case(300, 1024, 352, 8, 2)
        out0 = _run(case0)
        stream0 = torch.cuda.current_stream().cuda_stream
    # cuda:0 compiles GEMM1 again only if its grid size, part of the compile key,
    # differs from cuda:1's.
    same_gemm1 = module._gemm1_max_active_clusters(
        0
    ) == module._gemm1_max_active_clusters(1)
    assert compile_devices == [1, 1] + ([] if same_gemm1 else [0])
    assert launches == [(1, side.cuda_stream)] * 2 + [(0, stream0)] * 2
    with torch.cuda.device(1):
        _check(case, *out)
    with torch.cuda.device(0):
        _check(case0, *out0)


@cute_dsl_available
@sm90_required
@pytest.mark.parametrize(
    "hidden,inter,err",
    [
        (1000, 352, "H = 1000"),
        (1024, 48, "2I = 96"),
        (16, 16416, "exceeds the supported"),
    ],
)
def test_rejects_unsupported_shapes(hidden, inter, err):
    case = _empty_case(4, TILE_M, inter=inter, hidden=hidden)
    with pytest.raises(ValueError, match=err):
        _run(case)


def _misaligned(t):
    """A copy of the 1-byte-element tensor ``t`` starting 1 byte past a 16-byte
    boundary."""
    buf = torch.empty(t.numel() + 1, dtype=torch.uint8, device=t.device)[1:]
    return buf.view(t.dtype).view(t.shape).copy_(t)


def _corrupt(case, what):
    """Break one input of ``case``; returns the outputs (a2, a2_scale) to pass, or ()
    for fresh ones."""
    permuted_m, inter = case["maps"][2].numel(), case["inter"]
    maps = list(case["maps"])
    if what == "x_dtype":
        case["x8"] = case["x8"].float()
    elif what == "x_noncontiguous":
        case["x8"] = case["x8"].t().contiguous().t()
    elif what == "x_misaligned":
        case["x8"] = _misaligned(case["x8"])
    elif what == "w1_misaligned":
        case["w1"] = _misaligned(case["w1"])
    elif what == "x_scale_shape":
        case["x_scale"] = case["x_scale"][:-1]
    elif what == "map_dtype":
        maps[0] = maps[0].long()
    elif what == "map_rank":
        maps[2] = maps[2].view(-1, TILE_M)
    elif what == "map_length":
        maps[1] = maps[1][:-1]
    elif what == "device":
        case["x_scale"] = case["x_scale"].cpu()
    elif what == "bool_topk":
        case["top_k"] = True
    elif what == "a2_misaligned":
        a2 = torch.empty(permuted_m, inter, dtype=FP8, device="cuda")
        return _misaligned(a2), torch.empty(permuted_m, device="cuda")
    elif what == "a2_overlaps_x":
        n = case["x8"].numel()
        storage = torch.empty(n + permuted_m * inter, dtype=torch.uint8, device="cuda")
        case["x8"] = storage[:n].view(FP8).view(case["x8"].shape)
        a2 = storage[n - 16 : n - 16 + permuted_m * inter].view(FP8)
        return a2.view(permuted_m, inter), torch.empty(permuted_m, device="cuda")
    elif what == "outputs_overlap":
        n = permuted_m * inter
        storage = torch.empty(n + 4 * permuted_m, dtype=torch.uint8, device="cuda")
        a2 = storage[:n].view(FP8).view(permuted_m, inter)
        return a2, storage[n - 16 : n - 16 + 4 * permuted_m].view(torch.float32)
    case["maps"] = tuple(maps)
    return ()


@cute_dsl_available
@sm90_required
@pytest.mark.parametrize(
    "what,err",
    [
        ("x_dtype", "x must be a 2-D"),
        ("x_noncontiguous", "x must be contiguous"),
        ("x_misaligned", "x must be 16-byte aligned"),
        ("w1_misaligned", "w1_weight must be 16-byte aligned"),
        ("a2_misaligned", "a2 must be 16-byte aligned"),
        ("x_scale_shape", "x_scale shape"),
        ("map_dtype", "tile_idx_to_expert_idx must be"),
        ("map_rank", "permuted_idx_to_expanded_idx must be a 1-D"),
        ("map_length", "tile_idx_to_mn_limit shape"),
        ("device", "x_scale is on"),
        ("bool_topk", "topk must be a positive int"),
        ("a2_overlaps_x", "a2 overlaps x"),
        ("outputs_overlap", "a2 overlaps a2_scale"),
    ],
)
def test_rejects_invalid_inputs(what, err):
    case = _build_case(300, 1024, 352, 8, 2)
    outputs = _corrupt(case, what)
    with pytest.raises(ValueError, match=err):
        _run(case, *outputs)


def _limit_case(**dims):
    """The smallest supported problem, with ``dims`` changed."""
    problem = dict(num_tokens=1, hidden=16, n=64, num_experts=1, permuted_m=128, topk=1)
    problem.update(dims)
    return problem


@cute_dsl_available
@pytest.mark.parametrize(
    "problem,err",
    [
        pytest.param(
            _limit_case(hidden=2**16, n=2**15, num_experts=2),
            "overflow 32-bit indices",
            id="weight_expert_stride",
        ),
        pytest.param(
            _limit_case(hidden=2**16 - 16, n=2**15, num_experts=2),
            "",
            id="weight_expert_stride_largest",
        ),
        pytest.param(
            _limit_case(hidden=1024, n=2**15, num_experts=2**16),
            "overflow 32-bit indices",
            id="weight_scale_offsets",
        ),
        pytest.param(
            _limit_case(hidden=1024, n=2**15, num_experts=2**16 - 1),
            "",
            id="weight_scale_offsets_largest",
        ),
        pytest.param(
            _limit_case(num_tokens=2**27),
            "overflow 32-bit indices",
            id="gather_offsets",
        ),
        pytest.param(
            _limit_case(num_tokens=2**27 - 1), "", id="gather_offsets_largest"
        ),
        pytest.param(
            _limit_case(num_tokens=2**26, num_experts=32, topk=32),
            "overflow 32-bit indices",
            id="expanded_indices",
        ),
        pytest.param(
            _limit_case(num_tokens=2**26 - 1, num_experts=32, topk=32),
            "",
            id="expanded_indices_largest",
        ),
        pytest.param(
            _limit_case(permuted_m=2**31), "overflow 32-bit indices", id="row_numbers"
        ),
        pytest.param(_limit_case(permuted_m=2**31 - 128), "", id="row_numbers_largest"),
        pytest.param(
            # the next multiple of 128 rounds up to a full swizzle group of M tiles
            _limit_case(n=2**15, permuted_m=2**30 - 15 * 128),
            "scheduler",
            id="scheduler",
        ),
        pytest.param(
            _limit_case(n=2**15, permuted_m=2**30 - 16 * 128),
            "",
            id="scheduler_largest",
        ),
        pytest.param(_limit_case(num_experts=0), "at least 1", id="no_experts"),
        pytest.param(
            _limit_case(permuted_m=64),
            "multiple of the moe_sort tile",
            id="partial_tile",
        ),
    ],
)
def test_unsupported_reason_bounds_beyond_testable_sizes(problem, err):
    """Bounds that no test allocation reaches, checked on unsupported_reason directly at
    and just below the limit (an empty ``err`` means supported)."""
    from flashinfer.fused_moe.cute_dsl.hopper.contiguous_gather_grouped_gemm_act_fusion_fp8 import (
        Sm90Fp8ContiguousGatherGroupedGemmActFusionKernel,
        unsupported_reason,
    )

    reason = unsupported_reason(**problem)
    assert (err in reason) if err else reason is None
    supported = Sm90Fp8ContiguousGatherGroupedGemmActFusionKernel.can_implement(
        **problem
    )
    assert supported == (not err)


@cute_dsl_available
@sm90_required
@both_activations
def test_chain_with_fp8_gemm2(activation_type):
    """BF16 x -> per-token FP8 -> moe_sort -> this op -> FP8 GEMM2 with fused finalize,
    against an FP32 MoE reference built from the routing, the router weights and the
    un-interleaved weights; plus the GEMM2 reference fed with the actual a2 to localize
    interface errors."""
    from flashinfer.fused_moe.cute_dsl.sm90_fp8_contiguous_grouped_gemm_finalize_fusion import (
        sm90_fp8_contiguous_grouped_gemm_finalize_fusion,
    )

    num_tokens, hidden, inter, num_experts, top_k = 384, 1024, 352, 8, 2
    case = _build_case(
        num_tokens,
        hidden,
        inter,
        num_experts,
        top_k,
        seed=7,
        activation_type=activation_type,
    )
    w2 = (
        (torch.randn(num_experts, hidden, inter, device="cuda") * 2)
        .clamp_(-8, 8)
        .to(FP8)
    )
    w2_scale = torch.rand(num_experts, hidden, device="cuda") * 0.02 + 0.02
    a2, a2_scale = _run(case)
    y = torch.empty(num_tokens, hidden, dtype=torch.bfloat16, device="cuda")
    sm90_fp8_contiguous_grouped_gemm_finalize_fusion(
        a2,
        w2,
        *case["maps"],
        case["weights"],
        y,
        a_scale=a2_scale,
        w2_scale=w2_scale,
        topk=top_k,
    )
    # independent reference from the routing (original expert ids and router weights),
    # batched by expert
    y_ref = torch.zeros(num_tokens, hidden, device="cuda")
    xa = case["x8"].float() * case["x_scale"][:, None]
    for e in torch.unique(case["ids"]).tolist():
        t, j = (case["ids"] == e).nonzero(as_tuple=True)
        w = case["w_gate_up"][e].float() * case["s_gate_up"][e][:, None]
        v = xa[t] @ w.T
        h = (_activation(case)(v[:, :inter]) * v[:, inter:]).to(torch.bfloat16).float()
        s = torch.clamp(h.abs().amax(dim=1) / FP8_MAX, min=SCALE_FLOOR)
        a = (h / s[:, None]).clamp(-FP8_MAX, FP8_MAX).to(FP8).float() * s[:, None]
        contribution = a @ (w2[e].float() * w2_scale[e][:, None]).T
        y_ref.index_add_(0, t, case["weights"][t, j][:, None] * contribution)
    torch.testing.assert_close(y.float(), y_ref, atol=CHAIN_ATOL, rtol=CHAIN_RTOL)
    assert _rel_l2(y, y_ref) <= CHAIN_MAX_REL_L2
    # GEMM2 reference fed with the op's actual a2 and scales, batched by expert
    t2e, _, p2e, _ = case["maps"]
    rows = case["valid"].nonzero().flatten()
    expert = t2e.long()[rows // TILE_M]
    slot = p2e.long()[rows]
    y_a2 = torch.zeros(num_tokens, hidden, device="cuda")
    for e in torch.unique(expert).tolist():
        mine = expert == e
        r, t, j = rows[mine], slot[mine] // top_k, slot[mine] % top_k
        contribution = (a2[r].float() * a2_scale[r, None]) @ (
            w2[e].float() * w2_scale[e][:, None]
        ).T
        y_a2.index_add_(0, t, case["weights"][t, j][:, None] * contribution)
    torch.testing.assert_close(y.float(), y_a2, atol=CHAIN_ATOL, rtol=CHAIN_RTOL)
