# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Bounded-gate KDA prefill under trained deep-layer gate statistics.

A real Kimi-K3 layer-44 prefill (64 tokens after an 8K cached prefix, nonzero
recurrent state, ``lower_bound=-5``) exposed a BF16 fused-M128 inverse
composition bug: the 8-row block inverse was composed from a stale fragment,
so every route built on that body drifted from the recurrence from token 8
onwards (output rel L2 above 60, non-finite values on many real calls) while
synthetic ``randn`` gates never triggered it.  This test reproduces the trained
statistics synthetically (per-head decay rate ``exp(A_log)`` near 1, deep
negative ``dt_bias`` so most gates sit in ``(-0.5, 0]``, wide beta logits up to
sigmoid ~0.99, nonzero initial state) and checks both the ``recurrent_kda``
facade (BF16 state pool) and the prepared BF16 export (FP32 state pool) against
an FP64 token-by-token recurrence.  Non-finite output is a hard failure.
A later section runs the prepared export at the head counts of other TP
ranks (24, 64, 96) and on plain state pools without ``state_indices``.

The last section checks the BT16 prepare/chain route, which a compact BF16
state and an indexed FP32 state pool take, under these statistics and under a
slow isotropic decay.
"""

import importlib
import math

import pytest

import torch
import torch.nn.functional as F

from flashinfer import prepare_bf16_kda_prefill
from flashinfer.jit.flash_kda import _GeneratedFlashKDASelectorNotFoundError
from flashinfer.kda import recurrent_kda

kda_prefill_api = importlib.import_module("flashinfer.kda_prefill")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)),
    reason="Cake KDA prefill requires SM100a or SM103a",
)

HEAD_DIM = 128
LOWER_BOUND = -5.0
# Per-head trained statistics of one 12-head TP rank of a deep layer, kept
# aligned by head: the heads whose decay rate exp(A_log) sits closest to 1.0
# also carry beta near 1 (mean 0.95-0.97), which is the combination that
# exposed the bug.  Values are statistics, not checkpoint tensors.
_A_LOG_PER_HEAD = (
    0.0089,
    0.4862,
    0.0643,
    0.2757,
    -0.0391,
    0.1571,
    0.6433,
    0.4869,
    0.1956,
    0.3648,
    0.7447,
    0.5918,
)
_BETA_LOGIT_MEAN_PER_HEAD = (
    3.65,
    -1.82,
    -2.68,
    -1.39,
    2.99,
    -0.22,
    -5.11,
    -4.32,
    -0.41,
    -3.29,
    -5.56,
    -7.12,
)
# dt_bias quantiles (probability, value) of the same layer
_DT_BIAS_QUANTILES = (
    (0.000, -8.2005),
    (0.001, -7.9175),
    (0.010, -7.1049),
    (0.100, -6.5265),
    (0.500, -4.6909),
    (0.900, -2.8283),
    (0.990, -1.9639),
    (0.999, -1.3914),
    (1.000, -1.2937),
)


def _quantile_values(anchors, count, generator, device):
    probabilities = torch.linspace(0.0, 1.0, count, device=device)
    ps = torch.tensor([p for p, _ in anchors], dtype=torch.float32, device=device)
    vs = torch.tensor([v for _, v in anchors], dtype=torch.float32, device=device)
    upper = torch.searchsorted(ps, probabilities, right=True).clamp_(
        1, len(anchors) - 1
    )
    lower = upper - 1
    frac = (probabilities - ps[lower]) / (ps[upper] - ps[lower])
    values = vs[lower] + frac * (vs[upper] - vs[lower])
    return values[torch.randperm(count, generator=generator, device=device)]


def _per_head(anchors, heads, device):
    return torch.tensor(
        [anchors[h % len(anchors)] for h in range(heads)],
        dtype=torch.float32,
        device=device,
    )


def trained_gate_inputs(*, lengths, heads, seed, device="cuda"):
    """Synthetic operands following the layer-44 fixture statistics."""
    gen = torch.Generator(device=device).manual_seed(seed)
    tokens = sum(lengths)
    shape = (1, tokens, heads, HEAD_DIM)

    def randn(*size, scale=1.0, shift=0.0):
        return torch.randn(size, generator=gen, device=device) * scale + shift

    # Trained q / k / v are far from isotropic: within a chunk the keys of one
    # head share a direction (mean pairwise |cos| 0.84-0.99 in the captured
    # layer; q 0.81-0.97, v 0.66-0.96).  Random 128-d vectors are nearly
    # orthogonal, which makes the intra-chunk Gram matrix (and therefore the
    # block-inverse composition) numerically irrelevant and hides the bug.
    def correlated(rms, cos):
        # x_t = d + s * n_t with ||d|| = 1 and n_t ~ N(0, I): E[cos(x_i, x_j)] = 1 / (1 + D s^2),
        # so s = sqrt((1 - cos) / (cos * D)).  The result is rescaled to the trained per-element rms.
        spread = math.sqrt((1.0 - cos) / (cos * HEAD_DIM))
        direction = F.normalize(randn(1, 1, heads, HEAD_DIM), dim=-1)
        values = direction + spread * randn(*shape)
        return (
            values
            * (rms * math.sqrt(HEAD_DIM) / math.sqrt(1.0 + HEAD_DIM * spread * spread))
        ).bfloat16()

    q = correlated(0.09, 0.90)
    k = correlated(0.22, 0.93)
    v = correlated(0.06, 0.80).clamp(-1.0, 1.0)
    # self-check of the contract: the keys must actually share a direction inside a chunk,
    # otherwise the block-inverse composition is numerically irrelevant and the test proves nothing.
    kn = F.normalize(k[0, :16, 0].float(), dim=-1)
    gram = kn @ kn.T
    mean_cos = (
        gram[torch.triu(torch.ones_like(gram, dtype=torch.bool), 1)].mean().item()
    )
    assert 0.85 <= mean_cos <= 0.97, (
        f"key direction sharing off contract: mean cos {mean_cos:.3f}"
    )
    # raw gate projection: mean -0.62, std 0.88
    g = randn(*shape, scale=0.88, shift=-0.62).bfloat16()
    # beta logits: per-head means of the trained layer, per-token spread 1.5
    beta = (
        randn(1, tokens, heads, scale=1.5)
        + _per_head(_BETA_LOGIT_MEAN_PER_HEAD, heads, device)
    ).bfloat16()
    A_log = _per_head(_A_LOG_PER_HEAD, heads, device).contiguous()
    dt_bias = (
        _quantile_values(_DT_BIAS_QUANTILES, heads * HEAD_DIM, gen, device)
        .reshape(heads, HEAD_DIM)
        .contiguous()
    )
    # nonzero recurrent state after a long prefix (rms ~0.014 with sparse peaks ~1)
    state = randn(len(lengths), heads, HEAD_DIM, HEAD_DIM, scale=0.014)
    peaks = torch.rand(state.shape, generator=gen, device=device) < 2e-4
    state = torch.where(peaks, randn(*state.shape, scale=0.5), state)
    offsets = [0]
    for n in lengths:
        offsets.append(offsets[-1] + n)
    return dict(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        A_log=A_log,
        dt_bias=dt_bias,
        state=state,
        offsets=offsets,
    )


def fp64_reference(inp):
    """Token-by-token bounded-gate KDA recurrence in FP64 (BF16 operand rounding as the kernels see it)."""
    q, k, v, g, beta = (inp[n] for n in ("q", "k", "v", "g", "beta"))
    qn = F.normalize(q.float(), dim=-1).bfloat16().double()
    kn = F.normalize(k.float(), dim=-1).bfloat16().double()
    rate = inp["A_log"].double().exp().reshape(1, 1, -1, 1)
    biased = g.double() + inp["dt_bias"].double().reshape(1, 1, *inp["dt_bias"].shape)
    decay = (LOWER_BOUND * torch.sigmoid(rate * biased)).exp()
    active = beta.float().sigmoid().double()
    out = torch.empty(q.shape, dtype=torch.float64, device=q.device)
    final = []
    offsets = inp["offsets"]
    for seq, (start, end) in enumerate(zip(offsets, offsets[1:], strict=False)):
        state = inp["state"][seq].double()
        for token in range(start, end):
            state = state * decay[0, token, :, None, :]
            residual = (
                v[0, token].double() - (state * kn[0, token, :, None, :]).sum(-1)
            ) * active[0, token, :, None]
            state = state + residual[:, :, None] * kn[0, token, :, None, :]
            out[0, token] = (state * qn[0, token, :, None, :]).sum(-1) * HEAD_DIM**-0.5
        final.append(state)
    return out, torch.stack(final)


def _check(name, actual, reference, tol=0.01):
    assert torch.isfinite(actual).all(), f"{name}: non-finite values"
    rel = (actual.double() - reference).norm() / reference.norm()
    assert rel < tol, f"{name}: rel L2 {rel:.4g} >= {tol}"
    return float(rel)


CASES = [
    pytest.param((64,), 12, 4407, id="bs1_t64"),
    pytest.param((128,), 12, 4408, id="bs1_t128"),
    pytest.param((64,) * 64, 12, 4409, id="bs64_t64"),
    pytest.param((128,) * 64, 12, 4410, id="bs64_t128"),
]


@pytest.mark.parametrize(("lengths", "heads", "seed"), CASES)
@pytest.mark.parametrize("checkpoints", [False, True], ids=["nocp", "cp64"])
def test_facade_bf16_state_matches_fp64_recurrence(lengths, heads, seed, checkpoints):
    inp = trained_gate_inputs(lengths=lengths, heads=heads, seed=seed)
    expected_out, expected_final = fp64_reference(inp)
    n = len(lengths)
    pool = torch.zeros(
        (n + 2, heads, HEAD_DIM, HEAD_DIM), device="cuda", dtype=torch.bfloat16
    )
    indices = torch.arange(n, device="cuda", dtype=torch.int32) + 1
    pool[indices.long()] = inp["state"].bfloat16()
    cu = torch.tensor(inp["offsets"], device="cuda", dtype=torch.int64)
    kwargs = {}
    if checkpoints:
        starts = [0]
        for length in lengths:
            starts.append(starts[-1] + (length + 63) // 64)
        kwargs = dict(
            state_checkpoints=torch.empty(
                (starts[-1], heads, HEAD_DIM, HEAD_DIM),
                device="cuda",
                dtype=torch.bfloat16,
            ),
            checkpoint_cu_starts=torch.tensor(starts, device="cuda", dtype=torch.int64),
            checkpoint_every_n_tokens=64,
        )
    result = recurrent_kda(
        q=inp["q"],
        k=inp["k"],
        v=inp["v"],
        g=inp["g"],
        beta=inp["beta"],
        A_log=inp["A_log"],
        dt_bias=inp["dt_bias"],
        scale=None,
        initial_state=pool,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        lower_bound=LOWER_BOUND,
        cu_seqlens=cu,
        ssm_state_indices=indices,
        beta_is_logit=True,
        backend="cake",
        **kwargs,
    )
    out = result[0]
    torch.cuda.synchronize()
    # the recurrence reference is exact; BF16 inputs/state allow 1e-2
    _check("output", out, expected_out)
    _check("final_state", pool[indices.long()], expected_final)
    if checkpoints:
        # the first checkpoint of every sequence is its (BF16-rounded) initial state
        first = kwargs["state_checkpoints"][kwargs["checkpoint_cu_starts"][:-1].long()]
        _check("checkpoint0", first, inp["state"].bfloat16().double(), tol=1e-6)


def _run_prepared_bf16_export(lengths, heads, seed, checkpoints):
    """Launch the prepared export on an FP32 pool; return the FP64 verdict inputs."""
    inp = trained_gate_inputs(lengths=lengths, heads=heads, seed=seed)
    expected_out, expected_final = fp64_reference(inp)
    n = len(lengths)
    pool = torch.zeros(
        (n + 2, heads, HEAD_DIM, HEAD_DIM), device="cuda", dtype=torch.float32
    )
    indices = torch.arange(n, device="cuda", dtype=torch.int32) + 1
    pool[indices.long()] = inp["state"]
    cu = torch.tensor(inp["offsets"], device="cuda", dtype=torch.int64)
    out = torch.empty_like(inp["q"])
    kwargs = {}
    if checkpoints:
        starts = [0]
        for length in lengths:
            starts.append(starts[-1] + (length + 63) // 64)
        # BF16 checkpoint observations (the serving contract for the bounded
        # gate); FP32 exact intermediate states are a separate specialization.
        kwargs = dict(
            state_checkpoints=torch.empty(
                (starts[-1], heads, HEAD_DIM, HEAD_DIM),
                device="cuda",
                dtype=torch.bfloat16,
            ),
            checkpoint_cu_starts=torch.tensor(starts, device="cuda", dtype=torch.int64),
            checkpoint_every_n_tokens=64,
        )
    call = prepare_bf16_kda_prefill(
        inp["q"],
        inp["k"],
        inp["v"],
        inp["g"],
        inp["beta"],
        A_log=inp["A_log"],
        dt_bias=inp["dt_bias"],
        out=out,
        initial_state=pool,
        final_state=pool,
        scale=None,
        lower_bound=LOWER_BOUND,
        cu_seqlens=cu,
        sequence_lengths=list(lengths),
        state_indices=indices,
        beta_is_logit=True,
        **kwargs,
    )
    try:
        call.launch()
        torch.cuda.synchronize()
    finally:
        close = getattr(call, "close", None)
        if close is not None:
            close()
    _check("output", out, expected_out)
    _check("final_state", pool[indices.long()], expected_final)
    if checkpoints:
        first = kwargs["state_checkpoints"][kwargs["checkpoint_cu_starts"][:-1].long()]
        _check("checkpoint0", first, inp["state"].bfloat16().double(), tol=1e-6)
    return call


@pytest.mark.parametrize(("lengths", "heads", "seed"), CASES)
@pytest.mark.parametrize("checkpoints", [False, True], ids=["nocp", "cp64"])
def test_prepared_bf16_export_matches_fp64_recurrence(
    lengths, heads, seed, checkpoints
):
    _run_prepared_bf16_export(lengths, heads, seed, checkpoints)


# Long bounded sequences with checkpoint rows on the FP32 pool: serving's
# radix-cache shape.  The one-wave M64 value split's FP32-pool body re-derived
# the chunk state from its BF16 projection copy and drifted under these
# statistics (worst-head final-state rel L2 0.05 at 2241 tokens, 0.19 at 8192
# against FP32 Triton on B200 and GB300; SGLang #34299 follow-up, CAKE-736
# round 7).  The round-9 body accumulates the BF16 decay correction onto the
# FP32 state instead of re-deriving it (delta decay; FP32 chunk
# carrier); these rows fail on the round-7 split body and pass on the fixed one.
# Long rows of the same split take its M64 owner/helper build (suffix
# ``_owner2helper``, the same bits) where the loader names one: one sequence of
# 12 tasks of at least 1024 tokens is within the rule of both parts (36 tasks,
# 1024 tokens); a loader without the build takes the pair-share build (suffix
# ``_pair_share``) there, its 2-CTA clusters fitting one wave in the first
# pair-share row of both parts (32 tasks, 1024 tokens).  Four 1024-token
# sequences (48 tasks, long-task load 48) are beyond the owner/helper rule,
# need 2048 tokens for the pair-share build on both parts and keep the routed
# program.
LONG_CASES = [
    pytest.param((2048,), 12, 4411, "_owner2helper", id="bs1_t2048"),
    pytest.param((2241,), 12, 4412, "_owner2helper", id="bs1_t2241"),
    pytest.param((1024,) * 4, 12, 4413, "", id="bs4_t1024"),
]


@pytest.mark.parametrize(("lengths", "heads", "seed", "suffix"), LONG_CASES)
def test_prepared_bf16_export_long_bounded_rows_keep_fp32_state_carrier(
    lengths, heads, seed, suffix
):
    from flashinfer.jit import cake_kda_tf32 as registry

    if (
        suffix == "_owner2helper"
        and not registry._RENDERED_M64_OWNER_HELPER_ROUTES[registry.device_arch()]
    ):
        suffix = "_pair_share"
    call = _run_prepared_bf16_export(lengths, heads, seed, checkpoints=True)
    schedule = str(call.schedule)
    expected = "fused_m64_independent_dvsplit_fp32_state"
    assert schedule == expected + suffix, schedule


# ---------------------------------------------------------------------------
# Head counts beyond the 12-head rank, and plain state pools.
#
# The prepared-path tests above and in the neighbouring files use H in
# {1, 6, 12, 16} and always pass ``state_indices``.  The cases below run the
# same trained statistics (the per-head tables repeat every 12 heads) through
# the bodies that had no test: the register-inverse direct N32 row for
# H >= 24, the SM103a-only prediction-first row, the one-wave M64 split at
# H = 64, and the direct route without ``state_indices`` (slot i serves
# sequence i; the serving ABI runs with ``use_state_indices=0``).  Inputs use
# the fixed ``[B, T, H, 128]`` layout; the expected schedule and module of
# every case are the planner's selection for that layout under the current
# route rules, the same for 148, 152 and 160 SMs.
# ---------------------------------------------------------------------------

M64_SPLIT = (
    "fused_m64_independent_dvsplit_fp32_state",
    "cake_kda_bf16_5535e79c76a18330f6f1",
)
DIRECT_CHUNK32 = ("fused_direct_m128", "cake_kda_bf16_02c6dae5d13691ae05c3")
DIRECT_REGISTER_INVERSE = (
    "fused_direct_m128",
    "cake_kda_bf16_2064d4aca94aef841cf8",
)
PREDICTION_FIRST = (
    "fused_prediction_first_direct_m128",
    "cake_kda_bf16_c410d3932af8bc84666e",
)
# the same two bodies writing BF16 checkpoint rows every 64 tokens
CHECKPOINT_REGISTER_INVERSE = (
    "fused_checkpoint_direct_m128_n32",
    "cake_kda_bf16_2064d4aca94aef841cf8",
)
CHECKPOINT_PREDICTION_FIRST = (
    "fused_checkpoint_direct_m128_n32",
    "cake_kda_bf16_c410d3932af8bc84666e",
)
# the unbounded softplus gate on one 1024-token sequence: its 16 tasks leave
# two spare SMs each on 148, 152 and 160 SMs, so the call runs the owner/helper
# program of the FP32-carrier body (two helper CTAs per task)
UNBOUNDED_CARRIER_OWNER_HELPER = (
    "fused_unbounded_softplus_direct_m128_fp32_carrier_owner2helper",
    "cake_kda_bf16_893740628d53688ac269",
    "owner_helper",
)
# multi-wave grids at 256+ tokens: the register-inverse body on SM100a, the
# prediction-first body on SM103a (its only architecture)
DIRECT_BY_ARCH = {(10, 0): DIRECT_REGISTER_INVERSE, (10, 3): PREDICTION_FIRST}
CHECKPOINT_BY_ARCH = {
    (10, 0): CHECKPOINT_REGISTER_INVERSE,
    (10, 3): CHECKPOINT_PREDICTION_FIRST,
}


def _routed(module, owner_helper=False):
    """The program the loader runs for shipped ``module`` on this device: the
    generated program its route names (its owner/helper route's for a call that
    selects the owner/helper build), else the module itself."""
    from flashinfer.jit import cake_kda_tf32 as registry

    routes = (
        registry._RENDERED_OWNER_HELPER_ROUTES
        if owner_helper
        else registry._RENDERED_ROUTES
    )
    return routes.get(registry.device_arch(), {}).get(module, module)


def _assert_selected(selected, expected):
    if isinstance(expected, dict):
        expected = expected[torch.cuda.get_device_capability()]
    schedule, module, *build = expected
    expected = (schedule, _routed(module, owner_helper="owner_helper" in build))
    assert selected == expected, f"selected {selected}, expected {expected}"


def _run_fixed_layout_export(inp, *, batch, heads, lower_bound, indexed, checkpoints):
    """Prepared export on the fixed ``[B, T, H, 128]`` layout, FP32 in-place pool.

    Returns the selected ``(schedule, module)``, the output, the pool rows the
    call owns (indexed, or slot == sequence) and the checkpoint arguments.
    """
    tokens = inp["q"].shape[1] // batch

    def fixed(t):
        return t.view(batch, tokens, *t.shape[2:])

    if indexed:
        indices = torch.arange(batch, device="cuda", dtype=torch.int32) + 1
        rows = indices.long()
    else:
        indices = None
        rows = torch.arange(batch, device="cuda")
    pool = torch.zeros(
        (batch + 2 if indexed else batch, heads, HEAD_DIM, HEAD_DIM), device="cuda"
    )
    pool[rows] = inp["state"]
    out = torch.empty(
        (batch, tokens, heads, HEAD_DIM), device="cuda", dtype=torch.bfloat16
    )
    kwargs = {}
    if checkpoints:
        per_sequence = (tokens + 63) // 64
        kwargs = dict(
            state_checkpoints=torch.empty(
                (batch * per_sequence, heads, HEAD_DIM, HEAD_DIM),
                device="cuda",
                dtype=torch.bfloat16,
            ),
            checkpoint_cu_starts=per_sequence
            * torch.arange(batch + 1, device="cuda", dtype=torch.int64),
            checkpoint_every_n_tokens=64,
        )
    call = prepare_bf16_kda_prefill(
        fixed(inp["q"]),
        fixed(inp["k"]),
        fixed(inp["v"]),
        fixed(inp["g"]),
        fixed(inp["beta"]),
        A_log=inp["A_log"],
        dt_bias=inp["dt_bias"],
        out=out,
        initial_state=pool,
        final_state=pool,
        scale=None,
        lower_bound=lower_bound,
        state_indices=indices,
        beta_is_logit=True,
        **kwargs,
    )
    selected = (str(call.schedule), call.module.name)
    try:
        call.launch()
        torch.cuda.synchronize()
    finally:
        call.close()
    return selected, out, pool[rows], kwargs


def _check_against_fp64(inp, reference, out, final, kwargs):
    expected_out, expected_final = reference
    _check("output", out.reshape(expected_out.shape), expected_out)
    _check("final_state", final, expected_final)
    if kwargs:
        first = kwargs["state_checkpoints"][kwargs["checkpoint_cu_starts"][:-1]]
        _check("checkpoint0", first, inp["state"].bfloat16().double(), tol=1e-6)


HEAD_COUNT_CASES = [
    # one wave on every SM count (2 * B * H <= 148): the M64 value split
    pytest.param(1, 64, 512, False, 4420, M64_SPLIT, id="bs1_h64_t512"),
    pytest.param(2, 24, 256, True, 4421, M64_SPLIT, id="bs2_h24_t256_cp64"),
    # sequences under 256 tokens: the plain chunk-32 direct body
    pytest.param(2, 64, 128, False, 4422, DIRECT_CHUNK32, id="bs2_h64_t128"),
    # multi-wave grids at 256+ tokens
    pytest.param(4, 24, 1024, False, 4423, DIRECT_BY_ARCH, id="bs4_h24_t1024"),
    pytest.param(2, 64, 1024, False, 4424, DIRECT_BY_ARCH, id="bs2_h64_t1024"),
    pytest.param(1, 96, 1024, False, 4425, DIRECT_BY_ARCH, id="bs1_h96_t1024"),
    pytest.param(2, 64, 512, True, 4426, CHECKPOINT_BY_ARCH, id="bs2_h64_t512_cp64"),
]


@pytest.mark.parametrize(
    ("batch", "heads", "tokens", "checkpoints", "seed", "expected"),
    HEAD_COUNT_CASES,
)
def test_prepared_bf16_export_head_counts_match_fp64_recurrence(
    batch, heads, tokens, checkpoints, seed, expected
):
    inp = trained_gate_inputs(lengths=(tokens,) * batch, heads=heads, seed=seed)
    selected, out, final, kwargs = _run_fixed_layout_export(
        inp,
        batch=batch,
        heads=heads,
        lower_bound=LOWER_BOUND,
        indexed=True,
        checkpoints=checkpoints,
    )
    _assert_selected(selected, expected)
    _check_against_fp64(inp, fp64_reference(inp), out, final, kwargs)


PLAIN_POOL_CASES = [
    # the direct route on a pool with one slot per sequence
    pytest.param(
        8,
        16,
        1024,
        LOWER_BOUND,
        False,
        4440,
        DIRECT_REGISTER_INVERSE,
        id="bs8_h16_t1024",
    ),
    pytest.param(
        2, 64, 512, LOWER_BOUND, False, 4441, DIRECT_BY_ARCH, id="bs2_h64_t512"
    ),
    pytest.param(
        4, 24, 256, LOWER_BOUND, True, 4442, CHECKPOINT_BY_ARCH, id="bs4_h24_t256_cp64"
    ),
    # the one-wave split reads the pool rows directly
    pytest.param(2, 24, 512, LOWER_BOUND, False, 4443, M64_SPLIT, id="bs2_h24_t512"),
    # unbounded softplus gate: the owner/helper program of the FP32-carrier body
    # (no FP64 reference here; the indexed call is the oracle)
    pytest.param(
        1,
        16,
        1024,
        None,
        False,
        4444,
        UNBOUNDED_CARRIER_OWNER_HELPER,
        id="bs1_h16_t1024_unbounded",
    ),
]


@pytest.mark.parametrize(
    ("batch", "heads", "tokens", "lower_bound", "checkpoints", "seed", "expected"),
    PLAIN_POOL_CASES,
)
def test_prepared_bf16_export_without_state_indices_matches_indexed_call(
    batch, heads, tokens, lower_bound, checkpoints, seed, expected
):
    """``state_indices=None`` runs the body of the indexed call bit for bit."""
    inp = trained_gate_inputs(lengths=(tokens,) * batch, heads=heads, seed=seed)
    reference = fp64_reference(inp) if lower_bound == LOWER_BOUND else None
    runs = {}
    for indexed in (True, False):
        selected, out, final, kwargs = _run_fixed_layout_export(
            inp,
            batch=batch,
            heads=heads,
            lower_bound=lower_bound,
            indexed=indexed,
            checkpoints=checkpoints,
        )
        _assert_selected(selected, expected)
        assert torch.isfinite(out).all() and torch.isfinite(final).all()
        if reference is not None:
            _check_against_fp64(inp, reference, out, final, kwargs)
        runs[indexed] = (out, final, kwargs.get("state_checkpoints"))
    for name, plain, indexed in zip(
        ("out", "final_state", "checkpoints"), runs[False], runs[True], strict=True
    ):
        if plain is None:
            continue
        # bit patterns, as the plan-cache rebind tests compare them
        assert torch.equal(plain.view(torch.uint8), indexed.view(torch.uint8)), (
            f"{name} differs between the plain and the indexed call"
        )


def slow_decay_inputs(*, lengths, heads, seed, device="cuda"):
    """Isotropic operands whose gates decay ~0.17% per token, from a zero state."""
    gen = torch.Generator(device=device).manual_seed(seed)
    shape = (1, sum(lengths), heads, HEAD_DIM)
    q, k, v, g = (
        torch.randn(shape, generator=gen, device=device).bfloat16() for _ in range(4)
    )
    offsets = [0]
    for n in lengths:
        offsets.append(offsets[-1] + n)
    return dict(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=torch.randn(shape[:3], generator=gen, device=device).bfloat16(),
        A_log=torch.zeros(heads, device=device),
        dt_bias=torch.full((heads, HEAD_DIM), -8.0, device=device),
        state=torch.zeros(len(lengths), heads, HEAD_DIM, HEAD_DIM, device=device),
        offsets=offsets,
    )


# A compact BF16 state (no ``ssm_state_indices``) with few sequences takes the
# BT16 prepare/chain route.  Its prepare kernel folds beta * T^T, the transposed
# chunk inverse, into the chain's factors.  The fold's cross-block terms only
# matter when the decay inside a 16-token chunk is slow, and the off-diagonal
# block of T needs the complete 8x8 diagonal inverses once keys share a
# direction and beta is near 1.  ``generated`` runs the generated prepare
# body; ``static`` makes the generated selector miss so that the hand-written
# ``bt16_prepare`` kernel runs instead.
BT16_CASES = [
    pytest.param(slow_decay_inputs, (512,), 0, id="slow_decay_bs1_t512"),
    pytest.param(trained_gate_inputs, (512,), 4414, id="trained_bs1_t512"),
    pytest.param(trained_gate_inputs, (700, 1300), 4415, id="trained_bs2_varlen"),
]


@pytest.mark.parametrize(("make_inputs", "lengths", "seed"), BT16_CASES)
@pytest.mark.parametrize("kernels", ["generated", "static"])
def test_bt16_compact_bf16_state_matches_fp64_recurrence(
    make_inputs, lengths, seed, kernels, monkeypatch
):
    inp = make_inputs(lengths=lengths, heads=12, seed=seed)
    expected_out, expected_final = fp64_reference(inp)
    launches = []

    def record(name, launch):
        def run(*args, **kwargs):
            launches.append(name)
            return launch(*args, **kwargs)

        return run

    def miss_generated_selector(**kwargs):
        launches.append("generated")
        raise _GeneratedFlashKDASelectorNotFoundError("hand-written BT16 kernels")

    monkeypatch.setattr(
        kda_prefill_api,
        "_run_generated_bt16_prepare_chain",
        miss_generated_selector
        if kernels == "static"
        else record("generated", kda_prefill_api._run_generated_bt16_prepare_chain),
    )
    monkeypatch.setattr(
        kda_prefill_api,
        "_run_bt16_prepare_chain",
        record("static", kda_prefill_api._run_bt16_prepare_chain),
    )
    out, final_state = recurrent_kda(
        q=inp["q"],
        k=inp["k"],
        v=inp["v"],
        g=inp["g"],
        beta=inp["beta"],
        A_log=inp["A_log"],
        dt_bias=inp["dt_bias"],
        scale=None,
        initial_state=inp["state"].bfloat16(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        lower_bound=LOWER_BOUND,
        cu_seqlens=(
            torch.tensor(inp["offsets"], device="cuda", dtype=torch.int64)
            if len(lengths) > 1
            else None
        ),
        beta_is_logit=True,
        backend="cake",
    )
    torch.cuda.synchronize()
    assert launches == (
        ["generated"] if kernels == "generated" else ["generated", "static"]
    )
    _check("output", out, expected_out)
    _check("final_state", final_state, expected_final)


def test_bt16_indexed_fp32_state_matches_fp64_recurrence(monkeypatch):
    """An indexed FP32 state pool takes the same BT16 prepare with the FP32 chain."""
    lengths, heads = (512,), 12
    inp = trained_gate_inputs(lengths=lengths, heads=heads, seed=4416)
    expected_out, expected_final = fp64_reference(inp)
    # The prepared launch takes a bounded pool only with an explicit workspace;
    # the pin keeps this eager call on the BT16 route if that changes.
    monkeypatch.setattr(
        kda_prefill_api, "_prepared_kda_bridge_compute_dtype", lambda **kwargs: None
    )
    launches = []
    launch = kda_prefill_api._run_generated_bt16_prepare_chain

    def record(*args, **kwargs):
        launches.append(kwargs["state_dtype_is_fp32"])
        return launch(*args, **kwargs)

    monkeypatch.setattr(kda_prefill_api, "_run_generated_bt16_prepare_chain", record)
    pool = torch.zeros(
        (len(lengths) + 2, heads, HEAD_DIM, HEAD_DIM),
        device="cuda",
        dtype=torch.float32,
    )
    indices = torch.arange(len(lengths), device="cuda", dtype=torch.int32) + 1
    pool[indices.long()] = inp["state"]
    out, _ = recurrent_kda(
        q=inp["q"],
        k=inp["k"],
        v=inp["v"],
        g=inp["g"],
        beta=inp["beta"],
        A_log=inp["A_log"],
        dt_bias=inp["dt_bias"],
        scale=None,
        initial_state=pool,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        lower_bound=LOWER_BOUND,
        ssm_state_indices=indices,
        beta_is_logit=True,
        backend="cake",
    )
    torch.cuda.synchronize()
    assert launches == [True]
    _check("output", out, expected_out)
    _check("final_state", pool[indices.long()], expected_final)


# The hand-written ``bt16_prepare_beta_tma`` body serves the dense wavefront
# (one fixed-layout sequence, 60-64 heads with whole 8-head beta boxes, at least
# 4096 tokens) when the generated selector misses.  The route policy sends that
# H64 shape to the one-wave M64 split, so the route is forced to BT16 here, and
# the generated selector is made to miss as in the ``static`` cases above.
BT16_BETA_TMA_CASES = [
    pytest.param(slow_decay_inputs, 4417, id="slow_decay_h64_t4096"),
    pytest.param(trained_gate_inputs, 4418, id="trained_h64_t4096"),
]


@pytest.mark.parametrize(("make_inputs", "seed"), BT16_BETA_TMA_CASES)
def test_bt16_prepare_beta_tma_dense_wavefront_matches_fp64_recurrence(
    make_inputs, seed, monkeypatch
):
    inp = make_inputs(lengths=(4096,), heads=64, seed=seed)
    expected_out, expected_final = fp64_reference(inp)
    launches = []
    get_module = kda_prefill_api._get_flash_kda_prefill_module

    def record_module(variant, target):
        launches.append(variant)
        return get_module(variant, target)

    def miss_generated_selector(**kwargs):
        launches.append("generated")
        raise _GeneratedFlashKDASelectorNotFoundError("hand-written BT16 kernels")

    monkeypatch.setattr(
        kda_prefill_api,
        "select_bf16_schedule_route",
        lambda **kwargs: kda_prefill_api._FLASH_KDA_ROUTE_BT16_M64,
    )
    monkeypatch.setattr(
        kda_prefill_api, "_run_generated_bt16_prepare_chain", miss_generated_selector
    )
    monkeypatch.setattr(kda_prefill_api, "_get_flash_kda_prefill_module", record_module)
    out, final_state = recurrent_kda(
        q=inp["q"],
        k=inp["k"],
        v=inp["v"],
        g=inp["g"],
        beta=inp["beta"],
        A_log=inp["A_log"],
        dt_bias=inp["dt_bias"],
        scale=None,
        initial_state=inp["state"].bfloat16(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        lower_bound=LOWER_BOUND,
        beta_is_logit=True,
        backend="cake",
    )
    torch.cuda.synchronize()
    assert launches == ["generated", "bt16_prepare_beta_tma", "bt16_chain_m64_s9"]
    _check("output", out, expected_out)
    _check("final_state", final_state, expected_final)
