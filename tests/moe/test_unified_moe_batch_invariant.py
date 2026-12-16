# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""The batch-invariant MoE backend of the unified MoE layer (``BatchInvariantBf16Config``): the bf16 classes
``moe.bf16.<act>``, one per typed activation of the layer and its scalars (the gated chains on the (gate, up) accumulator
pair -- ``SwiGLU`` with any parameters, ``SwiGLUStep``, ``GeGLU``, ``GeGLUTanh``, ``SiTU``, ``PowLU`` -- and the ungated
ones on a single accumulator -- ``ReLU2``, ``Identity``, ``GELU``, ``ReLU``, ``SiLU``; the default ``SwiGLU`` is
``moe.bf16.swiglu``, ``ReLU2`` is ``moe.bf16.relu2``).

The class has exact CPU models of everything but the tensor-core step (the routing, the activation chain on the fp32
accumulators, the slot-order combine), so the tests are bit comparisons: the layer's output against the class's own
composition on the CPU (routing on the CPU, the grouped GEMMs checked against the dense batch-invariant GEMM per expert)
for every activation, run-to-run determinism including CUDA-graph replay, batch / permutation / sub-batch invariance,
agreement of every tactic the autotuner may pick, the three routing input modes giving the same bits, and the error
contract (an unsupported configuration raises before any kernel runs). The device-free tests pin the registration, the
activation table (every ``ActivationConfig`` of the layer maps onto a chain; the fingerprints are distinct classes), the
agreement of the vectorised and the exact CPU chains on adversarial accumulators, the plausibility of every chain against
FlashInfer's torch reference of the activation, the fingerprint dimensions and the dispatcher's membership in the
enumerated space.
"""

from __future__ import annotations

import functools

import cutlass.cute as cute
import pytest
import torch
from cutlass import Int32

from flashinfer import batch_invariant as bi
from flashinfer.fused_moe import (
    GELU,
    ActivationConfig,
    BackendOptions,
    BatchInvariantBf16Config,
    ExecutionConfig,
    ExpertConfig,
    GeGLU,
    GeGLUTanh,
    Identity,
    MoEActivationPack,
    MoEConfig,
    MoEFinalizeConfig,
    MoELayer,
    MoEWeightPack,
    PowLU,
    QuantConfig,
    ReLU,
    ReLU2,
    RoutingConfig,
    RoutingInputMode,
    SiLU,
    SiTU,
    SwiGLU,
    SwiGLUStep,
)
from flashinfer.fused_moe.api import ALL_BACKEND_CONFIGS, _DEFAULT_BACKEND
from flashinfer.fused_moe.batch_invariant.runner import (
    MOE_BF16_ARCHS,
    BatchInvariantMoeRunner,
)
from flashinfer.fused_moe.layer import _BACKEND_RUNNERS
from flashinfer.tllm_enums import RoutingMethodType

_supported = torch.cuda.is_available() and bi.is_supported_device(
    torch.device("cuda"), MOE_BF16_ARCHS
)
needs_device = pytest.mark.skipif(
    not _supported,
    reason="needs a CUDA device of SM100 / SM103 / SM107 with the CuTe DSL",
)


_SWIGLU = SwiGLU()  # the default (gated) activation of the layer

#: The activations the suites cover: every ``ActivationConfig`` class of the layer with its defaults, and the
#: parameterised ones once more with scalars that move every branch (a clamp that bites, a non-unit alpha / beta, a SiTU
#: without a linear scale, a PowLU with a limit). Each is its own class of the backend.
ACTIVATIONS = [
    SwiGLU(),
    SwiGLU(alpha=1.702, beta=1.0, limit=7.0),
    SwiGLUStep(),
    SwiGLUStep(limit=3.0),
    GeGLU(),
    GeGLUTanh(),
    SiTU(),
    SiTU(gate_scale=2.0, linear_scale=None, clamp_limit=5.0),
    PowLU(),
    PowLU(m=1.5, limit=4.0),
    ReLU2(),
    Identity(),
    GELU(),
    ReLU(),
    SiLU(),
]
ACTIVATION_IDS = [
    "swiglu",
    "swiglu_oai",
    "swiglu_step",
    "swiglu_step_limit3",
    "geglu",
    "geglu_tanh",
    "situ",
    "situ_clamped",
    "powlu",
    "powlu_limit4",
    "relu2",
    "identity",
    "gelu",
    "relu",
    "silu",
]


def bits(t: torch.Tensor) -> torch.Tensor:
    return (
        t.contiguous().view(torch.int16)
        if t.dtype == torch.bfloat16
        else t.contiguous().view(torch.int32)
    )


class _DualScanProbe:
    """Test kernel: one warp runs the two-scan tables (``build_group_tables`` at the packing's alignment and at ``pad_align``)
    and the fused ``build_group_tables_dual`` of the same counts into the rows of ``mOut`` (off, pre, off_pad | dual off,
    dual pre, dual off_pad | the second scan's prefix, which no body keeps)."""

    def __init__(self, cluster_rows: int, pad_align: int, off_align: int):
        self.cluster_rows, self.pad_align, self.off_align = (
            cluster_rows,
            pad_align,
            off_align,
        )

    @cute.jit
    def __call__(self, mCounts: cute.Tensor, mOut: cute.Tensor, E: Int32, stream):
        self.kernel(mCounts, mOut, E).launch(
            grid=[1, 1, 1], block=[32, 1, 1], stream=stream
        )

    @cute.kernel
    def kernel(self, mCounts: cute.Tensor, mOut: cute.Tensor, E: Int32):
        from flashinfer.fused_moe.batch_invariant.blocks.scheduler import (
            build_group_tables,
            build_group_tables_dual,
        )

        build_group_tables(
            mCounts, E, self.cluster_rows, mOut[0, None], mOut[1, None], self.off_align
        )
        build_group_tables(
            mCounts, E, self.cluster_rows, mOut[2, None], mOut[6, None], self.pad_align
        )
        build_group_tables_dual(
            mCounts,
            E,
            self.cluster_rows,
            mOut[3, None],
            mOut[4, None],
            mOut[5, None],
            self.pad_align,
            self.off_align,
        )


@functools.cache
def _compiled_dual_scan_probe(cluster_rows: int, pad_align: int, off_align: int):
    sym_e, sym_t = cute.sym_int(32), cute.sym_int(32)
    c_fake = cute.runtime.make_fake_tensor(Int32, (sym_e,), (1,), assumed_align=4)
    o_fake = cute.runtime.make_fake_tensor(
        Int32, (7, sym_t), (cute.sym_int64(), 1), assumed_align=4
    )
    stream_fake = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        _DualScanProbe(cluster_rows, pad_align, off_align),
        c_fake,
        o_fake,
        Int32(1),
        stream_fake,
        options="--enable-tvm-ffi",
    )


def _adversarial_counts(max_e: int):
    g = torch.Generator().manual_seed(7)
    yield "empty groups", torch.tensor([0, 5, 0, 0, 70, 1, 0, 0], dtype=torch.int32)
    yield "all zero", torch.zeros(8, dtype=torch.int32)
    yield (
        "one group takes all rows",
        torch.tensor([0, 0, 4096, 0, 0], dtype=torch.int32),
    )
    yield "E = 1", torch.tensor([333], dtype=torch.int32)
    yield (
        "E = MAX_E random",
        (
            torch.randint(0, 700, (max_e,), generator=g)
            * (torch.rand(max_e, generator=g) < 0.7)
        ).to(torch.int32),
    )
    yield "E = MAX_E ones", torch.ones(max_e, dtype=torch.int32)
    yield (
        "E = MAX_E - 1, last group all rows",
        torch.cat(
            [
                torch.zeros(max_e - 2, dtype=torch.int32),
                torch.tensor([20000], dtype=torch.int32),
            ]
        ),
    )
    yield (
        "sub-tile groups",
        torch.tensor(
            [1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 127, 128, 129, 255, 256, 257],
            dtype=torch.int32,
        ),
    )


@needs_device
@pytest.mark.parametrize("cluster_rows", [8, 16, 32, 128, 256])
@pytest.mark.parametrize("off_align", [1, 128])
def test_fused_dual_scan_matches_the_two_scans(cluster_rows, off_align):
    """``scheduler.build_group_tables_dual`` (one warp pass for the packing's offsets, the padded offsets and the cluster-row
    prefix) writes the same integers as two ``build_group_tables`` scans (the packing's alignment, then ``pad_align``), bit
    for bit, on adversarial counts: empty groups, all-zero counts, a single group taking all rows, E = 1 and E = MAX_E,
    groups a row either side of every tile extent; both packings (``off_align`` 1: dense; 128: the atom-aligned positions)
    at every cluster-row extent the bodies take (the swapped token tiles, the padded body's cluster extents); entry E the
    totals."""
    from flashinfer.fused_moe.batch_invariant.blocks.scheduler import MAX_E

    fn = _compiled_dual_scan_probe(cluster_rows, 128, off_align)
    for name, counts in _adversarial_counts(MAX_E):
        E = counts.numel()
        c = counts.cuda()
        out = torch.full((7, MAX_E + 1), -1, dtype=torch.int32, device="cuda")
        fn(c, out, E)  # torch tensors over tvm-ffi; the stream torch's current
        torch.cuda.synchronize()
        o = out.cpu()
        assert torch.equal(o[3:6], o[0:3]), (name, cluster_rows, off_align)
        cl = counts.long()
        assert o[3, E] == ((cl + off_align - 1) // off_align * off_align).sum(), name
        assert o[5, E] == ((cl + 127) // 128 * 128).sum(), name
        assert o[4, E] == ((cl + cluster_rows - 1) // cluster_rows).sum(), name
        assert torch.equal(o[3:6, 0], torch.zeros(3, dtype=torch.int32)), name


def _same_bits_or_both_nan(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Bitwise equality with NaN matching NaN (the NaN rows' weights: the payload of a propagated NaN is not specified)."""
    a, b = a.float().cpu(), b.float().cpu()
    return torch.equal(torch.isnan(a), torch.isnan(b)) and torch.equal(
        bits(torch.nan_to_num(a, nan=0.0)), bits(torch.nan_to_num(b, nan=0.0))
    )


def _problem(
    T: int,
    k: int,
    H: int,
    I: int,
    E: int,
    seed: int,
    gated: bool = True,
    adversarial: bool = False,
):
    """Activations, logits and canonical weights (``w1 [E, 2I, H]`` rows ``[up, gate]``; ``[E, I, H]`` ungated)."""
    g = torch.Generator().manual_seed(seed)
    if adversarial:
        # spread exponents, near-cancelling pairs and ties in the logits: what moves bits when an order moves
        x = (
            torch.randn(T, H, generator=g)
            * torch.exp2(torch.randint(-8, 6, (T, 1), generator=g).float())
        ).to(torch.bfloat16)
        logits = (torch.randn(T, E, generator=g) * 2).float()
        logits[0, : min(k, E)] = 1.0
        span = torch.exp2(torch.randint(-3, 3, (E, 1, 1), generator=g).float())
    else:
        x = (torch.randn(T, H, generator=g) * 0.5).to(torch.bfloat16)
        logits = (torch.randn(T, E, generator=g) * 2).float()
        span = 1.0
    n1 = 2 * I if gated else I
    w1 = (torch.randn(E, n1, H, generator=g) * 0.05 * span).to(torch.bfloat16)
    w2 = (torch.randn(E, H, I, generator=g) * 0.05 * span).to(torch.bfloat16)
    return x.cuda(), logits.cuda(), w1.cuda(), w2.cuda()


def _config(
    k: int,
    E: int,
    I: int,
    act=_SWIGLU,
    method=RoutingMethodType.Renormalize,
    tune_max: int = 4096,
):
    cfg = MoEConfig(
        routing=RoutingConfig(num_experts=E, top_k=k, method=method),
        quant=QuantConfig(),
        experts=ExpertConfig(intermediate_size=I),
        activation=act,
        backend=BackendOptions((BatchInvariantBf16Config(),)),
        execution=ExecutionConfig(enable_pdl=False, tune_max_num_tokens=tune_max),
        finalize=MoEFinalizeConfig(do_finalize=True),
    )
    return cfg


def _layer(*args, device="cuda", **kw):
    return MoELayer(_config(*args, **kw), device=torch.device(device))


def _weights(w1: torch.Tensor, w2: torch.Tensor, act=_SWIGLU) -> MoEWeightPack:
    pack = MoEWeightPack({})
    view = BatchInvariantBf16Config.prepare_weights(
        w1,
        w2,
        num_local_experts=w1.shape[0],
        hidden_size=w1.shape[2],
        intermediate_size=w2.shape[2],
        activation=act,
    )
    pack.prepare_for(BatchInvariantMoeRunner.backend_key, view)
    return pack


def _logits_pack(x: torch.Tensor, logits: torch.Tensor, bias=None) -> MoEActivationPack:
    return MoEActivationPack(
        x,
        None,
        routing_input_mode=RoutingInputMode.FromLogits,
        routing_logits=logits,
        routing_bias=bias,
    )


def _routed_pack(
    x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor, packed: bool = False
) -> MoEActivationPack:
    if packed:
        # the layer's packed mode carries ids and fp32 weights; the runner packs them, rounding the weights to bf16
        return MoEActivationPack(
            x,
            None,
            topk_ids=ids.contiguous(),
            topk_weights=weights.float().contiguous(),
            routing_input_mode=RoutingInputMode.PackedPrecomputed,
        )
    return MoEActivationPack(
        x,
        None,
        topk_ids=ids.contiguous(),
        topk_weights=weights.contiguous(),
        routing_input_mode=RoutingInputMode.UnpackedPrecomputed,
    )


# ----------------------------------------------------------------------------- device-free


def test_backend_is_registered_and_never_a_default_candidate():
    """The config is a known backend of the layer, mapped to its runner, absent from the default candidates (it is
    reached by naming it), and declares the three routing modes and every activation class of the layer."""
    assert BatchInvariantBf16Config in ALL_BACKEND_CONFIGS
    assert _BACKEND_RUNNERS[BatchInvariantBf16Config] is BatchInvariantMoeRunner
    assert not any(
        isinstance(c, BatchInvariantBf16Config) for c in _DEFAULT_BACKEND.candidates
    )
    assert [
        a
        for a in (89, 90, 100, 103, 107, 110, 120, 121)
        if BatchInvariantBf16Config.supported(a)
    ] == [100, 103, 107]
    assert set(BatchInvariantMoeRunner.supported_routing_modes) == {
        RoutingInputMode.FromLogits,
        RoutingInputMode.PackedPrecomputed,
        RoutingInputMode.UnpackedPrecomputed,
    }
    assert set(BatchInvariantMoeRunner.supported_activation_classes) == {
        SwiGLU,
        SwiGLUStep,
        GeGLU,
        GeGLUTanh,
        SiTU,
        PowLU,
        ReLU2,
        Identity,
        GELU,
        ReLU,
        SiLU,
    }
    assert repr(BatchInvariantBf16Config()) == "BatchInvariantBf16Config()"


def test_fingerprint_dimensions_and_classes():
    """``fingerprint("fused_moe", ...)`` takes the geometry, the routing method and the activation; the gated and the
    ungated chain are two classes; an unimplemented routing method and an unknown chain are refused; the routing method
    is a dimension."""
    fp = bi.fingerprint("fused_moe", H=2048, I=768, top_k=8, num_experts=128)
    assert fp.startswith("moe-") and len(fp) == 20
    assert (
        bi.fingerprint(
            "fused_moe",
            H=2048,
            I=768,
            top_k=8,
            num_experts=128,
            method="Renormalize",
            act="swiglu",
        )
        == fp
    )
    assert (
        bi.fingerprint(
            "fused_moe", H=2048, I=768, top_k=8, num_experts=128, act="relu2"
        )
        != fp
    )
    assert (
        bi.fingerprint(
            "fused_moe",
            H=2048,
            I=768,
            top_k=8,
            num_experts=128,
            method=RoutingMethodType.Default,
        )
        != fp
    )
    assert (
        bi.fingerprint(
            "fused_moe",
            H=2048,
            I=768,
            top_k=8,
            num_experts=128,
            method=RoutingMethodType.SigmoidRenorm,
        )
        != fp
    )
    assert bi.fingerprint(
        "fused_moe", H=2048, I=768, top_k=8, num_experts=128
    ) != bi.fingerprint("fused_moe", H=2048, I=768, top_k=8, num_experts=64)
    with pytest.raises(ValueError):
        bi.fingerprint(
            "fused_moe",
            H=2048,
            I=768,
            top_k=8,
            num_experts=128,
            method=RoutingMethodType.MiniMax2,
        )
    with pytest.raises(ValueError):
        bi.fingerprint("fused_moe", H=2048, I=768, top_k=8, num_experts=128, act="tanh")
    # the operator surface's routing terms: TopK, Llama4 / TopKSigmoid (one term), the grouped DeepSeekV3 (the groups a part)
    base = dict(H=2048, I=768, top_k=8, num_experts=128)
    fps = {
        m: bi.fingerprint("fused_moe", method=m, **base)
        for m in (
            RoutingMethodType.TopK,
            RoutingMethodType.TopKSigmoid,
            RoutingMethodType.Sigmoid,
            RoutingMethodType.DeepSeekV3,
        )
    }
    assert len(set(fps.values())) == 4
    assert bi.fingerprint(
        "fused_moe",
        method=RoutingMethodType.Llama4,
        H=2048,
        I=768,
        top_k=1,
        num_experts=128,
    ) == bi.fingerprint(
        "fused_moe",
        method=RoutingMethodType.TopKSigmoid,
        H=2048,
        I=768,
        top_k=1,
        num_experts=128,
    )
    g84 = bi.fingerprint(
        "fused_moe",
        method=RoutingMethodType.DeepSeekV3,
        n_group=8,
        topk_group=4,
        **base,
    )
    assert g84 != fps[RoutingMethodType.DeepSeekV3]
    assert g84 == bi.fingerprint(
        "fused_moe", method="sigmoid_renorm_bias_scaled_g8x4", **base
    )
    assert g84 != bi.fingerprint(
        "fused_moe",
        method=RoutingMethodType.DeepSeekV3,
        n_group=4,
        topk_group=2,
        **base,
    )
    with pytest.raises(ValueError):
        bi.fingerprint(
            "fused_moe", method=RoutingMethodType.TopK, n_group=8, topk_group=4, **base
        )
    # the runner's group shape rule, as a ValueError (never an assertion): a topk_group without n_group, more kept groups
    # than groups, a group count that does not divide the experts; a caller-built method equal to the DeepSeekV3 constant
    # takes the groups
    from flashinfer.fused_moe.batch_invariant import spec as S

    for bad in (
        dict(topk_group=2),
        dict(n_group=4, topk_group=5),
        dict(n_group=3, topk_group=1),
    ):
        with pytest.raises(ValueError) as excinfo:
            bi.fingerprint(
                "fused_moe", method=RoutingMethodType.DeepSeekV3, **bad, **base
            )
        assert "n_group" in str(excinfo.value), bad
    assert g84 == bi.fingerprint(
        "fused_moe",
        method=S.RoutingMethod("sigmoid", True, True, True),
        n_group=8,
        topk_group=4,
        **base,
    )
    assert bi.class_name("fused_moe") == "moe.bf16"


def test_routing_terms_exact_model_orders_and_fill_rules():
    """The operator surface's routing terms in the exact model (the sandbox's statements, device-free): ``TopK`` selects the
    largest logits and weights by them, ``TopKSigmoid`` / ``Llama4`` by their declared sigmoid (the ``Sigmoid`` method's
    weight term under a selection on the logits: equal selections except where the sigmoid saturates); the group-limited
    DeepSeekV3 keeps the groups of the largest two-score sums (not the largest maximum), ties to the lower index, a group with
    fewer than two non-NaN scores never kept while enough are, the fill rules over groups and experts; the exact and the
    vectorised models agree on finite rows; the weight terms of a grouped method print as the ungrouped method's."""
    import math

    from flashinfer.fused_moe.batch_invariant import mterm as term
    from flashinfer.fused_moe.batch_invariant import reference as R
    from flashinfer.fused_moe.batch_invariant import spec as S
    from flashinfer.batch_invariant.fp_interface import exact as fp32

    row = [1.0, 3.0, 3.0, -0.0, 0.0, 2.0, 3.0, 40.0, 41.0, float("-inf")]
    sel, w = R.route_exact(row, 4, S.TOPK)
    assert sel == [8, 7, 1, 2] and w == [41.0, 40.0, 3.0, 3.0]
    sel, w = R.route_exact(row, 3, S.TOPK_SIGMOID)
    assert sel == [8, 7, 1] and w == [
        S.sigmoid_term(R.ExactF32, v) for v in (41.0, 40.0, 3.0)
    ]
    assert R.route_exact(row, 2, S.SIGMOID)[0] == [7, 8] and R.route_exact(
        row, 2, S.TOPK_SIGMOID
    )[0] == [8, 7]
    sel, w = R.route_exact([float("-inf"), 0.0, float("-inf")], 2, S.TOPK)
    assert sel == [1, 0] and w[1] == float("-inf")
    fp = R.ExactF32
    m = S.SIGMOID_BIAS_RENORM_SCALED.with_groups(4, 2)
    q = [9.0, 0.0, 0.0, 0.0, 5.0, 4.9, 0.0, 0.0, 6.0, 6.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]
    assert S.group_scores(fp, q, m) == [9.0, fp32.add(5.0, 4.9), 12.0, 2.0]
    assert S.select_topk_grouped(fp, q, 3, m) == [8, 9, 4]
    assert S.select_topk_grouped(fp, q, 5, m) == [8, 9, 4, 5, 6]
    q2 = [
        3.0,
        3.0,
        0.0,
        0.0,
        3.0,
        3.0,
        0.0,
        0.0,
        3.0,
        3.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ]
    assert S.select_topk_grouped(fp, q2, 4, m) == [0, 1, 4, 5]
    nan = float("nan")
    q3 = [
        nan,
        8.0,
        nan,
        nan,
        5.0,
        4.0,
        0.0,
        0.0,
        1.0,
        1.0,
        1.0,
        1.0,
        nan,
        nan,
        nan,
        nan,
    ]
    gs3 = S.group_scores(fp, q3, m)
    assert math.isnan(gs3[0]) and gs3[1] == 9.0 and gs3[2] == 2.0 and math.isnan(gs3[3])
    assert S.select_topk_grouped(fp, q3, 2, m) == [4, 5]
    assert S.select_topk_grouped(
        fp, q3, 4, S.SIGMOID_BIAS_RENORM_SCALED.with_groups(4, 3)
    ) == [1, 4, 5, 8]
    assert S.select_topk_grouped(fp, [nan] * 16, 3, m) == [0, 1, 2]
    assert S.select_topk([nan, 1.0, nan, 1.0], 3) == [1, 3, 0]
    sel, w = R.route_exact(
        [nan, 2.0, nan, 1.0, nan, nan, nan, nan], 4, S.SOFTMAX_RENORM
    )
    assert sel == [1, 3, 0, 2] and all(math.isnan(v) for v in w)
    sel, w = R.route_exact(
        [0.0] * 8,
        4,
        S.RoutingMethod("sigmoid", False, True, False),
        bias=[nan, 0.5, nan, 0.25, nan, nan, nan, nan],
    )
    assert (
        sel == [1, 3, 0, 2]
        and not math.isnan(w[0])
        and not math.isnan(w[1])
        and math.isnan(w[2])
        and math.isnan(w[3])
    )
    g = torch.Generator().manual_seed(5)
    logits = (torch.randn(12, 64, generator=g) * 2).float()
    logits[0, ::2] = 40.0
    logits[1] = 0.0
    bias = (torch.randn(64, generator=g) * 0.3).float()
    for meth, b_, sc in (
        (S.DEEPSEEK_V3_GROUPED, bias, 2.5),
        (S.TOPK, None, None),
        (S.TOPK_SIGMOID, None, None),
    ):
        ex, ws = R.route_cpu(logits, 6, meth, b_, sc)
        for t in range(12):
            sel, w = R.route_exact(
                logits[t].tolist(), 6, meth, None if b_ is None else b_.tolist(), sc
            )
            assert ex[t].tolist() == sel and ws[t].tolist() == w, (meth.name, t)
    alg = term.TermAlgebra()
    s_g = S.MoESpec(64, 32, 2, 16, m, alg=alg)
    s_u = S.MoESpec(64, 32, 2, 16, S.SIGMOID_BIAS_RENORM_SCALED, alg=alg)
    assert [term.sexpr(t) for t in s_g.routing([3, 9])[1]] == [
        term.sexpr(t) for t in s_u.routing([3, 9])[1]
    ]
    assert term.sexpr(S.MoESpec(64, 32, 2, 16, S.TOPK, alg=alg).weight(1)) == "(l 1)"
    assert term.sexpr(s_g.group_score(3, 1)) == term.sexpr(s_g.group_score(1, 3))
    for bad in (dict(n_group=4, topk_group=5), dict(n_group=4, topk_group=0)):
        with pytest.raises(AssertionError):
            S.RoutingMethod("sigmoid", True, True, True, **bad)


def test_activation_of_covers_every_activation_config():
    """``activation_of`` maps supported configs to their declared chains and rejects Colonels-only ClampedReLU2.
    The listed configurations are distinct classes (distinct fingerprints), and all but the default ``SwiGLU``
    differ from the default class's."""
    import inspect

    from flashinfer.batch_invariant.fp_interface import exact as fp32
    from flashinfer.fused_moe import api as A
    from flashinfer.fused_moe.batch_invariant import spec as S

    classes = {
        c
        for _, c in inspect.getmembers(A, inspect.isclass)
        if issubclass(c, ActivationConfig) and c is not ActivationConfig
    }
    supported = set(BatchInvariantMoeRunner.supported_activation_classes)
    assert len(supported) == 11
    assert classes == supported | {A.ClampedReLU2}
    assert {type(a) for a in ACTIVATIONS} == supported
    with pytest.raises(ValueError, match="no chain for"):
        S.activation_of(A.ClampedReLU2())
    assert len(ACTIVATIONS) == len(ACTIVATION_IDS) == 15
    for cfg in [c() for c in supported] + ACTIVATIONS:
        a = S.activation_of(cfg)
        assert isinstance(a, S.ActSpec) and a.gated == cfg.is_gated, cfg
        assert a.act in (S.ACTS if a.gated else S.UNGATED_ACTS), cfg
        assert len(a.params) == len(S.ACT_PARAMS.get(a.act, ())), cfg
        assert all(v is None or v == fp32.to_f32(v) for v in a.params), cfg
        assert a.chain == ("glu" if a.gated else "act")
    assert S.activation_of(SwiGLU()) == S.ActSpec(True, "silu")
    assert S.activation_of(SwiGLU(alpha=1.0)) == S.ActSpec(True, "silu")
    assert S.activation_of(SwiGLU(alpha=1.702, beta=1.0, limit=7.0)) == S.ActSpec(
        True, "swiglu_oai", (fp32.to_f32(1.702), 1.0, 7.0)
    )
    assert S.activation_of(SiTU()) == S.ActSpec(True, "situ", (4.0, 25.0, None))
    assert S.activation_of(PowLU()) == S.ActSpec(True, "powlu", (2.5, None))
    assert S.activation_of(ReLU2()) == S.ActSpec(False, "relu2")
    assert S.activation_of(SiLU()) == S.ActSpec(False, "silu")
    with pytest.raises(ValueError):
        S.activation_of("swiglu")
    H, I, k, E = 2048, 768, 8, 128
    default = S.spec_fingerprint(H, I, k, E)
    fps = {}
    for cfg in ACTIVATIONS:
        a = S.activation_of(cfg)
        fps[cfg] = S.spec_fingerprint(
            H, I, k, E, S.SOFTMAX_RENORM, "bf16", a.act, a.params, a.gated
        )
        assert fps[cfg].startswith("moe-") and len(fps[cfg]) == 20
    assert len(set(fps.values())) == len(ACTIVATIONS)
    assert fps[SwiGLU()] == default
    assert all(fp != default for cfg, fp in fps.items() if cfg != SwiGLU())


def test_registry_fingerprint_takes_an_activation_config():
    """``fingerprint("fused_moe", ..., act=<ActivationConfig>)`` is the spec's fingerprint of that config's chain for
    every listed configuration; the string forms name the same classes (``"swiglu"`` / ``"relu2"`` the default gated /
    ungated chains, a chain name with ``params`` and ``gated`` the others); the routing method stays a dimension of
    every class."""
    from flashinfer.fused_moe.batch_invariant import spec as S

    H, I, k, E = 2048, 768, 8, 128
    dims = dict(H=H, I=I, top_k=k, num_experts=E)
    for cfg in ACTIVATIONS:
        a = S.activation_of(cfg)
        assert bi.fingerprint("fused_moe", act=cfg, **dims) == S.spec_fingerprint(
            H, I, k, E, S.SOFTMAX_RENORM, "bf16", a.act, a.params, a.gated
        ), cfg
        assert bi.fingerprint(
            "fused_moe", act=cfg, method=RoutingMethodType.Sigmoid, **dims
        ) != bi.fingerprint("fused_moe", act=cfg, **dims), cfg
    default = bi.fingerprint("fused_moe", **dims)
    assert bi.fingerprint("fused_moe", act="swiglu", **dims) == default
    assert bi.fingerprint("fused_moe", act=SwiGLU(), **dims) == default
    assert bi.fingerprint("fused_moe", act="relu2", **dims) == bi.fingerprint(
        "fused_moe", act=ReLU2(), **dims
    )
    assert bi.fingerprint(
        "fused_moe", act="swiglu_oai", params=(1.702, 1.0, 7.0), **dims
    ) == bi.fingerprint(
        "fused_moe", act=SwiGLU(alpha=1.702, beta=1.0, limit=7.0), **dims
    )
    # a name in both tables is the gated chain unless told otherwise
    assert bi.fingerprint("fused_moe", act="gelu", **dims) == bi.fingerprint(
        "fused_moe", act=GeGLU(), **dims
    )
    assert bi.fingerprint(
        "fused_moe", act="gelu", gated=False, **dims
    ) == bi.fingerprint("fused_moe", act=GELU(), **dims)
    assert bi.fingerprint("fused_moe", act=GeGLU(), **dims) != bi.fingerprint(
        "fused_moe", act=GELU(), **dims
    )


def test_prepare_weights_rejects_dimensions_that_disagree_with_the_weights():
    """A supplied ``num_local_experts`` / ``hidden_size`` / ``intermediate_size`` must be the weights' own (``ValueError``
    before any view is built, naming the dimension); the consistent call and the call without dimensions give the view,
    for the gated geometry (``I`` = half of w1's rows) and the ungated one (``I`` = w1's rows)."""
    E, I, H = 4, 16, 32
    w1 = torch.randn(E, 2 * I, H).to(torch.bfloat16)
    w2 = torch.randn(E, H, I).to(torch.bfloat16)
    view = BatchInvariantBf16Config.prepare_weights(
        w1, w2, num_local_experts=E, hidden_size=H, intermediate_size=I
    )
    assert view["w1i"].shape == (E, 2 * I, H) and view["gated"]
    assert BatchInvariantBf16Config.prepare_weights(w1, w2)["w2"].shape == (E, H, I)
    for kw in (
        dict(num_local_experts=E + 1),
        dict(hidden_size=H // 2),
        dict(intermediate_size=2 * I),
    ):
        with pytest.raises(ValueError) as excinfo:
            BatchInvariantBf16Config.prepare_weights(w1, w2, **kw)
        assert next(iter(kw)) in str(excinfo.value)
    w1u = torch.randn(E, I, H).to(torch.bfloat16)
    view_u = BatchInvariantBf16Config.prepare_weights(
        w1u, w2, intermediate_size=I, activation=ReLU2()
    )
    assert not view_u["gated"] and view_u["w1i"].shape == (E, I, H)
    with pytest.raises(ValueError):
        BatchInvariantBf16Config.prepare_weights(
            w1u, w2, intermediate_size=I // 2, activation=ReLU2()
        )
    with pytest.raises(TypeError):
        BatchInvariantBf16Config.prepare_weights(w1[0], w2)


def test_fingerprint_is_bounded_in_the_expert_count():
    """The class identifier hashes its terms as DAGs: at the widest class (1024 experts, top-k 16) the default chain and
    the largest ones (a parameterised ``SwiGLU``, ``SiTU``, ``PowLU``) fingerprint within a bounded time and host memory
    (a routing weight's printed S-expression embeds the softmax sum once per leaf, the combine's once more per slot: a size
    unbounded in the expert count), deterministically and distinctly."""
    import time
    import tracemalloc

    dims = dict(H=4096, I=1536, top_k=16, num_experts=1024)
    fps = set()
    for act in (
        SwiGLU(),
        SwiGLU(alpha=1.702, beta=1.0, limit=7.0),
        SiTU(),
        PowLU(),
        PowLU(m=1.5, limit=4.0),
    ):
        tracemalloc.start()
        t0 = time.monotonic()
        fp = bi.fingerprint("fused_moe", act=act, **dims)
        elapsed = time.monotonic() - t0
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        assert elapsed < 60.0 and peak < 256 * 2**20, (act, elapsed, peak)
        assert fp.startswith("moe-") and fp == bi.fingerprint(
            "fused_moe", act=act, **dims
        )
        fps.add(fp)
    assert len(fps) == 5


def test_ulp_error_counts_subnormal_spacing_at_zero_and_subnormal_references():
    """The accuracy yardstick measures a zero or subnormal reference in the binary32 subnormal spacing: the smallest
    subnormal against zero is one ulp, as is one spacing step between two subnormals and the step above the smallest
    normal; a normal reference keeps its own ulp."""
    from flashinfer.fused_moe.batch_invariant.reference import ulp_error

    tiny, normal = 2.0**-149, 2.0**-126
    assert ulp_error(torch.tensor([tiny]), torch.tensor([0.0])) == 1.0
    assert ulp_error(torch.tensor([3 * tiny]), torch.tensor([2 * tiny])) == 1.0
    assert ulp_error(torch.tensor([normal + tiny]), torch.tensor([normal])) == 1.0
    assert ulp_error(torch.tensor([1.0 + 2.0**-23]), torch.tensor([1.0])) == 1.0


def test_expert_count_bound_at_every_entry_point():
    """Every entry point refuses more than ``MAX_E`` experts before any kernel runs (the plan kernel's shared-memory
    tables are ``MAX_E`` wide, the route kernels' widest bucket is ``MAX_E``): ``permute_plan``, ``grouped_gemm`` and its
    gather form, ``fused_moe`` with weights to prepare and with a ready view, ``MoEWeights.prepare`` /
    ``BatchInvariantBf16Config.prepare_weights``, ``route`` and ``route_plan``; the bound itself is taken."""
    import dataclasses

    from flashinfer.fused_moe.batch_invariant import api
    from flashinfer.fused_moe.batch_invariant.blocks.scheduler import MAX_E
    from flashinfer.fused_moe.batch_invariant.schedule import grouped_knobs

    E, bf16 = MAX_E + 1, torch.bfloat16
    ids = torch.zeros(2, 2, dtype=torch.int32)
    x = torch.zeros(2, 8, dtype=bf16)
    scales = torch.ones(2, 2)
    w1, w2 = torch.zeros(E, 16, 8, dtype=bf16), torch.zeros(E, 8, 8, dtype=bf16)
    with pytest.raises(ValueError):
        api.permute_plan(ids, E)
    with pytest.raises(ValueError):
        api.MoEWeights.prepare(w1, w2)
    with pytest.raises(ValueError):
        BatchInvariantBf16Config.prepare_weights(w1, w2)
    with pytest.raises(ValueError):
        api.fused_moe(x, ids, scales, (w1, w2))
    with pytest.raises(ValueError):
        api.fused_moe(x, ids, scales, api.MoEWeights(w1, w2))
    cfg = grouped_knobs()[0]
    counts = torch.zeros(E, dtype=torch.int32)
    with pytest.raises(ValueError):
        api.grouped_gemm(x, w2, counts, cfg)
    with pytest.raises(ValueError):
        api.grouped_gemm_gather(
            x,
            torch.zeros(4, dtype=torch.int32),
            2,
            w2,
            counts,
            dataclasses.replace(cfg, swap_ab=True),
        )
    logits = torch.zeros(2, E)
    with pytest.raises(ValueError):
        api.route(logits, 2)
    with pytest.raises(ValueError):
        api.route_plan(logits, 2)
    w1m, w2m = (
        torch.zeros(MAX_E, 16, 8, dtype=bf16),
        torch.zeros(MAX_E, 8, 8, dtype=bf16),
    )
    assert api.MoEWeights.prepare(w1m, w2m).num_experts == MAX_E


def test_grouped_method_names_are_validated():
    """A method NAME with a group suffix (``<method>_g<n>x<t>``) goes through the validation of the enum form: the groups
    are a term of the DeepSeekV3 method alone and the shape rule holds over the experts and slots (``ValueError``, never an
    assertion), at the fingerprint and at ``route`` / ``route_plan``; the name form fingerprints as the enum form with the
    groups; a ``RoutingMethod`` carrying groups is validated the same way; an unknown name is a ``ValueError`` at the public
    entries and a ``KeyError`` from the table."""
    from flashinfer.fused_moe.batch_invariant import api
    from flashinfer.fused_moe.batch_invariant import spec as S

    base = dict(H=2048, I=768, top_k=8, num_experts=128)
    g84 = bi.fingerprint(
        "fused_moe",
        method=RoutingMethodType.DeepSeekV3,
        n_group=8,
        topk_group=4,
        **base,
    )
    assert g84 == bi.fingerprint(
        "fused_moe", method="sigmoid_renorm_bias_scaled_g8x4", **base
    )
    assert g84 == bi.fingerprint(
        "fused_moe",
        method="sigmoid_renorm_bias_scaled_g8x4",
        n_group=8,
        topk_group=4,
        **base,
    )
    assert g84 == bi.fingerprint(
        "fused_moe", method=S.SIGMOID_BIAS_RENORM_SCALED.with_groups(8, 4), **base
    )
    for method, kw in (
        (
            "sigmoid_renorm_bias_scaled_g8x4",
            dict(num_experts=100),
        ),  # 8 groups do not divide 100
        ("softmax_renorm_g4x2", {}),  # groups on the softmax score
        ("sigmoid_renorm_g4x2", {}),  # a sigmoid method that is not DeepSeekV3's
        ("sigmoid_renorm_bias_scaled_g4x8", {}),  # more kept groups than groups
        ("sigmoid_renorm_bias_scaled_g1x1", {}),  # one group is no group stage
        ("sigmoid_renorm_bias_scaled_g32x4", {}),  # more groups than the kernels hold
        ("no_such_method", {}),
        (S.SIGMOID_RENORM.with_groups(4, 2), {}),
        (S.SIGMOID_BIAS_RENORM_SCALED.with_groups(32, 4), {}),
        (
            "sigmoid_renorm_bias_scaled_g8x4",
            dict(n_group=4, topk_group=2),
        ),  # name and keywords disagree
    ):
        with pytest.raises(ValueError):
            bi.fingerprint("fused_moe", method=method, **{**base, **kw})
    logits = torch.zeros(2, 128)
    for method in (
        "softmax_renorm_g4x2",
        "sigmoid_renorm_g4x2",
        "no_such_method",
        S.SIGMOID_RENORM.with_groups(4, 2),
    ):
        with pytest.raises(ValueError):
            api.route(logits, 8, method)
        with pytest.raises(ValueError):
            api.route_plan(logits, 8, method)
    with pytest.raises(ValueError):
        api.route(
            torch.zeros(2, 100),
            8,
            "sigmoid_renorm_bias_scaled_g8x4",
            torch.zeros(100),
            1.0,
        )
    assert S.method_named(
        "sigmoid_renorm_bias_scaled_g4x2"
    ) == S.SIGMOID_BIAS_RENORM_SCALED.with_groups(4, 2)
    assert S.group_rule_error(S.SOFTMAX_RENORM, 128, 8) is None
    with pytest.raises(KeyError):
        S.METHODS["no_such_method"]


def test_slot_count_bound_at_every_entry_point():
    """``1 <= top_k <= min(num_experts, MAX_TOP_K)`` (the route kernels' selection, the plan / gather / combine kernels'
    fold) at the fingerprint (its expert bound too) and at every entry point that takes a slot count: ``fused_moe`` and
    ``permute_plan`` from the ids' second dimension (a shard's ``k`` is the global routing's, so the local expert count
    does not bound it there), ``route`` / ``route_plan`` and ``combine_unfinalized``; ``ValueError`` before any kernel."""
    from flashinfer.fused_moe.batch_invariant import api
    from flashinfer.fused_moe.batch_invariant import spec as S
    from flashinfer.fused_moe.batch_invariant.blocks.scheduler import MAX_E

    assert S.MAX_TOP_K == 16
    dims = dict(H=2048, I=768, top_k=8, num_experts=128)
    for kw in (
        dict(top_k=17),
        dict(top_k=0),
        dict(top_k=9, num_experts=8),
        dict(num_experts=MAX_E + 1),
        dict(num_experts=0),
    ):
        with pytest.raises(ValueError):
            bi.fingerprint("fused_moe", **{**dims, **kw})
    assert bi.fingerprint(
        "fused_moe", H=2048, I=768, top_k=16, num_experts=MAX_E
    ).startswith("moe-")
    bf16 = torch.bfloat16
    x = torch.zeros(2, 8, dtype=bf16)
    w1, w2 = torch.zeros(4, 16, 8, dtype=bf16), torch.zeros(4, 8, 8, dtype=bf16)
    for kk in (17, 0):
        ids = torch.zeros(2, kk, dtype=torch.int32)
        scales = torch.ones(2, kk)
        with pytest.raises(ValueError):
            api.fused_moe(x, ids, scales, (w1, w2))
        with pytest.raises(ValueError):
            api.permute_plan(ids, 4)
        with pytest.raises(ValueError):
            api.combine_unfinalized(
                torch.zeros(4, 8, dtype=bf16),
                scales,
                torch.zeros(2 * kk, dtype=torch.int32),
            )
        with pytest.raises(ValueError):
            api.route(torch.zeros(2, 32), kk)
        with pytest.raises(ValueError):
            api.route_plan(torch.zeros(2, 32), kk)
    with pytest.raises(ValueError):
        api.route(torch.zeros(2, 8), 9)  # above the expert count
    # the fold op's other contracts: the weights' dtype, the map's size
    with pytest.raises(TypeError):
        api.combine_unfinalized(
            torch.zeros(4, 8, dtype=bf16),
            torch.ones(2, 2, dtype=torch.float16),
            torch.zeros(4, dtype=torch.int32),
        )
    with pytest.raises(TypeError):
        api.combine_unfinalized(
            torch.zeros(4, 8, dtype=bf16),
            torch.ones(2, 2),
            torch.zeros(3, dtype=torch.int32),
        )


def test_swapped_body_waits_before_its_group_tables_under_every_trigger_placement(
    monkeypatch,
):
    """The swapped body, box and gather forms alike, waits for the preceding grid before its group tables read the plan's
    counts (the wait precedes the tables in the kernel's source), so no trigger placement of the chain is excluded for it:
    the builder accepts both forms under every placement. The body carries both trigger sites as the grouped body does:
    the early one right after the wait and before the tables, the late one after the producer's tile loop."""
    import inspect

    from flashinfer.fused_moe.batch_invariant import pdl
    from flashinfer.fused_moe.batch_invariant.blocks import swap
    from flashinfer.fused_moe.batch_invariant.blocks.swap import SwappedGroupedGemm
    from flashinfer.fused_moe.batch_invariant.schedule import swapped_knobs

    cfg = swapped_knobs()[0]
    src = inspect.getsource(SwappedGroupedGemm.kernel)
    wait, tables = src.index("griddepcontrol_wait()"), src.index("build_group_tables")
    assert wait < src.index("pdl.trigger_early()") < tables
    assert src.count("pdl.trigger_early()") == 1
    assert "pdl.trigger_late()" in inspect.getsource(swap)
    assert not hasattr(pdl, "BOX_FORM_TRIGGERS")
    for placement in ("none", "late", "early"):
        monkeypatch.setattr(pdl, "TRIGGER", placement)
        SwappedGroupedGemm(cfg, "plain")
        SwappedGroupedGemm(cfg, "plain", gather=True)


def test_combine_oracle_treats_a_dropped_slot_as_zero():
    """The vectorised combine oracle folds a dropped slot (``dest = -1``) as the term ``+0`` -- never the last row of
    ``y`` by negative indexing -- so it equals the exact per-element fold with that slot's product zeroed, and a token
    whose slots are all dropped is the zero row."""
    from flashinfer.fused_moe.batch_invariant import reference as R
    from flashinfer.fused_moe.batch_invariant import spec as S

    T, k, H = 6, 4, 16
    g = torch.Generator().manual_seed(12)
    y = torch.randn(T * k, H, generator=g).to(torch.bfloat16)
    w = torch.randn(T, k, generator=g)
    dest = torch.arange(T * k, dtype=torch.int32).view(T, k)
    dest[1, 2] = -1
    dest[3, :] = -1
    dest[4, 0] = -1
    out = R.combine_cpu(y, dest, w)
    yf = y.float()
    for t in range(T):
        for h in range(H):
            ys = [
                yf[dest[t, r], h].item() if dest[t, r] >= 0 else 0.0 for r in range(k)
            ]
            ref = S.combine_elem(R.ExactF32, ys, w[t].tolist())
            assert out[t, h].item() == ref, (t, h)
    assert torch.all(out[3] == 0)
    # a negative index would have folded the last row in at the dropped slots
    naive = R.combine_cpu(
        y, torch.where(dest < 0, torch.full_like(dest, T * k - 1), dest), w
    )
    assert not torch.equal(bits(naive[1]), bits(out[1]))


def test_vectorised_e5m2_conversion_matches_the_exact_backend():
    """``TorchF32.cvt_out(., "e5m2")`` is the exact backend's ``cvt.rn.satfinite.e5m2x2.f32`` (RNE, the magnitudes
    beyond the largest finite value saturate to it, infinities included, NaN stays NaN) on every finite bf16 value and the
    saturation boundary; the e4m3 path is unchanged."""
    from flashinfer.batch_invariant.fp_interface import exact as fp32
    from flashinfer.fused_moe.batch_invariant import reference as R

    vals = (
        torch.arange(0, 2**16, dtype=torch.int32)
        .to(torch.int16)
        .view(torch.bfloat16)
        .float()
    )
    vals = torch.cat(
        [
            vals[torch.isfinite(vals)],
            torch.tensor([57344.0, 61440.0, 61441.0, 65536.0, 3e38, -3e38]),
        ]
    )
    got = R.TorchF32.cvt_out(vals, "e5m2")
    ref = torch.tensor([fp32.to_fp8(v, "e5m2") for v in vals.tolist()])
    assert torch.equal(bits(got), bits(ref))
    special = torch.tensor([float("inf"), -float("inf"), float("nan")])
    sp = R.TorchF32.cvt_out(special, "e5m2")
    assert sp[0].item() == 57344.0 and sp[1].item() == -57344.0 and torch.isnan(sp[2])
    assert R.ExactF32.cvt_out(61440.0, "e5m2") == 57344.0
    assert torch.equal(
        bits(R.TorchF32.cvt_out(vals, "e4m3")),
        bits(torch.tensor([fp32.to_fp8(v, "e4m3") for v in vals.tolist()])),
    )


def test_ranking_is_memoised_per_token_count():
    """``rank_grouped`` (the dispatcher's enumeration, acceptance and pricing of both record spaces) is memoised on its
    scalar arguments: a repeated call is a cache hit returning an equal list, and ``default_configs`` (the ``fused_moe``
    path without records) hits twice per call; the lists are copies (a caller cannot alter the cache)."""
    from flashinfer.fused_moe.batch_invariant.schedule import (
        _rank_grouped,
        default_configs,
        rank_grouped,
    )

    _rank_grouped.cache_clear()
    args = (7, 1536, 2048, 128, "swiglu", 212, "sm_107", 3)
    a = rank_grouped(*args, n_active=56)
    misses = _rank_grouped.cache_info().misses
    b = rank_grouped(*args, n_active=56)
    assert b == a and b is not a and len(a) == 3
    assert _rank_grouped.cache_info().hits == 1
    assert _rank_grouped.cache_info().misses == misses
    a.clear()
    assert rank_grouped(*args, n_active=56) == b
    c = default_configs(1, 8, 2048, 768, 128, 212, "sm_107")
    hits = _rank_grouped.cache_info().hits
    assert default_configs(1, 8, 2048, 768, 128, 212, "sm_107") == c
    assert _rank_grouped.cache_info().hits == hits + 2


def test_tuned_records_keep_the_pick_and_gemm2s_two_objects():
    """What the runners hand the autotuner per GEMM (``schedule.tuned_head`` on GEMM2's ranked list): in rank order, the
    records of the first ``TUNE_OBJECTS_GEMM2`` compiled objects (a grouped record's raster twin is its record's object, a
    swapped record its own), the first record always; GEMM1's list is the ranked one. Over every class's runner at a
    spread of shapes, token counts and both parts, device-free: each list starts with the ranking's first record (the
    dispatcher's pick is untouched), is a part of the ranked list in its order, and what is left out is a further object."""
    import dataclasses

    from flashinfer.fused_moe import (
        BatchInvariantFp4Config,
        BatchInvariantFp8BlockConfig,
        BatchInvariantFp8PerTensorConfig,
        QuantFormat,
    )
    from flashinfer.fused_moe.batch_invariant import schedule as S
    from flashinfer.fused_moe.batch_invariant.runner_fp4 import BatchInvariantFp4Runner
    from flashinfer.fused_moe.batch_invariant.runner_fp8 import (
        BatchInvariantFp8PerTensorRunner,
    )
    from flashinfer.fused_moe.batch_invariant.runner_fp8_block import (
        BatchInvariantFp8BlockRunner,
    )
    from flashinfer.fused_moe.batch_invariant.runner_fp8bs import (
        _configs_from_tactic_bs,
    )
    from flashinfer.gemm.batch_invariant.generator import Knobs

    assert S.TUNE_OBJECTS_GEMM2 == 2
    gm = Knobs((128, 256), (1, 2), False, True, "m", 1)
    gn = dataclasses.replace(gm, raster_along="n")
    g2 = Knobs((128, 192), (1, 2), False, True, "m", 1)
    g3 = Knobs((256, 256), (2, 1), True, True, "m", 1)
    s8, s16, s32 = (
        Knobs((128, tn), (1, 1), False, True, "m", 1, swap_ab=True)
        for tn in (8, 16, 32)
    )
    assert S.object_key(gm) == S.object_key(gn) == gm and S.object_key(s8) == s8
    assert S.tuned_head([gm, gn, g2]) == [
        gm,
        gn,
        g2,
    ]  # two objects: the twin compiles nothing
    assert S.tuned_head([gm, g2, g3]) == [gm, g2]
    assert S.tuned_head([s8, s16, s32]) == [s8, s16]
    assert S.tuned_head([gm, s8, gn, g2, s16]) == [gm, s8, gn]
    assert S.tuned_head([gm, g2, g3], 1) == [gm] and S.tuned_head([]) == []

    def check(ranked, tuned, where):
        (r1, r2), (t1, t2) = ranked, tuned
        assert t1 == r1 and t2 == S.tuned_head(r2), where
        assert t2 and t2[0] == r2[0] and [c for c in r2 if c in t2] == t2, where
        assert len({S.object_key(c) for c in t2}) <= S.TUNE_OBJECTS_GEMM2, where
        kept = {S.object_key(c) for c in t2}
        assert all(S.object_key(c) not in kept for c in r2 if c not in t2), where

    def config(quant, backend, k, E, I):
        return MoEConfig(
            routing=RoutingConfig(
                num_experts=E, top_k=k, method=RoutingMethodType.Renormalize
            ),
            quant=quant,
            experts=ExpertConfig(intermediate_size=I),
            activation=_SWIGLU,
            backend=BackendOptions((backend,)),
        )

    Q = QuantFormat
    dev = torch.device("cuda", 0)
    fp8 = QuantConfig(weight=Q.FP8PerTensor, activation=Q.FP8PerTensor)
    block = {
        name: QuantConfig(weight=getattr(Q, name), activation=getattr(Q, name))
        for name in ("MXFP8", "DeepSeekFp8")
    }
    fp4 = {
        "nvfp4": QuantConfig(weight=Q.NVFP4, activation=Q.NVFP4),
        "mxfp4": QuantConfig(weight=Q.MXFP4, activation=Q.MXFP4),
        "mxfp4w8a": QuantConfig(weight=Q.MXFP4, activation=Q.MXFP8),
    }
    checked = shortened = 0
    for family, sms, k64 in (("sm_107", 212, "_k64"), ("sm_100", 148, "")):
        for H, I, E, k in (
            (256, 128, 16, 4),
            (1024, 512, 64, 6),
            (2048, 768, 128, 8),
            (7168, 2048, 256, 8),
        ):
            base = [
                BatchInvariantMoeRunner(
                    config(QuantConfig(), BatchInvariantBf16Config(), k, E, I), dev
                ),
                BatchInvariantFp8PerTensorRunner(
                    config(fp8, BatchInvariantFp8PerTensorConfig(), k, E, I), dev
                ),
                BatchInvariantFp8BlockRunner(
                    config(block["MXFP8"], BatchInvariantFp8BlockConfig(), k, E, I), dev
                ),
            ]
            base[2]._in_fmt = "mxfp8" + k64
            bs = BatchInvariantFp8BlockRunner(
                config(block["DeepSeekFp8"], BatchInvariantFp8BlockConfig(), k, E, I),
                dev,
            )
            four = {
                name: BatchInvariantFp4Runner(
                    config(q, BatchInvariantFp4Config(), k, E, I), dev
                )
                for name, q in fp4.items()
            }
            four["mxfp4w8a"]._in_fmt = "mxfp4w8a" + k64
            for r in base + [bs] + list(four.values()):
                r._part = (sms, family)  # the ranking's part, as the build sets it
            for T in (1, 8, 64, 300, 4096, 16384):
                for r in base:
                    r._hidden = H
                    ranked, tuned = r._ranked(T), r._tuned_records(T)
                    check(ranked, tuned, (type(r).__name__, family, H, T))
                    assert (tuned[0][0], tuned[1][0]) == r._pick(T)
                    checked += 1
                    shortened += len(tuned[1]) < len(ranked[1])
                for blk in (128, 32):
                    default = bs._fused_default(T, blk)
                    pairs = [_configs_from_tactic_bs(t) for t in bs._tactics(T, H, blk)]
                    # the 128-wide class lists both requantization spellings, the dispatcher's first; the rule holds
                    # per spelling
                    spellings = list(dict.fromkeys(p[2] for p in pairs))
                    where = ("fp8bs", blk, family, H, T)
                    assert spellings == (
                        [default, not default] if blk == 128 else [False]
                    ), where
                    for fused in spellings:
                        mine = [p for p in pairs if p[2] == fused]
                        ranked = bs._ranked_bs(T, H, blk, fused)
                        tuned = (
                            list(dict.fromkeys(p[0] for p in mine)),
                            list(dict.fromkeys(p[1] for p in mine)),
                        )
                        check(ranked, tuned, where + (fused,))
                        assert len(mine) == len(tuned[0]) * len(tuned[1]), where
                        shortened += len(tuned[1]) < len(ranked[1])
                    assert pairs[0] == bs._default(T, H, blk)
                    checked += 1
                for name, r in four.items():
                    for gather_form in (
                        (False, True) if name != "mxfp4w8a" else (False,)
                    ):
                        ranked = r._ranked(T, H, gather_form)
                        tuned = r._tuned_records(T, H, gather_form)
                        where = (name, family, H, T, gather_form)
                        check(ranked, tuned, where)
                        shortened += len(tuned[1]) < len(ranked[1])
                        assert (tuned[0][0], tuned[1][0]) == (
                            ranked[0][0],
                            ranked[1][0],
                        )
                        checked += 1
    assert checked == 2 * 4 * 6 * (3 + 2 + 5) and shortened > 0


def test_powlu_chain_normalises_subnormal_gates():
    """The declared log scales a positive subnormal gate into the normal range before its mantissa / exponent split, so
    the PowLU chain at the smallest subnormals lands within a few binary32 ulps of the activation's definition (its
    value in binary64) as it does at normal gates, wherever the power stays inside the declared exp's range (below it
    the chain is the clamp's value, as documented); the exact and the vectorised chains agree there; the gate ``0``
    (and ``-0``) gives ``+0``."""
    import math

    from flashinfer.fused_moe.batch_invariant import reference as R
    from flashinfer.fused_moe.batch_invariant import spec as S

    gates = [
        2.0**-149,
        3 * 2.0**-149,
        2.0**-140,
        2.0**-130,
        2.0**-127,
        2.0**-126,
        2.0**-125,
        0.3,
    ]
    checked = 0
    for m, limit in ((0.5, None), (1.5, 4.0), (2.5, None)):
        for gate in gates:
            v = S.glu_pre(R.ExactF32, gate, 1.0, "powlu", (m, limit))
            e = m / (math.sqrt(gate) + 1)
            if e * math.log(gate) < S.EXP_MIN + 1:
                continue  # the power underflows the declared exp's range: the clamp's value
            ref = gate**e / (1 + math.exp(-gate))
            assert abs(v - ref) <= 2.0**-14 * ref, (m, limit, gate, v, ref)
            checked += 1
        vec = R.glu_cpu_act(
            torch.tensor(gates + [0.0, -0.0]),
            torch.ones(len(gates) + 2),
            "powlu",
            (m, limit),
        )
        exact = [
            S.glu_elem(R.ExactF32, gi, 1.0, "powlu", "bf16", (m, limit))
            for gi in gates + [0.0, -0.0]
        ]
        assert torch.equal(bits(vec), bits(torch.tensor(exact).to(torch.bfloat16)))
        assert (
            vec[-1].item() == 0 and vec[-2].item() == 0 and not torch.signbit(vec[-1])
        )
    assert checked >= 8


def test_nan_logits_in_the_exact_model_are_skipped_by_the_normalisation():
    """The spec's NaN rule, device-free: under the softmax methods a NaN logit is skipped by the row maximum and its term
    is ``+0`` (the same row with the NaN logits at ``-inf`` gives the bits: the clamped exp's terms are absorbed exactly
    by the finite partial sums at these magnitudes); under the sigmoid and logit methods its selection score is NaN
    (never selected, where the declared exp of a NaN would have made a finite score) and the row without it selects and
    weights the same experts; when fewer than ``k`` logits are non-NaN the fill rule takes the lowest untaken experts
    with NaN weights, the finite slots keeping their weights under the methods without renormalisation; the vectorised
    and the exact models agree on finite rows."""
    import math

    from flashinfer.fused_moe.batch_invariant import reference as R
    from flashinfer.fused_moe.batch_invariant import spec as S

    nan, ninf = float("nan"), float("-inf")
    bias = [0.1, -0.2, 0.05, 0.3, -0.1, 0.2, 0.0, -0.3]
    row = [1.0, nan, 2.0, 3.0, nan, -1.0, 0.5, 2.5]
    masked = [ninf if v != v else v for v in row]
    sub = [v for v in row if v == v]
    sub_bias = [b for v, b in zip(row, bias, strict=True) if v == v]
    keep = [e for e, v in enumerate(row) if v == v]
    for meth, b_, sc in (
        (S.SOFTMAX, None, None),
        (S.SOFTMAX_RENORM, None, None),
        (S.SIGMOID, None, None),
        (S.SIGMOID_RENORM, None, None),
        (S.SIGMOID_BIAS_RENORM_SCALED, bias, 1.75),
        (S.TOPK, None, None),
        (S.TOPK_SIGMOID, None, None),
    ):
        sel, w = R.route_exact(row, 3, meth, b_, sc)
        if meth.score == "softmax":
            sel_s, w_s = R.route_exact(masked, 3, meth, b_, sc)
            assert sel == sel_s and w == w_s, meth.name
        else:
            sel_s, w_s = R.route_exact(sub, 3, meth, sub_bias if b_ else None, sc)
            assert sel == [keep[e] for e in sel_s] and w == w_s, meth.name
        assert 1 not in sel and 4 not in sel
    sel, w = R.route_exact([nan, 1.0, nan, 3.0], 3, S.SOFTMAX)
    assert sel == [3, 1, 0] and math.isnan(w[2])
    assert w[:2] == R.route_exact([ninf, 1.0, ninf, 3.0], 2, S.SOFTMAX)[1]
    sel, w = R.route_exact([nan, 1.0, nan, 3.0], 3, S.SIGMOID)
    assert (
        sel == [3, 1, 0]
        and math.isnan(w[2])
        and w[:2] == R.route_exact([1.0, 3.0], 2, S.SIGMOID)[1]
    )
    sel, w = R.route_exact([nan, 1.0, nan, 3.0], 3, S.SOFTMAX_RENORM)
    assert sel == [3, 1, 0] and all(math.isnan(v) for v in w)
    assert R.ExactF32.rowmax(nan, 1.0, nan) == 1.0 and math.isnan(
        R.ExactF32.rowmax(nan, nan)
    )
    assert R.TorchF32.rowmax(
        torch.tensor([nan, 2.0]), torch.tensor([1.0, nan])
    ).tolist() == [1.0, 2.0]
    g = torch.Generator().manual_seed(4)
    logits = (torch.randn(8, 16, generator=g) * 2).float()
    for meth in (S.SOFTMAX, S.SIGMOID_RENORM, S.TOPK):
        ex, ws = R.route_cpu(logits, 4, meth)
        for t in range(8):
            sel, w = R.route_exact(logits[t].tolist(), 4, meth)
            assert ex[t].tolist() == sel and ws[t].tolist() == w, (meth.name, t)


def _adversarial_accumulators(
    limits: list[float], n_random: int, seed: int
) -> torch.Tensor:
    """fp32 accumulators that move the chains' branches: zeros of both signs, the smallest subnormals, +-1, small and
    large magnitudes up to the format's edge, the declared exp's clamp edges, the configuration's clamp limits with their
    binary32 neighbours, and randn values with spread exponents."""
    f32 = torch.float32
    inf = torch.tensor(float("inf"), dtype=f32)
    edges = []
    for lim in limits:
        t = torch.tensor(float(lim), dtype=f32)
        up, down = torch.nextafter(t, inf), torch.nextafter(t, -inf)
        edges += [t, -t, up, down, -up, -down]
    special = torch.tensor(
        [
            0.0,
            -0.0,
            2.0**-149,
            -(2.0**-149),
            2.0**-127,
            -(2.0**-127),
            1e-30,
            -1e-30,
            1e-3,
            -1e-3,
            0.5,
            -0.5,
            1.0,
            -1.0,
            2.0,
            -2.0,
            8.0,
            -8.0,
            87.0,
            -87.0,
            88.0,
            -88.0,
            89.0,
            -89.0,
            1e4,
            -1e4,
            1e30,
            -1e30,
            3.0e38,
            -3.0e38,
        ],
        dtype=f32,
    )
    g = torch.Generator().manual_seed(seed)
    rnd = torch.randn(n_random, generator=g) * torch.exp2(
        torch.randint(-12, 12, (n_random,), generator=g).float()
    )
    parts = [special, rnd.to(f32)]
    if edges:
        parts.insert(1, torch.stack(edges))
    return torch.cat(parts)


@pytest.mark.parametrize("act", ACTIVATIONS, ids=ACTIVATION_IDS)
def test_vectorised_and_exact_chains_agree_on_adversarial_accumulators(act):
    """The vectorised CPU chain (``glu_cpu_act`` / ``act_cpu`` through ``TorchF32``) and the exact one (``glu_elem`` /
    ``act_elem`` through ``ExactF32``: Fractions, one rounding per op) give the same bf16 bits on adversarial fp32
    accumulators -- zeros of both signs, subnormals, +-1, the exp clamp's edges, the configuration's clamp limits and
    their neighbours, magnitudes up to the format's edge, spread random values -- for every listed configuration. The
    vectorised chain is the GPU suites' oracle; this pins it to the ground truth."""
    from flashinfer.fused_moe.batch_invariant import reference as R
    from flashinfer.fused_moe.batch_invariant import spec as S

    a = S.activation_of(act)
    limits = [p for p in a.params if p is not None]
    g = _adversarial_accumulators(limits, 160, seed=20)
    u = torch.roll(_adversarial_accumulators(limits, 160, seed=21), 5)
    if a.gated:
        vec = R.glu_cpu_act(g, u, a.act, a.params)
        exact = [
            S.glu_elem(R.ExactF32, gi, ui, a.act, "bf16", a.params)
            for gi, ui in zip(g.tolist(), u.tolist(), strict=True)
        ]
    else:
        vec = R.act_cpu(g, a.act, a.params)
        exact = [
            S.act_elem(R.ExactF32, gi, a.act, "bf16", a.params) for gi in g.tolist()
        ]
    assert vec.dtype == torch.bfloat16 and vec.shape == g.shape
    # the exact values are bf16 values already: the conversion is the identity
    ex = torch.tensor(exact, dtype=torch.float32).to(torch.bfloat16)
    bad = (bits(vec) != bits(ex)).nonzero().flatten()[:8].tolist()
    assert not bad, [
        (i, g[i].item(), u[i].item() if a.gated else None, vec[i].item(), ex[i].item())
        for i in bad
    ]


def _powlu_torch(gate: torch.Tensor, up: torch.Tensor, act: PowLU) -> torch.Tensor:
    """FlashInfer's torch reference has no PowLU branch: the activation's definition in torch,
    ``g > 0 ? g ** (m / (sqrt(g) + 1)) * sigmoid(g) : g * sigmoid(g)``, then the optional limit (the gate branch
    clamped to ``(-inf, limit]``, the linear one to ``[-limit, limit]``)."""
    pos = gate.clamp(min=0)
    powered = pos ** (act.m / (pos.sqrt() + 1))
    res = torch.where(
        gate > 0, powered * torch.sigmoid(gate), gate * torch.sigmoid(gate)
    )
    if act.limit is not None:
        res = res.clamp(max=act.limit)
        up = up.clamp(min=-act.limit, max=act.limit)
    return (res * up).to(torch.bfloat16)


@pytest.mark.parametrize("act", ACTIVATIONS, ids=ACTIVATION_IDS)
def test_chains_are_plausible_against_the_torch_reference(act):
    """An observation, not a promise of the class: on moderate random accumulators the declared chain lands within a
    loose bound of FlashInfer's torch reference of the activation (``compute_reference_activation`` on the canonical
    ``[up, gate]`` layout; PowLU, which that reference lacks, written here from the activation's definition): max |error|
    at most the larger of 2 bf16 ulps of the reference's magnitude and 1e-2. The class's guarantee is the bitwise
    agreement with its own exact spec (the tests above and the GPU suites); this test only says the spec computes the
    activation it is named after."""
    from flashinfer.fused_moe.batch_invariant import reference as R
    from flashinfer.fused_moe.batch_invariant import spec as S
    from tests.moe.utils import compute_reference_activation

    I, rows = 256, 48
    gen = torch.Generator().manual_seed(30)
    a = S.activation_of(act)
    if a.gated:
        values = torch.randn(rows, 2 * I, generator=gen) * 2  # [up, gate] in fp32
        up, gate = values.split(I, dim=-1)
        ours = R.glu_cpu_act(gate, up, a.act, a.params)
        ref = (
            _powlu_torch(gate, up, act)
            if isinstance(act, PowLU)
            else compute_reference_activation(values, act, I)
        )
    else:
        values = torch.randn(rows, I, generator=gen) * 2
        ours = R.act_cpu(values, a.act, a.params)
        ref = compute_reference_activation(values, act, I)
    assert ours.dtype == ref.dtype == torch.bfloat16 and ours.shape == ref.shape
    assert torch.isfinite(ours.float()).all()
    err = (ours.float() - ref.float()).abs()
    mag = ref.float().abs().clamp_min(2.0**-126)
    ulp = torch.exp2(torch.floor(torch.log2(mag)) - 7)  # the bf16 ulp at the reference
    tol = torch.maximum(2 * ulp, torch.full_like(ulp, 1e-2))
    worst = (err / tol).max().item()
    assert worst <= 1.0, (act, worst, err.max().item())


def test_routing_method_map_matches_the_spec():
    """The FlashInfer routing methods the class implements map onto the spec's methods with the same semantics; the
    rest are absent (the runner refuses them for ``FromLogits``)."""
    from flashinfer.fused_moe.batch_invariant import spec as S

    m = S.METHOD_OF_FLASHINFER
    assert m[RoutingMethodType.Default] is S.SOFTMAX
    assert m[RoutingMethodType.Renormalize] is S.SOFTMAX_RENORM
    assert (
        m[RoutingMethodType.RenormalizeNaive] is S.SOFTMAX_RENORM
    )  # softmax -> top-k -> divide by the top-k sum: the same dataflow
    assert m[RoutingMethodType.Sigmoid] is S.SIGMOID
    assert m[RoutingMethodType.SigmoidRenorm] is S.SIGMOID_RENORM
    assert m[RoutingMethodType.DeepSeekV3] is S.SIGMOID_BIAS_RENORM_SCALED
    assert m[RoutingMethodType.TopK] is S.TOPK
    assert (
        m[RoutingMethodType.Llama4] is S.TOPK_SIGMOID
    )  # the top-1 of the logits with its sigmoid as the weight
    assert m[RoutingMethodType.TopKSigmoid] is S.TOPK_SIGMOID
    assert (
        RoutingMethodType.MiniMax2 not in m
    )  # its renormalisation adds an epsilon: another term
    assert S.TOPK.name == "topk" and S.TOPK_SIGMOID.name == "topk_sigmoid"
    assert S.SIGMOID_BIAS_RENORM_SCALED.with_groups(8, 4) == S.DEEPSEEK_V3_GROUPED
    assert S.METHODS[
        "sigmoid_renorm_bias_scaled_g4x2"
    ] == S.SIGMOID_BIAS_RENORM_SCALED.with_groups(4, 2)


def test_launch_tile_bound_dominates_the_scheduler_total():
    """The persistent grid's clip: the static bound on a launch's cluster tiles is at least the scheduler's total -- the sum
    over experts of ceil(count / cluster rows), times the N tiles -- for every record of both spaces over random count vectors
    (empty experts, one-row experts, one expert holding everything), and it is tight at one row per active expert."""
    import random

    from flashinfer.fused_moe.batch_invariant.schedule import (
        grouped_knobs,
        launch_tile_bound,
        swapped_knobs,
    )

    rng = random.Random(3)
    records = grouped_knobs() + swapped_knobs()
    for E, Tk, N in [
        (8, 2, 4096),
        (128, 8, 1536),
        (128, 128, 1536),
        (256, 2048, 7168),
        (64, 64, 512),
        (1024, 4096, 768),
    ]:
        vectors = [[Tk] + [0] * (E - 1), [1] * min(E, Tk) + [0] * max(0, E - Tk)]
        if Tk >= E:
            vectors[1] = [Tk // E + (1 if i < Tk % E else 0) for i in range(E)]
        for _ in range(6):
            cuts = sorted(rng.randrange(Tk + 1) for _ in range(E - 1))
            vectors.append(
                [b - a for a, b in zip([0] + cuts, cuts + [Tk], strict=True)]
            )
        for cfg in records:
            if cfg.swap_ab:
                cluster_rows, tn, cn = cfg.tile_n, cfg.mma_tiler_mn[0], 1
            else:
                cta_m = cfg.mma_tiler_mn[0] // (2 if cfg.use_2cta_instrs else 1)
                cluster_rows, tn, cn = (
                    cta_m * cfg.cluster_shape_mn[0],
                    cfg.mma_tiler_mn[1],
                    cfg.cluster_shape_mn[1],
                )
            n_tiles = -(-N // (tn * cn))
            bound = launch_tile_bound(cfg, Tk, E, N)
            for counts in vectors:
                assert sum(counts) == Tk
                total = sum(-(-c // cluster_rows) for c in counts) * n_tiles
                assert total <= bound, (
                    cfg.describe(),
                    E,
                    Tk,
                    N,
                    counts[:8],
                    total,
                    bound,
                )
            if Tk <= E:
                assert bound == Tk * n_tiles, (cfg.describe(), E, Tk, N, bound)
        assert launch_tile_bound(records[0], 0, E, N) == 1


@pytest.mark.parametrize(
    "family,sm_count",
    [("sm_107", 212), ("sm_107", 204), ("sm_100", 148), ("sm_103", 152)],
)
def test_dispatcher_picks_are_members_of_the_space(family, sm_count):
    """The dispatcher's pick for every bench geometry and token count lies in the enumerated grouped space of its GEMM
    (the space the configuration-agreement guarantee is claimed over), for both classes, at the nominal parts."""
    from flashinfer.fused_moe.batch_invariant.schedule import (
        all_valid_configs,
        default_configs,
        rank_grouped,
        rows_per_expert,
    )

    geoms = [
        (2048, 768, 128, 8),
        (4096, 14336, 8, 2),
        (7168, 2048, 256, 8),
        (5120, 8192, 16, 1),
        (512, 256, 64, 6),
        (1024, 512, 64, 8),
    ]
    from flashinfer.fused_moe.batch_invariant.schedule import (
        all_valid_configs_bf16,
        all_valid_configs_swapped,
        swapped_knobs,
    )

    sw = swapped_knobs()
    assert [(c.tile_m, c.tile_n) for c in sw] == [
        (128, 8),
        (128, 16),
        (128, 32),
        (64, 16),
        (64, 32),
    ] and all(
        c.swap_ab and c.tile_m in (128, 64) and c.cluster_shape_mn == (1, 1) for c in sw
    )
    for H, I, E, k in geoms:
        s1, s1u, s2 = (
            set(all_valid_configs_bf16(2 * I, H, E, "swiglu")),
            set(all_valid_configs_bf16(I, H, E, "relu2")),
            set(all_valid_configs_bf16(H, I, E, "plain")),
        )
        # the two record spaces are disjoint (the swapped flag) and the swapped one has every tile at these shapes
        assert s1 and s1u and s2
        assert not (set(all_valid_configs(H, I, E, "plain")) & set(sw))
        assert set(all_valid_configs_swapped(H, I, E, "plain")) == set(sw)
        for T in (1, 7, 64, 300, 800, 4096, 16384):
            c1, c2 = default_configs(
                T, k, H, I, E, sm_count, family, True, nominal=True
            )
            assert c1 in s1 and c2 in s2, (
                family,
                T,
                H,
                I,
                E,
                k,
                c1.describe(),
                c2.describe(),
            )
            c1u, _ = default_configs(
                T, k, H, I, E, sm_count, family, False, nominal=True
            )
            assert c1u in s1u, (family, T, H, I, E, k, c1u.describe())
            ranked = rank_grouped(
                rows_per_expert(T, k, E),
                H,
                I,
                E,
                "plain",
                sm_count,
                family,
                3,
                nominal=True,
            )
            assert (
                1 <= len(ranked) <= 3
                and len(set(ranked)) == len(ranked)
                and all(c in s2 for c in ranked)
            )
            a1, a2 = default_configs(
                T, k, H, I, E, sm_count, family, True, nominal=True, swap=True
            )
            assert a1.swap_ab and a2.swap_ab and a1 in s1 and a2 in s2
            n1, n2 = default_configs(
                T, k, H, I, E, sm_count, family, True, nominal=True, swap=False
            )
            assert not n1.swap_ab and not n2.swap_ab


def test_unsupported_device_raises_before_any_kernel():
    """The backend's runner on a CPU device fails its support check with the mode's error naming the class (no fallback, no
    kernel); the layer itself admits CUDA devices only, so the check is driven on the runner."""
    from flashinfer.batch_invariant import BatchInvariantUnsupportedError
    from flashinfer.fused_moe.batch_invariant.runner import BatchInvariantMoeRunner

    cfg = _config(8, 64, 256)
    runner = BatchInvariantMoeRunner(cfg, torch.device("cpu"))
    with pytest.raises(BatchInvariantUnsupportedError) as excinfo:
        runner._check_support()
    assert "moe.bf16" in str(excinfo.value) and "cpu" in str(excinfo.value)

    ok_h = MoEConfig(
        routing=cfg.routing,
        quant=cfg.quant,
        experts=ExpertConfig(intermediate_size=256, hidden_size=512),
        activation=cfg.activation,
        backend=cfg.backend,
        execution=cfg.execution,
        finalize=cfg.finalize,
    )
    bad_h = MoEConfig(
        routing=cfg.routing,
        quant=cfg.quant,
        experts=ExpertConfig(intermediate_size=256, hidden_size=516),
        activation=cfg.activation,
        backend=cfg.backend,
        execution=cfg.execution,
        finalize=cfg.finalize,
    )
    assert BatchInvariantBf16Config.supported(100, ok_h)
    assert not BatchInvariantBf16Config.supported(100, bad_h)
    with pytest.raises(BatchInvariantUnsupportedError, match="hidden_size 516"):
        BatchInvariantBf16Config.supported(100, bad_h, raise_on_unsupported=True)


# ----------------------------------------------------------------------------- GPU


def _reference_route(
    logits: torch.Tensor, k: int, method
) -> tuple[torch.Tensor, torch.Tensor]:
    from flashinfer.fused_moe.batch_invariant import reference as R
    from flashinfer.fused_moe.batch_invariant import spec as S

    ex, w = R.route_cpu(logits.cpu(), k, S.METHOD_OF_FLASHINFER[method])
    return ex, w


def _reference_ffn(
    x: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    act,
) -> torch.Tensor:
    """The class composed on the device from its own pieces: the class's permutation, GEMM1 as the grouped kernel with the
    identity epilogue in fp32 (the same fold; any record of the space gives its bits), the CPU chain ``act`` (an
    ``ActSpec``: the gated chain on the (gate, up) accumulators or the ungated one on the single accumulator) on those
    accumulators, GEMM2 as the dense batch-invariant GEMM per expert (the dense class, whose chunk rule gives one fold at
    this weight shape: asserted), the CPU slot-order combine. Bit for bit what the fused op must produce."""
    import flashinfer
    from flashinfer.fused_moe.batch_invariant import reference as R
    from flashinfer.fused_moe.batch_invariant.api import (
        grouped_gemm,
        interleave_fc1,
        permute_plan,
    )
    from flashinfer.fused_moe.batch_invariant.blocks.epilogue import GROUP
    from flashinfer.fused_moe.batch_invariant.schedule import all_valid_configs
    from flashinfer.gemm.batch_invariant.schedule import chunks_for

    T, H = x.shape
    E, k = w1.shape[0], ids.shape[1]
    I = w2.shape[2]
    assert chunks_for(H, I) == 1
    w1i = interleave_fc1(w1) if act.gated else w1
    counts, dest, src = permute_plan(ids, E)
    n = T * k
    assert torch.equal(
        src[dest.view(-1).long()].cpu(), torch.arange(n, dtype=torch.int32)
    )
    x_perm = x[(src // k).long()].contiguous()
    acc = grouped_gemm(
        x_perm,
        w1i,
        counts,
        all_valid_configs(w1i.shape[1], H, E, "plain")[0],
        "plain",
        torch.float32,
    )
    if act.gated:
        u = acc.view(-1, I // GROUP, 2, GROUP)[:, :, 0, :].reshape(-1, I)
        g = acc.view(-1, I // GROUP, 2, GROUP)[:, :, 1, :].reshape(-1, I)
        a = R.glu_cpu_act(g.cpu(), u.cpu(), act.act, act.params).to(x.device)
    else:
        a = R.act_cpu(acc.cpu(), act.act, act.params).to(x.device)
    y_perm = torch.empty(n, H, dtype=torch.bfloat16, device=x.device)
    off = 0
    for e, c in enumerate(counts.tolist()):
        if c:
            y_perm[off : off + c] = flashinfer.mm_bf16(
                a[off : off + c].contiguous(),
                w2[e].t(),
                backend="auto",
                batch_invariant=True,
            )
        off += c
    y = y_perm[dest.view(-1).long()]  # back to (token, slot) order
    # the slot-order combine of the class on the per-slot expert outputs (rows in slot order, dest = the identity)
    ident = torch.arange(n, dtype=torch.int32).view(T, k)
    return R.combine_cpu(y.cpu(), ident, weights.cpu())


@needs_device
@pytest.mark.parametrize("act", ACTIVATIONS, ids=ACTIVATION_IDS)
def test_layer_matches_the_class_composition(act):
    """The layer (from logits) == the class's own routing on the CPU and the dense batch-invariant GEMM per expert with the
    CPU chain of the activation and the combine: the oracle ladder of the class, bit for bit, for every activation of the
    layer (gated weights ``[E, 2I, H]``, ungated ``[E, I, H]``)."""
    from flashinfer.fused_moe.batch_invariant.spec import activation_of

    T, k, H, I, E = 300, 6, 512, 256, 64
    chain = activation_of(act)
    x, logits, w1, w2 = _problem(
        T, k, H, I, E, seed=1, gated=chain.gated, adversarial=True
    )
    layer = _layer(k, E, I, act)
    out = layer(_logits_pack(x, logits), _weights(w1, w2, act))
    ids, weights = _reference_route(logits, k, RoutingMethodType.Renormalize)
    ref = _reference_ffn(x, ids.cuda(), weights.cuda(), w1, w2, chain)
    assert torch.equal(bits(out.cpu()), bits(ref))


def test_reference_max_takes_the_non_nan_operand():
    """``TorchF32.fmaxc`` is the device's ``max.f32``: the non-NaN operand when one operand is NaN, ``+0`` on a zero tie with a
    ``+0``, ``-0`` only for two ``-0``."""
    from flashinfer.fused_moe.batch_invariant.reference import TorchF32

    nan = float("nan")
    r = TorchF32.fmaxc(
        torch.tensor([nan, 1.0, -0.0, -0.0]), torch.tensor([0.0, nan, 0.0, -0.0])
    )
    assert r[0] == 0.0 and r[1] == 1.0
    assert r[2] == 0.0 and not torch.signbit(r[2])
    assert r[3] == 0.0 and torch.signbit(r[3])


@needs_device
def test_the_largest_expert_count_routes_and_runs():
    """1024 experts (the routing kernel's widest bucket, the group tables' size): the class's routing from the logits
    equals the CPU model, and the layer equals the class composition at that expert count."""
    from flashinfer.fused_moe.batch_invariant import spec as S
    from flashinfer.fused_moe.batch_invariant.api import route

    T, k, H, I, E = 96, 8, 256, 128, 1024
    x, logits, w1, w2 = _problem(T, k, H, I, E, seed=9, adversarial=True)
    ids, wts = route(logits, k)
    ref_ids, ref_w = _reference_route(logits, k, RoutingMethodType.Renormalize)
    assert torch.equal(ids.cpu(), ref_ids) and torch.equal(bits(wts.cpu()), bits(ref_w))
    layer = _layer(k, E, I)
    out = layer(_logits_pack(x, logits), _weights(w1, w2))
    ref = _reference_ffn(x, ids, wts, w1, w2, S.activation_of(_SWIGLU))
    assert torch.equal(bits(out.cpu()), bits(ref))


@needs_device
def test_three_routing_modes_agree_and_runs_are_deterministic():
    """From logits, pre-routed unpacked (fp32 and bf16 weights) and pre-routed packed give the bits of the class on their
    inputs (the packed mode's bf16-rounded weights are its inputs); repeated runs and a CUDA-graph replay reproduce them."""
    T, k, H, I, E = 257, 8, 1024, 512, 128
    x, logits, w1, w2 = _problem(T, k, H, I, E, seed=2, adversarial=True)
    layer = _layer(k, E, I)
    W = _weights(w1, w2)
    out_l = layer(_logits_pack(x, logits), W)
    ids, weights = _reference_route(logits, k, RoutingMethodType.Renormalize)
    out_u = layer(_routed_pack(x, ids.cuda(), weights.cuda()), W)
    assert torch.equal(bits(out_l), bits(out_u))
    w16 = weights.to(torch.bfloat16)
    out_u16 = layer(_routed_pack(x, ids.cuda(), w16.cuda()), W)
    out_p = layer(_routed_pack(x, ids.cuda(), w16.cuda(), packed=True), W)
    assert torch.equal(bits(out_u16), bits(out_p))
    assert torch.equal(
        bits(out_u16), bits(layer(_routed_pack(x, ids.cuda(), w16.float().cuda()), W))
    )
    for _ in range(3):
        assert torch.equal(bits(layer(_logits_pack(x, logits), W)), bits(out_l))
    stream = torch.cuda.Stream()
    pack = _logits_pack(x, logits)
    with torch.cuda.stream(stream):
        layer(pack, W)  # the compile happens outside the capture
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out_g = layer(pack, W)
    torch.cuda.synchronize()
    for _ in range(2):
        out_g.zero_()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(bits(out_g), bits(out_l))


def _ep_config(
    k: int,
    E: int,
    I: int,
    offset: int,
    e_local: int,
    do_finalize: bool = True,
    tune_max: int = 4096,
):
    cfg = _config(k, E, I, tune_max=tune_max)
    return MoEConfig(
        routing=cfg.routing,
        quant=cfg.quant,
        experts=ExpertConfig(
            intermediate_size=I, local_expert_offset=offset, local_num_experts=e_local
        ),
        activation=cfg.activation,
        backend=cfg.backend,
        execution=cfg.execution,
        finalize=MoEFinalizeConfig(do_finalize=do_finalize),
    )


@needs_device
@pytest.mark.parametrize("T", [9, 300], ids=["fused_plan", "two_launch_plan"])
def test_expert_parallel_shards_are_the_dense_class_on_the_local_experts(T):
    """An expert-parallel shard (``local_expert_offset`` / ``local_num_experts``, weights of its experts) computes the
    slots of its experts and drops the rest: per rank the finalized partial equals the full-E layer with the other ranks'
    slots dropped, bit for bit, from logits (the fused routing + plan launch at small T and the two-launch form) and
    pre-routed with global ids; under ``do_finalize=False`` the rank's rows are the full run's rows for its slots bit for
    bit and the map holds ``-1`` at the other ranks' slots; folding the ranks' rows in slot order (the class's combine)
    recovers the dense output bit for bit (the dense-bit-equal EP class), while the fixed-rank-order sum of the finalized
    partials (the split path's within-placement form) is reproducible and within tolerance, not the dense bits; a shard's
    ``prepare_weights`` takes its local count; a mismatched view and a range outside the experts raise."""
    from flashinfer.batch_invariant import BatchInvariantUnsupportedError

    k, H, I, E, R = 6, 512, 256, 48, 4
    e_local = E // R
    x, logits, w1, w2 = _problem(T, k, H, I, E, seed=41, adversarial=True)
    W_full = _weights(w1, w2)
    full = _layer(k, E, I, tune_max=max(T, 8))
    full_unf = MoELayer(
        _ep_config(k, E, I, 0, E, False, max(T, 8)), device=torch.device("cuda")
    )
    ids, weights = _reference_route(logits, k, RoutingMethodType.Renormalize)
    ids, weights = ids.cuda(), weights.cuda()
    out_full = full(_logits_pack(x, logits), W_full)
    assert torch.equal(
        bits(out_full), bits(full(_routed_pack(x, ids, weights), W_full))
    )
    y_full, w_full, dest_full = full_unf(_routed_pack(x, ids, weights), W_full)
    gathered = torch.empty(T * k, H, dtype=torch.bfloat16, device="cuda")
    partial_sum = torch.zeros(T, H, dtype=torch.float32, device="cuda")
    partial_scale = 0.0
    for r in range(R):
        off = r * e_local
        W_r = _weights(
            w1[off : off + e_local].contiguous(), w2[off : off + e_local].contiguous()
        )
        rank = MoELayer(
            _ep_config(k, E, I, off, e_local, True, max(T, 8)),
            device=torch.device("cuda"),
        )
        rank_unf = MoELayer(
            _ep_config(k, E, I, off, e_local, False, max(T, 8)),
            device=torch.device("cuda"),
        )
        assert rank.runners[0].supports_expert_parallelism
        local = (ids >= off) & (ids < off + e_local)
        ids_masked = torch.where(local, ids, torch.full_like(ids, -1))
        ref = full(_routed_pack(x, ids_masked, weights), W_full)
        out_l = rank(_logits_pack(x, logits), W_r)
        assert torch.equal(bits(out_l), bits(ref)), ("from logits", r)
        out_u = rank(_routed_pack(x, ids, weights), W_r)
        assert torch.equal(bits(out_u), bits(ref)), ("pre-routed", r)
        # the packed mode rounds the weights to bf16: the shard's bits are the full layer's on the masked ids with the
        # rounded weights
        assert torch.equal(
            bits(rank(_routed_pack(x, ids, weights, packed=True), W_r)),
            bits(full(_routed_pack(x, ids_masked, weights.to(torch.bfloat16)), W_full)),
        ), ("packed", r)
        partial_sum += out_u.float()
        partial_scale = max(partial_scale, out_u.float().abs().max().item())
        y_r, w_r, dest_r = rank_unf(_routed_pack(x, ids, weights), W_r)
        assert torch.equal(bits(w_r), bits(weights)), r
        d_r, d_f = dest_r.cpu(), dest_full.cpu()
        loc = local.view(-1).cpu()
        assert torch.all(d_r[~loc] == -1) and torch.all(d_r[loc] >= 0), r
        assert torch.equal(bits(y_r[d_r[loc].long()]), bits(y_full[d_f[loc].long()])), r
        gathered[torch.nonzero(loc).view(-1).cuda()] = y_r[d_r[loc].long().cuda()]
        y_l, _, dest_l = rank_unf(_logits_pack(x, logits), W_r)
        assert torch.equal(dest_l, dest_r) and torch.equal(
            bits(y_l[d_r[loc].long().cuda()]), bits(y_r[d_r[loc].long().cuda()])
        ), r
    # the dense-bit-equal association: the class's fold over the ranks' rows in slot order is the dense output
    ident = torch.arange(T * k, dtype=torch.int32)
    assert torch.equal(
        bits(_caller_combine(gathered, ident, weights, T, k)), bits(out_full.cpu())
    )
    # the within-placement form (the split path's): the ranks' finalized partials summed in a fixed rank order are
    # reproducible and close to the dense output, not the class's bits
    partial_sum2 = torch.zeros(T, H, dtype=torch.float32, device="cuda")
    for r in range(R):
        off = r * e_local
        W_r = _weights(
            w1[off : off + e_local].contiguous(), w2[off : off + e_local].contiguous()
        )
        rank = MoELayer(
            _ep_config(k, E, I, off, e_local, True, max(T, 8)),
            device=torch.device("cuda"),
        )
        partial_sum2 += rank(_routed_pack(x, ids, weights), W_r).float()
    assert torch.equal(bits(partial_sum2), bits(partial_sum))
    # each partial carries one bf16 rounding at its own magnitude (the adversarial rows cancel between ranks)
    scale = max(out_full.float().abs().max().item(), partial_scale)
    assert (partial_sum - out_full.float()).abs().max().item() <= R * 2.0**-7 * scale
    # the errors: a view of the wrong expert count, a range outside the experts
    rank0 = MoELayer(
        _ep_config(k, E, I, 0, e_local, True, max(T, 8)), device=torch.device("cuda")
    )
    with pytest.raises(BatchInvariantUnsupportedError):
        rank0(_routed_pack(x, ids, weights), W_full)
    with pytest.raises(
        (BatchInvariantUnsupportedError, RuntimeError, NotImplementedError)
    ):
        MoELayer(
            _ep_config(k, E, I, E - e_local + 1, e_local, True, max(T, 8)),
            device=torch.device("cuda"),
        )


@needs_device
def test_route_plan_local_experts_equal_route_and_the_local_plan():
    """``route_plan(..., local=(offset, E_local))``: the routing over the global experts and the plan over the local ids,
    equal to ``route`` followed by ``permute_plan(ids - offset, E_local)`` (counts, dest with -1 at the other slots, src)."""
    from flashinfer.fused_moe.batch_invariant import api
    from flashinfer.fused_moe.batch_invariant import spec as S

    for T, k, E, off, e_local in (
        (5, 8, 128, 32, 32),
        (16, 4, 64, 48, 16),
        (3, 2, 8, 0, 8),
        (12, 6, 96, 0, 24),
    ):
        g = torch.Generator().manual_seed(T * 11 + E)
        logits = (torch.randn(T, E, generator=g) * 2).float().cuda()
        ex, w = api.route(logits, k, S.SOFTMAX_RENORM)
        counts, dest, src = api.permute_plan((ex - off).contiguous(), e_local)
        ex2, w2, counts2, dest2, src2 = api.route_plan(
            logits, k, S.SOFTMAX_RENORM, local=(off, e_local)
        )
        torch.cuda.synchronize()
        assert torch.equal(ex, ex2) and torch.equal(bits(w), bits(w2)), (T, E, off)
        assert torch.equal(counts, counts2) and torch.equal(dest, dest2), (T, E, off)
        assert torch.equal(src, src2), (T, E, off)
        assert counts2.shape == (e_local,)
    with pytest.raises(ValueError):
        api.route_plan(logits, 2, S.SOFTMAX_RENORM, local=(90, 16))


def _caller_combine(
    y: torch.Tensor, dest: torch.Tensor, w: torch.Tensor, T: int, k: int
) -> torch.Tensor:
    """The class's combine written by a caller over the unfinalized triple: per token the fp32 fold in slot order from
    ``+0`` of ``mul(f32(y[dest[t, r]]), w[t, r])``, the term ``+0`` for a slot without a row (``dest = -1``), one bf16
    conversion; torch float32 CPU ops (single roundings), the vectorised model's arithmetic."""
    yc = y.detach().cpu().float()
    d = dest.detach().cpu().long().view(T, k)
    wc = w.detach().cpu().float().view(T, k)
    acc = torch.zeros(T, yc.shape[1], dtype=torch.float32)
    for r in range(k):
        ok = d[:, r] >= 0
        term = yc[d[:, r].clamp_min(0)] * wc[:, r : r + 1]
        acc = acc + torch.where(ok[:, None], term, torch.zeros_like(term))
    return acc.to(torch.bfloat16)


@needs_device
def test_unfinalized_output_is_the_triple_the_class_folds():
    """``MoEFinalizeConfig(do_finalize=False)`` returns the layer's triple ``[gemm2_output, expert_weights,
    expanded_idx_to_permuted_idx]`` in every routing input mode: the caller's slot-order fp32 fold over it (the class's
    combine) equals the finalized layer bit for bit; the rows are grouped by expert in expert order and in token-slot
    order inside a group (the class's permutation, a function of the routing alone, so a second call gives the same rows
    at the same places); the map is the flat ``[T k]`` int32 of the layer's contract (a permutation of the valid rows,
    ``-1`` at a dropped slot); the weights carry the values the fold uses in the mode's dtype (fp32 from logits and for
    fp32 pre-routed weights, bf16 for packed and bf16 pre-routed weights); the public op ``combine_unfinalized`` over the
    triple is the finalized output too; the layer's generic recombination (a plain torch sum) is within tolerance; the pack
    filter and the autotuner take the configuration."""
    from flashinfer.autotuner import autotune
    from flashinfer.fused_moe.batch_invariant.api import combine_unfinalized

    T, k, H, I, E = 133, 6, 512, 256, 48
    x, logits, w1, w2 = _problem(T, k, H, I, E, seed=31, adversarial=True)
    W = _weights(w1, w2)
    fin = _layer(k, E, I)
    cfg = _config(k, E, I)
    unf = MoELayer(
        MoEConfig(
            routing=cfg.routing,
            quant=cfg.quant,
            experts=cfg.experts,
            activation=cfg.activation,
            backend=cfg.backend,
            execution=cfg.execution,
            finalize=MoEFinalizeConfig(do_finalize=False),
        ),
        device=torch.device("cuda"),
    )
    ids, weights = _reference_route(logits, k, RoutingMethodType.Renormalize)
    ids, weights = ids.cuda(), weights.cuda()
    ids_bad = ids.clone()
    ids_bad[3, 1] = -1
    ids_bad[7, :] = E
    ids_bad[11, 4] = 1 << 30
    packs = [
        ("logits", _logits_pack(x, logits), torch.float32),
        ("unpacked_f32", _routed_pack(x, ids, weights), torch.float32),
        (
            "unpacked_bf16",
            _routed_pack(x, ids, weights.to(torch.bfloat16)),
            torch.bfloat16,
        ),
        ("packed", _routed_pack(x, ids, weights, packed=True), torch.bfloat16),
        ("dropped", _routed_pack(x, ids_bad, weights), torch.float32),
    ]
    for name, pack, wdtype in packs:
        out = fin(pack, W)
        res = unf(pack, W)
        assert isinstance(res, list) and len(res) == 3, name
        y, w, dest = res
        assert y.dtype == torch.bfloat16 and y.shape == (T * k, H), name
        assert w.dtype == wdtype and tuple(w.shape) == (T, k), name
        assert dest.dtype == torch.int32 and tuple(dest.shape) == (T * k,), name
        # the fold over the triple is the finalized output: the caller's CPU fold and the public op (the combine kernel over
        # the triple, with and without an output buffer, the map flat or [T, k])
        assert torch.equal(bits(_caller_combine(y, dest, w, T, k)), bits(out.cpu())), (
            name
        )
        assert torch.equal(bits(combine_unfinalized(y, w, dest)), bits(out)), name
        buf = torch.empty_like(out)
        assert combine_unfinalized(y, w, dest.view(T, k), out=buf) is buf, name
        assert torch.equal(bits(buf), bits(out)), name
        # the layout: the valid rows [0, n) each held by exactly one (token, slot), grouped by expert in expert order, in
        # token-slot order inside a group; a dropped slot has no row
        pack_ids = ids_bad if name == "dropped" else ids
        flat_ids = pack_ids.view(-1).cpu()
        valid = (flat_ids >= 0) & (flat_ids < E)
        d = dest.cpu()
        assert torch.all(d[~valid] == -1) and torch.all(d[valid] >= 0), name
        n_valid = int(valid.sum())
        assert sorted(d[valid].tolist()) == list(range(n_valid)), name
        row_expert = torch.full((n_valid,), -1, dtype=torch.int64)
        row_slot = torch.full((n_valid,), -1, dtype=torch.int64)
        row_expert[d[valid].long()] = flat_ids[valid].long()
        row_slot[d[valid].long()] = torch.nonzero(valid).view(-1)
        assert torch.all(row_expert[1:] >= row_expert[:-1]), name
        same = row_expert[1:] == row_expert[:-1]
        assert torch.all(row_slot[1:][same] > row_slot[:-1][same]), name
        # the weights are the fold's inputs: the class's routing weights from logits (fp32), the caller's values otherwise
        if name == "logits":
            assert torch.equal(bits(w), bits(weights)), name
        elif name in ("unpacked_bf16", "packed"):
            assert torch.equal(w, weights.to(torch.bfloat16)), name
        else:
            assert torch.equal(bits(w), bits(weights)), name
        # a second call places the same rows at the same positions (the rows are reproducible, not atomically assigned)
        y2, w2_, dest2 = unf(pack, W)
        assert torch.equal(dest2, dest) and torch.equal(w2_, w), name
        assert torch.equal(bits(y2[:n_valid]), bits(y[:n_valid])), name
        # the layer's generic consumer (the unified fuzz test's recombination): a plain torch fold, within tolerance
        dl = dest.long()
        rows = y[dl.clamp_min(0)].view(T, k, H).float() * w.float().view(T, k, 1)
        rows = torch.where((dl >= 0).view(T, k, 1), rows, torch.zeros_like(rows))
        torch.testing.assert_close(rows.sum(dim=1), out.float(), rtol=2e-2, atol=2e-2)
    # the autotuner profiles the unfinalized forward too; the triple's fold is unchanged under tuning
    pack = _logits_pack(x, logits)
    out = fin(pack, W)
    with autotune(True):
        y, w, dest = unf(pack, W)
    assert torch.equal(bits(_caller_combine(y, dest, w, T, k)), bits(out.cpu()))
    assert torch.equal(bits(combine_unfinalized(y, w, dest)), bits(out))
    # the empty call
    y, w, dest = unf(_logits_pack(x[:0], logits[:0]), W)
    assert y.shape == (0, H) and w.shape == (0, k) and dest.shape == (0,)
    assert combine_unfinalized(y, w, dest).shape == (0, H)


@needs_device
def test_routing_constants_first_made_under_graph_capture_are_not_cached():
    """A routing constant (the absent bias, the scale) first materialised while a CUDA graph is being captured is a
    graph-pool allocation whose fill runs only at replay: it serves that capture alone and is never cached, so an eager
    call after the capture gives the bits of an eager call before it, and the replay gives them too."""
    from flashinfer.fused_moe.batch_invariant import api
    from flashinfer.fused_moe.batch_invariant import spec as S

    T, k, E = 64, 8, 96
    g = torch.Generator().manual_seed(11)
    logits = (torch.randn(T, E, generator=g) * 2).cuda()
    bias = (torch.randn(E, generator=g) * 0.1).cuda()
    calls = (
        # the absent bias: a cached zero vector per expert count
        dict(method=S.METHOD_OF_FLASHINFER[RoutingMethodType.Renormalize]),
        # the scale given as a number: a cached one-element tensor
        dict(
            method=S.METHOD_OF_FLASHINFER[RoutingMethodType.DeepSeekV3],
            bias=bias,
            scaling_factor=2.5,
        ),
    )
    for kw in calls:
        ex0, w0 = api.route(logits, k, **kw)  # eager: the compile, the constants cached
        torch.cuda.synchronize()
        api._CONST.clear()
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                ex_g, w_g = api.route(logits, k, **kw)
        torch.cuda.synchronize()
        assert not api._CONST  # nothing made under capture is served to later calls
        ex1, w1 = api.route(logits, k, **kw)
        assert torch.equal(ex1, ex0) and torch.equal(bits(w1), bits(w0))
        ex_g.fill_(-1)
        w_g.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(ex_g, ex0) and torch.equal(bits(w_g), bits(w0))


@needs_device
def test_batch_permutation_and_subbatch_invariance():
    """A token's bits do not depend on the batch size, its position, its neighbours or the expert loads the other tokens
    create: prefixes, permutations, sub-batches, one token alone, and a hot expert group around a probe token."""
    T, k, H, I, E = 500, 8, 512, 256, 64
    x, logits, w1, w2 = _problem(T, k, H, I, E, seed=3, adversarial=True)
    layer = _layer(k, E, I)
    W = _weights(w1, w2)
    full = bits(layer(_logits_pack(x, logits), W))
    for n in (1, 2, 7, 64, 200, 333):
        assert torch.equal(bits(layer(_logits_pack(x[:n], logits[:n]), W)), full[:n]), n
    perm = torch.randperm(T, generator=torch.Generator().manual_seed(4)).cuda()
    assert torch.equal(
        bits(layer(_logits_pack(x[perm].contiguous(), logits[perm].contiguous()), W)),
        full[perm],
    )
    for n in (1, 2, 7, 64, 200):
        idx = torch.randperm(T, generator=torch.Generator().manual_seed(n))[:n].cuda()
        assert torch.equal(
            bits(layer(_logits_pack(x[idx].contiguous(), logits[idx].contiguous()), W)),
            full[idx],
        ), n
    # a probe token among 556 others routed to the probe's own experts (one hot group), then among others on unrelated experts
    ids, weights = _reference_route(logits, k, RoutingMethodType.Renormalize)
    ids, weights = ids.cuda(), weights.cuda()
    base = bits(layer(_routed_pack(x, ids, weights), W))
    g = torch.Generator().manual_seed(5)
    x_extra = (torch.randn(556, H, generator=g) * 0.5).to(torch.bfloat16).cuda()
    w_extra = torch.rand(556, k, generator=g).cuda()
    for t in (0, T // 2, T - 1):
        hot = ids[t : t + 1].expand(556, k).contiguous()
        out = layer(
            _routed_pack(
                torch.cat([x[t : t + 1], x_extra]),
                torch.cat([ids[t : t + 1], hot]),
                torch.cat([weights[t : t + 1], w_extra]),
            ),
            W,
        )
        assert torch.equal(bits(out)[:1], base[t : t + 1]), ("hot group", t)
        mine = set(ids[t].tolist())
        others = (
            torch.tensor(
                [e for e in range(E) if e not in mine][:k],
                dtype=torch.int32,
                device="cuda",
            )
            .view(1, k)
            .expand(556, k)
            .contiguous()
        )
        out = layer(
            _routed_pack(
                torch.cat([x[t : t + 1], x_extra]),
                torch.cat([ids[t : t + 1], others]),
                torch.cat([weights[t : t + 1], w_extra]),
            ),
            W,
        )
        assert torch.equal(bits(out)[:1], base[t : t + 1]), ("unrelated hot experts", t)


@needs_device
def test_every_tactic_computes_the_class_and_autotuning_keeps_the_bits():
    """Every tactic the autotuner may pick (the product of GEMM1's ranked records and GEMM2's tuned ones) gives the same
    bits, and so does a pair with a ranked record the list leaves out (a winner tuned or written down under the longer
    list still replays); tuning the layer profiles the list and the output before, during and after tuning is one output."""
    from flashinfer.autotuner import AutoTuner, autotune

    T, k, H, I, E = 300, 6, 1024, 512, 64
    x, logits, w1, w2 = _problem(T, k, H, I, E, seed=6, adversarial=True)
    layer = _layer(k, E, I)
    W = _weights(w1, w2)
    runner = layer.runners[0]
    assert isinstance(runner, BatchInvariantMoeRunner)
    pack = _logits_pack(x, logits)
    ref = bits(layer(pack, W))
    inputs = runner.pack_inputs(pack, W)
    tactics = runner.get_valid_tactics(inputs, None)
    assert 1 <= len(tactics) <= 9 and len(set(tactics)) == len(tactics)
    for t in tactics:
        out = runner.forward(runner.pack_inputs(pack, W), tactic=t)
        assert torch.equal(bits(out), ref), t
    # a decode-sized batch: the ranked tactics include the swapped records (the swapped body) and every tactic gives the bits
    # of the dense records; a tactic round-trips its swapped flag
    from flashinfer.fused_moe.batch_invariant.runner import (
        _configs_from_tactic,
        _tactic,
    )

    xd, ld, _, _ = _problem(3, k, H, I, E, seed=8, adversarial=True)
    packd = _logits_pack(xd, ld)
    refd = bits(layer(packd, W))
    inputs = runner.pack_inputs(packd, W)
    tactics_d = runner.get_valid_tactics(inputs, None)
    assert any(_configs_from_tactic(t)[0].swap_ab for t in tactics_d), tactics_d
    # the list: GEMM1's ranked records x GEMM2's tuned ones, the dispatcher's pick first; the ranked pairs it leaves out
    # (GEMM2's further objects) are tactics all the same
    r1, r2 = runner._ranked(3)
    t1, t2 = runner._tuned_records(3)
    assert tactics_d == [_tactic(c1, c2) for c1 in t1 for c2 in t2]
    assert _configs_from_tactic(tactics_d[0]) == runner._pick(3) == (r1[0], r2[0])
    beyond = [_tactic(c1, c2) for c1 in r1 for c2 in r2 if c2 not in t2]
    assert beyond and not set(beyond) & set(tactics_d), (r2, t2)
    for t in tactics_d + beyond:
        c1, c2 = _configs_from_tactic(t)
        assert _tactic(c1, c2) == t
        out = runner.forward(runner.pack_inputs(packd, W), tactic=t)
        assert torch.equal(bits(out), refd), t
    # ... and as the layer's cached winner
    layer.reset_winner()
    with autotune(True):
        assert torch.equal(bits(layer(packd, W)), refd)
    (key, (winner, tactic)), *rest = layer._winners.items()
    assert winner is runner and not rest and tuple(tactic) in set(tactics_d)
    for t in (beyond[0], beyond[-1]):
        layer._winners[key] = (runner, t)
        assert torch.equal(bits(layer(packd, W)), refd), t
    layer.reset_winner()
    failed_before = (
        len(AutoTuner.get().stats.failed_tactics)
        if hasattr(AutoTuner.get(), "stats")
        else 0
    )
    with autotune(True):
        assert torch.equal(bits(layer(pack, W)), ref)
    assert torch.equal(bits(layer(pack, W)), ref)
    if hasattr(AutoTuner.get(), "stats"):
        assert len(AutoTuner.get().stats.failed_tactics) == failed_before


@needs_device
def test_routing_methods_from_logits_match_the_cpu_model():
    """Every routing method the class implements, from logits, selects and weights as the exact CPU model (the strict
    order on exact binary32 scores: ties in the logits included), and the layer's bits follow."""
    from flashinfer.fused_moe.batch_invariant import reference as R
    from flashinfer.fused_moe.batch_invariant import spec as S

    T, k, H, I, E = 64, 4, 512, 256, 32
    x, logits, w1, w2 = _problem(T, k, H, I, E, seed=7, adversarial=True)
    bias = (
        (torch.randn(E, generator=torch.Generator().manual_seed(8)) * 0.1)
        .float()
        .cuda()
    )
    for method, groups in (
        (RoutingMethodType.Default, None),
        (RoutingMethodType.Renormalize, None),
        (RoutingMethodType.Sigmoid, None),
        (RoutingMethodType.SigmoidRenorm, None),
        (RoutingMethodType.DeepSeekV3, None),
        (RoutingMethodType.TopK, None),
        (RoutingMethodType.TopKSigmoid, None),
        (RoutingMethodType.Llama4, None),
        (RoutingMethodType.DeepSeekV3, (8, 4)),
        (RoutingMethodType.DeepSeekV3, (4, 1)),
    ):
        rm = S.METHOD_OF_FLASHINFER[method]
        kwargs = {}
        if rm.scaled:
            kwargs["routed_scaling_factor"] = 1.75
        if groups is not None:
            rm = rm.with_groups(*groups)
            kwargs["n_group"], kwargs["topk_group"] = groups
        k_m = 1 if method is RoutingMethodType.Llama4 else k
        layer = MoELayer(
            MoEConfig(
                routing=RoutingConfig(
                    num_experts=E, top_k=k_m, method=method, **kwargs
                ),
                quant=QuantConfig(),
                experts=ExpertConfig(intermediate_size=I),
                activation=SwiGLU(),
                backend=BackendOptions((BatchInvariantBf16Config(),)),
                execution=ExecutionConfig(enable_pdl=False, tune_max_num_tokens=T),
            ),
            device=torch.device("cuda"),
        )
        W = _weights(w1, w2)
        b = bias if rm.bias else None
        out = layer(_logits_pack(x, logits, b), W)
        ex, w = R.route_cpu(
            logits.cpu(),
            k_m,
            rm,
            b.cpu() if b is not None else None,
            1.75 if rm.scaled else None,
        )
        ref = layer(_routed_pack(x, ex.cuda(), w.cuda()), W)
        assert torch.equal(bits(out), bits(ref)), (method, groups)
        # the exact model row by row (the grouped order, the logit orders)
        from flashinfer.fused_moe.batch_invariant import api

        ex_d, w_d = api.route(logits, k_m, rm, b, 1.75 if rm.scaled else None)
        assert torch.equal(ex_d.cpu(), ex) and torch.equal(bits(w_d.cpu()), bits(w)), (
            method,
            groups,
        )
        for t in range(0, T, 9):
            sel, ws = R.route_exact(
                logits[t].tolist(),
                k_m,
                rm,
                b.tolist() if b is not None else None,
                1.75 if rm.scaled else None,
            )
            assert ex[t].tolist() == sel and w[t].tolist() == ws, (method, groups, t)


@needs_device
def test_unsupported_inputs_raise_and_nothing_falls_back():
    """The error contract: a configuration outside the classes raises the mode's error at build (top_k / num_experts
    outside the bounds, fused shared experts, a local expert range outside the experts) or at the first from-logits call
    (the group shape rule, groups with another method, an unimplemented routing method, ``Llama4`` with ``top_k > 1``: the
    routing term is consulted by the from-logits mode alone), or at any call (an fp16 activation, weights of the other
    gating); a non-default ``SwiGLU`` is a class of the backend (the ``swiglu_oai`` chain), not an error; a zero-token call
    returns an empty output."""
    from flashinfer.batch_invariant import BatchInvariantUnsupportedError

    k, H, I, E = 6, 512, 256, 64
    errors = (BatchInvariantUnsupportedError, RuntimeError, NotImplementedError)
    oai = _layer(k, E, I, SwiGLU(alpha=1.702, beta=1.0, limit=7.0))
    assert isinstance(oai.runners[0], BatchInvariantMoeRunner)
    for cfg_kw, what in ((dict(k=17), "top_k"), (dict(E=1025), "num_experts")):
        with pytest.raises(errors) as excinfo:
            _layer(cfg_kw.get("k", k), cfg_kw.get("E", E), I)
        assert what in str(excinfo.value) or "moe.bf16" in str(excinfo.value)
    routing = RoutingConfig(num_experts=E, top_k=k)
    experts = ExpertConfig(intermediate_size=I)
    for kw, what in (
        (
            dict(
                routing=RoutingConfig(
                    num_experts=E, top_k=k, method=RoutingMethodType.DeepSeekV3
                ),
                experts=ExpertConfig(intermediate_size=I, num_fused_shared_experts=1),
            ),
            "fused shared experts",
        ),
        (
            dict(
                experts=ExpertConfig(
                    intermediate_size=I,
                    local_expert_offset=E // 2,
                    local_num_experts=E,
                )
            ),
            "local experts",
        ),
        (
            dict(experts=ExpertConfig(intermediate_size=I, hidden_size=H + 4)),
            "hidden_size",
        ),
    ):
        with pytest.raises(errors) as excinfo:
            MoELayer(
                MoEConfig(
                    routing=kw.get("routing", routing),
                    quant=QuantConfig(),
                    experts=kw.get("experts", experts),
                    backend=BackendOptions((BatchInvariantBf16Config(),)),
                    finalize=kw.get("finalize", MoEFinalizeConfig(do_finalize=True)),
                ),
                device=torch.device("cuda"),
            )
        assert what in str(excinfo.value) or "moe.bf16" in str(excinfo.value), what
    with_h_cfg = MoEConfig(
        routing=routing,
        quant=QuantConfig(),
        experts=ExpertConfig(intermediate_size=I, hidden_size=H),
        backend=BackendOptions((BatchInvariantBf16Config(),)),
        finalize=MoEFinalizeConfig(do_finalize=True),
    )
    cc = torch.cuda.get_device_capability()
    assert BatchInvariantBf16Config.supported(cc[0] * 10 + cc[1], with_h_cfg)
    assert isinstance(
        MoELayer(with_h_cfg, device=torch.device("cuda")).runners[0],
        BatchInvariantMoeRunner,
    )
    layer = _layer(k, E, I)
    x, logits, w1, w2 = _problem(8, k, H, I, E, seed=9)
    W = _weights(w1, w2)
    # an fp16 activation: no runner accepts the pack, nothing is computed
    with pytest.raises(errors):
        layer(_logits_pack(x.to(torch.float16), logits), W)
    # the ungated weights with the gated class: refused at the call, not computed
    with pytest.raises(BatchInvariantUnsupportedError):
        layer(_logits_pack(x, logits), _weights(w1[:, :I].contiguous(), w2, ReLU2()))
    # expert groups are a parameter of the DeepSeekV3 term: with another method they are refused from logits only (with
    # pre-routed ids the group structure never enters the computation, and the output equals the ungrouped configuration's
    # on the same ids and weights); the group shape rule is checked at construction
    grouped = MoELayer(
        MoEConfig(
            routing=RoutingConfig(
                num_experts=E,
                top_k=k,
                method=RoutingMethodType.Renormalize,
                n_group=2,
                topk_group=1,
            ),
            quant=QuantConfig(),
            experts=ExpertConfig(intermediate_size=I),
            backend=BackendOptions((BatchInvariantBf16Config(),)),
        ),
        device=torch.device("cuda"),
    )
    with pytest.raises(BatchInvariantUnsupportedError) as excinfo:
        grouped(_logits_pack(x, logits), W)
    assert "n_group" in str(excinfo.value)
    g_ids, g_wts = _reference_route(logits, k, RoutingMethodType.Renormalize)
    assert torch.equal(
        bits(grouped(_routed_pack(x, g_ids.cuda(), g_wts.cuda()), W)),
        bits(layer(_routed_pack(x, g_ids.cuda(), g_wts.cuda()), W)),
    )
    # the group shape rule of the DeepSeekV3 term is checked at the from-logits call (the pre-routed modes never consult
    # the term, so the layer builds; test_pre_routed_layers_build_under_any_routing_term runs such a layer pre-routed)
    for n_group, topk_group, kk in (
        (3, 1, k),
        (64, 4, k),
        (8, 9, k),
        (8, 1, 9),
        (32, 4, 1),
    ):
        shaped = MoELayer(
            MoEConfig(
                routing=RoutingConfig(
                    num_experts=E,
                    top_k=kk,
                    method=RoutingMethodType.DeepSeekV3,
                    n_group=n_group,
                    topk_group=topk_group,
                    routed_scaling_factor=1.0,
                ),
                quant=QuantConfig(),
                experts=ExpertConfig(intermediate_size=I),
                backend=BackendOptions((BatchInvariantBf16Config(),)),
            ),
            device=torch.device("cuda"),
        )
        with pytest.raises(BatchInvariantUnsupportedError) as excinfo:
            shaped(_logits_pack(x, logits), W)
        assert "n_group" in str(excinfo.value) or "top_k" in str(excinfo.value), (
            n_group,
            topk_group,
            kk,
        )
    # MiniMax2 from logits is refused (another term); the same layer takes pre-routed inputs; Llama4 is the top-1 term
    minimax = MoELayer(
        MoEConfig(
            routing=RoutingConfig(
                num_experts=E, top_k=1, method=RoutingMethodType.MiniMax2
            ),
            quant=QuantConfig(),
            experts=ExpertConfig(intermediate_size=I),
            backend=BackendOptions((BatchInvariantBf16Config(),)),
        ),
        device=torch.device("cuda"),
    )
    with pytest.raises(BatchInvariantUnsupportedError):
        minimax(_logits_pack(x, logits), W)
    ids = torch.zeros(8, 1, dtype=torch.int32, device="cuda")
    assert minimax(_routed_pack(x, ids, torch.ones(8, 1, device="cuda")), W).shape == (
        8,
        H,
    )
    llama = MoELayer(
        MoEConfig(
            routing=RoutingConfig(
                num_experts=E, top_k=2, method=RoutingMethodType.Llama4
            ),
            quant=QuantConfig(),
            experts=ExpertConfig(intermediate_size=I),
            backend=BackendOptions((BatchInvariantBf16Config(),)),
        ),
        device=torch.device("cuda"),
    )
    with pytest.raises(BatchInvariantUnsupportedError) as excinfo:
        llama(_logits_pack(x, logits), W)
    assert "Llama4" in str(excinfo.value)
    # zero tokens
    out = layer(_logits_pack(x[:0], logits[:0]), W)
    assert out.shape == (0, H) and out.dtype == torch.bfloat16


@needs_device
def test_pre_routed_layers_build_under_any_routing_term():
    """A routing term the from-logits mode has no class for (``DeepSeekV3`` with more groups than the kernels hold,
    ``Llama4`` with ``top_k > 1``) does not refuse the layer at construction: the pre-routed modes never consult it, so the
    layer runs pre-routed (unpacked and packed) with the bits of the plain layer on the same ids and weights, and refuses
    from logits with the term's limit (the README's "any ``RoutingConfig``" for the pre-routed modes)."""
    from flashinfer.batch_invariant import BatchInvariantUnsupportedError

    k, H, I, E = 6, 512, 256, 64
    x, logits, w1, w2 = _problem(16, k, H, I, E, seed=13, adversarial=True)
    W = _weights(w1, w2)
    for routing, what, kk in (
        (
            RoutingConfig(
                num_experts=E,
                top_k=k,
                method=RoutingMethodType.DeepSeekV3,
                n_group=32,
                topk_group=4,
                routed_scaling_factor=1.0,
            ),
            "n_group",
            k,
        ),
        (
            RoutingConfig(num_experts=E, top_k=2, method=RoutingMethodType.Llama4),
            "Llama4",
            2,
        ),
    ):
        layer = MoELayer(
            MoEConfig(
                routing=routing,
                quant=QuantConfig(),
                experts=ExpertConfig(intermediate_size=I),
                backend=BackendOptions((BatchInvariantBf16Config(),)),
                execution=ExecutionConfig(enable_pdl=False, tune_max_num_tokens=16),
            ),
            device=torch.device("cuda"),
        )
        plain = _layer(kk, E, I, tune_max=16)
        ids, weights = _reference_route(logits, kk, RoutingMethodType.Renormalize)
        ids, weights = ids.cuda(), weights.cuda()
        for packed in (False, True):
            assert torch.equal(
                bits(layer(_routed_pack(x, ids, weights, packed=packed), W)),
                bits(plain(_routed_pack(x, ids, weights, packed=packed), W)),
            ), (what, packed)
        with pytest.raises(BatchInvariantUnsupportedError) as excinfo:
            layer(_logits_pack(x, logits), W)
        assert what in str(excinfo.value), what


def _poison_allocator(byte: int):
    """Fill the caching allocator's cached blocks (the large pool and 256 small-pool segments) with one byte pattern, so the
    ``torch.empty`` intermediates of the next call start with it (0x7F / 0xFF: bf16 NaN patterns; 0x00: zeros)."""
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    free = torch.cuda.mem_get_info()[0]
    blocks = [
        torch.empty(
            int(min(free // 2, 8 << 30)), dtype=torch.uint8, device="cuda"
        ).fill_(byte)
    ]
    blocks += [
        torch.empty(1 << 19, dtype=torch.uint8, device="cuda").fill_(byte)
        for _ in range(256)
    ]
    torch.cuda.synchronize()
    del blocks


@needs_device
def test_swapped_records_equal_the_grouped_records():
    """The swapped body (the weights on the MMA's M side, the group's rows a TMA box of 8 / 16 / 32 tokens from the dense
    rows): at every token tile its rows are a grouped record's rows bit for bit -- the fp32 and bf16 outputs, the gated and
    the ungated chain -- with groups of 1 .. 70 rows (several token tiles), empty groups, E = 256, a weight width that is
    not a multiple of the 128-row weight tile nor of the 64-row one (80, 208), a K of 64 modulo 128 (192, 320), and the dense buffer with and without the token tile's pad rows past the live
    ones (the last tiles' boxes then read the pad, or are zero-filled past the buffer: never stored); the gather form (the
    token box gathered by the TMA from the unpermuted rows through the plan's slots, k_div 1 and 3) gives the same rows."""
    from flashinfer.fused_moe.batch_invariant.api import (
        grouped_gemm,
        grouped_gemm_gather,
    )
    from flashinfer.fused_moe.batch_invariant.schedule import swapped_knobs
    from flashinfer.gemm.batch_invariant.generator import Knobs

    g = torch.Generator().manual_seed(11)

    def rnd(*shape, span=2.0):
        return (
            ((torch.rand(*shape, generator=g) * 2 - 1) * span).to(torch.bfloat16).cuda()
        )

    dense = Knobs((64, 64), (1, 1), False, True, "m", 1)
    for counts, N, K in [
        ([5, 0, 70, 1, 33, 64, 0, 3], 256, 512),
        ([1] * 16, 192, 1024),
        ([0] * 200 + [40] + [0] * 55, 320, 256),
        ([3, 7, 11, 13] * 16, 1024, 128),
        ([4, 9, 0, 17, 2, 33], 208, 192),  # N not a multiple of 64, K = 64 mod 128
        ([1, 2, 3, 70], 80, 320),
    ]:
        E, Tk = len(counts), sum(counts)
        cnt = torch.tensor(counts, dtype=torch.int32, device="cuda")
        w = rnd(E, N, K)
        for pad in (0, 32):
            a_buf = rnd(Tk + pad, K)
            refs = {
                (ch, dt): grouped_gemm(a_buf, w, cnt, dense, ch, dt, Tk=Tk)
                for ch, dt in (
                    ("plain", torch.float32),
                    ("plain", torch.bfloat16),
                    ("swiglu", torch.bfloat16),
                    ("relu2", torch.bfloat16),
                )
            }
            perm = (
                torch.randperm(Tk, generator=torch.Generator().manual_seed(Tk + pad))
                .to(torch.int32)
                .cuda()
            )
            x_src = torch.empty(Tk, K, dtype=torch.bfloat16, device="cuda")
            x_src[perm.long()] = a_buf[
                :Tk
            ]  # row p of the packing is x_src[perm[p]] = x_src[src[p] // k_div]
            for cfg in swapped_knobs():
                for (ch, dt), ref in refs.items():
                    got = grouped_gemm(a_buf, w, cnt, cfg, ch, dt, Tk=Tk)
                    assert torch.equal(bits(got.cpu()), bits(ref.cpu())), (
                        cfg.describe(),
                        ch,
                        dt,
                        counts[:4],
                        N,
                        K,
                        pad,
                    )
                    for k_div in (1, 3):
                        got = grouped_gemm_gather(
                            x_src, perm * k_div, k_div, w, cnt, cfg, ch, dt, Tk=Tk
                        )
                        assert torch.equal(bits(got.cpu()), bits(ref.cpu())), (
                            cfg.describe(),
                            ch,
                            dt,
                            counts[:4],
                            N,
                            K,
                            pad,
                            "gather",
                            k_div,
                        )
            with pytest.raises(ValueError):
                grouped_gemm_gather(x_src, perm, 1, w, cnt, dense, "plain", Tk=Tk)


@needs_device
def test_gather_form_of_the_op_equals_the_materialised_path():
    """The op with a swapped GEMM1 gathers the tokens' rows itself (the default for a swapped record with a narrow token
    tile: no gather launch, no permuted tensor) and gives the bits of the materialised path on the same records and of the
    dense records, at decode grid shapes with empty experts and one-token experts; ``gather=True`` on a dense record
    raises."""
    from flashinfer.fused_moe.batch_invariant.api import (
        GATHER_TOKEN_TILE_MAX,
        MoEWeights,
        fused_moe,
        route,
    )
    from flashinfer.fused_moe.batch_invariant.schedule import swapped_knobs
    from flashinfer.gemm.batch_invariant.generator import Knobs

    g = torch.Generator(device="cuda").manual_seed(5)
    dense = Knobs((64, 64), (1, 1), False, True, "m", 1)
    for T, k, H, I, E in [
        (1, 8, 2048, 768, 128),
        (4, 6, 1024, 512, 64),
        (16, 8, 1024, 256, 256),
        (64, 2, 512, 1024, 8),
    ]:
        x = (torch.randn(T, H, device="cuda", generator=g) * 0.5).to(torch.bfloat16)
        fc1 = (torch.randn(E, 2 * I, H, device="cuda", generator=g) * 0.02).to(
            torch.bfloat16
        )
        fc2 = (torch.randn(E, H, I, device="cuda", generator=g) * 0.02).to(
            torch.bfloat16
        )
        W = MoEWeights.prepare(fc1, fc2)
        ids, wts = route(torch.randn(T, E, device="cuda", generator=g), k)
        ref = bits(fused_moe(x, ids, wts, W, config1=dense, config2=dense).cpu())
        for sw in swapped_knobs():
            for gather in (None, False, True):
                out, im = fused_moe(
                    x,
                    ids,
                    wts,
                    W,
                    config1=sw,
                    config2=sw,
                    return_intermediates=True,
                    gather=gather,
                )
                gathered = gather is True or (
                    gather is None and sw.tile_n <= GATHER_TOKEN_TILE_MAX
                )
                assert (im["x_perm"] is None) == gathered, (
                    T,
                    sw.describe(),
                    gather,
                )
                assert torch.equal(bits(out.cpu()), ref), (T, sw.describe(), gather)
        with pytest.raises(ValueError):
            fused_moe(x, ids, wts, W, config1=dense, config2=dense, gather=True)


@needs_device
@pytest.mark.parametrize("act", ACTIVATIONS, ids=ACTIVATION_IDS)
def test_every_activation_on_the_gather_form_at_a_narrow_token_tile(act):
    """Every typed activation through the swapped GEMM1's gather form at the narrowest token tile (the decode regime's
    record: the token rows gathered by the kernel through the plan's slots, no permuted copy) and a swapped GEMM2: the op
    equals the class composed from its own pieces (the CPU chain on the fp32 accumulators, the dense batch-invariant GEMM
    per expert, the CPU combine) bit for bit; the dispatcher takes a swapped gather record at these few tokens."""
    from flashinfer.fused_moe.batch_invariant import api
    from flashinfer.fused_moe.batch_invariant.schedule import (
        default_configs,
        swapped_knobs,
    )
    from flashinfer.fused_moe.batch_invariant.spec import activation_of

    T, k, H, I, E = 4, 4, 512, 256, 16
    chain = activation_of(act)
    x, logits, w1, w2 = _problem(
        T, k, H, I, E, seed=17, gated=chain.gated, adversarial=True
    )
    W = api.MoEWeights.prepare(
        w1, w2, gated=chain.gated, act=chain.act, params=chain.params
    )
    ids, wts = api.route(logits, k)
    ref = _reference_ffn(x, ids, wts, w1, w2, chain)
    sw8 = [c for c in swapped_knobs() if (c.tile_m, c.tile_n) == (128, 8)][0]
    out, im = api.fused_moe(
        x, ids, wts, W, config1=sw8, config2=sw8, return_intermediates=True
    )
    assert im["x_perm"] is None  # the gather form
    assert torch.equal(bits(out.cpu()), bits(ref))
    c1, _ = default_configs(T, k, H, I, E, *api._part(x.device), gated=chain.gated)
    assert c1.swap_ab and c1.tile_n <= api.GATHER_TOKEN_TILE_MAX, c1.describe()


@needs_device
@pytest.mark.parametrize("act", [_SWIGLU, ReLU2()], ids=["gated", "ungated"])
def test_poisoned_intermediates_do_not_reach_the_bits(act):
    """Unspecified bytes and timing never reach the output: the op's intermediates (the permuted rows, GEMM1's output, GEMM2's
    output, the output itself) come from ``torch.empty``; with the caching allocator's blocks filled with NaN patterns before
    every call and a bandwidth-bound kernel running on a side stream of the same device during the call, the layer gives the
    bits of a clean run, ``RLK_STRESS_ITERS`` times (default 20), at a shape whose partial tiles leave padding rows in every
    GEMM (the rows past a group's end that the epilogue skips or masks)."""
    import os

    T, k, H, I, E = 64, 8, 256, 64, 256
    x, logits, w1, w2 = _problem(
        T, k, H, I, E, seed=7, gated=act.is_gated, adversarial=True
    )
    layer, pack = _layer(k, E, I, act), _weights(w1, w2, act)
    ref = bits(layer(_logits_pack(x, logits), pack).cpu())
    # the swapped records on the pre-routed op: their pad rows past the live ones come from torch.empty too
    from flashinfer.fused_moe.batch_invariant.api import MoEWeights, fused_moe, route
    from flashinfer.fused_moe.batch_invariant.schedule import swapped_knobs

    w = MoEWeights.from_view(pack.get_view(BatchInvariantMoeRunner.backend_key))
    ids, wts = route(logits, k)
    sw = swapped_knobs()[0]
    assert torch.equal(
        bits(fused_moe(x, ids, wts, w, config1=sw, config2=sw).cpu()), ref
    )
    side = torch.cuda.Stream()
    junk = torch.empty(256 << 20, dtype=torch.uint8, device="cuda")
    for i in range(int(os.environ.get("RLK_STRESS_ITERS", "20"))):
        for byte in (0x7F, 0xFF, 0x00):
            _poison_allocator(byte)
            with torch.cuda.stream(side):
                for _ in range(3):
                    junk.add_(1)
            out = layer(_logits_pack(x, logits), pack)
            assert torch.equal(bits(out.cpu()), ref), (i, hex(byte))
            _poison_allocator(byte)
            out = fused_moe(x, ids, wts, w, config1=sw, config2=sw)
            assert torch.equal(bits(out.cpu()), ref), (i, hex(byte), "swapped")
    torch.cuda.synchronize()


@needs_device
def test_combine_and_gather_warp_placements_keep_the_bits():
    """The combine's warps per token and the gather's warps per row are placements: every count gives the bits of one warp
    per token / row (each output vector's slot fold stays on one lane; the gather moves the same bytes), the gather is its
    definition ``x_perm[p] = x[src[p] // k]`` for bf16 and e4m3 rows, and the rules pick members of those sets at every T."""
    from flashinfer.fused_moe.batch_invariant.combine import (
        get_compiled_combine,
        warps_per_token,
    )
    from flashinfer.fused_moe.batch_invariant.permute import (
        get_compiled_gather,
        warps_per_row,
    )
    from flashinfer.gemm.batch_invariant.api import sm_count_of

    sms = sm_count_of(torch.device("cuda"))
    g = torch.Generator(device="cuda").manual_seed(3)
    for T, k, H in (
        (1, 8, 2048),
        (7, 4, 512),
        (300, 8, 2048),
        (1000, 8, 7168),
        (4096, 2, 4096),
    ):
        Tk = T * k
        perm = torch.randperm(Tk, device="cuda", generator=g).to(torch.int32)
        dest = perm.view(T, k)
        y = torch.randn(Tk, H, device="cuda", generator=g).to(torch.bfloat16)
        w = torch.rand(T, k, device="cuda", generator=g)
        outs = []
        for wpt in (1, 2, 4, 8, 16):
            out = torch.empty(T, H, dtype=torch.bfloat16, device="cuda")
            get_compiled_combine(k, "bf16", "bf16", wpt)(y, dest, w, out, T, H)
            outs.append(out)
        torch.cuda.synchronize()
        assert all(torch.equal(bits(outs[0]), bits(o)) for o in outs[1:]), (T, k, H)
        assert warps_per_token(T, H, sms) in (1, 2, 4, 8, 16)
        src = perm  # expanded row i = src[p] sits at position p: token i // k
        for fmt, x in (
            ("bf16", torch.randn(T, H, device="cuda", generator=g).to(torch.bfloat16)),
            (
                "e4m3",
                torch.randn(T, H, device="cuda", generator=g).to(torch.float8_e4m3fn),
            ),
        ):
            xps = []
            for wpr in (1, 2, 4, 8):
                xp = torch.empty(Tk, H, dtype=x.dtype, device="cuda")
                get_compiled_gather(k, fmt, wpr)(x, src, xp, Tk, H)
                xps.append(xp)
            torch.cuda.synchronize()
            assert torch.equal(bits(xps[0]), bits(x[(src // k).long()])), (fmt, T)
            assert all(torch.equal(bits(xps[0]), bits(xp)) for xp in xps[1:]), (fmt, T)
            assert warps_per_row(Tk, H // (16 // x.element_size()), sms) in (1, 2, 4, 8)


def _padded_plan_host(ex: torch.Tensor, E: int, align: int):
    """The padded permutation plan on the host: ``counts``, ``dest`` (the group offsets the exclusive prefix of the counts
    rounded up to ``align`` rows, the slots of a group in slot order) and ``src`` over the padded bound with ``-1`` in every
    padding slot -- the integers the block-scaled classes' padded plan defines."""
    T, k = ex.shape
    flat = ex.reshape(-1).cpu().long()
    n = flat.numel()
    counts = (
        torch.bincount(flat, minlength=E) if n else torch.zeros(E, dtype=torch.long)
    )
    padded = -(-counts // align) * align
    off = torch.cumsum(padded, 0) - padded
    order = torch.argsort(flat, stable=True)
    sorted_e = flat[order]
    group_start = torch.cumsum(counts, 0) - counts
    rank = torch.arange(n) - group_start[sorted_e]
    dest = torch.empty(n, dtype=torch.long)
    dest[order] = off[sorted_e] + rank
    n_pad = -(-(n + (align - 1) * min(E, n)) // align) * align if n else 0
    src = torch.full((n_pad,), -1, dtype=torch.long)
    src[dest] = torch.arange(n)
    return counts.int().cuda(), dest.view(T, k).int().cuda(), src.int().cuda()


@needs_device
@pytest.mark.parametrize("align", [1, 128])
@pytest.mark.parametrize(
    "T,k,E,method",
    [
        (1, 8, 128, "softmax_renorm"),
        (7, 4, 8, "softmax_renorm"),
        (16, 16, 1024, "softmax_renorm"),
        (13, 8, 128, "sigmoid_bias_renorm_scaled"),
        (0, 8, 128, "softmax_renorm"),
    ],
)
def test_route_plan_equals_route_and_plan(T, k, E, method, align):
    """``api.route_plan`` (the routing and the permutation plan in one launch for small token counts) gives the route kernel's
    bits and the plan's integers: experts, weights, counts, dest and src equal those of ``route`` followed by ``permute_plan``
    (``align`` 1) or by the padded plan of the block-scaled classes (``align`` 128: the group offsets at whole 128-row atoms,
    ``src`` over the padded bound with -1 in the padding slots, filled inside the launch)."""
    from flashinfer.fused_moe.batch_invariant import api
    from flashinfer.fused_moe.batch_invariant import spec as S

    meth = (
        S.SOFTMAX_RENORM if method == "softmax_renorm" else S.SIGMOID_BIAS_RENORM_SCALED
    )
    g = torch.Generator().manual_seed(T * 7 + E)
    logits = (torch.randn(max(T, 1), E, generator=g) * 2).float()[:T].cuda()
    bias = (torch.randn(E, generator=g) * 0.1).float().cuda() if meth.bias else None
    scale = 2.5 if meth.scaled else None
    ex, w = api.route(logits, k, meth, bias, scale)
    counts, dest, src = (
        api.permute_plan(ex, E) if align == 1 else _padded_plan_host(ex, E, align)
    )
    ex2, w2, counts2, dest2, src2 = api.route_plan(
        logits, k, meth, bias, scale, align=align
    )
    torch.cuda.synchronize()
    assert torch.equal(ex, ex2) and torch.equal(bits(w), bits(w2))
    assert (
        torch.equal(counts, counts2)
        and torch.equal(dest, dest2)
        and torch.equal(src, src2)
    )


@needs_device
@pytest.mark.parametrize(
    "T,k,E,method",
    [
        (13, 8, 128, "topk"),
        (13, 8, 128, "topk_sigmoid"),
        (9, 1, 64, "topk_sigmoid"),
        (13, 8, 128, "sigmoid_renorm_bias_scaled_g8x4"),
        (11, 4, 64, "sigmoid_renorm_bias_scaled_g4x1"),
    ],
)
def test_route_plan_routing_terms_equal_route_and_the_cpu_model(T, k, E, method):
    """The operator surface's routing terms through the fused routing + plan launch: ``TopK`` (the logits as weights),
    ``TopKSigmoid`` and ``Llama4``'s top-1 (the sigmoid of the chosen logits), the grouped ``DeepSeekV3`` at two group
    shapes -- ``route_plan`` gives ``route``'s ids and weights and ``permute_plan``'s integers, and both give the exact CPU
    model's selection and weights (the vectorised model on every row, ties in the logits included, the scalar model on
    sampled rows)."""
    from flashinfer.fused_moe.batch_invariant import api
    from flashinfer.fused_moe.batch_invariant import reference as R
    from flashinfer.fused_moe.batch_invariant import spec as S

    meth = S.METHODS[method]
    g = torch.Generator().manual_seed(T * 5 + E + k)
    logits = (torch.randn(T, E, generator=g) * 2).float()
    logits[0, : k + 1] = 3.0  # ties: the strict order (score desc, index asc)
    bias = (torch.randn(E, generator=g) * 0.1).float() if meth.bias else None
    scale = 1.75 if meth.scaled else None
    lg = logits.cuda()
    b = bias.cuda() if bias is not None else None
    ex, w = api.route(lg, k, meth, b, scale)
    counts, dest, src = api.permute_plan(ex, E)
    ex2, w2, counts2, dest2, src2 = api.route_plan(lg, k, meth, b, scale)
    torch.cuda.synchronize()
    assert torch.equal(ex, ex2) and torch.equal(bits(w), bits(w2))
    assert torch.equal(counts, counts2) and torch.equal(dest, dest2)
    assert torch.equal(src, src2)
    ex_c, w_c = R.route_cpu(logits, k, meth, bias, scale)
    assert torch.equal(ex2.cpu(), ex_c) and torch.equal(bits(w2.cpu()), bits(w_c))
    for t in range(0, T, 4):
        sel, ws = R.route_exact(
            logits[t].tolist(),
            k,
            meth,
            bias.tolist() if bias is not None else None,
            scale,
        )
        assert ex_c[t].tolist() == sel and w_c[t].tolist() == ws, t


@needs_device
def test_alternating_inputs_under_programmatic_dependent_launch():
    """Two problems run alternately through the op, back to back without host syncs (the kernels' PDL chains overlap: a
    kernel's prologue runs while its predecessor computes, and the allocator hands every reused intermediate the other
    call's bytes), many times; every output equals the problem's isolated result bit for bit. A missing or misplaced
    ``griddepcontrol.wait`` would read the other call's intermediates."""
    from flashinfer.fused_moe.batch_invariant import api
    from flashinfer.fused_moe.batch_invariant import spec as S

    T, k, H, I, E = 64, 8, 256, 64, 256
    probs = []
    for seed in (3, 11):
        x, logits, w1, w2 = _problem(T, k, H, I, E, seed=seed, adversarial=True)
        ids, wts = api.route(logits, k, S.SOFTMAX_RENORM)
        ref = bits(api.fused_moe(x, ids, wts, (w1, w2)))
        torch.cuda.synchronize()
        probs.append((x, ids, wts, (w1, w2), ref))
    outs = []
    for _ in range(20):
        for x, ids, wts, w, _r in probs:
            outs.append(api.fused_moe(x, ids, wts, w))
    torch.cuda.synchronize()
    for i, out in enumerate(outs):
        assert torch.equal(bits(out), probs[i % 2][4]), i


@needs_device
@pytest.mark.parametrize(
    "T,k,E", [(3, 8, 64), (16, 16, 128), (16, 8, 1024), (0, 4, 16)]
)
def test_route_plan_dual_equals_route_and_the_dual_plan(T, k, E):
    """``api.route_plan(dual=True)``: the dense positions and the padded ones in one launch equal ``route`` followed by the
    block-scaled classes' ``permute_plan_dual`` (experts, weights, counts, dest, src, dest_pad, pos_pad)."""
    from flashinfer.fused_moe.batch_invariant import api
    from flashinfer.fused_moe.batch_invariant import spec as S
    from flashinfer.fused_moe.batch_invariant.api_fp4 import permute_plan_dual

    g = torch.Generator().manual_seed(T * 3 + E)
    logits = (torch.randn(max(T, 1), E, generator=g) * 2).float()[:T].cuda()
    ex, w = api.route(logits, k, S.SOFTMAX_RENORM)
    counts, dest, src, dest_pad, pos_pad = permute_plan_dual(ex, E)
    ex2, w2, counts2, dest2, src2, dest_pad2, pos_pad2 = api.route_plan(
        logits, k, S.SOFTMAX_RENORM, dual=True
    )
    torch.cuda.synchronize()
    assert torch.equal(ex, ex2) and torch.equal(bits(w), bits(w2))
    assert torch.equal(counts, counts2) and torch.equal(dest, dest2)
    assert torch.equal(src, src2)
    assert torch.equal(dest_pad, dest_pad2) and torch.equal(pos_pad, pos_pad2)


@needs_device
def test_layer_fused_routing_at_small_t_matches_prerouted_routing():
    """From logits at a small token count the runner routes and plans in one launch; the output equals the pre-routed modes'
    (the same ids and weights from ``route``) bit for bit."""
    from flashinfer.fused_moe.batch_invariant import api
    from flashinfer.fused_moe.batch_invariant import spec as S

    T, k, H, I, E = 5, 4, 256, 128, 16
    x, logits, w1, w2 = _problem(T, k, H, I, E, seed=3)[:4]
    layer, W = _layer(k, E, I), _weights(w1, w2)
    out = layer(_logits_pack(x, logits), W)
    ids, wts = api.route(logits, k, S.SOFTMAX_RENORM)
    out2 = layer(_routed_pack(x, ids, wts), W)
    assert torch.equal(bits(out), bits(out2))


@needs_device
@pytest.mark.parametrize("E", [48, 64])
def test_nan_logits_route_to_the_lowest_untaken_experts_with_nan_weights(E):
    """An expert whose selection score is NaN is never selected. A row with fewer than ``top_k`` non-NaN logits (one with
    none at all) gets the lowest expert indices it has not taken in its remaining slots, with NaN weights: every id stays
    in ``[0, E)`` (never the bucket's absent experts at ``E = 48``, never the argmax sentinel at ``E = 64``), the row's
    output is NaN, nothing faults, and the rows without a NaN keep the class's bits, in the fused route + plan form (a
    small token count) and the two-launch form; ``route_plan`` gives ``route`` + ``permute_plan``'s integers on such
    logits. A row with exactly ``top_k`` finite logits selects them in the strict order, with the NaN experts absent from
    the weights; every method's ids and weights on the NaN rows are the exact model's."""
    from flashinfer.fused_moe.batch_invariant import api
    from flashinfer.fused_moe.batch_invariant import reference as R
    from flashinfer.fused_moe.batch_invariant import spec as S

    k, H, I = 8, 256, 128
    keep = {
        1: 3,
        5: 0,
        9: 1,
        7: k,
    }  # token -> its finite logits (7: a boundary row, k of them)
    for T in (12, 40):
        x, logits, w1, w2 = _problem(T, k, H, I, E, seed=5, adversarial=True)
        logits = logits.clone()
        finite = {}
        for t, m in keep.items():
            cols = torch.randperm(E, generator=torch.Generator().manual_seed(t))[:m]
            finite[t] = cols.tolist()
            mask = torch.ones(E, dtype=torch.bool)
            mask[cols] = False
            logits[t, mask.cuda()] = float("nan")
        ids, wts = api.route(logits, k, S.SOFTMAX_RENORM)
        ids_c, wts_c, logits_c = ids.cpu(), wts.cpu(), logits.cpu()
        assert torch.all((ids_c >= 0) & (ids_c < E))
        for t, cols in finite.items():
            order = sorted(cols, key=lambda e: (-float(logits_c[t, e]), e))
            m = len(cols)
            assert ids_c[t, :m].tolist() == order, t
            taken, pad = set(order), []
            for _ in range(k - m):
                pad.append(min(set(range(E)) - taken))
                taken.add(pad[-1])
            assert ids_c[t, m:].tolist() == pad, t
            if m < k:
                assert torch.isnan(wts_c[t]).all(), (
                    t
                )  # the renormalisation spreads the NaN over the row
        clean = torch.tensor([t not in keep for t in range(T)])
        ref_ids, ref_w = _reference_route(
            logits_c[clean], k, RoutingMethodType.Renormalize
        )
        assert torch.equal(ids_c[clean], ref_ids) and torch.equal(
            bits(wts_c[clean]), bits(ref_w)
        )
        ex2, w2_, counts2, dest2, src2 = api.route_plan(logits, k, S.SOFTMAX_RENORM)
        counts, dest, src = api.permute_plan(ids, E)
        assert torch.equal(ids, ex2) and torch.equal(bits(wts), bits(w2_))
        assert torch.equal(counts, counts2) and torch.equal(dest, dest2)
        assert torch.equal(src, src2)
        # the NaN rule per method, ids and weights of the NaN rows against the exact model: the row maximum skips a NaN
        # logit, its softmax term is +0 and its selection score NaN, so the finite experts' weights are those of the row
        # without the NaN logits (Default / Renormalize, the sigmoid methods with and without bias, scale and groups)
        bias = (
            (torch.randn(E, generator=torch.Generator().manual_seed(E)) * 0.1)
            .float()
            .cuda()
        )
        for rm, b_, sc in (
            (S.SOFTMAX, None, None),
            (S.SOFTMAX_RENORM, None, None),
            (S.SIGMOID, None, None),
            (S.SIGMOID_RENORM, None, None),
            (S.SIGMOID_BIAS_RENORM_SCALED, bias, 1.75),
            (S.SIGMOID_BIAS_RENORM_SCALED.with_groups(8, 4), bias, 1.75),
        ):
            ids_m, wts_m = api.route(logits, k, rm, b_, sc)
            ids_m, wts_m = ids_m.cpu(), wts_m.cpu()
            b_c = None if b_ is None else b_.cpu().tolist()
            for t, cols in finite.items():
                sel, ws = R.route_exact(logits_c[t].tolist(), k, rm, b_c, sc)
                assert ids_m[t].tolist() == sel, (rm.name, t)
                assert _same_bits_or_both_nan(wts_m[t], torch.tensor(ws)), (rm.name, t)
                if len(cols) == k and not rm.grouped:
                    if rm.score == "softmax":
                        # the NaN experts as -inf logits of the same row: the clamped exp's terms are absorbed exactly
                        # by the finite experts' partial sums at these magnitudes, so the bits are the +0 terms' (the
                        # sum tree of the row keeps its shape: a sub-row of another expert count is another tree)
                        row = logits_c[t].clone()
                        row[torch.isnan(row)] = float("-inf")
                        sel_s, ws_s = R.route_exact(row.tolist(), k, rm, b_c, sc)
                        assert sel_s == sel and ws_s == ws, (rm.name, t)
                    else:
                        # per-expert weights: the row without its NaN logits selects and weights the same experts
                        sub = logits_c[t, cols].tolist()
                        sub_b = None if b_c is None else [b_c[e] for e in cols]
                        sel_s, ws_s = R.route_exact(sub, k, rm, sub_b, sc)
                        assert [cols[e] for e in sel_s] == sel and ws_s == ws, (
                            rm.name,
                            t,
                        )
            clean_ids, clean_w = R.route_cpu(
                logits_c[clean], k, rm, None if b_ is None else b_.cpu(), sc
            )
            assert torch.equal(ids_m[clean], clean_ids) and torch.equal(
                bits(wts_m[clean]), bits(clean_w)
            ), rm.name
        layer, W = _layer(k, E, I), _weights(w1, w2)
        out = layer(_logits_pack(x, logits), W)
        nan_rows = torch.tensor([keep.get(t, k) < k for t in range(T)]).cuda()
        assert torch.isnan(out[nan_rows]).all()
        ref = layer(_routed_pack(x[clean.cuda()], ref_ids.cuda(), ref_w.cuda()), W)
        assert torch.equal(bits(out[clean.cuda()]), bits(ref))


@needs_device
def test_pre_routed_ids_outside_the_expert_range_are_dropped_slots():
    """A pre-routed expert id outside ``[0, E)`` (``-1``, ``E``, ``2^30``: a framework's dropped slot) is dropped: the plan
    does not count it (``dest -1``, ``src -1`` past the valid rows), the gather and the GEMMs never touch it, and the
    combine folds the remaining slots in slot order with the term ``+0`` in its place, so the output equals the class's on
    the same rows with those slots at a valid id and weight ``+0``; a token whose slots are all dropped gives a zero row;
    the other tokens keep their bits. No host validation, no fault; the one-launch plan below ``PLAN_MULTI_MIN_N``
    expanded rows and the two-launch form (a partial final block) above it."""
    from flashinfer.fused_moe.batch_invariant import api
    from flashinfer.fused_moe.batch_invariant import spec as S
    from flashinfer.fused_moe.batch_invariant.api import PLAN_MULTI_MIN_N

    k, H, I, E = 8, 256, 128, 64
    bad = (-1, E, 1 << 30)
    for T in (96, PLAN_MULTI_MIN_N // k + 3):
        x, logits, w1, w2 = _problem(T, k, H, I, E, seed=21, adversarial=True)
        ids, wts = _reference_route(logits, k, RoutingMethodType.Renormalize)
        ids_bad = ids.clone()
        rows = torch.randperm(T, generator=torch.Generator().manual_seed(T))[: T // 4]
        for j, t in enumerate(rows.tolist()):
            ids_bad[t, j % k] = bad[j % 3]
            ids_bad[t, (j + 3) % k] = bad[(j + 1) % 3]
        ids_bad[rows[0]] = torch.tensor(
            [bad[i % 3] for i in range(k)], dtype=torch.int32
        )
        dropped = (ids_bad < 0) | (ids_bad >= E)
        counts, dest, src = api.permute_plan(ids_bad.cuda(), E)
        n_valid = int((~dropped).sum())
        assert int(counts.sum()) == n_valid
        assert torch.equal(dest.cpu().view(-1) < 0, dropped.view(-1))
        assert torch.all(src[n_valid:] == -1) and torch.all(src[:n_valid] >= 0)
        valid_pos = dest.view(-1)[~dropped.view(-1).cuda()].long()
        assert torch.equal(
            src[valid_pos].cpu(), torch.nonzero(~dropped.view(-1)).view(-1).int()
        )
        layer, W = _layer(k, E, I), _weights(w1, w2)
        out = layer(_routed_pack(x, ids_bad.cuda(), wts.cuda()), W)
        ids_ref = torch.where(dropped, torch.zeros_like(ids), ids)
        wts_ref = torch.where(dropped, torch.zeros_like(wts), wts)
        ref = _reference_ffn(
            x, ids_ref.cuda(), wts_ref.cuda(), w1, w2, S.activation_of(_SWIGLU)
        )
        assert torch.equal(bits(out.cpu()), bits(ref))
        assert torch.all(out[rows[0]] == 0)
        # the combine oracle over the op's own intermediates folds the dropped slots as +0: the kernel's bits
        from flashinfer.fused_moe.batch_invariant import reference as R

        out_api, im = api.fused_moe(
            x, ids_bad.cuda(), wts.cuda(), (w1, w2), return_intermediates=True
        )
        assert torch.equal(bits(out_api.cpu()), bits(out.cpu()))
        assert torch.equal(
            bits(out_api.cpu()), bits(R.combine_cpu(im["y"], im["dest"], wts))
        )
        whole = (~dropped.any(dim=1)).cuda()
        ref_whole = layer(_routed_pack(x, ids.cuda(), wts.cuda()), W)
        assert torch.equal(bits(out[whole]), bits(ref_whole[whole]))
        # the dual plan forms (the block-scaled classes' second packing), both launches: the dense integers of the plan above,
        # dest_pad -1 at the dropped slots, pos_pad -1 past the valid rows (every entry written: the buffers start poisoned)
        from flashinfer.fused_moe.batch_invariant.permute import (
            PLAN_BLOCK,
            get_compiled_plan,
            get_compiled_plan_multi,
        )

        n = T * k
        flat = ids_bad.cuda().view(-1)
        valid_i = torch.nonzero(~dropped.view(-1)).view(-1).cuda()
        for multi in (False, True):
            c2 = torch.empty(E, dtype=torch.int32, device="cuda")
            d2, s2, dp, pp = (
                torch.full((n,), -7, dtype=torch.int32, device="cuda") for _ in range(4)
            )
            if multi:
                nb = (n + PLAN_BLOCK - 1) // PLAN_BLOCK
                hist_blk = torch.empty(nb * E, dtype=torch.int32, device="cuda")
                get_compiled_plan_multi(1, True, 128)(
                    flat, c2, d2, s2, dp, pp, hist_blk, n, E, nb
                )
            else:
                get_compiled_plan(1, True, 128)(flat, c2, d2, s2, dp, pp, n, E)
            torch.cuda.synchronize()
            assert torch.equal(c2, counts) and torch.equal(d2.view(T, k), dest)
            assert torch.equal(s2, src)
            assert torch.all(dp.view(T, k)[dropped.cuda()] == -1), multi
            assert torch.all(pp[n_valid:] == -1) and torch.all(pp[:n_valid] >= 0), multi
            assert torch.all(dp[valid_i] >= 0)
            assert torch.equal(pp[d2[valid_i].long()], dp[valid_i]), multi


@needs_device
def test_every_slot_dropped_launches_the_grouped_gemms_without_a_tile():
    """With every expanded row dropped the plan's counts are all zero while the grouped GEMMs still launch (``Tk > 0``):
    the scheduler's tile total is zero, every CTA takes the invalid tile and exits (no decode of an empty group), the
    output is the zero row of every token -- pre-routed ids all ``-1`` through the op on the dense and on the swapped
    records, and an expert-parallel rank none of whose local experts any token selects, pre-routed and from logits,
    finalized (zero rows) and unfinalized (the map all ``-1``)."""
    from flashinfer.fused_moe.batch_invariant import api
    from flashinfer.fused_moe.batch_invariant.schedule import default_configs

    T, k, H, I, E = 37, 4, 256, 128, 16
    x, logits, w1, w2 = _problem(T, k, H, I, E, seed=44)
    ids = torch.full((T, k), -1, dtype=torch.int32, device="cuda")
    wts = torch.rand(T, k, device="cuda")
    out, im = api.fused_moe(x, ids, wts, (w1, w2), return_intermediates=True)
    torch.cuda.synchronize()
    assert torch.all(out == 0) and int(im["counts"].sum()) == 0
    assert torch.all(im["dest"] == -1)
    for swap in (False, True):
        c1, c2 = default_configs(T, k, H, I, E, *api._part(x.device), swap=swap)
        assert c1.swap_ab == swap and c2.swap_ab == swap
        out2 = api.fused_moe(x, ids, wts, (w1, w2), config1=c1, config2=c2)
        torch.cuda.synchronize()
        assert torch.all(out2 == 0), swap
    e_local = 4
    off = E - e_local
    ids_g, w_g = _reference_route(logits, k, RoutingMethodType.Renormalize)
    ids_g = torch.where(
        ids_g >= off, ids_g - off, ids_g
    ).cuda()  # no slot on the rank's experts
    w_g = w_g.cuda()
    W_r = _weights(w1[off:].contiguous(), w2[off:].contiguous())
    rank = MoELayer(_ep_config(k, E, I, off, e_local), device=torch.device("cuda"))
    rank_unf = MoELayer(
        _ep_config(k, E, I, off, e_local, False), device=torch.device("cuda")
    )
    assert torch.all(rank(_routed_pack(x, ids_g, w_g), W_r) == 0)
    y, w, dest = rank_unf(_routed_pack(x, ids_g, w_g), W_r)
    assert torch.all(dest == -1) and y.shape == (T * k, H)
    logits_m = logits.clone()
    logits_m[:, off:] = float(
        "-inf"
    )  # k unmasked experts remain: the masked ones are never selected
    assert torch.all(rank(_logits_pack(x, logits_m), W_r) == 0)
    _, _, dest_l = rank_unf(_logits_pack(x, logits_m), W_r)
    assert torch.all(dest_l == -1)


@needs_device
def test_cold_scaled_runner_first_forward_under_graph_capture():
    """A fresh layer of a scaled method (``DeepSeekV3``: ``routed_scaling_factor``) whose first forward runs under CUDA graph
    capture captures and replays the eager bits, and an eager call after the capture gives them too: the scale constant is
    built at the runner's construction (a blocking copy, before any capture), never copied to the device inside a forward. The
    kernels are warmed by a sibling layer (the JIT compiles outside captures); the captured layer itself is cold."""
    T, k, H, I, E = 48, 6, 256, 128, 32
    x, logits, w1, w2 = _problem(T, k, H, I, E, seed=31, adversarial=True)
    bias = (torch.randn(E, generator=torch.Generator().manual_seed(32)) * 0.1).cuda()

    def make():
        return MoELayer(
            MoEConfig(
                routing=RoutingConfig(
                    num_experts=E,
                    top_k=k,
                    method=RoutingMethodType.DeepSeekV3,
                    routed_scaling_factor=1.75,
                ),
                quant=QuantConfig(),
                experts=ExpertConfig(intermediate_size=I),
                activation=SwiGLU(),
                backend=BackendOptions((BatchInvariantBf16Config(),)),
                execution=ExecutionConfig(enable_pdl=False, tune_max_num_tokens=T),
            ),
            device=torch.device("cuda"),
        )

    W = _weights(w1, w2)
    ref = make()(_logits_pack(x, logits, bias), W)
    torch.cuda.synchronize()
    cold = make()
    pack = _logits_pack(x, logits, bias)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out_g = cold(pack, W)
    torch.cuda.synchronize()
    for _ in range(2):
        out_g.zero_()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(bits(out_g), bits(ref))
    assert torch.equal(bits(cold(pack, W)), bits(ref))


@needs_device
@pytest.mark.parametrize("T,k,E", [(2048, 8, 64), (2049, 8, 256), (1100, 16, 1024)])
def test_multi_launch_plan_equals_the_host_plan(T, k, E):
    """At and above ``PLAN_MULTI_MIN_N`` expanded rows ``permute_plan`` runs the two-launch block form (``PlanBlocksKernel``
    / ``PlanFinishKernel``): at the threshold exactly (whole blocks), one token past it (a partial final block) and at the
    widest expert count, its ``counts`` / ``dest`` / ``src`` equal an independent host plan (a stable sort by expert, slot
    order inside a group) and the one-launch form's on the same ids."""
    from flashinfer.fused_moe.batch_invariant import api
    from flashinfer.fused_moe.batch_invariant.api import PLAN_MULTI_MIN_N
    from flashinfer.fused_moe.batch_invariant.permute import (
        PLAN_BLOCK,
        get_compiled_plan,
    )

    n = T * k
    assert n >= PLAN_MULTI_MIN_N and (n % PLAN_BLOCK == 0) == (T == 2048)
    ids = torch.randint(
        0, E, (T, k), generator=torch.Generator().manual_seed(n), dtype=torch.int32
    )
    counts, dest, src = api.permute_plan(ids.cuda(), E)
    counts_h, dest_h, src_h = _padded_plan_host(ids, E, 1)
    assert torch.equal(counts, counts_h) and torch.equal(dest, dest_h)
    assert torch.equal(src, src_h)
    c1 = torch.empty(E, dtype=torch.int32, device="cuda")
    d1 = torch.empty(n, dtype=torch.int32, device="cuda")
    s1 = torch.empty(n, dtype=torch.int32, device="cuda")
    get_compiled_plan(1, False)(ids.cuda().view(-1), c1, d1, s1, d1, d1, n, E)
    assert torch.equal(c1, counts) and torch.equal(d1.view(T, k), dest)
    assert torch.equal(s1, src)


@needs_device
def test_f32_prerouted_weights_round_in_the_combine_kernel():
    """f32 pre-routed weights that are not bf16 values: the layer's packed mode rounds them in the combine kernel (no host
    pass over the slots) and gives the bits of its packed mode on bf16 weights and of the unpacked mode on those bf16
    weights; the op's ``w_round`` gives the bits of the op on the caller-rounded weights."""
    T, k, H, I, E = 257, 8, 1024, 512, 128
    x, logits, w1, w2 = _problem(T, k, H, I, E, seed=9, adversarial=True)
    layer = _layer(k, E, I)
    W = _weights(w1, w2)
    ids, weights = _reference_route(logits, k, RoutingMethodType.Renormalize)
    weights = weights.float()
    w16 = weights.to(torch.bfloat16)
    assert not torch.equal(weights, w16.float())  # the rounding is exercised
    out_p32 = layer(_routed_pack(x, ids.cuda(), weights.cuda(), packed=True), W)
    out_p16 = layer(_routed_pack(x, ids.cuda(), w16.cuda(), packed=True), W)
    out_u16 = layer(_routed_pack(x, ids.cuda(), w16.cuda()), W)
    assert torch.equal(bits(out_p32), bits(out_p16))
    assert torch.equal(bits(out_p32), bits(out_u16))
    from flashinfer.fused_moe.batch_invariant.api import MoEWeights, fused_moe

    Wm = MoEWeights.prepare(w1, w2)
    a = fused_moe(x, ids.cuda(), weights.cuda(), Wm, w_round=True)
    b = fused_moe(x, ids.cuda(), w16.float().cuda(), Wm)
    assert torch.equal(bits(a), bits(b))


def test_pick_memos_and_launch_handles_follow_the_rankings():
    """The runners' memoised picks, every MoE ranking memo and the launch-handle cache follow the dispatcher's rank cache:
    a clear of the rankings (a device's registered numbers, ``rank.cache_clear()``) bumps the pick generation, empties the
    ranking memos of every class dispatcher and forgets the handles; ``clear_kernel_cache`` is the handles' own clear."""
    import importlib

    from flashinfer.fused_moe.batch_invariant import api
    from flashinfer.fused_moe.batch_invariant import runner as R
    from flashinfer.fused_moe.batch_invariant import schedule as S_
    from flashinfer.gemm.batch_invariant import heuristic as H

    g = R.pick_generation()
    S_.rank_grouped(7, 1536, 2048, 128, "swiglu", 212, "sm_107", 3, n_active=56)
    assert S_._rank_grouped.cache_info().currsize >= 1
    api._HANDLES[("probe",)] = None
    api.clear_kernel_cache()
    assert not api._HANDLES
    api._HANDLES[("probe",)] = None
    H.rank.cache_clear()
    assert R.pick_generation() == g + 1
    assert S_._rank_grouped.cache_info().currsize == 0
    assert not api._HANDLES
    for mod, fn in (
        ("schedule_fp4", "_rank_grouped_fp4"),
        ("schedule_fp8bs", "_rank_grouped_fp8bs"),
        ("schedule_mxfp8", "_rank_grouped_mx"),
        ("schedule_mxfp4w8a", "_rank_grouped_mx"),
    ):
        m = importlib.import_module(f"flashinfer.fused_moe.batch_invariant.{mod}")
        assert getattr(m, fn).cache_clear in H._RANK_DEPENDENT_CACHES, mod


def test_lazy_names_resolve_once_and_keep_the_light_import():
    """``LazyNames`` binds every name of its loader at the first access and serves attributes afterwards; the loaders of
    the runners name the kernel modules, which the package's import leaves unloaded until a kernel is first needed."""
    from flashinfer.batch_invariant.support import LazyNames

    loads = []

    def load():
        loads.append(1)
        return dict(a=1, b=2)

    names = LazyNames(load)
    assert names.b == 2 and names.a == 1 and loads == [1]
    assert "a" in vars(names) and "b" in vars(names)
    assert not hasattr(names, "c")


@needs_device
def test_forward_memoises_the_pick_and_the_launch_handles():
    """A forward after the first at a shape ranks nothing and fetches no compiled object: the runner's pick is memoised per
    (token count, hidden size), the activation term is derived once, the two GEMM launches take cached handles keyed by
    the indexed device, the record and the chain, and the memos empty with the rankings; the bits are the same throughout."""
    from flashinfer.fused_moe.batch_invariant import api
    from flashinfer.fused_moe.batch_invariant.runner import pick_generation
    from flashinfer.gemm.batch_invariant.heuristic import rank

    T, k, H, I, E = 5, 4, 256, 128, 16
    x, logits, w1, w2 = _problem(T, k, H, I, E, seed=77)
    layer = _layer(k, E, I)
    W = _weights(w1, w2)
    runner = layer.runners[0]
    assert isinstance(runner, BatchInvariantMoeRunner)
    pack = _logits_pack(x, logits)
    ref = bits(layer(pack, W))
    assert runner._act is not None and runner._activation() is runner._act
    api.clear_kernel_cache()
    runner._picks.clear()
    calls = []
    orig = runner._ranked

    def counted(*args, **kw):
        calls.append(1)
        return orig(*args, **kw)

    runner._ranked = counted  # type: ignore[method-assign]
    try:
        assert torch.equal(bits(layer(pack, W)), ref)
        assert len(calls) == 1 and (T, H) in runner._picks
        handles = dict(api._HANDLES)
        assert len(handles) >= 2
        dev = torch.cuda.current_device()
        assert all(key[0] == dev for key in handles)
        assert torch.equal(bits(layer(pack, W)), ref)
        assert len(calls) == 1 and handles == api._HANDLES
        rank.cache_clear()  # the rankings' clear takes the handles with it and retires the picks (dropped at the next pick)
        assert not api._HANDLES and runner._picks_gen != pick_generation()
        assert torch.equal(bits(layer(pack, W)), ref)
        assert len(calls) == 2 and api._HANDLES.keys() == handles.keys()
    finally:
        del runner._ranked
    # the public op on the same records gives the same bits as the runner's launch on the validated pack
    ids, wts = api.route(logits.cuda(), k, runner._method)
    c1, c2 = runner._pick(T)
    out = api.fused_moe(
        x.cuda(),
        ids,
        wts,
        api.MoEWeights.from_view(W.get_view(runner.backend_key)),
        config1=c1,
        config2=c2,
    )
    assert torch.equal(bits(out), ref)


def test_grouped_raster_argument_is_validated_and_names_one_object():
    """The grouped body's raster order is a launch argument: the two raster placements of a record name one compiled object
    (``kernel_name`` without the raster and grid tokens: ``Knobs.describe_object`` of the object record), ``object_record``
    keeps every other knob, and a raster value outside the record space is a host error before any launch; the swapped
    records keep the raster in their object name (one raster, no twin)."""
    import dataclasses
    import re

    from flashinfer.fused_moe.batch_invariant.blocks import compile as C
    from flashinfer.gemm.batch_invariant.generator import Knobs

    rm = Knobs((128, 128), (1, 2), False, True, "m", 1)
    rn = dataclasses.replace(rm, raster_along="n")
    assert C.object_record(rm) == C.object_record(rn) == rm
    assert C.object_record(dataclasses.replace(rn, grid_clusters=7)) == rm
    for chain in ("swiglu", "plain", "relu2"):
        a, b = C.kernel_name(rm, chain), C.kernel_name(rn, chain)
        assert a == b and re.search(r"_r[mn](_|$)|_g\d", a) is None, a
        assert a.startswith("grouped_bf16_") and "_mma128x128_cl1x2_1cta_tma" in a
    other = dataclasses.replace(rm, mma_tiler_mn=(128, 256))
    assert C.kernel_name(other, "plain") != C.kernel_name(rm, "plain")
    assert C.raster_arg(rm) == 1 and C.raster_arg(rn) == 0
    with pytest.raises(ValueError, match="raster"):
        C.raster_arg(dataclasses.replace(rm, raster_along="k"))
    sw = Knobs((128, 16), (1, 1), False, True, "m", 1, swap_ab=True)
    assert "_rm_" in C.swapped_kernel_name(sw, "plain")


@needs_device
def test_raster_placements_share_one_compiled_object_and_the_bits(monkeypatch):
    """The two raster placements of a grouped record launch ONE compiled object (one ``jit.build_and_load`` name without the
    raster token) with bit-identical outputs, through the grouped GEMM entry and through the fused op with the twins as
    GEMM1's and GEMM2's records; a swapped record's object is its own. The order reaches the kernel as its last launch
    argument, each twin's own value, also at a shape of several M blocks and N tiles per expert, where the two orders
    visit the tiles differently and both give another record's bits."""
    import dataclasses
    import re

    import flashinfer.batch_invariant.jit as J
    from flashinfer.fused_moe.batch_invariant import api
    from flashinfer.fused_moe.batch_invariant.blocks import compile as C
    from flashinfer.gemm.batch_invariant.generator import Knobs

    names = []
    orig = J.build_and_load

    def recording(module, kernel, compile_fn):
        names.append(kernel)
        return orig(module, kernel, compile_fn)

    J.build_and_load = recording
    try:
        C._compiled_grouped.cache_clear()
        api.clear_kernel_cache()
        T, k, H, I, E = 300, 4, 256, 128, 16
        x, logits, w1, w2 = _problem(T, k, H, I, E, seed=91, adversarial=True)
        w = api.MoEWeights.prepare(w1, w2)
        ids, wts = api.route(logits, k)
        base = Knobs((128, 128), (1, 2), False, True, "m", 1)
        twin = dataclasses.replace(base, raster_along="n")
        assert C.get_compiled_grouped(base, w.chain1) is C.get_compiled_grouped(
            twin, w.chain1
        )
        ref = bits(api.fused_moe(x, ids, wts, w, config1=base, config2=base))
        for c1, c2 in ((twin, base), (base, twin), (twin, twin)):
            assert torch.equal(
                bits(api.fused_moe(x, ids, wts, w, config1=c1, config2=c2)), ref
            ), (c1.describe(), c2.describe())
        counts, dest, src = api.permute_plan(ids, E)
        x_perm = api.gather_rows(x, src, k, T * k, 0, "bf16")[1]
        a_m = api.grouped_gemm(x_perm, w.w1i, counts, base, w.chain1)
        a_n = api.grouped_gemm(x_perm, w.w1i, counts, twin, w.chain1)
        assert torch.equal(bits(a_m), bits(a_n))
        # two objects (GEMM1's chain, GEMM2's), each asked of the loader once: a twin never asks again
        grouped = [n for n in names if n.startswith("grouped_bf16_")]
        assert len(grouped) == len(set(grouped)) == 2 and all(
            re.search(r"_r[mn](_|$)", n) is None for n in grouped
        ), names
        # the raster argument at the kernel's boundary, at a shape with 3 / 0 / 2 / 1 M blocks and 3 N tiles
        handle_of, rasters = api.launch_handle, []

        def recording(*args, **kw):
            h = handle_of(*args, **kw)

            def kernel(*operands):
                rasters.append(operands[-1])
                return h.kernel(*operands)

            return h._replace(kernel=kernel)

        monkeypatch.setattr(api, "launch_handle", recording)
        g = torch.Generator().manual_seed(93)
        E2, N2, K2 = 4, 768, 256
        cnt = torch.tensor([300, 0, 150, 40], dtype=torch.int32, device="cuda")
        rows = torch.randn(490, K2, generator=g).to(torch.bfloat16).cuda()
        wide = torch.randn(E2, N2, K2, generator=g).to(torch.bfloat16).cuda()
        small = Knobs((64, 64), (1, 1), False, True, "m", 1)
        want = bits(api.grouped_gemm(rows, wide, cnt, small, "plain"))
        for record, arg in ((base, 1), (twin, 0)):
            got = api.grouped_gemm(rows, wide, cnt, record, "plain")
            assert torch.equal(bits(got), want), record.describe()
            assert rasters[-1] == arg == C.raster_arg(record)
    finally:
        J.build_and_load = orig


def test_combine_warps_per_token_is_validated_and_names_one_object():
    """The combine's warps per token and its weight rounding are launch arguments: every count and both roundings name one
    compiled object (``combine_kernel_name`` carries the slots and the formats, no placement or rounding token), the
    placement's argument is the count's log2, the rule's picks are counts the argument takes, and a count outside them is a
    host error before any launch."""
    import inspect
    import re

    from flashinfer.fused_moe.batch_invariant import combine as CB

    name = CB.combine_kernel_name(8, "bf16", "bf16")
    assert name == "moe_combine_k8_bf16_bf16" and re.search(r"_w(r|\d)", name) is None
    assert "w_round" not in inspect.signature(CB.combine_kernel_name).parameters
    assert CB.combine_kernel_name(4, "bf16", "bf16") != name
    assert [CB.wpt_arg(w) for w in CB.WPT_VALUES] == [0, 1, 2, 3, 4]
    for bad in (0, 3, 32, -1):
        with pytest.raises(ValueError, match="warps per token"):
            CB.wpt_arg(bad)
    for sms in (148, 212):
        for T in (1, 2, 7, 64, 300, 4096, 100000):
            for H in (8, 256, 2048, 7168, 16384):
                assert CB.warps_per_token(T, H, sms) in CB.WPT_VALUES, (T, H, sms)


@needs_device
def test_combine_placements_share_one_compiled_object_and_the_bits():
    """Every warps-per-token placement of the combine, with either weight rounding, launches ONE compiled object (one
    ``jit.build_and_load`` name per slot count, without a placement or rounding token) and gives the bits of the class's
    CPU fold (``reference.combine_cpu``; the rounded weights' fold with ``w_round``), a dropped slot included."""
    import flashinfer.batch_invariant.jit as J
    from flashinfer.fused_moe.batch_invariant import combine as CB
    from flashinfer.fused_moe.batch_invariant.reference import combine_cpu

    names = []
    orig = J.build_and_load

    def recording(module, kernel, compile_fn):
        names.append(kernel)
        return orig(module, kernel, compile_fn)

    J.build_and_load = recording
    try:
        CB.get_compiled_combine.cache_clear()
        CB._compiled_combine.cache_clear()
        g = torch.Generator(device="cuda").manual_seed(17)
        for T, k, H in ((1, 8, 2048), (37, 4, 512), (300, 8, 7168)):
            Tk = T * k
            dest = (
                torch.randperm(Tk, device="cuda", generator=g)
                .to(torch.int32)
                .view(T, k)
                .clone()
            )
            dest[0, k - 1] = -1  # a dropped slot: the term +0
            y = torch.randn(Tk, H, device="cuda", generator=g).to(torch.bfloat16)
            w = torch.rand(T, k, device="cuda", generator=g)
            kernels, refs = set(), []
            for w_round in (False, True):
                w_ref = w.to(torch.bfloat16).float() if w_round else w
                ref = bits(combine_cpu(y, dest, w_ref))
                refs.append(ref)
                for wpt in CB.WPT_VALUES:
                    out = torch.empty(T, H, dtype=torch.bfloat16, device="cuda")
                    launch = CB.get_compiled_combine(k, "bf16", "bf16", wpt, w_round)
                    kernels.add(id(launch.func))
                    assert launch.args == (CB.wpt_arg(wpt), int(w_round))
                    launch(y, dest, w, out, T, H)
                    torch.cuda.synchronize()
                    assert torch.equal(bits(out.cpu()), ref), (T, k, H, wpt, w_round)
            assert len(kernels) == 1, (T, k, H)
            assert not torch.equal(refs[0], refs[1]), "the rounding changes the fold"
        assert sorted(names) == [
            "moe_combine_k4_bf16_bf16",
            "moe_combine_k8_bf16_bf16",
        ], names
    finally:
        J.build_and_load = orig
        CB.get_compiled_combine.cache_clear()
        CB._compiled_combine.cache_clear()


@needs_device
def test_a_malformed_weight_view_is_refused_where_it_enters():
    """The launch runs on operands the pack validated, the weight view's tensors among them (the grouped entries' rules on
    the weights; nothing else reads a view's tensors before the kernels do): a view with a weight of another dtype, a K-strided weight or a second weight that does not fit the first is refused by the layer
    and by the public op with a host error naming the view, and the well-formed view still gives its bits."""
    from flashinfer.fused_moe.batch_invariant import api

    T, k, H, I, E = 5, 4, 256, 128, 16
    x, logits, w1, w2 = _problem(T, k, H, I, E, seed=79)
    layer, W = _layer(k, E, I), _weights(w1, w2)
    runner = layer.runners[0]
    key = runner.backend_key
    pack = _logits_pack(x, logits)
    ref = bits(layer(pack, W))
    view = W.get_view(key)
    w2v = view["w2"]
    strided = torch.zeros(E, H, 2 * I, dtype=w2v.dtype, device=w2v.device)[:, :, ::2]
    ids, wts = api.route(logits.cuda(), k, runner._method)
    for name, bad, err in (
        ("w2", w2v.float(), TypeError),
        ("w2", strided, ValueError),
        ("w2", w2v[:, :, : I - 8].contiguous(), ValueError),
    ):
        malformed = dict(view)
        malformed[name] = bad
        Wb = MoEWeightPack({})
        Wb.prepare_for(key, malformed)
        with pytest.raises(err, match="weight view"):
            layer(pack, Wb)
        with pytest.raises(err, match="weight view"):
            api.fused_moe(x.cuda(), ids, wts, api.MoEWeights.from_view(malformed))
    assert torch.equal(bits(layer(pack, W)), ref)


@needs_device
def test_a_weight_view_is_read_and_checked_once_until_it_changes(monkeypatch):
    """The view ``prepare_weights`` hands out keeps the weights object the runner built and checked from it: it is read
    and checked at the first call and not at the next ones; an item replaced or a tensor changed in place is noticed (a
    malformed one is refused, the restored view gives its bits); a copy of the view is a plain mapping, read at every
    call; and what is kept lives in the view: the layer holds nothing of a weight pack that was dropped."""
    import gc
    import weakref

    from flashinfer.fused_moe.batch_invariant import api

    T, k, H, I, E = 5, 4, 256, 128, 16
    x, logits, w1, w2 = _problem(T, k, H, I, E, seed=83)
    layer, W = _layer(k, E, I), _weights(w1, w2)
    pack = _logits_pack(x, logits)
    runner = layer.runners[0]
    ref = bits(layer(pack, W))
    view = W.get_view(runner.backend_key)
    reads = []
    from_view = api.MoEWeights.from_view
    monkeypatch.setattr(
        api.MoEWeights,
        "from_view",
        staticmethod(lambda v: (reads.append(1), from_view(v))[1]),
    )
    kept = runner.pack_inputs(pack, W).weights
    assert runner.pack_inputs(pack, W).weights is kept and not reads
    assert torch.equal(bits(layer(pack, W)), ref) and not reads
    # an item replaced: read and checked again
    good = view["w2"]
    view["w2"] = good.float()
    with pytest.raises(TypeError, match="weight view"):
        layer(pack, W)
    view["w2"] = good
    assert torch.equal(bits(layer(pack, W)), ref) and len(reads) == 2
    assert torch.equal(bits(layer(pack, W)), ref) and len(reads) == 2
    # a tensor changed in place: read and checked again
    view["w2"].transpose_(1, 2)
    with pytest.raises(ValueError, match="weight view"):
        layer(pack, W)
    view["w2"].transpose_(1, 2)
    assert torch.equal(bits(layer(pack, W)), ref) and len(reads) == 4
    # a copy is a plain mapping: read at every call
    Wc = MoEWeightPack({})
    Wc.prepare_for(runner.backend_key, dict(view))
    assert torch.equal(bits(layer(pack, Wc)), ref)
    assert torch.equal(bits(layer(pack, Wc)), ref) and len(reads) == 6
    # a well-formed weight in its place, by replacement and by an in-place write: the launch reads the view as it is
    # now (the bits of a plain copy of it), nothing derived from the weight it held before
    good, other = (
        view["w2"],
        _weights(*_problem(T, k, H, I, E, seed=89)[2:]).get_view(runner.backend_key)[
            "w2"
        ],
    )
    assert other.shape == good.shape and not torch.equal(other, good)

    def as_a_copy():
        Wd = MoEWeightPack({})
        Wd.prepare_for(runner.backend_key, dict(view))
        return bits(layer(pack, Wd))

    view["w2"] = other
    replaced = bits(layer(pack, W))
    assert torch.equal(replaced, as_a_copy()) and not torch.equal(replaced, ref)
    view["w2"] = good
    assert torch.equal(bits(layer(pack, W)), ref)
    saved = good.clone()
    good.copy_(other)
    assert torch.equal(bits(layer(pack, W)), replaced)
    good.copy_(saved)
    assert torch.equal(bits(layer(pack, W)), ref)
    # a pack prepared and called under inference mode (its tensors track no version) is kept as well
    with torch.inference_mode():
        Wi = _weights(w1, w2)
        assert torch.equal(bits(layer(pack, Wi)), ref)
        assert (
            runner.pack_inputs(pack, Wi).weights is runner.pack_inputs(pack, Wi).weights
        )
        assert torch.equal(bits(layer(pack, Wi)), ref)
    # the kept object lives in the view: a dropped pack is released
    W2 = _weights(w1, w2)
    assert torch.equal(bits(layer(pack, W2)), ref)
    alive = weakref.ref(W2.get_view(runner.backend_key)["w1i"])
    del W2
    gc.collect()
    assert alive() is None


def test_the_weight_view_keeps_what_was_checked_until_it_or_a_tensor_changes():
    """``api._WeightView``: what a runner keeps in a view is handed out under its key while the view and its tensors are
    as they were checked -- not after an item is set, deleted or updated, not after a tensor's in-place change (a write, a
    resize, a ``.data`` assignment; for inference tensors, which track no version, a change of what the checks read), not
    for a change made while the view was being checked, and never from a copy or a pickle, which carry the items alone."""
    import copy
    import io
    import pickle

    from flashinfer.fused_moe.batch_invariant import api

    w1 = torch.zeros(4, 16, 8, dtype=torch.bfloat16)
    w2 = torch.zeros(4, 8, 8, dtype=torch.bfloat16)
    items = {"w1i": w1, "w2": w2, "gated": True, "act": "silu", "params": ()}
    view = api.MoEWeights(w1, w2).view()
    assert isinstance(view, dict) and list(view) == list(items)
    assert all(view[n] is v or view[n] == v for n, v in items.items())
    kept = api.MoEWeights(w1, w2)

    def keep():
        # what a runner keeps: a weights object over the view's own tensors
        nonlocal kept
        w, ticket = api.kept_weights(view, "class")
        if w is None:
            kept = api.MoEWeights(view["w1i"], view["w2"])
            api.keep_weights(view, ticket, "class", kept)
        assert api.kept_weights(view, "class") == (kept, None)

    assert api.kept_weights({}, "class") == (
        None,
        None,
    )  # a plain mapping keeps nothing
    keep()
    assert api.kept_weights(view, "another class")[0] is None
    for change in (
        lambda: w1.resize_(4, 16, 4),
        lambda: w2.fill_(1.0),
        lambda: setattr(w1, "data", torch.zeros(2, 2, 2, dtype=torch.bfloat16)),
        lambda: view.__setitem__("w2", w2.clone()),
        lambda: view.update(act="relu2"),
        lambda: view.pop("act"),
        lambda: view.setdefault("act", "silu"),
        lambda: view.__delitem__("act"),
        lambda: view.__ior__({"act": "silu"}),
        lambda: view.popitem(),
        lambda: view.clear(),
    ):
        keep()
        change()
        assert api.kept_weights(view, "class")[0] is None
    # a change between the ticket and the keep: what was built before it is never handed out
    view.update(items)
    for change in (lambda: view.__setitem__("act", "relu2"), lambda: w2.zero_()):
        w, ticket = api.kept_weights(view, "class")
        change()
        api.keep_weights(view, ticket, "class", kept)
        assert api.kept_weights(view, "class")[0] is None
    keep()
    saved = io.BytesIO()
    torch.save(view, saved)
    saved.seek(0)
    for c in (
        dict(view),
        view.copy(),
        copy.copy(view),
        copy.deepcopy(view),
        pickle.loads(pickle.dumps(view)),
        torch.load(saved, weights_only=True),
    ):
        assert type(c) is not type(view) and list(c) == list(view)
        assert api.kept_weights(c, "class") == (None, None)
    # inference tensors track no version: the view keeps on what the checks read of them
    with torch.inference_mode():
        i1 = torch.zeros(4, 16, 8, dtype=torch.bfloat16)
        i2 = torch.zeros(4, 8, 8, dtype=torch.bfloat16)
        view = api.MoEWeights(i1, i2).view()
        keep()
        i2.fill_(1.0)  # a write changes nothing the checks read
        assert api.kept_weights(view, "class")[0] is kept
        for change in (
            lambda: i2.transpose_(1, 2),
            lambda: i1.resize_(4, 16, 4),
            lambda: view.__setitem__("w2", i2.clone()),
        ):
            keep()
            change()
            assert api.kept_weights(view, "class")[0] is None
    keep()  # and outside the mode that made them


def test_the_launch_operands_are_built_once_for_a_kept_weights_object_only():
    """``api.launch_operands``: what a fused launch derives from the weights alone is built once per argument set for the
    weights object a view keeps (the runner's own, dropped with the view), and at every call for a caller's weights
    object, whose fields may change between calls."""
    from flashinfer.fused_moe.batch_invariant import api

    w1 = torch.zeros(4, 16, 8, dtype=torch.bfloat16)
    w2 = torch.zeros(4, 8, 8, dtype=torch.bfloat16)
    built = []

    def build(w, *args):
        built.append(args)
        return w.w1i.permute(1, 2, 0), w.w2.permute(1, 2, 0)

    mine = api.MoEWeights(w1, w2)
    a = api.launch_operands(mine, build)
    b = api.launch_operands(mine, build)
    assert (
        len(built) == 2 and a[0] is not b[0]
    )  # a caller's object: built at every call
    mine.w2 = torch.ones(4, 8, 8, dtype=torch.bfloat16)
    assert (
        api.launch_operands(mine, build)[1]._base is mine.w2
    )  # of the fields as they are now
    view = mine.view()
    w, ticket = api.kept_weights(view, "class")
    kept = api.MoEWeights.from_view(view)
    api.keep_weights(view, ticket, "class", kept)
    del built[:]
    a = api.launch_operands(kept, build, "x")
    assert api.launch_operands(kept, build, "x") is a and a[0]._base is w1
    c = api.launch_operands(
        kept, build, "y"
    )  # other arguments: built once each, both kept
    assert c is not a and api.launch_operands(kept, build, "x") is a
    assert api.launch_operands(kept, build, "y") is c and built == [("x",), ("y",)]
    view["w2"] = w2  # the view changed: its next weights object starts without them
    w, ticket = api.kept_weights(view, "class")
    again = api.MoEWeights.from_view(view)
    api.keep_weights(view, ticket, "class", again)
    assert api.launch_operands(again, build, "x")[1]._base is w2 and len(built) == 3


def test_a_bulk_update_that_raises_part_way_retires_the_kept_weights():
    """``update`` and ``|=`` of a weight view with a sequence whose later element is malformed raise after the earlier
    items were replaced: what was kept from the view before is retired all the same, so the next call reads and checks
    the mapping as it stands."""
    from flashinfer.fused_moe.batch_invariant import api

    w1 = torch.zeros(4, 16, 8, dtype=torch.bfloat16)
    w2 = torch.zeros(4, 8, 8, dtype=torch.bfloat16)
    for bulk in (
        lambda view, items: view.update(items),
        lambda view, items: view.__ior__(items),
    ):
        view = api.MoEWeights(w1, w2).view()
        _, ticket = api.kept_weights(view, "class")
        api.keep_weights(view, ticket, "class", api.MoEWeights(w1, w2))
        assert api.kept_weights(view, "class")[0] is not None
        replacement = w2.clone()
        with pytest.raises((ValueError, TypeError)):
            bulk(view, [("w2", replacement), ("no value",)])
        assert view["w2"] is replacement  # the first item went in before the error
        assert api.kept_weights(view, "class")[0] is None


def test_tuned_head_counts_the_placements_of_one_grouped_object_once():
    """``schedule.tuned_head`` counts compiled objects: grouped records that differ in their launch arguments alone (the
    raster order, the grid) are one object -- the identity ``blocks.compile.object_record`` compiles under, which
    ``schedule.object_key`` restates over the whole grouped space; a swapped record's grid likewise -- so they do not shut
    out the record of a second object; and the first record stays whatever the limit."""
    import dataclasses

    from flashinfer.fused_moe.batch_invariant import schedule as S
    from flashinfer.fused_moe.batch_invariant.blocks.compile import (
        object_record,
        swapped_kernel_name,
    )
    from flashinfer.gemm.batch_invariant.generator import Knobs

    gm = Knobs((128, 256), (1, 2), False, True, "m", 1)
    gg = dataclasses.replace(gm, grid_clusters=7)
    gn = dataclasses.replace(gm, raster_along="n")
    g2 = Knobs((128, 192), (1, 2), False, True, "m", 1)
    g3 = Knobs((256, 256), (2, 1), True, True, "m", 1)
    for g in (gm, gg, gn, g2, g3):
        assert S.object_key(g) == object_record(g)
    assert S.object_key(gg) == S.object_key(gn) == S.object_key(gm) == gm
    # the dispatcher restates the object's identity (it imports no kernel module): in step over the grouped space
    for c in S.grouped_knobs():
        for twin in (
            c,
            dataclasses.replace(c, raster_along="n"),
            dataclasses.replace(c, grid_clusters=5),
        ):
            assert S.object_key(twin) == object_record(twin) == object_record(c)
    # a swapped record's grid is a launch argument as well: one name, one object
    for c in S.swapped_knobs():
        other = dataclasses.replace(c, grid_clusters=5)
        assert S.object_key(other) == S.object_key(c) == c
        assert swapped_kernel_name(other, "plain") == swapped_kernel_name(c, "plain")
    assert S.tuned_head([gm, gg, g2, g3]) == [gm, gg, g2]
    assert S.tuned_head([gm, gn, gg, g2, g3]) == [gm, gn, gg, g2]
    for limit in (0, -3):
        assert S.tuned_head([gm, g2, g3], limit) == [gm]
        assert S.tuned_head([gm, gg, g2], limit) == [gm, gg]
        assert S.tuned_head([], limit) == []


@needs_device
def test_grouped_entries_fetch_the_compiled_object_once(monkeypatch):
    """``grouped_gemm`` and ``grouped_gemm_gather`` ask for the compiled object once per call: a call with rows gets it
    from the launch (its handle, once kept, asks no more), an empty call asks for it itself, since an empty call still
    compiles the object. The records fix their grid, so the handle is kept without the device's occupancy answer (a
    cold device may still be on the fallback count, whose handle is built again: the test below)."""
    import dataclasses

    from flashinfer.fused_moe.batch_invariant import api
    from flashinfer.fused_moe.batch_invariant.schedule import swapped_knobs
    from flashinfer.gemm.batch_invariant.generator import Knobs

    bodies = api._k.bodies
    calls = []
    for name in ("get_compiled_grouped", "get_compiled_swapped"):
        orig = getattr(bodies, name)

        def counted(*args, _orig=orig, _name=name, **kw):
            calls.append(_name)
            return _orig(*args, **kw)

        monkeypatch.setattr(bodies, name, counted)
    g = torch.Generator().manual_seed(23)
    E, N, K = 4, 128, 256
    counts = [3, 0, 9, 4]
    Tk = sum(counts)
    cnt = torch.tensor(counts, dtype=torch.int32, device="cuda")
    w = torch.randn(E, N, K, generator=g).to(torch.bfloat16).cuda()
    a = torch.randn(Tk, K, generator=g).to(torch.bfloat16).cuda()
    perm = torch.randperm(Tk, generator=g).to(torch.int32).cuda()
    dense = dataclasses.replace(
        Knobs((64, 64), (1, 1), False, True, "m", 1), grid_clusters=4
    )
    narrow = dataclasses.replace(
        next(c for c in swapped_knobs() if c.swap_ab), grid_clusters=4
    )
    empty = torch.zeros(E, dtype=torch.int32, device="cuda")
    for entry, cfg, args, none in (
        (api.grouped_gemm, dense, (a, w, cnt), (a[:0], w, empty)),
        (
            api.grouped_gemm_gather,
            narrow,
            (a, perm, 1, w, cnt),
            (a, perm[:0], 1, w, empty),
        ),
    ):
        api.clear_kernel_cache()
        calls.clear()
        ref = entry(*args, cfg, "plain", Tk=Tk)
        assert len(calls) == 1, (entry.__name__, calls)  # the launch's own fetch
        again = entry(*args, cfg, "plain", Tk=Tk)
        assert len(calls) == 1, (entry.__name__, calls)  # the kept handle: no fetch
        assert torch.equal(bits(ref), bits(again))
        api.clear_kernel_cache()
        calls.clear()
        out = entry(*none, cfg, "plain", Tk=0)
        assert out.shape[0] == 0 and len(calls) == 1, (entry.__name__, calls)


def test_a_launch_handle_is_kept_only_at_the_devices_recorded_cluster_count(
    monkeypatch,
):
    """``api.launch_handle`` keeps a handle once its cluster count is the device's answer: the count recorded for the
    device (or the record's own grid). A count returned as the fallback while the occupancy query was still being retried
    is not kept, also when another thread recorded the measured count in between: the next call builds the handle again."""
    import dataclasses

    from flashinfer.fused_moe.batch_invariant import api
    from flashinfer.gemm.batch_invariant.generator import Knobs

    dev = torch.device("cuda", 0)
    cfg = Knobs((128, 128), (1, 2), False, True, "m", 1)
    size = cfg.cluster_m * cfg.cluster_n
    saved = dict(api._CO_RESIDENT)
    built = []

    def build():
        built.append(1)
        return "kernel"

    api.clear_kernel_cache()
    try:
        monkeypatch.setattr(api, "persistent_clusters", lambda d, c: 99)  # the fallback
        api._CO_RESIDENT.pop((0, size), None)
        h = api.launch_handle(dev, cfg, ("probe",), build)
        assert h.clusters == 99 and not api._HANDLES  # nothing recorded yet
        api._CO_RESIDENT[(0, size)] = (
            53  # recorded by another thread after the fallback was returned
        )
        h = api.launch_handle(dev, cfg, ("probe",), build)
        assert h.clusters == 99 and not api._HANDLES and len(built) == 2
        monkeypatch.setattr(api, "persistent_clusters", lambda d, c: 53)
        h = api.launch_handle(dev, cfg, ("probe",), build)
        assert h.clusters == 53 and len(api._HANDLES) == 1
        assert api.launch_handle(dev, cfg, ("probe",), build) is h and len(built) == 3
        # a record that fixes its grid is kept at that grid
        fixed = dataclasses.replace(cfg, grid_clusters=7)
        monkeypatch.setattr(api, "persistent_clusters", lambda d, c: c.grid_clusters)
        hf = api.launch_handle(dev, fixed, ("probe",), build)
        assert (
            hf.clusters == 7 and api.launch_handle(dev, fixed, ("probe",), build) is hf
        )
    finally:
        api._CO_RESIDENT.clear()
        api._CO_RESIDENT.update(saved)
        api.clear_kernel_cache()


def test_a_launch_handle_built_across_a_clear_is_not_kept(monkeypatch):
    """A handle whose kernel was being built when another thread cleared the handles (``clear_kernel_cache()``) is
    returned and not kept: it is stored in the table its lookup read, which the clear replaced, so no handle from before a
    clear is handed out after it -- also for a record that fixes its grid, which is kept without asking the device."""
    import dataclasses

    from flashinfer.fused_moe.batch_invariant import api
    from flashinfer.gemm.batch_invariant.generator import Knobs

    dev = torch.device("cuda", 0)
    cfg = dataclasses.replace(
        Knobs((128, 128), (1, 2), False, True, "m", 1), grid_clusters=7
    )
    built = []

    def build_then_cleared():
        built.append(1)
        if len(built) == 1:
            api.clear_kernel_cache()  # another thread, between the lookup and the store
        return "kernel"

    monkeypatch.setattr(api, "persistent_clusters", lambda d, c: c.grid_clusters)
    api.clear_kernel_cache()
    try:
        h = api.launch_handle(dev, cfg, ("probe",), build_then_cleared)
        assert h.clusters == 7 and not api._HANDLES
        again = api.launch_handle(dev, cfg, ("probe",), build_then_cleared)
        assert again is not h and len(built) == 2 and len(api._HANDLES) == 1
        assert api.launch_handle(dev, cfg, ("probe",), build_then_cleared) is again
        assert len(built) == 2
    finally:
        api.clear_kernel_cache()


def test_the_memo_of_picks_is_bounded():
    """A runner's memo of picks does not grow with the token counts it has seen: it starts over at
    ``runner.PICKS_MAX`` entries, and a pick taken again afterwards is the same pick."""
    from flashinfer.fused_moe.batch_invariant import runner as R

    r = BatchInvariantMoeRunner(_config(8, 64, 256), torch.device("cuda", 0))
    r._part = (212, "sm_107")  # the ranking's part, as the build sets it
    r._hidden = 1024
    picks = {T: r._pick(T) for T in range(1, 1025)}
    assert 0 < len(r._picks) <= R.PICKS_MAX
    assert all(r._pick(T) == picks[T] for T in range(1, 1025, 97))
    assert len(r._picks) <= R.PICKS_MAX


def test_a_pick_computed_across_a_clear_of_the_rankings_is_not_kept():
    """A pick whose rankings were read before another thread cleared them (``clear_rank_cache()``; that thread's own
    pick then takes the runner's memo at the new generation) is returned but not kept: the generation is read before the
    rankings and the pick is stored only when it is unchanged, in a memo that belongs to one generation."""
    from flashinfer.fused_moe.batch_invariant.runner import pick_generation
    from flashinfer.gemm.batch_invariant.heuristic import rank

    r = BatchInvariantMoeRunner(_config(8, 64, 256), torch.device("cuda", 0))
    r._part = (212, "sm_107")  # the ranking's part, as the build sets it
    r._hidden = 1024
    orig, calls = r._ranked, []

    def ranked_then_cleared(T, H=None):
        out = orig(T, H)
        calls.append(T)
        if len(calls) == 1:
            rank.cache_clear()  # another thread clears the rankings ...
            r._memo()  # ... and takes the memo for its own pick
        return out

    r._ranked = ranked_then_cleared  # type: ignore[method-assign]
    g = pick_generation()
    first = r._pick(7)
    assert pick_generation() == g + 1 and (7, 1024) not in r._picks
    assert r._pick(7) == first and calls == [7, 7] and (7, 1024) in r._picks
    assert r._pick(7) == first and calls == [7, 7]


def test_a_pick_is_ranked_and_kept_at_the_calls_hidden_size():
    """A forward passes its hidden size to the pick: the memo's key and the ranking take that one value, whatever the
    runner's last hidden size is by then (another thread's forward at another size moves it between the two reads)."""
    r = BatchInvariantMoeRunner(_config(8, 64, 256), torch.device("cuda", 0))
    r._part = (212, "sm_107")  # the ranking's part, as the build sets it
    r._hidden = 1024
    want = r._ranked(7)
    orig, asked = r._ranked, []

    def ranked_after_another_forward(T, H=None):
        r._hidden = 2048  # another thread's forward, at another hidden size
        asked.append(H)
        return orig(T, H)

    r._ranked = ranked_after_another_forward  # type: ignore[method-assign]
    r._hidden = 2048
    assert r._pick(7, 1024) == (want[0][0], want[1][0]) and asked == [1024]
    assert (7, 1024) in r._picks and (7, 2048) not in r._picks
    assert r._ranked(7, 1024) == want and r._tuned_records(7, 1024)[0] == want[0]
    r._hidden = 1024
    assert r._pick(7) == r._pick(
        7, 1024
    )  # the runner's last hidden size when none is passed


def test_launch_operands_keep_aliases_and_build_copies_per_launch():
    """``api.launch_operands``: for a weights object a view keeps, a set of operands that aliases the weights' memory is
    built once per arguments and kept; a set with a tensor that is a copy is marked ``_PER_LAUNCH`` and built at every
    launch. A weights object no view keeps has its operands built at every call."""
    from flashinfer.fused_moe.batch_invariant import api

    w1 = torch.zeros(4, 16, 8, dtype=torch.bfloat16)
    w2 = torch.zeros(4, 8, 8, dtype=torch.bfloat16)
    view = api.MoEWeights(w1, w2).view()
    w = api.MoEWeights(view["w1i"], view["w2"])
    calls = []

    def aliasing(w, tag):
        calls.append(("alias", tag))
        return w.w1i.permute(1, 2, 0), w.w2.permute(1, 2, 0)

    def copying(w, tag):
        calls.append(("copy", tag))
        return w.w1i.permute(1, 2, 0), w.w2.clone()

    api.launch_operands(w, aliasing, "a")
    api.launch_operands(w, aliasing, "a")
    assert calls == [("alias", "a")] * 2  # a caller's object: nothing stays with it
    calls.clear()
    api.keep_weights(view, api.kept_weights(view, "class")[1], "class", w)
    assert api.kept_weights(view, "class")[0] is w
    first = api.launch_operands(w, aliasing, "a")
    assert api.launch_operands(w, aliasing, "a") is first and len(calls) == 1
    assert api.launch_operands(w, aliasing, "b") is not first and len(calls) == 2
    calls.clear()
    one, two = (api.launch_operands(w, copying, "c") for _ in range(2))
    assert w._ops[("c",)] is api._PER_LAUNCH and one is not two
    assert calls == [("copy", "c")] * 2 and one[1] is not two[1]


@needs_device
def test_kept_launch_operands_alias_the_weights():
    """What a kept weights object keeps for the launches aliases the view's tensors (the kernel views of the weights):
    the prepared view's operands are all kept. This class flattens no scale bytes; the classes that do test the
    operand sets built per launch (a set with a copy is never kept)."""
    from flashinfer.fused_moe.batch_invariant import api

    T, k, H, I, E = 9, 4, 256, 128, 16
    x, logits, w1, w2 = _problem(T, k, H, I, E, seed=131)
    layer, W = _layer(k, E, I), _weights(w1, w2)
    pack = _logits_pack(x, logits)
    runner = layer.runners[0]
    view = W.get_view(runner.backend_key)

    layer(pack, W)
    w = view._kept[2]
    assert w._ops and all(ops is not api._PER_LAUNCH for ops in w._ops.values())
    for ops in w._ops.values():
        assert api._storages(api._tensors_in(ops)) <= w._own


@needs_device
def test_a_mutable_item_of_the_weight_view_changed_in_place_is_seen():
    """A non-tensor item of the view that can change in place (the activation's parameters given as a list) is compared
    by value with what it was when the weights were kept: a change made in place, which moves neither the view's token nor
    any tensor, has the view read and checked again, as every call does for a plain mapping. The prepared view's items
    are immutable, so its kept weights compare nothing per call."""
    from flashinfer.batch_invariant import BatchInvariantUnsupportedError

    T, k, H, I, E = 9, 4, 256, 128, 16
    x, logits, w1, w2 = _problem(T, k, H, I, E, seed=131)
    layer, W = _layer(k, E, I), _weights(w1, w2)
    pack = _logits_pack(x, logits)
    runner = layer.runners[0]
    view = W.get_view(runner.backend_key)

    ref = bits(layer(pack, W))
    assert view._kept[6] == ()
    params = list(view["params"])
    view["params"] = params  # the same parameters as a list
    assert torch.equal(bits(layer(pack, W)), ref)
    kept = view._kept[2]
    assert view._kept[6] and view._kept[6][0][0] is params
    assert torch.equal(bits(layer(pack, W)), ref) and view._kept[2] is kept
    params.append(2.0)  # in place: other parameters than the layer's activation
    with pytest.raises(BatchInvariantUnsupportedError):
        layer(pack, W)
    params.pop()
    assert torch.equal(bits(layer(pack, W)), ref)


def test_kept_weights_follow_a_mutable_item_by_value():
    """``api.kept_weights``: an item that cannot change in place (a scalar, a string, a tuple of such) is not looked at
    again; a list, a dict or a tuple holding one is copied with the kept weights and compared with that copy at every
    call, and an item that cannot be compared is never trusted; a view with an item that cannot be copied keeps nothing
    (it is read and checked at every call, as a plain mapping is)."""
    import threading

    from flashinfer.fused_moe.batch_invariant import api

    w1 = torch.zeros(4, 16, 8, dtype=torch.bfloat16)
    w2 = torch.zeros(4, 8, 8, dtype=torch.bfloat16)

    def keep(view):
        w, ticket = api.kept_weights(view, "class")
        if w is None:
            api.keep_weights(
                view, ticket, "class", api.MoEWeights(view["w1i"], view["w2"])
            )
        return api.kept_weights(view, "class")[0] is not None

    view = api.MoEWeights(w1, w2).view()
    assert keep(view) and view._kept[6] == ()
    for item, change in (
        ([4.0], lambda v: v.__setitem__(0, 8.0)),
        ({"limit": 4.0}, lambda v: v.update(limit=8.0)),
        ((1.0, [2.0]), lambda v: v[1].append(3.0)),
        ({1.0, 2.0}, lambda v: v.add(3.0)),
    ):
        view = api.MoEWeights(w1, w2).view()
        view["params"] = item
        assert keep(view) and keep(view) and len(view._kept[6]) == 1
        change(item)
        assert api.kept_weights(view, "class")[0] is None
        assert keep(view)  # kept again with the item as it now stands
    view = api.MoEWeights(w1, w2).view()
    view["params"] = object()  # no equality of its own: a copy never equals it
    assert not keep(view)
    view = api.MoEWeights(w1, w2).view()
    view["params"] = [threading.Lock()]  # cannot be copied: no ticket, nothing kept
    assert api.kept_weights(view, "class") == (None, None) and not keep(view)
    assert api._immutable((1, "a", (2.0, None))) and not api._immutable((1, [2]))


@needs_device
def test_a_weight_view_for_another_shape_is_unsupported_not_malformed():
    """A weight view whose tensors do not fit the layer's configuration (another expert count, hidden or intermediate
    size, a scale block outside the class's sizes) is refused as unsupported: the typed error, raised by the comparison
    of the weights with the configuration before the tensors' own operand rules are checked. Through the layer and the
    runner, for a plain mapping and for a view that keeps its weights."""
    from flashinfer.batch_invariant import BatchInvariantUnsupportedError

    T, k, H, I, E = 9, 4, 256, 128, 16
    x, logits, w1, w2 = _problem(T, k, H, I, E, seed=131)
    layer, W = _layer(k, E, I), _weights(w1, w2)
    pack = _logits_pack(x, logits)
    runner = layer.runners[0]
    view = W.get_view(runner.backend_key)

    ref = bits(layer(pack, W))
    cases = (
        ("w1i", lambda t: t[:-1]),  # one expert fewer than the second weight
        ("w1i", lambda t: t[..., : t.shape[-1] // 2]),  # another hidden size
    )
    for name, change in cases:
        changed = dict(view)
        changed[name] = change(view[name])
        other = MoEWeightPack({})
        other.prepare_for(runner.backend_key, changed)
        for call in (
            lambda: layer(pack, other),
            lambda: runner.pack_inputs(pack, other),
        ):
            with pytest.raises(BatchInvariantUnsupportedError):
                call()
        saved = view[name]
        view[name] = change(saved)
        with pytest.raises(BatchInvariantUnsupportedError):
            layer(pack, W)
        view[name] = saved
        assert torch.equal(bits(layer(pack, W)), ref), name


def test_a_launch_handle_builds_its_kernel_before_it_asks_the_cluster_count(
    monkeypatch,
):
    """``api.launch_handle`` fetches the compiled object first: a record outside the record space fails in its compile
    (the getter's own refusal), not in the device's cluster query for a cluster shape no device has."""
    from flashinfer.fused_moe.batch_invariant import api
    from flashinfer.gemm.batch_invariant.generator import Knobs

    asked = []
    monkeypatch.setattr(api, "persistent_clusters", lambda d, c: asked.append(1) or 1)

    def build():
        raise AssertionError("no such record")

    cfg = Knobs((128, 128), (1, 2), False, True, "m", 1)
    api.clear_kernel_cache()
    with pytest.raises(AssertionError, match="no such record"):
        api.launch_handle(torch.device("cuda", 0), cfg, ("probe",), build)
    assert not asked and not api._HANDLES


@needs_device
def test_the_public_op_checks_a_callers_plan_on_the_host(monkeypatch):
    """A caller's plan is checked on the host by the public op before a launch reads it -- ``counts`` a contiguous int32
    ``[E]``, every map a contiguous int32 covering the slots (another integer type, one entry short, a strided view, the
    plan of no slot over one expert and a plan of another length are refused) -- and a well-formed one gives the op's own
    plan's bits (a map given flat or by slots is the same entries); the layer's plan is the op's own and is not checked again."""
    from flashinfer.fused_moe.batch_invariant import api

    T, k, H, I, E = 6, 4, 256, 128, 8
    x, logits, w1, w2 = _problem(T, k, H, I, E, seed=5)
    layer, W, pack = _layer(k, E, I), _weights(w1, w2), _logits_pack(x, logits)
    ids, wts = api.route(logits, k)
    w = api.MoEWeights.prepare(w1, w2)
    every = slice(None)
    call = lambda plan, rows=every, **form: api.fused_moe(  # noqa: E731
        x[rows], ids[rows], wts[rows], w, plan=plan, **form
    )
    plans = tuple(api.permute_plan(*a) for a in ((ids, E), (ids[:0], E), (ids[:0], 1)))
    cases = (({}, *plans), ({"gather": False}, *plans))
    for form, plan, empty, none in cases:
        ref = bits(call(None, **form))
        assert torch.equal(bits(call(plan, **form)), ref), form
        for at in range(1, len(plan)):
            # a flat map given by slots, a slots' map given flat: the same entries, read in the launch's shape
            t = plan[at]
            other = t.reshape(-1) if t.dim() == 2 else t.reshape(2, -1)
            shaped = plan[:at] + (other,) + plan[at + 1 :]
            assert torch.equal(bits(call(shaped, **form)), ref), (form, at)
            if t.dim() == 2:
                # a slots' map with spare entries after the slots' (taken from a larger buffer): they are not read
                spare = torch.cat((t.reshape(-1), t.reshape(-1)[:1]))
                longer = plan[:at] + (spare,) + plan[at + 1 :]
                assert torch.equal(bits(call(longer, **form)), ref), (form, at)
        for at, t in enumerate(plan):
            flat = t.reshape(-1)
            strided = torch.stack((flat, flat), 1).reshape(-1)[::2]
            for bad in (t.long(), flat[:-1], strided):
                with pytest.raises(ValueError, match="the plan's"):
                    call(plan[:at] + (bad,) + plan[at + 1 :], **form)
        with pytest.raises(ValueError, match="the plan's counts"):
            call(none, **form)
        with pytest.raises(ValueError, match="plan"):
            call(plan[:-1], **form)
        if empty is not None:
            # an empty batch: its own empty plan gives the empty output, the empty plan of one expert is refused
            with pytest.raises(ValueError, match="the plan's counts"):
                call(none, rows=slice(0), **form)
            assert call(empty, rows=slice(0), **form).shape == (0, H)
    for mod in (api,):
        monkeypatch.setattr(
            mod,
            "check_plan",
            lambda *a, **kw: pytest.fail("the layer's plan is its own"),
        )
    assert torch.equal(bits(layer(pack, W)), ref)


def test_a_weights_object_without_experts_is_refused():
    """A hand-made weights object of no expert is refused where the weights enter a call (the group tables hold 1 to
    ``MAX_E`` experts), before a plan is asked of it: an empty batch with explicit records is refused too."""
    from flashinfer.fused_moe.batch_invariant import api
    from flashinfer.gemm.batch_invariant.generator import Knobs

    H, I, k = 256, 128, 4
    w = api.MoEWeights(
        torch.zeros(0, 2 * I, H, dtype=torch.bfloat16),
        torch.zeros(0, H, I, dtype=torch.bfloat16),
    )
    with pytest.raises(ValueError, match="0 experts"):
        api.check_weights(w)
    with pytest.raises(ValueError, match="0 experts"):
        api._check_weight_tensor("op", "w", w.w2, torch.bfloat16, "bf16", 8, 8, 8)
    x = torch.zeros(0, H, dtype=torch.bfloat16)
    ids = torch.zeros(0, k, dtype=torch.int32)
    wts = torch.zeros(0, k, dtype=torch.float32)
    record = Knobs((64, 64), (1, 1), False, True, "m", 1)
    with pytest.raises(ValueError, match="0 experts"):
        api.fused_moe(x, ids, wts, w, config1=record, config2=record)


@needs_device
def test_the_public_op_refuses_a_record_outside_the_space_on_an_empty_batch(
    monkeypatch,
):
    """The public op asks for both GEMMs' bodies on an empty batch too (the grouped entries' contract: an empty call
    still compiles its object), so a record outside the space is refused by its compile as it is with rows -- a grouped
    record with no such raster order by the entry itself, since the order is a launch argument the object does not
    name; an empty batch with records of the space returns the empty output without a launch."""
    import dataclasses

    from flashinfer.fused_moe.batch_invariant import api
    from flashinfer.gemm.batch_invariant.generator import Knobs

    T, k, H, I, E = 6, 4, 256, 128, 8
    x, logits, w1, w2 = _problem(T, k, H, I, E, seed=5)
    ids, wts = api.route(logits, k)
    w = api.MoEWeights.prepare(w1, w2)
    good = Knobs((64, 64), (1, 1), False, True, "m", 1)
    outside = (
        Knobs((128, 16), (2, 1), False, True, "m", 1, swap_ab=True),  # two CTAs
        Knobs((96, 128), (1, 1), False, True, "m", 1),  # a 96-row tile
    )
    unordered = dataclasses.replace(good, raster_along="k")  # no such raster order
    for rows in (slice(None), slice(0)):
        for record in outside:
            for c1, c2 in ((record, good), (good, record)):
                with pytest.raises(AssertionError):
                    api.fused_moe(
                        x[rows], ids[rows], wts[rows], w, config1=c1, config2=c2
                    )
        # the raster order is a launch argument: the object does not name it, the entry checks it
        for c1, c2 in ((unordered, good), (good, unordered)):
            with pytest.raises(ValueError, match="raster"):
                api.fused_moe(x[rows], ids[rows], wts[rows], w, config1=c1, config2=c2)
    counts = torch.zeros(E, dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError, match="raster"):
        api.grouped_gemm(x[:0], w.w1i, counts, unordered, "plain", Tk=0)
    monkeypatch.setattr(
        api, "launch_handle", lambda *a, **kw: pytest.fail("an empty batch launches")
    )
    for c1, c2 in ((good, good), (None, None)):
        out = api.fused_moe(x[:0], ids[:0], wts[:0], w, config1=c1, config2=c2)
        assert out.shape == (0, H)


@needs_device
def test_a_view_tensor_given_another_layout_through_data_is_seen():
    """A ``.data`` assignment that keeps a view tensor's address and shape and changes its strides (the experts taken at
    another stride of one buffer) moves neither the version nor the pointer: the kept weights' state reads the shape, the
    strides and the dtype too, so the view is read and checked again and the next call computes the new layout's
    experts, as a plain mapping's does; the same bytes rebound in another format are refused by the weight check."""
    T, k, H, I, E = 9, 4, 256, 128, 16
    x, logits, w1, w2 = _problem(T, k, H, I, E, seed=149)
    layer, W = _layer(k, E, I), _weights(w1, w2)
    pack = _logits_pack(x, logits)
    runner = layer.runners[0]
    view = W.get_view(runner.backend_key)
    name = next(
        n
        for n, t in view.items()
        if isinstance(t, torch.Tensor) and tuple(t.shape) == (E, H, I)
    )
    g = torch.Generator().manual_seed(151)
    backing = torch.randn(2 * E, H, I, generator=g).to(torch.bfloat16).cuda()
    backing[:E] = view[name]
    view[name] = backing[:E]  # the first E experts of the buffer
    ref = bits(layer(pack, W))
    t = view[name]
    kept = view._kept[2]
    before = (t._version, t.data_ptr(), tuple(t.shape))
    t.data = backing[::2]  # every other expert of it: the same address and shape
    assert (t._version, t.data_ptr(), tuple(t.shape)) == before
    plain = MoEWeightPack({})
    plain.prepare_for(
        runner.backend_key,
        {
            n: (v.contiguous().clone() if isinstance(v, torch.Tensor) else v)
            for n, v in view.items()
        },
    )
    want = bits(_layer(k, E, I)(pack, plain))
    got = bits(layer(pack, W))
    assert view._kept[2] is not kept  # read and checked again
    assert torch.equal(got, want) and not torch.equal(got, ref)
    # another format at the same address, shape and strides (the bytes read as fp16): the view is checked again, and
    # the class's weight check refuses it as it does for a plain mapping
    before = (t._version, t.data_ptr(), tuple(t.shape), t.stride())
    t.data = t.data.view(torch.float16)
    assert (t._version, t.data_ptr(), tuple(t.shape), t.stride()) == before
    with pytest.raises(TypeError, match="bf16"):
        layer(pack, W)
    t.data = t.data.view(
        torch.bfloat16
    )  # back in the state the kept weights were checked in
    assert torch.equal(bits(layer(pack, W)), want)


def test_the_pick_generation_moves_after_the_rank_memos_are_cleared():
    """``clear_rank_cache()`` clears the rankings and every memo built on one before the pick generation moves, whatever
    the order the modules registered in (the schedules register their memos later than the runner module registers the
    generation): a thread that reads the new generation reads no ranking from before the clear."""
    from flashinfer.fused_moe.batch_invariant import runner as R
    from flashinfer.gemm.batch_invariant import heuristic

    seen = []

    def late_memo_clear():
        seen.append(R.pick_generation())

    heuristic.on_rank_cache_clear(late_memo_clear)  # registered after the generation
    try:
        g = R.pick_generation()
        heuristic.clear_rank_cache()
        assert seen == [g] and R.pick_generation() == g + 1
        heuristic.rank.cache_clear()  # the ranking's own clear is the same clear
        assert seen == [g, g + 1] and R.pick_generation() == g + 2
    finally:
        heuristic._RANK_DEPENDENT_CACHES.remove(late_memo_clear)


def test_padded_rows_max_is_the_worst_routing_of_the_slots():
    """``api.padded_rows_max`` is the largest padded row count over every routing of the slots (dropped slots included),
    by enumeration at a small atom; ``padded_rows_bound``, which sizes the op's own buffers, is at most one atom above."""
    import itertools

    from flashinfer.fused_moe.batch_invariant import api

    align = 4
    for E in (1, 2, 3):
        for n in range(0, 14):
            worst = max(
                sum(-(-c // align) * align for c in counts)
                for counts in itertools.product(range(n + 1), repeat=E)
                if sum(counts) <= n
            )
            assert api.padded_rows_max(n, 1, E, align) == worst, (n, E)
            bound = api.padded_rows_bound(n, 1, E, align)
            assert worst <= bound <= worst + align, (n, E)
    assert (
        api.padded_rows_max(6, 4, 8) == 1024 and api.padded_rows_bound(6, 4, 8) == 1152
    )
