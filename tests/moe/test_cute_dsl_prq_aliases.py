"""The deprecated NRV spellings of the PRQ CuTe-DSL MoE API stay accepted.

PRQ1/PRQ2 were called NRV1/NRV2. Old quant modes, weight dtype strings and
keywords map to the PRQ names with a DeprecationWarning, and give the same
output bits on SM100/SM103.
"""

import inspect

import pytest
import torch

from flashinfer.tllm_enums import DEFAULT_SWIGLU_LIMIT, ActivationType

from tests.moe.test_cute_dsl_prq2_moe import (
    _inputs,
    _public_args,
    _require_sm100_family,
    _run,
    _run_w2a16,
)
from tests.moe.test_helpers.cute_dsl_moe_swap_ab_reference import (
    assert_cute_dsl_moe_bits,
)

STRING_ALIASES = [
    ("nrv2_w2a4", "prq2_w2a4"),
    ("nrv1_w1a4", "prq1_w1a4"),
    ("nrv2_w2a16", "prq2_w2a16"),
    ("nrv1_w1a16", "prq1_w1a16"),
    ("nrv2", "prq2"),
    ("nrv1", "prq1_lcg64"),
    ("nrv1_dual32", "prq1_dual32"),
]


def _keyword_aliases():
    from flashinfer.fused_moe.cute_dsl.blackwell.moe_swap_ab import (
        launch_finalize_gemm,
        launch_gather_gemm,
    )
    from flashinfer.fused_moe.cute_dsl.blackwell.moe_w4a16 import launch_w4a16_moe
    from flashinfer.fused_moe.cute_dsl.fused_moe import (
        CuteDslMoEWrapper,
        _moe_core_impl,
        cute_dsl_fused_moe,
    )
    from flashinfer.fused_moe.cute_dsl.tuner import (
        CuteDslFusedMoERunner,
        CuteDslFusedMoEW4A16Runner,
    )

    return [
        (cute_dsl_fused_moe, "nrv1_codebook", "prq1_codebook"),
        (CuteDslMoEWrapper.__init__, "nrv1_codebook", "prq1_codebook"),
        (CuteDslFusedMoERunner.__init__, "nrv1_codebook", "prq1_codebook"),
        (CuteDslFusedMoEW4A16Runner.__init__, "nrv2_weights", "prq2_weights"),
        (CuteDslFusedMoEW4A16Runner.__init__, "nrv1_weights", "prq1_weights"),
        (CuteDslFusedMoEW4A16Runner.__init__, "nrv1_codebook", "prq1_codebook"),
        (launch_w4a16_moe, "nrv2_weights", "prq2_weights"),
        (launch_w4a16_moe, "nrv1_weights", "prq1_weights"),
        (launch_w4a16_moe, "nrv1_codebook", "prq1_codebook"),
        (_moe_core_impl, "nrv2_operand_a", "prq2_operand_a"),
        (launch_gather_gemm, "nrv2_operand_a", "prq2_operand_a"),
        (launch_finalize_gemm, "nrv2_operand_a", "prq2_operand_a"),
    ]


@pytest.mark.parametrize("old,new", STRING_ALIASES)
def test_deprecated_nrv_string_maps_to_prq(old, new):
    from flashinfer.fused_moe.cute_dsl.moe_utils import canonicalize_prq_name

    with pytest.warns(DeprecationWarning, match=old):
        assert canonicalize_prq_name(old, "quant_mode") == new
    assert canonicalize_prq_name(new, "quant_mode") == new


@pytest.mark.parametrize("old,new", STRING_ALIASES[:4])
def test_deprecated_nrv_quant_mode_is_canonicalized(old, new):
    from flashinfer.fused_moe.cute_dsl.fused_moe import _canonicalize_quant_mode

    with pytest.warns(DeprecationWarning, match=old):
        assert _canonicalize_quant_mode(old.upper()) == new


def test_every_deprecated_keyword_is_accepted():
    pytest.importorskip("cutlass")
    for function, old, new in _keyword_aliases():
        parameters = inspect.signature(function).parameters
        assert old in parameters and new in parameters, (function, old)
        assert parameters[old].default is None, (function, old)


def test_every_deprecated_attribute_reads_the_prq_value():
    from flashinfer.fused_moe.cute_dsl.fused_moe import CuteDslMoEWrapper
    from flashinfer.fused_moe.cute_dsl.tuner import (
        CuteDslFusedMoERunner,
        CuteDslFusedMoEW4A16Runner,
    )

    for cls, names in (
        (CuteDslMoEWrapper, ("prq1_codebook",)),
        (CuteDslFusedMoERunner, ("prq1_codebook",)),
        (CuteDslFusedMoEW4A16Runner, ("prq2_weights", "prq1_weights", "prq1_codebook")),
    ):
        obj = object.__new__(cls)
        for i, new in enumerate(names):
            setattr(obj, new, f"value{i}")
            with pytest.warns(DeprecationWarning, match=new.replace("prq", "nrv")):
                assert getattr(obj, new.replace("prq", "nrv")) == f"value{i}"


def test_deprecated_keyword_helper():
    from flashinfer.fused_moe.cute_dsl.moe_utils import take_deprecated_kwarg

    assert (
        take_deprecated_kwarg("nrv1_codebook", None, "prq1_codebook", "lcg64", "dual32")
        == "lcg64"
    )
    with pytest.warns(DeprecationWarning, match="nrv1_codebook"):
        assert (
            take_deprecated_kwarg(
                "nrv1_codebook", "lcg64", "prq1_codebook", "dual32", "dual32"
            )
            == "lcg64"
        )
    with pytest.warns(DeprecationWarning), pytest.raises(TypeError, match="not both"):
        take_deprecated_kwarg(
            "nrv1_codebook", "lcg64", "prq1_codebook", "dual32", "lcg64"
        )


@pytest.mark.parametrize("old_mode", ["nrv2_w2a4", "nrv1_w1a4"])
def test_deprecated_a4_quant_modes_match_prq(old_mode):
    """Old A4 mode names (and nrv1_codebook) run the same kernels as the PRQ names."""
    _require_sm100_family()
    from flashinfer.fused_moe.cute_dsl.fused_moe import cute_dsl_fused_moe
    from tests.moe.test_helpers.prq2_reference import make_prq1_weights

    experts, hidden, inter, top_k = 16, 1024, 1536, 9
    inputs = _inputs(65, experts, hidden, inter, top_k, seed=3)
    args = _public_args(inputs, "prq2_w2a4")
    extra_old, extra_new = {}, {}
    if old_mode == "nrv1_w1a4":
        gen = torch.Generator().manual_seed(3)
        w1, s1 = make_prq1_weights(experts, inter, hidden, generator=gen, device="cuda")
        w2, s2 = make_prq1_weights(experts, hidden, inter, generator=gen, device="cuda")
        args.update(w1_weight=w1, w1_weight_sf=s1, w2_weight=w2, w2_weight_sf=s2)
        extra_old, extra_new = {"nrv1_codebook": "lcg64"}, {"prq1_codebook": "lcg64"}
    common = dict(
        num_experts=experts,
        top_k=top_k,
        use_fused_finalize=False,
        activation_type=ActivationType.Relu2.value,
        swap_ab=True,
    )
    new = cute_dsl_fused_moe(
        **args, **common, quant_mode=old_mode.replace("nrv", "prq"), **extra_new
    ).clone()
    with pytest.warns(DeprecationWarning):
        old = cute_dsl_fused_moe(**args, **common, quant_mode=old_mode, **extra_old)
    assert_cute_dsl_moe_bits(old.clone(), new)


def test_deprecated_weight_dtype_and_operand_a_match_prq(monkeypatch):
    _require_sm100_family()
    from flashinfer.fused_moe.cute_dsl import fused_moe

    inputs = _inputs(129, 16, 1024, 1536, 9, seed=11)
    new = _run(inputs, "prq2", 128, 128, prq2_operand_a="shared")
    core = fused_moe._moe_core_impl

    def core_with_old_names(**kwargs):
        kwargs["weight_dtype"] = "nrv2"
        kwargs["nrv2_operand_a"] = kwargs.pop("prq2_operand_a")
        return core(**kwargs)

    monkeypatch.setattr(fused_moe, "_moe_core_impl", core_with_old_names)
    with pytest.warns(DeprecationWarning, match="nrv2"):
        old = _run(inputs, "prq2", 128, 128, prq2_operand_a="shared")
    assert_cute_dsl_moe_bits(old, new)


def test_deprecated_launch_w4a16_keywords_match_prq(monkeypatch):
    _require_sm100_family()
    from flashinfer.fused_moe.cute_dsl.blackwell import moe_w4a16

    gemm = ((128, 8, 256), (1, 1), True)
    args = (32, 16, 1024, 1536, 9, ActivationType.Relu2, DEFAULT_SWIGLU_LIMIT, True)
    new = _run_w2a16(*args, (gemm, gemm), 7)
    launch = moe_w4a16.launch_w4a16_moe

    def launch_with_old_keyword(**kwargs):
        kwargs["nrv2_weights"] = kwargs.pop("prq2_weights")
        return launch(**kwargs)

    monkeypatch.setattr(moe_w4a16, "launch_w4a16_moe", launch_with_old_keyword)
    with pytest.warns(DeprecationWarning, match="nrv2_weights"):
        old = _run_w2a16(*args, (gemm, gemm), 7)
    assert torch.equal(old.view(torch.int16), new.view(torch.int16))
