# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""The W4A16 MoE classes' device-free surfaces (:mod:`flashinfer.fused_moe.batch_invariant.spec_w4a16`): the reference
weight decode against a float64 model for every e2m1 code and UE8M0 scale byte, the scale layout the kernel reads, and the
receipt ``fingerprint("fused_moe_w4a16", ...)`` (the bf16 classes' dimensions, no architecture dimension).
"""

import sys
from types import ModuleType

import pytest
import torch

import flashinfer.batch_invariant as bi
from flashinfer.fused_moe import BatchInvariantW4A16Config, SiTU, SwiGLU

pytestmark = pytest.mark.cpu_only


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int16)


def test_reference_decode_is_exact_for_every_code_and_scale():
    """``deq(c, s) = bf16(e2m1(c)) * 2^(s - 127)`` is the float64 value rounded once to bf16, for all 16 codes x the 255
    non-NaN scale bytes: exact for ``s <= 252`` (``s = 0`` the bf16 subnormal ``2^-127``; the code 0x8 is -0), and at 253 /
    254 the codes whose product reaches ``2^128`` give +-inf, as one ``mul.rn`` does."""
    from flashinfer.fused_moe.batch_invariant.reference_w4a16 import decode_mxfp4

    e2m1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float64)
    codes = torch.arange(256, dtype=torch.uint8)  # every byte: both nibbles
    w4 = codes.repeat(255, 1).view(255, 2, 128).contiguous()  # [255, 2, 128] -> K = 256
    s = torch.arange(0, 255, dtype=torch.uint8)  # 0x00 .. 0xFE
    sf = s.view(255, 1, 1).expand(255, 2, 8).contiguous()
    got = decode_mxfp4(w4, sf)
    nib = torch.stack([w4 & 0xF, w4 >> 4], dim=-1).reshape(255, 2, 256).long()
    sign = torch.where(nib & 8 != 0, -1.0, 1.0).to(torch.float64)
    v = sign * e2m1[nib & 7] * torch.exp2(s.double().view(255, 1, 1) - 127)
    ref = v.to(torch.bfloat16)
    exact = s <= 252
    assert torch.equal(ref[exact].double(), v[exact])  # representable: no rounding
    assert torch.equal(_bits(got), _bits(ref))
    big = ~exact
    assert ref[big].isinf().sum() > 0 and not ref.isnan().any()
    # the signed zeros survive the decode (code 0x8 at every scale)
    assert (_bits(got[nib == 8]) == -32768).all()


@pytest.mark.parametrize("intermediate", [128, 512])
def test_quantized_checkpoint_preserves_cpu_scale_bytes(intermediate):
    """Scale words preserve row order even when a single tile starts at an odd byte offset."""
    from flashinfer.fused_moe.batch_invariant.reference_w4a16 import scales_row_major

    i = intermediate
    w1 = torch.zeros(1, 2 * i, 64, dtype=torch.uint8)
    s1 = torch.zeros(1, 2 * i, 4, dtype=torch.uint8)
    w2 = torch.zeros(1, 128, i // 2, dtype=torch.uint8)
    s2 = torch.arange(128 * (i // 32) + 1).byte()[1:].view(1, 128, i // 32)
    view = BatchInvariantW4A16Config.prepare_quantized_weights(w1, s1, w2, s2)
    st = view["s2t"]
    assert st.device.type == "cpu" and st.dtype == torch.int32
    assert st.shape == (1, i // 128, 128)
    assert st.storage_offset() == 0 and st.data_ptr() % 16 == 0
    assert st.untyped_storage().data_ptr() != s2.untyped_storage().data_ptr()
    assert torch.equal(scales_row_major(st), s2)
    words = st.view(torch.uint8).view(1, i // 128, 128, 4)
    assert torch.equal(words[0, -1, 7], s2[0, 7, -4:])


@pytest.mark.parametrize("bad", ["w2", "s1", "out"])
def test_negative_views_are_rejected_before_inplace_writes(bad):
    w1 = torch.arange(256, dtype=torch.uint8).view(1, 256, 1).expand(1, 256, 64).clone()
    w2 = torch.zeros(1, 128, 64, dtype=torch.uint8)
    s1 = torch.full((1, 256, 4), 127, dtype=torch.uint8)
    s2 = torch.full((1, 128, 4), 127, dtype=torch.uint8)
    out = dict(
        s1t=torch.zeros(1, 1, 256, dtype=torch.int32),
        s2t=torch.zeros(1, 1, 128, dtype=torch.int32),
    )
    original = w1.clone()
    if bad == "w2":
        w2 = torch._neg_view(w2)
    elif bad == "s1":
        s1 = torch._neg_view(s1)
    else:
        out["s2t"] = torch._neg_view(out["s2t"])
    with pytest.raises(ValueError, match="negative views"):
        BatchInvariantW4A16Config.prepare_quantized_weights(
            w1, s1, w2, s2, inplace=True, out=out
        )
    assert torch.equal(w1, original)
    assert all(t.count_nonzero() == 0 for t in out.values())


@pytest.mark.parametrize("h,i", [(0, 128), (128, 0)])
def test_checkpoint_requires_nonempty_widths(h, i):
    with pytest.raises(ValueError, match="positive multiples of 128"):
        BatchInvariantW4A16Config.prepare_quantized_weights(
            torch.empty(1, 2 * i, h // 2, dtype=torch.uint8),
            torch.empty(1, 2 * i, h // 32, dtype=torch.uint8),
            torch.empty(1, h, i // 2, dtype=torch.uint8),
            torch.empty(1, h, i // 32, dtype=torch.uint8),
        )


def test_receipt_names_the_bf16_class_and_the_decode():
    """``fingerprint("fused_moe_w4a16", ...)``: the bf16 classes' dimensions under their bounds plus the 128-element decode
    stage of H and I; distinct from the bf16 class's receipt (another input: the stored MXFP4 weights), no architecture
    dimension."""
    from flashinfer.fused_moe.batch_invariant import spec as S
    from flashinfer.fused_moe.batch_invariant.spec_w4a16 import spec_fingerprint_w4a16

    assert bi.class_name("fused_moe_w4a16") == "moe.w4a16"
    kimi = dict(H=3584, I=3072, top_k=16, num_experts=112)
    situ = bi.fingerprint(
        "fused_moe_w4a16", **kimi, act=SiTU(gate_scale=4.0, linear_scale=25.0)
    )
    assert situ == spec_fingerprint_w4a16(
        3584, 3072, 16, 112, S.SOFTMAX_RENORM, "situ", (4.0, 25.0, None), True
    )
    dflt = bi.fingerprint("fused_moe_w4a16", **kimi)
    assert dflt == bi.fingerprint("fused_moe_w4a16", **kimi, act=SwiGLU())
    assert len({situ, dflt, bi.fingerprint("fused_moe", **kimi)}) == 3
    assert bi.fingerprint("fused_moe_w4a16", **kimi, act="relu2") not in (situ, dflt)
    for bad in (dict(kimi, H=3600), dict(kimi, I=3000)):
        with pytest.raises(ValueError, match="multiple of 128"):
            bi.fingerprint("fused_moe_w4a16", **bad)
    with pytest.raises(ValueError):
        bi.fingerprint("fused_moe_w4a16", **dict(kimi, top_k=17))
    with pytest.raises(TypeError):
        bi.fingerprint("fused_moe_w4a16", **kimi, arch="sm_100")


@pytest.fixture(params=["missing", "no_w4a16", "no_weight_view"])
def unavailable_frontend(monkeypatch, request):
    from flashinfer.batch_invariant.support import LazyNames
    from flashinfer.fused_moe.batch_invariant import runner_w4a16

    # Repeat first use even if a previous test already loaded the real frontend.
    frontend = request.param
    monkeypatch.setattr(runner_w4a16, "_cudnn", LazyNames(runner_w4a16._load_cudnn))
    cudnn = ops = api = None
    if frontend != "missing":
        # Earlier frontends expose both operators without the W4A16 recipe.
        cudnn = ModuleType("cudnn")
        ops = ModuleType("cudnn.ops")
        ops.moe_forward = ops.moe_prepare_weights = lambda *args, **kwargs: pytest.fail(
            "incompatible cuDNN"
        )
        cudnn.ops = ops
    if frontend == "no_weight_view":
        api = ModuleType("cudnn.moe.batch_invariant.api_w4a16")
        api.MoEWeightsW4A16 = object
    monkeypatch.setitem(sys.modules, "cudnn", cudnn)
    monkeypatch.setitem(sys.modules, "cudnn.ops", ops)
    monkeypatch.setitem(sys.modules, "cudnn.moe.batch_invariant.api_w4a16", api)


def test_w4a16_requires_cudnn_moe_at_preparation(unavailable_frontend):
    """A missing or incompatible cuDNN Frontend must not select a fallback."""
    # Configuration and numerical receipts remain available without the runtime.
    assert BatchInvariantW4A16Config.supported(100)
    assert bi.fingerprint("fused_moe_w4a16", H=128, I=128, top_k=1, num_experts=1)
    # Host checkpoint layout operations do not require a cuDNN runtime.
    view = BatchInvariantW4A16Config.prepare_quantized_weights(
        torch.zeros(1, 256, 64, dtype=torch.uint8),
        torch.zeros(1, 256, 4, dtype=torch.uint8),
        torch.zeros(1, 128, 64, dtype=torch.uint8),
        torch.zeros(1, 128, 4, dtype=torch.uint8),
    )
    assert view["s1t"].shape == (1, 1, 256)
    with pytest.raises(ImportError, match=r"cuDNN Frontend >= 1\.36\.0"):
        BatchInvariantW4A16Config.prepare_weights(
            torch.zeros(1, 256, 128, dtype=torch.bfloat16),
            torch.zeros(1, 128, 128, dtype=torch.bfloat16),
        )


def test_layer_filters_unavailable_w4a16_before_packing(
    monkeypatch, unavailable_frontend
):
    """A restored checkpoint can reach MoELayer without calling prepare_weights."""
    from flashinfer import utils
    from flashinfer.fused_moe import (
        BackendOptions,
        ExecutionConfig,
        ExpertConfig,
        MoEConfig,
        MoELayer,
        QuantConfig,
        RoutingConfig,
        TrtllmFp4Config,
        layer,
    )
    from flashinfer.fused_moe.api import QuantFormat
    from flashinfer.fused_moe.batch_invariant import runner
    from flashinfer.fused_moe.runners import TrtllmFp4RoutedRunner

    monkeypatch.setattr(layer, "get_compute_capability", lambda dev: (10, 0))
    monkeypatch.setattr(utils, "get_compute_capability", lambda dev: (10, 0))
    monkeypatch.setattr(runner, "check_device", lambda *args: None)
    monkeypatch.setattr(TrtllmFp4RoutedRunner, "_build", lambda self: None)

    def build(*candidates):
        cfg = MoEConfig(
            routing=RoutingConfig(num_experts=8, top_k=2),
            experts=ExpertConfig(intermediate_size=128),
            quant=QuantConfig(weight=QuantFormat.MXFP4),
            backend=BackendOptions(candidates),
            execution=ExecutionConfig(enable_pdl=False, tune_max_num_tokens=128),
        )
        return MoELayer(cfg, device=torch.device("cuda:0"))

    with pytest.raises(layer.NoEligibleBackend, match="mxfp4_bf16"):
        build(BatchInvariantW4A16Config())
    mixed = build(BatchInvariantW4A16Config(), TrtllmFp4Config())
    assert [type(r) for r in mixed.runners] == [TrtllmFp4RoutedRunner]
    assert mixed._tuning_runner_ids == [1]
