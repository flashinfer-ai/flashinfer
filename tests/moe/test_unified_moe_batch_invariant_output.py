"""GPU tests for caller-provided ``MoEActivationPack.output`` on batch-invariant MoE runners."""

from __future__ import annotations

import pytest
import torch

from flashinfer.fused_moe import (
    BackendOptions,
    BatchInvariantBf16Config,
    BatchInvariantFp4Config,
    BatchInvariantFp8BlockConfig,
    BatchInvariantFp8PerTensorConfig,
    ExecutionConfig,
    ExpertConfig,
    MoEActivationPack,
    MoEConfig,
    MoEFinalizeConfig,
    MoELayer,
    MoEWeightPack,
    QuantConfig,
    QuantFormat,
    RoutingConfig,
    RoutingInputMode,
    SwiGLU,
)
from flashinfer.fused_moe.batch_invariant.runner import BatchInvariantBf16Runner
from flashinfer.fused_moe.batch_invariant.runner_fp4 import BatchInvariantFp4Runner
from flashinfer.fused_moe.batch_invariant.runner_fp8 import (
    BatchInvariantFp8PerTensorRunner,
)
from flashinfer.fused_moe.batch_invariant.runner_fp8_block import (
    BatchInvariantFp8BlockRunner,
)
from flashinfer.utils import get_compute_capability


def _skip_unless_bi_sm10x():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    major, minor = get_compute_capability(torch.device("cuda"))
    arch = major * 10 + minor
    if not BatchInvariantBf16Config.supported(arch):
        pytest.skip(f"Batch-invariant MoE requires SM100/SM103/SM107, got sm{arch}")
    from flashinfer.cute_dsl.availability import (
        is_cute_dsl_arch_supported,
        is_cute_dsl_available,
    )

    if not (is_cute_dsl_available() and is_cute_dsl_arch_supported(major, minor)):
        pytest.skip(f"CuTe-DSL unavailable on sm{arch}")


def _routing(T: int, E: int, k: int, device: torch.device):
    if T == 0:
        return (
            torch.empty(0, k, dtype=torch.int32, device=device),
            torch.empty(0, k, dtype=torch.float32, device=device),
        )
    g = torch.Generator().manual_seed(17)
    scores = torch.randn(T, E, generator=g, dtype=torch.float32)
    vals, ids = torch.topk(scores, k, dim=-1)
    wts = torch.softmax(vals, dim=-1)
    return ids.to(device, torch.int32).contiguous(), wts.to(device).contiguous()


def _assert_inplace_output_and_empty_batch(
    layer: MoELayer,
    act: MoEActivationPack,
    pack: MoEWeightPack,
    act_empty: MoEActivationPack,
    H: int,
):
    ref = layer(act, pack)
    out = torch.full_like(ref, float("nan"))
    act_in = MoEActivationPack(
        act.hidden_states_q,
        act.hidden_states_scale,
        act.topk_ids,
        act.topk_weights,
        per_token_scale=act.per_token_scale,
        routing_input_mode=act.routing_input_mode,
        output=out,
    )
    got = layer(act_in, pack)
    assert got is out
    assert torch.equal(got.view(torch.uint16), ref.view(torch.uint16))

    # T == 0 returns caller's empty output buffer verbatim.
    out0 = torch.empty(0, H, dtype=torch.bfloat16, device=ref.device)
    act0 = MoEActivationPack(
        act_empty.hidden_states_q,
        act_empty.hidden_states_scale,
        act_empty.topk_ids,
        act_empty.topk_weights,
        per_token_scale=act_empty.per_token_scale,
        routing_input_mode=act_empty.routing_input_mode,
        output=out0,
    )
    got0 = layer(act0, pack)
    assert got0 is out0 and got0.shape == (0, H)

    # Misaligned non-empty output is rejected.
    T = ref.shape[0]
    big = torch.empty(T * H + 8, dtype=torch.bfloat16, device=ref.device)
    misaligned = big[1 : 1 + T * H].reshape(T, H)
    assert misaligned.data_ptr() % 16 != 0
    act_bad = MoEActivationPack(
        act.hidden_states_q,
        act.hidden_states_scale,
        act.topk_ids,
        act.topk_weights,
        per_token_scale=act.per_token_scale,
        routing_input_mode=act.routing_input_mode,
        output=misaligned,
    )
    with pytest.raises(ValueError, match="16-byte aligned"):
        layer(act_bad, pack)

    # Output overlapping hidden_states_q is rejected without mutating activations.
    if act.hidden_states_q.dtype == torch.bfloat16:
        x_snap = act.hidden_states_q.clone()
        act_overlap = MoEActivationPack(
            act.hidden_states_q,
            act.hidden_states_scale,
            act.topk_ids,
            act.topk_weights,
            per_token_scale=act.per_token_scale,
            routing_input_mode=act.routing_input_mode,
            output=act.hidden_states_q,
        )
        with pytest.raises(ValueError, match="must not overlap"):
            layer(act_overlap, pack)
        assert torch.equal(
            act.hidden_states_q.view(torch.uint16), x_snap.view(torch.uint16)
        )


def test_bi_bf16_act_output_and_unbounded_ceiling():
    _skip_unless_bi_sm10x()
    device = torch.device("cuda")
    T, H, I, E, k = 12, 256, 128, 8, 2
    g = torch.Generator().manual_seed(1)
    w1 = (torch.randn(E, 2 * I, H, generator=g) * 0.05).to(device, torch.bfloat16)
    w2 = (torch.randn(E, H, I, generator=g) * 0.05).to(device, torch.bfloat16)
    view = BatchInvariantBf16Config.prepare_weights(w1, w2, activation=SwiGLU())
    pack = MoEWeightPack({})
    pack.prepare_for(BatchInvariantBf16Runner.backend_key, view)

    cfg = MoEConfig(
        routing=RoutingConfig(num_experts=E, top_k=k),
        quant=QuantConfig(weight=QuantFormat.BF16, activation=QuantFormat.BF16),
        experts=ExpertConfig(intermediate_size=I),
        activation=SwiGLU(),
        backend=BackendOptions((BatchInvariantBf16Config(),)),
        execution=ExecutionConfig(tune_max_num_tokens=None),
        finalize=MoEFinalizeConfig(do_finalize=True),
    )
    layer = MoELayer(cfg, device=device)
    x = torch.randn(T, H, generator=g).to(device, torch.bfloat16)
    ids, wts = _routing(T, E, k, device)
    ids0, wts0 = _routing(0, E, k, device)
    act = MoEActivationPack(
        x, None, ids, wts, routing_input_mode=RoutingInputMode.UnpackedPrecomputed
    )
    act0 = MoEActivationPack(
        torch.empty(0, H, dtype=torch.bfloat16, device=device),
        None,
        ids0,
        wts0,
        routing_input_mode=RoutingInputMode.UnpackedPrecomputed,
    )
    _assert_inplace_output_and_empty_batch(layer, act, pack, act0, H)

    # Also verify act.output under autotune(True) and multi-backend selection,
    # and confirm aliased act.output is rejected before any profiling run can
    # overwrite x.
    import flashinfer

    ref = layer(act, pack)
    multi_cfg = MoEConfig(
        routing=RoutingConfig(num_experts=E, top_k=k),
        quant=QuantConfig(weight=QuantFormat.BF16, activation=QuantFormat.BF16),
        experts=ExpertConfig(intermediate_size=I),
        activation=SwiGLU(),
        backend=BackendOptions(
            (BatchInvariantBf16Config(), BatchInvariantBf16Config())
        ),
        execution=ExecutionConfig(tune_max_num_tokens=None),
        finalize=MoEFinalizeConfig(do_finalize=True),
    )
    multi_layer = MoELayer(multi_cfg, device=device)
    assert len(multi_layer.runners) == 2

    x_snap = x.clone()
    with pytest.raises(ValueError, match="must not overlap"):
        multi_layer(
            MoEActivationPack(
                x,
                None,
                ids,
                wts,
                routing_input_mode=RoutingInputMode.UnpackedPrecomputed,
                output=x,
            ),
            pack,
        )
    assert torch.equal(x.view(torch.uint16), x_snap.view(torch.uint16))

    out_multi = torch.full_like(ref, float("nan"))
    got_multi = multi_layer(
        MoEActivationPack(
            x,
            None,
            ids,
            wts,
            routing_input_mode=RoutingInputMode.UnpackedPrecomputed,
            output=out_multi,
        ),
        pack,
    )
    assert got_multi is out_multi
    assert torch.equal(got_multi.view(torch.uint16), ref.view(torch.uint16))

    out_tuned = torch.full_like(ref, float("nan"))
    with flashinfer.autotune(True):
        got_tuned = multi_layer(
            MoEActivationPack(
                x,
                None,
                ids,
                wts,
                routing_input_mode=RoutingInputMode.UnpackedPrecomputed,
                output=out_tuned,
            ),
            pack,
        )
    assert got_tuned is out_tuned
    assert torch.equal(got_tuned.view(torch.uint16), ref.view(torch.uint16))


def test_bi_fp8_per_tensor_act_output():
    _skip_unless_bi_sm10x()
    device = torch.device("cuda")
    T, H, I, E, k = 12, 256, 128, 8, 2
    g = torch.Generator().manual_seed(2)
    w1 = (torch.randn(E, 2 * I, H, generator=g) * 0.05).to(device, torch.bfloat16)
    w2 = (torch.randn(E, H, I, generator=g) * 0.05).to(device, torch.bfloat16)
    view = BatchInvariantFp8PerTensorConfig.prepare_weights(
        w1,
        w2,
        hidden_states_scale_global=2.0,
        intermediate_scale_global=1.5,
        activation=SwiGLU(),
    )
    pack = MoEWeightPack({})
    pack.prepare_for(BatchInvariantFp8PerTensorRunner.backend_key, view)

    cfg = MoEConfig(
        routing=RoutingConfig(num_experts=E, top_k=k),
        quant=QuantConfig(
            weight=QuantFormat.FP8PerTensor, activation=QuantFormat.FP8PerTensor
        ),
        experts=ExpertConfig(intermediate_size=I),
        activation=SwiGLU(),
        backend=BackendOptions((BatchInvariantFp8PerTensorConfig(),)),
        execution=ExecutionConfig(tune_max_num_tokens=None),
        finalize=MoEFinalizeConfig(do_finalize=True),
    )
    layer = MoELayer(cfg, device=device)
    x = torch.randn(T, H, generator=g).to(device, torch.bfloat16)
    xq, _ = BatchInvariantFp8PerTensorConfig.prepare_activations(
        x, hidden_states_scale_global=view["m_x"]
    )
    ids, wts = _routing(T, E, k, device)
    ids0, wts0 = _routing(0, E, k, device)
    act = MoEActivationPack(
        xq, None, ids, wts, routing_input_mode=RoutingInputMode.UnpackedPrecomputed
    )
    act0 = MoEActivationPack(
        torch.empty(0, H, dtype=torch.float8_e4m3fn, device=device),
        None,
        ids0,
        wts0,
        routing_input_mode=RoutingInputMode.UnpackedPrecomputed,
    )
    _assert_inplace_output_and_empty_batch(layer, act, pack, act0, H)


@pytest.mark.parametrize(
    "quant_fmt",
    [QuantFormat.DeepSeekFp8, QuantFormat.MXFP8],
    ids=["deepseek_fp8", "mxfp8"],
)
def test_bi_fp8_block_act_output(quant_fmt):
    _skip_unless_bi_sm10x()
    device = torch.device("cuda")
    T, H, I, E, k = 12, 256, 128, 8, 2
    g = torch.Generator().manual_seed(3)
    quant = QuantConfig(weight=quant_fmt, activation=quant_fmt)
    w1 = (torch.randn(E, 2 * I, H, generator=g) * 0.05).to(device, torch.bfloat16)
    w2 = (torch.randn(E, H, I, generator=g) * 0.05).to(device, torch.bfloat16)
    view = BatchInvariantFp8BlockConfig.prepare_weights(
        w1, w2, quant=quant, activation=SwiGLU()
    )
    pack = MoEWeightPack({})
    pack.prepare_for(BatchInvariantFp8BlockRunner.backend_key, view)

    cfg = MoEConfig(
        routing=RoutingConfig(num_experts=E, top_k=k),
        quant=quant,
        experts=ExpertConfig(intermediate_size=I),
        activation=SwiGLU(),
        backend=BackendOptions((BatchInvariantFp8BlockConfig(),)),
        execution=ExecutionConfig(tune_max_num_tokens=None),
        finalize=MoEFinalizeConfig(do_finalize=True),
    )
    layer = MoELayer(cfg, device=device)
    x = torch.randn(T, H, generator=g).to(device, torch.bfloat16)
    xq, xsf = BatchInvariantFp8BlockConfig.prepare_activations(x, quant=quant)
    xq0, xsf0 = BatchInvariantFp8BlockConfig.prepare_activations(
        torch.empty(0, H, dtype=torch.bfloat16, device=device), quant=quant
    )
    ids, wts = _routing(T, E, k, device)
    ids0, wts0 = _routing(0, E, k, device)
    act = MoEActivationPack(
        xq, xsf, ids, wts, routing_input_mode=RoutingInputMode.UnpackedPrecomputed
    )
    act0 = MoEActivationPack(
        xq0, xsf0, ids0, wts0, routing_input_mode=RoutingInputMode.UnpackedPrecomputed
    )
    _assert_inplace_output_and_empty_batch(layer, act, pack, act0, H)


@pytest.mark.parametrize(
    "w_fmt,a_fmt",
    [
        (QuantFormat.NVFP4, QuantFormat.NVFP4),
        (QuantFormat.MXFP4, QuantFormat.MXFP4),
        (QuantFormat.MXFP4, QuantFormat.MXFP8),
    ],
    ids=["nvfp4", "mxfp4", "mxfp4_mxfp8"],
)
def test_bi_fp4_act_output(w_fmt, a_fmt):
    _skip_unless_bi_sm10x()
    device = torch.device("cuda")
    T, H, I, E, k = 12, 256, 128, 8, 2
    g = torch.Generator().manual_seed(4)
    quant = QuantConfig(weight=w_fmt, activation=a_fmt)
    w1 = (torch.randn(E, 2 * I, H, generator=g) * 0.05).to(device, torch.bfloat16)
    w2 = (torch.randn(E, H, I, generator=g) * 0.05).to(device, torch.bfloat16)
    view = BatchInvariantFp4Config.prepare_weights(
        w1, w2, quant=quant, activation=SwiGLU()
    )
    pack = MoEWeightPack({})
    pack.prepare_for(BatchInvariantFp4Runner.backend_key, view)

    cfg = MoEConfig(
        routing=RoutingConfig(num_experts=E, top_k=k),
        quant=quant,
        experts=ExpertConfig(intermediate_size=I),
        activation=SwiGLU(),
        backend=BackendOptions((BatchInvariantFp4Config(),)),
        execution=ExecutionConfig(tune_max_num_tokens=None),
        finalize=MoEFinalizeConfig(do_finalize=True),
    )
    layer = MoELayer(cfg, device=device)
    x = torch.randn(T, H, generator=g).to(device, torch.bfloat16)
    xq, xsf = BatchInvariantFp4Config.prepare_activations(x, quant=quant)
    xq0, xsf0 = BatchInvariantFp4Config.prepare_activations(
        torch.empty(0, H, dtype=torch.bfloat16, device=device), quant=quant
    )
    ids, wts = _routing(T, E, k, device)
    ids0, wts0 = _routing(0, E, k, device)
    act = MoEActivationPack(
        xq, xsf, ids, wts, routing_input_mode=RoutingInputMode.UnpackedPrecomputed
    )
    act0 = MoEActivationPack(
        xq0, xsf0, ids0, wts0, routing_input_mode=RoutingInputMode.UnpackedPrecomputed
    )
    _assert_inplace_output_and_empty_batch(layer, act, pack, act0, H)
