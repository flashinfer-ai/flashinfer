import pytest
import torch

from flashinfer.fused_moe.shared.validation import validate_bf16_gemm1_activation_params
from flashinfer.tllm_enums import ActivationType
from flashinfer.trace.templates.moe import _moe_bf16_run_experts


@pytest.mark.cpu_only
def test_bf16_situ_rejects_missing_linear_scale():
    from types import SimpleNamespace
    from flashinfer.fused_moe import SiTU, TrtllmBf16RoutedRunner

    runner = object.__new__(TrtllmBf16RoutedRunner)
    runner.config = SimpleNamespace(activation=SiTU(linear_scale=None))
    with pytest.raises(NotImplementedError, match="linear_scale=None"):
        runner._check_activation_parameters()


@pytest.mark.cpu_only
@pytest.mark.parametrize("key", ["gemm1_alpha", "gemm1_beta", "gemm1_clamp_limit"])
def test_bf16_situ_parameter_validation(key):
    kwargs = dict(gemm1_alpha=None, gemm1_beta=None, gemm1_clamp_limit=None)
    kwargs[key] = torch.ones(2)
    validate_bf16_gemm1_activation_params(
        ActivationType.Situ, **kwargs, local_num_experts=2, device=torch.device("cpu")
    )
    kwargs[key] = torch.ones(2, dtype=torch.float16)
    with pytest.raises((ValueError, TypeError), match="float32"):
        validate_bf16_gemm1_activation_params(
            ActivationType.Situ,
            **kwargs,
            local_num_experts=2,
            device=torch.device("cpu"),
        )


@pytest.mark.cpu_only
@pytest.mark.parametrize("parameters", [False, True])
def test_bf16_situ_trace_reference(parameters):
    x = torch.tensor([[-3.0, 2.0], [1.0, -4.0]], dtype=torch.bfloat16)
    w1 = torch.eye(2).repeat(1, 2, 1)
    w2 = torch.eye(2).unsqueeze(0)
    a, b, limit = (2.0, 5.0, 3.0) if parameters else (1.0, 1.0, None)
    kwargs = (
        {}
        if not parameters
        else dict(
            gemm1_alpha=torch.tensor([a]),
            gemm1_beta=torch.tensor([b]),
            gemm1_clamp_limit=torch.tensor([limit]),
        )
    )
    actual = _moe_bf16_run_experts(
        x,
        w1,
        w2,
        torch.ones(2, 1),
        torch.zeros(2, 1, dtype=torch.int32),
        0,
        1,
        activation_type=10,
        **kwargs,
    )
    up, gate = x.float(), x.float()
    if limit is not None:
        up, gate = up.clamp(-limit, limit), gate.clamp(max=limit)
    expected = (
        (a * torch.tanh(gate / a) * torch.sigmoid(gate)) * (b * torch.tanh(up / b))
    ).to(torch.bfloat16)
    torch.testing.assert_close(actual, expected)
