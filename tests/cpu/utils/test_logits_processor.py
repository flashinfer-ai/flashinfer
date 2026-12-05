"""Fusion must preserve processor defaults and runtime overrides."""

from unittest.mock import Mock

import pytest
import torch

from flashinfer.logits_processor import (
    LogitsPipe,
    MinP,
    Sample,
    Softmax,
    Temperature,
    TensorType,
    TopK,
    TopP,
)
from flashinfer.logits_processor import operators

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize("override", [False, True])
def test_fused_temperature_default(monkeypatch, override):
    logits = torch.tensor([[1.0, 2.0, 3.0]])
    temperature = 0.75 if override else 0.5
    kwargs = {"temperature": temperature} if override else {}
    processors = [Temperature(temperature=0.5), Softmax(enable_pdl=False)]
    expected = LogitsPipe(processors, compile=False)(logits, **kwargs)
    softmax = Mock(
        side_effect=lambda logits, temperature, enable_pdl: torch.softmax(
            logits / temperature, dim=-1
        )
    )
    monkeypatch.setattr(operators, "sampling_softmax", softmax)

    actual = LogitsPipe(processors)(logits, **kwargs)

    torch.testing.assert_close(actual, expected)
    softmax.assert_called_once_with(
        logits=logits, temperature=temperature, enable_pdl=False
    )


@pytest.mark.parametrize("kind", ["top_k", "top_p", "min_p", "joint"])
@pytest.mark.parametrize("override", [False, True])
@pytest.mark.parametrize("tensor_threshold", [False, True])
def test_fused_sampling_defaults(monkeypatch, kind, override, tensor_threshold):
    defaults = {"top_k": 2, "top_p": 0.9, "min_p": 0.1}
    overrides = {"top_k": 3, "top_p": 0.8, "min_p": 0.2}
    if tensor_threshold:
        for values in [defaults, overrides]:
            for key, value in values.items():
                values[key] = torch.tensor(
                    [value], dtype=torch.int32 if key == "top_k" else torch.float32
                )
    filter_processors = {
        "top_k": [TopK(top_k=defaults["top_k"])],
        "top_p": [TopP(top_p=defaults["top_p"])],
        "min_p": [MinP(min_p=defaults["min_p"])],
        "joint": [
            TopK(joint_topk_topp=True, top_k=defaults["top_k"]),
            TopP(top_p=defaults["top_p"]),
        ],
    }
    generator = torch.Generator().manual_seed(17)
    indices = torch.tensor([0, 0], dtype=torch.int32)
    processors = filter_processors[kind] + [
        Sample(deterministic=False, generator=generator, indices=indices)
    ]
    pipe = LogitsPipe(processors, input_type=TensorType.PROBS)
    kwargs = {}
    if override:
        generator = torch.Generator().manual_seed(23)
        indices = torch.tensor([0], dtype=torch.int32)
        kwargs = {**overrides, "generator": generator, "indices": indices}
    thresholds = overrides if override else defaults
    probs = torch.tensor([[0.1, 0.2, 0.7]])
    samples = torch.full_like(indices, 2)
    backend = Mock()
    method = f"{kind if kind != 'joint' else 'top_k_top_p'}_sampling_from_probs"
    sampler = getattr(backend, method)
    sampler.return_value = samples
    monkeypatch.setattr(operators, "get_sampling_module", lambda: backend)

    assert pipe(probs, **kwargs) is samples

    sampler.assert_called_once()
    args = sampler.call_args.args
    assert args[0] is probs
    assert args[1] is indices
    keys = ["top_k", "top_p"] if kind == "joint" else [kind]
    for index, key in enumerate(keys):
        threshold_array, threshold_scalar = args[2 + index * 2 : 4 + index * 2]
        if tensor_threshold:
            assert threshold_array is thresholds[key]
        else:
            assert threshold_array is None
            assert threshold_scalar == thresholds[key]
    assert args[-2] is False
    assert args[-1] is generator


@pytest.mark.parametrize(
    "processors,input_type,parameter",
    [
        ([Temperature(), Softmax(enable_pdl=False)], TensorType.LOGITS, "temperature"),
        ([TopK(), Sample()], TensorType.PROBS, "top_k"),
        ([TopP(), Sample()], TensorType.PROBS, "top_p"),
        ([MinP(), Sample()], TensorType.PROBS, "min_p"),
    ],
)
def test_fused_missing_parameters_still_rejected(processors, input_type, parameter):
    pipe = LogitsPipe(processors, input_type=input_type)
    with pytest.raises(ValueError, match=f"Required parameter '{parameter}'"):
        pipe(torch.tensor([[0.1, 0.2, 0.7]]))
