import pytest
import torch

from flashinfer.logits_processor import LogitsPipe, Softmax, Temperature


# compile=True would fuse Temperature -> Softmax into the CUDA softmax kernel.
@pytest.mark.cpu_only
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("vocab_size", [2, 3])
@pytest.mark.parametrize(
    "compile, with_softmax", [(False, False), (True, False), (False, True)]
)
def test_temperature_per_batch_tensor(dtype, vocab_size, compile, with_softmax):
    # With vocab_size == 2 (the batch size), scaling columns would not raise.
    logits = torch.arange(1, vocab_size + 1, dtype=dtype).repeat(2, 1)
    temperature = torch.tensor([0.25, 2.0], dtype=dtype)
    processors = [Temperature(), Softmax()] if with_softmax else [Temperature()]

    out = LogitsPipe(processors, compile=compile)(logits, temperature=temperature)

    expected = logits / temperature[:, None]
    if with_softmax:
        expected = torch.softmax(expected, dim=-1)
    torch.testing.assert_close(out, expected)


@pytest.mark.cpu_only
@pytest.mark.parametrize("shape", [(), (1,), (2, 1)])
def test_temperature_tensor_broadcast_shapes(shape):
    # These shapes already broadcast per row or as a scalar.
    logits = torch.arange(1.0, 9.0).reshape(2, 4)
    out = LogitsPipe([Temperature()])(logits, temperature=torch.full(shape, 0.5))
    torch.testing.assert_close(out, logits / 0.5)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "logits_shape, temperature_shape",
    [
        ((1, 3), (4,)),  # treated as per-row, one row of logits would become four
        ((1, 4), (4,)),  # a [vocab] tensor would scale vocab columns
        ((2, 4), (4,)),
    ],
)
def test_temperature_tensor_length_mismatch_raises(logits_shape, temperature_shape):
    logits = torch.zeros(logits_shape)
    with pytest.raises(ValueError, match="temperature tensor must be"):
        LogitsPipe([Temperature()])(logits, temperature=torch.ones(temperature_shape))
