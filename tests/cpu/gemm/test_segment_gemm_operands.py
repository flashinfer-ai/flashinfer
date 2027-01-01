"""SegmentGEMM rejects operands that its kernels would misread."""

import pytest
import torch

from flashinfer.gemm import gemm_base


class _ArgumentsAccepted(Exception):
    """Stop before launching a GPU kernel."""


def _operands(d_in=16, d_out=16, column_major=True, dtype=torch.float16):
    shape = (2, d_out, d_in) if column_major else (2, d_in, d_out)
    return {
        "x": torch.zeros(8, d_in, dtype=dtype),
        "weights": torch.zeros(shape, dtype=dtype),
        "out": torch.zeros(8, d_out, dtype=dtype),
        "weight_column_major": column_major,
    }


def _run(monkeypatch, backend, operands):
    def accept(*args):
        raise _ArgumentsAccepted

    monkeypatch.setattr(gemm_base, f"launch_compute_{backend}_group_gemm_args", accept)
    wrapper = gemm_base.SegmentGEMMWrapper(torch.empty(1, dtype=torch.int8), backend)
    wrapper.run(batch_size=2, seg_lens=torch.tensor([3, 5]), **operands)


@pytest.mark.cpu_only
@pytest.mark.parametrize("backend", ["sm80", "sm90"])
@pytest.mark.parametrize(
    "name,replacement,match",
    [
        ("weights", torch.zeros(2, 16, 16, dtype=torch.bfloat16), "dtype of x"),
        ("out", torch.zeros(8, 16, dtype=torch.bfloat16), "out must have dtype"),
        ("x", torch.zeros(8, 32, dtype=torch.float16)[:, :16], "x must be contig"),
        (
            "weights",
            torch.zeros(2, 16, 32, dtype=torch.float16)[..., :16],
            "weights must be contiguous",
        ),
        ("out", torch.zeros(8, 32, dtype=torch.float16)[:, :16], "out must be contig"),
        # Contiguous, but 2 bytes past a 16-byte boundary.
        (
            "x",
            torch.zeros(8 * 16 + 1, dtype=torch.float16)[1:].view(8, 16),
            "row of x to start",
        ),
    ],
)
def test_segment_gemm_rejects_operands(monkeypatch, backend, name, replacement, match):
    with pytest.raises(ValueError, match=match):
        _run(monkeypatch, backend, {**_operands(), name: replacement})


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "backend,d_in,d_out,column_major,rejected",
    [
        ("sm80", 8, 8, True, None),
        ("sm80", 12, 16, True, "x"),
        ("sm80", 16, 4, True, "out"),
        ("sm80", 16, 4, False, "weights"),
        ("sm90", 12, 16, True, "x"),
        # Only the output has short rows here, and SM90 stores it element by element.
        ("sm90", 16, 4, True, None),
        ("sm90", 16, 4, False, "weights"),
    ],
)
def test_segment_gemm_row_alignment(
    monkeypatch, backend, d_in, d_out, column_major, rejected
):
    operands = _operands(d_in, d_out, column_major)
    if rejected is None:
        with pytest.raises(_ArgumentsAccepted):
            _run(monkeypatch, backend, operands)
    else:
        with pytest.raises(ValueError, match=f"row of {rejected} to start"):
            _run(monkeypatch, backend, operands)
