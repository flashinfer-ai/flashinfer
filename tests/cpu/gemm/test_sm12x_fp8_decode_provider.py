# SPDX-License-Identifier: Apache-2.0

"""Check SM12x decode tactic selection and replay with older native providers."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from flashinfer.gemm import gemm_base


@pytest.mark.cpu_only
@pytest.mark.parametrize("provider", ["legacy", "mixed", "current"])
def test_sm12x_fp8_decode_provider(monkeypatch, provider):
    groupwise, decode = Mock(), Mock()
    native = SimpleNamespace(gemm_fp8_nt_groupwise=groupwise)
    if provider == "current":
        native.fp8_decode = decode
    if provider == "mixed":
        # The wrapper exposes the union of the providers' symbols, but
        # the provider for this input has only the original groupwise GEMM.
        legacy = native
        native = SimpleNamespace(
            gemm_fp8_nt_groupwise=groupwise,
            fp8_decode=decode,
            _resolve_for_current_device=lambda: legacy,
        )
        monkeypatch.setattr(torch.cuda, "device", nullcontext)

    monkeypatch.setattr(gemm_base, "get_gemm_sm120_module", lambda: native)
    # Use CPU tensors for the dispatch checks and bypass only the CUDA scale check.
    monkeypatch.setattr(gemm_base, "_validate_bmm_fp8_scales", lambda *args: None)
    factory = gemm_base.get_gemm_sm120_module_cutlass_fp8.__wrapped__()
    runner = factory.cutlass_fp8_gemm_runner()
    a = torch.empty((1, 4, 128), dtype=torch.float8_e4m3fn)
    w = torch.empty((1, 128, 128), dtype=a.dtype)
    out = torch.empty((1, 4, 128), dtype=torch.bfloat16)
    inputs = [a, w.mT, torch.ones(1), torch.ones(1), out, torch.empty(0)]

    expected = provider == "current"
    assert runner.get_valid_tactics(inputs, None) == ([-1, 0] if expected else [-1])
    assert runner.validate_tactic(inputs, 0) is expected
    # Replay a saved decode tactic even if this worker would never offer it.
    assert runner.forward(inputs, tactic=0) is out
    assert decode.call_count == int(expected)
    assert groupwise.call_count == int(not expected)
