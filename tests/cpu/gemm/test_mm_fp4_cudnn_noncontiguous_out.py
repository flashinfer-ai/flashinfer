# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import pytest
import torch

from flashinfer.gemm import gemm_base
from flashinfer.gemm.gemm_base import (
    _cudnn_gemm_fp4,
    _cudnn_gemm_fp4_requirement,
    _cudnn_gemm_fp4_runner,
    mm_fp4,
)
from flashinfer.utils import BackendSupportedError

pytestmark = pytest.mark.cpu_only


def _nvfp4_cpu_operands(m: int = 16, n: int = 32, k: int = 64):
    a = torch.zeros((m, k // 2), dtype=torch.uint8)
    b = torch.zeros((n, k // 2), dtype=torch.uint8).T
    # Scales in the 128x4 layout mm_fp4 reads: rows padded to 128, scale
    # columns to 4. A linear (m, k // 16) array is shorter than that layout. The
    # storage check runs after the out check and would reject a call that the
    # out check lets through.
    a_descale = torch.zeros((128, 4), dtype=torch.float8_e4m3fn)
    b_descale = torch.zeros((128, 4), dtype=torch.float8_e4m3fn).T
    alpha = torch.ones((1,), dtype=torch.float32)
    return a, b, a_descale, b_descale, alpha


def _mock_sm100_cudnn(monkeypatch, *, override_shape_available: bool):
    monkeypatch.setattr("flashinfer.utils.get_compute_capability", lambda _: (10, 0))
    monkeypatch.setattr(
        "flashinfer.jit.cpp_ext.get_cuda_version", lambda: gemm_base.Version("13.0")
    )
    monkeypatch.setattr(
        gemm_base, "get_cuda_version", lambda: gemm_base.Version("13.0")
    )
    monkeypatch.setattr(gemm_base, "get_compute_capability", lambda _: (10, 0))
    monkeypatch.setattr(
        gemm_base,
        "_is_cudnn_override_shape_available",
        lambda: override_shape_available,
    )
    monkeypatch.setattr(
        gemm_base, "_cudnn_available_or_raise_for_backend", lambda _: True
    )
    monkeypatch.setattr(gemm_base, "_check_cudnn_fp4_availability", lambda: None)


def test_auto_fp4_keeps_per_token_alpha_candidate(monkeypatch):
    _mock_sm100_cudnn(monkeypatch, override_shape_available=True)
    monkeypatch.setattr(gemm_base, "_check_cute_dsl_availability", lambda: None)
    monkeypatch.setattr(gemm_base, "_check_cute_dsl_arch", lambda device: None)
    monkeypatch.setattr(gemm_base, "_get_stream_cache_buf", lambda *_: None)
    monkeypatch.delenv("FLASHINFER_ALLOW_EXPERIMENTAL_AUTO_BACKENDS", raising=False)
    a, b, a_descale, b_descale, _ = _nvfp4_cpu_operands()

    class Selected(Exception):
        pass

    def select(*args):
        raise Selected

    monkeypatch.setattr(gemm_base, "_cute_dsl_gemm_fp4_runner", select)
    with pytest.raises(Selected):
        mm_fp4(a, b, a_descale, b_descale, torch.ones(a.size(0)), backend="auto")


def test_auto_fp4_keeps_candidates_local_to_each_call(monkeypatch):
    from types import SimpleNamespace

    _mock_sm100_cudnn(monkeypatch, override_shape_available=True)
    monkeypatch.setattr("flashinfer.utils.get_compute_capability", lambda _: (12, 1))
    monkeypatch.setattr(gemm_base, "get_compute_capability", lambda _: (12, 1))
    monkeypatch.setattr(gemm_base, "CUDNN_AVAILABLE", True)
    monkeypatch.setattr(
        gemm_base,
        "cudnn",
        SimpleNamespace(backend_version=lambda: 92301),
        raising=False,
    )
    monkeypatch.setattr(gemm_base, "_check_cute_dsl_availability", lambda: None)
    args = _nvfp4_cpu_operands()
    out = torch.empty((16, 64), dtype=torch.bfloat16)[:, :32]

    # Interrupt the outer call after selection, before it constructs its runners.
    class Selected(Exception):
        pass

    def select(name):
        def factory(*args):
            raise Selected(name)

        return factory

    monkeypatch.setattr(gemm_base, "_b12x_gemm_fp4_runner", select("b12x"))
    monkeypatch.setattr(gemm_base, "_cudnn_gemm_fp4_runner", select("cudnn"))

    def nested(*_):
        monkeypatch.setattr(gemm_base, "_get_stream_cache_buf", lambda *_: None)
        with pytest.raises(Selected, match="b12x"):
            mm_fp4(*args, skip_check=True)

    monkeypatch.setattr(gemm_base, "_get_stream_cache_buf", nested)
    with pytest.raises(Selected, match="cudnn"):
        mm_fp4(*args, out=out)

    # Without override-shape support no backend accepts the strided output.
    monkeypatch.setattr(gemm_base, "_is_cudnn_override_shape_available", lambda: False)
    with pytest.raises(BackendSupportedError, match="No suitable auto backends"):
        mm_fp4(*args, out=out, backend="auto", skip_check=True)


def test_cudnn_fp4_rejects_noncontiguous_out_before_cudnn_9_23_1(monkeypatch):
    a, b, a_descale, b_descale, alpha = _nvfp4_cpu_operands()
    buf = torch.zeros((16, 64), dtype=torch.bfloat16)
    strided_out = buf[:, :32]
    assert not strided_out.is_contiguous()

    _mock_sm100_cudnn(monkeypatch, override_shape_available=False)

    with pytest.raises(ValueError, match="requires contiguous out"):
        mm_fp4(
            a,
            b,
            a_descale,
            b_descale,
            alpha=alpha,
            out=strided_out,
            backend="cudnn",
        )


def _reject_cute_dsl_arch(*args, **kwargs):
    # The CPU CI lane installs CuTe DSL; its arch check would query
    # torch.cuda on a GPU-free runner. ValueError is the signal the auto
    # loop treats as backend not suitable.
    raise ValueError("CuTe DSL arch check disabled in this CPU test")


def test_auto_fp4_skips_cudnn_for_noncontiguous_out_before_cudnn_9_23_1(monkeypatch):
    a, b, a_descale, b_descale, alpha = _nvfp4_cpu_operands()
    buf = torch.zeros((16, 64), dtype=torch.bfloat16)
    strided_out = buf[:, :32]

    _mock_sm100_cudnn(monkeypatch, override_shape_available=False)
    monkeypatch.setattr(gemm_base, "_check_cute_dsl_arch", _reject_cute_dsl_arch)

    assert not _cudnn_gemm_fp4_requirement(
        a,
        b,
        a_descale,
        b_descale,
        alpha=alpha,
        out=strided_out,
        backend="auto",
    )

    # Without other eligible backends on this CPU test, auto must fail backend
    # selection rather than dispatch to cuDNN and overwrite buf[:, 32:].
    with pytest.raises(BackendSupportedError):
        mm_fp4(
            a,
            b,
            a_descale,
            b_descale,
            alpha=alpha,
            out=strided_out,
            backend="auto",
        )


def test_cudnn_fp4_allows_noncontiguous_out_when_override_shape_available(monkeypatch):
    a, b, a_descale, b_descale, alpha = _nvfp4_cpu_operands()
    buf = torch.zeros((16, 64), dtype=torch.bfloat16)
    strided_out = buf[:, :32]

    _mock_sm100_cudnn(monkeypatch, override_shape_available=True)

    assert _cudnn_gemm_fp4_requirement(
        a,
        b,
        a_descale,
        b_descale,
        alpha=alpha,
        out=strided_out,
        backend="cudnn",
    )


def test_cudnn_fp4_fallback_refuses_noncontiguous_out(monkeypatch):
    a, b, a_descale, b_descale, alpha = _nvfp4_cpu_operands()
    buf = torch.zeros((16, 64), dtype=torch.bfloat16)
    strided_out = buf[:, :32]
    workspace = torch.zeros((1024,), dtype=torch.uint8)

    monkeypatch.setattr(gemm_base, "_check_cudnn_availability", lambda: None)
    monkeypatch.setattr(gemm_base, "_is_cudnn_override_shape_available", lambda: True)

    with pytest.raises(ValueError, match="requires contiguous out"):
        _cudnn_gemm_fp4(
            a,
            b,
            a_descale,
            b_descale,
            alpha=alpha,
            out=strided_out,
            workspace_buffer=workspace,
        )

    runner = _cudnn_gemm_fp4_runner(gemm_base._MM_FP4_TUNING_CONFIG_128x4)
    # The runner is lru_cached; pin the override path so this test always
    # exercises the tactic-failure fallback, independent of test order.
    monkeypatch.setattr(runner, "_use_override_shape", True)
    monkeypatch.setattr(
        runner,
        "_get_override_graph",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            RuntimeError("simulated tactic failure")
        ),
    )
    inputs = [
        a,
        b,
        a_descale,
        b_descale,
        alpha,
        torch.bfloat16,
        strided_out,
        16,
        True,
        workspace,
    ]
    with (
        pytest.warns(UserWarning, match="falling back to default tactic=-1"),
        pytest.raises(ValueError, match="requires contiguous out"),
    ):
        runner.forward(inputs, tactic=0)
