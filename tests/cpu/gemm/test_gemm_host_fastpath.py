# SPDX-FileCopyrightText: Copyright (c) 2026 FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit tests for eager GEMM host fast paths (#9565)."""

from contextlib import nullcontext
import inspect
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import flashinfer.api_logging as api_logging
import flashinfer.gemm.fp8bs_decodem_sm90 as decodem_mod
import flashinfer.gemm.gemm_base as gemm_base
import flashinfer.trace.template as trace_template
from flashinfer.trace.template import Const, Tensor, TraceTemplate, Var
from flashinfer.utils import (
    _make_bind_with_defaults,
    backend_requirement,
    supported_compute_capability,
)


@pytest.mark.cpu_only
def test_suitable_auto_backends_skips_unsupported_cc_checkers(monkeypatch):
    """Unsupported compute-capability checkers must not be invoked during auto selection."""
    invoked = []

    @supported_compute_capability([107])
    def _sm107_only_check(a, b, backend="auto"):
        invoked.append("sm107")
        raise AssertionError("SM107 checker should never be called on SM90")

    @supported_compute_capability([120])
    def _sm120_only_check(a, b, backend="auto"):
        invoked.append("sm120")
        raise ValueError("SM120 checker should never be called on SM90")

    @supported_compute_capability([90, 100])
    def _sm90_check(a, b, backend="auto"):
        invoked.append("sm90")
        return a.shape[1] == b.shape[1]

    def _heuristic(suitable_backends, a, b, backend="auto"):
        return suitable_backends

    @backend_requirement(
        {
            "sm107_only": _sm107_only_check,
            "sm120_only": _sm120_only_check,
            "sm90_ok": _sm90_check,
        },
        heuristic_func=_heuristic,
    )
    def dummy_gemm(a, b, backend="auto"):
        return dummy_gemm.suitable_auto_backends

    monkeypatch.setattr("flashinfer.utils.get_compute_capability", lambda _dev: (9, 0))
    a = torch.empty(4, 128, dtype=torch.bfloat16)
    b = torch.empty(64, 128, dtype=torch.bfloat16)

    selected = dummy_gemm(a, b, backend="auto")
    assert selected == ["sm90_ok"]
    assert invoked == ["sm90"]


@pytest.mark.cpu_only
def test_auto_dump_wrapper_dynamic_env_toggle(tmp_path, monkeypatch):
    """_auto_dump_wrapper must reflect post-import FLASHINFER_TRACE_DUMP toggles."""
    tpl = TraceTemplate(
        op_type="dummy_gemm_fastpath",
        axes={"m": Var(), "n": Const(), "k": Const()},
        inputs={
            "a": Tensor(["m", "k"]),
            "b": Tensor(["n", "k"]),
        },
        outputs={"out": Tensor(["m", "n"], dtype="bfloat16")},
    )

    @api_logging.flashinfer_api(trace=tpl)
    def dummy_op(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.empty(a.shape[0], b.shape[0], dtype=torch.bfloat16)

    a = torch.empty(4, 128, dtype=torch.bfloat16)
    b = torch.empty(64, 128, dtype=torch.bfloat16)

    monkeypatch.setenv("FLASHINFER_TRACE_DUMP_DIR", str(tmp_path))
    monkeypatch.setattr(trace_template, "_DUMPED_NAMES", set())

    # Unset -> no dump
    monkeypatch.delenv("FLASHINFER_TRACE_DUMP", raising=False)
    assert dummy_op(a, b).shape == (4, 64)
    assert list(tmp_path.glob("*.json")) == []

    # Explicitly "0" or "" -> no dump
    for val in ("0", ""):
        monkeypatch.setenv("FLASHINFER_TRACE_DUMP", val)
        assert dummy_op(a, b).shape == (4, 64)
        assert list(tmp_path.glob("*.json")) == []

    # Dynamically enabled -> dumps trace JSON
    monkeypatch.setenv("FLASHINFER_TRACE_DUMP", "1")
    assert dummy_op(a, b).shape == (4, 64)
    traces = list(tmp_path.glob("*.json"))
    assert len(traces) == 1

    # Dynamically disabled again -> does not dump new shape
    monkeypatch.setenv("FLASHINFER_TRACE_DUMP", "0")
    a2 = torch.empty(8, 256, dtype=torch.bfloat16)
    b2 = torch.empty(128, 256, dtype=torch.bfloat16)
    assert dummy_op(a2, b2).shape == (8, 128)
    assert len(list(tmp_path.glob("*.json"))) == 1


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "m,n,k",
    [
        (0, 128, 128),
        (1, 64, 128),
        (3, 192, 256),
        (4, 2048, 2048),
        (5, 2624, 6144),
        (31, 4096, 4096),
        (32, 4096, 4096),
        (33, 7168, 2048),
        (128, 8192, 1536),
        (4, 2048, 0),
    ],
)
@pytest.mark.parametrize(
    "input_is_fp8,weight_is_fp8",
    [
        (False, False),
        (False, True),
        (True, True),
    ],
)
def test_fp8_blockscale_gemm_sm90_workspace_size_matches_cpp(
    m, n, k, input_is_fp8, weight_is_fp8
):
    """Python workspace size helper matches CutlassFp8BlockScaleGemmRunner::getWorkspaceSizeBase."""
    got = gemm_base._fp8_blockscale_gemm_sm90_workspace_size(
        m, n, k, input_is_fp8, weight_is_fp8
    )

    def div_up(a: int, b: int) -> int:
        return (a + b - 1) // b

    expected = 0
    if not input_is_fp8:
        m_4 = div_up(m, 4) * 4
        # compute_padded_offset(m, num_problems=1) with alignment=32
        m_32 = ((m + 31) // 32) * 32
        expected += m_4 * k + m_32 * div_up(k, 128) * 4
    if not weight_is_fp8:
        expected += n * k + div_up(k, 128) * div_up(n, 128) * 4

    assert got == expected
    if input_is_fp8 and weight_is_fp8:
        assert got == 0


@pytest.mark.cpu_only
def test_match_sm_version_preserves_behavior(monkeypatch):
    """_match_sm_version handles known/custom CCs, lists/frozensets, and monkeypatching."""
    dev = torch.device("cpu")
    monkeypatch.setattr(gemm_base, "get_compute_capability", lambda _d: (9, 0))
    assert gemm_base._match_sm_version(dev, ["90", "90a"]) is True
    assert gemm_base._match_sm_version(dev, gemm_base._SM90_VERSIONS) is True
    assert gemm_base._match_sm_version(dev, ["100", "120"]) is False

    # Custom/unlisted compute capability still formats and matches cleanly.
    monkeypatch.setattr(gemm_base, "get_compute_capability", lambda _d: (13, 2))
    assert gemm_base._match_sm_version(dev, ["132"]) is True
    assert gemm_base._match_sm_version(dev, gemm_base._SM90_VERSIONS) is False


@pytest.mark.cpu_only
def test_bind_with_defaults_matches_inspect_signature():
    """Fast bind_with_defaults matches inspect.Signature.bind().apply_defaults()."""

    def sample(a, b, c=3, d="x", *, kw_req, kw_opt=None):
        pass

    def sample_leading(a, b, c=3, *, kw_opt=10):
        pass

    def sample_varargs(a, *args, b=2, **kwargs):
        pass

    def ref_bind(sig, args, kwargs):
        bound = sig.bind(*args, **kwargs)
        bound.apply_defaults()
        return dict(bound.arguments)

    sig = inspect.signature(sample)
    fast_bind = _make_bind_with_defaults(sig)
    for args, kwargs in [
        ((1, 2), {"kw_req": 99}),
        ((1, 2, 30), {"d": "y", "kw_req": 99, "kw_opt": 7}),
        ((), {"a": 1, "b": 2, "kw_req": 99}),
    ]:
        got = fast_bind(args, kwargs)
        exp = ref_bind(sig, args, kwargs)
        assert got == exp
        assert list(got.keys()) == list(exp.keys())

    # Malformed calls must raise the same TypeError as inspect.Signature.bind.
    for args, kwargs in [
        ((1,), {"kw_req": 99}),  # missing required positional
        ((1, 2), {}),  # missing required kwonly
        ((1, 2), {"a": 10, "kw_req": 99}),  # duplicate arg
        ((1, 2), {"kw_req": 99, "unknown": 1}),  # unexpected kwarg
        ((1, 2, 3, 4, 5), {"kw_req": 99}),  # too many positionals
    ]:
        with pytest.raises(TypeError):
            fast_bind(args, kwargs)

    sig_lead = inspect.signature(sample_leading)
    fast_lead = _make_bind_with_defaults(sig_lead)
    got_lead = fast_lead((1, 2), {"kw_opt": 20})
    assert got_lead == {"a": 1, "b": 2, "c": 3, "kw_opt": 20}
    assert list(got_lead.keys()) == ["a", "b", "c", "kw_opt"]
    with pytest.raises(TypeError):
        fast_lead((1,), {})

    sig_var = inspect.signature(sample_varargs)
    fast_var = _make_bind_with_defaults(sig_var)
    assert fast_var((1, 2, 3), {"z": 9}) == ref_bind(sig_var, (1, 2, 3), {"z": 9})


@pytest.mark.cpu_only
def test_decodem_fast_path_and_cache_clear(monkeypatch):
    """Steady-state decodem fast path skips _jit_lock/device guard and resets on cache_clear."""
    x = SimpleNamespace(shape=(12, 6144), device=0)
    w = SimpleNamespace(shape=(2624, 6144))
    ws, out = object(), object()
    native = Mock(spec_set=["try_run"])
    native.try_run.return_value = True

    class FailIfEnteredLock:
        def __enter__(self):
            raise AssertionError("_jit_lock should be skipped on steady-state hit")

        def __exit__(self, *exc):
            return False

    def fail_device(_dev):
        raise AssertionError("torch.cuda.device should be skipped on steady-state hit")

    monkeypatch.setattr(decodem_mod, "_eligibility", lambda *args: (True, "ok"))
    monkeypatch.setattr(
        decodem_mod,
        "_stats",
        {
            "jit_build": "built",
            "fallback_reasons": {},
            "backend_dispatches": {"specialized": 0, "deepgemm": 0},
        },
    )
    monkeypatch.setattr(decodem_mod, "_cached_module", native)
    monkeypatch.setattr(decodem_mod, "_cached_try_run", native.try_run)
    monkeypatch.setattr(decodem_mod, "_jit_lock", FailIfEnteredLock())
    monkeypatch.setattr(decodem_mod.torch.cuda, "device", fail_device)

    assert decodem_mod._fp8bs_decodem_try_dispatch(x, w, None, ws, out, "auto") is out
    native.try_run.assert_called_once_with(x, w, ws, decodem_mod._QUANT_EPS, out)

    # cache_clear resets _cached_try_run cleanly.
    decodem_mod._get_module.cache_clear()
    assert decodem_mod._cached_try_run is None
    assert decodem_mod._cached_module is None

    # Dynamic disable env toggle works via fast env lookup.
    monkeypatch.delenv(decodem_mod.SPECIALIZED_KERNEL_DISABLE_ENV, raising=False)
    assert decodem_mod._disabled() is False
    monkeypatch.setenv(decodem_mod.SPECIALIZED_KERNEL_DISABLE_ENV, "1")
    assert decodem_mod._disabled() is True
    monkeypatch.setenv(decodem_mod.SPECIALIZED_KERNEL_DISABLE_ENV, "0")
    assert decodem_mod._disabled() is False

    # Monkeypatching _get_module bypasses the fast path cleanly.
    alt = Mock(spec_set=["try_run"])
    alt.try_run.return_value = True
    monkeypatch.setattr(decodem_mod, "_cached_try_run", native.try_run)
    monkeypatch.setattr(decodem_mod, "_get_module", lambda: alt)
    monkeypatch.setattr(decodem_mod, "_jit_lock", nullcontext())
    monkeypatch.setattr(decodem_mod.torch.cuda, "device", lambda _d: nullcontext())
    assert decodem_mod._fp8bs_decodem_try_dispatch(x, w, None, ws, out, "auto") is out
    alt.try_run.assert_called_once()
