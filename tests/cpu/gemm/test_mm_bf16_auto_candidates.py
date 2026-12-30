"""mm_bf16(backend="auto") on SM100/SM103 times a short candidate list."""

import pytest
import torch

from flashinfer.gemm import gemm_base

ENV = "FLASHINFER_AUTOTUNE_MAX_CANDIDATES"
ALL = ["cudnn", "cutlass", "tgv", "cublaslt", "tinygemm", "cute-dsl"]


def _auto(monkeypatch, cc, backend="auto", suitable=ALL):
    monkeypatch.setattr(gemm_base, "get_compute_capability", lambda device: cc)
    a = torch.empty(16, 64, dtype=torch.bfloat16)
    b = torch.empty(64, 32, dtype=torch.bfloat16)
    return gemm_base._heuristic_func_mm_bf16(
        list(suitable), a, b, None, False, None, torch.bfloat16, backend
    )


@pytest.mark.parametrize("cc", [(10, 0), (10, 3)])
def test_sm100_auto_skips_cutlass_and_tinygemm(monkeypatch, cc):
    monkeypatch.delenv(ENV, raising=False)
    assert _auto(monkeypatch, cc) == ["tgv", "cudnn", "cublaslt", "cute-dsl"]


@pytest.mark.parametrize("cc", [(9, 0), (10, 7)])
def test_other_archs_keep_their_auto_list(monkeypatch, cc):
    monkeypatch.delenv(ENV, raising=False)
    assert "tinygemm" in _auto(monkeypatch, cc)
    assert "cutlass" in _auto(monkeypatch, cc)


def test_full_search_and_explicit_backends_keep_everything(monkeypatch):
    monkeypatch.setenv(ENV, "0")
    assert "cutlass" in _auto(monkeypatch, (10, 0))
    assert "tinygemm" in _auto(monkeypatch, (10, 0))
    monkeypatch.delenv(ENV, raising=False)
    for name in ("cutlass", "tinygemm"):
        assert _auto(monkeypatch, (10, 0), backend=name, suitable=[name]) == [name]


@pytest.fixture
def tgv():
    try:
        from flashinfer.gemm.kernels import tgv_gemm_cute_ext
    except ImportError as e:  # cutlass-dsl without cute.experimental
        pytest.skip(f"TGV cute_ext unavailable: {e}")
    return tgv_gemm_cute_ext


@pytest.mark.parametrize("cc", [(10, 0), (10, 3)])
def test_tgv_auto_tactics_are_default_plus_deepest_2cta(monkeypatch, tgv, cc):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: cc)
    dev = torch.device("cuda", 0)
    valid = tgv.get_tgv_cute_ext_valid_tactics(dev)
    auto = tgv.get_tgv_cute_ext_auto_tactics(dev)
    configs = tgv._TGV_CUTE_EXT_TACTIC_CONFIGS
    assert auto[0] == tgv.get_tgv_cute_ext_default_tactic()
    assert set(auto) <= set(valid) and len(auto) < len(valid)
    widths = set()
    for t in auto[1:]:
        cta_m, cta_n, stages, use_2cta = configs[t]
        assert use_2cta and cta_m == 64
        widths.add(cta_n)
        assert stages == max(
            configs[v][2]
            for v in valid
            if configs[v][3] and configs[v][0] == 64 and configs[v][1] == cta_n
        )
    assert len(widths) == len(auto) - 1


def test_tgv_auto_tactics_sm107_unchanged(monkeypatch, tgv):
    monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda device=None: (10, 7)
    )
    dev = torch.device("cuda", 0)
    assert tgv.get_tgv_cute_ext_auto_tactics(dev) == tgv.get_tgv_cute_ext_valid_tactics(
        dev
    )
