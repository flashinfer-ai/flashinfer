"""Importing FlashInfer must not initialize the CUDA driver (#4889).

A process that has called cuInit cannot use CUDA in a fork()ed child, so frameworks
that fork workers after importing FlashInfer (e.g. vLLM) would fail.
"""

import subprocess
import sys

import pytest
import torch

_PROBE = r"""
import os
import torch
import flashinfer, flashinfer.comm, flashinfer.fused_moe, flashinfer.gemm  # noqa: F401
assert not torch.cuda.is_initialized(), "torch initialized CUDA during import"
pid = os.fork()
if pid == 0:
    try:
        torch.ones(1, device="cuda")
        torch.cuda.synchronize()
    except Exception:
        os._exit(1)
    os._exit(0)
_, status = os.waitpid(pid, 0)
raise SystemExit(0 if status == 0 else 1)
"""


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_forked_child_can_use_cuda_after_import():
    # NVML-based check so torch.cuda.is_available() in third-party imports stays fork-safe.
    env = {"PYTORCH_NVML_BASED_CUDA_CHECK": "1"}
    import os

    result = subprocess.run(
        [sys.executable, "-c", _PROBE],
        env={**os.environ, **env},
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.fixture(autouse=True)
def _fresh_nvml_capabilities(monkeypatch):
    """Each test sees its own fake NVML, not answers cached from another."""
    import flashinfer.compilation_context as cc

    monkeypatch.setattr(cc, "_nvml_capabilities", {})


@pytest.fixture
def pci_bus_order(monkeypatch):
    """CUDA numbers devices as NVML does, so mixed fake GPUs can use NVML."""
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")


def _set_env(monkeypatch, name, value):
    if value is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, value)


class _FakeNvml:
    """Two mixed GPUs, NVML order: index 0 = GPU-aaaa... (8.0), index 1 =
    GPU-b152... (9.0); MIG on 1."""

    class NVMLError(Exception):
        pass

    _uuids = ["GPU-aaaa1111-0000", "GPU-b152ded7-1111"]
    _caps = [(8, 0), (9, 0)]

    def nvmlInit(self):
        pass

    def nvmlShutdown(self):
        pass

    def nvmlDeviceGetCount(self):
        return 2

    def nvmlDeviceGetHandleByIndex(self, i):
        return i

    def nvmlDeviceGetUUID(self, h):
        return self._uuids[h].encode()

    def nvmlDeviceGetHandleByUUID(self, uuid):
        if uuid == "MIG-0001":
            return 1
        raise self.NVMLError("not found")

    def nvmlDeviceGetCudaComputeCapability(self, h):
        return self._caps[h]


@pytest.mark.parametrize(
    "visible, expected",
    [
        (None, [(8, 0), (9, 0)]),
        ("1,0", [(9, 0), (8, 0)]),
        ("GPU-b152ded7", [(9, 0)]),  # unique UUID prefix, as CUDA accepts
        ("GPU-", []),  # ambiguous prefix: CUDA stops at this entry
        ("0,7,1", [(8, 0)]),  # invalid entry hides it and everything after
        ("MIG-0001", [(9, 0)]),
        ("-1", []),  # CUDA treats a negative ordinal as invalid and stops there
        ("0,-1", [(8, 0)]),
    ],
)
@pytest.mark.usefixtures("pci_bus_order")
def test_visible_device_capabilities_follow_cuda_visible_devices(
    monkeypatch, visible, expected
):
    import flashinfer.compilation_context as cc

    monkeypatch.setitem(sys.modules, "pynvml", _FakeNvml())
    monkeypatch.setattr(cc.torch.cuda, "is_initialized", lambda: False)
    _set_env(monkeypatch, "CUDA_VISIBLE_DEVICES", visible)
    assert cc.get_visible_device_capabilities() == expected


class _CountingNvml(_FakeNvml):
    def __init__(self):
        self.inits = 0

    def nvmlInit(self):
        self.inits += 1


@pytest.mark.usefixtures("pci_bus_order")
def test_visible_device_capabilities_reuse_one_nvml_answer(monkeypatch):
    # CompilationContext() probes on every construction; show-config builds one
    # per registered module, so each probe must not pay an NVML init.
    import flashinfer.compilation_context as cc

    nvml = _CountingNvml()
    monkeypatch.setitem(sys.modules, "pynvml", nvml)
    monkeypatch.setattr(cc.torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,0")
    for _ in range(3):
        assert cc.get_visible_device_capabilities() == [(9, 0), (8, 0)]
    assert nvml.inits == 1

    first = cc.get_visible_device_capabilities()
    first.append((12, 0))  # callers get a copy
    assert cc.get_visible_device_capabilities() == [(9, 0), (8, 0)]

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    assert cc.get_visible_device_capabilities() == [(8, 0)]
    assert nvml.inits == 2


@pytest.mark.usefixtures("pci_bus_order")
def test_empty_visible_device_capabilities_are_probed_again(monkeypatch):
    # check_cuda_arch() and refresh_current_compilation_context() retry an
    # empty detection, so it must not be cached.
    import flashinfer.compilation_context as cc

    nvml = _CountingNvml()
    monkeypatch.setitem(sys.modules, "pynvml", nvml)
    monkeypatch.setattr(cc.torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    assert cc.get_visible_device_capabilities() == []
    assert cc.get_visible_device_capabilities() == []
    assert nvml.inits == 2


class _SameModelNvml(_FakeNvml):
    _caps = [(10, 0), (10, 0)]


def _no_torch():
    raise AssertionError("must not initialize CUDA")


@pytest.mark.parametrize("order", [None, "FASTEST_FIRST"])
@pytest.mark.parametrize("visible", [None, "0", "1,0", "GPU-b152ded7,0"])
def test_mixed_gpus_report_every_gpu_without_initializing_cuda(
    monkeypatch, order, visible
):
    # On a GB300 + RTX PRO 6000 host under FASTEST_FIRST, CUDA_VISIBLE_DEVICES=0
    # was the GB300 to CUDA and the RTX to NVML; only CUDA knows its order, and
    # asking it at import would break fork-after-import.
    import flashinfer.compilation_context as cc

    monkeypatch.setitem(sys.modules, "pynvml", _FakeNvml())
    monkeypatch.setattr(cc.torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(cc, "_torch_capabilities", _no_torch)
    _set_env(monkeypatch, "CUDA_DEVICE_ORDER", order)
    _set_env(monkeypatch, "CUDA_VISIBLE_DEVICES", visible)
    assert cc.get_visible_device_capabilities() == [(8, 0), (9, 0)]
    assert cc.get_visible_device_capabilities_by_ordinal() is None


def test_mixed_gpus_with_no_visible_device_report_none(monkeypatch):
    import flashinfer.compilation_context as cc

    monkeypatch.setitem(sys.modules, "pynvml", _FakeNvml())
    monkeypatch.setattr(cc.torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(cc, "_torch_capabilities", _no_torch)
    monkeypatch.delenv("CUDA_DEVICE_ORDER", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    assert cc.get_visible_device_capabilities() == []
    assert cc.get_visible_device_capabilities_by_ordinal() == []


@pytest.mark.parametrize(
    "nvml, order, visible, expected",
    [
        (_FakeNvml, "PCI_BUS_ID", "0", [(8, 0)]),
        (_FakeNvml, None, "GPU-b152ded7", [(9, 0)]),  # UUIDs name one device
        (_FakeNvml, None, "MIG-0001", [(9, 0)]),
        (_SameModelNvml, None, None, [(10, 0), (10, 0)]),  # any order, same answer
        (_SameModelNvml, "FASTEST_FIRST", "1", [(10, 0)]),
    ],
)
def test_nvml_order_is_used_when_it_cannot_differ(
    monkeypatch, nvml, order, visible, expected
):
    import flashinfer.compilation_context as cc

    monkeypatch.setitem(sys.modules, "pynvml", nvml())
    monkeypatch.setattr(cc.torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(cc, "_torch_capabilities", _no_torch)
    _set_env(monkeypatch, "CUDA_DEVICE_ORDER", order)
    _set_env(monkeypatch, "CUDA_VISIBLE_DEVICES", visible)
    assert cc.get_visible_device_capabilities() == expected
    assert cc.get_visible_device_capabilities_by_ordinal() == expected


def test_cached_nvml_answer_is_per_device_order(monkeypatch):
    import flashinfer.compilation_context as cc

    nvml = _CountingNvml()
    monkeypatch.setitem(sys.modules, "pynvml", nvml)
    monkeypatch.setattr(cc.torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(cc, "_torch_capabilities", _no_torch)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    assert cc.get_visible_device_capabilities_by_ordinal() == [(8, 0)]
    monkeypatch.delenv("CUDA_DEVICE_ORDER")
    assert cc.get_visible_device_capabilities_by_ordinal() is None
    assert cc.get_visible_device_capabilities() == [(8, 0), (9, 0)]
    assert nvml.inits == 2


def test_visible_device_capabilities_fall_back_without_nvml(monkeypatch):
    import flashinfer.compilation_context as cc

    fake = _FakeNvml()

    def failing_init():
        raise fake.NVMLError("libnvidia-ml.so not found")

    fake.nvmlInit = failing_init
    monkeypatch.setitem(sys.modules, "pynvml", fake)
    monkeypatch.setattr(cc.torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(cc, "_torch_capabilities", lambda: [(12, 1)])
    assert cc.get_visible_device_capabilities() == [(12, 1)]


@pytest.mark.parametrize(
    "device", [None, 0, "cuda", "cuda:0", torch.device("cuda"), torch.device("cuda", 0)]
)
@pytest.mark.parametrize("cap, expected", [((9, 0), True), ((8, 9), False)])
def test_cutile_arch_check_before_cuda_init(monkeypatch, device, cap, expected):
    import flashinfer.compilation_context as cc
    import flashinfer.cutile.cutile_common as cu

    monkeypatch.setattr(cu.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(cu, "_find_tileiras_binary", lambda: "tileiras")
    monkeypatch.setattr(
        cu, "_tileiras_supports_arch", lambda path, arch: arch == "sm_90"
    )
    monkeypatch.setattr(cc, "get_visible_device_capabilities", lambda: [cap])
    monkeypatch.setattr(cc, "get_visible_device_capabilities_by_ordinal", lambda: [cap])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    # Strings and torch.device objects must reach the tileiras check like ints do.
    assert cu.is_cuda_tile_available(device) is expected


@pytest.mark.parametrize("device", [None, 0, 1])
@pytest.mark.parametrize(
    "caps, expected", [([(9, 0), (9, 0)], True), ([(9, 0), (8, 9)], False)]
)
def test_cutile_arch_check_on_mixed_gpus_needs_every_gpu(
    monkeypatch, device, caps, expected
):
    # CUDA's order is unknown before it is initialized, so any device could be
    # any GPU: cuTile is available only if every GPU's arch is supported.
    import flashinfer.compilation_context as cc
    import flashinfer.cutile.cutile_common as cu

    monkeypatch.setattr(cu.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(cu, "_find_tileiras_binary", lambda: "tileiras")
    monkeypatch.setattr(
        cu, "_tileiras_supports_arch", lambda path, arch: arch == "sm_90"
    )
    monkeypatch.setattr(cc, "get_visible_device_capabilities", lambda: caps)
    monkeypatch.setattr(cc, "get_visible_device_capabilities_by_ordinal", lambda: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    assert cu.is_cuda_tile_available(device) is expected
