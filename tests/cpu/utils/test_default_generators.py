"""CPU tests for default CUDA generator lookup and RNG seed/offset reservation."""

import pytest
import torch

import flashinfer.sampling as sampling
import flashinfer.utils as flashinfer_utils

pytestmark = pytest.mark.cpu_only


class _FakeCudaGenerator:
    """Minimal generator double supporting scalar Philox offset reservations on CPU."""

    def __init__(self, seed: int, offset: int = 0) -> None:
        self._seed = seed
        self._offset = offset

    def initial_seed(self) -> int:
        return self._seed

    def get_offset(self) -> int:
        return self._offset

    def set_offset(self, offset: int) -> None:
        self._offset = offset


@pytest.fixture(autouse=True)
def _clear_default_generator_caches():
    def _clear():
        for fn in (
            getattr(flashinfer_utils, "get_default_generators", None),
            getattr(flashinfer_utils, "_get_default_generator_by_index", None),
        ):
            if fn is not None and hasattr(fn, "cache_clear"):
                fn.cache_clear()

    _clear()
    yield
    _clear()


def _patch_cuda_generators(monkeypatch, current_device: int = 1):
    gens = (_FakeCudaGenerator(101, 0), _FakeCudaGenerator(202, 4))
    state = {"current_device": current_device, "init_calls": 0}

    def fake_init() -> None:
        state["init_calls"] += 1

    def fake_current_device() -> int:
        return state["current_device"]

    monkeypatch.setattr(torch.cuda, "init", fake_init)
    monkeypatch.setattr(torch.cuda, "current_device", fake_current_device)
    monkeypatch.setattr(torch.cuda, "default_generators", gens)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    return gens, state


@pytest.mark.parametrize("device_arg", [torch.device("cuda"), "cuda", None])
def test_get_default_generators_resolves_current_cuda_device(monkeypatch, device_arg):
    gens, state = _patch_cuda_generators(monkeypatch, current_device=1)

    assert flashinfer_utils.get_default_generators(device_arg) is gens[1]
    assert state["init_calls"] == 1

    # Switching the active CUDA device is reflected by unindexed lookups.
    state["current_device"] = 0
    assert flashinfer_utils.get_default_generators(device_arg) is gens[0]
    assert state["init_calls"] == 2


def test_get_default_generators_uses_explicit_device_index(monkeypatch):
    gens, state = _patch_cuda_generators(monkeypatch, current_device=1)

    assert flashinfer_utils.get_default_generators(torch.device("cuda:0")) is gens[0]
    assert flashinfer_utils.get_default_generators("cuda:0") is gens[0]
    assert flashinfer_utils.get_default_generators(torch.device("cuda:1")) is gens[1]
    assert state["init_calls"] == 3


@pytest.mark.parametrize("bad_device", [torch.device("cpu"), "cpu", "mps"])
def test_get_default_generators_rejects_non_cuda_device(monkeypatch, bad_device):
    _, state = _patch_cuda_generators(monkeypatch, current_device=0)

    with pytest.raises(ValueError, match="CUDA device"):
        flashinfer_utils.get_default_generators(bad_device)
    assert state["init_calls"] == 0


def test_get_default_generators_rejects_invalid_type():
    with pytest.raises(TypeError, match="device must be"):
        flashinfer_utils.get_default_generators(123)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("device_arg", "expected_seed", "expected_offset"),
    [
        (None, 202, 4),
        (torch.device("cuda"), 202, 4),
        (torch.device("cuda:0"), 101, 0),
    ],
)
def test_get_seed_and_offset_with_default_and_unindexed_cuda_device(
    monkeypatch, device_arg, expected_seed, expected_offset
):
    gens, _ = _patch_cuda_generators(monkeypatch, current_device=1)

    seed, offset = sampling.get_seed_and_offset(4, generator=None, device=device_arg)

    assert (seed, offset) == (expected_seed, expected_offset)
    if device_arg == torch.device("cuda:0"):
        assert gens[0].get_offset() == 4
    else:
        assert gens[1].get_offset() == 8


def test_get_seed_and_offset_rejects_cpu_device_with_default_generator(monkeypatch):
    _patch_cuda_generators(monkeypatch, current_device=0)

    with pytest.raises(ValueError, match="CUDA device"):
        sampling.get_seed_and_offset(4, generator=None, device=torch.device("cpu"))
