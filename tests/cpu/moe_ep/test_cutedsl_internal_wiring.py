"""The cutedsl_internal wiring table matches the snapshot and the kernel registry."""

from pathlib import Path

import pytest

from flashinfer import moe_ep  # noqa: F401  (registers every backend)
from flashinfer.moe_ep.core.kernel.registry import _MEGA_KERNEL_REGISTRY
from flashinfer.moe_ep.kernels import cutedsl_internal as snapshot
from flashinfer.moe_ep.shims import cutedsl_internal_wiring as wiring

pytestmark = pytest.mark.cpu_only

EXPORTS = set(snapshot._exports)
BUILT = {
    getattr(kernel, variant)
    for kernel in wiring.INTERNAL_KERNELS
    for variant in ("inference", "genphase")
}
UNEXPOSED = set(wiring.UNEXPOSED_ENTRY_POINTS)


def test_rows_name_exported_entry_points():
    assert BUILT <= EXPORTS


def test_every_export_is_built_or_unexposed():
    assert BUILT.isdisjoint(UNEXPOSED)
    assert BUILT | UNEXPOSED == EXPORTS


def test_registered_names_match_the_table():
    registered = {
        name for name in _MEGA_KERNEL_REGISTRY if name.endswith("_cutedsl_internal")
    }
    assert registered == {kernel.name for kernel in wiring.INTERNAL_KERNELS}


@pytest.mark.parametrize("module", sorted(wiring.PROVIDER_MODULES.values()))
def test_provider_module_exists(module):
    path = Path(snapshot.__file__).parent.joinpath(*module.split("."))
    assert path.with_suffix(".py").is_file() or (path / "__init__.py").is_file()
