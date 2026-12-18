"""Provider selection and kernel construction for the internal Rubin provider.

Every registered ``sm107_*_cutedsl_internal`` kernel is resolved to its
workspace configuration and built from the ``kernels/cutedsl_internal``
snapshot, for both kernel variants. Construction needs ``cutlass`` and no GPU.
"""

import pytest

from flashinfer import moe_ep
from flashinfer.moe_ep.backends.mega.kernel.sm107 import cutedsl_internal
from flashinfer.moe_ep.core.kernel.registry import create_mega_kernel
from flashinfer.moe_ep.shims import cutedsl_internal_wiring as wiring
from flashinfer.moe_ep.shims.cutedsl_provider import kernel_entry_point

_CONFIG_TYPES = {
    config_type.kernel_name: config_type
    for config_type in cutedsl_internal._CONFIG_TYPES.values()
}
_KERNELS = [kernel.name for kernel in wiring.internal_kernels("sm107")]
_FLEET = moe_ep.FleetParams(16, 128, 1024)


def _resolved(config_type, variant):
    config = config_type(intermediate_size=1024, top_k=4, kernel_variant=variant)
    backend = create_mega_kernel(config)
    backend.bind_ep_bootstrap(moe_ep.BootstrapConfig(rank=0, world_size=2))
    return backend, backend._resolved_config(_FLEET)


@pytest.fixture(autouse=True)
def _no_knob_cache(monkeypatch):
    monkeypatch.setenv("FLASHINFER_MOE_EP_KNOB_CACHE", "off")


@pytest.mark.parametrize("name", _KERNELS)
@pytest.mark.parametrize("variant", ["inference", "genphase"])
def test_rubin_internal_provider(name, variant):
    backend, resolved = _resolved(_CONFIG_TYPES[name], variant)
    assert backend.kernel_name() == name
    assert resolved.provider == "cutedsl_internal"
    assert resolved.kernel_variant == variant
    assert backend._tuning_key(_FLEET)["provider"] == "cutedsl_internal"


@pytest.mark.parametrize("name", _KERNELS)
@pytest.mark.parametrize("variant", ["inference", "genphase"])
def test_rubin_descriptors_and_cache_provider(name, variant, monkeypatch):
    pytest.importorskip("cutlass")
    from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe import block_scaled, knob_cache

    monkeypatch.setattr(block_scaled, "_max_active_clusters", lambda size: 128 // size)
    _, internal = _resolved(_CONFIG_TYPES[name], variant)

    workspace_type = block_scaled.Sm107BlockScaledSymmBuffer
    kernel = workspace_type._build_kernel(internal)
    assert type(kernel) is kernel_entry_point("cutedsl_internal", "sm107", variant)
    assert ".cutedsl_internal." in type(kernel).__module__
    public = kernel_entry_point("cutedsl_megamoe", "sm107", variant)
    assert ".cutedsl_megamoe." in public.__module__

    workspace = object.__new__(workspace_type)
    workspace.config = internal
    workspace._symmetric_base = 0
    workspace._peer_offsets = (0, 1)
    assert ".cutedsl_internal." in type(workspace._peer_mapper()).__module__

    revision = knob_cache.backend_revision("cutedsl_internal")
    assert revision.endswith("-" + wiring.snapshot_revision())
    assert revision != knob_cache.backend_revision("cutedsl_megamoe")


@pytest.mark.parametrize("name", _KERNELS)
def test_internal_rubin_genphase_needs_independent_workspaces(name, monkeypatch):
    pytest.importorskip("cutlass")
    from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe import block_scaled

    monkeypatch.setattr(block_scaled, "_max_active_clusters", lambda size: 128 // size)
    _, internal = _resolved(_CONFIG_TYPES[name], "genphase")
    with pytest.raises(ValueError, match="requires independent workspaces"):
        block_scaled.Sm107BlockScaledSymmBuffer._build_kernel(
            internal, separate_tmp=True
        )
