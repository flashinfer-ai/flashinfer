"""Each Rubin row of the cutedsl_internal wiring table is registered and builds its kernel.

Construction runs on the host: it needs ``cutlass`` and no GPU.
"""

import pytest

from flashinfer import moe_ep
from flashinfer.moe_ep.backends.mega.kernel.sm107 import cutedsl_internal
from flashinfer.moe_ep.core.kernel.registry import create_mega_kernel
from flashinfer.moe_ep.kernels import cutedsl_internal as snapshot
from flashinfer.moe_ep.shims import cutedsl_internal_wiring as wiring

_CONFIG_TYPES = {
    config_type.kernel_name: config_type
    for config_type in cutedsl_internal._CONFIG_TYPES.values()
}


@pytest.mark.parametrize("variant", ["inference", "genphase"])
@pytest.mark.parametrize(
    "kernel", wiring.internal_kernels("sm107"), ids=lambda kernel: kernel.name
)
def test_rubin_row_is_registered_and_builds_its_entry_point(
    kernel, variant, monkeypatch
):
    monkeypatch.setenv("FLASHINFER_MOE_EP_KNOB_CACHE", "off")
    config = _CONFIG_TYPES[kernel.name](
        intermediate_size=1024, top_k=4, kernel_variant=variant
    )
    backend = create_mega_kernel(config)
    assert backend.kernel_name() == kernel.name
    backend.bind_ep_bootstrap(moe_ep.BootstrapConfig(rank=0, world_size=2))
    resolved = backend._resolved_config(moe_ep.FleetParams(16, 128, 1024))
    assert resolved.provider == "cutedsl_internal"

    pytest.importorskip("cutlass")
    from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe import block_scaled

    monkeypatch.setattr(block_scaled, "_max_active_clusters", lambda size: 128 // size)
    built = block_scaled.Sm107BlockScaledSymmBuffer._build_kernel(resolved)
    assert type(built) is getattr(snapshot, getattr(kernel, variant))
