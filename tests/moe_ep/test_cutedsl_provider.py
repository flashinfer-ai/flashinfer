"""The two CuTe DSL providers can coexist in the same process."""

from types import ModuleType

from flashinfer.moe_ep.shims import cutedsl_provider


def test_provider_maps_keep_platform_legacy_selectors():
    assert (
        cutedsl_provider.provider_from_kernel_name(
            "sm100_nvfp4_nvfp4_bf16_cutedsl_legacy"
        )
        == "cutedsl_megamoe"
    )
    assert (
        cutedsl_provider.provider_from_kernel_name("sm100_nvfp4_nvfp4_bf16_cutedsl")
        == "cutedsl_megamoe"
    )
    assert (
        cutedsl_provider.provider_from_kernel_name(
            "sm100_nvfp4_nvfp4_bf16_cutedsl_internal"
        )
        == "cutedsl_internal"
    )


def test_provider_loads_matching_descriptors_and_peer_mapper(monkeypatch):
    calls = []

    def import_module(name):
        calls.append(name)
        return ModuleType(name)

    cutedsl_provider.load_cutedsl_provider.cache_clear()
    monkeypatch.setattr(cutedsl_provider, "import_module", import_module)
    try:
        for name in ("cutedsl_megamoe", "cutedsl_internal"):
            modules = cutedsl_provider.load_cutedsl_provider(name)
            base = f"flashinfer.moe_ep.kernels.{name}"
            assert [m.__name__ for m in modules] == [
                base,
                f"{base}.sources.api",
                f"{base}.sources.quant_def",
                f"{base}.sources.communication.nvlink_domain.symmetric_buffer",
            ]
            assert cutedsl_provider.load_cutedsl_provider(name) is modules
        assert len(calls) == 8
    finally:
        cutedsl_provider.load_cutedsl_provider.cache_clear()
