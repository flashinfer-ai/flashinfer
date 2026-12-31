"""Lazy CuTe DSL kernel packages and their matching descriptor types."""

from functools import cache
from importlib import import_module
from types import ModuleType
from typing import Literal, NamedTuple

from . import cutedsl_internal_wiring

CuTeDslProviderName = Literal["cutedsl_megamoe", "cutedsl_internal"]

_PUBLIC_MODULES = {
    "api": "sources.api",
    "quant_def": "sources.quant_def",
    "symmetric_buffer": "sources.communication.nvlink_domain.symmetric_buffer",
}
_PUBLIC_ENTRY_POINTS = {
    ("sm100", "inference"): "BlackwellInferenceMegaMoE",
    ("sm100", "genphase"): "BlackwellInferenceGenphaseMegaMoE",
    ("sm107", "inference"): "RubinInferenceMegaMoE",
    ("sm107", "genphase"): "RubinInferenceGenphaseMegaMoE",
}


class CuTeDslProviderModules(NamedTuple):
    kernels: ModuleType
    api: ModuleType
    quant_def: ModuleType
    symmetric_buffer: ModuleType


def provider_from_kernel_name(kernel_name: str) -> CuTeDslProviderName:
    if kernel_name.endswith("_internal"):
        return "cutedsl_internal"
    return "cutedsl_megamoe"


@cache
def load_cutedsl_provider(name: CuTeDslProviderName) -> CuTeDslProviderModules:
    package = f"flashinfer.moe_ep.kernels.{name}"
    # The internal snapshot is refreshed by a copy job; its module paths are
    # kept with the rest of what FlashInfer reads from it.
    modules = (
        cutedsl_internal_wiring.PROVIDER_MODULES
        if name == "cutedsl_internal"
        else _PUBLIC_MODULES
    )
    return CuTeDslProviderModules(
        kernels=import_module(package),
        api=import_module(f"{package}.{modules['api']}"),
        quant_def=import_module(f"{package}.{modules['quant_def']}"),
        symmetric_buffer=import_module(f"{package}.{modules['symmetric_buffer']}"),
    )


def kernel_entry_point(
    provider: CuTeDslProviderName,
    arch: Literal["sm100", "sm107"],
    variant: Literal["inference", "genphase"],
) -> type:
    """Return the kernel class ``provider`` exports for ``arch`` and ``variant``."""
    if provider == "cutedsl_internal":
        name = cutedsl_internal_wiring.entry_point(arch, variant)
    else:
        name = _PUBLIC_ENTRY_POINTS[arch, variant]
    return getattr(load_cutedsl_provider(provider).kernels, name)
