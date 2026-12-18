"""Lazy CuTe DSL kernel packages and their matching descriptor types."""

from functools import cache
from importlib import import_module
from types import ModuleType
from typing import Literal, NamedTuple


CuTeDslProviderName = Literal["cutedsl_megamoe", "cutedsl_internal"]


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
    return CuTeDslProviderModules(
        kernels=import_module(package),
        api=import_module(f"{package}.sources.api"),
        quant_def=import_module(f"{package}.sources.quant_def"),
        symmetric_buffer=import_module(
            f"{package}.sources.communication.nvlink_domain.symmetric_buffer"
        ),
    )
