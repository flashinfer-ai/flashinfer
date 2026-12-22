"""Rubin MegaMoE configurations using the separate CuTe DSL provider."""

from dataclasses import dataclass, field
from typing import Literal

from .....core.kernel.registry import register_mega_kernel
from .....shims.cutedsl_internal_wiring import internal_kernels
from .mxfp4_mxfp4_bf16_cutedsl.backend import Sm107Mxfp4MegaKernelBackend
from .mxfp4_mxfp4_bf16_cutedsl.config import (
    Sm107_Mxfp4_Mxfp4_Bf16_Cutedsl_MegaMoeConfig,
)
from .mxfp8_mxfp4_bf16_cutedsl.backend import Sm107Mxfp8Mxfp4MegaKernelBackend
from .mxfp8_mxfp4_bf16_cutedsl.config import (
    Sm107_Mxfp8_Mxfp4_Bf16_Cutedsl_MegaMoeConfig,
)
from .mxfp8_mxfp8_bf16_cutedsl.backend import Sm107Mxfp8BlockScaledMegaKernelBackend
from .mxfp8_mxfp8_bf16_cutedsl.config import (
    Sm107_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig,
)
from .nvfp4_nvfp4_bf16_cutedsl.backend import Sm107Nvfp4BlockScaledMegaKernelBackend
from .nvfp4_nvfp4_bf16_cutedsl.config import (
    Sm107_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig,
)


@dataclass
class Sm107_Mxfp4_Mxfp4_Bf16_CutedslInternal_MegaMoeConfig(
    Sm107_Mxfp4_Mxfp4_Bf16_Cutedsl_MegaMoeConfig
):
    """Use the internal Rubin provider for MXFP4 activations and weights."""

    kernel_name: str = field(
        default="sm107_mxfp4_mxfp4_bf16_cutedsl_internal", init=False
    )
    schedule_policy: tuple[str, int | None] | None = None
    work_id_mode: Literal["grid_stride", "atomic_counter"] | None = None
    fc2_use_bulk: bool | None = None


@dataclass
class Sm107_Mxfp8_Mxfp4_Bf16_CutedslInternal_MegaMoeConfig(
    Sm107_Mxfp8_Mxfp4_Bf16_Cutedsl_MegaMoeConfig
):
    """Use the internal Rubin provider for MXFP8 activations and MXFP4 weights."""

    kernel_name: str = field(
        default="sm107_mxfp8_mxfp4_bf16_cutedsl_internal", init=False
    )


@dataclass
class Sm107_Mxfp8_Mxfp8_Bf16_CutedslInternal_MegaMoeConfig(
    Sm107_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig
):
    """Use the internal Rubin provider for MXFP8 activations and weights."""

    kernel_name: str = field(
        default="sm107_mxfp8_mxfp8_bf16_cutedsl_internal", init=False
    )
    schedule_policy: tuple[str, int | None] | None = None
    work_id_mode: Literal["grid_stride", "atomic_counter"] | None = None
    fc2_use_bulk: bool | None = None


@dataclass
class Sm107_Nvfp4_Nvfp4_Bf16_CutedslInternal_MegaMoeConfig(
    Sm107_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig
):
    """Use the internal Rubin provider for NVFP4 activations and weights."""

    kernel_name: str = field(
        default="sm107_nvfp4_nvfp4_bf16_cutedsl_internal", init=False
    )
    schedule_policy: tuple[str, int | None] | None = None
    work_id_mode: Literal["grid_stride", "atomic_counter"] | None = None
    fc2_use_bulk: bool | None = None


class _Mxfp4Backend(Sm107Mxfp4MegaKernelBackend):
    @classmethod
    def kernel_name(cls):
        return Sm107_Mxfp4_Mxfp4_Bf16_CutedslInternal_MegaMoeConfig.kernel_name


class _Mxfp8Mxfp4Backend(Sm107Mxfp8Mxfp4MegaKernelBackend):
    @classmethod
    def kernel_name(cls):
        return Sm107_Mxfp8_Mxfp4_Bf16_CutedslInternal_MegaMoeConfig.kernel_name


class _Mxfp8Backend(Sm107Mxfp8BlockScaledMegaKernelBackend):
    @classmethod
    def kernel_name(cls):
        return Sm107_Mxfp8_Mxfp8_Bf16_CutedslInternal_MegaMoeConfig.kernel_name


class _Nvfp4Backend(Sm107Nvfp4BlockScaledMegaKernelBackend):
    @classmethod
    def kernel_name(cls):
        return Sm107_Nvfp4_Nvfp4_Bf16_CutedslInternal_MegaMoeConfig.kernel_name


# Kernel names come from the wiring table, which the snapshot refresh keeps in
# step with the snapshot. Each row needs a backend with that kernel name here.
_BACKENDS = {
    backend.kernel_name(): backend
    for backend in (_Mxfp4Backend, _Mxfp8Mxfp4Backend, _Mxfp8Backend, _Nvfp4Backend)
}
for _kernel in internal_kernels("sm107"):
    register_mega_kernel(_kernel.name)(_BACKENDS[_kernel.name])


_CONFIG_TYPES = {
    "mxfp4": Sm107_Mxfp4_Mxfp4_Bf16_CutedslInternal_MegaMoeConfig,
    "mxfp4_mxfp8": Sm107_Mxfp8_Mxfp4_Bf16_CutedslInternal_MegaMoeConfig,
    "mxfp8_e4m3": Sm107_Mxfp8_Mxfp8_Bf16_CutedslInternal_MegaMoeConfig,
    "mxfp8_e5m2": Sm107_Mxfp8_Mxfp8_Bf16_CutedslInternal_MegaMoeConfig,
    "nvfp4": Sm107_Nvfp4_Nvfp4_Bf16_CutedslInternal_MegaMoeConfig,
}
