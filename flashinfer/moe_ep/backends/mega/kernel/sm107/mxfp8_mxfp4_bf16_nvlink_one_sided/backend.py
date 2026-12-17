"""SM107 NVLinkOneSided MegaMoE: MXFP8 activations, MXFP4 weights.

The SM103 backend's engine, ``sync_protocol`` and protocols, activations,
weights and staging on Rubin: only the admitted device capability and the
engine config class differ, and the engine config selects the Rubin build of
the engine (``Sm107GenphaseMoeConfig``).
"""

from __future__ import annotations

from ......core.kernel.registry import register_mega_kernel
from ...sm103.mxfp8_mxfp4_bf16_nvlink_one_sided.backend import (
    Sm103Mxfp8Mxfp4NVLinkOneSidedMegaKernelBackend,
    _frontend,
)
from .config import (
    KERNEL_NAME,
    Sm107_Mxfp8_Mxfp4_Bf16_NVLinkOneSided_MegaMoeConfig,
)


@register_mega_kernel(KERNEL_NAME)
class Sm107Mxfp8Mxfp4NVLinkOneSidedMegaKernelBackend(
    Sm103Mxfp8Mxfp4NVLinkOneSidedMegaKernelBackend
):
    supported_capabilities = ((10, 7),)
    supported_devices = "sm_107 (Rubin)"

    def __init__(
        self, config: Sm107_Mxfp8_Mxfp4_Bf16_NVLinkOneSided_MegaMoeConfig
    ) -> None:
        super().__init__(config)

    @classmethod
    def kernel_name(cls) -> str:
        return KERNEL_NAME

    @staticmethod
    def _engine_config_type() -> type:
        return _frontend().Sm107GenphaseMoeConfig
