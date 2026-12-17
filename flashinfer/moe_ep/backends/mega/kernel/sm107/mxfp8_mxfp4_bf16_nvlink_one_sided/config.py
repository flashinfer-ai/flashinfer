"""User-facing config for the SM107 MXFP8 x MXFP4 NVLinkOneSided MegaMoE kernel."""

from __future__ import annotations

from dataclasses import dataclass

from ...sm103.mxfp8_mxfp4_bf16_nvlink_one_sided.config import (
    Sm103_Mxfp8_Mxfp4_Bf16_NVLinkOneSided_MegaMoeConfig,
)

KERNEL_NAME = "sm107_mxfp8_mxfp4_bf16_nvlink_one_sided"


@dataclass
class Sm107_Mxfp8_Mxfp4_Bf16_NVLinkOneSided_MegaMoeConfig(
    Sm103_Mxfp8_Mxfp4_Bf16_NVLinkOneSided_MegaMoeConfig
):
    """Rubin MegaMoE: MXFP8 E4M3 activations x MXFP4 E2M1 weights, BF16 output.

    Runs on SM107 (GR100) devices. The same engine, fields and defaults as
    :class:`Sm103_Mxfp8_Mxfp4_Bf16_NVLinkOneSided_MegaMoeConfig`:
    ``sync_protocol`` selects the protocols, ``activation`` runs SwiGLU or
    SiTU, and ``shared_expert="fp8_in_kernel"`` fuses an MXFP8 E4M3 shared
    expert (SwiGLU only) as there. Its MMAs take Rubin's doubled instruction K
    on the routed weights packed in shared memory as they are stored.
    """

    kernel_name: str = KERNEL_NAME
