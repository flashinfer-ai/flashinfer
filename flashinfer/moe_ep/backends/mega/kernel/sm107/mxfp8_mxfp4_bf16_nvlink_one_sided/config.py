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
    ``sync_protocol`` selects the protocols and ``activation`` runs SwiGLU or
    SiTU as there. Its MMAs take Rubin's doubled instruction K on the weights
    packed in shared memory as they are stored. ``shared_expert`` is not
    available: it runs on SM100 and SM103 only.
    """

    kernel_name: str = KERNEL_NAME

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.shared_expert is not None:
            raise ValueError(
                f"{KERNEL_NAME} has no shared expert; shared_expert runs on SM100 and SM103 only"
            )
