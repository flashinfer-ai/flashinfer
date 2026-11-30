"""GenPhase entry point; one independently owned source fork for SM100/103 and SM107."""

from .kernel_src.blackwell.inference.mega.block_scaled_swap_ab_mega_moe_kernel_gen_specialized import (
    BlockScaledSwapAbGenphaseMoeKernel as BlackwellInferenceGenphaseMegaMoE,
)

__all__ = ["BlackwellInferenceGenphaseMegaMoE"]
