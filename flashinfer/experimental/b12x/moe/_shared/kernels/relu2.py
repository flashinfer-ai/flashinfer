"""ReLU2 wrappers for the activation-specialized fused MoE backends."""

from __future__ import annotations

from typing import Tuple

from b12x.moe._shared.kernels.dynamic import (
    MoEDynamicKernelBackend,
)
from b12x.moe._shared.kernels.micro import (
    MoEMicroKernelBackend,
)


class MoEMicroKernelRelu2(MoEMicroKernelBackend):
    def __init__(
        self,
        sf_vec_size: int,
        mma_tiler_mn: Tuple[int, int],
        output_tile_count_n: int,
        *,
        fast_math: bool = False,
        share_input_across_experts: bool = False,
        share_expert_scales: bool = False,
        single_token: bool = False,
        dynamic_down_scale: bool = False,
        a8_mx_mode: bool = False,
        scale_format: str = "e4m3_k16",
        e8m0_scale_layout: str = "packed",
        weight_layout: str = "modelopt",
        _native_packed_m1: bool = False,
    ):
        super().__init__(
            sf_vec_size,
            mma_tiler_mn,
            output_tile_count_n,
            fast_math=fast_math,
            activation="relu2",
            share_input_across_experts=share_input_across_experts,
            share_expert_scales=share_expert_scales,
            single_token=single_token,
            dynamic_down_scale=dynamic_down_scale,
            a8_mx_mode=a8_mx_mode,
            scale_format=scale_format,
            e8m0_scale_layout=e8m0_scale_layout,
            weight_layout=weight_layout,
            _native_packed_m1=_native_packed_m1,
        )

    @classmethod
    def is_supported(
        cls,
        m: int,
        k: int,
        n: int,
        num_topk: int,
        weight_E: int,
    ) -> bool:
        return super().is_supported(m, k, n, num_topk, weight_E)


class MoEDynamicKernelRelu2(MoEDynamicKernelBackend):
    def __init__(
        self,
        sf_vec_size: int,
        mma_tiler_mn: Tuple[int, int],
        *,
        fast_math: bool = False,
        dynamic_down_scale: bool = False,
        share_input_across_experts: bool = False,
        deterministic_output: bool = False,
        num_topk: int = 1,
        swap_ab: bool = False,
        separate_w13_halves: bool = False,
        quant_recipe: str = "nvfp4",
        nrv2: bool = False,
        nrv2_w2_g64: bool = False,
        nrv2_i_tail: bool = False,
        nrv_w2s: bool = False,
        fp32_atomic_output: bool = False,
        w4a8_repacked: bool = False,
        direct_routing: bool = False,
        work_source: str = "materialized_queue",
        materialize_intermediate: bool = False,
        mxfp6_fmt_a: str | None = None,
        mxfp6_fmt_b: str | None = None,
    ):
        super().__init__(
            sf_vec_size,
            mma_tiler_mn,
            fast_math=fast_math,
            activation="relu2",
            dynamic_down_scale=dynamic_down_scale,
            share_input_across_experts=share_input_across_experts,
            deterministic_output=deterministic_output,
            num_topk=num_topk,
            swap_ab=swap_ab,
            separate_w13_halves=separate_w13_halves,
            quant_recipe=quant_recipe,
            nrv2=nrv2,
            nrv2_w2_g64=nrv2_w2_g64,
            nrv2_i_tail=nrv2_i_tail,
            nrv_w2s=nrv_w2s,
            fp32_atomic_output=fp32_atomic_output,
            w4a8_repacked=w4a8_repacked,
            direct_routing=direct_routing,
            work_source=work_source,
            materialize_intermediate=materialize_intermediate,
            mxfp6_fmt_a=mxfp6_fmt_a,
            mxfp6_fmt_b=mxfp6_fmt_b,
        )


__all__ = [
    "MoEDynamicKernelRelu2",
    "MoEMicroKernelRelu2",
]
