# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""cuDNN Frost MoE on SM8x (SM80 to SM89): the CUTLASS runners the Frost adapters attach.

Frost has no source for these devices, so ``FrostRunnerMixin._attach_sm8x`` builds one of the
runners below and the adapter's validated view runs through that runner's SM8x pipeline.
"""

import dataclasses

import torch

from ...runners import CutlassMxfp8Mxfp4Runner, CutlassMxfp8Runner, CutlassNvfp4Runner


class Sm8xFrostNvfp4Runner(CutlassNvfp4Runner):
    """CUTLASS's SM8x NVFP4 pipeline with Frost's quantization contract: linear
    activation scales (Frost unswizzles a swizzled pack before handing it over),
    the activation on GEMM1's float32 output and a plain NVFP4 intermediate, as
    Frost's own kernels produce."""

    @staticmethod
    def _sm8x_body_class():
        from ...grouped_gemm_runners_sm8x import Sm8xFrostGroupedGemmNvfp4Runner

        return Sm8xFrostGroupedGemmNvfp4Runner

    def __init__(self, config, device):
        quant = dataclasses.replace(
            config.quant, swizzled_scale_factors=None, nvfp4_4over6=None
        )
        super().__init__(dataclasses.replace(config, quant=quant), device)


class Sm8xFrostMxfp8Runner(CutlassMxfp8Runner):
    """CUTLASS's SM8x MXFP8 pipeline with the activation on GEMM1's float32
    output, as Frost's own kernels run it."""

    @staticmethod
    def _sm8x_body_class():
        from ...grouped_gemm_runners_sm8x import Sm8xFrostGroupedGemmMxfp8Runner

        return Sm8xFrostGroupedGemmMxfp8Runner


class Sm8xFrostMxfp8Mxfp4Runner(CutlassMxfp8Mxfp4Runner):
    """CUTLASS's SM8x MXFP8 × MXFP4 pipeline with Frost's per-expert input scales."""

    @staticmethod
    def _sm8x_body_class():
        from ...grouped_gemm_runners_sm8x import Sm8xFrostGroupedGemmMxfp8Mxfp4Runner

        return Sm8xFrostGroupedGemmMxfp8Mxfp4Runner


def sm8x_pack_nvfp4(a):
    a1 = a["a1"]
    a2 = a["a2"]
    act = a["act"]
    e = a["e"]
    h = a["h"]
    i = a["i"]
    mult = a["mult"]
    self = a["self"]
    sf1 = a["sf1"]
    swizzled = a["swizzled"]
    t = a["t"]
    view = a["view"]
    xsf = a["xsf"]
    if swizzled:
        from ....gemm.fp4_dense_sm8x import _unswizzle

        act = dataclasses.replace(
            act,
            hidden_states_scale=_unswizzle(xsf.view(torch.uint8), t, h // 16),
        )
    # Frost's activation globals are scalars; CUTLASS takes a 0-d global or
    # one per local expert.
    view = dict(
        view,
        fc1_act_global_scale=a1.reshape(()),
        fc2_act_global_scale=a2.reshape(()),
    )
    split = tuple(sf1.shape) == (mult, e, i, h // 16)
    return self._pack_sm8x(act, view, "cutlass_nvfp4", split, "fc1_weight_block_scale")
