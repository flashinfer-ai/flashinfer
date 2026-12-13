# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""CuTe-DSL fused MoE below SM100 (SM80 to SM90): the SM80 body of ``cute_dsl_fused_moe``.

``cute_dsl_fused_moe`` delegates here on these architectures; the SM80 W4A16 MoE itself lives in
``w4a16_moe_sm80``.
"""

import torch

from ...quantization.nvfp4_quantization_utils import _UNSET, resolve_nvfp4_4over6
from ...tllm_enums import ActivationType
from ...utils import check_shape_dtype_device
from .fused_moe import _check_gemm2_input_scale
from .moe_utils import (
    normalize_cute_dsl_moe_activation_type,
    validate_cute_dsl_moe_clamped_relu2_config,
    validate_cute_dsl_moe_situ_config,
    validate_pre_fc2_routing,
)


def sm8x_cute_dsl_fused_moe_nvfp4(a):
    activation_type = a["activation_type"]
    clamped_relu2_limit = a["clamped_relu2_limit"]
    fc2_input_scale = a["fc2_input_scale"]
    local_expert_offset = a["local_expert_offset"]
    localized_weights = a["localized_weights"]
    moe_output = a["moe_output"]
    num_experts = a["num_experts"]
    num_local_experts = a["num_local_experts"]
    nvfp4_4over6 = a["nvfp4_4over6"]
    output_dtype = a["output_dtype"]
    per_token_scale = a["per_token_scale"]
    quant_mode = a["quant_mode"]
    routing_weights_before_fc2 = a["routing_weights_before_fc2"]
    situ_beta = a["situ_beta"]
    situ_linear_beta = a["situ_linear_beta"]
    swap_ab = a["swap_ab"]
    swiglu_alpha = a["swiglu_alpha"]
    swiglu_beta = a["swiglu_beta"]
    swiglu_limit = a["swiglu_limit"]
    tactic = a["tactic"]
    token_final_scales = a["token_final_scales"]
    token_selected_experts = a["token_selected_experts"]
    top_k = a["top_k"]
    w1_alpha = a["w1_alpha"]
    w1_weight_sf = a["w1_weight_sf"]
    w2_alpha = a["w2_alpha"]
    w2_weight = a["w2_weight"]
    w2_weight_sf = a["w2_weight_sf"]
    x = a["x"]
    x_sf = a["x_sf"]
    # Below SM100 W4A4, W4A16 and W4A8 run on packed weights (prepare_sm80_nvfp4_weights;
    # W4A8 prepare_sm80_mxfp4_weights, their global scales in the alphas), which hold
    # the weights too, in the weight-scale slots: the weights give only shapes.
    # localized_* (per-domain copies of these weights) only steer the SM100 kernels.
    if swap_ab:  # SM100 and SM103 only, as SM100's check below
        from ..prepare import _cute_dsl_gated_weight_group_size

        _cute_dsl_gated_weight_group_size(x.device, swap_ab)
    activation, gated = normalize_cute_dsl_moe_activation_type(activation_type)
    validate_cute_dsl_moe_clamped_relu2_config(
        activation, clamped_relu2_limit, x.device
    )
    validate_cute_dsl_moe_situ_config(activation, situ_beta, situ_linear_beta)
    w4a4, pt = quant_mode == "w4a4", per_token_scale is not None
    w4a8 = quant_mode == "w4a8"  # MXFP8 x, GEMM2's input MXFP8 as on SM100
    validate_pre_fc2_routing(
        routing_weights_before_fc2, quant_mode, activation, output_dtype, swap_ab,
        per_token_scale=pt, localized_weights=localized_weights is not None,
    )  # fmt: skip
    x16 = (torch.bfloat16, torch.float16)
    if quant_mode == "w4a16" and (x_sf is not None or fc2_input_scale is not None):
        raise ValueError(  # as on SM100
            "x_sf, fc2_input_scale, and per_token_scale must be None "
            "when quant_mode='w4a16'"
        )
    if (
        quant_mode not in ("w4a4", "w4a16", "w4a8")
        or (x.dtype in x16) == (w4a4 or w4a8)
        or output_dtype not in x16
        or (quant_mode == "w4a16" and x.dtype != output_dtype)
        or (x_sf is None or fc2_input_scale is None) == w4a4
        or (w4a8 and (x.dtype != torch.float8_e4m3fn or x_sf is None))
        or (w4a8 and x_sf.dtype != torch.uint8)
        or (w4a8 and x_sf.shape != (len(x), x.shape[1] // 32))  # as on SM100
        or (w4a4 and x.dtype != torch.uint8)
        or (w4a4 and x_sf.dtype not in (torch.float8_e4m3fn, torch.uint8))
        or (pt and not w4a4)
    ):
        raise NotImplementedError(
            "Below SM100 CuTe-DSL MoE runs W4A4, W4A16 and W4A8 on packed weights: BF16 or FP16 "
            "output (the W4A16 input of that type), per token with W4A4."
        )
    if w4a8 and output_dtype is not torch.bfloat16:  # as on SM100
        raise ValueError("MXFP8 activations support only torch.bfloat16 output")
    if w4a8 and token_final_scales.dtype is not torch.float32:  # as on SM100
        raise TypeError("W4A8 token_final_scales must have dtype torch.float32")
    nvfp4_4over6_config = (
        resolve_nvfp4_4over6(nvfp4_4over6) if pt else None
    )  # as on SM100
    if pt and nvfp4_4over6 is not _UNSET:
        _check_gemm2_input_scale(fc2_input_scale, nvfp4_4over6_config)
    from ..w4a16_moe_sm80 import _sm80_moe

    shape = (x.shape[0], w2_weight.shape[1])
    if moe_output is None:
        moe_output = x.new_empty(shape, dtype=output_dtype)
    else:
        check_shape_dtype_device(
            moe_output, shape, output_dtype, x.device, "moe_output"
        )
    ids = token_selected_experts
    if ids.shape[1:] != (top_k,):  # the rows and weights: the SM80 kernels' checks
        raise ValueError("token_selected_experts must be [num_tokens, top_k].")
    if local_expert_offset:  # local ids; the other ranks' are skipped
        ids = ids - local_expert_offset
    local = num_experts if num_local_experts is None else num_local_experts
    if {w1_weight_sf.shape[0], w2_weight_sf.shape[0]} != {local}:  # as on SM100
        raise ValueError("num_local_experts must match the expert weights")
    inputs = [x, ids, token_final_scales, w1_weight_sf, w1_alpha]
    inputs += [w2_weight_sf, w2_alpha, moe_output]
    if w4a4:  # per token GEMM2 quantizes its rows under fc2_input_scale
        if x_sf.numel() != x.shape[0] * (x.shape[1] // 8):
            raise ValueError(
                "Below SM100 W4A4 x_sf must be linear: [num_tokens, K / 16] E4M3 scales."
            )
        x_sf = x_sf.view(torch.uint8).reshape(x.shape[0], x.shape[1] // 8)
        inputs[0] = x.view(torch.uint8)
        inputs += [x_sf] + ([None, fc2_input_scale] if pt else [fc2_input_scale, None])
        inputs += [None, per_token_scale]
    elif w4a8:  # its E8M0 scales [tokens, K / 32]
        inputs[0] = x.view(torch.uint8)
        inputs += [x_sf, None, None]  # uint8 [tokens, K / 32], checked above
    from ..w4a16_moe_sm80 import _Sm80EpilogueExt

    situ, inf = situ_beta is not None, float("inf")
    rw = token_final_scales if routing_weights_before_fc2 else None
    if rw is not None:  # GEMM1 weights its rows, the top-k sum adds them
        inputs[2] = torch.ones_like(rw)
    ext = _Sm80EpilogueExt(
        ActivationType.Situ if situ else activation,
        (None, None, clamped_relu2_limit),
        (situ_beta, situ_linear_beta or inf, inf)
        if situ
        else (1.0, 0.0, inf)  # GeGLU-tanh reads none of them, as on SM100
        if activation == ActivationType.GegluTanh
        else (swiglu_alpha, swiglu_beta, swiglu_limit),
        rw=rw,
        x_fmt=int(w4a8),
        fq=int(w4a8),
    )
    inter = w2_weight.shape[2] * 2
    return _sm80_moe(
        inputs,
        inter,
        gated,
        8192,
        tactic,
        nvfp4_4over6_config=nvfp4_4over6_config,
        ext=ext,
    )
