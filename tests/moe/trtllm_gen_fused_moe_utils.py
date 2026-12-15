"""
Copyright (c) 2025 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

import itertools
import math
import pytest
from abc import ABC, abstractmethod
from enum import Enum
from typing import Dict, Optional, Union
import torch
from cuda.bindings import runtime
from _pytest.mark.structures import ParameterSet
from torch.nn import functional as F

from flashinfer import (
    ActivationType,
    RoutingMethodType,
    e2m1_and_ufp8sf_scale_to_float,
    fp4_quantize,
    mxfp8_dequantize_host,
    mxfp8_quantize,
    reorder_rows_for_gated_act_gemm,
    shuffle_matrix_a,
    shuffle_matrix_sf_a,
)
from flashinfer.autotuner import autotune
from flashinfer.fp4_quantization import block_scale_interleave
from flashinfer.fused_moe import (
    WeightLayout,
    bgmv_moe_gemm1_lora_delta,
    convert_to_block_layout,
    prims_ts_bf16_moe,
    prims_ts_fp8_block_scale_moe,
    prims_ts_fp8_block_scale_routed_moe,
    prims_ts_fp8_per_tensor_scale_moe,
    prims_ts_fp4_block_scale_moe,
    trtllm_fp4_block_scale_moe,
    trtllm_fp4_block_scale_routed_moe,
    trtllm_fp8_block_scale_moe,
    trtllm_fp8_block_scale_routed_moe,
    trtllm_fp8_per_channel_scale_moe,
    trtllm_fp8_per_tensor_scale_moe,
    trtllm_bf16_moe,
    trtllm_bf16_routed_moe,
    trtllm_mxint4_block_scale_moe,
    trtllm_mxint4_block_scale_routed_moe,
)
from flashinfer.fused_moe.core import (
    get_w2_permute_indices_with_cache,
    _maybe_get_cached_w3_w1_permute_indices,
    Fp8QuantizationType,
)
from tests.infra.test_helpers.parametrize import parametrize_product

from .utils import is_gated_activation, skip_checks, static_skip_reason, QuantMode


# Max num tokens to tune for trtllm-gen fused moe
TUNE_MAX_NUM_TOKENS = 4096


class MoeGemmBackend(Enum):
    TRTLLM = "trtllm"
    PRIMS_TS = "prims_ts"


def _weight_layout_or_major_k(weight_processing):
    # Main's valid-dims tests pass None; that means default TRT-LLM MajorK.
    if not weight_processing:
        return WeightLayout.MajorK
    return weight_processing.get("layout", WeightLayout.MajorK)


def _default_block_major_k_bytes_for_prims_ts(args, weight_processing, quant_mode):
    if _weight_layout_or_major_k(weight_processing) != WeightLayout.BlockMajorK:
        return 128, 128
    if weight_processing.get("moe_gemm_backend") != MoeGemmBackend.PRIMS_TS:
        return 128, 128

    from flashinfer.prims_ts.moe.config_mapper import (
        map_trtllm_bf16_moe_tactic,
        map_trtllm_deepseek_fp8_moe_tactic,
        map_trtllm_fp8_per_tensor_moe_tactic,
        map_trtllm_mxfp4_bf16_moe_tactic,
        map_trtllm_mxfp4_mxfp8_moe_tactic,
        map_trtllm_mxfp8_mxfp8_moe_tactic,
        map_trtllm_nvfp4_moe_tactic,
    )

    common = {
        "num_tokens": int(args.num_tokens),
        "top_k": int(args.top_k),
        "num_local_experts": int(args.num_experts),
        "weight_layout": int(WeightLayout.BlockMajorK),
        "enable_pdl": bool(weight_processing.get("enable_pdl", False)),
    }
    common_with_activation = {
        **common,
        "activation_type": int(args.activation_type),
        "fc1_has_bias": args.gemm1_bias is not None,
        "fc2_has_bias": args.gemm2_bias is not None,
    }

    if quant_mode == QuantMode.BF16:
        pair = map_trtllm_bf16_moe_tactic([-1, -1], **common_with_activation)
    elif quant_mode == QuantMode.FP4_NVFP4_NVFP4:
        pair = map_trtllm_nvfp4_moe_tactic(
            [-1, -1],
            **common_with_activation,
            use_per_token_sf_b=False,
            per_token_sf_dtype=1,
        )
    elif quant_mode == QuantMode.FP4_MXFP4_MXFP8:
        pair = map_trtllm_mxfp4_mxfp8_moe_tactic([-1, -1], **common_with_activation)
    elif quant_mode == QuantMode.FP4_MXFP4_Bf16:
        pair = map_trtllm_mxfp4_bf16_moe_tactic([-1, -1], **common_with_activation)
    elif quant_mode == QuantMode.FP8_PER_TENSOR:
        pair = map_trtllm_fp8_per_tensor_moe_tactic(
            [-1, -1],
            **common_with_activation,
            fc1_use_per_token_sf_a=False,
            fc2_use_per_token_sf_a=False,
            use_per_token_sf_b=False,
            per_token_sf_dtype=1,
        )
    elif quant_mode == QuantMode.FP8_BLOCK_SCALE_DEEPSEEK:
        pair = map_trtllm_deepseek_fp8_moe_tactic([-1, -1], **common)
    elif quant_mode == QuantMode.FP8_BLOCK_SCALE_MXFP8:
        pair = map_trtllm_mxfp8_mxfp8_moe_tactic([-1, -1], **common_with_activation)
    else:
        return 128, 128

    return (
        int(pair.fc1.cfg.build().block_major_k_bytes),
        int(pair.fc2.cfg.build().block_major_k_bytes),
    )


def check_cuda(err):
    """Unified CUDA error checking function used throughout the file."""
    if err != runtime.cudaError_t.cudaSuccess:
        error_name = runtime.cudaGetErrorName(err)
        error_string = runtime.cudaGetErrorString(err)
        raise RuntimeError(f"CUDA error: {error_name[1]}: {error_string[1]}")


def pack_topk_for_routed_moe(
    topk_indices: torch.Tensor, topk_weights: torch.Tensor
) -> torch.Tensor:
    """Pack per-token expert ids and bf16 weights into the int32 ``topk_ids`` format
    consumed by the trtllm-gen routed MoE entry points: ``(expert_id << 16) |
    (weight_bf16.view(int16))``."""
    assert topk_indices.shape == topk_weights.shape, (
        "topk_indices and topk_weights must have the same shape."
    )
    return (topk_indices.to(torch.int32) << 16) | topk_weights.to(torch.bfloat16).view(
        torch.int16
    ).to(torch.int32)


class CUDAGraphMoE:
    """
    Simple CUDA Graph wrapper for MoE operations.

    The graph captures tensor references and automatically updates them during execution.

    Three core methods: capture(), launch(), cleanup()

    Usage:
        cuda_graph = CUDAGraphMoE(moe_impl, static_data, **config)
        cuda_graph.capture(hidden_states_sample, expert_logits=logits, routing_bias=bias)
        output = cuda_graph.launch(new_hidden_states)  # Repeat as needed
        cuda_graph.cleanup()
    """

    def __init__(self, moe_impl, static_data, **config):
        self.moe_impl = moe_impl
        self.static_data = static_data
        self.config = config
        self.enable_autotune = config.get("enable_autotune", True)
        self.autotune_tuning_buckets = config.get("autotune_tuning_buckets")
        self.graph = None
        self.graph_exec = None
        self.stream = None
        self.input_tensor = None
        self.output_tensor = None
        self.is_captured = False

    def capture(self, hidden_states_sample, **runtime_args):
        """Capture CUDA graph with the given sample input."""
        if self.is_captured:
            raise RuntimeError(
                "Graph already captured. Call cleanup() first to re-capture."
            )
        if not isinstance(self.moe_impl, FP4Moe):
            raise NotImplementedError(
                f"CUDA graph capture not yet implemented for {type(self.moe_impl)}"
            )

        # Create stream
        err, self.stream = runtime.cudaStreamCreate()
        check_cuda(err)

        # Get the raw stream pointer for PyTorch
        stream_ptr = int(self.stream)
        torch_stream = torch.cuda.ExternalStream(stream_ptr)

        # Store input tensor reference (will be updated in place during launch)
        self.input_tensor = hidden_states_sample.clone()

        # Warmup
        with (
            torch.cuda.stream(torch_stream),
            autotune(self.enable_autotune, tuning_buckets=self.autotune_tuning_buckets),
        ):
            for _ in range(1):
                self._run_moe_computation(runtime_args)

        # Synchronize our stream after warmup
        err = runtime.cudaStreamSynchronize(self.stream)[0]
        check_cuda(err)

        # Begin capture
        err, self.graph = runtime.cudaGraphCreate(0)
        check_cuda(err)
        err = runtime.cudaStreamBeginCapture(
            self.stream, runtime.cudaStreamCaptureMode.cudaStreamCaptureModeGlobal
        )[0]
        check_cuda(err)

        try:
            # Capture computation on our stream
            with torch.cuda.stream(torch_stream):
                self.output_tensor = self._run_moe_computation(runtime_args)
            err, self.graph = runtime.cudaStreamEndCapture(self.stream)
            check_cuda(err)
            err, self.graph_exec = runtime.cudaGraphInstantiate(self.graph, 0)
            check_cuda(err)
            self.is_captured = True
        except Exception as e:
            self.cleanup()
            raise RuntimeError(f"CUDA graph capture failed: {e}") from e

    def launch(self, hidden_states_new):
        """Launch captured CUDA graph with new input."""
        if not self.is_captured:
            raise RuntimeError("Graph not captured. Call capture() first.")

        # Update input tensor in place
        self.input_tensor.copy_(hidden_states_new)

        # Launch graph
        err = runtime.cudaGraphLaunch(self.graph_exec, self.stream)[0]
        check_cuda(err)
        err = runtime.cudaStreamSynchronize(self.stream)[0]
        check_cuda(err)

        # Return output tensor (automatically updated by graph execution)
        return self.output_tensor

    def cleanup(self):
        """Clean up all CUDA graph resources."""
        if self.graph_exec is not None:
            err = runtime.cudaGraphExecDestroy(self.graph_exec)[0]
            check_cuda(err)
            self.graph_exec = None
        if self.graph is not None:
            err = runtime.cudaGraphDestroy(self.graph)[0]
            check_cuda(err)
            self.graph = None
        if self.stream is not None:
            err = runtime.cudaStreamDestroy(self.stream)[0]
            check_cuda(err)
            self.stream = None
        self.input_tensor = None
        self.output_tensor = None
        self.is_captured = False

    def _run_moe_computation(self, runtime_args):
        """Run the MoE computation."""
        input_quantized = self.moe_impl.quantize_inputs(
            self.input_tensor,
            self.config["hidden_states_scale_global"],
            is_swizzling=False,
        )

        moe_op = self.config.get("moe_op", trtllm_fp4_block_scale_moe)
        op_kwargs = {
            "routing_logits": runtime_args["expert_logits"],
            "routing_bias": runtime_args["routing_bias"],
            "hidden_states": input_quantized["hidden_states"],
            "hidden_states_scale": input_quantized["hidden_states_scale"],
            "gemm1_weights": self.static_data["gemm1_weights_fp4_shuffled"],
            "gemm1_weights_scale": self.static_data["gemm1_scales_fp4_shuffled"],
            "gemm1_bias": self.config["gemm1_bias"],
            "gemm1_alpha": self.config.get("gemm1_alpha"),
            "gemm1_beta": self.config.get("gemm1_beta"),
            "gemm1_clamp_limit": self.config.get("gemm1_clamp_limit"),
            "gemm2_weights": self.static_data["gemm2_weights_fp4_shuffled"],
            "gemm2_weights_scale": self.static_data["gemm2_scales_fp4_shuffled"],
            "gemm2_bias": self.config["gemm2_bias"],
            "output1_scale_scalar": self.static_data["scale_c_fc1"],
            "output1_scale_gate_scalar": self.static_data["scale_gate_fc1"],
            "output2_scale_scalar": self.static_data["scale_c_fc2"],
            "num_experts": self.config["num_experts"],
            "top_k": self.config["top_k"],
            "n_group": self.config["n_groups"],
            "topk_group": self.config["top_k_groups"],
            "intermediate_size": self.config["intermediate_size"],
            "local_expert_offset": 0,
            "local_num_experts": self.config["num_experts"],
            "routed_scaling_factor": self.config["routed_scaling"],
            "routing_method_type": self.config["routing_method_type"],
            "activation_type": self.config["activation_type"],
            "do_finalize": True,
            "tune_max_num_tokens": self.config.get(
                "tune_max_num_tokens", TUNE_MAX_NUM_TOKENS
            ),
            "norm_topk_prob": self.config.get("norm_topk_prob", True),
            "num_fused_shared_experts": self.config.get("num_fused_shared_experts")
            or None,
        }
        if self.config.get("moe_gemm_backend") == MoeGemmBackend.PRIMS_TS:
            op_kwargs["weight_layout"] = self.config.get(
                "weight_layout", WeightLayout.MajorK
            )
        output = moe_op(**op_kwargs)
        return output  # Extract tensor from tuple


# ====================================================================================
# Abstract Base Class for MoE Implementations
# ====================================================================================


class Moe(ABC):
    """Abstract base class for MoE implementations."""

    def __init__(self):
        self.name = self.__class__.__name__

    @property
    @abstractmethod
    def quant_mode(self) -> QuantMode:
        """Get the quantization mode of this MoE implementation."""
        pass

    @abstractmethod
    def quantize_weights(self, gemm1_weights, gemm2_weights, hidden_states_sample):
        """Quantize static weights and compute global scale factors (done offline)."""
        pass

    @abstractmethod
    def quantize_inputs(self, hidden_states, hidden_states_scale_global):
        """Quantize dynamic inputs/hidden states using pre-computed global scale (done at runtime)."""
        pass

    @abstractmethod
    def prepare_static_weights_for_kernel(
        self,
        args_dequant,
        args,
        gemm1_weights_orig,
        gemm2_weights_orig,
        hidden_size,
        intermediate_size,
        num_experts,
        weight_processing,
    ):
        """
        Prepare quantized weights for kernel (done offline with weights).

        Args:
            args_dequant: Contains c_global_sf and other dequantization parameters
            args: Contains already quantized weights (gemm1_weights, gemm2_weights) and scales
            gemm1_weights_orig: Original unquantized FC1 weights (used by FP4 for re-quantization)
            gemm2_weights_orig: Original unquantized FC2 weights (used by FP4 for re-quantization)

        Note:
            - FP4 implementations use both original weights (for linear layout quantization)
              and args.gemm*_weights (for swizzled layout)
            - FP8 implementations typically only use args.gemm*_weights (already quantized)
        """
        pass

    @abstractmethod
    def call_moe(
        self, static_data, hidden_states_orig, hidden_states_scale_global, **kwargs
    ):
        """Call MoE with runtime input quantization + kernel execution (done at runtime)."""
        pass

    @abstractmethod
    def compute_reference(self, args):
        """Compute reference output using dequantized operations."""
        pass

    def compute_production(self, args_dequant, args, **kwargs):
        """Unified actual computation that delegates to implementation-specific methods."""
        return _compute_moe_actual_unified(self, args_dequant, args, **kwargs)

    def check_intermediate_output(self, raw_kernel_output, reference_args):
        """Validate the kernel's exposed post-activation FC1 output.

        This base implementation checks only the shape. Quant-specific subclasses may override
        to add a numerical comparison in their own block-scale format.

        ``reference_args`` is the dequantized-reference args object that carries ``intermediate_size``,
        the reference ``activation_output``, and ``permute_info``).
        """
        assert isinstance(raw_kernel_output, list) and len(raw_kernel_output) >= 3, (
            f"Expected the kernel to return [output, "
            f"expanded_idx_to_permuted_idx, gemm1_output]; got "
            f"{type(raw_kernel_output).__name__} of length "
            f"{len(raw_kernel_output) if isinstance(raw_kernel_output, list) else 'n/a'}"
        )
        intermediate = raw_kernel_output[2]
        assert intermediate.shape[-1] == reference_args.intermediate_size, (
            f"Expected the post-activation FC1 output to have last-dim "
            f"{reference_args.intermediate_size}; got shape "
            f"{tuple(intermediate.shape)}. The kernel may have returned the "
            f"pre-activation gemm1_output buffer (shape [M, 2*intermediate_size]) "
            f"instead of the post-activation activation_output buffer."
        )

    @abstractmethod
    def get_tolerances(self):
        """Get accuracy tolerances for this quantization mode."""
        pass

    def __str__(self):
        return self.name


# ====================================================================================
# FP4 Quantization Implementation
# ====================================================================================


class FP4Moe(Moe):
    """
    FP4 NvFP4 / MxFP4 MoE implementation with block scaling.
    Args:
        is_mxfp4: Whether to use MxFP4 or NvFP4 weight quantization
            If True, the activation is quantized to MxFP8, else the activation is quantized to NvFP4
    """

    def __init__(self, quant_mode: QuantMode):
        super().__init__()
        self._quant_mode = quant_mode
        self.is_mxfp4 = (
            quant_mode == QuantMode.FP4_MXFP4_MXFP8
            or quant_mode == QuantMode.FP4_MXFP4_Bf16
        )
        self.sf_vec_size = 32 if self.is_mxfp4 else 16

    @property
    def quant_mode(self) -> QuantMode:
        return self._quant_mode

    def quantize_weights(self, gemm1_weights, gemm2_weights, hidden_states_sample):
        """Quantize weights to FP4 format and compute global scale factors."""
        num_experts = gemm1_weights.shape[0]
        # Compute global scale factor for hidden states (offline calibration)
        if self.quant_mode == QuantMode.FP4_NVFP4_NVFP4:
            # nvfp4 hidden states
            hidden_states_scale_global = calculate_fp4_global_scale_factor(
                hidden_states_sample,
                False,
            )
        else:
            # mxfp8 / bf16 hidden states
            hidden_states_scale_global = 1.0

        # Quantize the weights for FC1
        gemm1_weights_fp4_bytes, gemm1_scales_fp4_bytes, gemm1_scales_global = (
            quant_fp4_batches(gemm1_weights, num_experts, self.is_mxfp4, True)
        )

        # Quantize the weights for FC2
        gemm2_weights_fp4_bytes, gemm2_scales_fp4_bytes, gemm2_scales_global = (
            quant_fp4_batches(gemm2_weights, num_experts, self.is_mxfp4, True)
        )

        return {
            "hidden_states_scale_global": hidden_states_scale_global,
            "gemm1_weights": gemm1_weights_fp4_bytes,
            "gemm1_scales": gemm1_scales_fp4_bytes,
            "gemm1_scales_global": gemm1_scales_global,
            "gemm2_weights": gemm2_weights_fp4_bytes,
            "gemm2_scales": gemm2_scales_fp4_bytes,
            "gemm2_scales_global": gemm2_scales_global,
        }

    def quantize_inputs(
        self, hidden_states, hidden_states_scale_global, is_swizzling=True
    ):
        if self.quant_mode == QuantMode.FP4_MXFP4_MXFP8:
            """Quantize hidden states to MxFP8 format."""
            hidden_states_quant, hidden_states_scale = mxfp8_quantize(
                hidden_states, is_swizzling
            )
            hidden_states_scale = hidden_states_scale.view(torch.float8_e4m3fn)
            if not is_swizzling:
                hidden_states_scale = hidden_states_scale.reshape(
                    *hidden_states.shape[:-1], -1
                )
            return {
                "hidden_states": hidden_states_quant,
                "hidden_states_scale": hidden_states_scale,
            }
        elif self.quant_mode == QuantMode.FP4_NVFP4_NVFP4:
            """Quantize hidden states to NvFP4 format using pre-computed global scale."""
            (
                hidden_states_fp4_bytes,
                hidden_states_scale_fp4_bytes,
                _,
            ) = quant_fp4(
                hidden_states, hidden_states_scale_global, False, is_swizzling
            )
            hidden_states_scale_fp4_bytes = hidden_states_scale_fp4_bytes.view(
                torch.float8_e4m3fn
            ).reshape(*hidden_states.shape[:-1], -1)

            return {
                "hidden_states": hidden_states_fp4_bytes,
                "hidden_states_scale": hidden_states_scale_fp4_bytes,
            }
        else:  # bf16
            return {
                "hidden_states": hidden_states.to(torch.bfloat16),
                "hidden_states_scale": None,
            }

    def prepare_static_weights_for_kernel(
        self,
        args_dequant,
        args,
        gemm1_weights_orig,
        gemm2_weights_orig,
        hidden_size,
        intermediate_size,
        num_experts,
        weight_processing,
    ):
        """Prepare quantized weights for kernel (done offline with weights)."""
        use_ue8m0 = self.is_mxfp4
        epilogue_tile_m = 128  # FIXME: this depends on the kernel internals

        # Quantize weights with linear layout for kernels
        _, gemm1_scales_linear_fp4_bytes, _ = quant_fp4_batches(
            gemm1_weights_orig, num_experts, use_ue8m0, False
        )
        _, gemm2_scales_linear_fp4_bytes, _ = quant_fp4_batches(
            gemm2_weights_orig, num_experts, use_ue8m0, False
        )

        # Convert quantized weights to proper formats
        intermediate_size_factor = 2 if is_gated_activation(args.activation_type) else 1
        gemm1_weights_fp4 = args.gemm1_weights.view(torch.float8_e4m3fn).reshape(
            num_experts, intermediate_size_factor * intermediate_size, hidden_size // 2
        )  # packed fp4
        gemm1_scales_linear_fp4 = gemm1_scales_linear_fp4_bytes.view(
            torch.float8_e4m3fn
        ).reshape(
            num_experts,
            intermediate_size_factor * intermediate_size,
            hidden_size // self.sf_vec_size,
        )  # fp8 scaling factors

        gemm2_weights_fp4 = args.gemm2_weights.view(torch.float8_e4m3fn).reshape(
            num_experts, hidden_size, intermediate_size // 2
        )  # packed fp4
        gemm2_scales_linear_fp4 = gemm2_scales_linear_fp4_bytes.view(
            torch.float8_e4m3fn
        ).reshape(
            num_experts, hidden_size, intermediate_size // self.sf_vec_size
        )  # fp8 scaling factors

        # Using cached permute index calculation can speed up weights preprocessing
        gemm1_weights_fp4_shuffled = []
        gemm1_scales_fp4_shuffled = []
        gemm2_weights_fp4_shuffled = []
        gemm2_scales_fp4_shuffled = []
        gemm1_bias_shuffled = [] if args.gemm1_bias is not None else None
        gemm2_bias_shuffled = [] if args.gemm2_bias is not None else None
        for i in range(num_experts):
            # Calculate the permute indices for the following:
            # 1. Reorder rows of W1 and scales for fused gated activation
            # 2. Shuffle weights and scaling factors for transposed mma output
            # for both w3_w1 and w2 weights and scale factors
            permute_indices = _maybe_get_cached_w3_w1_permute_indices(
                self._cache_permute_indices,
                gemm1_weights_fp4[i].view(torch.uint8),
                epilogue_tile_m,
                is_gated_act_gemm=is_gated_activation(args.activation_type),
            )
            gemm1_weights_fp4_shuffled.append(
                gemm1_weights_fp4[i]
                .view(torch.uint8)[permute_indices.to(gemm1_weights_fp4.device)]
                .contiguous()
            )

            permute_sf_indices = _maybe_get_cached_w3_w1_permute_indices(
                self._cache_permute_indices,
                gemm1_scales_linear_fp4[i].view(torch.uint8),
                epilogue_tile_m,
                num_elts_per_sf=16,
                is_gated_act_gemm=is_gated_activation(args.activation_type),
            )
            gemm1_scales_fp4_shuffled.append(
                block_scale_interleave(
                    gemm1_scales_linear_fp4[i]
                    .view(torch.uint8)[
                        permute_sf_indices.to(gemm1_scales_linear_fp4.device)
                    ]
                    .contiguous()
                )
            )

            if gemm1_bias_shuffled is not None:
                permute_bias_indices = _maybe_get_cached_w3_w1_permute_indices(
                    self._cache_permute_indices,
                    args.gemm1_bias[i].reshape(-1, 1),
                    epilogue_tile_m,
                    is_gated_act_gemm=is_gated_activation(args.activation_type),
                )
                gemm1_bias_shuffled.append(
                    args.gemm1_bias[i]
                    .reshape(-1, 1)[permute_bias_indices.to(args.gemm1_bias.device)]
                    .contiguous()
                )

            permute_indices = get_w2_permute_indices_with_cache(
                self._cache_permute_indices,
                gemm2_weights_fp4[i].view(torch.uint8),
                epilogue_tile_m,
                is_gated_act_gemm=is_gated_activation(args.activation_type),
            )
            gemm2_weights_fp4_shuffled.append(
                gemm2_weights_fp4[i]
                .view(torch.uint8)[permute_indices.to(gemm2_weights_fp4.device)]
                .contiguous()
            )

            permute_sf_indices = get_w2_permute_indices_with_cache(
                self._cache_permute_indices,
                gemm2_scales_linear_fp4[i].view(torch.uint8),
                epilogue_tile_m,
                num_elts_per_sf=16,
                is_gated_act_gemm=is_gated_activation(args.activation_type),
            )
            gemm2_scales_fp4_shuffled.append(
                block_scale_interleave(
                    gemm2_scales_linear_fp4[i]
                    .view(torch.uint8)[
                        permute_sf_indices.to(gemm2_scales_linear_fp4.device)
                    ]
                    .contiguous()
                )
            )

            if gemm2_bias_shuffled is not None:
                permute_bias_indices = get_w2_permute_indices_with_cache(
                    self._cache_permute_indices,
                    args.gemm2_bias[i].reshape(-1, 1),
                    epilogue_tile_m,
                    is_gated_act_gemm=is_gated_activation(args.activation_type),
                )
                gemm2_bias_shuffled.append(
                    args.gemm2_bias[i]
                    .reshape(-1, 1)[permute_bias_indices.to(args.gemm2_bias.device)]
                    .contiguous()
                )

        weight_layout = _weight_layout_or_major_k(weight_processing)
        if weight_layout == WeightLayout.BlockMajorK:
            block_k1, block_k2 = _default_block_major_k_bytes_for_prims_ts(
                args, weight_processing, self.quant_mode
            )
            gemm1_weights_fp4_shuffled = torch.stack(
                [
                    convert_to_block_layout(weight.view(torch.uint8), block_k1)
                    for weight in gemm1_weights_fp4_shuffled
                ]
            )
            gemm2_weights_fp4_shuffled = torch.stack(
                [
                    convert_to_block_layout(weight.view(torch.uint8), block_k2)
                    for weight in gemm2_weights_fp4_shuffled
                ]
            )
        else:
            gemm1_weights_fp4_shuffled = torch.stack(gemm1_weights_fp4_shuffled)
            gemm2_weights_fp4_shuffled = torch.stack(gemm2_weights_fp4_shuffled)

        gemm1_scales_fp4_shuffled = (
            torch.stack(gemm1_scales_fp4_shuffled)
            .view(torch.float8_e4m3fn)
            .reshape(
                num_experts,
                intermediate_size_factor * intermediate_size,
                hidden_size // self.sf_vec_size,
            )
        )

        gemm2_scales_fp4_shuffled = (
            torch.stack(gemm2_scales_fp4_shuffled)
            .view(torch.float8_e4m3fn)
            .reshape(num_experts, hidden_size, intermediate_size // self.sf_vec_size)
        )
        if gemm1_bias_shuffled is not None:
            gemm1_bias_shuffled = torch.stack(gemm1_bias_shuffled).reshape(
                num_experts, intermediate_size_factor * intermediate_size
            )
        if gemm2_bias_shuffled is not None:
            gemm2_bias_shuffled = torch.stack(gemm2_bias_shuffled).reshape(
                num_experts, hidden_size
            )

        # Calculate scaling factors that depend on weights
        if args.activation_type == ActivationType.Situ:
            # SiTU is nonlinear in both GEMM outputs, so applying the dequantization
            # factor through scale_c_fc1 would move it inside tanh and change the
            # activation. The kernel applies scale_gate_fc1 inside the activation;
            # scale_c_fc1 must contain only the output quantization factor.
            scale_c_fc1 = torch.full_like(
                args.gemm1_scales_global, args_dequant.c_global_sf
            )
        elif is_gated_activation(args.activation_type):
            scale_c_fc1 = (
                args_dequant.c_global_sf
                * (1.0 / args.gemm1_scales_global)
                * (1.0 / args.hidden_states_scale_global)
            )
        else:
            scale_c_fc1 = torch.full_like(
                args.gemm1_scales_global, args_dequant.c_global_sf
            )
        scale_gate_fc1 = (1.0 / args.gemm1_scales_global) * (
            1.0 / args.hidden_states_scale_global
        )
        scale_c_fc2 = (1.0 / args_dequant.c_global_sf) * (
            1.0 / args.gemm2_scales_global
        )

        return {
            "gemm1_weights_fp4_shuffled": gemm1_weights_fp4_shuffled,
            "gemm1_scales_fp4_shuffled": gemm1_scales_fp4_shuffled,
            "gemm2_weights_fp4_shuffled": gemm2_weights_fp4_shuffled,
            "gemm2_scales_fp4_shuffled": gemm2_scales_fp4_shuffled,
            "gemm1_bias_shuffled": gemm1_bias_shuffled,
            "gemm2_bias_shuffled": gemm2_bias_shuffled,
            "scale_c_fc1": scale_c_fc1,
            "scale_gate_fc1": scale_gate_fc1,
            "scale_c_fc2": scale_c_fc2,
            "weight_layout": weight_layout,
        }

    def call_moe(
        self, static_data, hidden_states_orig, hidden_states_scale_global, **kwargs
    ):
        """Call MoE using CUDA graph for maximum performance (create, capture, launch)."""
        # Extract runtime arguments
        expert_logits = kwargs["expert_logits"]
        routing_bias = kwargs["routing_bias"]
        num_experts = kwargs["num_experts"]
        top_k = kwargs["top_k"]
        n_groups = kwargs["n_groups"]
        top_k_groups = kwargs["top_k_groups"]
        intermediate_size = kwargs["intermediate_size"]
        routed_scaling = kwargs["routed_scaling"]
        activation_type = kwargs["activation_type"]
        routing_method_type = kwargs["routing_method_type"]
        enable_autotune = kwargs.get("enable_autotune", True)
        autotune_tuning_buckets = kwargs.get("autotune_tuning_buckets")
        tune_max_num_tokens = kwargs.get("tune_max_num_tokens", TUNE_MAX_NUM_TOKENS)
        norm_topk_prob = kwargs.get("norm_topk_prob", True)
        moe_gemm_backend = kwargs.get("moe_gemm_backend", MoeGemmBackend.TRTLLM)
        num_fused_shared_experts = kwargs.get("num_fused_shared_experts", 0)
        num_routed_experts = num_experts - num_fused_shared_experts
        routed_top_k = top_k - num_fused_shared_experts
        gemm1_lora_delta = kwargs.get("gemm1_lora_delta")
        gemm1_alpha = kwargs.get("gemm1_alpha")
        gemm1_beta = kwargs.get("gemm1_beta")
        gemm1_clamp_limit = kwargs.get("gemm1_clamp_limit")
        kernel_gemm1_clamp_limit = gemm1_clamp_limit
        if (
            gemm1_clamp_limit is not None
            and self.quant_mode == QuantMode.FP4_NVFP4_NVFP4
            and activation_type in (ActivationType.Situ, ActivationType.SwigluStep)
        ):
            kernel_gemm1_clamp_limit = gemm1_clamp_limit / static_data["scale_gate_fc1"]
        permute_info = kwargs.get("permute_info")
        gemm1_bias = static_data["gemm1_bias_shuffled"]
        gemm2_bias = static_data["gemm2_bias_shuffled"]
        if self.quant_mode == QuantMode.FP4_NVFP4_NVFP4:
            if gemm1_bias is not None:
                gemm1_bias = (
                    gemm1_bias / static_data["scale_gate_fc1"].reshape(-1, 1)
                ).contiguous()
            if gemm2_bias is not None:
                gemm2_bias = (
                    gemm2_bias / static_data["scale_c_fc2"].reshape(-1, 1)
                ).contiguous()
        moe_op = (
            prims_ts_fp4_block_scale_moe
            if moe_gemm_backend == MoeGemmBackend.PRIMS_TS
            else trtllm_fp4_block_scale_moe
        )

        # Create CUDA graph configuration
        config = {
            "hidden_states_scale_global": hidden_states_scale_global,
            "num_experts": num_routed_experts,
            "top_k": routed_top_k,
            "num_fused_shared_experts": num_fused_shared_experts,
            "n_groups": n_groups,
            "top_k_groups": top_k_groups,
            "intermediate_size": intermediate_size,
            "routed_scaling": routed_scaling,
            "activation_type": activation_type,
            "routing_method_type": routing_method_type,
            "enable_autotune": enable_autotune,
            "autotune_tuning_buckets": autotune_tuning_buckets,
            "tune_max_num_tokens": tune_max_num_tokens,
            "gemm1_bias": gemm1_bias,
            "gemm2_bias": gemm2_bias,
            "gemm1_alpha": gemm1_alpha,
            "gemm1_beta": gemm1_beta,
            "gemm1_clamp_limit": kernel_gemm1_clamp_limit,
            "norm_topk_prob": norm_topk_prob,
            "moe_op": moe_op,
            "moe_gemm_backend": moe_gemm_backend,
            "weight_layout": static_data.get("weight_layout", WeightLayout.MajorK),
        }

        runtime_args = {
            "expert_logits": expert_logits,
            "routing_bias": routing_bias,
        }

        if kwargs.get("return_full_output", False):
            input_quantized = self.quantize_inputs(
                hidden_states_orig,
                hidden_states_scale_global,
                is_swizzling=False,
            )
            op_kwargs = {
                "routing_bias": routing_bias,
                "hidden_states": input_quantized["hidden_states"],
                "hidden_states_scale": input_quantized["hidden_states_scale"],
                "gemm1_weights": static_data["gemm1_weights_fp4_shuffled"],
                "gemm1_weights_scale": static_data["gemm1_scales_fp4_shuffled"],
                "gemm1_bias": gemm1_bias,
                "gemm1_alpha": gemm1_alpha,
                "gemm1_beta": gemm1_beta,
                "gemm1_clamp_limit": kernel_gemm1_clamp_limit,
                "gemm2_weights": static_data["gemm2_weights_fp4_shuffled"],
                "gemm2_weights_scale": static_data["gemm2_scales_fp4_shuffled"],
                "gemm2_bias": gemm2_bias,
                "output1_scale_scalar": static_data["scale_c_fc1"],
                "output1_scale_gate_scalar": static_data["scale_gate_fc1"],
                "output2_scale_scalar": static_data["scale_c_fc2"],
                "num_experts": num_routed_experts,
                "top_k": routed_top_k,
                "n_group": n_groups,
                "topk_group": top_k_groups,
                "intermediate_size": intermediate_size,
                "local_expert_offset": 0,
                "local_num_experts": num_routed_experts,
                "routed_scaling_factor": routed_scaling,
                "routing_method_type": routing_method_type,
                "activation_type": activation_type,
                "do_finalize": False,
                "tune_max_num_tokens": tune_max_num_tokens,
                "norm_topk_prob": norm_topk_prob,
                "num_fused_shared_experts": num_fused_shared_experts or None,
            }
            if gemm1_lora_delta is None:
                op_kwargs["routing_logits"] = expert_logits
            else:
                moe_op = trtllm_fp4_block_scale_routed_moe
                op_kwargs["topk_ids"] = pack_topk_for_routed_moe(
                    permute_info["topKIndices"], permute_info["topKLogits"]
                )
                op_kwargs["gemm1_lora_delta"] = gemm1_lora_delta
                op_kwargs["do_finalize"] = True
                op_kwargs.pop("norm_topk_prob")
            if moe_gemm_backend == MoeGemmBackend.PRIMS_TS:
                op_kwargs["weight_layout"] = static_data.get(
                    "weight_layout", WeightLayout.MajorK
                )
            with autotune(enable_autotune, tuning_buckets=autotune_tuning_buckets):
                return moe_op(**op_kwargs)

        # Create, capture and launch CUDA graph in one shot
        cuda_graph = CUDAGraphMoE(self, static_data, **config)
        try:
            cuda_graph.capture(hidden_states_orig, **runtime_args)
            output = cuda_graph.launch(hidden_states_orig)
            return output[0].to(torch.float)
        finally:
            cuda_graph.cleanup()

    def compute_reference(self, args):
        return run_moe_reference_fp4(args, self.quant_mode)

    def get_tolerances(self):
        """Get FP4-specific accuracy tolerances."""
        return {"atol": 0.1, "rtol": 0.85, "percent": 0.92}

    def check_intermediate_output(self, raw_kernel_output, reference_args):
        """Validate the kernel's exposed quantized post-activation FC1 output."""
        assert isinstance(raw_kernel_output, list) and len(raw_kernel_output) >= 3, (
            f"Expected the kernel to return [output, "
            f"expanded_idx_to_permuted_idx, gemm1_output]; got "
            f"{type(raw_kernel_output).__name__} of length "
            f"{len(raw_kernel_output) if isinstance(raw_kernel_output, list) else 'n/a'}"
        )
        intermediate = raw_kernel_output[2]
        expected_last_dim = (
            reference_args.intermediate_size // 2
            if self.quant_mode == QuantMode.FP4_NVFP4_NVFP4
            and intermediate.dtype == torch.uint8
            else reference_args.intermediate_size
        )
        assert intermediate.shape[-1] == expected_last_dim, (
            f"Expected the quantized post-activation FC1 output to have "
            f"last-dim {expected_last_dim}; got shape {tuple(intermediate.shape)}."
        )


# ====================================================================================
# MxInt4 Block Scale Quantization Implementation
# ====================================================================================


def mxint4_quantize(
    x: torch.Tensor, sf_vec_size: int = 32
) -> tuple[torch.Tensor, torch.Tensor]:
    x_reshaped = x.reshape(-1, sf_vec_size)
    x_max = x_reshaped.max(dim=-1, keepdim=True)[0].to(torch.float32)
    x_min = x_reshaped.min(dim=-1, keepdim=True)[0].to(torch.float32)
    x_max = x_max * 8.0 / 7.0
    amax = torch.where(x_max > -x_min, x_max, -x_min)
    scales = amax / 8.0
    x_scaled = x_reshaped * scales.reciprocal()
    x_int8 = (
        x_scaled.round().clamp(-8, 7).to(torch.int8).reshape(-1, sf_vec_size // 2, 2)
    )
    x_int4 = (x_int8[..., 0] & 0x0F) | ((x_int8[..., 1] & 0x0F) << 4)
    return x_int4.reshape(*x.shape[:-1], x.shape[-1] // 2), scales.reshape(
        -1, sf_vec_size
    )


class MxInt4BlockScaleMoe(Moe):
    """MxInt4 MoE implementation with block scaling (DeepSeek style)."""

    @property
    def quant_mode(self) -> QuantMode:
        return QuantMode.MXINT4_BF16_BF16

    def quantize_weights(self, gemm1_weights, gemm2_weights, hidden_states_sample):
        """Quantize weights to MxInt4 with block scaling."""
        num_experts = gemm1_weights.shape[0]
        intermediate_size = gemm1_weights.shape[1] // 2
        hidden_size = gemm1_weights.shape[
            2
        ]  # [num_experts, 2*intermediate_size, hidden_size]

        # Quantize weights to MxInt4
        sf_vec_size = 32
        gemm1_weights_int4, gemm1_scales = mxint4_quantize(gemm1_weights, sf_vec_size)
        gemm2_weights_int4, gemm2_scales = mxint4_quantize(gemm2_weights, sf_vec_size)
        gemm1_scales = gemm1_scales.to(torch.bfloat16).reshape(
            num_experts,
            2 * intermediate_size,
            hidden_size // sf_vec_size,
        )
        gemm2_scales = gemm2_scales.to(torch.bfloat16).reshape(
            num_experts, hidden_size, intermediate_size // sf_vec_size
        )
        return {
            "hidden_states_scale_global": None,
            "gemm1_weights": gemm1_weights_int4,
            "gemm2_weights": gemm2_weights_int4,
            "gemm1_scales": gemm1_scales,
            "gemm2_scales": gemm2_scales,
            "gemm1_scales_global": None,
            "gemm2_scales_global": None,
        }

    def quantize_inputs(self, hidden_states, *unused_args):
        """No scaling for hidden states."""
        return {
            "hidden_states": hidden_states.to(torch.bfloat16),
            "hidden_states_scale": None,
        }

    def prepare_static_weights_for_kernel(
        self,
        args_dequant,
        args,
        gemm1_weights_orig,
        gemm2_weights_orig,
        hidden_size,
        intermediate_size,
        num_experts,
        weight_processing,
    ):
        """Prepare quantized weights for kernel (done offline with weights)."""

        epilogue_tile_m = 128
        gemm1_weights_mxint4_shuffled = []
        gemm1_scales_shuffled = []
        gemm2_weights_mxint4_shuffled = []
        gemm2_scales_shuffled = []

        for i in range(num_experts):
            # Calculate the permute indices for the following:
            # 1. Reorder rows of W1 and scales for fused gated activation
            # 2. Shuffle weights and scaling factors for transposed mma output
            # for both w3_w1 and w2 weights and scale factors
            permute_indices = _maybe_get_cached_w3_w1_permute_indices(
                self._cache_permute_indices,
                args.gemm1_weights[i].view(torch.uint8),
                epilogue_tile_m,
            )
            gemm1_weights_shuffled = (
                args.gemm1_weights[i]
                .view(torch.uint8)[permute_indices.to(args.gemm1_weights.device)]
                .contiguous()
            )
            permute_sf_indices = _maybe_get_cached_w3_w1_permute_indices(
                self._cache_permute_indices,
                args.gemm1_scales[i].view(torch.bfloat16),
                epilogue_tile_m,
                num_elts_per_sf=32,
            )
            gemm1_scales_shuffled.append(
                block_scale_interleave(
                    args.gemm1_scales[i]
                    .view(torch.bfloat16)[
                        permute_sf_indices.to(args.gemm1_scales.device)
                    ]
                    .contiguous()
                )
            )

            permute_indices = get_w2_permute_indices_with_cache(
                self._cache_permute_indices,
                args.gemm2_weights[i].view(torch.uint8),
                epilogue_tile_m,
                is_gated_act_gemm=True,
            )
            gemm2_weights_shuffled = (
                args.gemm2_weights[i]
                .view(torch.uint8)[permute_indices.to(args.gemm2_weights.device)]
                .contiguous()
            )

            permute_sf_indices = get_w2_permute_indices_with_cache(
                self._cache_permute_indices,
                args.gemm2_scales[i].view(torch.bfloat16),
                epilogue_tile_m,
                num_elts_per_sf=16,
                is_gated_act_gemm=True,
            )
            gemm2_scales_shuffled.append(
                block_scale_interleave(
                    args.gemm2_scales[i]
                    .view(torch.bfloat16)[
                        permute_sf_indices.to(args.gemm2_scales.device)
                    ]
                    .contiguous()
                )
            )

            block_k = 128
            gemm1_weights_shuffled = convert_to_block_layout(
                gemm1_weights_shuffled, block_k
            )
            gemm2_weights_shuffled = convert_to_block_layout(
                gemm2_weights_shuffled.view(torch.uint8), block_k
            )

            gemm1_weights_mxint4_shuffled.append(gemm1_weights_shuffled)
            gemm2_weights_mxint4_shuffled.append(gemm2_weights_shuffled)

        gemm1_weights_mxint4_shuffled = torch.stack(gemm1_weights_mxint4_shuffled)
        gemm2_weights_mxint4_shuffled = torch.stack(gemm2_weights_mxint4_shuffled)
        gemm1_scales_shuffled = torch.stack(gemm1_scales_shuffled).view(torch.bfloat16)
        gemm2_scales_shuffled = torch.stack(gemm2_scales_shuffled).view(torch.bfloat16)

        return {
            "gemm1_weights": gemm1_weights_mxint4_shuffled,
            "gemm1_scales": gemm1_scales_shuffled,
            "gemm2_weights": gemm2_weights_mxint4_shuffled,
            "gemm2_scales": gemm2_scales_shuffled,
        }

    def call_moe(
        self, static_data, hidden_states_orig, hidden_states_scale_global, **kwargs
    ):
        """Call MoE with runtime input quantization + kernel execution (done at runtime).

        When a ``gemm1_lora_delta`` is set, routing has to happen *outside* the
        MoE kernel so the caller's LoRA backbone and this MoE share an identical
        top-k decision per token. We therefore swap to the routed entry point
        and use ``permute_info["topKIndices"]`` / ``permute_info["topKLogits"]``
        — the same values run_moe_dequant uses for the reference — packed into
        the int32 ``(expert_id << 16) | weight_bf16.view(int16)`` format the
        kernel expects.
        """
        expert_logits = kwargs["expert_logits"]
        routing_bias = kwargs["routing_bias"]
        num_experts = kwargs["num_experts"]
        top_k = kwargs["top_k"]
        n_groups = kwargs["n_groups"]
        top_k_groups = kwargs["top_k_groups"]
        intermediate_size = kwargs["intermediate_size"]
        routing_method_type = kwargs["routing_method_type"]
        enable_autotune = kwargs.get("enable_autotune", True)
        routed_scaling = kwargs.get("routed_scaling", 1.0)
        norm_topk_prob = kwargs.get("norm_topk_prob", True)
        gemm1_lora_delta = kwargs.get("gemm1_lora_delta")
        permute_info = kwargs.get("permute_info")

        # Use autotuner for optimal kernel selection
        with autotune(enable_autotune):
            if gemm1_lora_delta is not None:
                packed_topk_ids = pack_topk_for_routed_moe(
                    permute_info["topKIndices"], permute_info["topKLogits"]
                )
                output = trtllm_mxint4_block_scale_routed_moe(
                    packed_topk_ids,
                    hidden_states_orig,
                    static_data["gemm1_weights"],
                    static_data["gemm1_scales"],
                    None,
                    None,
                    None,
                    static_data["gemm2_weights"],
                    static_data["gemm2_scales"],
                    num_experts,
                    top_k,
                    n_groups,
                    top_k_groups,
                    intermediate_size,
                    0,
                    num_experts,
                    routed_scaling,
                    routing_method_type=routing_method_type,
                    tune_max_num_tokens=TUNE_MAX_NUM_TOKENS,
                    gemm1_lora_delta=gemm1_lora_delta,
                )
            else:
                output = trtllm_mxint4_block_scale_moe(
                    expert_logits,  # float
                    routing_bias,
                    hidden_states_orig,
                    static_data["gemm1_weights"],
                    static_data["gemm1_scales"],
                    None,
                    None,
                    None,
                    static_data["gemm2_weights"],
                    static_data["gemm2_scales"],
                    num_experts,
                    top_k,
                    n_groups,
                    top_k_groups,
                    intermediate_size,
                    0,
                    num_experts,
                    routed_scaling,
                    routing_method_type=routing_method_type,
                    tune_max_num_tokens=TUNE_MAX_NUM_TOKENS,
                    norm_topk_prob=norm_topk_prob,
                )
        if isinstance(output, list):
            if kwargs.get("return_full_output", False):
                return output
            return output[0].to(torch.float)
        return output.to(torch.float)

    def compute_reference(self, args):
        return run_moe_reference_mxint4(args)

    def get_tolerances(self):
        """Get MXINT4-specific accuracy tolerances."""
        return {"atol": 0.1, "rtol": 0.85, "percent": 0.925}


# ====================================================================================
# FP8 Block Scale Quantization Implementation
# ====================================================================================


class FP8BlockScaleMoe(Moe):
    """FP8 MoE implementation with block scaling (DeepSeek style or MxFp8 x MxFp8).

    ``block_size`` is the side of the square DeepSeek FP32 scale block: 128
    (the checkpoint layout) or 32 (vLLM's re-blocked TP shards, Prims-TS
    only). MXFP8 ignores it.
    """

    def __init__(
        self,
        fp8_quantization_type: QuantMode = QuantMode.FP8_BLOCK_SCALE_DEEPSEEK,
        block_size: int = 128,
    ):
        super().__init__()
        self.fp8_quantization_type = fp8_quantization_type
        self.block_size = block_size

    @property
    def quant_mode(self) -> QuantMode:
        return self.fp8_quantization_type

    def quantize_weights(self, gemm1_weights, gemm2_weights, hidden_states_sample):
        """Quantize weights to FP8 with block scaling."""
        num_experts = gemm1_weights.shape[0]
        # Non-gated activations (e.g. Relu2) use [E, I, H], gated use [E, 2I, H].
        intermediate_size = gemm2_weights.shape[2]
        intermediate_size_factor = gemm1_weights.shape[1] // intermediate_size
        assert intermediate_size_factor in (1, 2)
        hidden_size = gemm1_weights.shape[
            2
        ]  # [num_experts, 2*intermediate_size, hidden_size]

        if self.fp8_quantization_type == QuantMode.FP8_BLOCK_SCALE_DEEPSEEK:
            block = self.block_size
            # Quantize weights to FP8
            gemm1_weights_fp8 = gemm1_weights.to(torch.float8_e4m3fn)
            gemm1_scales = 2 * torch.rand(
                (
                    num_experts,
                    intermediate_size_factor * intermediate_size // block,
                    hidden_size // block,
                ),
                device="cuda",
            ).to(torch.float)

            gemm2_weights_fp8 = gemm2_weights.to(torch.float8_e4m3fn)
            gemm2_scales = 2 * torch.rand(
                (num_experts, hidden_size // block, intermediate_size // block),
                device="cuda",
            ).to(torch.float)
        elif self.fp8_quantization_type == QuantMode.FP8_BLOCK_SCALE_MXFP8:
            gemm1_weights_fp8, gemm1_scales = mxfp8_quantize_batches(
                gemm1_weights, False
            )
            gemm2_weights_fp8, gemm2_scales = mxfp8_quantize_batches(
                gemm2_weights, False
            )
        else:
            raise ValueError(
                f"Unsupported FP8 quantization type: {self.fp8_quantization_type}"
            )

        return {
            "hidden_states_scale_global": None,  # Block scales computed at runtime
            "gemm1_weights": gemm1_weights_fp8,
            "gemm1_scales": gemm1_scales,
            "gemm1_scales_global": None,
            "gemm2_weights": gemm2_weights_fp8,
            "gemm2_scales": gemm2_scales,
            "gemm2_scales_global": None,
        }

    def quantize_inputs(
        self,
        hidden_states: torch.Tensor,
        hidden_states_scale_global: torch.Tensor = None,
        is_swizzling: bool = False,
    ):
        """For FP8 block scaling, no pre-quantization - everything happens at runtime."""

        def to_float8_blockwise(
            x,
            block_size_m=128,
            block_size_n=128,
            dtype=torch.float8_e4m3fn,
            transpose_scale=True,
            is_blockm=False,
            is_blockn=True,
        ):
            assert x.dtype == torch.bfloat16
            x = x.contiguous()
            assert x.dim() == 2
            m, n = x.shape

            m_tile = block_size_m if is_blockm else 1
            n_tile = block_size_n if is_blockn else 1
            num_blocks_m = m // m_tile
            num_blocks_n = n // n_tile

            # Initialize output tensors
            quantized_x = torch.empty_like(x, dtype=dtype, device=x.device)
            scales = torch.empty(
                (num_blocks_m, num_blocks_n), dtype=torch.float32, device=x.device
            )

            # Quantize tensor in blocks
            finfo = torch.finfo(dtype)
            for i in range(num_blocks_m):
                for j in range(num_blocks_n):
                    # Determine block slices
                    start_m, end_m = i * m_tile, min((i + 1) * m_tile, m)
                    start_n, end_n = j * n_tile, min((j + 1) * n_tile, n)

                    # Extract the block
                    block = x[start_m:end_m, start_n:end_n]

                    # Per-block quantization logic
                    min_val, max_val = block.aminmax()
                    amax = torch.maximum(min_val.abs(), max_val.abs()).clamp(min=1e-12)
                    scale = finfo.max / amax

                    # Quantize the block and store the scale
                    quantized_block = (block * scale).clamp(
                        min=finfo.min, max=finfo.max
                    )
                    quantized_x[start_m:end_m, start_n:end_n] = quantized_block.to(
                        dtype
                    )
                    scales[i, j] = scale.float().reciprocal()

            if transpose_scale:
                scales = scales.t()

            return quantized_x, scales

        # todo(Yingyi):quantize bf16 to fp8
        if self.fp8_quantization_type == QuantMode.FP8_BLOCK_SCALE_DEEPSEEK:
            hidden_states_quant, hidden_states_scale = to_float8_blockwise(
                hidden_states, block_size_n=self.block_size
            )
        elif self.fp8_quantization_type == QuantMode.FP8_BLOCK_SCALE_MXFP8:
            hidden_states_quant, hidden_states_scale = mxfp8_quantize(
                hidden_states, is_swizzling
            )
            hidden_states_scale = hidden_states_scale.view(torch.uint8).reshape(
                *hidden_states.shape[:-1], -1
            )
        else:
            raise ValueError(
                f"Unsupported FP8 quantization type: {self.fp8_quantization_type}"
            )
        return {
            "hidden_states": hidden_states_quant,
            "hidden_states_scale": hidden_states_scale,
        }

    def prepare_static_weights_for_kernel(
        self,
        args_dequant,
        args,
        gemm1_weights_orig,
        gemm2_weights_orig,
        hidden_size,
        intermediate_size,
        num_experts,
        weight_processing,
    ):
        """Prepare quantized weights for kernel (done offline with weights)."""

        # Use shuffled weights with BlockMajorK layout for better performance
        use_shuffled_weight = weight_processing["use_shuffled_weight"]
        weight_layout = weight_processing["layout"]

        if use_shuffled_weight:
            # FIXME: this depends on the kernel internals
            epilogue_tile_m = (
                64
                if self.fp8_quantization_type == QuantMode.FP8_BLOCK_SCALE_DEEPSEEK
                else 128
            )

            intermediate_size_factor = (
                2 if is_gated_activation(args.activation_type) else 1
            )

            gemm1_weights_fp8_interleaved = args.gemm1_weights.clone()
            gemm1_scales_fp8_interleaved = args.gemm1_scales.clone()
            gemm1_bias_fp8_interleaved = args.gemm1_bias
            if self.fp8_quantization_type == QuantMode.FP8_BLOCK_SCALE_MXFP8:
                # Reorder rows of W1 only for fused gated activation.
                gemm1_weights_fp8_interleaved = []
                gemm1_scales_fp8_interleaved = []
                gemm1_bias_fp8_interleaved = [] if args.gemm1_bias is not None else None
                for i in range(num_experts):
                    gemm1_w = (
                        args.gemm1_weights[i]
                        .clone()
                        .reshape(intermediate_size_factor * intermediate_size, -1)
                    )
                    gemm1_s = (
                        args.gemm1_scales[i]
                        .clone()
                        .reshape(intermediate_size_factor * intermediate_size, -1)
                    )
                    if is_gated_activation(args.activation_type):
                        gemm1_w = reorder_rows_for_gated_act_gemm(gemm1_w)
                        gemm1_s = reorder_rows_for_gated_act_gemm(gemm1_s)
                    if gemm1_bias_fp8_interleaved is not None:
                        gemm1_b = args.gemm1_bias[i].clone().reshape(-1, 1)
                        if is_gated_activation(args.activation_type):
                            gemm1_b = reorder_rows_for_gated_act_gemm(gemm1_b)
                        gemm1_bias_fp8_interleaved.append(gemm1_b.reshape(-1))
                    gemm1_weights_fp8_interleaved.append(gemm1_w)
                    gemm1_scales_fp8_interleaved.append(gemm1_s)

                # Stack weights and scales for all experts
                gemm1_weights_fp8_interleaved = torch.stack(
                    gemm1_weights_fp8_interleaved
                ).reshape(args.gemm1_weights.shape)
                gemm1_scales_fp8_interleaved = torch.stack(
                    gemm1_scales_fp8_interleaved
                ).reshape(args.gemm1_scales.shape)
                if gemm1_bias_fp8_interleaved is not None:
                    gemm1_bias_fp8_interleaved = torch.stack(
                        gemm1_bias_fp8_interleaved
                    ).reshape(args.gemm1_bias.shape)

            gemm1_weights_fp8_shuffled = []
            gemm2_weights_fp8_shuffled = []
            gemm1_scales_fp8_shuffled = []
            gemm2_scales_fp8_shuffled = []
            gemm1_bias_shuffled = [] if args.gemm1_bias is not None else None
            gemm2_bias_shuffled = [] if args.gemm2_bias is not None else None
            for i in range(num_experts):
                tmp_weights1 = shuffle_matrix_a(
                    gemm1_weights_fp8_interleaved[i].view(torch.uint8), epilogue_tile_m
                )
                tmp_weights2 = shuffle_matrix_a(
                    args.gemm2_weights[i].view(torch.uint8), epilogue_tile_m
                )
                if gemm1_bias_shuffled is not None:
                    gemm1_bias_shuffled.append(
                        shuffle_matrix_a(
                            gemm1_bias_fp8_interleaved[i].reshape(-1, 1),
                            epilogue_tile_m,
                        )
                        .reshape(-1)
                        .contiguous()
                    )
                if gemm2_bias_shuffled is not None:
                    gemm2_bias_shuffled.append(
                        shuffle_matrix_a(
                            args.gemm2_bias[i].reshape(-1, 1), epilogue_tile_m
                        )
                        .reshape(-1)
                        .contiguous()
                    )
                if self.fp8_quantization_type == QuantMode.FP8_BLOCK_SCALE_MXFP8:
                    tmp_scales1 = shuffle_matrix_sf_a(
                        gemm1_scales_fp8_interleaved[i]
                        .view(torch.uint8)
                        .reshape(intermediate_size_factor * intermediate_size, -1),
                        epilogue_tile_m,
                    )
                    tmp_scales2 = shuffle_matrix_sf_a(
                        args.gemm2_scales[i].view(torch.uint8).reshape(hidden_size, -1),
                        epilogue_tile_m,
                    )
                    gemm1_scales_fp8_shuffled.append(tmp_scales1)
                    gemm2_scales_fp8_shuffled.append(tmp_scales2)

                if weight_layout == WeightLayout.BlockMajorK:
                    block_k1, block_k2 = _default_block_major_k_bytes_for_prims_ts(
                        args, weight_processing, self.quant_mode
                    )
                    tmp_weights1 = convert_to_block_layout(tmp_weights1, block_k1)
                    tmp_weights2 = convert_to_block_layout(tmp_weights2, block_k2)

                gemm1_weights_fp8_shuffled.append(tmp_weights1)
                gemm2_weights_fp8_shuffled.append(tmp_weights2)

            kernel_gemm1_weights = torch.stack(gemm1_weights_fp8_shuffled).view(
                torch.float8_e4m3fn
            )
            kernel_gemm2_weights = torch.stack(gemm2_weights_fp8_shuffled).view(
                torch.float8_e4m3fn
            )
            if gemm1_bias_shuffled is not None:
                gemm1_bias_shuffled = torch.stack(gemm1_bias_shuffled).reshape(
                    args.gemm1_bias.shape
                )
            if gemm2_bias_shuffled is not None:
                gemm2_bias_shuffled = torch.stack(gemm2_bias_shuffled).reshape(
                    args.gemm2_bias.shape
                )
            if self.fp8_quantization_type == QuantMode.FP8_BLOCK_SCALE_MXFP8:
                kernel_gemm1_scales = torch.stack(gemm1_scales_fp8_shuffled).reshape(
                    args.gemm1_scales.shape
                )
                kernel_gemm2_scales = torch.stack(gemm2_scales_fp8_shuffled).reshape(
                    args.gemm2_scales.shape
                )
            else:
                kernel_gemm1_scales = args.gemm1_scales
                kernel_gemm2_scales = args.gemm2_scales
        else:
            kernel_gemm1_weights = args.gemm1_weights
            kernel_gemm2_weights = args.gemm2_weights
            kernel_gemm1_scales = args.gemm1_scales
            kernel_gemm2_scales = args.gemm2_scales
            gemm1_bias_shuffled = args.gemm1_bias
            gemm2_bias_shuffled = args.gemm2_bias

        return {
            "gemm1_weights": kernel_gemm1_weights,
            "gemm1_scales": kernel_gemm1_scales,
            "gemm2_weights": kernel_gemm2_weights,
            "gemm2_scales": kernel_gemm2_scales,
            "gemm1_bias_shuffled": gemm1_bias_shuffled,
            "gemm2_bias_shuffled": gemm2_bias_shuffled,
            "use_shuffled_weight": use_shuffled_weight,
            "weight_layout": weight_layout,
        }

    def call_moe(
        self, static_data, hidden_states_orig, hidden_states_scale_global, **kwargs
    ):
        """Call MoE with runtime block scale generation + kernel execution.

        When a ``gemm1_lora_delta`` is set, routing has to happen
        outside the MoE kernel so the caller's LoRA backbone and the MoE share
        the same top-k routing. We therefore switch to the routed entry point
        and reuse ``permute_info["topKIndices"]`` / ``permute_info["topKLogits"]``
        in the packed int32 format expected by the kernel.
        """
        expert_logits = kwargs["expert_logits"]
        routing_bias = kwargs["routing_bias"]
        num_experts = kwargs["num_experts"]
        top_k = kwargs["top_k"]
        n_groups = kwargs["n_groups"]
        top_k_groups = kwargs["top_k_groups"]
        intermediate_size = kwargs["intermediate_size"]
        routed_scaling = kwargs["routed_scaling"]
        routing_method_type = kwargs["routing_method_type"]
        activation_type = kwargs["activation_type"]
        enable_autotune = kwargs.get("enable_autotune", True)
        enable_pdl = kwargs.get("enable_pdl")
        hidden_states_scale = kwargs["hidden_states_scale"]
        hidden_states_quant = kwargs["hidden_states_quant"]
        num_fused_shared_experts = kwargs.get("num_fused_shared_experts", 0)
        norm_topk_prob = kwargs.get("norm_topk_prob", True)
        gemm1_lora_delta = kwargs.get("gemm1_lora_delta")
        gemm1_alpha = kwargs.get("gemm1_alpha")
        gemm1_beta = kwargs.get("gemm1_beta")
        gemm1_clamp_limit = kwargs.get("gemm1_clamp_limit")
        permute_info = kwargs.get("permute_info")
        moe_gemm_backend = kwargs.get("moe_gemm_backend", MoeGemmBackend.TRTLLM)

        gemm1_bias = static_data["gemm1_bias_shuffled"]
        gemm2_bias = static_data["gemm2_bias_shuffled"]

        num_routed_experts = num_experts - num_fused_shared_experts

        # Generate block scales and quantize hidden states at runtime
        hidden_states_fp8 = hidden_states_quant.to(torch.float8_e4m3fn)
        assert not torch.isnan(hidden_states_fp8.float()).any(), (
            "NaN detected in hidden_states_fp8"
        )

        if self.fp8_quantization_type == QuantMode.FP8_BLOCK_SCALE_MXFP8:
            quantization_mode = Fp8QuantizationType.MxFp8
        elif self.fp8_quantization_type == QuantMode.FP8_BLOCK_SCALE_DEEPSEEK:
            quantization_mode = Fp8QuantizationType.DeepSeekFp8
        else:
            raise ValueError(
                f"Unsupported FP8 quantization type: {self.fp8_quantization_type}"
            )

        # Use autotuner for optimal kernel selection
        with autotune(enable_autotune):
            if gemm1_lora_delta is not None:
                if moe_gemm_backend == MoeGemmBackend.PRIMS_TS:
                    raise NotImplementedError(
                        "Prims-TS FP8 block-scale LoRA is not wired"
                    )
                packed_topk_ids = pack_topk_for_routed_moe(
                    permute_info["topKIndices"], permute_info["topKLogits"]
                )
                routed_moe_op = (
                    prims_ts_fp8_block_scale_routed_moe
                    if moe_gemm_backend == MoeGemmBackend.PRIMS_TS
                    else trtllm_fp8_block_scale_routed_moe
                )
                output = routed_moe_op(
                    packed_topk_ids,
                    routing_bias,
                    hidden_states_fp8,
                    hidden_states_scale,
                    static_data["gemm1_weights"],
                    static_data["gemm1_scales"],
                    static_data["gemm2_weights"],
                    static_data["gemm2_scales"],
                    num_experts,
                    top_k,
                    n_groups,
                    top_k_groups,
                    intermediate_size,
                    0,
                    num_experts,
                    routed_scaling,
                    routing_method_type,
                    use_shuffled_weight=static_data["use_shuffled_weight"],
                    weight_layout=static_data["weight_layout"],
                    enable_pdl=enable_pdl,
                    gemm1_lora_delta=gemm1_lora_delta,
                    tune_max_num_tokens=TUNE_MAX_NUM_TOKENS,
                    fp8_quantization_type=quantization_mode,
                    activation_type=activation_type,
                    gemm1_alpha=gemm1_alpha,
                    gemm1_beta=gemm1_beta,
                    gemm1_clamp_limit=gemm1_clamp_limit,
                )
            else:
                moe_op = (
                    prims_ts_fp8_block_scale_moe
                    if moe_gemm_backend == MoeGemmBackend.PRIMS_TS
                    else trtllm_fp8_block_scale_moe
                )
                output = moe_op(
                    expert_logits,
                    routing_bias,
                    hidden_states_fp8,
                    hidden_states_scale,
                    static_data["gemm1_weights"],
                    static_data["gemm1_scales"],
                    static_data["gemm2_weights"],
                    static_data["gemm2_scales"],
                    num_routed_experts,
                    top_k - num_fused_shared_experts,
                    n_groups,
                    top_k_groups,
                    intermediate_size,
                    0,
                    num_routed_experts,
                    routed_scaling,
                    routing_method_type,
                    use_shuffled_weight=static_data["use_shuffled_weight"],
                    weight_layout=static_data["weight_layout"],
                    enable_pdl=enable_pdl,
                    tune_max_num_tokens=TUNE_MAX_NUM_TOKENS,
                    fp8_quantization_type=quantization_mode,
                    num_fused_shared_experts=num_fused_shared_experts
                    if num_fused_shared_experts > 0
                    else None,
                    activation_type=activation_type,
                    norm_topk_prob=norm_topk_prob,
                    gemm1_alpha=gemm1_alpha,
                    gemm1_beta=gemm1_beta,
                    gemm1_clamp_limit=gemm1_clamp_limit,
                    gemm1_bias=gemm1_bias,
                    gemm2_bias=gemm2_bias,
                )
        if isinstance(output, list):
            if kwargs.get("return_full_output", False):
                return output
            return output[0].to(torch.float)
        return output.to(torch.float)

    def compute_reference(self, args):
        """FP8 block-scale reference implementation."""
        if self.fp8_quantization_type == QuantMode.FP8_BLOCK_SCALE_DEEPSEEK:
            return run_moe_reference_dsfp8(args)
        elif self.fp8_quantization_type == QuantMode.FP8_BLOCK_SCALE_MXFP8:
            return run_moe_reference_mxfp8(args)
        else:
            raise ValueError(
                f"Unsupported FP8 quantization type: {self.fp8_quantization_type}"
            )

    def get_tolerances(self):
        """Get FP8 block-scale accuracy tolerances."""
        return {"atol": 0.1, "rtol": 0.85, "percent": 0.79}

    def check_intermediate_output(self, raw_kernel_output, reference_args):
        """Shape check (base) plus a value comparison of the post-activation
        FC1 output against the reference fp32.
        """
        super().check_intermediate_output(raw_kernel_output, reference_args)

        # Gather both sides into canonical expanded-index order.
        # We index each by its own expanded->permuted map (each exactly
        # [num_tokens * top_k] long).
        kernel_codes = raw_kernel_output[2]
        kernel_expanded_to_permuted = raw_kernel_output[1].to(torch.int64).cpu()
        ref_expanded_to_permuted = (
            reference_args.permute_info["expandedTokenIdxToPermutedIdx"]
            .to(torch.int64)
            .cpu()
        )
        kernel_routed = kernel_codes[kernel_expanded_to_permuted]
        ref_routed = reference_args.activation_output[ref_expanded_to_permuted].to(
            torch.float32
        )
        n_rows, intermediate_size = ref_routed.shape

        if self.fp8_quantization_type == QuantMode.FP8_BLOCK_SCALE_DEEPSEEK:
            # Per-(1, block) linear block scale derived from the reference.
            block = self.block_size
            finfo = torch.finfo(torch.float8_e4m3fn)
            n_blocks = intermediate_size // block
            scale = (
                ref_routed.view(n_rows, n_blocks, block)
                .abs()
                .amax(dim=-1, keepdim=True)
                .clamp(min=1e-12)
                / finfo.max
            )
            kernel_dequant = (
                kernel_routed.view(torch.float8_e4m3fn)
                .to(torch.float32)
                .view(n_rows, n_blocks, block)
                * scale
            ).view(n_rows, intermediate_size)
        else:  # FP8_BLOCK_SCALE_MXFP8
            # mx-format scale via the mx quantizer;
            # keep only the scale to decode the kernel's codes.
            _, ref_scale = mxfp8_quantize(ref_routed.to(torch.bfloat16), True)
            ref_scale_bytes = ref_scale.view(torch.uint8).reshape(-1).cpu()
            kernel_dequant = (
                mxfp8_dequantize_host(
                    kernel_routed.cpu().view(torch.uint8), ref_scale_bytes
                )
                .to(ref_routed.device)
                .to(torch.float32)
            )

        tolerances = self.get_tolerances()
        check_accuracy(
            ref_routed,
            kernel_dequant,
            atol=tolerances["atol"],
            rtol=tolerances["rtol"],
            percent=tolerances["percent"],
        )


# ====================================================================================
# FP8 Per-Tensor Quantization Implementation
# ====================================================================================


class FP8PerTensorMoe(Moe):
    """FP8 MoE implementation with per-tensor scaling (Llama4 style)."""

    @property
    def quant_mode(self) -> QuantMode:
        return QuantMode.FP8_PER_TENSOR

    def quantize_weights(self, gemm1_weights, gemm2_weights, hidden_states_sample):
        """Quantize weights to FP8 per-tensor and compute global scale factors."""
        # Compute global scale factor for hidden states (offline calibration)
        hidden_states_global_scale = calculate_fp8_global_scale_factor(
            hidden_states_sample
        )

        # Quantize to FP8 per-tensor
        gemm1_weights_quant, gemm1_global_scales = quant_fp8_per_tensor_batches(
            gemm1_weights
        )
        gemm2_weights_quant, gemm2_global_scales = quant_fp8_per_tensor_batches(
            gemm2_weights
        )

        return {
            "hidden_states_scale_global": hidden_states_global_scale,
            "gemm1_weights": gemm1_weights_quant,
            "gemm1_scales": None,
            "gemm1_scales_global": gemm1_global_scales,
            "gemm2_weights": gemm2_weights_quant,
            "gemm2_scales": None,
            "gemm2_scales_global": gemm2_global_scales,
        }

    def quantize_inputs(self, hidden_states, hidden_states_scale_global):
        """Quantize hidden states to FP8 per-tensor using pre-computed global scale."""
        # Quantize to FP8 per-tensor using pre-computed global scale factor
        hidden_states_quant, _ = quant_fp8_per_tensor(
            hidden_states, hidden_states_scale_global
        )

        return {
            "hidden_states": hidden_states_quant,
            "hidden_states_scale": None,
        }

    def prepare_static_weights_for_kernel(
        self,
        args_dequant,
        args,
        gemm1_weights_orig,
        gemm2_weights_orig,
        hidden_size,
        intermediate_size,
        num_experts,
        weight_processing,
    ):
        """Prepare quantized weights for kernel (done offline with weights)."""
        # FIXME: this depends on the kernel internals
        epilogue_tile_m = 128

        # Reorder rows of W1 for fused gated activation
        gemm1_weights_fp8_interleaved = []
        for i in range(num_experts):
            if is_gated_activation(args.activation_type):
                weights = reorder_rows_for_gated_act_gemm(args.gemm1_weights[i].clone())
            else:
                weights = args.gemm1_weights[i].clone()
            gemm1_weights_fp8_interleaved.append(weights)

        # Stack weights and scales for all experts
        gemm1_weights_fp8_interleaved = torch.stack(
            gemm1_weights_fp8_interleaved
        ).reshape(
            num_experts,
            (2 if is_gated_activation(args.activation_type) else 1) * intermediate_size,
            hidden_size,
        )

        # Shuffle weights and scaling factors for transposed mma output
        weight_layout = weight_processing["layout"]
        gemm1_weights_fp8_shuffled = []
        gemm2_weights_fp8_shuffled = []
        for i in range(num_experts):
            tmp_weights1 = shuffle_matrix_a(
                gemm1_weights_fp8_interleaved[i].view(torch.uint8), epilogue_tile_m
            )
            tmp_weights2 = shuffle_matrix_a(
                args.gemm2_weights[i].view(torch.uint8), epilogue_tile_m
            )
            if weight_layout == WeightLayout.BlockMajorK:
                block_k1, block_k2 = _default_block_major_k_bytes_for_prims_ts(
                    args, weight_processing, self.quant_mode
                )
                tmp_weights1 = convert_to_block_layout(tmp_weights1, block_k1)
                tmp_weights2 = convert_to_block_layout(tmp_weights2, block_k2)
            gemm1_weights_fp8_shuffled.append(tmp_weights1)
            gemm2_weights_fp8_shuffled.append(tmp_weights2)

        # Stack weights for all experts
        gemm1_weights_fp8_shuffled = torch.stack(gemm1_weights_fp8_shuffled).view(
            torch.float8_e4m3fn
        )
        gemm2_weights_fp8_shuffled = torch.stack(gemm2_weights_fp8_shuffled).view(
            torch.float8_e4m3fn
        )

        # Calculate scaling factors that depend on weights
        if is_gated_activation(args.activation_type):
            scale_c_fc1 = (
                args_dequant.c_global_sf
                * (1.0 / args.gemm1_scales_global)
                * (1.0 / args.hidden_states_scale_global)
            )
        else:
            scale_c_fc1 = torch.full_like(
                args.gemm1_scales_global, args_dequant.c_global_sf
            )
        scale_gate_fc1 = (1.0 / args.gemm1_scales_global) * (
            1.0 / args.hidden_states_scale_global
        )
        scale_c_fc2 = (1.0 / args_dequant.c_global_sf) * (
            1.0 / args.gemm2_scales_global
        )

        return {
            "gemm1_weights": gemm1_weights_fp8_shuffled,
            "gemm2_weights": gemm2_weights_fp8_shuffled,
            "scale_c_fc1": scale_c_fc1,
            "scale_gate_fc1": scale_gate_fc1,
            "scale_c_fc2": scale_c_fc2,
            "weight_layout": weight_layout,
        }

    def call_moe(
        self, static_data, hidden_states_orig, hidden_states_scale_global, **kwargs
    ):
        """Call MoE with runtime input quantization + kernel execution (done at runtime)."""
        expert_logits = kwargs["expert_logits"]
        routing_bias = kwargs["routing_bias"]
        num_experts = kwargs["num_experts"]
        top_k = kwargs["top_k"]
        n_groups = kwargs["n_groups"]
        top_k_groups = kwargs["top_k_groups"]
        intermediate_size = kwargs["intermediate_size"]
        routed_scaling = kwargs["routed_scaling"]
        routing_method_type = kwargs["routing_method_type"]
        enable_autotune = kwargs.get("enable_autotune", True)
        activation_type = kwargs["activation_type"]
        norm_topk_prob = kwargs.get("norm_topk_prob", True)
        gemm1_clamp_limit = kwargs.get("gemm1_clamp_limit")
        if (
            gemm1_clamp_limit is not None
            and activation_type == ActivationType.SwigluStep
        ):
            gemm1_clamp_limit = gemm1_clamp_limit / static_data["scale_gate_fc1"]
        moe_gemm_backend = kwargs.get("moe_gemm_backend", MoeGemmBackend.TRTLLM)
        moe_op = (
            prims_ts_fp8_per_tensor_scale_moe
            if moe_gemm_backend == MoeGemmBackend.PRIMS_TS
            else trtllm_fp8_per_tensor_scale_moe
        )

        # Quantize to FP8 per-tensor using pre-computed global scale factor
        hidden_states_fp8, _ = quant_fp8_per_tensor(
            hidden_states_orig, hidden_states_scale_global
        )

        # Use autotuner for optimal kernel selection
        with autotune(enable_autotune):
            op_kwargs = {}
            if moe_gemm_backend == MoeGemmBackend.PRIMS_TS:
                op_kwargs["weight_layout"] = static_data.get(
                    "weight_layout", WeightLayout.MajorK
                )
            else:
                op_kwargs["gemm1_clamp_limit"] = gemm1_clamp_limit
            output = moe_op(
                expert_logits,
                routing_bias,
                hidden_states_fp8,
                static_data["gemm1_weights"],
                static_data["scale_c_fc1"],
                static_data["scale_gate_fc1"],
                static_data["gemm2_weights"],
                static_data["scale_c_fc2"],
                num_experts,
                top_k,
                n_groups,
                top_k_groups,
                intermediate_size,
                0,
                num_experts,
                routed_scaling,
                routing_method_type
                == RoutingMethodType.Llama4,  # Use_routing_scales_on_input
                routing_method_type,
                tune_max_num_tokens=TUNE_MAX_NUM_TOKENS,
                activation_type=activation_type,
                norm_topk_prob=norm_topk_prob,
                **op_kwargs,
            )

        return output.to(torch.float)

    def compute_reference(self, args):
        """FP8 per-tensor reference implementation."""
        return run_moe_reference_per_tensor_scale_fp8(args)

    def get_tolerances(self):
        """Get FP8 per-tensor accuracy tolerances."""
        return {"atol": 0.1, "rtol": 0.85, "percent": 0.92}


# ====================================================================================
# FP8 Per-Channel Implementation
# ====================================================================================


class FP8PerChannelMoe(Moe):
    """FP8 MoE implementation with per-token activations and per-channel weights."""

    @property
    def quant_mode(self) -> QuantMode:
        return QuantMode.FP8_PER_CHANNEL

    def quantize_weights(self, gemm1_weights, gemm2_weights, hidden_states_sample):
        """Quantize weights to FP8 with one scale per output channel."""
        del hidden_states_sample
        gemm1_weights_quant, gemm1_per_channel_scales = quant_fp8_per_channel(
            gemm1_weights
        )
        gemm2_weights_quant, gemm2_per_channel_scales = quant_fp8_per_channel(
            gemm2_weights
        )

        return {
            "hidden_states_scale_global": None,
            "gemm1_weights": gemm1_weights_quant,
            "gemm1_scales": None,
            "gemm1_scales_global": None,
            "gemm1_per_channel_scales": gemm1_per_channel_scales,
            "gemm2_weights": gemm2_weights_quant,
            "gemm2_scales": None,
            "gemm2_scales_global": None,
            "gemm2_per_channel_scales": gemm2_per_channel_scales,
        }

    def quantize_inputs(self, hidden_states, hidden_states_scale_global):
        """Quantize hidden states to FP8 with dynamic per-token scales."""
        del hidden_states_scale_global
        hidden_states_quant, hidden_states_scale = quant_fp8_per_token(hidden_states)
        return {
            "hidden_states": hidden_states_quant,
            "hidden_states_scale": hidden_states_scale,
        }

    def prepare_static_weights_for_kernel(
        self,
        args_dequant,
        args,
        gemm1_weights_orig,
        gemm2_weights_orig,
        hidden_size,
        intermediate_size,
        num_experts,
        weight_processing,
    ):
        """Prepare quantized and shuffled weights for the kernel."""
        del args_dequant
        del gemm1_weights_orig, gemm2_weights_orig, hidden_size, weight_processing
        epilogue_tile_m = 128
        gated = is_gated_activation(args.activation_type)

        gemm1_weights_interleaved = (
            torch.stack(
                [
                    reorder_rows_for_gated_act_gemm(weight)
                    for weight in args.gemm1_weights
                ]
            )
            if gated
            else args.gemm1_weights
        )

        def shuffle_rows(tensors):
            return torch.stack(
                [shuffle_matrix_a(tensor, epilogue_tile_m) for tensor in tensors]
            )

        gemm1_weights_shuffled = shuffle_rows(
            gemm1_weights_interleaved.view(torch.uint8)
        ).view(torch.float8_e4m3fn)
        gemm2_weights_shuffled = shuffle_rows(
            args.gemm2_weights.view(torch.uint8)
        ).view(torch.float8_e4m3fn)

        gemm1_per_channel_scales = args.gemm1_per_channel_scales
        gemm2_per_channel_scales = args.gemm2_per_channel_scales

        if gated:
            scales = gemm1_per_channel_scales.reshape(num_experts, 2, intermediate_size)
            gemm1_per_channel_scales = torch.stack(
                (scales[:, 0], scales[:, 1]), dim=-1
            ).reshape(num_experts, -1)

        # The MetaFP8 row scales index the physically shuffled weight rows.
        # Apply the same permutation used by shuffle_matrix_a so each scale
        # remains paired with its output channel.
        gemm1_per_channel_scales = shuffle_rows(
            gemm1_per_channel_scales.unsqueeze(-1)
        ).squeeze(-1)
        gemm2_per_channel_scales = shuffle_rows(
            gemm2_per_channel_scales.unsqueeze(-1)
        ).squeeze(-1)

        gemm1_per_channel_weight_scale = 1.0 / gemm1_per_channel_scales
        gemm2_per_channel_weight_scale = 1.0 / gemm2_per_channel_scales
        unit_scale = torch.ones(
            (num_experts,),
            dtype=torch.float32,
            device=gemm1_per_channel_scales.device,
        )

        return {
            "gemm1_weights": gemm1_weights_shuffled,
            "gemm2_weights": gemm2_weights_shuffled,
            "gemm1_per_channel_weight_scale": gemm1_per_channel_weight_scale,
            "output1_scale_scalar": unit_scale,
            "output1_scale_gate_scalar": unit_scale,
            "gemm2_per_channel_weight_scale": gemm2_per_channel_weight_scale,
            "output2_scale_scalar": unit_scale,
        }

    def call_moe(
        self, static_data, hidden_states_orig, hidden_states_scale_global, **kwargs
    ):
        """Quantize the runtime input and execute the per-channel kernel."""
        routing_method_type = kwargs["routing_method_type"]
        input_quantized = self.quantize_inputs(
            hidden_states_orig, hidden_states_scale_global
        )

        with autotune(kwargs.get("enable_autotune", True)):
            output = trtllm_fp8_per_channel_scale_moe(
                (
                    kwargs["expert_logits"].to(torch.bfloat16)
                    if routing_method_type == RoutingMethodType.Llama4
                    else kwargs["expert_logits"]
                ),
                kwargs["routing_bias"],
                input_quantized["hidden_states"],
                input_quantized["hidden_states_scale"],
                static_data["gemm1_weights"],
                static_data["gemm1_per_channel_weight_scale"],
                static_data["output1_scale_scalar"],
                static_data["output1_scale_gate_scalar"],
                static_data["gemm2_weights"],
                static_data["gemm2_per_channel_weight_scale"],
                static_data["output2_scale_scalar"],
                kwargs["num_experts"],
                kwargs["top_k"],
                kwargs["n_groups"],
                kwargs["top_k_groups"],
                kwargs["intermediate_size"],
                0,
                kwargs["num_experts"],
                kwargs["routed_scaling"],
                routing_method_type == RoutingMethodType.Llama4,
                routing_method_type,
                tune_max_num_tokens=TUNE_MAX_NUM_TOKENS,
                activation_type=kwargs["activation_type"],
                norm_topk_prob=kwargs.get("norm_topk_prob", True),
            )

        return output.to(torch.float)

    def compute_reference(self, args):
        return run_moe_reference_per_channel_scale_fp8(args)

    def get_tolerances(self):
        return {"atol": 0.1, "rtol": 0.85, "percent": 0.925}


# ====================================================================================
# BF16 Implementation
# ====================================================================================


class BF16Moe(Moe):
    """BF16 MoE implementation."""

    @property
    def quant_mode(self) -> QuantMode:
        return QuantMode.BF16

    def quantize_weights(self, gemm1_weights, gemm2_weights, hidden_states_sample):
        """No scaling for weights."""
        return {
            "hidden_states_scale_global": None,
            "gemm1_weights": gemm1_weights.to(torch.bfloat16),
            "gemm1_scales": None,
            "gemm1_scales_global": None,
            "gemm2_weights": gemm2_weights.to(torch.bfloat16),
            "gemm2_scales": None,
            "gemm2_scales_global": None,
        }

    def quantize_inputs(self, hidden_states, *unused_args):
        """No scaling for hidden states."""
        return {
            "hidden_states": hidden_states.to(torch.bfloat16),
            "hidden_states_scale": None,
        }

    def prepare_static_weights_for_kernel(
        self,
        args_dequant,
        args,
        gemm1_weights_orig,
        gemm2_weights_orig,
        hidden_size,
        intermediate_size,
        num_experts,
        weight_processing,
    ):
        """Prepare quantized weights for kernel (done offline with weights)."""

        # Use shuffled weights with BlockMajorK layout for better performance
        use_shuffled_weight = weight_processing["use_shuffled_weight"]
        weight_layout = weight_processing["layout"]

        if use_shuffled_weight:
            # FIXME: this depends on the kernel internals
            epilogue_tile_m = 128

            # Reorder rows of W1 for fused gated activation and shuffle for both W1 and W2
            # Using cached permute index calculation can speed up weights preprocessing
            gemm1_weights_bf16_shuffled = []
            gemm2_weights_bf16_shuffled = []
            for i in range(num_experts):
                permute_indices = _maybe_get_cached_w3_w1_permute_indices(
                    self._cache_permute_indices,
                    args.gemm1_weights[i].view(torch.uint8),
                    epilogue_tile_m,
                    is_gated_act_gemm=is_gated_activation(args.activation_type),
                )
                tmp_weights1 = (
                    args.gemm1_weights[i]
                    .view(torch.uint8)[permute_indices.to(args.gemm1_weights.device)]
                    .contiguous()
                )

                permute_indices = get_w2_permute_indices_with_cache(
                    self._cache_permute_indices,
                    args.gemm2_weights[i].view(torch.uint8),
                    epilogue_tile_m,
                    is_gated_act_gemm=is_gated_activation(args.activation_type),
                )
                tmp_weights2 = (
                    args.gemm2_weights[i]
                    .view(torch.uint8)[permute_indices.to(args.gemm2_weights.device)]
                    .contiguous()
                )

                if weight_layout == WeightLayout.BlockMajorK:
                    block_k1, block_k2 = _default_block_major_k_bytes_for_prims_ts(
                        args, weight_processing, self.quant_mode
                    )
                    tmp_weights1 = convert_to_block_layout(
                        tmp_weights1.view(torch.uint8), block_k1
                    )
                    tmp_weights2 = convert_to_block_layout(
                        tmp_weights2.view(torch.uint8), block_k2
                    )
                # MajorK shuffled weights are used directly by the Prims-TS path.

                gemm1_weights_bf16_shuffled.append(tmp_weights1.view(torch.bfloat16))
                gemm2_weights_bf16_shuffled.append(tmp_weights2.view(torch.bfloat16))

            # Stack weights for all experts
            gemm1_weights_bf16_shuffled = (
                torch.stack(gemm1_weights_bf16_shuffled)
                .view(torch.bfloat16)
                .contiguous()
            )
            gemm2_weights_bf16_shuffled = (
                torch.stack(gemm2_weights_bf16_shuffled)
                .view(torch.bfloat16)
                .contiguous()
            )

            return {
                "gemm1_weights": gemm1_weights_bf16_shuffled,
                "gemm2_weights": gemm2_weights_bf16_shuffled,
                "use_shuffled_weight": use_shuffled_weight,
                "weight_layout": weight_layout,
            }

    def call_moe(
        self, static_data, hidden_states_orig, hidden_states_scale_global, **kwargs
    ):
        """Call MoE with runtime input quantization + kernel execution (done at runtime).

        When a ``gemm1_lora_delta`` is set we route through
        :func:`trtllm_bf16_routed_moe` instead — the non-routed entry point
        deliberately doesn't expose LoRA so that the LoRA backbone and the MoE
        cannot disagree on top-k.
        """
        expert_logits = kwargs["expert_logits"]
        routing_bias = kwargs["routing_bias"]
        num_experts = kwargs["num_experts"]
        top_k = kwargs["top_k"]
        n_groups = kwargs["n_groups"]
        top_k_groups = kwargs["top_k_groups"]
        intermediate_size = kwargs["intermediate_size"]
        routed_scaling = kwargs["routed_scaling"]
        routing_method_type = kwargs["routing_method_type"]
        enable_autotune = kwargs.get("enable_autotune", True)
        activation_type = kwargs["activation_type"]
        norm_topk_prob = kwargs.get("norm_topk_prob", True)
        gemm1_lora_delta = kwargs.get("gemm1_lora_delta")
        gemm1_alpha = kwargs.get("gemm1_alpha")
        gemm1_beta = kwargs.get("gemm1_beta")
        gemm1_clamp_limit = kwargs.get("gemm1_clamp_limit")
        permute_info = kwargs.get("permute_info")
        moe_gemm_backend = kwargs.get("moe_gemm_backend", MoeGemmBackend.TRTLLM)
        moe_fn = (
            prims_ts_bf16_moe
            if moe_gemm_backend == MoeGemmBackend.PRIMS_TS
            else trtllm_bf16_moe
        )

        # Use autotuner for optimal kernel selection
        with autotune(enable_autotune):
            if gemm1_lora_delta is not None:
                if moe_gemm_backend == MoeGemmBackend.PRIMS_TS:
                    pytest.skip("Prims-TS BF16 MoE does not support gemm1_lora_delta")
                packed_topk_ids = pack_topk_for_routed_moe(
                    permute_info["topKIndices"], permute_info["topKLogits"]
                )
                output = trtllm_bf16_routed_moe(
                    packed_topk_ids,
                    hidden_states_orig,
                    static_data["gemm1_weights"],
                    static_data["gemm2_weights"],
                    num_experts,
                    top_k,
                    n_groups,
                    top_k_groups,
                    intermediate_size,
                    0,
                    num_experts,
                    routed_scaling,
                    use_shuffled_weight=static_data["use_shuffled_weight"],
                    weight_layout=static_data["weight_layout"],
                    routing_method_type=routing_method_type,
                    tune_max_num_tokens=TUNE_MAX_NUM_TOKENS,
                    activation_type=activation_type,
                    gemm1_lora_delta=gemm1_lora_delta,
                    gemm1_alpha=gemm1_alpha,
                    gemm1_beta=gemm1_beta,
                    gemm1_clamp_limit=gemm1_clamp_limit,
                )
            else:
                output = moe_fn(
                    expert_logits,  # float
                    routing_bias,
                    hidden_states_orig,
                    static_data["gemm1_weights"],
                    static_data["gemm2_weights"],
                    num_experts,
                    top_k,
                    n_groups,
                    top_k_groups,
                    intermediate_size,
                    0,
                    num_experts,
                    routed_scaling,
                    use_shuffled_weight=static_data["use_shuffled_weight"],
                    weight_layout=static_data["weight_layout"],
                    routing_method_type=routing_method_type,
                    tune_max_num_tokens=TUNE_MAX_NUM_TOKENS,
                    activation_type=activation_type,
                    norm_topk_prob=norm_topk_prob,
                    gemm1_alpha=gemm1_alpha,
                    gemm1_beta=gemm1_beta,
                    gemm1_clamp_limit=gemm1_clamp_limit,
                )
        if isinstance(output, list):
            if kwargs.get("return_full_output", False):
                return output
            return output[0].to(torch.float)
        return output.to(torch.float)

    def compute_reference(self, args):
        """BF16 reference implementation."""
        return run_moe_reference_bf16(args)

    def get_tolerances(self):
        """Get BF16 accuracy tolerances."""
        return {"atol": 0.1, "rtol": 0.85, "percent": 0.925}


# ====================================================================================
# Quantizer Factory
# ====================================================================================
def get_moe_impl(quant_mode: QuantMode):
    """Factory function to get the appropriate MoE implementation."""
    if quant_mode == QuantMode.FP8_BLOCK_SCALE_DEEPSEEK:
        return FP8BlockScaleMoe(
            fp8_quantization_type=QuantMode.FP8_BLOCK_SCALE_DEEPSEEK
        )
    elif quant_mode == QuantMode.FP8_BLOCK_SCALE_MXFP8:
        return FP8BlockScaleMoe(fp8_quantization_type=QuantMode.FP8_BLOCK_SCALE_MXFP8)
    elif quant_mode == QuantMode.FP8_PER_TENSOR:
        return FP8PerTensorMoe()
    elif quant_mode == QuantMode.FP8_PER_CHANNEL:
        return FP8PerChannelMoe()
    else:
        return FP4Moe(quant_mode)


class moe_args:
    """Arguments container for MoE operations."""

    def __init__(
        self,
        num_tokens,
        num_experts,
        hidden_size,
        intermediate_size,
        top_k,
        padding,
        hidden_states,
        hidden_states_scale,
        hidden_states_scale_global,
        expert_logits,
        gemm1_weights,
        gemm1_scales,
        gemm1_scales_global,
        gemm2_weights,
        gemm2_scales,
        gemm2_scales_global,
        permute_info,
        use_routing_scales_on_input,
        activation_type,
        gemm1_bias=None,
        gemm2_bias=None,
        gemm1_lora_delta=None,
        gemm1_alpha=None,
        gemm1_beta=None,
        gemm1_clamp_limit=None,
        gemm1_per_channel_scales=None,
        gemm2_per_channel_scales=None,
    ):
        self.num_tokens = num_tokens
        self.num_experts = num_experts
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.top_k = top_k
        self.padding = padding
        self.hidden_states = hidden_states
        self.hidden_states_scale = hidden_states_scale
        self.hidden_states_scale_global = hidden_states_scale_global
        self.expert_logits = expert_logits
        self.gemm1_weights = gemm1_weights
        self.gemm1_scales = gemm1_scales
        self.gemm1_scales_global = gemm1_scales_global
        self.gemm2_weights = gemm2_weights
        self.gemm2_scales = gemm2_scales
        self.gemm2_scales_global = gemm2_scales_global
        self.permute_info = permute_info
        self.use_routing_scales_on_input = use_routing_scales_on_input
        self.activation_type = activation_type
        self.gemm1_bias = gemm1_bias
        self.gemm2_bias = gemm2_bias
        self.gemm1_lora_delta = gemm1_lora_delta
        self.gemm1_alpha = gemm1_alpha
        self.gemm1_beta = gemm1_beta
        self.gemm1_clamp_limit = gemm1_clamp_limit
        self.gemm1_per_channel_scales = gemm1_per_channel_scales
        self.gemm2_per_channel_scales = gemm2_per_channel_scales


class moe_args_dequant:
    """Arguments container for dequantized MoE operations."""

    def __init__(
        self,
        num_tokens,
        num_experts,
        hidden_size,
        intermediate_size,
        top_k,
        padding,
        hidden_states,
        expert_logits,
        gemm1_weights,
        gemm2_weights,
        permute_info,
        use_routing_scales_on_input,
        activation_type,
        hidden_states_scale=None,
        gemm1_bias=None,
        gemm2_bias=None,
        gemm1_lora_delta=None,
        gemm1_alpha=None,
        gemm1_beta=None,
        gemm1_clamp_limit=None,
    ):
        self.num_tokens = num_tokens
        self.num_experts = num_experts
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.top_k = top_k
        self.padding = padding
        self.hidden_states = hidden_states
        self.expert_logits = expert_logits
        self.gemm1_weights = gemm1_weights
        self.gemm2_weights = gemm2_weights
        self.permute_info = permute_info
        self.use_routing_scales_on_input = use_routing_scales_on_input
        self.activation_type = activation_type
        self.hidden_states_scale = hidden_states_scale
        self.gemm1_bias = gemm1_bias
        self.gemm2_bias = gemm2_bias
        self.gemm1_lora_delta = gemm1_lora_delta
        self.gemm1_alpha = gemm1_alpha
        self.gemm1_beta = gemm1_beta
        self.gemm1_clamp_limit = gemm1_clamp_limit


def routing_reference(expertLogits, topK, padding, num_fused_shared_experts=0):
    """Reference routing implementation for permutation calculation."""
    originalDevice = expertLogits.device
    expertLogits = expertLogits.cpu()
    numTokens, numExperts = expertLogits.shape
    assert topK <= numExperts

    numTotalExperts = numExperts + num_fused_shared_experts
    totalExpertsPerToken = topK + num_fused_shared_experts

    numTokensPerExpert = torch.zeros(numTotalExperts, dtype=torch.int64)
    expandedTokenIdxToExpert = -torch.ones(
        numTokens * totalExpertsPerToken, dtype=torch.int64
    )
    expandedTokenIdxToIdxInExpert = -torch.ones(
        numTokens * totalExpertsPerToken, dtype=torch.int64
    )

    topKLogits, topKIndices = torch.topk(expertLogits, topK, dim=1)
    if num_fused_shared_experts > 0:
        sharedLogits = torch.ones(
            numTokens, num_fused_shared_experts, dtype=topKLogits.dtype
        )
        topKLogits = torch.cat((topKLogits, sharedLogits), dim=1)
        sharedIndices = (
            torch.arange(
                numExperts,
                numExperts + num_fused_shared_experts,
                dtype=topKIndices.dtype,
            )
            .unsqueeze(0)
            .expand(numTokens, -1)
        )
        topKIndices = torch.cat((topKIndices, sharedIndices), dim=1)

    for tokenIdx in range(numTokens):
        for k in range(totalExpertsPerToken):
            expandedIdx = tokenIdx * totalExpertsPerToken + k
            expertIndex = topKIndices[tokenIdx, k]
            expandedTokenIdxToExpert[expandedIdx] = expertIndex
            expandedTokenIdxToIdxInExpert[expandedIdx] = numTokensPerExpert[expertIndex]
            numTokensPerExpert[expertIndex] += 1

    paddedTokensPerExpertPrefixSum = torch.zeros(numTotalExperts + 1, dtype=torch.int64)
    for ii in range(numTotalExperts):

        def divUpMul(a, b):
            return (a + b - 1) // b * b

        paddedTokensPerExpertPrefixSum[ii + 1] = paddedTokensPerExpertPrefixSum[
            ii
        ] + divUpMul(numTokensPerExpert[ii], padding)
    permutedBufferSize = paddedTokensPerExpertPrefixSum[numTotalExperts]

    expandedTokenIdxToPermutedIdx = -torch.ones(
        numTokens * totalExpertsPerToken, dtype=torch.int64
    )
    permutedIdxToExpandedIdx = -torch.ones(permutedBufferSize, dtype=torch.int64)
    permutedIdxToTokenIdx = -torch.ones(permutedBufferSize, dtype=torch.int64)
    for tokenIdx in range(numTokens):
        for k in range(totalExpertsPerToken):
            expandedIdx = tokenIdx * totalExpertsPerToken + k
            expert = expandedTokenIdxToExpert[expandedIdx]
            offsetWithinExpert = expandedTokenIdxToIdxInExpert[expandedIdx]
            offsetForExpert = paddedTokensPerExpertPrefixSum[expert]
            permutedIdx = offsetForExpert + offsetWithinExpert

            expandedTokenIdxToPermutedIdx[expandedIdx] = permutedIdx
            permutedIdxToExpandedIdx[permutedIdx] = expandedIdx
            permutedIdxToTokenIdx[permutedIdx] = tokenIdx
    return {
        "paddedTokensPerExpertPrefixSum": paddedTokensPerExpertPrefixSum.to(
            originalDevice
        ),
        "permutedBufferSize": permutedBufferSize.item(),
        "expandedTokenIdxToPermutedIdx": expandedTokenIdxToPermutedIdx.to(
            originalDevice
        ),
        "permutedIdxToExpandedIdx": permutedIdxToExpandedIdx.to(originalDevice),
        "numTokensPerExpert": numTokensPerExpert.to(originalDevice),
        "expandedTokenIdxToExpert": expandedTokenIdxToExpert.to(originalDevice),
        "topKLogits": topKLogits.to(originalDevice),
        "permutedIdxToTokenIdx": permutedIdxToTokenIdx.to(originalDevice),
        "topKIndices": topKIndices.to(originalDevice),
    }


def noaux_tc_ref(logits, bias, n_group, topk_group, top_k, routed_scaling_factor):
    """DeepSeek-style no-aux routing reference implementation."""
    scores = F.sigmoid(logits)
    scores_with_bias = scores + bias
    if n_group > 1:
        scores_shape = list(scores_with_bias.shape)
        group_scores = torch.sum(
            torch.topk(
                scores_with_bias.view(
                    scores_shape[:-1] + [n_group, scores_shape[-1] // n_group]
                ),
                k=2,
                dim=-1,
                largest=True,
                sorted=True,
            )[0],
            dim=-1,
        )
        _, group_idx = torch.topk(
            group_scores, k=topk_group, dim=-1, largest=True, sorted=True
        )
        group_mask = torch.zeros_like(group_scores, dtype=torch.bool)
        group_mask.scatter_(-1, group_idx, True)
        score_mask = (
            group_mask.unsqueeze(-1)
            .expand(scores_shape[:-1] + [n_group, scores_shape[-1] // n_group])
            .reshape(scores_shape)
        )
        # A routing bias can make scores negative. Zero-masking would let an
        # unselected expert outrank a valid negative score in the selected group.
        scores_with_bias = scores_with_bias.masked_fill(~score_mask, float("-inf"))

    _, topk_idx = torch.topk(
        scores_with_bias, k=top_k, dim=-1, largest=True, sorted=True
    )
    new_mask = torch.zeros_like(scores)
    new_mask.scatter_(-1, topk_idx, 1)
    scores = scores * new_mask
    score_sum = torch.sum(scores, dim=-1, keepdim=True) + 1e-20
    scores = scores / score_sum * routed_scaling_factor
    return scores


def routing_reference_no_aux(
    expert_logits,
    routing_bias,
    top_k,
    n_groups,
    top_k_groups,
    routed_scaling,
    padding,
    use_routing_scales_on_input=False,
    num_fused_shared_experts=0,
):
    """Tiered TopK routing used by DeepSeek."""
    routing_logits = expert_logits.to(dtype=torch.float, device="cuda")
    if use_routing_scales_on_input:
        # if using routing scales on input, topK == 1 and the score is a plain sigmoid
        scores = F.sigmoid(routing_logits)
    else:
        scores = noaux_tc_ref(
            routing_logits, routing_bias, n_groups, top_k_groups, top_k, routed_scaling
        )
    permute_info = routing_reference(scores, top_k, padding, num_fused_shared_experts)
    return permute_info, scores


def routing_reference_default(expert_logits, top_k, num_experts, padding):
    """Softmax -> TopK routing reference (Default method)."""
    scores = torch.nn.functional.softmax(expert_logits.float(), dim=-1)
    topk_values, topk_idx = torch.topk(scores, k=top_k, dim=-1)
    topk_values = topk_values.to(expert_logits.dtype)

    scores = torch.zeros_like(scores, dtype=expert_logits.dtype)
    for i in range(topk_idx.shape[0]):
        for j in range(topk_idx.shape[1]):
            scores[i, topk_idx[i, j]] = topk_values[i, j]
    permute_info = routing_reference(scores, top_k, padding)
    return permute_info, scores


def routing_reference_renormalize(expert_logits, top_k, num_experts, padding):
    """TopK -> Softmax routing reference."""
    topk_values, topk_idx = torch.topk(expert_logits, k=top_k, dim=-1)
    topk_values = torch.nn.functional.softmax(topk_values.float(), dim=-1)

    new_mask = torch.zeros_like(expert_logits)
    new_mask.scatter_(-1, topk_idx, 1)
    scores = expert_logits * new_mask

    for i in range(topk_idx.shape[0]):
        for j in range(topk_idx.shape[1]):
            scores[i, topk_idx[i, j]] = topk_values[i, j]
    permute_info = routing_reference(scores, top_k, padding)
    return permute_info, scores


def routing_reference_renormalize_naive(expert_logits, top_k, num_experts, padding):
    """Softmax->TopK -> Normalize routing reference."""
    norm_topk_prob = True
    scores = torch.nn.functional.softmax(expert_logits.float(), dim=-1)
    topk_values, topk_idx = torch.topk(scores, k=top_k, dim=-1)

    if norm_topk_prob:  # only diff with mixtral sparse moe block!
        topk_values /= topk_values.sum(dim=-1, keepdim=True)
    topk_values = topk_values.to(expert_logits.dtype)
    scores = scores.to(expert_logits.dtype)

    new_mask = torch.zeros_like(expert_logits)
    new_mask.scatter_(-1, topk_idx, 1)
    scores = expert_logits * new_mask

    for i in range(topk_idx.shape[0]):
        for j in range(topk_idx.shape[1]):
            scores[i, topk_idx[i, j]] = topk_values[i, j]
    permute_info = routing_reference(scores, top_k, padding)
    return permute_info, scores


def routing_reference_topk(expert_logits, top_k, num_experts, padding):
    """TopK only (no softmax) routing reference."""
    topk_values, topk_idx = torch.topk(expert_logits, k=top_k, dim=-1)

    new_mask = torch.zeros_like(expert_logits)
    new_mask.scatter_(-1, topk_idx, 1)
    scores = expert_logits * new_mask

    for i in range(topk_idx.shape[0]):
        for j in range(topk_idx.shape[1]):
            scores[i, topk_idx[i, j]] = topk_values[i, j]
    permute_info = routing_reference(scores, top_k, padding)
    return permute_info, scores


def routing_reference_sigmoid_renorm(
    expert_logits, top_k, num_experts, padding, norm_topk_prob=True
):
    """Sigmoid -> TopK -> Renormalize routing reference."""
    sigmoid_scores = torch.sigmoid(expert_logits.float())
    topk_values, topk_idx = torch.topk(sigmoid_scores, k=top_k, dim=-1)

    if norm_topk_prob:
        topk_values = topk_values / (topk_values.sum(dim=-1, keepdim=True) + 1e-20)
    topk_values = topk_values.to(expert_logits.dtype)

    scores = torch.zeros_like(sigmoid_scores, dtype=expert_logits.dtype)
    for i in range(topk_idx.shape[0]):
        for j in range(topk_idx.shape[1]):
            scores[i, topk_idx[i, j]] = topk_values[i, j]
    permute_info = routing_reference(scores, top_k, padding)
    return permute_info, scores


def routing_reference_topk_sigmoid(expert_logits, top_k, num_experts, padding):
    """TopK -> Sigmoid routing reference.

    Selection ranks the raw logits; sigmoid is applied only to the survivors.
    Sigmoid is monotonic, so this picks the same experts as
    ``routing_reference_sigmoid_renorm(norm_topk_prob=False)`` unless the
    logits are large enough for sigmoid to saturate to exactly 1.0.
    """
    topk_values, topk_idx = torch.topk(expert_logits, k=top_k, dim=-1)
    topk_values = torch.sigmoid(topk_values.float()).to(expert_logits.dtype)

    scores = torch.zeros_like(expert_logits)
    for i in range(topk_idx.shape[0]):
        for j in range(topk_idx.shape[1]):
            scores[i, topk_idx[i, j]] = topk_values[i, j]
    permute_info = routing_reference(scores, top_k, padding)
    return permute_info, scores


def routing_reference_minimax2(
    expert_logits, routing_bias, top_k, num_experts, padding, routed_scaling_factor
):
    """Sigmoid + Bias -> TopK -> ScaledSumNormalize routing reference (MiniMax2).
    Bias affects expert selection but NOT the final weights.
    Weights = sigmoid(logit) / (sum_of_selected_sigmoid + 1e-20) * routed_scaling_factor.
    """
    sigmoid_scores = torch.sigmoid(expert_logits.float())
    selection_scores = sigmoid_scores.clone()
    if routing_bias is not None:
        selection_scores = selection_scores + routing_bias.float()
    _, topk_idx = torch.topk(selection_scores, k=top_k, dim=-1)

    # Weights use un-biased sigmoid scores
    raw_weights = torch.gather(sigmoid_scores, -1, topk_idx)
    raw_weights = raw_weights / (raw_weights.sum(dim=-1, keepdim=True) + 1e-20)
    if routed_scaling_factor is not None:
        raw_weights = raw_weights * routed_scaling_factor
    raw_weights = raw_weights.to(expert_logits.dtype)

    scores = torch.zeros_like(sigmoid_scores, dtype=expert_logits.dtype)
    for i in range(topk_idx.shape[0]):
        for j in range(topk_idx.shape[1]):
            scores[i, topk_idx[i, j]] = raw_weights[i, j]
    permute_info = routing_reference(scores, top_k, padding)
    return permute_info, scores


def routing_reference_logit_bias_sigmoid(
    expert_logits,
    routing_bias,
    top_k,
    num_experts,
    padding,
    routed_scaling_factor,
    renormalize,
):
    """TopK(logits + bias) -> Sigmoid(logits) [-> Renormalize] -> Scale reference
    (LogitBiasSigmoidRenorm / LogitBiasSigmoid).
    The bias is added to the logits for expert selection only; the weights are the
    un-biased sigmoid(logits), optionally divided by (their sum + 1e-20), times
    routed_scaling_factor.
    """
    logits = expert_logits.float()
    _, topk_idx = torch.topk(logits + routing_bias.float(), k=top_k, dim=-1)

    raw_weights = torch.sigmoid(logits).gather(-1, topk_idx)
    if renormalize:
        raw_weights = raw_weights / (raw_weights.sum(dim=-1, keepdim=True) + 1e-20)
    if routed_scaling_factor is not None:
        raw_weights = raw_weights * routed_scaling_factor
    raw_weights = raw_weights.to(expert_logits.dtype)

    scores = torch.zeros_like(logits, dtype=expert_logits.dtype)
    scores.scatter_(1, topk_idx, raw_weights)
    permute_info = routing_reference(scores, top_k, padding)
    return permute_info, scores


def check_accuracy(a, b, atol, rtol, percent):
    """Unified accuracy checking function with detailed error reporting."""
    if not torch.isfinite(a).all():
        raise Exception("Non-finite values in reference output")
    if not torch.isfinite(b).all():
        raise Exception("Non-finite values in actual output")
    assert a.shape == b.shape, f"Shape mismatch: {a.shape} vs {b.shape}"

    close = torch.isclose(a, b, atol=atol, rtol=rtol)
    match_ratio = close.float().mean()
    if match_ratio >= percent:
        return

    mismatch_percent = 1.0 - match_ratio.item()
    if mismatch_percent > 1 - percent:
        raise Exception(
            f"Mismatch percentage is {mismatch_percent:.4f} for rtol {rtol} "
            f"(threshold: {1 - percent:.4f})"
        )


# ====================================================================================
# FP4 Quantization Functions
# ====================================================================================


def calculate_fp4_global_scale_factor(tensor, use_ue8m0=False):
    """
    Calculate FP4 global scale factor for a tensor.

    NOTE: In production, global scale factors are typically obtained offline during:
    - Post-Training Quantization (PTQ) calibration process
    - Quantization-Aware Training (QAT) process

    This function is used here for testing/reference purposes.
    Formula: (448 * 6) represents max representable value in FP4 format.
    """
    if use_ue8m0:
        return torch.tensor(1.0, dtype=torch.float32)
    else:
        return (448 * 6) / tensor.float().abs().nan_to_num().max()


def e2m1_and_ufp8_scale_batches(
    mat_fp4: torch.Tensor,
    scale_tensor: torch.Tensor,
    global_scale_tensor: torch.Tensor,
    sf_vec_size: int,
    ufp8_type: int = 1,
):
    """Batch FP4 dequantization helper."""
    num_batches = mat_fp4.size(0)
    scale_tensor = scale_tensor.view(num_batches, -1)

    tensors = [
        e2m1_and_ufp8sf_scale_to_float(
            mat_fp4[b, :, :].cpu(),
            scale_tensor[b, :].cpu().reshape(-1),
            global_scale_tensor[b].cpu(),
            sf_vec_size,
            ufp8_type,
            True,  # is_sf_swizzled_layout
        )
        for b in range(num_batches)
    ]

    result = torch.stack(tensors)
    return result


def quant_fp4(a, a_global_sf, use_ue8m0=False, is_sf_swizzled_layout=True):
    """
    Quantize FP4 with pre-computed global scale factor.

    This function expects global scale factors that have been pre-computed offline
    during PTQ/QAT calibration process. The global scale factor should NOT be
    computed at runtime to avoid performance overhead.

    Pure function - same inputs always produce same outputs.
    """
    sf_vec_size = 32 if use_ue8m0 else 16

    a_fp4, a_sf = fp4_quantize(
        a.cuda(), a_global_sf.cuda(), sf_vec_size, use_ue8m0, is_sf_swizzled_layout
    )

    return a_fp4, a_sf, a_global_sf


def quant_fp4_batches(a, num_experts, use_ue8m0=False, is_sf_swizzled_layout=True):
    """FP4 batch quantization function with centralized global scale factor calculation."""
    quant_a = []
    sfs = []
    global_sfs = []
    for i in range(num_experts):
        # Use centralized global scale factor calculation
        a_global_sf = calculate_fp4_global_scale_factor(a[i], use_ue8m0)
        a_fp4, a_sf, _ = quant_fp4(a[i], a_global_sf, use_ue8m0, is_sf_swizzled_layout)
        quant_a.append(a_fp4)
        sfs.append(a_sf)
        global_sfs.append(a_global_sf)

    result_quant_a = torch.stack(quant_a)
    result_sfs = torch.stack(sfs)
    result_global_sfs = torch.stack(global_sfs)

    return result_quant_a, result_sfs, result_global_sfs


def quant_dequant_fp4(a, use_ue8m0=False, is_sf_swizzled_layout=True):
    """FP4 quantize-dequantize roundtrip function with centralized global scale factor calculation."""
    # Use centralized global scale factor calculation
    a_global_sf = calculate_fp4_global_scale_factor(a, use_ue8m0)
    sf_vec_size = 32 if use_ue8m0 else 16

    a_fp4, a_sf = fp4_quantize(
        a.cuda(), a_global_sf.cuda(), sf_vec_size, use_ue8m0, is_sf_swizzled_layout
    )

    a_pt = e2m1_and_ufp8sf_scale_to_float(
        a_fp4.cpu(),
        a_sf.cpu().reshape(-1),
        (1 / a_global_sf).cpu(),
        sf_vec_size,
        1 if not use_ue8m0 else 0,  # ufp8_type
        is_sf_swizzled_layout,
    )

    return a_pt.cuda(), a_global_sf


# ====================================================================================
# FP8 Quantization Functions
# ====================================================================================


def calculate_fp8_global_scale_factor(tensor):
    """
    Calculate FP8 global scale factor for a tensor.

    NOTE: In production, global scale factors are typically obtained offline during:
    - Post-Training Quantization (PTQ) calibration process
    - Quantization-Aware Training (QAT) process

    This function is used here for testing/reference purposes.
    Formula: 448 represents max representable value in FP8 E4M3 format.
    """
    return 448 / tensor.float().abs().nan_to_num().max()


def quant_fp8_per_tensor(a, a_global_sf):
    """
    Quantize FP8 per-tensor with pre-computed global scale factor.

    This function expects global scale factors that have been pre-computed offline
    during PTQ/QAT calibration process. The global scale factor should NOT be
    computed at runtime to avoid performance overhead.

    Pure function - same inputs always produce same outputs.
    """
    a_fp8 = (a * a_global_sf).to(torch.float8_e4m3fn)
    return a_fp8, a_global_sf


def quant_fp8_per_token(a):
    """FP8 dynamic per-token quantization returning the dequant multiplier."""
    max_abs = a.float().abs().nan_to_num().amax(dim=-1, keepdim=True)
    per_token_scales = max_abs.clamp(min=1e-12) / 448.0
    a_fp8 = (a.float() / per_token_scales).to(torch.float8_e4m3fn)
    return a_fp8, per_token_scales


def quant_fp8_per_tensor_batches(a):
    """FP8 per-tensor batch quantization function with centralized global scale factor calculation."""
    num_batches = a.size(0)
    a_quant = []
    a_scales = []

    for i in range(num_batches):
        # Use centralized global scale factor calculation
        a_global_sf = calculate_fp8_global_scale_factor(a[i])
        a_fp8, _ = quant_fp8_per_tensor(a[i], a_global_sf)
        a_quant.append(a_fp8)
        a_scales.append(a_global_sf)

    result_a_quant = torch.stack(a_quant)
    result_a_scales = torch.stack(a_scales)

    return result_a_quant, result_a_scales


def quant_fp8_per_channel(a):
    """FP8 per-channel weight quantization."""
    max_abs = a.float().abs().nan_to_num().amax(dim=-1)
    per_channel_scales = 448.0 / max_abs.clamp(min=1e-12)
    a_fp8 = (a.float() * per_channel_scales.unsqueeze(-1)).to(torch.float8_e4m3fn)
    return a_fp8, per_channel_scales


def quant_dequant_per_tensor_fp8(a):
    """FP8 per-tensor quantize-dequantize roundtrip function with centralized global scale factor calculation."""
    # Use centralized global scale factor calculation
    a_global_sf = calculate_fp8_global_scale_factor(a)
    a_fp8, _ = quant_fp8_per_tensor(a, a_global_sf)
    a_pt = a_fp8.to(torch.float) / a_global_sf
    return a_pt.cuda(), a_global_sf


def dequant_reference_dsfp8(input, scale, transpose_scale, block_m, block_n):
    """Reference FP8 block-scale dequantization."""
    input = input.to(torch.float)
    scale = scale.to(torch.float)
    if transpose_scale:
        scale = scale.t()

    m, n = input.shape
    m_tile = 128 if block_m else 1
    n_tile = 128 if block_n else 1

    assert m % m_tile == 0
    assert n % n_tile == 0
    assert scale.shape == (m // m_tile, n // n_tile)

    # Expand scale to match input dimensions using tensor operations
    if m_tile > 1:
        scale = torch.repeat_interleave(scale, m_tile, dim=0)
    if n_tile > 1:
        scale = torch.repeat_interleave(scale, n_tile, dim=1)

    # Element-wise multiplication (equivalent to the nested loop logic)
    output = input * scale
    return output


def mxfp8_quantize_batches(a, is_swizzling=True):
    """MxFp8 batch quantization function with centralized global scale factor calculation."""
    num_batches = a.size(0)
    a_quant = []
    a_scales = []
    for i in range(num_batches):
        mx_fp8_quant, mx_fp8_scale = mxfp8_quantize(a[i], is_swizzling)
        a_quant.append(mx_fp8_quant)
        a_scales.append(mx_fp8_scale.view(torch.uint8))

    result_a_quant = torch.stack(a_quant)
    result_a_scales = torch.stack(a_scales)

    return result_a_quant, result_a_scales


def mxfp8_dequantize_batches(a, a_scales, is_swizzling=True):
    """MxFp8 batch dequantization function."""
    num_batches = a.size(0)
    a_dequant = []
    for i in range(num_batches):
        mx_fp8_dequant = mxfp8_dequantize_host(
            a[i].cpu().view(torch.uint8),
            a_scales[i].cpu().view(torch.uint8).reshape(-1),
            is_swizzling,
        )
        a_dequant.append(mx_fp8_dequant.cuda())

    result_a_dequant = torch.stack(a_dequant)

    return result_a_dequant


# ====================================================================================
# Common MoE Reference Implementation
# ====================================================================================


def situ_activation_reference(
    x0: torch.Tensor,
    x1: torch.Tensor,
    *,
    alpha: Union[float, torch.Tensor] = 1.0,
    beta: Union[float, torch.Tensor] = 1.0,
    clamp_limit: Optional[Union[float, torch.Tensor]] = None,
) -> torch.Tensor:
    """Reference for TRTLLM-Gen SiTU v2 (linear x0, gate x1)."""
    if clamp_limit is not None:
        x0 = torch.clamp(x0, min=-clamp_limit, max=clamp_limit)
        x1 = torch.clamp(x1, max=clamp_limit)
    left = beta * torch.tanh(x0 / beta)
    right = alpha * torch.tanh(x1 / alpha) * torch.sigmoid(x1)
    return left * right


def run_moe_dequant(args, quant_mode: QuantMode):
    """Common dequantized MoE reference implementation."""
    # Permute
    total_num_padded_tokens = args.permute_info["permutedBufferSize"]
    expanded_idx_to_permuted_idx = args.permute_info[
        "expandedTokenIdxToPermutedIdx"
    ].cpu()
    num_tokens_per_expert = args.permute_info["numTokensPerExpert"].cpu()
    permute_output = torch.full(
        (total_num_padded_tokens, args.hidden_size), float("nan"), device="cuda"
    ).to(torch.float)
    for i in range(args.num_tokens):
        for j in range(args.top_k):
            permuted_idx = expanded_idx_to_permuted_idx[i * args.top_k + j]
            permute_output[permuted_idx] = args.hidden_states[i]

    # Gemm1
    gemm1_output = torch.full(
        (
            total_num_padded_tokens,
            (2 if is_gated_activation(args.activation_type) else 1)
            * args.intermediate_size,
        ),
        float("nan"),
        device="cuda",
    ).to(torch.float)
    i = 0
    for expert_idx in range(args.num_experts):
        my_num_tokens = num_tokens_per_expert[expert_idx]
        if my_num_tokens == 0:
            continue
        my_a = permute_output[i : i + my_num_tokens]
        my_b = args.gemm1_weights[expert_idx]
        my_c = my_a @ my_b.t()
        if args.gemm1_bias is not None:
            my_c = my_c + args.gemm1_bias[expert_idx].to(torch.float)
        gemm1_output[i : i + my_num_tokens] = my_c
        i += my_num_tokens
        i = (i + args.padding - 1) // args.padding * args.padding

    # MoE LoRA: add the per-(token, routed-expert, 2*I) delta to the FC1 output
    # before the gated activation. The kernel applies this as BiasType::Mn
    # indexed via permutedIdxToBiasRowIdx = expandedIdx = tokenIdx * topK + k.
    if args.gemm1_lora_delta is not None:
        delta = args.gemm1_lora_delta.to(torch.float)
        for token_idx in range(args.num_tokens):
            for k in range(args.top_k):
                permuted_idx = expanded_idx_to_permuted_idx[token_idx * args.top_k + k]
                if permuted_idx < 0:
                    continue
                gemm1_output[permuted_idx] += delta[token_idx, k]

    if args.use_routing_scales_on_input:
        assert args.top_k == 1
        # For each token and its top_k experts
        for token_idx in range(args.num_tokens):
            for k in range(args.top_k):
                # Get the permuted index for this token's k-th expert
                expanded_idx = token_idx * args.top_k + k
                permuted_idx = expanded_idx_to_permuted_idx[expanded_idx]
                expert_weight = args.permute_info["topKLogits"].to(torch.float)
                # Get the expert weight for this token and expert
                weight = expert_weight[token_idx, k]
                # Scale the corresponding row in gemm1_output
                gemm1_output[permuted_idx] *= weight

    # Activation
    activation_output = torch.full(
        (total_num_padded_tokens, args.intermediate_size), float("nan"), device="cuda"
    ).to(torch.float)

    activation_type = ActivationType(args.activation_type)
    activation_type_to_func = {
        ActivationType.Identity: lambda x: x,
        ActivationType.Swiglu: F.silu,
        ActivationType.Geglu: F.gelu,
        ActivationType.Relu2: lambda x: F.relu(x) ** 2,
    }
    activation_func = activation_type_to_func.get(activation_type)

    i = 0
    for expert_idx in range(args.num_experts):
        my_num_tokens = num_tokens_per_expert[expert_idx]
        if my_num_tokens == 0:
            continue
        my_a = gemm1_output[i : i + my_num_tokens]
        if is_gated_activation(activation_type):
            my_x1 = my_a[:, : args.intermediate_size]
            my_x2 = my_a[:, args.intermediate_size :]
            alpha = (
                None
                if args.gemm1_alpha is None
                else args.gemm1_alpha[expert_idx].to(
                    device=my_x2.device, dtype=torch.float
                )
            )
            beta = (
                None
                if args.gemm1_beta is None
                else args.gemm1_beta[expert_idx].to(
                    device=my_x1.device, dtype=torch.float
                )
            )
            clamp_limit = (
                None
                if args.gemm1_clamp_limit is None
                else args.gemm1_clamp_limit[expert_idx].to(
                    device=my_x1.device, dtype=torch.float
                )
            )
            if activation_type == ActivationType.Situ:
                activation_output[i : i + my_num_tokens] = situ_activation_reference(
                    my_x1,
                    my_x2,
                    alpha=1.0 if alpha is None else alpha,
                    beta=1.0 if beta is None else beta,
                    clamp_limit=clamp_limit,
                )
            elif activation_type == ActivationType.SwigluStep:
                assert alpha is None and beta is None
                limit = 7.0 if clamp_limit is None else clamp_limit
                activation_output[i : i + my_num_tokens] = torch.clamp(
                    F.silu(my_x2), max=limit
                ) * torch.clamp(my_x1, min=-limit, max=limit)
            else:
                if clamp_limit is not None:
                    my_x1 = torch.clamp(my_x1, min=-clamp_limit, max=clamp_limit)
                    my_x2 = torch.clamp(my_x2, max=clamp_limit)
                if alpha is not None or beta is not None or clamp_limit is not None:
                    assert activation_type == ActivationType.Swiglu
                    alpha = 1.0 if alpha is None else alpha
                    beta = 0.0 if beta is None else beta
                    activation_output[i : i + my_num_tokens] = (
                        my_x2 * torch.sigmoid(alpha * my_x2) * (my_x1 + beta)
                    )
                else:
                    assert activation_func is not None
                    activation_output[i : i + my_num_tokens] = (
                        activation_func(my_x2) * my_x1
                    )
        else:
            my_x1 = my_a[:, : args.intermediate_size]
            assert activation_func is not None
            activation_output[i : i + my_num_tokens] = activation_func(my_x1)
        i += my_num_tokens
        i = (i + args.padding - 1) // args.padding * args.padding

    # Stash the fp32 post-activation FC1 output so callers can compare against
    # the kernel's return_activation_output slot.
    args.activation_output = activation_output.clone()

    if quant_mode == QuantMode.FP4_NVFP4_NVFP4:
        # Use centralized function for activation quantization
        activation_output, c_global_sf = quant_dequant_fp4(
            activation_output.to(torch.bfloat16), False, True
        )
        activation_output = activation_output.to(torch.float)
        args.c_global_sf = c_global_sf
    elif quant_mode == QuantMode.FP8_PER_TENSOR:
        activation_output, c_global_sf = quant_dequant_per_tensor_fp8(
            activation_output.to(torch.bfloat16)
        )
        activation_output = activation_output.to(torch.float)
        args.c_global_sf = c_global_sf
    elif quant_mode == QuantMode.FP8_PER_CHANNEL:
        activation_output, per_token_scales = quant_fp8_per_token(
            activation_output.to(torch.bfloat16)
        )
        activation_output = activation_output.float() * per_token_scales
        args.c_global_sf = 1.0
    elif (
        quant_mode == QuantMode.FP4_MXFP4_MXFP8
        or quant_mode == QuantMode.FP8_BLOCK_SCALE_MXFP8
    ):
        activation_output, scale_bytes = mxfp8_quantize(
            activation_output.to(torch.bfloat16), True
        )
        scale_bytes = scale_bytes.view(torch.uint8).reshape(-1).cpu()
        activation_output = (
            mxfp8_dequantize_host(
                activation_output.cpu().view(torch.uint8), scale_bytes
            )
            .cuda()
            .to(torch.float)
        )
        args.c_global_sf = 1.0
    else:  # Bf16, MxFp4xBf16, MxInt4xBf16
        activation_output = activation_output.to(torch.bfloat16).to(torch.float)
        args.c_global_sf = 1.0

    # Gemm2
    gemm2_output = torch.full(
        (total_num_padded_tokens, args.hidden_size), float("nan"), device="cuda"
    ).to(torch.float)
    i = 0
    for expert_idx in range(args.num_experts):
        my_num_tokens = num_tokens_per_expert[expert_idx]
        if my_num_tokens == 0:
            continue
        my_a = activation_output[i : i + my_num_tokens]
        my_b = args.gemm2_weights[expert_idx]
        my_c = my_a @ my_b.t()
        if args.gemm2_bias is not None:
            my_c = my_c + args.gemm2_bias[expert_idx].to(torch.float)
        gemm2_output[i : i + my_num_tokens] = my_c
        i += my_num_tokens
        i = (i + args.padding - 1) // args.padding * args.padding

    # Finalize
    expert_weight = args.permute_info["topKLogits"].to(torch.float)
    finalize_output = torch.full(
        (args.num_tokens, args.hidden_size), float("nan"), device="cuda"
    ).to(torch.float)
    for i in range(args.num_tokens):
        acc = torch.zeros(args.hidden_size, dtype=torch.float, device="cuda")
        for top_k_idx in range(args.top_k):
            expanded_idx = i * args.top_k + top_k_idx
            permuted_idx = expanded_idx_to_permuted_idx[expanded_idx]
            original_vector = gemm2_output[permuted_idx]
            weight = (
                expert_weight[i, top_k_idx]
                if not args.use_routing_scales_on_input
                else 1.0
            )
            acc += original_vector * weight
        finalize_output[i] = acc
    return finalize_output


# ====================================================================================
# Quantization-Specific Reference Implementations
# ====================================================================================


def run_moe_reference_fp4(args, quant_mode: QuantMode):
    sf_vec_size = 16 if quant_mode == QuantMode.FP4_NVFP4_NVFP4 else 32
    ufp8_type_weights = 1 if quant_mode == QuantMode.FP4_NVFP4_NVFP4 else 0

    if quant_mode == QuantMode.FP4_NVFP4_NVFP4:
        hidden_states_dequant = e2m1_and_ufp8sf_scale_to_float(
            args.hidden_states.cpu(),
            args.hidden_states_scale.cpu().view(torch.uint8).reshape(-1),
            (1 / args.hidden_states_scale_global).cpu(),
            sf_vec_size,
            ufp8_type_weights,
            True,  # is_sf_swizzled_layout
        ).cuda()
    elif quant_mode == QuantMode.FP4_MXFP4_MXFP8:
        hidden_states_dequant = mxfp8_dequantize_host(
            args.hidden_states.cpu().view(torch.uint8),
            args.hidden_states_scale.cpu().view(torch.uint8).reshape(-1),
            True,  # is_sf_swizzled_layout
        ).cuda()
    else:
        hidden_states_dequant = args.hidden_states.to(torch.bfloat16).to(torch.float)

    gemm1_weights_dequant = e2m1_and_ufp8_scale_batches(
        args.gemm1_weights,
        args.gemm1_scales,
        1 / args.gemm1_scales_global,
        sf_vec_size,
        ufp8_type_weights,
    ).cuda()

    gemm2_weights_dequant = e2m1_and_ufp8_scale_batches(
        args.gemm2_weights,
        args.gemm2_scales,
        1 / args.gemm2_scales_global,
        sf_vec_size,
        ufp8_type_weights,
    ).cuda()

    args_dequant = moe_args_dequant(
        args.num_tokens,
        args.num_experts,
        args.hidden_size,
        args.intermediate_size,
        args.top_k,
        args.padding,
        hidden_states_dequant,
        args.expert_logits,
        gemm1_weights_dequant,
        gemm2_weights_dequant,
        args.permute_info,
        args.use_routing_scales_on_input,
        args.activation_type,
        gemm1_bias=args.gemm1_bias,
        gemm2_bias=args.gemm2_bias,
        gemm1_lora_delta=args.gemm1_lora_delta,
        gemm1_alpha=args.gemm1_alpha,
        gemm1_beta=args.gemm1_beta,
        gemm1_clamp_limit=args.gemm1_clamp_limit,
    )

    return run_moe_dequant(args_dequant, quant_mode), args_dequant


def run_moe_reference_mxfp8(args):
    hidden_states_dequant = mxfp8_dequantize_host(
        args.hidden_states.cpu().view(torch.uint8),
        args.hidden_states_scale.cpu().view(torch.uint8).reshape(-1),
        False,  # is_sf_swizzled_layout
    ).cuda()

    gemm1_weights_dequant = mxfp8_dequantize_batches(
        args.gemm1_weights,
        args.gemm1_scales,
        False,
    ).cuda()

    gemm2_weights_dequant = mxfp8_dequantize_batches(
        args.gemm2_weights,
        args.gemm2_scales,
        False,
    ).cuda()

    args_dequant = moe_args_dequant(
        args.num_tokens,
        args.num_experts,
        args.hidden_size,
        args.intermediate_size,
        args.top_k,
        args.padding,
        hidden_states_dequant,
        args.expert_logits,
        gemm1_weights_dequant,
        gemm2_weights_dequant,
        args.permute_info,
        args.use_routing_scales_on_input,
        args.activation_type,
        gemm1_bias=args.gemm1_bias,
        gemm2_bias=args.gemm2_bias,
        gemm1_lora_delta=args.gemm1_lora_delta,
        gemm1_alpha=args.gemm1_alpha,
        gemm1_beta=args.gemm1_beta,
        gemm1_clamp_limit=args.gemm1_clamp_limit,
    )

    return run_moe_dequant(args_dequant, QuantMode.FP8_BLOCK_SCALE_MXFP8), args_dequant


def run_moe_reference_dsfp8(args):
    """FP8 block-scale reference implementation (DeepSeek style)."""
    # Generate block scales at runtime for FP8 block scaling

    def dequant_reference_dsfp8(input, scale, transpose_scale, block_m, block_n):
        """Reference FP8 block-scale dequantization.

        The block size (128 or 32) is implied by the scale shape.
        """
        input = input.to(torch.float)
        scale = scale.to(torch.float)
        if transpose_scale:
            scale = scale.t()

        m, n = input.shape
        m_tile = m // scale.shape[0] if block_m else 1
        n_tile = n // scale.shape[1] if block_n else 1

        assert m % m_tile == 0
        assert n % n_tile == 0
        assert scale.shape == (m // m_tile, n // n_tile)

        # Expand scale to match input dimensions using tensor operations
        if m_tile > 1:
            scale = torch.repeat_interleave(scale, m_tile, dim=0)
        if n_tile > 1:
            scale = torch.repeat_interleave(scale, n_tile, dim=1)

        # Element-wise multiplication (equivalent to the nested loop logic)
        output = input * scale
        return output

    # todo(Yingyi): use original hidden_states??
    hidden_states_dequant = dequant_reference_dsfp8(
        args.hidden_states, args.hidden_states_scale, True, False, True
    )

    gemm1_weights_dequant = {}
    for i in range(args.num_experts):
        gemm1_weights_dequant[i] = dequant_reference_dsfp8(
            args.gemm1_weights[i], args.gemm1_scales[i], False, True, True
        )

    gemm2_weights_dequant = {}
    for i in range(args.num_experts):
        gemm2_weights_dequant[i] = dequant_reference_dsfp8(
            args.gemm2_weights[i], args.gemm2_scales[i], False, True, True
        )

    args_dequant = moe_args_dequant(
        args.num_tokens,
        args.num_experts,
        args.hidden_size,
        args.intermediate_size,
        args.top_k,
        args.padding,
        hidden_states_dequant,
        args.expert_logits,
        gemm1_weights_dequant,
        gemm2_weights_dequant,
        args.permute_info,
        args.use_routing_scales_on_input,
        args.activation_type,
        gemm1_bias=args.gemm1_bias,
        gemm2_bias=args.gemm2_bias,
        gemm1_alpha=args.gemm1_alpha,
        gemm1_beta=args.gemm1_beta,
        gemm1_clamp_limit=args.gemm1_clamp_limit,
        gemm1_lora_delta=args.gemm1_lora_delta,
    )

    return run_moe_dequant(
        args_dequant, QuantMode.FP8_BLOCK_SCALE_DEEPSEEK
    ), args_dequant


def run_moe_reference_per_tensor_scale_fp8(args):
    """FP8 per-tensor reference implementation."""
    hidden_states_dequant = (
        args.hidden_states.to(torch.float) / args.hidden_states_scale_global
    )

    gemm1_weights_dequant = {}
    for i in range(args.num_experts):
        gemm1_weights_dequant[i] = (
            args.gemm1_weights[i].to(torch.float) / args.gemm1_scales_global[i]
        )

    gemm2_weights_dequant = {}
    for i in range(args.num_experts):
        gemm2_weights_dequant[i] = (
            args.gemm2_weights[i].to(torch.float) / args.gemm2_scales_global[i]
        )

    args_dequant = moe_args_dequant(
        args.num_tokens,
        args.num_experts,
        args.hidden_size,
        args.intermediate_size,
        args.top_k,
        args.padding,
        hidden_states_dequant,
        args.expert_logits,
        gemm1_weights_dequant,
        gemm2_weights_dequant,
        args.permute_info,
        args.use_routing_scales_on_input,
        args.activation_type,
        gemm1_bias=args.gemm1_bias,
        gemm2_bias=args.gemm2_bias,
        gemm1_alpha=args.gemm1_alpha,
        gemm1_beta=args.gemm1_beta,
        gemm1_clamp_limit=args.gemm1_clamp_limit,
    )

    return run_moe_dequant(args_dequant, QuantMode.FP8_PER_TENSOR), args_dequant


def run_moe_reference_per_channel_scale_fp8(args):
    """Reference for FP8 per-token activations and per-channel weights."""
    hidden_states_dequant = (
        args.hidden_states.to(torch.float) * args.hidden_states_scale
    )

    gemm1_weights_dequant = (
        args.gemm1_weights.float() / args.gemm1_per_channel_scales.unsqueeze(-1)
    )
    gemm2_weights_dequant = (
        args.gemm2_weights.float() / args.gemm2_per_channel_scales.unsqueeze(-1)
    )

    args_dequant = moe_args_dequant(
        args.num_tokens,
        args.num_experts,
        args.hidden_size,
        args.intermediate_size,
        args.top_k,
        args.padding,
        hidden_states_dequant,
        args.expert_logits,
        gemm1_weights_dequant,
        gemm2_weights_dequant,
        args.permute_info,
        args.use_routing_scales_on_input,
        args.activation_type,
        gemm1_bias=args.gemm1_bias,
        gemm2_bias=args.gemm2_bias,
    )

    return run_moe_dequant(args_dequant, QuantMode.FP8_PER_CHANNEL), args_dequant


def run_moe_reference_bf16(args):
    """BF16 reference implementation."""

    # no scaling for hidden states and weights
    hidden_states_dequant = args.hidden_states.to(torch.float)
    gemm1_weights_dequant = {}
    for i in range(args.num_experts):
        gemm1_weights_dequant[i] = args.gemm1_weights[i].to(torch.float)
    gemm2_weights_dequant = {}
    for i in range(args.num_experts):
        gemm2_weights_dequant[i] = args.gemm2_weights[i].to(torch.float)

    args_dequant = moe_args_dequant(
        args.num_tokens,
        args.num_experts,
        args.hidden_size,
        args.intermediate_size,
        args.top_k,
        args.padding,
        hidden_states_dequant,
        args.expert_logits,
        gemm1_weights_dequant,
        gemm2_weights_dequant,
        args.permute_info,
        args.use_routing_scales_on_input,
        args.activation_type,
        gemm1_bias=args.gemm1_bias,
        gemm2_bias=args.gemm2_bias,
        gemm1_lora_delta=args.gemm1_lora_delta,
        gemm1_alpha=args.gemm1_alpha,
        gemm1_beta=args.gemm1_beta,
        gemm1_clamp_limit=args.gemm1_clamp_limit,
    )

    return run_moe_dequant(args_dequant, QuantMode.BF16), args_dequant


def run_moe_reference_mxint4(args):
    sf_vec_size = 32

    hidden_states_dequant = args.hidden_states.to(torch.bfloat16).to(torch.float)

    num_experts = args.gemm1_weights.shape[0]

    def dequantize(weights, scales):
        k = weights.shape[-1] * 2
        n = weights.shape[-2]
        # Unpack two 4-bit values (stored in two's-complement) from each byte
        weights_int8 = (
            torch.stack([weights & 0x0F, (weights >> 4) & 0x0F], dim=-1)
            .reshape(num_experts, n, k)
            .to(torch.int8)
        )

        # Interpret nibbles as signed 4-bit two's-complement values in [-8, 7]
        weights_int8 = torch.where(weights_int8 < 8, weights_int8, weights_int8 - 16)

        weights_float = weights_int8.to(torch.float)
        scales_expanded = (
            scales.to(torch.bfloat16)
            .to(torch.float)
            .repeat_interleave(sf_vec_size, dim=-1)
            .reshape(weights_float.shape)
        )
        return weights_float * scales_expanded

    gemm1_weights_dequant = dequantize(args.gemm1_weights, args.gemm1_scales)
    gemm2_weights_dequant = dequantize(args.gemm2_weights, args.gemm2_scales)

    args_dequant = moe_args_dequant(
        args.num_tokens,
        args.num_experts,
        args.hidden_size,
        args.intermediate_size,
        args.top_k,
        args.padding,
        hidden_states_dequant,
        args.expert_logits,
        gemm1_weights_dequant,
        gemm2_weights_dequant,
        args.permute_info,
        args.use_routing_scales_on_input,
        args.activation_type,
        gemm1_bias=args.gemm1_bias,
        gemm2_bias=args.gemm2_bias,
        gemm1_lora_delta=args.gemm1_lora_delta,
        gemm1_alpha=args.gemm1_alpha,
        gemm1_beta=args.gemm1_beta,
        gemm1_clamp_limit=args.gemm1_clamp_limit,
    )

    return run_moe_dequant(args_dequant, QuantMode.MXINT4_BF16_BF16), args_dequant


def _compute_moe_actual_unified(moe_impl, args_dequant, args, **kwargs):
    """Unified actual computation that delegates to implementation-specific methods."""
    # 1. Prepare static weights for the kernel (offline processing)
    weight_processing_for_kernel = dict(kwargs["weight_processing"])
    weight_processing_for_kernel["moe_gemm_backend"] = kwargs.get(
        "moe_gemm_backend", MoeGemmBackend.TRTLLM
    )

    static_data = moe_impl.prepare_static_weights_for_kernel(
        args_dequant,
        args,
        kwargs["gemm1_weights_orig"],
        kwargs["gemm2_weights_orig"],
        args.hidden_size,
        args.intermediate_size,
        args.num_experts,
        weight_processing_for_kernel,
    )

    num_fused_shared_experts = kwargs.get("num_fused_shared_experts", 0)

    # 2. Call MoE with runtime input quantization + kernel execution
    kernel_kwargs = {
        "expert_logits": kwargs["expert_logits"],
        "routing_bias": kwargs["routing_bias"],
        "num_experts": args.num_experts,
        "num_tokens": args.num_tokens,
        "hidden_size": args.hidden_size,
        "top_k": args.top_k,
        "n_groups": kwargs["n_groups"],
        "top_k_groups": kwargs["top_k_groups"],
        "intermediate_size": args.intermediate_size,
        "routed_scaling": kwargs["routed_scaling"],
        "routing_method_type": kwargs["routing_method_type"],
        "do_finalize": True,
        "activation_type": args.activation_type,
        "hidden_states_scale": args.hidden_states_scale,
        "hidden_states_quant": kwargs["hidden_states_quant"],
        "enable_autotune": kwargs.get("enable_autotune", True),
        "autotune_tuning_buckets": kwargs.get("autotune_tuning_buckets"),
        "tune_max_num_tokens": kwargs.get("tune_max_num_tokens", TUNE_MAX_NUM_TOKENS),
        "gemm1_bias": args.gemm1_bias,
        "gemm2_bias": args.gemm2_bias,
        "num_fused_shared_experts": num_fused_shared_experts,
        "gemm1_lora_delta": args.gemm1_lora_delta,
        "gemm1_alpha": args.gemm1_alpha,
        "gemm1_beta": args.gemm1_beta,
        "gemm1_clamp_limit": args.gemm1_clamp_limit,
        "permute_info": args.permute_info,
        "norm_topk_prob": kwargs.get("norm_topk_prob", True),
        "return_full_output": kwargs.get("return_full_output", False),
        "moe_gemm_backend": kwargs.get("moe_gemm_backend", MoeGemmBackend.TRTLLM),
    }

    return moe_impl.call_moe(
        static_data,
        kwargs["hidden_states_orig"],
        args.hidden_states_scale_global,
        **kernel_kwargs,
    )


@pytest.fixture(scope="module")
def cache_permute_indices():
    # The cache key is now a tuple of (weight_type, shape)
    _cache_permute_indices: Dict[tuple, torch.Tensor] = {}
    return _cache_permute_indices


_STATIC_SKIP_ARGS = (
    "moe_impl",
    "routing_config",
    "weight_processing",
    "activation_type",
    "num_tokens",
    "hidden_size",
    "intermediate_size",
)


def _runs_on_sm10x(kwargs):
    if not all(name in kwargs for name in _STATIC_SKIP_ARGS):
        return True
    return (
        static_skip_reason(
            *(kwargs[name] for name in _STATIC_SKIP_ARGS),
            kwargs.get("routing_logits_dtype", torch.bfloat16),
            zero_hidden_states=kwargs.get("zero_hidden_states", False),
            moe_gemm_backend=kwargs.get("moe_gemm_backend"),
        )
        is None
    )


def _pairwise_cover(rows):
    """Greedy subset of ``rows`` (tuples of axis indices) covering every value pair
    that some row covers."""

    def pairs(row):
        return {
            (i, row[i], j, row[j])
            for i in range(len(row))
            for j in range(i + 1, len(row))
        }

    if rows and len(rows[0]) < 2:
        return list(rows)
    candidates = [(row, pairs(row)) for row in rows]
    required = set().union(*(p for _, p in candidates))
    selected = []
    while required:
        best = max(
            range(len(candidates)), key=lambda k: len(candidates[k][1] & required)
        )
        row, row_pairs = candidates.pop(best)
        selected.append(row)
        required -= row_pairs
    return selected


def moe_parametrize(params, *, fixed=None, regular=None, pairwise=False, valid=None):
    """``parametrize_product`` over the combinations of ``params`` that run on SM10x.

    ``params`` maps argnames (or ``"a,b"`` groups) to values or ``pytest.param``
    entries. Combinations that ``static_skip_reason`` (reading ``fixed`` for
    run_moe_test arguments the test hard-codes) or ``valid`` rejects are never
    generated. ``--full`` runs every remaining combination; the regular lane keeps
    those ``regular`` accepts, reduced to a pairwise cover when ``pairwise`` is
    True or a tuple of keys to cover jointly.
    """
    fixed = fixed or {}
    groups = [tuple(name.strip() for name in key.split(",")) for key in params]
    names = [name for group in groups for name in group]
    axes = []
    for group, entries in zip(groups, params.values(), strict=True):
        axis = []
        for entry in entries:
            if isinstance(entry, ParameterSet):
                # Rows are re-registered as plain values, so marks would be lost.
                if entry.marks:
                    raise ValueError(f"moe_parametrize does not support marks: {entry}")
                values, entry_id = tuple(entry.values), entry.id
            else:
                values, entry_id = (entry,), None
            assert len(values) == len(group), (group, entry)
            axis.append((values, entry_id or "-".join(map(str, values))))
        axes.append(axis)

    cases, case_ids, rows, regular_rows = [], [], [], []
    for row in itertools.product(*(range(len(axis)) for axis in axes)):
        flat = tuple(v for axis, k in zip(axes, row, strict=True) for v in axis[k][0])
        kwargs = dict(zip(names, flat, strict=True))
        if not _runs_on_sm10x({**fixed, **kwargs}) or (valid and not valid(kwargs)):
            continue
        rows.append(row)
        cases.append(flat if len(names) > 1 else flat[0])
        case_ids.append("-".join(axis[k][1] for axis, k in zip(axes, row, strict=True)))
        if regular is None or regular(kwargs):
            regular_rows.append(row)
    if pairwise:
        # Keys named in ``pairwise`` count as one axis: all their combinations
        # stay, each paired with every value of the other axes.
        keys = list(params)
        fused = [keys.index(key) for key in pairwise] if pairwise is not True else []
        rest = [i for i in range(len(keys)) if i not in fused]
        by_projection = {
            (tuple(row[i] for i in fused), *(row[i] for i in rest)): row
            for row in regular_rows
        }
        regular_rows = [by_projection[p] for p in _pairwise_cover(list(by_projection))]
    regular_set = set(regular_rows)
    regular_cases = [
        (case,) for row, case in zip(rows, cases, strict=True) if row in regular_set
    ]

    if not cases:
        return pytest.mark.parametrize(",".join(names), [])

    def case_id(case):
        return case_ids[cases.index(case[0])]

    return parametrize_product(
        {",".join(names): cases}, regular=regular_cases, ids=case_id
    )


def one_intermediate_size(preferred):
    """Regular-lane filter: one intermediate size per routing config (``preferred``
    when the config lists it, else its first compatible size)."""

    def keep(kwargs):
        compatible = kwargs["routing_config"]["compatible_intermediate_size"]
        target = preferred if preferred in compatible else compatible[0]
        return kwargs["intermediate_size"] == target

    return keep


RENORMALIZE_ZERO_HIDDEN_STATES = [
    pytest.param(True, id="ZeroHiddenStates"),
    pytest.param(False, id="RandomHiddenStates"),
]

# Shape fan-out is deliberately SMALL (boundary token counts + boundary intermediate
# sizes only): the quant x routing x weight-layout matrix below is the coverage that
# matters for kernel selection, and randomized shape breadth lives in
# tests/moe/test_unified_moe_fuzz.py. Extend the fuzzer, not these lists.
RENORMALIZE_NUM_TOKENS = [8, 3072]
RENORMALIZE_HIDDEN_SIZES = [1024]
RENORMALIZE_INTERMEDIATE_SIZES = [1024, 768, 512, 384]
# Regular lane: one size per routing config (768 = Qwen3-30B-A3B MoE), pairwise
# over the other axes; --full runs every runnable combination.
RENORMALIZE_REGULAR = one_intermediate_size(768)
# Pairwise cover that keeps every (quant, layout, activation) kernel combination.
RENORMALIZE_PAIRWISE = ("moe_impl", "weight_processing", "activation_type")

RENORMALIZE_ROUTING_CONFIGS = [
    pytest.param(
        {
            "num_experts": 128,
            "top_k": 8,
            "padding": 8,
            "n_groups": None,
            "top_k_groups": None,
            "routed_scaling": None,
            "has_routing_bias": False,
            "routing_method_type": RoutingMethodType.Renormalize,
            "compatible_moe_impls": [
                FP8PerTensorMoe,
                FP8BlockScaleMoe,
                FP4Moe,
                BF16Moe,
                MxInt4BlockScaleMoe,
            ],
            "compatible_intermediate_size": [384, 768, 1024],
            "enable_autotune": True,
        },
        id="Qwen3_MOE",
    ),
    # NOTE: dropped synthetic "Renorm" (256e/top-8) — no production model at this size
    # (real Renormalize models are Qwen3 128e/top-8 and Qwen3-Next 512e/top-10, both kept).
    # CI-budget pruning; broad routing×quant spread is being relocated to the MoE fuzzer.
    pytest.param(
        {
            "num_experts": 512,
            "top_k": 10,
            "padding": 8,
            "n_groups": None,
            "top_k_groups": None,
            "routed_scaling": None,
            "has_routing_bias": False,
            "routing_method_type": RoutingMethodType.Renormalize,
            "compatible_moe_impls": [
                FP8PerTensorMoe,
                FP8BlockScaleMoe,
                FP4Moe,
                BF16Moe,
                MxInt4BlockScaleMoe,
            ],
            "compatible_intermediate_size": [512],
            "enable_autotune": True,
        },
        id="Qwen3_next",
    ),
    pytest.param(
        {
            "num_experts": 2048,
            "top_k": 32,
            "padding": 8,
            "n_groups": None,
            "top_k_groups": None,
            "routed_scaling": None,
            "has_routing_bias": False,
            "routing_method_type": RoutingMethodType.Renormalize,
            "compatible_moe_impls": [
                FP8BlockScaleMoe,
                FP4Moe,
                BF16Moe,
                MxInt4BlockScaleMoe,
            ],
            "compatible_intermediate_size": [384],
            "enable_autotune": True,
        },
        id="RoutingRenormalize_large_experts",
    ),
    # Dropped from the dense grid: Default_128e_top8, SigmoidRenorm_128e_top8,
    # MiniMax2_256e_top6_no_scale, MiniMax2_256e_top6_scale3. These files keep
    # only Renormalize — the method production models (GPT-OSS, Qwen3,
    # Qwen3-Next, Mixtral) route with. Routing math for Default / SigmoidRenorm
    # / MiniMax2 (incl. routed_scaling and bias handling) is covered densely by
    # tests/moe/test_trtllm_gen_routing.py against the same host oracles, and
    # their from-logits launcher plumbing keeps smoke coverage via
    # test_trtllm_gen_fused_moe.py::test_routing_dtype_flexibility. See
    # docs/design_docs/moe_routing_test_decomposition.md.
]

RENORMALIZE_WEIGHT_PROCESSING = [
    pytest.param(
        {
            "use_shuffled_weight": False,
            "layout": WeightLayout.MajorK,
            "compatible_moe_impls": [FP8BlockScaleMoe],
        },
        id="NoShuffle_MajorK",
    ),
    pytest.param(
        {
            "use_shuffled_weight": True,
            "layout": WeightLayout.MajorK,
            "compatible_moe_impls": [FP4Moe, FP8PerTensorMoe, FP8BlockScaleMoe],
        },
        id="Shuffled_MajorK",
    ),
    pytest.param(
        {
            "use_shuffled_weight": True,
            "layout": WeightLayout.BlockMajorK,
            "compatible_moe_impls": [
                FP8BlockScaleMoe,
                BF16Moe,
                MxInt4BlockScaleMoe,
            ],
        },
        id="Shuffled_BlockMajorK",
    ),
]

RENORMALIZE_ACTIVATION_TYPES = [
    pytest.param(ActivationType.Swiglu, id="Swiglu"),
    # NOTE: Geglu removed — skip_checks only admits Geglu with FP4-NVFP4 + TopK routing + <=128
    # tokens, none of which occur in the renormalize configs, so it produced 0 passing tests
    # (pure collection overhead). Geglu is covered by test_sigmoid/deepseekv3/topk routing.
]

# NOTE: fp32 logits removed from the renormalize family to fit the CI budget. bf16 is kept
# because it is the only logits dtype that exercises MxFP4xMxFp8 / MxFP4xBf16 / MXINT4 (skip_checks
# gates fp32 off those quant modes). The fp32-logits code path stays covered by
# test_deepseekv3_routing (fp32-only) and test_topk_routing (fp32+bf16).
RENORMALIZE_ROUTING_LOGITS_DTYPES = [
    pytest.param(torch.bfloat16, id="BF16_logits"),
]


def run_moe_test(
    num_tokens,
    hidden_size,
    intermediate_size,
    moe_impl,
    routing_config,
    weight_processing,
    activation_type,
    cache_permute_indices,
    routing_logits_dtype=torch.bfloat16,
    zero_hidden_states=False,
    hidden_state_amplitude=2.0,
    gemm1_bias=None,
    gemm2_bias=None,
    gemm1_lora_delta=None,
    gemm1_alpha=None,
    gemm1_beta=None,
    gemm1_clamp_limit=None,
    routing_bias_dtype=None,
    norm_topk_prob=True,
    check_reference=True,
    check_intermediate_output=False,
    gemm1_lora_args=None,
    verify_unfinalized_weight_dtype=False,
    moe_gemm_backend=MoeGemmBackend.TRTLLM,
):
    """Common test logic for all routing methods.

    ``gemm1_lora_args``: optional dict of LoRA inputs (``w_ptr_a``, ``lora_stride_a``,
    ``w_ptr_b``, ``lora_stride_b``, ``lora_ids``, ``rank``, optional ``scale``) used to
    build the real FC1 delta internally against the generated hidden states/routing.
    """
    if gemm1_lora_delta is not None or gemm1_lora_args is not None:
        check_intermediate_output = True

    skip_checks(
        moe_impl,
        routing_config,
        weight_processing,
        activation_type,
        num_tokens,
        hidden_size,
        intermediate_size,
        routing_logits_dtype,
        zero_hidden_states=zero_hidden_states,
        gemm1_lora_delta=(
            gemm1_lora_delta if gemm1_lora_delta is not None else gemm1_lora_args
        ),
        moe_gemm_backend=moe_gemm_backend,
    )

    torch.cuda.synchronize()

    moe_impl._cache_permute_indices = cache_permute_indices

    seed = 0
    torch.random.manual_seed(seed)

    # Extract routing configuration
    top_k = routing_config["top_k"]
    padding = routing_config["padding"]
    n_groups = routing_config["n_groups"]
    top_k_groups = routing_config["top_k_groups"]
    routed_scaling = routing_config["routed_scaling"]
    num_experts = routing_config["num_experts"]
    routing_method_type = routing_config["routing_method_type"]
    num_fused_shared_experts = routing_config.get("num_fused_shared_experts", 0)
    total_experts = num_experts + num_fused_shared_experts

    # Validation checks
    assert top_k <= num_experts
    if (top_k_groups is not None) and (n_groups is not None) and (n_groups > 0):
        assert top_k_groups <= 4
        assert num_experts > n_groups
        assert num_experts % n_groups == 0
        assert num_experts % 4 == 0
        assert top_k < (top_k_groups * num_experts / n_groups)

    # Create test data based on routing method
    expert_logits = torch.randn((num_tokens, num_experts), device="cuda").to(
        routing_logits_dtype
    )

    if routing_config["has_routing_bias"]:
        bias_dtype = (
            routing_bias_dtype if routing_bias_dtype is not None else torch.bfloat16
        )
        routing_bias = torch.randn(num_experts, device="cuda", dtype=bias_dtype)
    else:
        routing_bias = None

    hidden_states_fn = torch.zeros if zero_hidden_states else torch.randn
    hidden_states = hidden_state_amplitude * hidden_states_fn(
        (num_tokens, hidden_size), device="cuda", dtype=torch.bfloat16
    )
    gemm1_weights = torch.randn(
        (
            total_experts,
            (2 if is_gated_activation(activation_type) else 1) * intermediate_size,
            hidden_size,
        ),
        device="cuda",
        dtype=torch.bfloat16,
    ) / math.sqrt(hidden_size)
    gemm2_weights = torch.randn(
        (total_experts, hidden_size, intermediate_size),
        device="cuda",
        dtype=torch.bfloat16,
    ) / math.sqrt(intermediate_size)

    # Generate routing info
    use_routing_scales_on_input = routing_method_type == RoutingMethodType.Llama4

    if routing_method_type == RoutingMethodType.Default:
        permute_info, scores = routing_reference_default(
            expert_logits, top_k, num_experts, padding
        )
    elif routing_method_type == RoutingMethodType.DeepSeekV3:
        permute_info, scores = routing_reference_no_aux(
            expert_logits,
            routing_bias,
            top_k,
            n_groups,
            top_k_groups,
            routed_scaling,
            padding,
            use_routing_scales_on_input,
            num_fused_shared_experts=num_fused_shared_experts,
        )
    elif routing_method_type == RoutingMethodType.Renormalize:
        permute_info, scores = routing_reference_renormalize(
            expert_logits, top_k, num_experts, padding
        )
    elif routing_method_type == RoutingMethodType.RenormalizeNaive:
        # RenormalizeNaive (Softmax -> TopK -> SumNormalize) is mathematically equivalent
        # to Renormalize (TopK -> Softmax), so we use the same reference implementation.
        permute_info, scores = routing_reference_renormalize(
            expert_logits, top_k, num_experts, padding
        )
    elif routing_method_type == RoutingMethodType.TopK:
        permute_info, scores = routing_reference_topk(
            expert_logits, top_k, num_experts, padding
        )
    elif routing_method_type == RoutingMethodType.SigmoidRenorm:
        permute_info, scores = routing_reference_sigmoid_renorm(
            expert_logits, top_k, num_experts, padding, norm_topk_prob=norm_topk_prob
        )
    elif routing_method_type == RoutingMethodType.MiniMax2:
        permute_info, scores = routing_reference_minimax2(
            expert_logits, routing_bias, top_k, num_experts, padding, routed_scaling
        )
    elif routing_method_type == RoutingMethodType.Sigmoid:
        permute_info, scores = routing_reference_sigmoid_renorm(
            expert_logits, top_k, num_experts, padding, norm_topk_prob=False
        )
    elif routing_method_type in (
        RoutingMethodType.LogitBiasSigmoidRenorm,
        RoutingMethodType.LogitBiasSigmoid,
    ):
        permute_info, scores = routing_reference_logit_bias_sigmoid(
            expert_logits,
            routing_bias,
            top_k,
            num_experts,
            padding,
            routed_scaling,
            renormalize=routing_method_type == RoutingMethodType.LogitBiasSigmoidRenorm,
        )
    elif routing_method_type == RoutingMethodType.TopKSigmoid:
        permute_info, scores = routing_reference_topk_sigmoid(
            expert_logits, top_k, num_experts, padding
        )
    elif routing_method_type == RoutingMethodType.Llama4:
        permute_info, scores = routing_reference_no_aux(
            expert_logits,
            routing_bias,
            top_k,
            n_groups,
            top_k_groups,
            routed_scaling,
            padding,
            use_routing_scales_on_input=True,
        )
    else:
        raise NotImplementedError(
            f"Routing method {routing_method_type} not implemented"
        )
    if (
        num_fused_shared_experts > 0
        and routing_method_type != RoutingMethodType.DeepSeekV3
    ):
        # The other references are routed-only; append the shared experts
        # (ids [E, E + S) at weight 1.0) the way routing_reference_no_aux does.
        permute_info = routing_reference(
            scores, top_k, padding, num_fused_shared_experts
        )

    # Build the real FC1 LoRA delta from the generated hidden states + routing.
    if gemm1_lora_delta is None and gemm1_lora_args is not None:
        gemm1_lora_delta = bgmv_moe_gemm1_lora_delta(
            hidden_states,
            gemm1_lora_args["w_ptr_a"],
            gemm1_lora_args["lora_stride_a"],
            gemm1_lora_args["w_ptr_b"],
            gemm1_lora_args["lora_stride_b"],
            permute_info["topKIndices"].to(torch.int64),
            gemm1_lora_args["lora_ids"],
            gemm1_lora_args["rank"],
            intermediate_size,
            scale=gemm1_lora_args.get("scale", 1.0),
            out_dtype=torch.bfloat16,
        )

    # 1. Quantize weights offline
    weights_data = moe_impl.quantize_weights(
        gemm1_weights, gemm2_weights, hidden_states
    )

    # 2. Quantize inputs at runtime
    inputs_data = moe_impl.quantize_inputs(
        hidden_states, weights_data["hidden_states_scale_global"]
    )

    # 3. Combine quantized data
    quant_data = {**weights_data, **inputs_data}

    # Create arguments for reference computation
    args = moe_args(
        num_tokens,
        total_experts,
        hidden_size,
        intermediate_size,
        top_k + num_fused_shared_experts,
        padding,
        quant_data["hidden_states"],
        quant_data["hidden_states_scale"],
        quant_data["hidden_states_scale_global"],
        scores,
        quant_data["gemm1_weights"],
        quant_data["gemm1_scales"],
        quant_data["gemm1_scales_global"],
        quant_data["gemm2_weights"],
        quant_data["gemm2_scales"],
        quant_data["gemm2_scales_global"],
        permute_info,
        use_routing_scales_on_input,
        activation_type,
        gemm1_bias=gemm1_bias,
        gemm2_bias=gemm2_bias,
        gemm1_lora_delta=gemm1_lora_delta,
        gemm1_alpha=gemm1_alpha,
        gemm1_beta=gemm1_beta,
        gemm1_clamp_limit=gemm1_clamp_limit,
        gemm1_per_channel_scales=quant_data.get("gemm1_per_channel_scales"),
        gemm2_per_channel_scales=quant_data.get("gemm2_per_channel_scales"),
    )

    # Compute reference output
    output_dequant_reference, args_dequant = moe_impl.compute_reference(args)

    if output_dequant_reference is None:
        pytest.fail("Reference computation failed to produce output")

    # Compute actual output
    enable_autotune = routing_config.get("enable_autotune", True)
    if moe_gemm_backend == MoeGemmBackend.PRIMS_TS:
        enable_autotune = False

    output_dequant_actual = moe_impl.compute_production(
        args_dequant,
        args,
        expert_logits=expert_logits,
        routing_bias=routing_bias,
        hidden_states_orig=hidden_states,
        gemm1_weights_orig=gemm1_weights,
        gemm2_weights_orig=gemm2_weights,
        n_groups=n_groups,
        top_k_groups=top_k_groups,
        routed_scaling=routed_scaling,
        routing_method_type=routing_method_type,
        weight_processing=weight_processing,
        enable_pdl=True,
        hidden_states_quant=inputs_data["hidden_states"],
        enable_autotune=enable_autotune,
        autotune_tuning_buckets=routing_config.get("autotune_tuning_buckets"),
        tune_max_num_tokens=routing_config.get(
            "tune_max_num_tokens", TUNE_MAX_NUM_TOKENS
        ),
        num_fused_shared_experts=num_fused_shared_experts,
        norm_topk_prob=norm_topk_prob,
        return_full_output=check_intermediate_output,
        moe_gemm_backend=moe_gemm_backend,
    )

    # When a lora delta is set, the kernel returns the post-activation FC1 output
    # exposed as the third element. Validate it.
    if check_intermediate_output:
        moe_impl.check_intermediate_output(output_dequant_actual, args_dequant)
        output_dequant_actual = output_dequant_actual[0].to(torch.float)

    # Compare outputs
    if check_reference:
        tolerances = moe_impl.get_tolerances()
        check_accuracy(
            output_dequant_reference,
            output_dequant_actual,
            atol=tolerances["atol"],
            rtol=tolerances["rtol"],
            percent=tolerances["percent"],
        )

    # Regression for #3595: the trtllm-gen routing kernel always writes the
    # expert weights in bfloat16 (routingData.mDtypeOutput is hard-set to
    # Bfloat16 for every routing method in trtllm_fused_moe_runner.cu). The FP4
    # op returns this buffer verbatim when do_finalize=False, so the returned
    # expert_weights must be bf16 even when routing_logits is fp32 (the common
    # DeepSeekV3 case) — otherwise it mislabels bf16 data as fp32.
    if verify_unfinalized_weight_dtype:
        assert isinstance(moe_impl, FP4Moe), (
            "verify_unfinalized_weight_dtype only applies to the FP4 op"
        )
        static_data = moe_impl.prepare_static_weights_for_kernel(
            args_dequant,
            args,
            gemm1_weights,
            gemm2_weights,
            hidden_size,
            intermediate_size,
            num_experts,
            weight_processing,
        )
        # Re-quantize inputs the same way the kernel call path does
        # (is_swizzling=False), mirroring CUDAGraphMoE._run_moe_computation.
        input_quantized = moe_impl.quantize_inputs(
            hidden_states,
            weights_data["hidden_states_scale_global"],
            is_swizzling=False,
        )
        unfinalized = trtllm_fp4_block_scale_moe(
            routing_logits=expert_logits,
            routing_bias=routing_bias,
            hidden_states=input_quantized["hidden_states"],
            hidden_states_scale=input_quantized["hidden_states_scale"],
            gemm1_weights=static_data["gemm1_weights_fp4_shuffled"],
            gemm1_weights_scale=static_data["gemm1_scales_fp4_shuffled"],
            gemm1_bias=static_data["gemm1_bias_shuffled"],
            gemm1_alpha=gemm1_alpha,
            gemm1_beta=gemm1_beta,
            gemm1_clamp_limit=gemm1_clamp_limit,
            gemm2_weights=static_data["gemm2_weights_fp4_shuffled"],
            gemm2_weights_scale=static_data["gemm2_scales_fp4_shuffled"],
            gemm2_bias=static_data["gemm2_bias_shuffled"],
            output1_scale_scalar=static_data["scale_c_fc1"],
            output1_scale_gate_scalar=static_data["scale_gate_fc1"],
            output2_scale_scalar=static_data["scale_c_fc2"],
            num_experts=num_experts,
            top_k=top_k,
            n_group=n_groups,
            topk_group=top_k_groups,
            intermediate_size=intermediate_size,
            local_expert_offset=0,
            local_num_experts=num_experts,
            routed_scaling_factor=routed_scaling,
            routing_method_type=routing_method_type,
            activation_type=activation_type,
            do_finalize=False,
            tune_max_num_tokens=8192,
            norm_topk_prob=norm_topk_prob,
        )
        # unfinalized == [gemm2_output, expert_weights, expanded_idx_to_permuted_idx]
        assert unfinalized[1].dtype == torch.bfloat16, (
            "do_finalize=False expert_weights must be bfloat16, got "
            f"{unfinalized[1].dtype} for routing_logits dtype {routing_logits_dtype}"
        )

    return output_dequant_reference, output_dequant_actual, args_dequant
