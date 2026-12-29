"""
Copyright (c) 2026 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

SM-capped Cake route of ``trtllm_fp8_block_scale_moe`` for MXFP8 routed MoE on
Blackwell (``sm_100a`` and ``sm_103a``).

Launch chain (programmatic dependent launch across every stage boundary)::

    trtllm_gen_routing -> Cake FC1 (stateless StaticPersistent SwiGLU -> MXFP8)
      -> Cake FC2 (resident down-projection -> BF16) -> Cake Finalize (-> BF16)

Both FC1 and FC2 run on a 1-D persistent grid of
``min(num_sms, grid_m * max_tiles)`` CTAs (clusters of 1 CTA), leaving the
remaining SMs available for concurrent work on other streams.  FC1 is stateless
with zero workspace counter; FC2 uses a per-(device, stream) self-resetting
2-int32 counter that leaves itself at ``(0, 0)`` on exit, so the entire chain is
CUDA-graph capturable and safe across concurrent streams without per-call
allocations when ``workspace_buffer`` and ``output`` are supplied.
"""

from __future__ import annotations

import functools
import importlib
import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import torch
import tvm_ffi

from ..tllm_enums import ActivationType, Fp8QuantizationType, WeightLayout
from ..utils import device_support_pdl, get_compute_capability, get_device_properties
from .trtllm_gen_routing import (
    _max_num_ctas_in_batch_dim,
    get_trtllm_gen_routing_module,
)

__all__ = [
    "FC1_ARGS",
    "FC2_ARGS",
    "FINALIZE_ARGS",
    "GRID_ARGS",
    "LOADER_MODULE",
    "PROGRAM_IDENTIFIERS",
    "TILE_NS",
    "cake_mxfp8_available",
    "cake_mxfp8_fused_moe",
    "cake_mxfp8_grid",
    "cake_mxfp8_select_tile_n",
    "cake_mxfp8_workspace_size",
]

LOADER_MODULE = "flashinfer.jit.cake_fused_moe_mxfp8"
TILE_NS: Tuple[int, ...] = (8, 16, 32)
GRID_ARGS: Tuple[str, ...] = ("grid_x", "grid_y", "grid_z")
FC1_ARGS: Tuple[str, ...] = (
    "A",
    "B",
    "SFA",
    "SFB",
    "C",
    "SFC",
    "route_map",
    "tile_expert",
    "tile_mn_limit",
    "num_non_exiting_ctas",
    "clamp_limit",
    "act_alpha",
    "act_beta",
    "M_out",
    "K",
    "grid_m",
    "max_tiles",
    "K_tiles",
)
FC2_ARGS: Tuple[str, ...] = (
    "A",
    "B",
    "SFA",
    "SFB",
    "C",
    "tile_expert",
    "tile_mn_limit",
    "num_tiles",
    "work_counter",
    "grid_m",
    "max_tiles",
    "K_tiles",
)
FINALIZE_ARGS: Tuple[str, ...] = (
    "in_ptr",
    "expert_weights",
    "out_ptr",
    "expanded_idx_to_permuted_idx",
    "hidden_dim",
    "hidden_dim_padded",
    "num_tokens",
    "top_k",
)
PROGRAM_IDENTIFIERS: Tuple[str, ...] = (
    "FC1_N8",
    "FC1_N16",
    "FC1_N32",
    "FC2_N8",
    "FC2_N16",
    "FC2_N32",
    "FINALIZE_VEC_BF16",
    "FINALIZE_VEC_F32",
)
_BLOCK_K_FC1: Dict[int, int] = {8: 512, 16: 256, 32: 256}
_BLOCK_K_FC2 = 256
_ALIGN = 256


@dataclass(frozen=True)
class _ProgramHandle:
    args: Tuple[str, ...]
    entry: Callable[..., None]


class _Programs:
    def __init__(self) -> None:
        self._handles: Dict[Tuple[str, str], _ProgramHandle] = {}

    @staticmethod
    def _loader() -> Any:
        return importlib.import_module(LOADER_MODULE)

    def handle(self, identifier: str, device: torch.device) -> _ProgramHandle:
        loader = self._loader()
        program = getattr(loader, identifier, None)
        if program is None:
            raise RuntimeError(
                f"{LOADER_MODULE} publishes no program {identifier!r}; "
                f"expected one of {list(PROGRAM_IDENTIFIERS)}"
            )
        cc = get_compute_capability(device)
        target = program.target_for(cc)
        if target is None:
            raise RuntimeError(
                "the Cake SM-capped MXFP8 MoE route requires an exact sm_100a "
                f"or sm_103a device; {identifier} ships {list(program.targets)} "
                f"and the device is {cc[0]}.{cc[1]}"
            )
        key = (identifier, target)
        handle = self._handles.get(key)
        if handle is None:
            record = program.launch_record()
            if not record["use_pdl"] or record["cooperative"]:
                raise RuntimeError(
                    f"{identifier}: expected PDL non-cooperative launch, got {record}"
                )
            if tuple(program.args[-3:]) != GRID_ARGS:
                raise RuntimeError(
                    f"{identifier}: binding args end with {list(program.args[-3:])}, "
                    f"expected {list(GRID_ARGS)}"
                )
            handle = _ProgramHandle(tuple(program.args), program.entry(target))
            self._handles[key] = handle
        return handle


_programs = _Programs()


def cake_mxfp8_available() -> bool:
    """Whether the generated ``cake_fused_moe_mxfp8`` loader imports cleanly."""
    try:
        loader = _Programs._loader()
    except ImportError:
        return False
    return all(hasattr(loader, identifier) for identifier in PROGRAM_IDENTIFIERS)


@functools.cache
def _sm_count(device_index: int) -> int:
    return int(
        get_device_properties(torch.device("cuda", device_index)).multi_processor_count
    )


@functools.cache
def _default_act_params(
    device_index: int, num_local_experts: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cached read-only default SwiGLU params (clamp=+inf, alpha=1, beta=0)."""
    dev = torch.device("cuda", device_index)
    clamp = torch.full((num_local_experts,), math.inf, dtype=torch.float32, device=dev)
    alpha = torch.ones((num_local_experts,), dtype=torch.float32, device=dev)
    beta = torch.zeros((num_local_experts,), dtype=torch.float32, device=dev)
    return clamp, alpha, beta


_fc2_counters: Dict[Tuple[int, int], torch.Tensor] = {}


def _fc2_work_counter(device: torch.device) -> torch.Tensor:
    """Per-(device, stream) zero-initialized 2-int32 self-resetting counter.

    FC2 re-arms its counter to ``(0, 0)`` before its last CTA retires, so one
    counter per stream supports arbitrary CUDA-graph capture/replay and
    concurrent launches on distinct streams without per-call allocation or
    memset.
    """
    dev_idx = (
        int(device.index) if device.index is not None else torch.cuda.current_device()
    )
    stream_ptr = int(torch.cuda.current_stream(dev_idx).cuda_stream)
    key = (dev_idx, stream_ptr)
    counter = _fc2_counters.get(key)
    if counter is None:
        counter = torch.zeros(
            2, dtype=torch.int32, device=torch.device("cuda", dev_idx)
        )
        _fc2_counters[key] = counter
    return counter


def cake_mxfp8_select_tile_n(
    num_tokens: int,
    top_k: int,
    num_experts: int,
    hidden_size: int,
) -> int:
    """Select token tile ``tile_n`` in ``(8, 16, 32)`` from routing density."""
    if hidden_size <= 0 or hidden_size % 256 != 0:
        raise ValueError(
            f"Cake MXFP8 MoE requires hidden_size > 0 and hidden_size % 256 == 0, "
            f"got {hidden_size}"
        )
    avg = (num_tokens * top_k) / max(1, num_experts)
    if avg <= 8.0 and hidden_size % 512 == 0:
        return 8
    if avg <= 16.0:
        return 16
    return 32


def cake_mxfp8_grid(
    grid_m: int,
    max_tiles: int,
    device: torch.device,
    num_sms: Optional[int] = None,
) -> Tuple[int, int, int]:
    """1-D persistent CTA grid capped to ``num_sms`` (or device SM count)."""
    if grid_m <= 0 or max_tiles <= 0:
        raise ValueError(
            f"grid_m ({grid_m}) and max_tiles ({max_tiles}) must be positive"
        )
    dev_idx = (
        int(device.index) if device.index is not None else torch.cuda.current_device()
    )
    sm_total = _sm_count(dev_idx)
    if num_sms is not None:
        if num_sms <= 0:
            raise ValueError(f"num_sms must be a positive integer, got {num_sms}")
        cap = min(sm_total, int(num_sms))
    else:
        cap = sm_total
    return (max(1, min(cap, grid_m * max_tiles)), 1, 1)


def _align_up(offset: int, align: int = _ALIGN) -> int:
    return (offset + align - 1) // align * align


def _workspace_layout(
    num_tokens: int,
    hidden_size: int,
    intermediate_size: int,
    num_experts: int,
    top_k: int,
    num_fused_shared_experts: int,
    tile_n: int,
) -> Tuple[Dict[str, Tuple[int, Tuple[int, ...], torch.dtype]], int]:
    total_k = top_k + num_fused_shared_experts
    total_e = num_experts + num_fused_shared_experts
    max_ctas = _max_num_ctas_in_batch_dim(num_tokens, total_k, total_e, tile_n)
    max_padded = max_ctas * tile_n
    hist_len = max(2 * total_e, 512)
    sfc_m_groups = (intermediate_size + 127) // 128

    specs: List[Tuple[str, Tuple[int, ...], torch.dtype]] = [
        ("topk_packed", (num_tokens, total_k), torch.int32),
        ("topk_weights", (num_tokens, total_k), torch.bfloat16),
        ("expert_count_histogram", (hist_len,), torch.int32),
        ("total_num_padded_tokens", (1,), torch.int32),
        ("expanded_idx_to_permuted_idx", (num_tokens, total_k), torch.int32),
        ("permuted_idx_to_token_idx", (max_padded,), torch.int32),
        ("cta_idx_xy_to_batch_idx", (max_ctas,), torch.int32),
        ("cta_idx_xy_to_mn_limit", (max_ctas,), torch.int32),
        ("num_non_exiting_ctas", (1,), torch.int32),
        ("fc1_c", (max_padded, intermediate_size), torch.uint8),
        ("fc1_sfc", (max_padded // 8, sfc_m_groups, 32), torch.uint8),
        ("fc2_out", (max_padded, hidden_size), torch.bfloat16),
    ]
    layout: Dict[str, Tuple[int, Tuple[int, ...], torch.dtype]] = {}
    offset = 0
    for name, shape, dtype in specs:
        offset = _align_up(offset)
        nbytes = math.prod(shape) * dtype.itemsize
        layout[name] = (offset, shape, dtype)
        offset += nbytes
    return layout, _align_up(offset)


def cake_mxfp8_workspace_size(
    num_tokens: int,
    hidden_size: int,
    intermediate_size: int,
    num_experts: int,
    top_k: int,
    num_fused_shared_experts: int = 0,
    tile_n: Optional[int] = None,
) -> int:
    """Minimum uint8 workspace buffer size in bytes for ``cake_mxfp8_fused_moe``."""
    if hidden_size <= 0 or hidden_size % 256 != 0:
        raise ValueError(
            f"hidden_size must be a positive multiple of 256, got {hidden_size}"
        )
    if intermediate_size <= 0 or intermediate_size % 256 != 0:
        raise ValueError(
            f"intermediate_size must be a positive multiple of 256, got {intermediate_size}"
        )
    tiles = (tile_n,) if tile_n is not None else TILE_NS
    return max(
        _workspace_layout(
            num_tokens,
            hidden_size,
            intermediate_size,
            num_experts,
            top_k,
            num_fused_shared_experts,
            t,
        )[1]
        for t in tiles
    )


def _slice_workspace(
    workspace_buffer: Optional[torch.Tensor],
    layout: Dict[str, Tuple[int, Tuple[int, ...], torch.dtype]],
    total_bytes: int,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    if workspace_buffer is None:
        buf = torch.empty(total_bytes, dtype=torch.uint8, device=device)
    else:
        if workspace_buffer.dtype != torch.uint8 or workspace_buffer.dim() != 1:
            raise ValueError(
                "workspace_buffer must be a 1-D uint8 CUDA tensor, "
                f"got shape={tuple(workspace_buffer.shape)} dtype={workspace_buffer.dtype}"
            )
        if workspace_buffer.device != device:
            raise ValueError(
                f"workspace_buffer device {workspace_buffer.device} != {device}"
            )
        if workspace_buffer.numel() < total_bytes:
            raise ValueError(
                f"workspace_buffer has {workspace_buffer.numel()} bytes, "
                f"need at least {total_bytes} bytes"
            )
        buf = workspace_buffer
    views: Dict[str, torch.Tensor] = {}
    for name, (offset, shape, dtype) in layout.items():
        nbytes = math.prod(shape) * dtype.itemsize
        views[name] = buf[offset : offset + nbytes].view(dtype).view(shape)
    return views


def _finalize_fallback(
    fc2_out: torch.Tensor,
    topk_weights: torch.Tensor,
    expanded_idx_to_permuted_idx: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """Zero-sync BF16 weighted gather-sum for top_k not divisible by 4."""
    idx = expanded_idx_to_permuted_idx.long()
    active = idx >= 0
    gathered = fc2_out[idx.clamp(min=0), : out.shape[1]].float()
    weights = torch.where(
        active, topk_weights.float(), torch.zeros_like(topk_weights.float())
    )
    out.copy_((gathered * weights.unsqueeze(-1)).sum(dim=1).to(torch.bfloat16))


def cake_mxfp8_fused_moe(
    routing_logits: torch.Tensor,
    routing_bias: Optional[torch.Tensor],
    hidden_states: torch.Tensor,
    hidden_states_scale: torch.Tensor,
    gemm1_weights: torch.Tensor,
    gemm1_weights_scale: torch.Tensor,
    gemm2_weights: torch.Tensor,
    gemm2_weights_scale: torch.Tensor,
    num_experts: int,
    top_k: int,
    n_group: Optional[int],
    topk_group: Optional[int],
    intermediate_size: int,
    local_expert_offset: int,
    local_num_experts: int,
    routed_scaling_factor: Optional[float],
    routing_method_type: int = 0,
    use_shuffled_weight: bool = True,
    weight_layout: int = 0,
    do_finalize: bool = True,
    enable_pdl: Optional[bool] = None,
    fp8_quantization_type: Fp8QuantizationType = Fp8QuantizationType.MxFp8,
    num_fused_shared_experts: Optional[int] = None,
    activation_type: int = ActivationType.Swiglu.value,
    norm_topk_prob: bool = True,
    routing_replay_out: Optional[torch.Tensor] = None,
    gemm1_alpha: Optional[torch.Tensor] = None,
    gemm1_beta: Optional[torch.Tensor] = None,
    gemm1_clamp_limit: Optional[torch.Tensor] = None,
    output: Optional[torch.Tensor] = None,
    valid_hidden_size: Optional[int] = None,
    valid_intermediate_size: Optional[int] = None,
    *,
    gemm1_bias: Optional[torch.Tensor] = None,
    gemm2_bias: Optional[torch.Tensor] = None,
    workspace_buffer: Optional[torch.Tensor] = None,
    num_sms: Optional[int] = None,
    tile_n: Optional[int] = None,
) -> Union[List[torch.Tensor], torch.Tensor]:
    """Execute SM-capped MXFP8 routed MoE using generated Cake kernels."""
    if fp8_quantization_type != Fp8QuantizationType.MxFp8:
        raise NotImplementedError(
            "num_sms SM-capped Cake route currently supports "
            f"Fp8QuantizationType.MxFp8 only, got {fp8_quantization_type}"
        )
    if activation_type != ActivationType.Swiglu.value:
        raise NotImplementedError(
            "num_sms SM-capped Cake MXFP8 route currently supports "
            f"ActivationType.Swiglu only, got activation_type={activation_type}"
        )
    if not use_shuffled_weight:
        raise ValueError("Cake SM-capped MXFP8 MoE requires use_shuffled_weight=True")
    if int(weight_layout) != int(WeightLayout.MajorK):
        raise ValueError(
            "Cake SM-capped MXFP8 MoE requires weight_layout=WeightLayout.MajorK (0), "
            f"got {weight_layout}"
        )
    if gemm1_bias is not None or gemm2_bias is not None:
        raise NotImplementedError(
            "Cake SM-capped MXFP8 MoE does not support gemm1_bias or gemm2_bias"
        )
    if routing_replay_out is not None:
        raise NotImplementedError(
            "Cake SM-capped MXFP8 MoE does not support routing_replay_out"
        )
    if (
        valid_intermediate_size is not None
        and valid_intermediate_size != intermediate_size
    ):
        raise NotImplementedError(
            "Cake SM-capped MXFP8 MoE requires valid_intermediate_size == intermediate_size"
        )
    if hidden_states.dtype != torch.float8_e4m3fn:
        raise ValueError(
            "Cake SM-capped MXFP8 MoE requires float8_e4m3fn hidden_states, "
            f"got {hidden_states.dtype}"
        )
    if num_sms is not None and num_sms <= 0:
        raise ValueError(f"num_sms must be a positive integer, got {num_sms}")

    device = hidden_states.device
    num_tokens, hidden_size = int(hidden_states.shape[0]), int(hidden_states.shape[1])
    if hidden_size % 256 != 0:
        raise ValueError(
            f"Cake SM-capped MXFP8 MoE requires hidden_size % 256 == 0, got {hidden_size}"
        )
    if intermediate_size % 256 != 0:
        raise ValueError(
            "Cake SM-capped MXFP8 MoE requires intermediate_size % 256 == 0, "
            f"got {intermediate_size}"
        )

    nfse = 0 if num_fused_shared_experts is None else int(num_fused_shared_experts)
    total_k = top_k + nfse
    total_e = num_experts + nfse
    chosen_tile_n = (
        cake_mxfp8_select_tile_n(num_tokens, total_k, total_e, hidden_size)
        if tile_n is None
        else int(tile_n)
    )
    if chosen_tile_n not in TILE_NS:
        raise ValueError(f"tile_n must be one of {TILE_NS}, got {chosen_tile_n}")
    block_k_fc1 = _BLOCK_K_FC1[chosen_tile_n]
    if hidden_size % block_k_fc1 != 0:
        raise ValueError(
            f"tile_n={chosen_tile_n} requires hidden_size % {block_k_fc1} == 0, "
            f"got {hidden_size}"
        )

    output_width = hidden_size if valid_hidden_size is None else int(valid_hidden_size)
    if (
        not do_finalize
        and valid_hidden_size is not None
        and valid_hidden_size != hidden_size
    ):
        raise ValueError("valid_hidden_size requires do_finalize=True")

    if do_finalize:
        if output is None:
            out_tensor = torch.empty(
                (num_tokens, output_width), dtype=torch.bfloat16, device=device
            )
        else:
            if (
                output.dtype != torch.bfloat16
                or output.device != device
                or tuple(output.shape) != (num_tokens, output_width)
            ):
                raise ValueError(
                    f"output must have shape {(num_tokens, output_width)}, "
                    f"dtype bfloat16 on {device}, got {tuple(output.shape)} "
                    f"{output.dtype} on {output.device}"
                )
            out_tensor = output
    else:
        out_tensor = None

    fc1_handle = _programs.handle(f"FC1_N{chosen_tile_n}", device)
    fc2_handle = _programs.handle(f"FC2_N{chosen_tile_n}", device)
    use_vec_finalize = (
        do_finalize and total_k % 4 == 0 and total_k <= 64 and output_width % 8 == 0
    )
    fin_handle = (
        _programs.handle("FINALIZE_VEC_BF16", device) if use_vec_finalize else None
    )

    layout, total_bytes = _workspace_layout(
        num_tokens,
        hidden_size,
        intermediate_size,
        num_experts,
        top_k,
        nfse,
        chosen_tile_n,
    )
    ws = _slice_workspace(workspace_buffer, layout, total_bytes, device)

    max_ctas = int(ws["cta_idx_xy_to_batch_idx"].shape[0])
    pdl_enabled = device_support_pdl(device) if enable_pdl is None else bool(enable_pdl)

    # 1. Routing (FlashInfer trtllm-gen routing into workspace tensors).
    get_trtllm_gen_routing_module().trtllm_gen_routing(
        routing_logits,
        routing_bias,
        ws["topk_packed"],
        ws["topk_weights"],
        ws["expert_count_histogram"],
        ws["total_num_padded_tokens"],
        ws["expanded_idx_to_permuted_idx"],
        ws["permuted_idx_to_token_idx"],
        ws["cta_idx_xy_to_batch_idx"],
        ws["cta_idx_xy_to_mn_limit"],
        ws["num_non_exiting_ctas"],
        top_k,
        nfse,
        0 if n_group is None else int(n_group),
        0 if topk_group is None else int(topk_group),
        local_expert_offset,
        local_num_experts,
        1.0 if routed_scaling_factor is None else float(routed_scaling_factor),
        chosen_tile_n,
        int(routing_method_type),
        bool(norm_topk_prob),
        pdl_enabled,
    )

    dev_idx = (
        int(device.index) if device.index is not None else torch.cuda.current_device()
    )
    def_clamp, def_alpha, def_beta = _default_act_params(dev_idx, local_num_experts)
    clamp_t = def_clamp if gemm1_clamp_limit is None else gemm1_clamp_limit
    alpha_t = def_alpha if gemm1_alpha is None else gemm1_alpha
    beta_t = def_beta if gemm1_beta is None else gemm1_beta

    grid_m_fc1 = intermediate_size // 64
    k_tiles_fc1 = hidden_size // block_k_fc1
    fc1_grid = cake_mxfp8_grid(grid_m_fc1, max_ctas, device, num_sms=num_sms)

    grid_m_fc2 = hidden_size // 128
    k_tiles_fc2 = intermediate_size // _BLOCK_K_FC2
    fc2_grid = cake_mxfp8_grid(grid_m_fc2, max_ctas, device, num_sms=num_sms)

    a_fc1 = gemm1_weights.view(torch.uint8)
    b_fc1 = hidden_states.view(torch.uint8)
    sfa_fc1 = gemm1_weights_scale.view(torch.uint8).view(
        local_num_experts * grid_m_fc1, hidden_size // 128, 2, 256
    )
    sfb_fc1 = hidden_states_scale.view(torch.uint8).view(num_tokens, hidden_size // 32)

    a_fc2 = gemm2_weights.view(torch.uint8)
    sfa_fc2 = gemm2_weights_scale.view(torch.uint8).view(
        local_num_experts * grid_m_fc2, intermediate_size // 128, 2, 256
    )
    fc2_counter = _fc2_work_counter(device)

    with tvm_ffi.use_torch_stream():
        # 2. FC1 (stateless StaticPersistent, SM-capped).
        fc1_handle.entry(
            a_fc1,
            b_fc1,
            sfa_fc1,
            sfb_fc1,
            ws["fc1_c"],
            ws["fc1_sfc"],
            ws["permuted_idx_to_token_idx"],
            ws["cta_idx_xy_to_batch_idx"],
            ws["cta_idx_xy_to_mn_limit"],
            ws["num_non_exiting_ctas"],
            clamp_t,
            alpha_t,
            beta_t,
            intermediate_size,
            hidden_size,
            grid_m_fc1,
            max_ctas,
            k_tiles_fc1,
            fc1_grid[0],
            fc1_grid[1],
            fc1_grid[2],
        )

        # 3. FC2 (resident self-resetting work_counter, SM-capped).
        fc2_handle.entry(
            a_fc2,
            ws["fc1_c"],
            sfa_fc2,
            ws["fc1_sfc"],
            ws["fc2_out"],
            ws["cta_idx_xy_to_batch_idx"],
            ws["cta_idx_xy_to_mn_limit"],
            ws["num_non_exiting_ctas"],
            fc2_counter,
            grid_m_fc2,
            max_ctas,
            k_tiles_fc2,
            fc2_grid[0],
            fc2_grid[1],
            fc2_grid[2],
        )

        # 4. Finalize (PDL-chained).
        if do_finalize:
            assert out_tensor is not None
            if fin_handle is not None:
                fin_handle.entry(
                    ws["fc2_out"],
                    ws["topk_weights"],
                    out_tensor,
                    ws["expanded_idx_to_permuted_idx"],
                    output_width,
                    hidden_size,
                    num_tokens,
                    total_k,
                    num_tokens,
                    1,
                    1,
                )
            else:
                _finalize_fallback(
                    ws["fc2_out"],
                    ws["topk_weights"],
                    ws["expanded_idx_to_permuted_idx"],
                    out_tensor,
                )
            return out_tensor

    return [
        ws["fc2_out"],
        ws["topk_weights"],
        ws["expanded_idx_to_permuted_idx"],
    ]
