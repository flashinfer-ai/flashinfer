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

import functools
import logging
import socket
from ctypes import c_void_p, cast, create_string_buffer
from types import SimpleNamespace
from typing import List, Literal, Optional, Tuple, Union
from typing_extensions import deprecated

from flashinfer.comm.mnnvl import (
    CommBackend,
    SymmDeviceMemory,
    TorchDistBackend,
    is_multicast_supported,
)
import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from ..jit.comm import gen_trtllm_comm_module
from ..utils import (
    get_compute_capability,
    get_device_properties,
    register_custom_op,
    round_up,
)

logger = logging.getLogger(__name__)
from .cuda_ipc import cudart
from .torch_symmetric_memory import _alloc_symm_buffer_bytes


class AllReduceStrategyType:
    # NOTE: for trtllm_custom_all_reduce
    NCCL = 0
    MIN_LATENCY = 1
    UB = 2
    AUTO = 3
    ONESHOT = 4
    TWOSHOT = 5
    LOWPRECISION = 6


class AllReduceStrategyConfig:
    # NOTE: for trtllm_custom_all_reduce
    USE_MEMCPY = 1 << 0
    PUSH_MODE = 1 << 1


class AllReduceFusionOp:
    # NOTE: for trtllm_custom_all_reduce
    NONE = 0
    RESIDUAL_RMS_NORM = 1
    LAST_PROCESS_FOR_UB = 2
    RESIDUAL_RMS_PREPOST_NORM = 3
    RESIDUAL_RMS_NORM_QUANT_FP8 = 4
    RESIDUAL_RMS_NORM_QUANT_NVFP4 = 5
    RESIDUAL_RMS_NORM_OUT_QUANT_FP8 = 6
    RESIDUAL_RMS_NORM_OUT_QUANT_NVFP4 = 7
    MOE_ALLREDUCE_RESIDUAL_RMS_NORM = 8
    MOE_FINALIZE_ALLREDUCE_RESIDUAL_RMS_NORM = 9


class AllReduceFusionPattern:
    # NOTE: for trtllm_allreduce_fusion
    # Basic all-reduce pattern
    kAllReduce = 0
    # All-reduce followed by residual add and RMS norm
    kARResidualRMSNorm = 1
    # All-reduce followed by residual add, RMS norm and FP8 quantization
    kARResidualRMSNormFP8Quant = 2
    # All-reduce followed by residual add, RMS norm and FP4 quantization
    kARResidualRMSNormFP4Quant = 3
    # All-reduce followed by residual add, RMS norm and FP8 quantization, with norm output
    kARResidualRMSNormOutFP8Quant = 4
    # All-reduce followed by residual add, RMS norm and FP4 quantization, with norm output
    kARResidualRMSNormOutFP4Quant = 5
    # MoE reduction + all-reduce + residual add + RMS norm (+ optional quantization)
    # Fuses expert weighted reduction with allreduce and norm in a single kernel.
    kMoEReductionARResidualRMSNorm = 6
    # MoE finalize + all-reduce + residual add + RMS norm
    # Fuses top-k expert gather/scale with allreduce and norm in a single kernel.
    # Supports shared expert output addition (e.g. DeepSeek architecture).
    kMoEFinalizeARResidualRMSNorm = 7
    # All-reduce followed by residual add, RMS norm and per-token-group FP8 quantization
    # with UE8M0 packed scales
    kARResidualRMSNormPerTokenGroupFP8PackedQuant = 8
    # Same as kARResidualRMSNormPerTokenGroupFP8PackedQuant, with norm output
    kARResidualRMSNormOutPerTokenGroupFP8PackedQuant = 9
    # All-reduce followed by residual add, RMS norm and dynamic per-token FP8 quantization
    kARResidualRMSNormDynamicFP8Quant = 10
    # Dynamic per-token FP8 quantization variant that also materializes norm output
    kARResidualRMSNormOutDynamicFP8Quant = 11
    # MoE finalize + all-reduce + residual add + RMS norm + static per-tensor FP8
    # quantization. MNNVL CuTe DSL only; the C++ trtllm_allreduce_fusion kernels
    # do not define this value.
    kMoEFinalizeARResidualRMSNormFP8Quant = 12
    # All-reduce followed by residual add, RMS norm and MXFP8 quantization
    # (E4M3 data, one UE8M0 scale per 32 elements, swizzled 128x4 or linear scales)
    kARResidualRMSNormMXFP8Quant = 13
    # Same as kARResidualRMSNormMXFP8Quant, with norm output
    kARResidualRMSNormOutMXFP8Quant = 14


class QuantizationSFLayout:
    # Block scale factors are stored in swizzled layout for cutlass FP4 kernel. Scale factor
    # blocks are organized in 512-byte blocks in global memory, with each block having 128x4 FP8
    # values. The SF matrix dimensions are therefore padded - rows to the nearest multiple of 128 and
    # columns to the nearest multiple of 4.
    #
    # The scale factor block rows map to data block rows in an interleaved pattern:
    # For a scale factor row 'i', it maps to data block row: (i % 4) * 32 + (i / 4)
    # Column 'j' in the scale factor block corresponds to scaling the j-th block in the data tensor.
    SWIZZLED_128x4 = 0
    SWIZZLED_8x4 = 1
    # Block scale factors are stored in linear layout (row-major). This is used in some trtllm-gen
    # kernels standard.
    LINEAR = 2


@functools.cache
def get_trtllm_comm_module():
    module = gen_trtllm_comm_module().build_and_load()

    @register_custom_op(
        "flashinfer::trtllm_lamport_initialize", mutates_args=["buffer"]
    )
    def trtllm_lamport_initialize(
        buffer_ptr: int, size: int, dtype: torch.dtype
    ) -> None:
        module.trtllm_lamport_initialize(buffer_ptr, size, dtype)

    @register_custom_op(
        "flashinfer::trtllm_lamport_initialize_all",
        mutates_args=["buffer_0_ptr", "buffer_1_ptr", "buffer_2_ptr", "size", "dtype"],
    )
    def trtllm_lamport_initialize_all(
        buffer_0_ptr: int,
        buffer_1_ptr: int,
        buffer_2_ptr: int,
        size: int,
        dtype: torch.dtype,
    ) -> None:
        module.trtllm_lamport_initialize_all(
            buffer_0_ptr, buffer_1_ptr, buffer_2_ptr, size, dtype
        )

    @register_custom_op(
        "flashinfer::trtllm_allreduce_fusion",
        mutates_args=[
            "allreduce_in",
            "world_size",
            "world_rank",
            "token_num",
            "hidden_dim",
            "workspace_ptrs",
            "launch_with_pdl",
            "use_oneshot",
            "trigger_completion_at_end",
            "fp32_acc",
            "pattern_code",
            "allreduce_out",
            "residual_in",
            "residual_out",
            "norm_out",
            "quant_out",
            "scale_out",
            "rms_gamma",
            "rms_eps",
            "scale_factor",
            "layout_code",
            "block_quant_group_size",
        ],
    )
    def trtllm_allreduce_fusion(
        allreduce_in: torch.Tensor,
        world_size: int,
        world_rank: int,
        token_num: int,
        hidden_dim: int,
        workspace_ptrs: torch.Tensor,
        launch_with_pdl: bool,
        use_oneshot: bool,
        trigger_completion_at_end: bool,
        fp32_acc: bool,
        pattern_code: AllReduceFusionPattern,
        allreduce_out: Optional[torch.Tensor],
        residual_in: Optional[torch.Tensor],
        residual_out: Optional[torch.Tensor],
        norm_out: Optional[torch.Tensor],
        quant_out: Optional[torch.Tensor],
        scale_out: Optional[torch.Tensor],
        rms_gamma: Optional[torch.Tensor],
        rms_eps: Optional[float],
        scale_factor: Optional[Union[torch.Tensor, float]],
        layout_code: Optional[QuantizationSFLayout],
        block_quant_group_size: Optional[int] = None,
        weight_bias: Optional[float] = None,
    ) -> None:
        module.trtllm_allreduce_fusion(
            allreduce_in,
            world_size,
            world_rank,
            token_num,
            hidden_dim,
            workspace_ptrs,
            launch_with_pdl,
            use_oneshot,
            trigger_completion_at_end,
            fp32_acc,
            pattern_code,
            allreduce_out,
            residual_in,
            residual_out,
            norm_out,
            quant_out,
            scale_out,
            rms_gamma,
            rms_eps,
            scale_factor,
            layout_code,
            block_quant_group_size,
            weight_bias,
        )

    @register_custom_op(
        "flashinfer::trtllm_moe_allreduce_fusion",
        mutates_args=[
            "out",
            "tp_size",
            "tp_rank",
            "token_num",
            "hidden_dim",
            "workspace_ptrs",
            "launch_with_pdl",
            "residual_in",
            "rms_gamma",
            "rms_eps",
            "scale_factor",
            "moe_reduction_device_num_experts",
            "moe_reduction_scale_input",
            "moe_reduction_active_experts_token_input",
            "moe_reduction_token_input",
            "layout_code",
            "allreduce_out",
            "residual_out",
            "norm_out",
            "quant_out",
            "scale_out",
        ],
    )
    def trtllm_moe_allreduce_fusion(
        world_size: int,
        world_rank: int,
        token_num: int,
        hidden_dim: int,
        workspace_ptrs: torch.Tensor,
        launch_with_pdl: bool,
        residual_in: torch.Tensor,
        rms_gamma: torch.Tensor,
        rms_eps: float,
        scale_factor: float,
        moe_reduction_device_num_experts: int,
        moe_reduction_scale_input: torch.Tensor,
        moe_reduction_active_experts_token_input: torch.Tensor,
        moe_reduction_token_input: torch.Tensor,
        layout_code: Optional[QuantizationSFLayout],
        moe_allreduce_out: Optional[torch.Tensor],
        residual_out: Optional[torch.Tensor],
        norm_out: Optional[torch.Tensor],
        quant_out: Optional[torch.Tensor],
        scale_out: Optional[torch.Tensor],
        weight_bias: Optional[float] = None,
    ) -> None:
        module.trtllm_moe_allreduce_fusion(
            world_size,
            world_rank,
            token_num,
            hidden_dim,
            workspace_ptrs,
            launch_with_pdl,
            residual_in,
            rms_gamma,
            rms_eps,
            scale_factor,
            moe_reduction_device_num_experts,
            moe_reduction_scale_input,
            moe_reduction_active_experts_token_input,
            moe_reduction_token_input,
            layout_code,
            moe_allreduce_out,
            residual_out,
            norm_out,
            quant_out,
            scale_out,
            weight_bias,
        )

    @register_custom_op(
        "flashinfer::trtllm_moe_finalize_allreduce_fusion",
        mutates_args=["residual_out", "norm_out", "quant_out", "scale_out"],
    )
    def trtllm_moe_finalize_allreduce_fusion(
        allreduce_in: torch.Tensor,
        residual_in: torch.Tensor,
        norm_weight: torch.Tensor,
        expanded_idx_to_permuted_idx: torch.Tensor,
        norm_out: Optional[torch.Tensor],
        residual_out: Optional[torch.Tensor],
        quant_out: Optional[torch.Tensor],
        scale_out: Optional[torch.Tensor],
        launch_with_pdl: bool,
        workspace: torch.Tensor,
        world_rank: int,
        world_size: int,
        eps: float,
        shared_expert_output: Optional[torch.Tensor],
        expert_scale_factor: Optional[torch.Tensor],
        routed_scaling_factor: Optional[float],
        weight_bias: Optional[float] = None,
    ) -> None:
        module.trtllm_moe_finalize_allreduce_fusion(
            allreduce_in,
            residual_in,
            norm_weight,
            expanded_idx_to_permuted_idx,
            norm_out,
            residual_out,
            quant_out,
            scale_out,
            launch_with_pdl,
            workspace,
            world_rank,
            world_size,
            eps,
            shared_expert_output,
            expert_scale_factor,
            routed_scaling_factor,
            weight_bias,
        )

    return SimpleNamespace(
        trtllm_lamport_initialize=trtllm_lamport_initialize,
        trtllm_lamport_initialize_all=trtllm_lamport_initialize_all,
        trtllm_allreduce_fusion=trtllm_allreduce_fusion,
        trtllm_moe_allreduce_fusion=trtllm_moe_allreduce_fusion,
        trtllm_moe_finalize_allreduce_fusion=trtllm_moe_finalize_allreduce_fusion,
    )


_symm_workspace_refs: dict[int, list[object]] = {}


def _host_id() -> str:
    """Identify the physical host via kernel boot_id (container-safe) or hostname."""
    try:
        with open("/proc/sys/kernel/random/boot_id") as f:
            boot_id = f.read().strip()
        if boot_id:
            return boot_id
    except OSError:
        pass
    return socket.gethostname()


def trtllm_destroy_ipc_workspace_for_all_reduce(
    workspace: List[List[int]], group: Optional[ProcessGroup] = None
) -> None:
    """Release the symmetric-memory references held for an IPC workspace.

    Kept for backwards compatibility with existing callers. The legacy
    ``trtllm_create_ipc_workspace_for_all_reduce`` it was originally paired with
    has been removed; use
    :func:`trtllm_destroy_ipc_workspace_for_all_reduce_fusion` for workspaces
    created by ``trtllm_create_ipc_workspace_for_all_reduce_fusion``. The two
    are behaviourally identical.

    Releases the symmetric memory references held internally. The workspace
    list should not be used after this call.

    Args:
        workspace: The ipc_handles list returned by the create function.
        group: Unused, kept for API compatibility.
    """
    _symm_workspace_refs.pop(id(workspace), None)


BarrierFlagCount = 256

MAX_COMM_SIZE = 2147483647 & ~((1 << 21) - 1)  # MAX_INT32 rounded down to 2MB


def _initialize_allreduce_fusion_protocol(
    ipc_handles: List[List[int]],
    tp_rank: int,
    flag_size: int,
    lamport_buffer_size: int,
    lamport_comm_size: int,
    use_fp32_lamport: bool,
    control_flag_ptr: int,
) -> None:
    cudart.cudaMemset(c_void_p(ipc_handles[1][tp_rank]), 0, flag_size)

    lamport_dtype = torch.float32 if use_fp32_lamport else torch.float16
    aligned_size = round_up(lamport_buffer_size, 16)
    trtllm_lamport_initialize(
        ipc_handles[2][tp_rank],
        aligned_size // (4 if use_fp32_lamport else 2),
        lamport_dtype,
    )

    cudart.cudaMemset(c_void_p(control_flag_ptr), 0, 5 * 4)
    lamport_comm_size_bytes = create_string_buffer(
        lamport_comm_size.to_bytes(4, byteorder="little"), 4
    )
    cudart.cudaMemcpy(
        c_void_p(control_flag_ptr + 3 * 4), cast(lamport_comm_size_bytes, c_void_p), 4
    )


@deprecated(
    "use the unified API allreduce.py instead. It will internally call trtllm_create_ipc_workspace_for_all_reduce_fusion."
)
def trtllm_create_ipc_workspace_for_all_reduce_fusion(
    tp_rank: int,
    tp_size: int,
    max_token_num: int,
    hidden_dim,
    use_fp32_lamport: bool = False,
    group: Optional[ProcessGroup] = None,
    create_metadata: bool = False,
    comm_backend: Optional[CommBackend] = None,
    use_symm_dev_mem: bool = False,
) -> Union[
    Tuple[List[List[int]], torch.Tensor],
    Tuple[List[List[int]], torch.Tensor, dict],
    Tuple[List[List[int]], torch.Tensor, List[SymmDeviceMemory], dict],
]:
    """
    Parameters:
    - tp_rank: the rank of the current process.
    - tp_size: the size of the process group.
    - max_token_num: the maximum number of tokens in a sequence.
    - hidden_dim: the dimension of the hidden states.
    - use_fp32_lamport: if True, we will use fp32 datatype in allreduce fusion.
    - group: the process group to use.
    - create_metadata: if True, return metadata dict as third element (default: False).
    - comm_backend: the communication backend to use.
    - use_symm_dev_mem: if True, we will use symmetric device memory for the workspace.

    Returns:
    - If create_metadata=False: (ipc_handles, workspace_tensor)
    - If create_metadata=True: and use_symm_dev_mem=False: (ipc_handles, workspace_tensor, metadata)
      where metadata contains: tp_rank, tp_size, max_token_num, hidden_dim,
      use_fp32_lamport, buffer_size, flag_size, lamport_comm_size, lamport_buffer_size, sm90_tp8
    - If create_metadata=True: and use_symm_dev_mem=True: (ipc_handles, workspace_tensor, mem_handles,metadata)
      where metadata contains: tp_rank, tp_size, max_token_num, hidden_dim,
      use_fp32_lamport, buffer_size, flag_size, lamport_comm_size,
      lamport_buffer_size, sm90_tp8, control_flag_ptr
      and mem_handles is a list of SymmDeviceMemory objects.

    Note: The optional parameters make the API clunky at this time. This will be refactored in the future, at the cost of backward compatibility, where the default behavior will be
    create_metadata=True and use_symm_dev_mem=True.

    Note:
    We would init 3 IPC buffers for trtllm_custom_all_reduce_fusion.
    They are sized as follows:
    [buffer_size, flag_size, lamport_buffer_size * 3]
    where:
    - buffer_size: tp_size * max_token_num * hidden_dim * sizeof(elem)
    - flag_size: tp_size * BarrierFlagCount * sizeof(int)
    - lamport_buffer_size: tp_size * max_token_num * tp_size * hidden_dim * sizeof(half)
      where sizeof(elem) = 2 (fp16/bf16) or 4 (fp32 when use_fp32_lamport=True)
    The workspace is passed as workspace field in AllReduceFusionParams.

    We use tp_size and world_size here interchangeably (allReduceFusion).

    Reference: trtllm, cpp/tensorrt_llm/kernels/communicationKernels/allReduceWorkspace.cu, Workspace init
    """

    if comm_backend is None and use_symm_dev_mem:
        comm_backend = TorchDistBackend(group=group)

    # No need to support all variations. In the future we only support create_metadata=True and use_symm_dev_mem=True.
    if use_symm_dev_mem and not create_metadata:
        raise ValueError("use_symm_dev_mem is only supported when create_metadata=True")

    # The two-shot kernel writes 2 * token_num * hidden_dim elements of the input
    # dtype into each rank's buffer, so size it by the element size (fp32 is 4 bytes).
    buffer_size = tp_size * max_token_num * hidden_dim * (4 if use_fp32_lamport else 2)
    flag_size = tp_size * BarrierFlagCount * 4
    # lamport_comm_size = tp_size * max(max_token_num, OneShotMaxToken) * hidden_dim * 2
    # enable larger workspace for cases > OneShotMaxToken
    lamport_comm_size = (
        tp_size * max_token_num * hidden_dim * 2
        if not use_fp32_lamport
        else tp_size * max_token_num * hidden_dim * 4
    )
    if lamport_comm_size > MAX_COMM_SIZE:
        logging.warning(
            f"warning: lamport_comm_size {lamport_comm_size} is greater than MAX_COMM_SIZE {MAX_COMM_SIZE}, set to MAX_COMM_SIZE"
        )
        lamport_comm_size = MAX_COMM_SIZE

    lamport_buffer_size = lamport_comm_size * 3

    device = torch.device(f"cuda:{torch.cuda.current_device()}")
    sm90_tp8 = False
    if tp_size == 8:
        comm = (
            comm_backend
            if use_symm_dev_mem
            else (TorchDistBackend(group=group) if dist.is_initialized() else None)
        )
        if comm is not None and comm.Get_size() == tp_size:
            target = None
            try:
                if get_compute_capability(device) == (9, 0) and is_multicast_supported(
                    device.index
                ):
                    target = (
                        tp_rank,
                        _host_id(),
                        get_device_properties(device).multi_processor_count,
                    )
            except Exception:
                target = None
            # All ranks vote so they select the same communication protocol.
            targets = comm.allgather(target)
            sm90_tp8 = (
                len(targets) == tp_size
                and None not in targets
                and {t[0] for t in targets} == set(range(tp_size))
                and len({(t[1], t[2]) for t in targets}) == 1
            )

    symm_refs: list[object] = []

    # we should init 3 buffers for all reduce fusion:
    # [buffer_size, flag_size, lamport_buffer_size]

    ipc_handles: List[List[int]] = list()
    mem_handles: List[SymmDeviceMemory] = list()
    lamport_buffer_dtype = torch.float16 if not use_fp32_lamport else torch.float32
    for size, dtype in [
        (buffer_size, torch.float32),
        (flag_size, torch.int32),
        (lamport_buffer_size, lamport_buffer_dtype),
    ]:
        aligned_size = round_up(size, 16)

        if use_symm_dev_mem:
            assert comm_backend is not None
            handle = SymmDeviceMemory(
                buf_size=aligned_size,
                group_size=tp_size,
                group_rank=tp_rank,
                device_idx=device.index,
                comm_backend_for_handle_transfer=comm_backend,
                enable_multicast=False,
                allocate_signal_pads=False,
            )
            ptrs = handle.get_buffer_ptrs_host()
            symm_refs.append(handle)
            mem_handles.append(handle)
        else:
            group_name = (
                group.group_name
                if group is not None
                else torch.distributed.group.WORLD.group_name
            )
            ptrs, tensor, handle = _alloc_symm_buffer_bytes(
                aligned_size,
                tp_size,
                dtype,
                device,
                group_name,
            )
            symm_refs.append((tensor, handle))
        ipc_handles.append(ptrs)

    logger.debug(
        "rank %s allocated ipc_handles: %s",
        tp_rank,
        [[hex(handle) for handle in sublist] for sublist in ipc_handles],
    )

    _symm_workspace_refs[id(ipc_handles)] = symm_refs

    cudart.cudaMemset(c_void_p(ipc_handles[1][tp_rank]), 0, flag_size)

    # Initialize lamport buffer
    aligned_lamport_buffer_size = round_up(lamport_buffer_size, 16)
    if use_fp32_lamport:
        trtllm_lamport_initialize(
            ipc_handles[2][tp_rank], aligned_lamport_buffer_size // 4, torch.float32
        )
    else:
        trtllm_lamport_initialize(
            ipc_handles[2][tp_rank], aligned_lamport_buffer_size // 2, torch.float16
        )

    # initialize workspace
    workspace = list()
    # add ipc handles to workspace
    for ipc_handle in ipc_handles:
        for rank in range(tp_size):
            workspace.append(ipc_handle[rank])

    # add flags to workspace
    """
    NOTE:
    The flags are for the lamport communication states.
    atomic flag read counter: kernel_flag_ptr[0] = 0;
    non-lamport flag: kernel_flag_ptr[1] = 0;
    lamport flag: kernel_flag_ptr[2] = 0;
    lamport triple buffer offset: kernel_flag_ptr[3] = lamport_comm_size;
    lamport clear size in 16-bit units: kernel_flag_ptr[4] = 0;
    """
    # malloc cuda memory of int32_t * 5
    flag_ptr = cudart.cudaMalloc(5 * 4)
    # initialize the flag to [0,0,0,lamport_comm_size,0]
    cudart.cudaMemset(flag_ptr, 0, 5 * 4)
    # Set flag_ptr[3] = lamport_comm_size
    lamport_comm_size_bytes = lamport_comm_size.to_bytes(4, byteorder="little")
    cudart.cudaMemcpy(
        c_void_p(flag_ptr.value + 3 * 4), cast(lamport_comm_size_bytes, c_void_p), 4
    )
    logger.debug("set flag_ptr[3] = lamport_comm_size: %s", lamport_comm_size)
    # add flag_ptr to workspace
    workspace.append(flag_ptr.value)

    for i in range(len(workspace)):
        logger.debug("Rank %s workspace[%d] %s", tp_rank, i, hex(workspace[i]))

    # Store workspace pointers in device tensor
    workspace_tensor = torch.tensor(
        workspace, dtype=torch.int64, device=torch.device("cuda")
    )
    torch.cuda.synchronize()
    if use_symm_dev_mem:
        comm_backend.barrier()  # must sync after create_workspace
    else:
        dist.barrier(group=group)

    if create_metadata:
        metadata = {
            "tp_rank": tp_rank,
            "tp_size": tp_size,
            "max_token_num": max_token_num,
            "hidden_dim": hidden_dim,
            "use_fp32_lamport": use_fp32_lamport,
            "buffer_size": buffer_size,
            "flag_size": flag_size,
            "lamport_comm_size": lamport_comm_size,
            "lamport_buffer_size": lamport_buffer_size,
            "sm90_tp8": sm90_tp8,
        }
        if use_symm_dev_mem:
            metadata["control_flag_ptr"] = flag_ptr.value
            return ipc_handles, workspace_tensor, mem_handles, metadata
        else:
            return ipc_handles, workspace_tensor, metadata

    else:
        return ipc_handles, workspace_tensor


def trtllm_destroy_ipc_workspace_for_all_reduce_fusion(
    workspace: List[List[int]], group: Optional[ProcessGroup] = None
) -> None:
    """Destroy a workspace created by trtllm_create_ipc_workspace_for_all_reduce_fusion.

    Releases the symmetric memory references held internally. The workspace
    list should not be used after this call.

    Args:
        workspace: The ipc_handles list returned by the create function.
        group: Unused, kept for API compatibility.
    """
    _symm_workspace_refs.pop(id(workspace), None)


# allReduce fused quant utils
def compute_fp4_swizzled_layout_sf_size(total_row: int, total_column: int) -> int:
    r"""Compute the padded size (rows times columns) of the FP4 swizzled layout.

    Parameters
    ----------
    total_row : int
        Logical row count of the un-padded layout.
    total_column : int
        Logical column count of the un-padded layout.

    Returns
    -------
    int
        ``padded_row * padded_column`` for the swizzled layout.
    """

    def pad_up(x, y):
        return ((x + y - 1) // y) * y

    padded_row = pad_up(total_row, 128)
    padded_column = pad_up(total_column, 4)
    return padded_row * padded_column


def trtllm_lamport_initialize(buffer_ptr: int, size: int, dtype: torch.dtype) -> None:
    r"""Initialize a single Lamport-style buffer to negative zero.

    Parameters
    ----------
    buffer_ptr : int
        Device pointer to the buffer.
    size : int
        Number of elements in the buffer.
    dtype : torch.dtype
        Element dtype of the buffer.
    """
    get_trtllm_comm_module().trtllm_lamport_initialize(buffer_ptr, size, dtype)


def trtllm_lamport_initialize_all(
    buffer_0_ptr: int,
    buffer_1_ptr: int,
    buffer_2_ptr: int,
    size: int,
    dtype: torch.dtype,
) -> None:
    r"""Initialize three Lamport buffers to negative zero.

    Parameters
    ----------
    buffer_0_ptr : int
        Device pointer to the first buffer.
    buffer_1_ptr : int
        Device pointer to the second buffer.
    buffer_2_ptr : int
        Device pointer to the third buffer.
    size : int
        Number of elements in each buffer.
    dtype : torch.dtype
        Element dtype of each buffer.
    """

    get_trtllm_comm_module().trtllm_lamport_initialize_all(
        buffer_0_ptr, buffer_1_ptr, buffer_2_ptr, size, dtype
    )


# Heuristics based on all configs of trtllm_allreduce_fusion on B200.
# Empirically, the fusion pattern and fp32_acc are irrelevant to the decision.
_use_oneshot_heuristics: dict[int, int] = {
    2: 512,
    4: 64,
    8: 42,
    16: 42,  # Use the TP8 budget until TP16 is calibrated.
}


def _should_use_oneshot(
    token_num: int,
    hidden_dim: int,
    dtype: torch.dtype,
    world_size: int,
    *,
    sm90_tp8: bool = False,
) -> bool:
    vec_size = 16 // dtype.itemsize
    if token_num <= world_size or hidden_dim // vec_size < world_size:
        return True

    comm_bytes = token_num * hidden_dim * 2 * world_size * dtype.itemsize
    if world_size == 8 and sm90_tp8 and dtype.itemsize == 2:
        return comm_bytes <= (16 << 20)

    return comm_bytes <= (_use_oneshot_heuristics[world_size] << 20)


def check_trtllm_allreduce_fusion_workspace_metadata(
    token_num: int,
    hidden_dim: int,
    world_size: int,
    dtype: torch.dtype,
    metadata: dict,
) -> None:
    errors = []
    required_keys = ["max_token_num", "tp_size", "hidden_dim", "use_fp32_lamport"]
    for key in required_keys:
        if key not in metadata:
            errors.append(f"Workspace metadata is missing required key: {key}")
    if errors:
        error_msg = "Workspace metadata validation failed:\n" + "\n".join(
            f"  - {e}" for e in errors
        )
        raise ValueError(error_msg)

    # world_size must match tp_size (flag size depends on it)
    if world_size != metadata["tp_size"]:
        errors.append(
            f"world_size ({world_size}) does not match workspace tp_size ({metadata['tp_size']}). "
            f"Workspace was created for tp_size={metadata['tp_size']}."
        )

    # token_num * hidden_dim must not exceed max_token_num * hidden_dim
    if token_num * hidden_dim > metadata["max_token_num"] * metadata["hidden_dim"]:
        errors.append(
            f"token_num ({token_num}) * hidden_dim ({hidden_dim}) exceeds workspace max_token_num ({metadata['max_token_num']}) * hidden_dim ({metadata['hidden_dim']}). "
            f"This may cause Illegal Memory Access."
        )

    # use_fp32_lamport must match
    if metadata["use_fp32_lamport"] != (dtype == torch.float32):
        errors.append(
            f"use_fp32_lamport ({metadata['use_fp32_lamport']}) does not match allreduce_in.dtype ({dtype}). "
            f"Workspace was created for use_fp32_lamport={metadata['use_fp32_lamport']}."
        )
    if errors:
        error_msg = "Workspace validation failed:\n" + "\n".join(
            f"  - {e}" for e in errors
        )
        raise ValueError(error_msg)


@deprecated(
    "use the unified API allreduce.py instead. It will internally call trtllm_allreduce_fusion."
)
def trtllm_allreduce_fusion(
    allreduce_in: torch.Tensor,
    world_size: int,
    world_rank: int,
    token_num: int,
    hidden_dim: int,
    workspace_ptrs: torch.Tensor,
    launch_with_pdl: bool,
    trigger_completion_at_end: bool,
    fp32_acc: bool,
    pattern_code: AllReduceFusionPattern,
    use_oneshot: Optional[bool],
    allreduce_out: Optional[torch.Tensor],
    residual_in: Optional[torch.Tensor],
    residual_out: Optional[torch.Tensor],
    norm_out: Optional[torch.Tensor],
    quant_out: Optional[torch.Tensor],
    scale_out: Optional[torch.Tensor],
    rms_gamma: Optional[torch.Tensor],
    rms_eps: Optional[float],
    scale_factor: Optional[Union[torch.Tensor, float]],
    layout_code: Optional[QuantizationSFLayout],
    metadata: Optional[dict] = None,
    block_quant_group_size: Optional[int] = None,
    weight_bias: Optional[float] = None,
) -> None:
    """
    Parameters:
    - allreduce_in: the input tensor. [token_num, hidden_dim]
    - world_size: the size of the process group.
    - world_rank: the rank of the current process.
    - token_num: the number of tokens in the sequence.
    - hidden_dim: the dimension of the hidden states.
    - workspace_ptrs: the workspace pointers.
    - launch_with_pdl: whether to launch with pdl.
    - use_oneshot: whether to use oneshot. If None, internal heuristics will be used.
    - trigger_completion_at_end: whether to trigger completion at the end.
    - fp32_acc: whether to use fp32 accumulation.
    - pattern_code: the pattern code.
    - allreduce_out: the output tensor. [token_num, hidden_dim]
    - residual_in: the residual input tensor. [token_num, hidden_dim]
    - residual_out: the residual output tensor. [token_num, hidden_dim]
    - norm_out: the norm output tensor. [token_num, hidden_dim]
    - quant_out: the quant output tensor. [token_num, hidden_dim]
    - scale_out: the scale output tensor. Initialization reference: tests/comm/test_trtllm_allreduce_fusion.py
    - rms_gamma: the rms gamma tensor. [hidden_dim]
    - rms_eps: the rms epsilon value.
    - scale_factor: the scale factor. For cudaGraphs safety, it should be a tensor.
    - layout_code: the layout code.
    - metadata: optional workspace metadata dict from create_ipc_workspace_for_all_reduce_fusion.
                If provided, it validates that world_size == tp_size, the FP32 Lamport mode matches
                the input dtype, and token_num * hidden_dim does not exceed
                max_token_num * metadata["hidden_dim"]. Raises ValueError if validation fails.
    - block_quant_group_size: group size (in elements along hidden_dim) for per-token-group
                              block-wise FP8 quantization patterns
                              (e.g. ``kPerTokenGroupFP8Packed`` / DeepSeek-style FP8 with
                              UE8M0 packed scales). Number of consecutive elements that
                              share a single scale factor. Must be > 0 and divide
                              ``hidden_dim`` when the pattern requires it; ignored
                              (treated as 0 / unused) for patterns that do not perform
                              block-quantization.
    - weight_bias: bias added to rms_gamma before scaling.
                   None or 0.0 -> standard RMSNorm (out = gamma * x * rsqrt(...)).
                   1.0          -> Gemma / Qwen3.5 RMSNorm (out = (1 + gamma) * x * rsqrt(...)).
                   Ignored for kAllReduce and quant-only patterns that don't apply RMSNorm.
    """

    # Validate against workspace metadata if provided
    if metadata is not None:
        check_trtllm_allreduce_fusion_workspace_metadata(
            token_num, hidden_dim, world_size, allreduce_in.dtype, metadata
        )

    if use_oneshot is None:
        # Deprecated API keeps automatic selection independent of optional metadata
        # so ranks never diverge when metadata is omitted or workspace_ptrs is cloned.
        use_oneshot = _should_use_oneshot(
            token_num,
            hidden_dim,
            allreduce_in.dtype,
            world_size,
        )

    required_lamport_comm_size = (
        token_num * hidden_dim * 2 * world_size
        if allreduce_in.dtype != torch.float32
        else token_num * hidden_dim * 4 * world_size
    )

    if required_lamport_comm_size > MAX_COMM_SIZE and use_oneshot:
        logging.warning(
            f"required_lamport_comm_size {required_lamport_comm_size} is greater than MAX_COMM_SIZE {MAX_COMM_SIZE}. Cannot use oneshot in this case."
        )
        use_oneshot = False
    vec_size = 16 // allreduce_in.dtype.itemsize
    if not use_oneshot:
        if token_num <= world_size:
            raise ValueError("sequence length should be larger than tp_size")
        if hidden_dim // vec_size < world_size:
            raise ValueError(
                "hidden_dim // (16 // dtype.itemsize) must be >= world_size for two-shot"
            )

    if scale_factor is not None:
        if isinstance(scale_factor, torch.Tensor):
            scale_factor = scale_factor.to(torch.float32)
        else:
            scale_factor = torch.tensor(
                [scale_factor], dtype=torch.float32, device=allreduce_in.device
            )
    get_trtllm_comm_module().trtllm_allreduce_fusion(
        allreduce_in=allreduce_in,
        world_size=world_size,
        world_rank=world_rank,
        token_num=token_num,
        hidden_dim=hidden_dim,
        workspace_ptrs=workspace_ptrs,
        launch_with_pdl=launch_with_pdl,
        use_oneshot=use_oneshot,
        trigger_completion_at_end=trigger_completion_at_end,
        fp32_acc=fp32_acc,
        pattern_code=pattern_code,
        allreduce_out=allreduce_out,
        residual_in=residual_in,
        residual_out=residual_out,
        norm_out=norm_out,
        quant_out=quant_out,
        scale_out=scale_out,
        rms_gamma=rms_gamma,
        rms_eps=rms_eps,
        weight_bias=weight_bias,
        scale_factor=scale_factor,
        layout_code=layout_code,
        block_quant_group_size=block_quant_group_size,
    )


_CakeMoeAllReduceBackend = Literal["trtllm", "cake"]
_CAKE_MOE_ALLREDUCE_HIDDEN_DIM = 7168


def _check_cake_moe_allreduce_backend(backend: str) -> None:
    if backend not in ("trtllm", "cake"):
        raise ValueError(f"unsupported MoE all-reduce backend: {backend!r}")


def _check_cake_moe_allreduce_tensor(
    tensor: torch.Tensor,
    name: str,
    *,
    device: torch.device,
    dtype: torch.dtype,
    numel: Optional[int] = None,
) -> None:
    if tensor.device != device:
        raise ValueError(f"{name} must be on {device}")
    if tensor.dtype != dtype:
        raise ValueError(f"{name} must have dtype {dtype}")
    if numel is not None and tensor.numel() != numel:
        raise ValueError(f"{name} must contain {numel} elements")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")


def _check_cake_moe_allreduce_arch(device_index: int) -> None:
    capability = torch.cuda.get_device_capability(device_index)
    if capability not in ((10, 0), (10, 3)):
        raise ValueError(
            "Cake MoE all-reduce requires SM100 or SM103, got "
            f"SM{capability[0]}{capability[1]}"
        )


def _validate_cake_moe_allreduce(
    *,
    world_size: int,
    world_rank: int,
    token_num: int,
    hidden_dim: int,
    workspace_ptrs: torch.Tensor,
    residual_in: torch.Tensor,
    rms_gamma: torch.Tensor,
    moe_reduction_device_num_experts: int,
    moe_reduction_scale_input: torch.Tensor,
    moe_reduction_active_experts_token_input: torch.Tensor,
    moe_reduction_token_input: torch.Tensor,
    layout_code: Optional[QuantizationSFLayout],
    moe_allreduce_out: Optional[torch.Tensor],
    residual_out: Optional[torch.Tensor],
    norm_out: Optional[torch.Tensor],
    quant_out: Optional[torch.Tensor],
    scale_out: Optional[torch.Tensor],
) -> int:
    if moe_reduction_active_experts_token_input.device.type != "cuda":
        raise ValueError("Cake MoE all-reduce inputs must be CUDA tensors")
    if moe_reduction_active_experts_token_input.dtype not in (
        torch.float16,
        torch.bfloat16,
    ):
        raise ValueError("Cake MoE all-reduce supports FP16 and BF16 only")
    if world_size not in (2, 4, 8):
        raise ValueError("Cake MoE all-reduce supports world_size 2, 4, or 8 only")
    if not 0 <= world_rank < world_size:
        raise ValueError("world_rank must be in [0, world_size)")
    if token_num < 1:
        raise ValueError("Cake MoE all-reduce requires at least 1 token")
    if hidden_dim != _CAKE_MOE_ALLREDUCE_HIDDEN_DIM:
        raise ValueError(
            f"Cake MoE all-reduce requires hidden_dim={_CAKE_MOE_ALLREDUCE_HIDDEN_DIM}"
        )

    device = moe_reduction_active_experts_token_input.device
    dtype = moe_reduction_active_experts_token_input.dtype
    device_index = device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    _check_cake_moe_allreduce_arch(device_index)
    _check_cake_moe_allreduce_tensor(
        workspace_ptrs,
        "workspace_ptrs",
        device=device,
        dtype=torch.int64,
    )
    minimum_workspace_ptrs = 3 * world_size + 1
    if workspace_ptrs.numel() < minimum_workspace_ptrs:
        raise ValueError(
            f"workspace_ptrs must contain at least {minimum_workspace_ptrs} pointers"
        )
    if moe_reduction_device_num_experts <= 0:
        raise ValueError("moe_reduction_device_num_experts must be positive")
    if residual_out is None or norm_out is None:
        raise ValueError("Cake MoE all-reduce requires residual_out and norm_out")
    if quant_out is not None or scale_out is not None or layout_code is not None:
        raise ValueError("Cake MoE all-reduce does not support quantization")

    token_elements = token_num * hidden_dim
    expert_elements = moe_reduction_device_num_experts * token_elements
    _check_cake_moe_allreduce_tensor(
        moe_reduction_scale_input,
        "moe_reduction_scale_input",
        device=device,
        dtype=torch.float32,
        numel=moe_reduction_device_num_experts * token_num,
    )
    for tensor, name, numel in (
        (
            moe_reduction_active_experts_token_input,
            "moe_reduction_active_experts_token_input",
            expert_elements,
        ),
        (moe_reduction_token_input, "moe_reduction_token_input", token_elements),
        (residual_in, "residual_in", token_elements),
        (rms_gamma, "rms_gamma", hidden_dim),
        (residual_out, "residual_out", token_elements),
        (norm_out, "norm_out", token_elements),
    ):
        _check_cake_moe_allreduce_tensor(
            tensor, name, device=device, dtype=dtype, numel=numel
        )
    if moe_allreduce_out is not None:
        _check_cake_moe_allreduce_tensor(
            moe_allreduce_out,
            "moe_allreduce_out",
            device=device,
            dtype=dtype,
            numel=token_elements,
        )
    return device_index


def trtllm_moe_allreduce_fusion(
    world_size: int,
    world_rank: int,
    token_num: int,
    hidden_dim: int,
    workspace_ptrs: torch.Tensor,
    launch_with_pdl: bool,
    residual_in: torch.Tensor,
    rms_gamma: torch.Tensor,
    rms_eps: float,
    scale_factor: float,
    moe_reduction_device_num_experts: int,
    moe_reduction_scale_input: torch.Tensor,
    moe_reduction_active_experts_token_input: torch.Tensor,
    moe_reduction_token_input: torch.Tensor,
    layout_code: Optional[QuantizationSFLayout],
    moe_allreduce_out: Optional[torch.Tensor],
    residual_out: Optional[torch.Tensor],
    norm_out: Optional[torch.Tensor],
    quant_out: Optional[torch.Tensor],
    scale_out: Optional[torch.Tensor],
    weight_bias: Optional[float] = None,
    *,
    backend: _CakeMoeAllReduceBackend = "trtllm",
) -> None:
    """
    Parameters:
    - world_size: the size of the process group.
    - world_rank: the rank of the current process.
    - token_num: the number of tokens in the sequence.
    - hidden_dim: the dimension of the hidden states.
    - workspace_ptrs: the workspace pointers.
    - launch_with_pdl: whether to launch with pdl.
    - residual_in: the residual input tensor. [token_num, hidden_dim]
    - rms_gamma: the rms gamma tensor. [hidden_dim]
    - rms_eps: the rms epsilon value.
    - scale_factor: the scale factor.
    - moe_reduction_device_num_experts: the number of experts.
    - moe_reduction_scale_input: the scale input tensor. [token_num, hidden_dim]
    - moe_reduction_active_experts_token_input: the active experts token input tensor. [token_num, hidden_dim]
    - moe_reduction_token_input: the token input tensor. [token_num, hidden_dim]
    - layout_code: the layout code.
    - moe_allreduce_out: the moe allreduce output tensor. [token_num, hidden_dim]
    - residual_out: the residual output tensor. [token_num, hidden_dim]
    - norm_out: the norm output tensor. [token_num, hidden_dim]
    - quant_out: the quant output tensor. [token_num // 4, hidden_dim], fp16/bf16 -> fp4
    - scale_out: the scale output tensor. Initialization reference: tests/comm/test_trtllm_moe_allreduce_fusion.py
    - weight_bias: bias added to rms_gamma before scaling.
                   None or 0.0 -> standard RMSNorm (out = gamma * x * rsqrt(...)).
                   1.0          -> Gemma / Qwen3.5 RMSNorm (out = (1 + gamma) * x * rsqrt(...)).
    - backend: ``"trtllm"`` (default) or the constrained ``"cake"`` SM100/SM103
      backend. The optional backend supports contiguous FP16/BF16 tensors, world
      sizes 2, 4 and 8, hidden_dim=7168, token payloads within the existing
      Lamport ``MAX_COMM_SIZE`` byte limit, and residual plus norm outputs. It
      does not support quantization. ``weight_bias`` remains a runtime value;
      ``None`` is passed to the kernel as 0.0. ``"cake"`` runs the verified
      source export of the Cake all-reduce union
      (``flashinfer.jit.cake_trtllm_moe_allreduce_union``); the route binds the
      workspace pointer table the way
      ``trtllm_create_ipc_workspace_for_all_reduce_fusion`` registers it and
      needs no device readback. ``moe_allreduce_out=None`` is served by the same
      kernels writing into a scratch tensor the union loader owns.
    """

    _check_cake_moe_allreduce_backend(backend)

    required_lamport_comm_size = moe_reduction_token_input.numel() * 2 * world_size

    # Note: only one-shot is supported for moe allreduce fusion.
    if required_lamport_comm_size > MAX_COMM_SIZE:
        raise ValueError(
            f"required_lamport_comm_size {required_lamport_comm_size} is greater than MAX_COMM_SIZE {MAX_COMM_SIZE}. Cannot use oneshot in this case."
        )

    if backend == "cake":
        _validate_cake_moe_allreduce(
            world_size=world_size,
            world_rank=world_rank,
            token_num=token_num,
            hidden_dim=hidden_dim,
            workspace_ptrs=workspace_ptrs,
            residual_in=residual_in,
            rms_gamma=rms_gamma,
            moe_reduction_device_num_experts=moe_reduction_device_num_experts,
            moe_reduction_scale_input=moe_reduction_scale_input,
            moe_reduction_active_experts_token_input=moe_reduction_active_experts_token_input,
            moe_reduction_token_input=moe_reduction_token_input,
            layout_code=layout_code,
            moe_allreduce_out=moe_allreduce_out,
            residual_out=residual_out,
            norm_out=norm_out,
            quant_out=quant_out,
            scale_out=scale_out,
        )
        from ..jit.cake_trtllm_moe_allreduce_union import run_cake_moe_allreduce_union

        run_cake_moe_allreduce_union(
            backend="cake",
            world_size=world_size,
            world_rank=world_rank,
            token_num=token_num,
            hidden_dim=hidden_dim,
            workspace_ptrs=workspace_ptrs,
            launch_with_pdl=launch_with_pdl,
            residual_in=residual_in,
            rms_gamma=rms_gamma,
            rms_eps=rms_eps,
            scale_factor=scale_factor,
            moe_reduction_device_num_experts=moe_reduction_device_num_experts,
            moe_reduction_scale_input=moe_reduction_scale_input,
            moe_reduction_active_experts_token_input=moe_reduction_active_experts_token_input,
            moe_reduction_token_input=moe_reduction_token_input,
            moe_allreduce_out=moe_allreduce_out,
            residual_out=residual_out,
            norm_out=norm_out,
            weight_bias=weight_bias,
        )
        return

    get_trtllm_comm_module().trtllm_moe_allreduce_fusion(
        world_size=world_size,
        world_rank=world_rank,
        token_num=token_num,
        hidden_dim=hidden_dim,
        workspace_ptrs=workspace_ptrs,
        launch_with_pdl=launch_with_pdl,
        residual_in=residual_in,
        rms_gamma=rms_gamma,
        rms_eps=rms_eps,
        scale_factor=scale_factor,
        moe_reduction_device_num_experts=moe_reduction_device_num_experts,
        moe_reduction_scale_input=moe_reduction_scale_input,
        moe_reduction_active_experts_token_input=moe_reduction_active_experts_token_input,
        moe_reduction_token_input=moe_reduction_token_input,
        layout_code=layout_code,
        moe_allreduce_out=moe_allreduce_out,
        residual_out=residual_out,
        norm_out=norm_out,
        quant_out=quant_out,
        scale_out=scale_out,
        weight_bias=weight_bias,
    )


def trtllm_moe_finalize_allreduce_fusion(
    allreduce_in: torch.Tensor,
    residual_in: torch.Tensor,
    norm_weight: torch.Tensor,
    expanded_idx_to_permuted_idx: torch.Tensor,
    norm_out: Optional[torch.Tensor],
    residual_out: Optional[torch.Tensor],
    quant_out: Optional[torch.Tensor],
    scale_out: Optional[torch.Tensor],
    workspace_ptrs: torch.Tensor,
    launch_with_pdl: bool,
    world_rank: int,
    world_size: int,
    eps: float,
    shared_expert_output: Optional[torch.Tensor],
    expert_scale_factor: Optional[torch.Tensor],
    routed_scaling_factor: Optional[float],
    weight_bias: Optional[float] = None,
    *,
    backend: Literal["trtllm", "cake"] = "trtllm",
) -> None:
    """
    Parameters:
    - allreduce_in: the permuted/padded MoE expert output tensor.
      Shape [num_permuted_rows, hidden_dim]. Rows are referenced by
      expanded_idx_to_permuted_idx; num_permuted_rows may be larger than
      token_num * top_k due to expert padding.
    - residual_in: the residual input tensor. [token_num, hidden_dim]
    - norm_weight: the norm weight tensor. [hidden_dim]
    - expanded_idx_to_permuted_idx: the expanded index to permuted index tensor. [token_num, top_k]
    - norm_out: the norm output tensor. [token_num, hidden_dim]
    - residual_out: the residual output tensor. [token_num, hidden_dim]
    - quant_out: the packed FP4 output buffer, token_num * hidden_dim // 2 bytes
      (any element type; the Cake backend checks the byte size).
    - scale_out: the E4M3 scale output buffer in SWIZZLED_128x4 layout,
      round_up(token_num, 128) * round_up(hidden_dim // 16, 4) bytes.
    - workspace_ptrs: the workspace pointers.
    - launch_with_pdl: whether to launch with pdl.
    - world_rank: the rank of the current process.
    - world_size: the size of the process group.
    - eps: the epsilon value.
    - shared_expert_output: the shared expert output tensor. [token_num, hidden_dim]
    - expert_scale_factor: the expert scale factor tensor. [token_num, top_k]
    - routed_scaling_factor: the routed scaling factor.
    - weight_bias: bias added to rms_gamma before scaling.
                   None or 0.0 -> standard RMSNorm (out = gamma * x * rsqrt(...)).
                   1.0          -> Gemma / Qwen3.5 RMSNorm (out = (1 + gamma) * x * rsqrt(...)).
    - backend: implementation to launch. ``"trtllm"`` preserves the existing
      backend. ``"cake"`` selects the source-built SM100/SM103 kernels for
      hidden size 7168 and tensor-parallel sizes 2, 4, or 8.
    """

    if backend not in ("trtllm", "cake"):
        raise ValueError(f"backend must be 'trtllm' or 'cake', got {backend!r}")

    # The Lamport allreduce payload is the finalized token output [token_num, hidden_dim],
    # not the padded/permuted expert buffer allreduce_in.
    required_lamport_comm_size = (
        residual_in.numel() * residual_in.element_size() * world_size
    )

    # The Lamport buffer must hold the one-shot layout (world_size copies of the token
    # output). The trtllm backend is one-shot only; the cake backend's two-shot programs
    # (world sizes 4 and 8) use a smaller part of the same buffer.
    if required_lamport_comm_size > MAX_COMM_SIZE:
        raise ValueError(
            f"required_lamport_comm_size {required_lamport_comm_size} is greater than MAX_COMM_SIZE {MAX_COMM_SIZE}. Cannot use oneshot in this case."
        )

    if backend == "cake":
        from ..jit.cake_moe_finalize_comm import run_cake_moe_finalize

        run_cake_moe_finalize(
            allreduce_in=allreduce_in,
            residual_in=residual_in,
            norm_weight=norm_weight,
            expanded_idx_to_permuted_idx=expanded_idx_to_permuted_idx,
            norm_out=norm_out,
            residual_out=residual_out,
            quant_out=quant_out,
            scale_out=scale_out,
            workspace_ptrs=workspace_ptrs,
            launch_with_pdl=launch_with_pdl,
            world_rank=world_rank,
            world_size=world_size,
            eps=eps,
            shared_expert_output=shared_expert_output,
            expert_scale_factor=expert_scale_factor,
            routed_scaling_factor=routed_scaling_factor,
            weight_bias=weight_bias,
        )
        return

    get_trtllm_comm_module().trtllm_moe_finalize_allreduce_fusion(
        allreduce_in=allreduce_in,
        residual_in=residual_in,
        norm_weight=norm_weight,
        expanded_idx_to_permuted_idx=expanded_idx_to_permuted_idx,
        norm_out=norm_out,
        residual_out=residual_out,
        quant_out=quant_out,
        scale_out=scale_out,
        workspace=workspace_ptrs,
        launch_with_pdl=launch_with_pdl,
        world_rank=world_rank,
        world_size=world_size,
        eps=eps,
        shared_expert_output=shared_expert_output,
        expert_scale_factor=expert_scale_factor,
        routed_scaling_factor=routed_scaling_factor,
        weight_bias=weight_bias,
    )
