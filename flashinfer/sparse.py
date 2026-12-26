"""
Copyright (c) 2024 by FlashInfer team.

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
import math
import os
from typing import Any, Optional, Tuple, Union

import torch

from .api_logging import (
    experimental_auto_backends_allowed,
    flashinfer_api,
    require_experimental_auto_backends,
    warn_experimental_backend_once,
)
from .trace.templates.attention import (
    block_sparse_attention_run_trace,
    variable_block_sparse_attention_run_trace,
)
from .trace.templates.qsa import qsa_sparse_paged_attention_trace
from .decode import get_batch_decode_module
from .prefill import _compute_page_mask_indptr, get_batch_prefill_module
from .jit.qsa_sparse_paged import gen_qsa_sparse_paged_module
from .quantization import segment_packbits
from .utils import (
    MaskMode,
    PosEncodingMode,
    TensorLayout,
    _check_pos_encoding_mode,
    check_shape_dtype_device,
    _get_cache_alibi_slopes_buf,
    canonicalize_torch_dtype,
    determine_attention_backend,
    device_support_pdl,
    get_compute_capability,
    is_float8,
)


def _bsr_to_vsa_index(
    indptr: torch.Tensor,
    indices: torch.Tensor,
    MB: int,
    NB: int,
    num_heads: int,
    device: torch.device,
    non_blocking: bool = True,
    qhead_per_kvhead: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Convert head-independent BSR (indptr/indices) to VSA q2k_index / q2k_num tensors.

    Returns
    -------
    q2k_index : torch.Tensor  shape ``[1, num_heads, MB * qhead_per_kvhead, NB]``, dtype int32
        For each q_block, the list of attended KV-block indices, padded with -1.
        The same pattern is broadcast across all heads and tiled qhead_per_kvhead times
        in the m_block dimension for GQA pack_gqa mode.
    q2k_num : torch.Tensor  shape ``[1, num_heads, MB * qhead_per_kvhead]``, dtype int32
        Number of attended KV-blocks per Q-block.
    """
    indptr_cpu = indptr.cpu()
    indices_cpu = indices.cpu().to(torch.int32)

    if indices_cpu.numel() and (
        int(indices_cpu.min()) < 0 or int(indices_cpu.max()) >= NB
    ):
        raise ValueError(
            f"BSR indices out of range [0, {NB}): "
            f"got min={int(indices_cpu.min())}, max={int(indices_cpu.max())}"
        )

    q2k_index_flat = torch.full((MB, NB), -1, dtype=torch.int32)
    q2k_num_flat = (indptr_cpu[1:] - indptr_cpu[:-1]).to(torch.int32)

    for i in range(MB):
        s = int(indptr_cpu[i].item())
        e = int(indptr_cpu[i + 1].item())
        if e > s:
            q2k_index_flat[i, : e - s] = indices_cpu[s:e]

    # With pack_gqa, packed m_block b maps to original Q block b // qhead_per_kvhead.
    # repeat_interleave gives [blk0]*R, [blk1]*R, ... so that packed m_block b uses
    # the same KV list as original Q block b // qhead_per_kvhead.
    if qhead_per_kvhead > 1:
        q2k_index_flat = q2k_index_flat.repeat_interleave(
            qhead_per_kvhead, dim=0
        )  # [MB * qhead_per_kvhead, NB]
        q2k_num_flat = q2k_num_flat.repeat_interleave(
            qhead_per_kvhead
        )  # [MB * qhead_per_kvhead]

    # Broadcast the same pattern to every KV head: [1, H, MB_packed, NB]
    q2k_index = (
        q2k_index_flat.unsqueeze(0)
        .unsqueeze(0)
        .expand(1, num_heads, -1, -1)
        .contiguous()
    )
    q2k_num = (
        q2k_num_flat.unsqueeze(0).unsqueeze(0).expand(1, num_heads, -1).contiguous()
    )

    return (
        q2k_index.to(device, non_blocking=non_blocking),
        q2k_num.to(device, non_blocking=non_blocking),
    )


def _block_mask_to_vsa_index(
    block_mask: torch.Tensor,
    device: torch.device,
    non_blocking: bool = True,
    qhead_per_kvhead: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Convert a per-head boolean block mask to VSA q2k_index / q2k_num tensors.

    Parameters
    ----------
    block_mask : torch.Tensor  shape ``[H, MB, NB]``, dtype bool
        Per-KV-head block-level attention mask.
    qhead_per_kvhead : int
        Number of QO heads per KV head (for GQA pack_gqa mode).  The MB-block
        pattern is tiled qhead_per_kvhead times in the m_block dimension.

    Returns
    -------
    q2k_index : torch.Tensor  shape ``[1, H, MB * qhead_per_kvhead, max_nnz]``, dtype int32
        Per-head attended KV-block indices, padded with -1.
    q2k_num : torch.Tensor  shape ``[1, H, MB * qhead_per_kvhead]``, dtype int32
        Number of attended KV-blocks per (head, Q-block).
    """
    H, MB, NB = block_mask.shape
    block_mask_cpu = block_mask.cpu()

    q2k_num = block_mask_cpu.sum(dim=-1).to(torch.int32)  # [H, MB]
    max_nnz = int(q2k_num.max().item())
    if max_nnz == 0:
        max_nnz = 1  # avoid zero-size tensor

    # argsort with stable=True puts True (1) entries first along the NB dim
    sorted_idx = torch.argsort(~block_mask_cpu, dim=-1, stable=True)[:, :, :max_nnz]

    # mask out positions beyond each row's actual count
    valid = torch.arange(max_nnz).unsqueeze(0).unsqueeze(0) < q2k_num.unsqueeze(-1)
    q2k_index = torch.where(valid, sorted_idx, torch.full_like(sorted_idx, -1)).to(
        torch.int32
    )
    # q2k_index: [H, MB, max_nnz],  q2k_num: [H, MB]

    # Tile m_block dimension for pack_gqa: packed m_block b → original Q block b // qhead_per_kvhead.
    if qhead_per_kvhead > 1:
        q2k_index = q2k_index.repeat_interleave(
            qhead_per_kvhead, dim=1
        )  # [H, MB * qhead_per_kvhead, max_nnz]
        q2k_num = q2k_num.repeat_interleave(
            qhead_per_kvhead, dim=1
        )  # [H, MB * qhead_per_kvhead]

    return (
        q2k_index.unsqueeze(0).to(device, non_blocking=non_blocking),
        q2k_num.unsqueeze(0).to(device, non_blocking=non_blocking),
    )


def convert_bsr_mask_layout(mask: torch.Tensor, indptr: torch.Tensor) -> torch.Tensor:
    r"""Convert mask from BSR data layout to flashinfer's flattened mask layout.

    Parameters
    ----------
    mask : torch.Tensor
        A boolean mask tensor with shape ``(nnz, R, C)``.
    indptr : torch.Tensor
        The indptr tensor in BSR format.

    Returns
    -------
    flattened_mask : torch.Tensor
        A flattenedd mask tensor with shape ``(nnz * R * C,)``.
    """
    nnz, R, C = mask.shape
    MB = len(indptr) - 1
    mask_flashinfer = torch.empty((nnz * R * C,), dtype=mask.dtype, device=mask.device)
    for i in range(MB):
        mask_flashinfer[indptr[i] * R * C : indptr[i + 1] * R * C] = (
            mask[indptr[i] : indptr[i + 1]].transpose(0, 1).reshape(-1)
        )
    return mask_flashinfer


# Backward-compatible aliases: old marketing names → canonical arch-tagged names.
_BACKEND_ALIASES: dict = {
    "vsa_blackwell": "vsa_sm100_blk128",
    "vsa_blackwell_blk64": "vsa_sm100_blk64",
}


def _vsa_common_checks(
    backend: str,
    R: int,
    C: int,
    M: int,
    N: int,
    num_qo_heads: int,
    num_kv_heads: int,
    mask,
    packed_mask,
    causal: bool,
    pos_encoding_mode: str,
    logits_soft_cap,
) -> None:
    """Validate the arguments that are identical across all VSA backends."""
    if num_qo_heads % num_kv_heads != 0:
        raise ValueError(
            f"num_qo_heads ({num_qo_heads}) must be a multiple of num_kv_heads ({num_kv_heads})"
        )
    if M % R != 0:
        raise ValueError(f"M={M} must be divisible by block size R={R}")
    if N % C != 0 and backend != "vsa_sm100_blk64":
        raise ValueError(f"N={N} must be divisible by block size C={C}")
    if mask is not None or packed_mask is not None:
        raise ValueError(
            f"{backend} backend does not support per-element block masks "
            "(mask / packed_mask).  Only block-level sparsity via indptr/indices "
            "or block_mask is supported."
        )
    if causal:
        raise ValueError(f"{backend} backend does not support causal masking.")
    if pos_encoding_mode != "NONE":
        raise ValueError(
            f"{backend} backend only supports pos_encoding_mode='NONE' "
            f"(got '{pos_encoding_mode}')."
        )
    if logits_soft_cap is not None and logits_soft_cap > 0:
        raise ValueError(f"{backend} backend does not support logits_soft_cap.")


def _vsa_run_core(
    fwd_fn,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    vsa_q2k_index: torch.Tensor,
    vsa_q2k_num: torch.Tensor,
    sm_scale: Optional[float],
    out: Optional[torch.Tensor],
    lse: Optional[torch.Tensor],
    return_lse: bool,
):
    """Shared NHD→BSHD dispatch, kernel call, and BSHD→NHD reshape for all VSA backends."""
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(q.size(-1))

    q_b, k_b, v_b = _vsa_reshape_qkv(q, k, v)
    o_bsa, lse_bsa = fwd_fn(
        q_b,
        k_b,
        v_b,
        q2k_block_index=vsa_q2k_index,
        block_sparse_num=1,  # ignored when q2k_block_nums is provided
        block_sizes=None,
        q2k_block_nums=vsa_q2k_num,
        softmax_scale=sm_scale,
        return_lse=True,
    )

    return _vsa_finish_output(o_bsa, lse_bsa, out, lse, return_lse)


def _vsa_reshape_qkv(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
    """NHD (no batch dim) -> BSHD with an implicit batch size of 1."""
    return (
        q.unsqueeze(0).contiguous(),
        k.unsqueeze(0).contiguous(),
        v.unsqueeze(0).contiguous(),
    )


def _vsa_finish_output(o_bsa, lse_bsa, out, lse, return_lse):
    output = o_bsa[0]  # [1, M, H, D] -> [M, H, D]
    if out is not None:
        check_shape_dtype_device(out, output.shape, output.dtype, output.device, "out")
        out.copy_(output)
        output = out

    if return_lse:
        lse_out = lse_bsa[0].permute(1, 0).contiguous()  # [1, H, M] -> [M, H]
        if lse is not None:
            check_shape_dtype_device(
                lse, lse_out.shape, lse_out.dtype, lse_out.device, "lse"
            )
            lse.copy_(lse_out)
            lse_out = lse
        return output, lse_out
    return output


def _vsa_run_core_blk64(
    fwd_fn,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    vsa_q2k_index: torch.Tensor,
    vsa_q2k_num: torch.Tensor,
    sm_scale: Optional[float],
    out: Optional[torch.Tensor],
    lse: Optional[torch.Tensor],
    return_lse: bool,
    kv_splits: Optional[Union[int, str]],
    use_clc: Optional[bool],
    q_scale: Optional[torch.Tensor],
    k_scale: Optional[torch.Tensor],
    v_scale: Optional[torch.Tensor],
    sage_fp8_block_sparse_num: Optional[int],
):
    """blk64-specific variant of :func:`_vsa_run_core` with kv_splits/use_clc/Sage-FP8 passthrough.

    Kept separate from ``_vsa_run_core`` (used by the blk128/sm120_blk64
    backends) rather than adding blk64-only kwargs there, so those backends'
    call sites do not carry always-None dead parameters.
    """
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(q.size(-1))

    q_b, k_b, v_b = _vsa_reshape_qkv(q, k, v)

    is_sage_fp8 = q_scale is not None
    if is_sage_fp8 and sage_fp8_block_sparse_num is not None:
        # plan() caches the uniform-count fast path without a run-time readback.
        block_nums_arg = None
        block_sparse_num_arg = sage_fp8_block_sparse_num
    else:
        block_nums_arg = vsa_q2k_num
        block_sparse_num_arg = 1  # ignored when q2k_block_nums is provided

    o_bsa, lse_bsa = fwd_fn(
        q_b,
        k_b,
        v_b,
        q2k_block_index=vsa_q2k_index,
        block_sparse_num=block_sparse_num_arg,
        block_sizes=None,
        q2k_block_nums=block_nums_arg,
        softmax_scale=sm_scale,
        return_lse=True,
        kv_splits=1 if kv_splits is None else kv_splits,
        use_clc=use_clc,
        q_scale=q_scale,
        k_scale=k_scale,
        v_scale=v_scale,
    )

    return _vsa_finish_output(o_bsa, lse_bsa, out, lse, return_lse)


class BlockSparseAttentionWrapper:
    r"""Wrapper class for attention computation with a block-sparse matrix as attention mask.
    The definition of block sparse matrix can be found at
    `bsr_matrix <https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.bsr_matrix.html>`_
    in SciPy.

    This API supports any block size ``(R, C)``.

    Example
    -------
    >>> import torch
    >>> import flashinfer
    >>> num_qo_heads = 32
    >>> num_kv_heads = 8
    >>> head_dim = 128
    >>> # allocate 128MB workspace buffer
    >>> workspace_buffer = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda:0")
    >>> bsr_wrapper = flashinfer.BlockSparseAttentionWrapper(workspace_buffer)
    >>> # sparse mask: [[0, 0, 1], [1, 0, 1], [0, 1, 1]]
    >>> M = 3
    >>> N = 3
    >>> indptr = torch.tensor([0, 1, 3, 5], dtype=torch.int32, device="cuda:0")
    >>> indices = torch.tensor([2, 0, 2, 1, 2], dtype=torch.int32, device="cuda:0")
    >>> bsr_wrapper.plan(
    ...     indptr,
    ...     indices,
    ...     M,
    ...     N,
    ...     1, # R(block_rows)=1
    ...     1, # C(block_columns)=1
    ...     num_qo_heads,
    ...     num_kv_heads,
    ...     head_dim,
    ... )
    >>> q = torch.randn((M, num_qo_heads, head_dim), dtype=torch.float16, device="cuda:0")
    >>> k = torch.randn((N, num_kv_heads, head_dim), dtype=torch.float16, device="cuda:0")
    >>> v = torch.randn((N, num_kv_heads, head_dim), dtype=torch.float16, device="cuda:0")
    >>> o = bsr_wrapper.run(q, k, v)
    >>> # use dense implementation with attention mask for comparison
    >>> mask = torch.tensor([[0, 0, 1], [1, 0, 1], [0, 1, 1]], dtype=torch.bool, device="cuda:0")
    >>> o_ref = flashinfer.single_prefill_with_kv_cache(q, k, v, custom_mask=mask)
    >>> torch.allclose(o, o_ref)
    True
    """

    @flashinfer_api
    def __init__(
        self,
        float_workspace_buffer: torch.Tensor,
        backend: str = "auto",
    ) -> None:
        r"""Construct a :class:`BlockSparseAttentionWrapper`.

        Parameters
        ----------
        float_workspace_buffer : torch.Tensor
            The user-reserved float workspace buffer used to store intermediate attention results
            in the split-k algorithm. The recommended size is 128MB, the device of the workspace
            buffer should be the same as the device of the input tensors.
        backend : str
            The implementation backend can be ``auto``/``fa2``/``fa3`` or ``cake``. Defaults to ``auto``.
            If set to ``auto``, the function will automatically choose the backend based on the
            device architecture and kernel availability.
        """
        self._float_workspace_buffer = float_workspace_buffer
        self.device = float_workspace_buffer.device
        self._workspace_size = (
            float_workspace_buffer.numel() * float_workspace_buffer.element_size()
        )
        self._backend = _BACKEND_ALIASES.get(backend, backend)
        if self._backend == "cake":
            # Cake consumes the caller's direct VSA metadata and never invokes
            # the generic sparse planner. Avoid allocating its per-wrapper 8 MiB
            # device/host workspaces: video diffusion creates one wrapper per
            # transformer layer.
            self._int_workspace_buffer = torch.empty(
                (0,), dtype=torch.uint8, device=self.device
            )
            self._kv_lens_buffer = torch.empty(
                (0,), dtype=torch.int32, device=self.device
            )
            self._pin_memory_int_workspace_buffers = [
                torch.empty((0,), dtype=torch.uint8, device="cpu")
            ]
            self._pin_memory_copy_events: list[torch.cuda.Event] = []
            self._pin_buffer_idx = 0
            self._pin_memory_int_workspace_buffer = (
                self._pin_memory_int_workspace_buffers[0]
            )
        else:
            self._int_workspace_buffer = torch.empty(
                (8 * 1024 * 1024,), dtype=torch.uint8, device=self.device
            )
            self._kv_lens_buffer = torch.empty(
                (32768,), dtype=torch.int32, device=self.device
            )
            # Double-buffer pinned host memory to avoid CPU-GPU write-after-read races (#6533, #10351)
            self._pin_memory_int_workspace_buffers = [
                torch.empty(
                    self._int_workspace_buffer.shape,
                    dtype=torch.uint8,
                    pin_memory=True,
                    device="cpu",
                )
                for _ in range(2)
            ]
            with torch.cuda.device(self.device):
                self._pin_memory_copy_events = [
                    torch.cuda.Event(enable_timing=False) for _ in range(2)
                ]
            self._pin_buffer_idx = 0
            self._pin_memory_int_workspace_buffer = (
                self._pin_memory_int_workspace_buffers[0]
            )
        self._use_cuda_graph = False
        self._kv_layout = "NHD"
        self._qo_indptr: Optional[torch.Tensor] = None
        self._paged_kv_indptr_buf: Optional[torch.Tensor] = None
        self._paged_kv_indices_buf: Optional[torch.Tensor] = None
        self._paged_kv_last_page_len: Optional[torch.Tensor] = None
        self._packed_mask_buf: Optional[torch.Tensor] = None
        self._mask_indptr_buf: Optional[torch.Tensor] = None
        self.R: Optional[int] = None
        self.C: Optional[int] = None
        self.M: Optional[int] = None
        self.N: Optional[int] = None
        self._cake_vsa_plan: Optional[dict] = None

    def __del__(self) -> None:
        try:
            if hasattr(self, "_pin_memory_copy_events") and torch.cuda.is_initialized():
                for ev in self._pin_memory_copy_events:
                    if not ev.query():
                        ev.synchronize()
        except Exception:
            pass

    def reset_workspace_buffer(
        self,
        float_workspace_buffer: torch.Tensor,
        int_workspace_buffer: torch.Tensor,
    ) -> None:
        r"""Reset the workspace buffer.

        Parameters
        ----------
        float_workspace_buffer : torch.Tensor
            The new float workspace buffer, the device of the new float workspace buffer should
            be the same as the device of the input tensors.

        int_workspace_buffer : torch.Tensor
            The new int workspace buffer, the device of the new int workspace buffer should
            be the same as the device of the input tensors.
        """
        for ev in getattr(self, "_pin_memory_copy_events", ()):
            if not ev.query():
                ev.synchronize()
        self._float_workspace_buffer = float_workspace_buffer
        self.device = float_workspace_buffer.device
        self._int_workspace_buffer = int_workspace_buffer
        self._workspace_size = (
            float_workspace_buffer.numel() * float_workspace_buffer.element_size()
        )
        if self._backend == "cake":
            self._pin_memory_int_workspace_buffers = [
                torch.empty((0,), dtype=torch.uint8, device="cpu")
            ]
            self._pin_memory_copy_events = []
        else:
            self._pin_memory_int_workspace_buffers = [
                torch.empty(
                    self._int_workspace_buffer.shape,
                    dtype=self._int_workspace_buffer.dtype,
                    device="cpu",
                    pin_memory=True,
                )
                for _ in range(2)
            ]
            with torch.cuda.device(self.device):
                self._pin_memory_copy_events = [
                    torch.cuda.Event(enable_timing=False) for _ in range(2)
                ]
        self._pin_buffer_idx = 0
        self._pin_memory_int_workspace_buffer = self._pin_memory_int_workspace_buffers[
            0
        ]

    @flashinfer_api
    def plan(
        self,
        indptr: Optional[torch.Tensor],
        indices: Optional[torch.Tensor],
        M: int,
        N: int,
        R: int,
        C: int,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim: int,
        mask: Optional[torch.Tensor] = None,
        packed_mask: Optional[torch.Tensor] = None,
        causal: bool = False,
        pos_encoding_mode: str = "NONE",
        use_fp16_qk_reduction: bool = False,
        logits_soft_cap: Optional[float] = None,
        sm_scale: Optional[float] = None,
        rope_scale: Optional[float] = None,
        rope_theta: Optional[float] = None,
        q_data_type: Union[str, torch.dtype] = "float16",
        kv_data_type: Optional[Union[str, torch.dtype]] = None,
        o_data_type: Union[str, torch.dtype] = "float16",
        non_blocking: bool = True,
        block_mask: Optional[torch.Tensor] = None,
        kv_block_lens: Optional[torch.Tensor] = None,
        q2k_indices: Optional[torch.Tensor] = None,
        q2k_num: Optional[torch.Tensor] = None,
        kv_splits: Optional[Union[int, str]] = None,
        use_clc: Optional[bool] = None,
        q_scale: Optional[torch.Tensor] = None,
        k_scale: Optional[torch.Tensor] = None,
        v_scale: Optional[torch.Tensor] = None,
    ) -> None:
        r"""Create auxiliary data structures for block sparse attention.

        Parameters
        ----------
        indptr : torch.Tensor, optional
            The block index pointer of the block-sparse matrix on row dimension, shape ``(MB + 1,)``,
            where ``MB`` is the number of blocks in the row dimension.
            Required for all backends except ``cake``, ``vsa_sm100_blk128``,
            ``vsa_sm100_blk64``, and ``vsa_sm120_blk64`` when ``block_mask`` is provided.
        indices: torch.Tensor, optional
            The block indices of the block-sparse matrix on column dimension, shape ``(nnz,)``, where
            ``nnz`` is the number of non-zero blocks. The elements in the ``indices`` array should be less than ``NB``:
            the number of blocks in the column dimension.
            Required for all backends except ``cake``, ``vsa_sm100_blk128``,
            ``vsa_sm100_blk64``, and ``vsa_sm120_blk64`` when ``block_mask`` is provided.
        M : int
            The number of rows of the block-sparse matrix, ``MB = ceil_div(M, R)``.
        N : int
            The number of columns of the block-sparse matrix. For ``vsa_sm100_blk64``,
            ``NB = ceil_div(N, C)`` and a partial final KV block is supported.
            Other backends require ``N`` divisible by ``C`` and use ``NB = N // C``.
        R : int
            The number of rows in each block.
        C : int
            The number of columns in each block.
        num_qo_heads : int
            The number of heads in the query/output tensor.
        num_kv_heads : int
            The number of heads in the key/value tensor.
        head_dim : int
            The dimension of each head.
        mask : torch.Tensor, optional
            The mask tensor with shape ``(nnz, R, C,)``, where nnz is the number of non-zero blocks.
            If every block is full, then we don't need to provide the mask tensor.
        packed_mask : torch.Tensor, optional
            The 1D packed mask tensor. If provided, ``mask`` will be ignored.
            The packed mask tensor is generated by :func:`flashinfer.quantization.packbits`.
        causal : bool
            Whether to apply causal mask to the attention matrix.
            This is only effective when neither ``mask`` nor ``packed_mask`` is provided in
            :meth:`plan`.
        pos_encoding_mode : str, optional
            The position encoding applied inside attention kernels, could be
            ``NONE``/``ROPE_LLAMA`` (LLAMA style rotary embedding) /``ALIBI``.
            Default is ``NONE``.
        use_fp16_qk_reduction : bool
            Whether to use f16 for qk reduction (faster at the cost of slight precision
            loss).
        logits_soft_cap : Optional[float]
            The attention logits soft capping value (used in Gemini, Grok and Gemma-2, etc.), if not
            provided, will be set to ``0``. If greater than 0, the logits will be capped according to
            formula:
            :math:`\texttt{logits_soft_cap} \times \mathrm{tanh}(x / \texttt{logits_soft_cap})`,
            where :math:`x` is the input logits.
        sm_scale : Optional[float]
            The scale used in softmax, if not provided, will be set to
            ``1.0 / sqrt(head_dim)``.
        rope_scale : Optional[float]
            The scale used in RoPE interpolation, if not provided, will be set to
            ``1.0``.
        rope_theta : Optional[float]
            The theta used in RoPE, if not provided, will be set to ``1e4``.
        q_data_type : str, optional
            The data type of the query tensor.
        kv_data_type : Optional[Union[str, torch.dtype]]
            The data type of the key/value tensor. If None, will be set to :attr:`q_data_type`.
        o_data_type : str, optional
            The data type of the output tensor. Default is ``half``. Because it cannot
            be inferred from the input dtype during quantization, specify it explicitly.
        non_blocking : bool
            Whether to copy the input tensors to the device asynchronously, defaults to ``True``.
        block_mask : torch.Tensor, optional
            Per-head block-level attention mask, dtype bool.  Shape may be either
            ``(num_qo_heads, MB, NB)`` or ``(num_kv_heads, MB, NB)``.
            ``block_mask[h, i, j] = True`` means the Q-block ``i`` attends to KV-block ``j``
            for head ``h``.  For GQA (``num_qo_heads > num_kv_heads``), when providing
            ``(num_qo_heads, MB, NB)``, the first QO-head from each KV-head group is used
            (sparsity must be the same across QO-heads that share a KV-head).
            Supported by the ``cake``, ``vsa_sm100_blk128``, ``vsa_sm100_blk64``,
            and ``vsa_sm120_blk64`` backends.  When provided,
            ``indptr``/``indices`` are not required and will be ignored.
        kv_block_lens : torch.Tensor, optional
            Number of valid tokens in every KV block, shape ``(NB,)``. Entries
            must be in ``[1, C]``. Supported by the ``cake`` block-64 route;
            when omitted, every block is treated as having ``C`` valid tokens.
        q2k_indices : torch.Tensor, optional
            Direct per-head KV-block selections, contiguous int32 with shape
            ``(num_qo_heads, MB, topk)``. Supported by the ``cake`` block-64
            route and mutually exclusive with ``block_mask`` and BSR metadata.
        q2k_num : torch.Tensor, optional
            Number of valid entries in each direct selection row, contiguous
            int32 with shape ``(num_qo_heads, MB)``. When omitted, every direct
            row uses the full ``topk`` dimension.
        kv_splits : Optional[Union[int, str]]
            Number of KV splits for the split-KV combine path, or ``"auto"`` to pick a
            split count from the sparsity heuristics. Only supported for the
            ``vsa_sm100_blk64`` backend; must be ``None`` for all other backends.
            ``None`` (default) disables splitting, equivalent to passing ``1``
            explicitly. Pass ``"auto"`` to select the split count automatically via
            a sparsity heuristic.
        use_clc : Optional[bool]
            Override the SM100 blk64 scheduler: ``True`` forces the CLC persistent
            scheduler, ``False`` forces the static scheduler, ``None`` (default) uses
            the shape-based heuristic. Only supported for the ``vsa_sm100_blk64`` backend.
        q_scale : torch.Tensor, optional
            Sage FP8 quantization scale for ``q``, shape ``(1, num_qo_heads, seqlen_q)``,
            float32. Only supported for the ``vsa_sm100_blk64`` backend, and only when
            ``q``/``k``/``v`` are ``float8_e4m3fn``. Must be provided together with
            ``k_scale``/``v_scale``, or not at all. The Sage FP8 path additionally
            requires ``batch_size == 1`` and ``num_qo_heads in (4, 8)``. Block
            counts may vary by row, but empty rows are not supported by this
            wrapper -- see :func:`bsa_attn_sm100_blk64_fwd`.
        k_scale : torch.Tensor, optional
            Sage FP8 quantization scale for ``k``, shape
            ``(1, num_qo_heads, ceil(seqlen_k / 16))``, float32. See ``q_scale``.
        v_scale : torch.Tensor, optional
            Sage FP8 quantization scale for ``v``, shape ``(num_qo_heads, head_dim)``,
            float32. See ``q_scale``.

        Notes
        -----
        The :meth:`plan` method should be called before any :meth:`run` or
        :meth:`run_return_lse` calls, auxiliary data structures will be created
        during this call and cached for multiple kernel runs.

        The ``num_qo_heads`` must be a multiple of ``num_kv_heads``. If ``num_qo_heads``
        is not equal to ``num_kv_heads``, the function will use
        `grouped query attention <https://arxiv.org/abs/2305.13245>`_.

        .. note::
            The ``vsa_sm100_blk64`` backend does not support GQA/MQA: it has no
            KV-head mapping and requires ``num_kv_heads == num_qo_heads``.
        """
        q_data_type = canonicalize_torch_dtype(q_data_type)
        if kv_data_type is None:
            kv_data_type = q_data_type
        kv_data_type = canonicalize_torch_dtype(kv_data_type)
        self._o_dtype = canonicalize_torch_dtype(o_data_type)

        # Normalized: the planner and kernels read these as raw pointers (#5260).
        if indptr is not None:
            indptr = indptr.contiguous()
        if indices is not None:
            indices = indices.contiguous()

        if self._backend != "vsa_sm100_blk64" and (
            kv_splits is not None
            or use_clc is not None
            or q_scale is not None
            or k_scale is not None
            or v_scale is not None
        ):
            raise ValueError(
                "kv_splits/use_clc/q_scale/k_scale/v_scale are only supported "
                f"for backend='vsa_sm100_blk64', got backend={self._backend!r}"
            )

        if self._backend == "cake":
            from flashinfer.cake_vsa import plan_cake_vsa

            _vsa_common_checks(
                "cake",
                R,
                C,
                M,
                N,
                num_qo_heads,
                num_kv_heads,
                mask,
                packed_mask,
                causal,
                pos_encoding_mode,
                logits_soft_cap,
            )
            if kv_data_type != q_data_type:
                raise ValueError("cake backend requires matching Q/K/V dtypes")
            self._cake_vsa_plan = plan_cake_vsa(
                indptr,
                indices,
                block_mask,
                kv_block_lens,
                q2k_indices,
                q2k_num,
                M=M,
                N=N,
                R=R,
                C=C,
                num_qo_heads=num_qo_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                q_data_type=q_data_type,
                sm_scale=sm_scale,
                device=self.device,
            )
            self.M = M
            self.N = N
            self.R = R
            self.C = C
            self._sm_scale = sm_scale
            return

        # ---- cuTile backend (pure cuda.tile Python kernel) ------------------------
        # No C++ module to JIT: just stash the BSR plan state. run() reconstructs a
        # dense block table from (indptr/indices) and treats each block-row as one
        # variable-length prefill "batch" with page_size == C.
        if self._backend == "cutile":
            if indptr is None or indices is None:
                raise ValueError(
                    "cuTile block-sparse backend requires indptr and indices."
                )
            if N % C != 0:
                raise ValueError(
                    f"cuTile block-sparse backend requires N % C == 0 (N={N}, C={C})."
                )
            if mask is not None or packed_mask is not None:
                raise NotImplementedError(
                    "cuTile block-sparse backend does not support per-element "
                    "intra-block masks (mask/packed_mask)."
                )
            if logits_soft_cap is not None and logits_soft_cap > 0:
                raise NotImplementedError(
                    "cuTile block-sparse backend does not support logits_soft_cap."
                )
            if pos_encoding_mode != "NONE":
                raise NotImplementedError(
                    "cuTile block-sparse backend does not apply position encoding "
                    "(pos_encoding_mode must be 'NONE')."
                )
            if M % R != 0:
                # run() forces each block-row batch to exactly R query rows; a
                # non-multiple M would slice past the query buffer -> OOB.
                raise ValueError(
                    f"cuTile block-sparse backend requires M % R == 0 (M={M}, R={R})."
                )
            if C < 16:
                # Prefill autotune's minimum BLOCK_N is 16 (32 on SM90); a smaller
                # C yields an empty search space -> opaque exhaustive_search error.
                raise ValueError(
                    "cuTile block-sparse backend requires C >= 16 (the minimum "
                    f"prefill BLOCK_N); got C={C}."
                )
            if causal:
                # The BSR->paged mapping gathers arbitrary column-blocks, so the
                # kernel's packed (gathered-block) position mask does NOT equal
                # global row/column causality. (The standalone prefill kernel
                # supports causal for contiguous paged/ragged inputs; only this
                # block-sparse mapping cannot express it correctly.)
                raise NotImplementedError(
                    "cuTile block-sparse backend does not support causal masking "
                    "under the block-sparse (gathered-block) mapping."
                )
            if num_qo_heads % num_kv_heads != 0:
                # run() maps each (block-row, kv-head) onto QUERY_GROUP_SIZE =
                # num_qo_heads // num_kv_heads query heads; a non-multiple would
                # silently drop the remainder heads.
                raise ValueError(
                    "cuTile block-sparse backend requires num_qo_heads % "
                    f"num_kv_heads == 0 (num_qo_heads={num_qo_heads}, "
                    f"num_kv_heads={num_kv_heads})."
                )
            num_col_blocks = N // C
            if indices.numel() > 0:
                # Each index selects a column-block gathered as a page; an
                # out-of-range value would issue an invalid page load.
                idx_min = int(indices.min().item())
                idx_max = int(indices.max().item())
                if idx_min < 0 or idx_max >= num_col_blocks:
                    raise ValueError(
                        "cuTile block-sparse backend requires all indices in "
                        f"[0, N // C) = [0, {num_col_blocks}); got "
                        f"[{idx_min}, {idx_max}]."
                    )
            self._R = R
            self._C = C
            self._M = M
            self._N = N
            self._num_qo_heads = num_qo_heads
            self._num_kv_heads = num_kv_heads
            self._head_dim = head_dim
            self._causal = causal
            self._sm_scale = sm_scale
            indptr = indptr.to(self.device, non_blocking=non_blocking)
            indices = indices.to(self.device, non_blocking=non_blocking)
            self._sparse_indptr = indptr
            self._sparse_indices = indices

            # Materialize the dense block table and the per-batch length/offset
            # arrays now (at plan time) so run() is CUDA-graph-capturable:
            # everything here derives only from (indptr, indices, R, C), which
            # are fixed at plan time. Reconstructing it in run() -- as an earlier
            # version did -- forced a host `.item()` sync on max_pages plus ~6
            # tensor allocations on every call, breaking graph capture (mirrors
            # the plan-time block-table build in decode.py's cuTile backend).
            num_block_rows = indptr.numel() - 1
            nnz_per_row = (indptr[1:] - indptr[:-1]).to(torch.int32)
            actual_seq_lens_q = torch.full(
                (num_block_rows,), R, dtype=torch.int32, device=self.device
            )
            max_pages = int(nnz_per_row.max().item()) if num_block_rows > 0 else 0
            block_tables = torch.zeros(
                (num_block_rows, max_pages), dtype=torch.int32, device=self.device
            )
            col = torch.arange(max_pages, device=self.device)
            valid = col[None, :] < nnz_per_row[:, None]
            block_tables[valid] = indices.to(torch.int32)
            actual_seq_offset = torch.nn.functional.pad(
                actual_seq_lens_q.cumsum(0), (1, 0)
            ).to(torch.int32)

            self._sparse_num_block_rows = num_block_rows
            self._sparse_actual_seq_lens_q = actual_seq_lens_q
            self._sparse_actual_seq_lens_kv = (nnz_per_row * C).to(torch.int32)
            self._sparse_block_tables = block_tables
            self._sparse_actual_seq_offset = actual_seq_offset
            return

        # ---- VSA blk128 backend (BSA CuTe-DSL kernel, SM100/SM103) ---------------
        if self._backend == "vsa_sm100_blk128":
            cc = get_compute_capability(self.device)
            arch = cc[0] * 10 + cc[1]
            if cc not in ((10, 0), (10, 3), (10, 7)):
                raise RuntimeError(
                    f"vsa_sm100_blk128 backend requires SM100/SM103/SM107, "
                    f"current device is SM{arch}"
                )
            if cc == (10, 7):
                # The blk128 kernel compiles natively for sm_107a, which only
                # CuTe DSL >= 4.8 knows about; reject at plan time rather than
                # failing inside the kernel constructor at run time.
                from .cute_dsl.availability import is_rubin_cute_dsl_available

                if not is_rubin_cute_dsl_available():
                    raise RuntimeError(
                        "vsa_sm100_blk128 backend on SM107 requires a CuTe DSL "
                        "release with SM107 support (nvidia-cutlass-dsl >= 4.8)"
                    )
            # BSA blk128 kernel uses 128-token compute tiles; block index granularity = R = C = 128.
            if R != 128 or C != 128:
                raise ValueError(
                    f"vsa_sm100_blk128 backend requires R == C == 128 (got R={R}, C={C})"
                )
            if head_dim not in (64, 96, 128):
                raise ValueError(
                    f"vsa_sm100_blk128 backend requires head_dim in {{64, 96, 128}} (got {head_dim})"
                )
            _vsa_common_checks(
                "vsa_sm100_blk128",
                R,
                C,
                M,
                N,
                num_qo_heads,
                num_kv_heads,
                mask,
                packed_mask,
                causal,
                pos_encoding_mode,
                logits_soft_cap,
            )

            MB = M // R
            NB = N // C
            # blk128 uses pack_gqa when qhead_per_kvhead > 1: the tile scheduler
            # iterates over KV heads and qhead_per_kvhead * MB m_blocks, so the
            # block index head dimension is num_kv_heads and the m_block dimension
            # must be qhead_per_kvhead * MB.
            H_idx = num_kv_heads
            qhead_per_kvhead = num_qo_heads // num_kv_heads

            if block_mask is not None:
                # Per-head block_mask: accept both (num_qo_heads, MB, NB) and (num_kv_heads, MB, NB).
                # For GQA, reduce to num_kv_heads by taking the first QO head per KV-head group.
                # WARNING: sparsity must be identical for all QO heads within the same KV-head group.
                # Non-uniform masks across the group are silently ignored — only the first QO head's
                # mask is used. This is a kernel limitation of pack_gqa (blk128 schedules one block
                # index list per KV head); in true GQA VSA the compress stage produces per-QO-head
                # scores that may differ within a group.
                if (
                    block_mask.shape == (num_qo_heads, MB, NB)
                    and num_qo_heads != num_kv_heads
                ):
                    block_mask = block_mask[
                        ::qhead_per_kvhead
                    ]  # [num_kv_heads, MB, NB]
                if block_mask.shape != (H_idx, MB, NB):
                    raise ValueError(
                        f"block_mask must have shape (num_kv_heads={H_idx}, MB={MB}, NB={NB}) "
                        f"or (num_qo_heads={num_qo_heads}, MB={MB}, NB={NB}), "
                        f"got {tuple(block_mask.shape)}"
                    )
                self._vsa_q2k_index, self._vsa_q2k_num = _block_mask_to_vsa_index(
                    block_mask,
                    self.device,
                    non_blocking,
                    qhead_per_kvhead=qhead_per_kvhead,
                )
            else:
                # Head-independent BSR path: broadcast the same pattern across all KV heads.
                if indptr is None or indices is None:
                    raise ValueError(
                        "vsa_sm100_blk128 backend requires either block_mask or "
                        "(indptr, indices) to be provided."
                    )
                self._vsa_q2k_index, self._vsa_q2k_num = _bsr_to_vsa_index(
                    indptr,
                    indices,
                    MB,
                    NB,
                    H_idx,
                    self.device,
                    non_blocking,
                    qhead_per_kvhead=qhead_per_kvhead,
                )

            self.M = M
            self.N = N
            self.R = R
            self.C = C
            self._sm_scale = sm_scale
            return

        # ---- VSA blk64 backend (BSA CuTe-DSL kernel, SM100/SM103) -----------------
        if self._backend == "vsa_sm100_blk64":
            cc = get_compute_capability(self.device)
            arch = cc[0] * 10 + cc[1]
            if cc not in ((10, 0), (10, 3), (10, 7)):
                raise RuntimeError(
                    f"vsa_sm100_blk64 backend requires SM100/SM103/SM107, "
                    f"current device is SM{arch}"
                )
            # blk64 kernel uses 64-token compute tiles; block index granularity = R = C = 64.
            if R != 64 or C != 64:
                raise ValueError(
                    f"vsa_sm100_blk64 backend requires R == C == 64 (got R={R}, C={C})"
                )
            if head_dim != 128:
                raise ValueError(
                    f"vsa_sm100_blk64 backend requires head_dim=128 (got {head_dim})"
                )
            if kv_splits is not None and not isinstance(kv_splits, str):
                if not (1 <= int(kv_splits) <= 256):
                    raise ValueError(
                        f"vsa_sm100_blk64 kv_splits must be in [1, 256], got {kv_splits}"
                    )
            is_sage_fp8 = q_scale is not None
            if is_sage_fp8:
                if k_scale is None or v_scale is None:
                    raise ValueError(
                        "vsa_sm100_blk64 Sage FP8 requires q_scale/k_scale/v_scale "
                        "to all be provided together"
                    )
                if q_data_type != torch.float8_e4m3fn:
                    raise ValueError(
                        "vsa_sm100_blk64 backend requires q_data_type=float8_e4m3fn "
                        "when q_scale is provided"
                    )
                if num_qo_heads not in (4, 8):
                    raise ValueError(
                        "vsa_sm100_blk64 Sage FP8 requires num_qo_heads in (4, 8) "
                        f"(upstream kernel limit), got {num_qo_heads}"
                    )
            else:
                if k_scale is not None or v_scale is not None:
                    raise ValueError(
                        "vsa_sm100_blk64 Sage FP8 requires q_scale/k_scale/v_scale "
                        "to all be provided together"
                    )
                if q_data_type != torch.bfloat16:
                    raise ValueError(
                        "vsa_sm100_blk64 backend only supports bfloat16 inputs "
                        "unless q_scale/k_scale/v_scale (Sage FP8) are provided"
                    )
            # blk64 has no KV-head mapping: the launcher sizes K/V by the Q head
            # count, so num_qo_heads must equal num_kv_heads.
            _vsa_common_checks(
                "vsa_sm100_blk64",
                R,
                C,
                M,
                N,
                num_qo_heads,
                num_kv_heads,
                mask,
                packed_mask,
                causal,
                pos_encoding_mode,
                logits_soft_cap,
            )

            MB = M // R
            NB = (N + C - 1) // C
            H = num_qo_heads

            if block_mask is not None:
                if block_mask.shape != (H, MB, NB):
                    raise ValueError(
                        f"block_mask must have shape (num_qo_heads={H}, MB={MB}, NB={NB}), "
                        f"got {tuple(block_mask.shape)}"
                    )
                self._vsa_q2k_index, self._vsa_q2k_num = _block_mask_to_vsa_index(
                    block_mask, self.device, non_blocking
                )
            else:
                if indptr is None or indices is None:
                    raise ValueError(
                        "vsa_sm100_blk64 backend requires either block_mask or "
                        "(indptr, indices) to be provided."
                    )
                self._vsa_q2k_index, self._vsa_q2k_num = _bsr_to_vsa_index(
                    indptr, indices, MB, NB, H, self.device, non_blocking
                )

            if self._vsa_q2k_num.min().item() == 0:
                raise ValueError(
                    "vsa_sm100_blk64 backend does not support empty sparse rows "
                    "(Q-blocks with zero KV blocks). All Q-blocks must attend to "
                    "at least one KV block."
                )
            # Note: the underlying blk64 CuTe-DSL kernel supports
            # allow_empty_block_nums=True, but FlashInfer keeps rejecting empty
            # sparse rows here to preserve existing behavior. Lifting this
            # restriction only requires removing the check above and passing
            # allow_empty_block_nums=True through to the kernel.

            # Retain the fixed-count fast path when metadata is uniform.
            self._vsa_sage_fp8_block_sparse_num = None
            if is_sage_fp8:
                uniform_num = int(self._vsa_q2k_num[0, 0, 0].item())
                if torch.all(self._vsa_q2k_num == uniform_num):
                    self._vsa_sage_fp8_block_sparse_num = uniform_num

            self.M = M
            self.N = N
            self.R = R
            self.C = C
            self._sm_scale = sm_scale
            self._vsa_kv_splits = kv_splits
            self._vsa_use_clc = use_clc
            self._vsa_q_scale = q_scale
            self._vsa_k_scale = k_scale
            self._vsa_v_scale = v_scale
            return

        # ---- VSA SM120 blk64 backend (persistent Cake program) --------------------
        if self._backend == "vsa_sm120_blk64":
            cc = get_compute_capability(self.device)
            arch = cc[0] * 10 + cc[1]
            if arch // 10 != 12:
                raise RuntimeError(
                    f"vsa_sm120_blk64 backend requires SM120/SM121, "
                    f"current device is SM{arch}"
                )
            if R != 64 or C != 64:
                raise ValueError(
                    f"vsa_sm120_blk64 backend requires R == C == 64 (got R={R}, C={C})"
                )
            if head_dim != 128:
                raise ValueError(
                    f"vsa_sm120_blk64 backend requires head_dim=128 (got {head_dim})"
                )
            if q_data_type not in (torch.float16, torch.bfloat16):
                raise ValueError(
                    "vsa_sm120_blk64 backend only supports float16 and bfloat16 inputs"
                )
            _vsa_common_checks(
                "vsa_sm120_blk64",
                R,
                C,
                M,
                N,
                num_qo_heads,
                num_kv_heads,
                mask,
                packed_mask,
                causal,
                pos_encoding_mode,
                logits_soft_cap,
            )

            MB = M // R
            NB = N // C
            # The persistent Cake program reads each QO head's row of the
            # selection (GQA heads map to their KV head in the kernel).
            H = num_qo_heads
            from . import cake_vsa_sm120  # noqa: PLC0415

            num_sms = torch.cuda.get_device_properties(
                self.device
            ).multi_processor_count
            group_size = num_qo_heads // num_kv_heads

            if block_mask is not None:
                if block_mask.shape != (H, MB, NB):
                    raise ValueError(
                        f"block_mask must have shape (num_qo_heads={H}, MB={MB}, NB={NB}), "
                        f"got {tuple(block_mask.shape)}"
                    )
                self._vsa_sm120_plan = cake_vsa_sm120.plan_block_mask(
                    block_mask, group_size, num_sms, self.device
                )
            else:
                if indptr is None or indices is None:
                    raise ValueError(
                        "vsa_sm120_blk64 backend requires either block_mask or "
                        "(indptr, indices) to be provided."
                    )
                self._vsa_sm120_plan = cake_vsa_sm120.plan_bsr(
                    indptr, indices, MB, H, NB, group_size, num_sms, self.device
                )

            self.M = M
            self.N = N
            self.R = R
            self.C = C
            self._sm_scale = sm_scale
            return

        if block_mask is not None:
            raise ValueError(
                "block_mask is only supported for the vsa_sm100_blk128, vsa_sm100_blk64, "
                "and vsa_sm120_blk64 backends."
            )
        if indptr is None or indices is None:
            raise ValueError("indptr and indices are required for non-VSA backends.")

        if logits_soft_cap is None:
            logits_soft_cap = 0.0

        num_blocks_row = len(indptr) - 1
        qo_indptr_host = R * torch.arange(num_blocks_row + 1, dtype=torch.int32)
        qo_indptr_host[-1] = M
        qo_indptr = qo_indptr_host.to(indptr.device, non_blocking=non_blocking)
        if indices.numel() > 0 and indices.max().item() * C > N:
            raise ValueError("indices out of bound")
        last_block_len = torch.full(
            (num_blocks_row,), C, dtype=torch.int32, device=indptr.device
        )

        if mask is not None or packed_mask is not None:
            mask_indptr = _compute_page_mask_indptr(
                qo_indptr,
                indptr,  # paged_kv_indptr
                last_block_len,  # paged_kv_last_page_len
                C,  # page_size
            )
        if packed_mask is None and mask is not None:
            # first convert BSR mask to flashinfer layout
            mask = convert_bsr_mask_layout(mask, indptr)
            # create packed mask from mask
            packed_mask, mask_indptr = segment_packbits(
                mask.contiguous().view(-1), mask_indptr, bitorder="little"
            )

        self._qo_indptr = qo_indptr.to(self.device, non_blocking=non_blocking)
        self._paged_kv_indptr_buf = indptr.to(self.device, non_blocking=non_blocking)
        self._paged_kv_indices_buf = indices.to(self.device, non_blocking=non_blocking)
        self._paged_kv_last_page_len = last_block_len.to(
            self.device, non_blocking=non_blocking
        )
        if packed_mask is not None:
            self._packed_mask_buf = packed_mask.to(
                self.device, non_blocking=non_blocking
            )
            self._mask_indptr_buf = mask_indptr.to(
                self.device, non_blocking=non_blocking
            )
            mask_mode = MaskMode.CUSTOM.value
        else:
            self._packed_mask_buf = None
            self._mask_indptr_buf = None
            mask_mode = MaskMode.CAUSAL.value if causal else MaskMode.NON_CAUSAL.value
        self._mask_mode = mask_mode

        self.M = M
        self.N = N
        self.R = R
        self.C = C

        kv_indptr_host = indptr.to("cpu")

        # NOTE(Zihao): we haven't supported mask in cuda-core implementations but it should
        # be easy to add support for it if needed, leave it as a future work.
        # at this moment, when mask is provided, we use the tensor-core implementation
        if (
            R * (num_qo_heads // num_kv_heads) < 4
            and mask_mode != MaskMode.CUSTOM.value
            and q_data_type not in [torch.float8_e4m3fn, torch.float8_e5m2]
        ):
            # If the operation is not compute-bound, we use the cuda-core implementation
            self._use_tensor_cores = False
            self._cached_module = get_batch_decode_module(
                q_data_type,
                kv_data_type,
                self._o_dtype,
                indptr.dtype,
                head_dim,
                head_dim,
                PosEncodingMode[pos_encoding_mode].value,
                False,  # use_sliding_window
                logits_soft_cap > 0,  # use_logits_soft_cap
            )

            buf_idx = self._pin_buffer_idx % 2
            ev = self._pin_memory_copy_events[buf_idx]
            if not ev.query():
                ev.synchronize()
            pin_buf = self._pin_memory_int_workspace_buffers[buf_idx]
            self._pin_memory_int_workspace_buffer = pin_buf
            try:
                self._plan_info = self._cached_module.plan(
                    self._float_workspace_buffer,
                    self._int_workspace_buffer,
                    pin_buf,
                    kv_indptr_host,
                    num_blocks_row,
                    num_qo_heads,
                    num_kv_heads,
                    C,
                    False,  # is_cuda_graph_enabled
                    -1,  # window_left
                    logits_soft_cap,  # logits_soft_cap
                    head_dim,
                    head_dim,
                    torch.empty(0, dtype=q_data_type),
                    torch.empty(0, dtype=kv_data_type),
                )
            finally:
                ev.record(torch.cuda.current_stream(self.device))
                self._pin_buffer_idx += 1
        else:
            # if the operation is compute-bound, we use the tensor-core implementation
            self._use_tensor_cores = True

            if self._backend == "auto":
                self._backend = determine_attention_backend(
                    self.device,
                    PosEncodingMode[pos_encoding_mode].value,
                    use_fp16_qk_reduction,
                    mask_mode == MaskMode.CUSTOM.value,  # use_custom_mask
                    q_data_type,
                    kv_data_type,
                    head_dim_qk=head_dim,
                    head_dim_vo=head_dim,
                )

            get_module_args = (
                q_data_type,
                kv_data_type,
                self._o_dtype,
                indptr.dtype,
                head_dim,  # head_dim_qk
                head_dim,  # head_dim_vo
                PosEncodingMode[pos_encoding_mode].value,
                False,  # use_sliding_window
                logits_soft_cap > 0,  # use_logits_soft_cap
                use_fp16_qk_reduction,
            )
            self._cached_module = get_batch_prefill_module(
                self._backend, *get_module_args
            )

            kv_lens_arr_host = (kv_indptr_host[1:] - kv_indptr_host[:-1]) * self.C
            required_size = len(kv_lens_arr_host)
            if required_size > self._kv_lens_buffer.shape[0]:
                self._kv_lens_buffer = torch.empty(
                    (required_size,), dtype=torch.int32, device=self.device
                )
            self._kv_lens_buffer[:required_size].copy_(
                kv_lens_arr_host,
            )

            buf_idx = self._pin_buffer_idx % 2
            ev = self._pin_memory_copy_events[buf_idx]
            if not ev.query():
                ev.synchronize()
            pin_buf = self._pin_memory_int_workspace_buffers[buf_idx]
            self._pin_memory_int_workspace_buffer = pin_buf
            args = [
                self._float_workspace_buffer,
                self._int_workspace_buffer,
                pin_buf,
                qo_indptr_host,
                kv_indptr_host,
                kv_lens_arr_host,
                M,  # total_num_rows
                num_blocks_row,  # batch_size
                num_qo_heads,
                num_kv_heads,
                self.C,  # page_size
                False,  # is_cuda_graph_enabled,
                head_dim,
                head_dim,
                causal,
                -1,  # window_left
            ]
            if self._backend == "fa2":
                args.append(-1)  # fixed_split_size
                args.append(False)  # disable_split_kv
                args.append(0)  # num_colocated_ctas
                args.append(0)  # uniform_q_len
                args.append(False)  # fixed_uniform_q_len
            try:
                self._plan_info = self._cached_module.plan(
                    *args,
                )
            finally:
                ev.record(torch.cuda.current_stream(self.device))
                self._pin_buffer_idx += 1

        self._pos_encoding_mode = pos_encoding_mode
        self._use_fp16_qk_reduction = use_fp16_qk_reduction
        self._logits_soft_cap = logits_soft_cap
        self._sm_scale = sm_scale
        self._rope_scale = rope_scale
        self._rope_theta = rope_theta

    begin_forward = plan

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        scale_q: Optional[torch.Tensor] = None,
        scale_k: Optional[torch.Tensor] = None,
        scale_v: Optional[torch.Tensor] = None,
        pos_encoding_mode: str = "NONE",
        use_fp16_qk_reduction: bool = False,
        logits_soft_cap: Optional[float] = None,
        sm_scale: Optional[float] = None,
        rope_scale: Optional[float] = None,
        rope_theta: Optional[float] = None,
    ) -> torch.Tensor:
        r"""Warning: This method is deprecated, please use :meth:`run` instead."""
        self._pos_encoding_mode = pos_encoding_mode
        self._use_fp16_qk_reduction = use_fp16_qk_reduction
        self._logits_soft_cap = logits_soft_cap
        self._sm_scale = sm_scale
        self._rope_scale = rope_scale
        self._rope_theta = rope_theta
        return self.run(q, k, v, scale_q, scale_k, scale_v)

    @flashinfer_api(trace=block_sparse_attention_run_trace)
    def run(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        scale_q: Optional[torch.Tensor] = None,
        scale_k: Optional[torch.Tensor] = None,
        scale_v: Optional[torch.Tensor] = None,
        out: Optional[torch.Tensor] = None,
        lse: Optional[torch.Tensor] = None,
        return_lse: bool = False,
        enable_pdl: Optional[bool] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        r"""Compute block-sparse attention between Q/K/V tensors.

        Parameters
        ----------
        q : torch.Tensor
            The query tensor with shape ``(M, num_qo_heads, head_dim)``.
        k : torch.Tensor
            The key tensor with shape ``(N, num_kv_heads, head_dim)``.
        v : torch.Tensor
            The value tensor with shape ``(N, num_kv_heads, head_dim)``.
        scale_q : Optional[torch.Tensor]
            The scale tensor for query, per-head quantization with shape: ``[num_qo_heads]``.
            Used with FP8 Quantization. If not provided, will be set to ``1.0``.
        scale_k : Optional[torch.Tensor]
            The scale tensor for key, per-head quantization with shape: ``[num_kv_heads]``.
            Used with FP8 Quantization. If not provided, will be set to ``1.0``.
        scale_v : Optional[torch.Tensor]
            The scale tensor for value, per-head quantization with shape: ``[num_kv_heads]``.
            Used with FP8 Quantization. If not provided, will be set to ``1.0``.
        out : Optional[torch.Tensor]
            The output tensor, if not provided, will be allocated internally.
        lse : Optional[torch.Tensor]
            The log-sum-exp of attention logits, if not provided, will be allocated internally.
        return_lse : bool
            Whether to return the log-sum-exp of attention logits
        enable_pdl : bool
            Whether to enable Programmatic Dependent Launch (PDL). See https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html
            Only supported for >= sm90, and currently only for FA2 and CUDA core decode.

        Returns
        -------
        Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]
            If :attr:`return_lse` is ``False``, the attention output, shape: ``[M, num_qo_heads, head_dim]``.
            If :attr:`return_lse` is ``True``, a tuple of two tensors:

            * The attention output, shape: ``[M, num_qo_heads, head_dim]``.
            * The logsumexp of attention output, shape: ``[M, num_qo_heads]``.
        """
        if enable_pdl is None:
            enable_pdl = device_support_pdl(q.device)

        if self._backend == "cake":
            from flashinfer.cake_vsa import run_cake_vsa

            if scale_q is not None or scale_k is not None or scale_v is not None:
                raise ValueError("cake backend does not accept FP8 scale tensors")
            if self._cake_vsa_plan is None:
                raise RuntimeError("plan() must be called before run()")
            return run_cake_vsa(
                self._cake_vsa_plan,
                q,
                k,
                v,
                out=out,
                lse=lse,
                return_lse=return_lse,
                backend="cake",
            )

        # ---- cuTile backend (pure cuda.tile Python kernel) ------------------------
        # Map the BSR plan onto a paged prefill: each block-row (R query rows) is one
        # variable-length batch whose KV pages are the selected column-blocks (width C).
        if self._backend == "cutile":
            if return_lse:
                raise NotImplementedError(
                    "cuTile block-sparse backend does not support return_lse."
                )
            from .attention.kernels.cutile.fmha_prefill_bsr_cutile import (  # noqa: PLC0415
                prefill_attention_kv_paged_cutile,
            )

            R, C = self._R, self._C
            num_block_rows = self._sparse_num_block_rows

            # KV as page_size==C paged cache: [N, H_kv, D] -> [N // C, C, H_kv, D].
            k_cache = k.reshape(self._N // C, C, self._num_kv_heads, self._head_dim)
            v_cache = v.reshape(self._N // C, C, self._num_kv_heads, v.shape[-1])

            # Block table + per-batch length/offset arrays were materialized at
            # plan() time (they derive only from indptr/indices/R/C), so run()
            # does no host sync or allocation here and stays graph-capturable.
            actual_seq_lens_q = self._sparse_actual_seq_lens_q
            actual_seq_lens_kv = self._sparse_actual_seq_lens_kv
            block_tables = self._sparse_block_tables
            actual_seq_offset = self._sparse_actual_seq_offset

            # The kernel folds the softmax scale into k_scale (qk_scale =
            # k_scale * INV_LOG_2), so k_scale must carry the 1/sqrt(head_dim)
            # softmax scale, matching single_prefill_with_kv_cache's default.
            sm_scale = self._sm_scale
            if sm_scale is None:
                sm_scale = 1.0 / math.sqrt(self._head_dim)

            out, _ = prefill_attention_kv_paged_cutile(
                q=q,
                k_cache=k_cache,
                v_cache=v_cache,
                actual_seq_lens_q=actual_seq_lens_q,
                actual_seq_lens_kv=actual_seq_lens_kv,
                actual_seq_offset=actual_seq_offset,
                block_tables=block_tables,
                k_scale=sm_scale,
                v_scale=1.0,
                num_batch=num_block_rows,
                # Each block-row is one variable-length batch of exactly R query
                # rows, so the per-batch max query length is R (not the global M).
                # Passing R sizes the grid / LPT tile count to exactly ceil(R/
                # BLOCK_M) tiles instead of ceil(M/BLOCK_M), avoiding the ~M/R x
                # over-launch of CTAs that would otherwise early-return.
                max_seq_len=R,
                is_causal=self._causal,
                outputs=out,
            )
            return out

        # ---- VSA blk128 backend (BSA CuTe-DSL kernel, SM100/SM103) ---------------
        if self._backend == "vsa_sm100_blk128":
            from flashinfer.cute_dsl.sparse.bsa_attn_sm100_blk128 import (
                bsa_attn_sm100_blk128_fwd,
            )  # noqa: PLC0415

            return _vsa_run_core(
                bsa_attn_sm100_blk128_fwd,
                q,
                k,
                v,
                self._vsa_q2k_index,
                self._vsa_q2k_num,
                self._sm_scale,
                out,
                lse,
                return_lse,
            )

        # ---- VSA blk64 backend (BSA CuTe-DSL kernel, SM100/SM103) -----------------
        if self._backend == "vsa_sm100_blk64":
            from flashinfer.cute_dsl.sparse.bsa_attn_sm100_blk64 import (
                bsa_attn_sm100_blk64_fwd,
            )  # noqa: PLC0415

            return _vsa_run_core_blk64(
                bsa_attn_sm100_blk64_fwd,
                q,
                k,
                v,
                self._vsa_q2k_index,
                self._vsa_q2k_num,
                self._sm_scale,
                out,
                lse,
                return_lse,
                self._vsa_kv_splits,
                self._vsa_use_clc,
                self._vsa_q_scale,
                self._vsa_k_scale,
                self._vsa_v_scale,
                self._vsa_sage_fp8_block_sparse_num,
            )

        # ---- VSA SM120 blk64 backend (persistent Cake program) --------------------
        if self._backend == "vsa_sm120_blk64":
            from . import cake_vsa_sm120  # noqa: PLC0415

            return cake_vsa_sm120.run(
                self._vsa_sm120_plan,
                q,
                k,
                v,
                self._sm_scale,
                out,
                lse,
                return_lse,
            )

        pos_encoding_mode = self._pos_encoding_mode
        logits_soft_cap = self._logits_soft_cap
        sm_scale = self._sm_scale
        rope_scale = self._rope_scale
        rope_theta = self._rope_theta
        _check_pos_encoding_mode(pos_encoding_mode)
        if logits_soft_cap is None:
            logits_soft_cap = 0.0
        if sm_scale is None:
            sm_scale = 1.0 / math.sqrt(q.size(-1))
        if rope_scale is None:
            rope_scale = 1.0
        if rope_theta is None:
            rope_theta = 1e4
        k = k.reshape(-1, self.C, *k.shape[-2:])
        v = v.reshape(-1, self.C, *v.shape[-2:])

        if return_lse:
            if lse is None:
                lse = torch.empty(
                    (q.size(0), q.size(1)), dtype=torch.float32, device=q.device
                )
            else:
                check_shape_dtype_device(
                    lse, (q.size(0), q.size(1)), torch.float32, q.device, "lse"
                )

        if out is None:
            out = torch.empty_like(q, dtype=self._o_dtype)
        else:
            check_shape_dtype_device(out, q.shape, self._o_dtype, q.device, "out")

        if is_float8(q):
            assert q.dtype == k.dtype == v.dtype
            assert q.shape[-1] == k.shape[-1] == v.shape[-1]
            assert self._backend == "fa3" and self._use_tensor_cores

            if scale_q is None:
                scale_q = torch.ones(q.shape[1], dtype=torch.float32, device=q.device)
            if scale_k is None:
                scale_k = torch.ones(k.shape[1], dtype=torch.float32, device=q.device)
            if scale_v is None:
                scale_v = torch.ones(v.shape[1], dtype=torch.float32, device=q.device)

        if self._use_tensor_cores:
            self._cached_module.paged_run(
                self._float_workspace_buffer,
                self._int_workspace_buffer,
                self._plan_info,
                q,
                k,
                v,
                self._qo_indptr,
                self._paged_kv_indptr_buf,
                self._paged_kv_indices_buf,
                self._paged_kv_last_page_len,
                out,
                lse,
                self._mask_mode,
                TensorLayout[self._kv_layout].value,
                -1,  # window_left
                enable_pdl,
                # ADDITIONAL_FUNC_PARAMS
                self._packed_mask_buf,
                self._mask_indptr_buf,
                _get_cache_alibi_slopes_buf(q.shape[1], self.device),
                None,  # maybe_prefix_len_ptr
                None,  # maybe_token_pos_in_items_ptr
                None,  # maybe_max_item_len_ptr
                logits_soft_cap,
                sm_scale,
                scale_q,
                scale_k,
                scale_v,
                rope_scale,
                rope_theta,
                0,  # token_pos_in_items_len
                self._workspace_size,  # workspace_size
            )
        else:
            self._cached_module.run(
                self._float_workspace_buffer,
                self._int_workspace_buffer,
                self._plan_info,
                q,
                k,
                v,
                self._paged_kv_indptr_buf,
                self._paged_kv_indices_buf,
                self._paged_kv_last_page_len,
                out,
                lse,
                TensorLayout[self._kv_layout].value,
                -1,  # window_left
                enable_pdl,
                # ADDITIONAL_FUNC_PARAMS
                _get_cache_alibi_slopes_buf(q.shape[1], self.device),
                logits_soft_cap,
                sm_scale,
                rope_scale,
                rope_theta,
            )

        return (out, lse) if return_lse else out


class VariableBlockSparseAttentionWrapper:
    r"""Wrapper class for attention computation with a block-sparse matrix as attention mask.
    This API supports variable block sizes provided by ``block_row_sz`` and ``block_col_sz``.
    Besides, each ``kv_head_idx`` can specify its own sparse patterns without using the same mask.

    Example
    -------
    >>> import torch
    >>> import flashinfer
    >>> num_qo_heads = 1
    >>> num_kv_heads = 1
    >>> head_dim = 128
    >>> seq_len = 6 # This corresponds to the `block_row_sz` and `block_col_sz`
    >>> # allocate 128MB workspace buffer
    >>> workspace_buffer = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda:0")
    >>> wrapper = flashinfer.VariableBlockSparseAttentionWrapper(workspace_buffer)
    >>> block_mask_map = torch.tensor([[[0, 0, 1], [1, 0, 1], [0, 1, 1]]], dtype=torch.bool, device="cuda:0")
    >>> block_row_sz = torch.tensor([[1, 2, 3]], dtype=torch.int32, device="cuda:0")
    >>> block_col_sz = torch.tensor([[3, 1, 2]], dtype=torch.int32, device="cuda:0")
    >>> wrapper.plan(
    ...     block_mask_map,
    ...     block_row_sz,
    ...     block_col_sz,
    ...     num_qo_heads,
    ...     num_kv_heads,
    ...     head_dim,
    ... )
    >>> q = torch.randn((num_qo_heads, seq_len, head_dim), dtype=torch.float16, device="cuda:0")
    >>> k = torch.randn((num_kv_heads, seq_len, head_dim), dtype=torch.float16, device="cuda:0")
    >>> v = torch.randn((num_kv_heads, seq_len, head_dim), dtype=torch.float16, device="cuda:0")
    >>> o = wrapper.run(q, k, v)
    """

    @flashinfer_api
    def __init__(
        self,
        float_workspace_buffer: torch.Tensor,
        backend: str = "auto",
    ) -> None:
        r"""Construct a :class:`VariableBlockSparseAttentionWrapper`.

        Parameters
        ----------
        float_workspace_buffer : torch.Tensor
            The user-reserved float workspace buffer used to store intermediate attention results
            in the split-k algorithm. The recommended size is 128MB, the device of the workspace
            buffer should be the same as the device of the input tensors.
        backend : str
            The implementation backend, could be ``auto``/``fa2``/``fa3`` or the explicit
            ``cake`` (generated Cake kernels; Hopper SM90 only: BF16 HND or Sage FP8
            ``float8_e4m3fn`` HND with ``q_scale``/``k_scale``/``v_scale`` given to
            :meth:`plan`, head_dim 128, ``num_qo_heads = g x num_kv_heads`` with ``g`` in
            {1, 2, 4, 8} (``g > 1``: grouped-query attention on the kv-head-shaped block
            mask, ``k``/``v`` and their scales per kv head; other ratios raise
            ``ValueError``), noncausal 64-token blocks, 1..64 selected KV blocks per query
            block; small selections (at most 6 blocks per query block and a grid that
            fits one wave) route to a one-CTA-per-query-block kernel with the plan passed
            in the kernel parameter bank, everything else to the persistent kernel; the
            FP8 and GQA kernels are twins of the BF16 MHA ones on their plans).
            ``cake_cute`` is accepted as an alias of ``cake`` (the name of
            its former CuTe DSL build).  Defaults to ``auto``. Automatic selection
            never selects ``cake``.  If set to ``auto``, the function will
            automatically choose the backend based on the device architecture and
            kernel availability.
        """
        self._float_workspace_buffer = float_workspace_buffer
        self.device = float_workspace_buffer.device
        self._workspace_size = (
            float_workspace_buffer.numel() * float_workspace_buffer.element_size()
        )
        self._cake_vsa_sm90_plan: Optional[Any] = None
        if backend == "cake_cute":
            # Alias kept for callers of the removed CuTe DSL build of the same
            # kernels.
            backend = "cake"
        if backend == "cake":
            # The Cake SM90 route consumes the caller's block mask directly and
            # never invokes the generic sparse planner: skip its per-wrapper
            # 8 MiB device/host workspaces.
            self._backend = backend
            return
        self._int_workspace_buffer = torch.empty(
            (8 * 1024 * 1024,), dtype=torch.uint8, device=self.device
        )

        self._kv_lens_buffer = torch.empty(
            (32768,), dtype=torch.int32, device=self.device
        )
        # Double-buffer pinned host memory to avoid CPU-GPU write-after-read races (#6533, #10351)
        self._pin_memory_int_workspace_buffers = [
            torch.empty(
                self._int_workspace_buffer.shape,
                dtype=torch.uint8,
                pin_memory=True,
                device="cpu",
            )
            for _ in range(2)
        ]
        with torch.cuda.device(self.device):
            self._pin_memory_copy_events = [
                torch.cuda.Event(enable_timing=False) for _ in range(2)
            ]
        self._pin_buffer_idx = 0
        self._pin_memory_int_workspace_buffer = self._pin_memory_int_workspace_buffers[
            0
        ]
        self._use_cuda_graph = False
        self._kv_layout = "NHD"
        self._qo_indptr: Optional[torch.Tensor] = None
        self._paged_kv_indptr_buf: Optional[torch.Tensor] = None
        self._paged_kv_indices_buf: Optional[torch.Tensor] = None
        self._paged_kv_last_page_len: Optional[torch.Tensor] = None
        self._backend = backend

    def __del__(self) -> None:
        try:
            if hasattr(self, "_pin_memory_copy_events") and torch.cuda.is_initialized():
                for ev in self._pin_memory_copy_events:
                    if not ev.query():
                        ev.synchronize()
        except Exception:
            pass

    def reset_workspace_buffer(
        self,
        float_workspace_buffer: torch.Tensor,
        int_workspace_buffer: torch.Tensor,
    ) -> None:
        r"""Reset the workspace buffer.

        Parameters
        ----------
        float_workspace_buffer : torch.Tensor
            The new float workspace buffer, the device of the new float workspace buffer should
            be the same as the device of the input tensors.

        int_workspace_buffer : torch.Tensor
            The new int workspace buffer, the device of the new int workspace buffer should
            be the same as the device of the input tensors.
        """
        for ev in getattr(self, "_pin_memory_copy_events", ()):
            if not ev.query():
                ev.synchronize()
        self._float_workspace_buffer = float_workspace_buffer
        self.device = float_workspace_buffer.device
        self._int_workspace_buffer = int_workspace_buffer
        self._workspace_size = (
            float_workspace_buffer.numel() * float_workspace_buffer.element_size()
        )
        self._pin_memory_int_workspace_buffers = [
            torch.empty(
                self._int_workspace_buffer.shape,
                dtype=self._int_workspace_buffer.dtype,
                device="cpu",
                pin_memory=True,
            )
            for _ in range(2)
        ]
        with torch.cuda.device(self.device):
            self._pin_memory_copy_events = [
                torch.cuda.Event(enable_timing=False) for _ in range(2)
            ]
        self._pin_buffer_idx = 0
        self._pin_memory_int_workspace_buffer = self._pin_memory_int_workspace_buffers[
            0
        ]

    @flashinfer_api
    def plan(
        self,
        block_mask_map: torch.Tensor,
        block_row_sz: torch.Tensor,
        block_col_sz: torch.Tensor,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim: int,
        causal: bool = False,
        pos_encoding_mode: str = "NONE",
        use_fp16_qk_reduction: bool = False,
        logits_soft_cap: Optional[float] = None,
        sm_scale: Optional[float] = None,
        rope_scale: Optional[float] = None,
        rope_theta: Optional[float] = None,
        non_blocking: bool = True,
        q_data_type: Union[str, torch.dtype] = "float16",
        kv_data_type: Optional[Union[str, torch.dtype]] = None,
        q_scale: Optional[torch.Tensor] = None,
        k_scale: Optional[torch.Tensor] = None,
        v_scale: Optional[torch.Tensor] = None,
    ) -> None:
        r"""Create auxiliary data structures for block sparse attention.

        Parameters
        ----------
        block_mask_map : torch.Tensor
            The block mask map (boolean), shape ``(num_kv_heads, MB, NB)``, where ``MB`` is the number of blocks in the row dimension,
            ``NB`` is the number of blocks in the column dimension.
        block_row_sz : torch.Tensor
            The block row size, shape ``(num_kv_heads, MB,)``.
        block_col_sz : torch.Tensor
            The block column size, shape ``(num_kv_heads, NB,)``.
        num_qo_heads : int
            The number of heads in the query/output tensor.
        num_kv_heads : int
            The number of heads in the key/value tensor. Note that a group of ``qo_heads`` shares the same sparse pattern of ``kv_heads``.
        head_dim : int
            The dimension of each head.
        causal : bool
            Whether to apply causal mask to the attention matrix.
        pos_encoding_mode : str, optional
            The position encoding applied inside attention kernels, could be
            ``NONE``/``ROPE_LLAMA`` (LLAMA style rotary embedding) /``ALIBI``.
            Default is ``NONE``.
        use_fp16_qk_reduction : bool
            Whether to use f16 for qk reduction (faster at the cost of slight precision
            loss).
        logits_soft_cap : Optional[float]
            The attention logits soft capping value (used in Gemini, Grok and Gemma-2, etc.), if not
            provided, will be set to ``0``. If greater than 0, the logits will be capped according to
            formula:
            :math:`\texttt{logits_soft_cap} \times \mathrm{tanh}(x / \texttt{logits_soft_cap})`,
            where :math:`x` is the input logits.
        sm_scale : Optional[float]
            The scale used in softmax, if not provided, will be set to
            ``1.0 / sqrt(head_dim)``.
        rope_scale : Optional[float]
            The scale used in RoPE interpolation, if not provided, will be set to
            ``1.0``.
        rope_theta : Optional[float]
            The theta used in RoPE, if not provided, will be set to ``1e4``.
        non_blocking : bool
            Whether to copy the input tensors to the device asynchronously, defaults to ``True``.
        q_data_type : Union[str, torch.dtype]
            Dtype of the query tensor.  Used to specialize the JIT-compiled kernel.
            Defaults to ``"float16"``.  For ``backend="cake"``, ``torch.float8_e4m3fn``
            selects the Sage FP8 kernels and requires the three scales below.
        kv_data_type : Optional[Union[str, torch.dtype]]
            Dtype of the key/value tensors.  When ``None``, defaults to
            ``q_data_type``.
        q_scale : Optional[torch.Tensor]
            ``backend="cake"`` Sage FP8 only: per-token FP32 query scales, shape
            ``(1, num_qo_heads, MB * 64)``, contiguous on the wrapper's device.
        k_scale : Optional[torch.Tensor]
            ``backend="cake"`` Sage FP8 only: per-16-token FP32 key scales, shape
            ``(1, num_kv_heads, ceil(NB * 64 / 16))``.
        v_scale : Optional[torch.Tensor]
            ``backend="cake"`` Sage FP8 only: per-channel FP32 value scales, shape
            ``(num_kv_heads, head_dim)``.  The three scales are given together with
            ``q_data_type=torch.float8_e4m3fn`` or not at all; they are bound by the plan
            and read by every :meth:`run` (a caller that re-quantizes per forward writes
            the same tensors in place), and :meth:`run` takes E4M3 ``q/k/v`` and
            returns BF16.  :func:`flashinfer.cake_vsa_sm90.sage_fp8_quantize_sm90`
            produces the four from BF16 HND tensors (``k``/``v`` with ``num_kv_heads``
            heads).  ``backend="cake"`` accepts ``num_qo_heads = g x num_kv_heads`` with
            ``g`` in {1, 2, 4, 8}: the block mask and the K/V scales are shaped by the kv
            heads (above), ``q``/``q_scale`` and the output by the query heads, and query
            head ``h`` attends kv head ``h // g``; another ratio raises ``ValueError``
            and a ``num_qo_heads`` that is not a multiple of ``num_kv_heads`` is rejected
            as for every backend.


        The :meth:`plan` method should be called before any :meth:`run` or
        :meth:`run_return_lse` calls, auxiliary data structures will be created
        during this call and cached for multiple kernel runs.

        The ``num_qo_heads`` must be a multiple of ``num_kv_heads``. If ``num_qo_heads``
        is not equal to ``num_kv_heads``, the function will use
        `grouped query attention <https://arxiv.org/abs/2305.13245>`_.
        """
        q_data_type = canonicalize_torch_dtype(q_data_type)
        if kv_data_type is None:
            kv_data_type = q_data_type
        kv_data_type = canonicalize_torch_dtype(kv_data_type)
        self._o_dtype = q_data_type

        if self._backend != "cake" and (
            q_scale is not None or k_scale is not None or v_scale is not None
        ):
            raise ValueError(
                "q_scale/k_scale/v_scale are only supported for backend='cake' "
                f"(Sage FP8 on SM90), got backend={self._backend!r}"
            )

        if self._backend == "cake":
            from .cake_vsa_sm90 import create_plan

            if self._cake_vsa_sm90_plan is not None:
                self._cake_vsa_sm90_plan.check_replan()
            self._cake_vsa_sm90_plan = None
            self._cake_vsa_sm90_plan = create_plan(
                self.device,
                block_mask_map,
                block_row_sz,
                block_col_sz,
                num_qo_heads,
                num_kv_heads,
                head_dim,
                causal=causal,
                pos_encoding_mode=pos_encoding_mode,
                use_fp16_qk_reduction=use_fp16_qk_reduction,
                logits_soft_cap=logits_soft_cap,
                sm_scale=sm_scale,
                q_data_type=q_data_type,
                kv_data_type=kv_data_type,
                q_scale=q_scale,
                k_scale=k_scale,
                v_scale=v_scale,
                non_blocking=non_blocking,
            )
            self._sm_scale = self._cake_vsa_sm90_plan.sm_scale
            # The FP8 route returns BF16 whatever the planned input dtype.
            self._o_dtype = torch.bfloat16
            return

        if logits_soft_cap is None:
            logits_soft_cap = 0.0

        # num_blocks are constant across kv_heads
        num_blocks_row = block_row_sz.shape[-1]
        num_blocks_col = block_col_sz.shape[-1]

        # q layout: [seq_len, num_kv_heads, gqa_group_size, head_dim]
        # padded into: [seq_len * num_kv_heads, 1, gqa_group_size, head_dim]
        qo_indptr = torch.cat(
            [
                torch.zeros(1, dtype=torch.int32, device=block_row_sz.device),
                torch.cumsum(block_row_sz.flatten(), dim=0, dtype=torch.int32),
            ],
            dim=0,
        )
        qo_indptr_host = qo_indptr.to("cpu", non_blocking=non_blocking)
        last_block_len = torch.full(
            (num_blocks_row * num_kv_heads,),
            1,
            dtype=torch.int32,
            device=block_mask_map.device,
        )  # We use page_size == 1 for variable length support

        # HND kv layout: [num_kv_heads, num_blocks, block_size, head_dim]
        # padded into: [num_kv_heads * num_blocks, block_size, 1, head_dim]
        # for customized attention mask for each kv_head
        # NOTE(Yilong): This could be perf bottleneck. Consider Triton implementation.
        def _block_mask_map_to_expanded_indices(
            block_mask_map: torch.Tensor,  # [H, R, C] bool / {0,1}
            block_col_sz: torch.Tensor,  # [H, C]     int
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            """
            Args:
                block_mask_map:  bool/int  [num_kv_heads, num_blocks_row, num_blocks_col]
                block_col_sz:    int32/64  [num_kv_heads, num_blocks_col]
            Returns:
                kv_indptr:  [H*R + 1]  int32  —  CSR indptr
                kv_indices: [nnz]      int32  —  token indices per (head, row)
            """
            device = block_mask_map.device
            dtype_i = torch.int32

            # 1) Calculate the total length of each row (head, row)
            row_lengths = (block_mask_map * block_col_sz[:, None, :]).sum(-1)  # [H,R]
            kv_indptr = torch.cat(
                [
                    torch.zeros(1, dtype=dtype_i, device=device),
                    torch.cumsum(row_lengths.flatten(), 0),
                ],
                dim=0,
            )

            # 2) Calculate the offset of each column block within its head
            col_offset = (
                torch.cumsum(block_col_sz.to(dtype_i), 1) - block_col_sz
            )  # [H,C]
            head_len = block_col_sz.sum(1, dtype=dtype_i)
            head_offset = torch.cumsum(head_len, 0) - head_len

            # 3) Find all selected (h,r,c)
            h_idx, r_idx, c_idx = block_mask_map.nonzero(as_tuple=True)
            lengths = block_col_sz[h_idx, c_idx].to(dtype_i)  # [N]
            base = head_offset[h_idx] + col_offset[h_idx, c_idx]  # [N]

            # 4) Expand variable-length column blocks into token-level indices
            cum = torch.cumsum(lengths, 0)
            starts = torch.repeat_interleave(cum - lengths, lengths)  # [total]
            offsets_within = torch.arange(cum[-1], device=device) - starts
            kv_indices = torch.repeat_interleave(base, lengths) + offsets_within

            return kv_indptr.to(dtype=dtype_i, device=device), kv_indices.to(
                dtype=dtype_i, device=device
            )

        kv_indptr, kv_indices = _block_mask_map_to_expanded_indices(
            block_mask_map, block_col_sz
        )
        kv_indptr_host = kv_indptr.to("cpu", non_blocking=non_blocking)
        kv_indices_host = kv_indices.to("cpu", non_blocking=non_blocking)

        self._qo_indptr = qo_indptr.to(self.device, non_blocking=non_blocking)
        self._paged_kv_indptr_buf = kv_indptr.to(self.device, non_blocking=non_blocking)
        self._paged_kv_indices_buf = kv_indices.to(
            self.device, non_blocking=non_blocking
        )
        self._paged_kv_last_page_len = last_block_len.to(
            self.device, non_blocking=non_blocking
        )
        torch.cuda.synchronize()  # for non-blocking copy
        self._mask_mode = MaskMode.CAUSAL.value if causal else MaskMode.NON_CAUSAL.value

        # Sanity check
        assert num_qo_heads % num_kv_heads == 0, (
            "num_qo_heads must be a multiple of num_kv_heads"
        )
        assert num_blocks_row * num_kv_heads + 1 == kv_indptr_host.shape[0]
        assert kv_indptr_host[-1].item() == kv_indices_host.shape[0], (
            f"{kv_indptr_host[-1].item()} != {kv_indices_host.shape[0]}"
        )
        assert num_kv_heads == block_mask_map.shape[0]
        assert num_kv_heads == block_row_sz.shape[0]
        assert num_kv_heads == block_col_sz.shape[0]
        assert num_blocks_row == block_mask_map.shape[1]
        assert num_blocks_col == block_mask_map.shape[2]

        if self._backend == "auto":
            self._backend = determine_attention_backend(
                self.device,
                PosEncodingMode[pos_encoding_mode].value,
                use_fp16_qk_reduction,
                self._mask_mode == MaskMode.CUSTOM.value,  # use_custom_mask
                q_data_type,
                kv_data_type,
                head_dim_qk=head_dim,
                head_dim_vo=head_dim,
            )

        get_module_args = (
            q_data_type,
            kv_data_type,
            self._o_dtype,
            kv_indptr_host.dtype,
            head_dim,  # head_dim_qk
            head_dim,  # head_dim_vo
            PosEncodingMode[pos_encoding_mode].value,
            False,  # use_sliding_window
            logits_soft_cap > 0,  # use_logits_soft_cap
            use_fp16_qk_reduction,
        )
        self._cached_module = get_batch_prefill_module(self._backend, *get_module_args)

        kv_lens_arr_host = kv_indptr_host[1:] - kv_indptr_host[:-1]  # page_size == 1
        required_size = len(kv_lens_arr_host)
        if required_size > self._kv_lens_buffer.shape[0]:
            self._kv_lens_buffer = torch.empty(
                (required_size,), dtype=torch.int32, device=self.device
            )
        self._kv_lens_buffer[:required_size].copy_(
            kv_lens_arr_host,
        )

        buf_idx = self._pin_buffer_idx % 2
        ev = self._pin_memory_copy_events[buf_idx]
        if not ev.query():
            ev.synchronize()
        pin_buf = self._pin_memory_int_workspace_buffers[buf_idx]
        self._pin_memory_int_workspace_buffer = pin_buf
        args = [
            self._float_workspace_buffer,
            self._int_workspace_buffer,
            pin_buf,
            qo_indptr_host,
            kv_indptr_host,
            kv_lens_arr_host,
            qo_indptr_host[-1].item(),  # total_num_rows
            num_blocks_row * num_kv_heads,  # batch_size
            num_qo_heads // num_kv_heads,  # num_qo_heads (gqa_group_size)
            1,  # num_kv_heads,
            1,  # page_size
            False,  # is_cuda_graph_enabled,
            head_dim,
            head_dim,
            causal,
            -1,  # window_left
        ]
        if self._backend == "fa2":
            args.append(-1)  # fixed_split_size
            args.append(False)  # disable_split_kv
            args.append(0)  # num_colocated_ctas
            args.append(0)  # uniform_q_len
            args.append(False)  # fixed_uniform_q_len
        try:
            self._plan_info = self._cached_module.plan(
                *args,
            )
        finally:
            ev.record(torch.cuda.current_stream(self.device))
            self._pin_buffer_idx += 1

        self._pos_encoding_mode = pos_encoding_mode
        self._use_fp16_qk_reduction = use_fp16_qk_reduction
        self._logits_soft_cap = logits_soft_cap
        self._sm_scale = sm_scale
        self._rope_scale = rope_scale
        self._rope_theta = rope_theta
        self._num_kv_heads = num_kv_heads
        self._gqa_group_size = num_qo_heads // num_kv_heads

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        pos_encoding_mode: str = "NONE",
        use_fp16_qk_reduction: bool = False,
        logits_soft_cap: Optional[float] = None,
        sm_scale: Optional[float] = None,
        rope_scale: Optional[float] = None,
        rope_theta: Optional[float] = None,
    ) -> torch.Tensor:
        r"""Warning: This method is deprecated, please use :meth:`run` instead."""
        self._pos_encoding_mode = pos_encoding_mode
        self._use_fp16_qk_reduction = use_fp16_qk_reduction
        self._logits_soft_cap = logits_soft_cap
        self._sm_scale = sm_scale
        self._rope_scale = rope_scale
        self._rope_theta = rope_theta
        return self.run(q, k, v)

    @flashinfer_api(trace=variable_block_sparse_attention_run_trace)
    def run(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        out: Optional[torch.Tensor] = None,
        lse: Optional[torch.Tensor] = None,
        return_lse: bool = False,
        enable_pdl: Optional[bool] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        r"""Compute block-sparse attention between Q/K/V tensors.

        Parameters
        ----------
        q : torch.Tensor
            The query tensor with shape ``(num_qo_heads, qo_len, head_dim)``.
        k : torch.Tensor
            The key tensor with shape ``(num_kv_heads, kv_len, head_dim)``.
        v : torch.Tensor
            The value tensor with shape ``(num_kv_heads, kv_len, head_dim)``.
        out : Optional[torch.Tensor]
            The output tensor, if not provided, will be allocated internally.
        lse : Optional[torch.Tensor]
            The log-sum-exp of attention logits, if not provided, will be allocated internally.
        return_lse : bool
            Whether to return the log-sum-exp of attention logits
        enable_pdl : bool
            Whether to enable Programmatic Dependent Launch (PDL). See https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html
            Only supported for >= sm90, and currently only for FA2 and CUDA core decode.

        Returns
        -------
        Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]
            If :attr:`return_lse` is ``False``, the attention output, shape: ``[num_qo_heads, qo_len, head_dim]``.
            If :attr:`return_lse` is ``True``, a tuple of two tensors:

            * The attention output, shape: ``[num_qo_heads, qo_len, head_dim]``.
            * The logsumexp of the attention logits, shape: ``[num_qo_heads, qo_len]``.

            For ``backend="cake"`` the output follows the same DPS ABI
            (``out`` is ``[H*M, 1, head_dim]``) and the return value is the HND view
            ``[H, M, head_dim]``; ``out`` must be contiguous and must not overlap
            ``q``/``k``/``v``.  A Sage FP8 plan takes ``float8_e4m3fn`` ``q``/``k``/``v``
            (the scales were bound by :meth:`plan`) and writes BF16.
        """
        if self._backend == "cake":
            if self._cake_vsa_sm90_plan is None:
                raise RuntimeError("Call plan() successfully before run()")
            return self._cake_vsa_sm90_plan.run(
                q, k, v, out=out, lse=lse, return_lse=return_lse, enable_pdl=enable_pdl
            )

        # NOTE(Zihao): defer import of einops
        import einops

        if enable_pdl is None:
            enable_pdl = device_support_pdl(q.device)

        pos_encoding_mode = self._pos_encoding_mode
        logits_soft_cap = self._logits_soft_cap
        sm_scale = self._sm_scale
        rope_scale = self._rope_scale
        rope_theta = self._rope_theta
        _check_pos_encoding_mode(pos_encoding_mode)
        if logits_soft_cap is None:
            logits_soft_cap = 0.0
        if sm_scale is None:
            sm_scale = 1.0 / math.sqrt(q.size(-1))
        if rope_scale is None:
            rope_scale = 1.0
        if rope_theta is None:
            rope_theta = 1e4

        # reshape to pad num_kv_heads into seq_len
        # input [num_qo_heads, qo_len, head_dim]
        # kernel layout is NHD -> [qo_len * num_kv_heads, gqa_group_size, head_dim]
        q = einops.rearrange(
            q,
            "(num_kv_heads gqa_group_size) qo_len head_dim -> (num_kv_heads qo_len) gqa_group_size head_dim",
            num_kv_heads=self._num_kv_heads,
        ).contiguous()
        # HND -> [kv_len * num_kv_heads (num_pages), 1 (page_size), 1 (new_num_kv_heads), head_dim]
        k = einops.rearrange(
            k,
            "num_kv_heads kv_len head_dim -> (num_kv_heads kv_len) 1 1 head_dim",
        ).contiguous()
        v = einops.rearrange(
            v,
            "num_kv_heads kv_len head_dim -> (num_kv_heads kv_len) 1 1 head_dim",
        ).contiguous()

        if return_lse:
            if lse is None:
                lse = torch.empty(
                    (q.size(0), q.size(1)), dtype=torch.float32, device=q.device
                )
            else:
                check_shape_dtype_device(
                    lse, (q.size(0), q.size(1)), torch.float32, q.device, "lse"
                )

        if out is None:
            out = torch.empty_like(q, dtype=self._o_dtype)
        else:
            check_shape_dtype_device(out, q.shape, self._o_dtype, q.device, "out")

        self._cached_module.paged_run(
            self._float_workspace_buffer,
            self._int_workspace_buffer,
            self._plan_info,
            q,
            k,
            v,
            self._qo_indptr,
            self._paged_kv_indptr_buf,
            self._paged_kv_indices_buf,
            self._paged_kv_last_page_len,
            out,
            lse,
            self._mask_mode,
            TensorLayout[self._kv_layout].value,
            -1,  # window_left
            enable_pdl,
            # ADDITIONAL_FUNC_PARAMS
            # Not supported yet
            None,  # packed_mask_buf
            None,  # mask_indptr_buf
            None,  # alibi_slopes_buf
            None,
            None,
            None,
            logits_soft_cap,
            sm_scale,
            None,  # scale_q
            None,  # scale_k
            None,  # scale_v
            rope_scale,
            rope_theta,
            0,  # token_pos_in_items_len
            self._workspace_size,
        )

        # [qo_len * num_kv_heads, gqa_group_size, head_dim] -> HND
        out = einops.rearrange(
            out,
            "(num_kv_heads qo_len) gqa_group_size head_dim -> (num_kv_heads gqa_group_size) qo_len head_dim",
            num_kv_heads=self._num_kv_heads,
        ).contiguous()

        if return_lse:
            lse = einops.rearrange(
                lse,
                "(num_kv_heads qo_len) gqa_group_size -> (num_kv_heads gqa_group_size) qo_len",
                num_kv_heads=self._num_kv_heads,
            ).contiguous()

        return (out, lse) if return_lse else out


_QSA_HEAD_DIM = 256
_QSA_MAX_GROUP_SIZE = 16
# Upper bound of the explicit score scale, k_scale * log2(e) * sm_scale. The kernel multiplies the
# FP32 q @ k accumulator by it with no overflow guard, so a scaled logit is finite whenever
# |q @ k| <= 2**111; a larger scale could turn finite logits into Inf and the softmax into NaN.
_QSA_MAX_SCORE_SCALE = 2.0**16
# kernel format code and tile tokens by cache dtype
_QSA_FORMATS = {
    torch.uint8: (0, 64),
    torch.float8_e4m3fn: (1, 64),
    torch.bfloat16: (2, 32),
}
# A float8_e4m3fn cache with FP32 scales per 128 values (kv_row_scales): the fp8_ds_mla row.
# Compute capability 8.x only: the decode (2 BF16 multiplies per code) is checked on SM8x.
_QSA_FP8_ROW_FORMAT = 3


@functools.cache
def get_qsa_sparse_paged_module() -> Any:
    return gen_qsa_sparse_paged_module().build_and_load()


@functools.cache
def _qsa_resident_ctas(
    device_index: int, kv_format: int, has_gate: bool = True
) -> Tuple[int, int]:
    """SM count and resident CTAs per SM."""
    with torch.cuda.device(device_index):
        ctas_per_sm = get_qsa_sparse_paged_module().ctas_per_sm(kv_format, has_gate)
    num_sms = torch.cuda.get_device_properties(device_index).multi_processor_count
    return num_sms, ctas_per_sm


def _qsa_num_splits(
    num_rows: int,
    num_kv_heads: int,
    num_tiles: int,
    kv_format: int,
    resident: Tuple[int, int],
) -> int:
    num_sms, ctas_per_sm = resident
    work = num_rows * num_kv_heads
    if kv_format == 0:  # NVFP4 runs faster at two CTAs per SM, every split kept
        return min(num_tiles, max(1, 2 * num_sms // work))
    # Fill one wave of resident CTAs. BF16 runs faster at one CTA per SM until that
    # leaves eight or more tiles per split.
    splits = min(num_tiles, max(1, ctas_per_sm * num_sms // work))
    if kv_format == 2:
        one_per_sm = min(num_tiles, max(1, num_sms // work))
        if math.ceil(num_tiles / one_per_sm) < 8:
            splits = one_per_sm
    # Then use the fewest splits with the same tiles per split.
    return math.ceil(num_tiles / math.ceil(num_tiles / splits))


def _qsa_check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _qsa_check_aligned(
    tensor: torch.Tensor, name: str, num_bytes: int, stride: Tuple[int, ...]
) -> None:
    # The kernel moves rows in num_bytes vectors: base and every outer stride must be aligned,
    # i.e. num_bytes divides the gcd of the base and the outer byte strides. stride is the
    # tensor's strides, read once by the caller.
    *outer, last = stride
    if (
        last != 1
        or math.gcd(tensor.data_ptr(), tensor.element_size() * math.gcd(*outer))
        % num_bytes
    ):
        raise ValueError(
            f"{name} needs a contiguous last dim and {num_bytes}-byte aligned base and strides"
        )


def _qsa_sparse_paged_attention_default(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    use_prefill_config: bool,
    out: Optional[torch.Tensor] = None,
    k_scale: Optional[float] = None,
    v_scale: Optional[float] = None,
    *,
    output_gate: Optional[torch.Tensor] = None,
    k_sf: Optional[torch.Tensor] = None,
    v_sf: Optional[torch.Tensor] = None,
    sm_scale: Optional[float] = None,
    kv_row_scales: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    del (
        use_prefill_config
    )  # kept for the signature; the split rule does not depend on it
    device = q.device
    major = get_compute_capability(device)[0]
    if major not in (8, 9, 12):
        raise RuntimeError(
            "QSA sparse paged attention supports SM80 through SM90 and SM12x, "
            f"got SM{major}x"
        )
    _qsa_check(q.ndim == 3 and k_cache.ndim == 4, "q must be 3D and k_cache 4D")
    num_rows, num_qo_heads, head_dim = q.shape
    num_blocks, page_size, num_kv_heads, cache_dim = k_cache.shape
    _qsa_check(q.dtype == torch.bfloat16, "q must be bfloat16")
    _qsa_check(head_dim == _QSA_HEAD_DIM, f"head_dim must be {_QSA_HEAD_DIM}")
    _qsa_check(
        k_cache.dtype in _QSA_FORMATS,
        "k_cache must be uint8 (NVFP4), float8_e4m3fn or bfloat16",
    )
    kv_format, tile_tokens = _QSA_FORMATS[k_cache.dtype]
    nvfp4 = k_cache.dtype == torch.uint8
    row_scaled = kv_row_scales is not None
    if row_scaled:
        _qsa_check(
            k_cache.dtype == torch.float8_e4m3fn,
            "kv_row_scales needs a float8_e4m3fn cache",
        )
        _qsa_check(
            major == 8,
            f"kv_row_scales is served on SM80 through SM89, got SM{major}x",
        )
        kv_format = _QSA_FP8_ROW_FORMAT
    _qsa_check(
        cache_dim == (head_dim // 2 if nvfp4 else head_dim),
        "k_cache must hold head_dim / 2 packed bytes (uint8 is NVFP4; view an FP8 cache "
        "as float8_e4m3fn) or head_dim values",
    )
    k_stride = k_cache.stride()
    _qsa_check(
        v_cache.shape == k_cache.shape
        and v_cache.dtype == k_cache.dtype
        and v_cache.stride() == k_stride,
        "k_cache and v_cache must have the same dtype, shape and strides",
    )
    if nvfp4:
        sf_shape = (num_blocks, page_size, num_kv_heads, head_dim // 16)
        if not (
            k_sf is not None
            and v_sf is not None
            and k_sf.dtype == torch.float8_e4m3fn
            and k_sf.shape == sf_shape
            and v_sf.shape == sf_shape
            and v_sf.dtype == k_sf.dtype
            and v_sf.stride() == k_sf.stride()
        ):
            raise ValueError(
                f"k_sf and v_sf must be float8_e4m3fn views of shape {sf_shape} with the same strides"
            )
    else:
        _qsa_check(
            k_sf is None and v_sf is None, "k_sf and v_sf are only taken with NVFP4"
        )
    if row_scaled:
        scale_shape = (num_blocks, page_size, num_kv_heads, 4)
        _qsa_check(
            kv_row_scales.dtype == torch.float32 and kv_row_scales.shape == scale_shape,
            f"kv_row_scales must be a float32 view of shape {scale_shape}: the K and V "
            "scales of each 128 values, [K0, K1, V0, V1]",
        )
        _qsa_check(
            all(
                not isinstance(s, bool) and s in (None, 1.0) for s in (k_scale, v_scale)
            ),
            "k_scale and v_scale must be 1.0 with kv_row_scales; the row scales are the "
            "dequantization scales",
        )
        _qsa_check(
            output_gate is None,
            "kv_row_scales takes no output_gate",
        )
        k_scale = v_scale = 1.0
    _qsa_check(num_blocks > 0 and page_size > 0, "k_cache must not be empty")
    _qsa_check(
        num_qo_heads % num_kv_heads == 0
        and num_qo_heads // num_kv_heads <= _QSA_MAX_GROUP_SIZE,
        f"num_qo_heads must be a multiple of num_kv_heads, at most {_QSA_MAX_GROUP_SIZE}x",
    )
    _qsa_check(
        logical_indices.ndim == 2
        and logical_indices.shape[0] == num_rows
        and logical_indices.shape[1] >= 2
        and logical_indices.dtype == torch.int32
        and logical_indices.stride(1) == 1,
        "logical_indices must be int32 [rows, selection_width + 1] with a contiguous last dim",
    )
    _qsa_check(
        block_table.ndim == 2
        and block_table.numel() > 0
        and block_table.dtype == torch.int32
        and block_table.stride(1) == 1,
        "block_table must be a non-empty int32 2D tensor with a contiguous last dim",
    )
    _qsa_check(
        token_to_req.shape == (num_rows,)
        and token_to_req.dtype == torch.int32
        and token_to_req.is_contiguous(),
        "token_to_req must be contiguous int32 [rows]",
    )
    if k_cache.dtype == torch.bfloat16:
        k_scale = v_scale = 1.0
    _qsa_check(
        k_scale is not None and v_scale is not None, "k_scale and v_scale are required"
    )
    if output_gate is None:
        _qsa_check(
            k_cache.dtype == torch.bfloat16 or row_scaled,
            "output_gate may be omitted only with a bfloat16 cache or kv_row_scales",
        )
    else:
        _qsa_check(
            output_gate.shape == q.shape
            and output_gate.dtype == torch.bfloat16
            and output_gate.is_contiguous(),
            "output_gate must be contiguous bfloat16 with the shape of q",
        )
    _qsa_check(
        not isinstance(k_scale, bool)
        and not isinstance(v_scale, bool)
        and math.isfinite(float(k_scale))
        and math.isfinite(float(v_scale)),
        "k_scale and v_scale must be finite floats",
    )
    _qsa_check(
        sm_scale is None
        or (
            not isinstance(sm_scale, bool) and math.isfinite(sm_scale) and sm_scale > 0
        ),
        "sm_scale must be a positive finite float",
    )
    if sm_scale is None:
        score_scale = float(k_scale) * math.log2(math.e) / math.sqrt(head_dim)
    else:
        score_scale = float(k_scale) * math.log2(math.e) * float(sm_scale)
    _qsa_check(
        score_scale == 0.0
        or (torch.finfo(torch.float32).tiny <= score_scale <= _QSA_MAX_SCORE_SCALE),
        "k_scale * log2(e) * sm_scale must be in "
        f"[{torch.finfo(torch.float32).tiny:.3g}, {_QSA_MAX_SCORE_SCALE:.0f}] (or 0) so that "
        "scaled logits stay finite for |q @ k| <= 2**111",
    )
    if out is None:
        out = torch.empty_like(q)
    _qsa_check(
        out.shape == q.shape and out.dtype == q.dtype,
        "out must match q in shape and dtype",
    )
    tensors = (
        q,
        k_cache,
        v_cache,
        k_sf,
        v_sf,
        kv_row_scales,
        logical_indices,
        block_table,
    )
    _qsa_check(
        all(
            x is None or x.device == device
            for x in (*tensors, token_to_req, output_gate, out)
        ),
        "all tensors must be on the same device",
    )
    # v_cache and v_sf share the dtype and strides of k_cache and k_sf.
    _qsa_check_aligned(q, "q", 8, q.stride())
    _qsa_check_aligned(k_cache, "k_cache", 16, k_stride)
    _qsa_check_aligned(v_cache, "v_cache", 16, k_stride)
    if nvfp4:
        sf_stride = k_sf.stride()
        _qsa_check_aligned(k_sf, "k_sf", 16, sf_stride)
        _qsa_check_aligned(v_sf, "v_sf", 16, sf_stride)
    if row_scaled:
        # The scales of a row are one 16-byte vector of the kernel's row copy.
        _qsa_check_aligned(kv_row_scales, "kv_row_scales", 16, kv_row_scales.stride())
        k_sf = v_sf = kv_row_scales
    if output_gate is not None:
        _qsa_check_aligned(output_gate, "output_gate", 16, output_gate.stride())
    _qsa_check_aligned(out, "out", 16, out.stride())
    if num_rows == 0:
        return out

    num_tiles = math.ceil((logical_indices.shape[1] - 1) / tile_tokens)
    num_splits = _qsa_num_splits(
        num_rows,
        num_kv_heads,
        num_tiles,
        kv_format,
        _qsa_resident_ctas(device.index, kv_format, output_gate is not None),
    )
    get_qsa_sparse_paged_module().run(
        q,
        k_cache,
        v_cache,
        k_sf,
        v_sf,
        logical_indices,
        block_table,
        token_to_req,
        output_gate,
        out,
        score_scale,
        float(v_scale),
        kv_format,
        num_splits,
    )
    return out


def _qsa_auto_backend(device: torch.device) -> str:
    """The route ``backend="auto"`` takes for an NVFP4 cache: ``"default"`` on compute capability
    8.x and 9.0; ``"cake"`` on any other capability the Cake package exports a library for
    (``cake_jit.ARCH_BY_CAPABILITY``: 10.0, 10.3, 10.7 and 12.0, capability-exact), except that
    on 12.x, which the default implementation also serves, ``"cake"`` needs the experimental
    opt-in (``FLASHINFER_ALLOW_EXPERIMENTAL_AUTO_BACKENDS=1``) and ``"default"`` is taken
    without it; ``"default"`` anywhere else, which serves 12.1 and reports any unsupported
    device."""
    if device.type != "cuda":
        return "default"
    capability = get_compute_capability(device)
    if capability[0] in (8, 9):
        return "default"
    # Without the opt-in, stable routing must not pick the experimental backend over a
    # stable one; on 10.x no stable backend serves NVFP4, so the call reports the opt-in.
    if capability[0] == 12 and not experimental_auto_backends_allowed():
        return "default"
    from .experimental.cake_qsa_nvfp4.cake_jit import arch_for_capability

    return "cake" if arch_for_capability(capability) is not None else "default"


# "specialized" backend: the SM107 FP8 serving arm of qsa_sparse_paged_attention
# (an agent-generated pure-Triton kernel; see
# flashinfer/triton/kernels/qsa_sparse_attention.py). It serves exactly the
# form every other backend refuses today: an FP8 (e4m3) cache on SM107 at the
# Qwen QSA TP4 geometry.

# Kill switch: set FLASHINFER_SPECIALIZED_KERNEL_DISABLE=1 to guarantee the
# specialized kernel is never dispatched. backend="auto" then falls back to
# "default" (which reports the unsupported device on SM107, since no
# composable path implements this form); explicit backend="specialized"
# raises NotImplementedError naming the switch.
_QSA_SPECIALIZED_KILL_SWITCH = "FLASHINFER_SPECIALIZED_KERNEL_DISABLE"
_QSA_SPECIALIZED_NUM_QO_HEADS = 6  # TP4 shard of Qwen QSA's 24 query heads
_QSA_SPECIALIZED_PAGE_SIZE = 64
# 512 selected blocks * 4 tokens + 3 causal-tail slots + 1 count column.
_QSA_SPECIALIZED_WIDTH = 2052

# Observability: per-backend dispatch counts, and the reason recorded each
# time "specialized" declined a call it is scoped for (an FP8 cache on SM107).
qsa_sparse_paged_attention_dispatch_stats: dict = {"specialized": 0}
qsa_sparse_paged_attention_fallback_reasons: list = []


def _qsa_specialized_unservable_reason(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    k_scale: Optional[float],
    v_scale: Optional[float],
    k_sf: Optional[torch.Tensor],
    v_sf: Optional[torch.Tensor],
    has_gate: bool = True,
    sm_scale: Optional[float] = None,
    kv_row_scales: Optional[torch.Tensor] = None,
) -> Optional[str]:
    """Why the "specialized" backend cannot serve this call, or None.

    GPU-free guards first (kill switch, dtype, geometry, layout), then the
    device-capability guard. These are calls that are valid for the op but
    outside the specialized kernel's scope; malformed-call errors
    (``ValueError``) are raised by the runner instead.
    """
    if os.environ.get(_QSA_SPECIALIZED_KILL_SWITCH) == "1":
        return f"{_QSA_SPECIALIZED_KILL_SWITCH}=1 disables the specialized kernel"
    if k_cache.dtype != torch.float8_e4m3fn or v_cache.dtype != torch.float8_e4m3fn:
        return "specialized serves float8_e4m3fn caches only"
    if kv_row_scales is not None:
        return "specialized takes no kv_row_scales"
    if not has_gate or sm_scale is not None:
        return "specialized takes an output_gate and no sm_scale"
    if k_sf is not None or v_sf is not None:
        return "specialized takes no NVFP4 block scales"
    if q.ndim != 3 or q.shape[1:] != (_QSA_SPECIALIZED_NUM_QO_HEADS, _QSA_HEAD_DIM):
        return (
            f"specialized serves [rows, {_QSA_SPECIALIZED_NUM_QO_HEADS}, "
            f"{_QSA_HEAD_DIM}] queries only"
        )
    if k_cache.ndim != 4 or k_cache.shape[1:] != (
        _QSA_SPECIALIZED_PAGE_SIZE,
        1,
        _QSA_HEAD_DIM,
    ):
        return (
            f"specialized serves [blocks, {_QSA_SPECIALIZED_PAGE_SIZE}, 1, "
            f"{_QSA_HEAD_DIM}] caches only"
        )
    if v_cache.shape != k_cache.shape:
        return "k_cache and v_cache must have the same shape"
    for scale in (k_scale, v_scale):
        if scale is not None and float(scale) != 1.0:
            return "specialized serves unit k_scale / v_scale only"
    if logical_indices.ndim != 2 or logical_indices.shape[1] != _QSA_SPECIALIZED_WIDTH:
        return f"specialized serves [rows, {_QSA_SPECIALIZED_WIDTH}] selections only"
    for name, t in (
        ("q", q),
        ("k_cache", k_cache),
        ("v_cache", v_cache),
        ("logical_indices", logical_indices),
    ):
        if not t.is_contiguous():
            return f"specialized requires contiguous {name}"
    if q.device.type != "cuda":
        return "specialized requires CUDA tensors"
    cc = get_compute_capability(q.device)
    if cc != (10, 7):
        return f"specialized targets SM107 only; device is sm{cc[0]}{cc[1]}"
    return None


def _qsa_sparse_paged_attention_specialized(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    out: Optional[torch.Tensor],
    *,
    output_gate: torch.Tensor,
    automatic: bool,
) -> torch.Tensor:
    """Run the specialized SM107 FP8 kernel after checking the call.

    Automatic selection checks the device metadata and reads the result back.
    Explicit selection relies on the caller's layout guarantee and supports
    graph capture after a same-shape eager warmup.
    """
    device = q.device
    num_rows = q.shape[0]
    _qsa_check(q.dtype == torch.bfloat16, "q must be bfloat16")
    _qsa_check(
        block_table.ndim == 2
        and block_table.numel() > 0
        and block_table.dtype == torch.int32
        and block_table.stride(1) == 1,
        "block_table must be a non-empty int32 2D tensor with a contiguous last dim",
    )
    _qsa_check(k_cache.shape[0] > 0, "k_cache must not be empty")
    _qsa_check(
        logical_indices.shape[0] == num_rows and logical_indices.dtype == torch.int32,
        "logical_indices must be int32 [rows, selection_width + 1]",
    )
    _qsa_check(
        token_to_req.shape == (num_rows,)
        and token_to_req.dtype == torch.int32
        and token_to_req.is_contiguous(),
        "token_to_req must be contiguous int32 [rows]",
    )
    _qsa_check(
        output_gate.shape == q.shape
        and output_gate.dtype == torch.bfloat16
        and output_gate.is_contiguous(),
        "output_gate must be contiguous bfloat16 with the shape of q",
    )
    if out is None:
        out = torch.empty_like(q)
    _qsa_check(
        out.shape == q.shape and out.dtype == q.dtype and out.is_contiguous(),
        "out must be contiguous and match q in shape and dtype",
    )
    _qsa_check(
        all(
            x.device == device
            for x in (
                k_cache,
                v_cache,
                logical_indices,
                block_table,
                token_to_req,
                output_gate,
                out,
            )
        ),
        "all tensors must be on the same device",
    )
    if num_rows == 0:
        return out
    from .triton.kernels import qsa_sparse_attention as _specialized_impl

    # Triton launches on the current device, which may differ from q's device.
    with torch.cuda.device(device):
        if automatic:
            if torch.cuda.is_current_stream_capturing():
                reason = (
                    "specialized eligibility requires a device readback during "
                    "CUDA Graph capture. Select backend='specialized' explicitly "
                    "if the layout is guaranteed on every replay"
                )
            elif not _specialized_impl.can_run_automatically(
                logical_indices, block_table, token_to_req, k_cache.shape[0]
            ):
                reason = (
                    "specialized eligibility requires grouped request rows, strictly "
                    "ascending in-range selections with -1 padding, and contiguous "
                    "referenced cache pages"
                )
            else:
                reason = None
            if reason is not None:
                qsa_sparse_paged_attention_fallback_reasons.append(reason)
                raise NotImplementedError(
                    f"qsa_sparse_paged_attention backend='auto' cannot serve this "
                    f"SM107 FP8 call: {reason}."
                )
        # The contiguous-page kernel consumes the first page of each request
        # and its starting row in the grouped token_to_req array.
        page_base = block_table[:, 0].contiguous()
        bounds = torch.arange(
            block_table.shape[0] + 1, device=device, dtype=token_to_req.dtype
        )
        cu_seqlens = torch.searchsorted(token_to_req, bounds, out_int32=True)
        _specialized_impl.run(
            q,
            output_gate,
            k_cache,
            v_cache,
            logical_indices,
            cu_seqlens,
            page_base,
            out,
        )
    qsa_sparse_paged_attention_dispatch_stats["specialized"] += 1
    return out


@flashinfer_api(trace=qsa_sparse_paged_attention_trace)
def qsa_sparse_paged_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    use_prefill_config: bool,
    out: Optional[torch.Tensor] = None,
    k_scale: Optional[float] = None,
    v_scale: Optional[float] = None,
    *,
    output_gate: Optional[torch.Tensor] = None,
    k_sf: Optional[torch.Tensor] = None,
    v_sf: Optional[torch.Tensor] = None,
    sm_scale: Optional[float] = None,
    kv_row_scales: Optional[torch.Tensor] = None,
    backend: str = "auto",
) -> torch.Tensor:
    r"""Sparse paged GQA attention over an NVFP4, FP8 or BF16 KV cache, with an optional output gate.

    This is vLLM's ``qsa_sparse_paged_attention`` (Qwen QSA) contract: the same arguments in the
    same order, plus the block scales ``k_sf`` / ``v_sf`` of an NVFP4 cache. The default
    implementation runs every cache format on SM80 through SM90 and SM12x. NVFP4 on 10.0, 10.3,
    10.7 and 12.0 is also served by the experimental Cake backend, and an FP8 cache on SM107 at the Qwen QSA
    TP4 geometry (6 query heads over 1 kv head, page size 64, unit scales, selection width
    2052) is served by the specialized backend (see ``backend``).

    Parameters
    ----------
    q : torch.Tensor
        BF16 queries ``[rows, num_qo_heads, 256]``; ``num_qo_heads / num_kv_heads`` is 1 to 16.
    k_cache, v_cache : torch.Tensor
        ``[num_blocks, page_size, num_kv_heads, D]`` with ``D = 128`` packed E2M1 bytes (uint8,
        NVFP4) or ``D = 256`` float8_e4m3fn or bfloat16 values. Any strides with a contiguous
        last dim and 16-byte alignment, so NHD and HND (transposed) views both work.
    logical_indices : torch.Tensor
        int32 ``[rows, selection_width + 1]``: logical token indices of each row's selection;
        the last column holds the row's valid-entry count. Entries that are negative, past the
        block table, unmapped or past the cache are skipped (never read), and a row with no
        valid entry is zero.
    block_table : torch.Tensor
        int32 ``[num_requests, max_blocks]`` mapping logical pages to cache blocks.
    token_to_req : torch.Tensor
        int32 ``[rows]`` request of each row.
    use_prefill_config : bool
        Accepted for signature compatibility; it does not change the result.
    out : Optional[torch.Tensor]
        Optional BF16 output with the shape of ``q``.
    k_scale, v_scale : float
        Global (NVFP4) or per-tensor (FP8) dequantization scales of K and V; required for those
        caches (except with ``kv_row_scales``, where only 1.0 is accepted) and ignored for BF16.
    output_gate : Optional[torch.Tensor]
        Contiguous BF16 gate with the shape of ``q``; the output is
        ``bf16(attention) * sigmoid(output_gate)``, with the attention rounded to BF16 before
        the FP32 gate. ``None`` (BF16 caches or FP8 caches with ``kv_row_scales`` on the default
        backend only) returns the BF16 attention output ungated.
    k_sf, v_sf : Optional[torch.Tensor]
        NVFP4 only: E4M3 block scales ``[num_blocks, page_size, num_kv_heads, 16]``, one per 16
        dims. Data and scales use the layout that
        ``nvfp4_quantize_append_paged_kv_cache_with_slot_mapping`` writes.
    sm_scale : Optional[float]
        Softmax scale applied to ``q @ k``; ``None`` is ``1 / sqrt(256)``. The default backend
        only; the Cake and specialized backends serve ``None`` only, so under ``"auto"`` an
        explicit value, even ``1 / sqrt(256)``, selects ``"default"``: pass ``None`` for the
        default scale. ``k_scale * log2(e) * sm_scale`` must be in ``[2**-126, 2**16]``: the
        kernel scales the FP32 ``q @ k`` with no overflow guard, so the logits stay finite for
        ``|q @ k| <= 2**111``. Masked entries use ``-inf`` so valid logits below any finite
        threshold keep their exact softmax. When the selection is split across CTAs, each split
        stores its running max and sum ``(m, l)`` separately and the merge weighs split ``i`` by
        ``exp2(m_i - max_m) * l_i``, preserving unequal split masses even at large scaled log2
        logits.
    kv_row_scales : Optional[torch.Tensor]
        FP8 caches on the default backend: FP32 ``[num_blocks, page_size, num_kv_heads, 4]``,
        the dequantization scales of the row's K and V, ``[K0, K1, V0, V1]`` for dims
        ``[0, 128)`` and ``[128, 256)``, which scale ``k_cache`` / ``v_cache`` (the ``fp8_ds_mla``
        row ``[K e4m3 256 | V e4m3 256 | 4 x fp32]`` is these three views of one buffer). Each
        scale must be zero or ``2**k`` for an integer ``k`` (an FP32 subnormal one included); the
        ``fp8_ds_mla`` writer itself produces zero or ``2**-126`` and above. Any other value is
        truncated to BF16 precision, and a negative one is not supported. A ``NaN`` row scale
        propagates ``NaN``. For the 254 finite E4M3 codes (E4M3FN ``NaN`` codes ``0x7F``/``0xFF``
        decode as ``±480 * scale``) and finite non-negative power-of-two or zero scales, with
        ``ref = float32(code) * scale`` (IEEE, subnormals kept), each operand is ``ref`` bit for
        bit, ``-0`` and the overflow ``Inf`` included, whenever BF16 can hold ``ref``: every
        ``|ref| >= 2**-126`` (a code has four significant bits) and the multiples of ``2**-133``
        below it. Otherwise (``|ref| < 2**-126`` with a bit below ``2**-133``, where no BF16
        operand equals ``ref``) it is ``ref`` rounded once to BF16 (round to nearest even): a BF16
        subnormal or zero. A zero scale gives a signed zero. Supported domain: every dequantized K
        and V operand is finite in BF16, and every FP32 accumulation the kernel forms is finite:
        (1) ``q @ k`` of each attended row, so the scaled logit is too (``|q @ k| <= 2**111`` for
        an explicit ``sm_scale``, see above; the default ``sm_scale`` needs a finite accumulation
        only); (2) the unnormalized sum of V rows, ``sum(p_i * v_i)`` with each softmax weight
        ``p_i <= 1``, which the kernel forms before dividing by ``sum(p_i)``, so it can overflow
        although every V and the exact attention output are finite (a merge of split outputs forms
        the sum weighted by ``exp2(m_i - max_m) * l_i`` before its final division, with
        ``v_scale`` applied after normalization). As an estimate, keep
        ``(number of valid entries) * max |V|`` well below ``2**128`` (``|V|`` well below ``2**117``
        for 2048 entries); it is a bound on the real-valued sum, not a proof for every rounding of
        the FP32 steps. A scale up to ``2**119`` is sufficient for the finite operands alone, as every
        E4M3 code times it is finite, but for neither accumulation: two K codes of 448 at scale
        ``2**119`` against ``q = 1`` overflow (1), and two valid entries with ``q = 0`` and the same
        V component of 448 at scale ``2**119`` overflow (2). The kernel checks none of it and does
        not clamp: a product with ``abs(code * scale)`` past the BF16 range is ``Inf`` (as it is in
        FP32 for ``abs(code * scale) >= 2**128``), an accumulation past the FP32 range is ``Inf``,
        and attention over such an operand or accumulation is undefined (``NaN`` logits or
        ``Inf - Inf`` in the softmax may be zeroed by the ``l > 0`` guard), so a writer must keep
        its codes finite, for example by clamping a group's
        absolute maximum to ``448 * 2**119``, and the caller must keep both accumulations finite;
        the clamp alone guarantees only the operands. The ``fp8_ds_mla`` writer does not clamp:
        for finite BF16 input it rounds a scale up to a power of two without a clamp, so a group
        whose absolute maximum exceeds ``224 * 2**120`` gets scale ``2**120``, and each of its
        elements with ``abs(x) >= 248 * 2**120`` (within about 3 % of the BF16 maximum) is stored as
        code ``+-256``, sign kept, which decodes to ``+-Inf``. The scales of a row are read from the
        same page and offset as its K and V, with a contiguous last dim and 16-byte alignment. Takes
        no ``output_gate``, ``k_sf`` / ``v_sf``, or ``k_scale`` / ``v_scale`` other than 1.0
        (``None`` is 1.0): ``q`` is scaled by ``sm_scale`` alone. It is served by the default
        backend on compute capability 8.x only, and scores and ``P @ V`` use BF16 operands.
    backend : str
        ``"default"`` runs the default implementation (compute capability 8.x, 9.0 and 12.x).
        ``"cake"`` runs the experimental Cake kernels of
        :mod:`flashinfer.experimental.cake_qsa_nvfp4` (NVFP4 only, on the capabilities that
        package exports a library for: 12.0 on the ``mma.sync`` programs; 10.0, 10.3 and 10.7
        on the tcgen05 programs) and emits an ``ExperimentalWarning`` once.
        ``"specialized"`` runs the agent-generated SM107 Triton kernel for FP8
        caches at the Qwen QSA TP4 geometry (see Notes); it is never silently swapped and
        never falls back: a call it cannot serve
        raises ``NotImplementedError`` naming the reason, which is also appended to
        ``flashinfer.sparse.qsa_sparse_paged_attention_fallback_reasons`` (successful
        dispatches are counted in
        ``flashinfer.sparse.qsa_sparse_paged_attention_dispatch_stats``). The kill switch
        ``FLASHINFER_SPECIALIZED_KERNEL_DISABLE=1`` guarantees the specialized kernel is never
        dispatched, under ``"auto"`` included (the call then reaches ``"default"``, which
        reports the unsupported device on SM107, since no composable path implements this
        form). ``"auto"`` (the default) selects ``"specialized"`` for eager SM107 FP8
        calls at the geometry above after checking the layout described in Notes.
        The check synchronizes with the device and raises ``NotImplementedError`` if the
        layout is ineligible. For CUDA graph capture, select ``"specialized"`` explicitly
        and guarantee the layout on every replay. Outside the specialized geometry,
        ``"auto"`` selects ``"default"`` for FP8 and BF16 caches. For an NVFP4 cache
        on a capability the Cake package exports, ``"auto"`` selects ``"cake"`` only when
        ``FLASHINFER_ALLOW_EXPERIMENTAL_AUTO_BACKENDS=1`` is set; without it, ``"auto"``
        selects ``"default"`` on 12.0 and raises ``RuntimeError`` on 10.x. Anywhere else it
        selects ``"default"``, which serves 8.x, 9.0 and 12.x and reports any other device
        as unsupported. The Cake kernels' results agree with the default implementation within the
        test tolerances but are not bit-identical to it. Any other value raises
        ``ValueError``.

    Notes
    -----
    The specialized SM107 backend narrows this API's device-value contract. Explicit
    ``"specialized"`` selection relies on the caller to meet these conditions. Selection
    entries of a row must be strictly ascending, in-range logical token indices
    with ``-1`` padding after the valid entries. Rows must be grouped by request
    (``token_to_req`` nondecreasing, matching ``block_table``'s row order). Each request's
    referenced pages must match the contiguous block range starting at
    ``block_table[request, 0]``. Automatic eligibility
    checks the first page and the referenced pages of each request that has query rows.
    The attention kernel reads only the first column of the table. The kernel is bitwise
    deterministic run to run. The specialized backend's persistent scratch (split-K
    partials and TMA-descriptor staging) is process-wide, so concurrent specialized calls
    on different CUDA streams are not supported: issue all specialized calls (captures and
    replays included) on one stream at a time. CUDA graphs: run one eager call at the same shape before
    capturing — the kernel keeps persistent per-process scratch sized by the input shape, so a
    warmed-up capture performs no allocation and replay reuses stable pointers. The
    specialized backend never installs or changes Triton's launch allocator: cache
    sweeps use host tensor descriptors when available and ordinary pointer loads
    otherwise. Scratch a capture recorded is retained for the process
    lifetime, so later larger eager calls may grow the scratch without invalidating
    earlier captured graphs.

    Returns
    -------
    torch.Tensor
        ``out`` when given, otherwise a new tensor.
    """
    automatic = backend == "auto"
    if automatic:
        reason = _qsa_specialized_unservable_reason(
            q,
            k_cache,
            v_cache,
            logical_indices,
            k_scale,
            v_scale,
            k_sf,
            v_sf,
            output_gate is not None,
            sm_scale,
            kv_row_scales,
        )
        if reason is None:
            # Tensor metadata passes. The runner checks the layout values.
            backend = "specialized"
        else:
            if (
                q.device.type == "cuda"
                and k_cache.dtype == torch.float8_e4m3fn
                and get_compute_capability(q.device) == (10, 7)
            ):
                # An SM107 FP8 call the specialized backend declined: record
                # why, because "default" is about to report the device.
                qsa_sparse_paged_attention_fallback_reasons.append(reason)
            # The Cake package takes NVFP4 caches only, and takes no sm_scale,
            # missing output_gate, or kv_row_scales.
            fp8_or_bf16 = k_cache.dtype in (torch.float8_e4m3fn, torch.bfloat16)
            backend = (
                "default"
                if fp8_or_bf16
                or sm_scale is not None
                or output_gate is None
                or kv_row_scales is not None
                else _qsa_auto_backend(q.device)
            )
            if backend == "cake":
                require_experimental_auto_backends("qsa_sparse_paged_attention -> cake")
                warn_experimental_backend_once(
                    "qsa_sparse_paged_attention", "cake", automatic=True
                )
    elif backend == "cake":
        warn_experimental_backend_once("qsa_sparse_paged_attention", "cake")
    elif backend == "specialized":
        reason = _qsa_specialized_unservable_reason(
            q,
            k_cache,
            v_cache,
            logical_indices,
            k_scale,
            v_scale,
            k_sf,
            v_sf,
            output_gate is not None,
            sm_scale,
            kv_row_scales,
        )
        if reason is not None:
            qsa_sparse_paged_attention_fallback_reasons.append(reason)
            raise NotImplementedError(
                "qsa_sparse_paged_attention backend='specialized' cannot serve "
                f"this call ({reason}), and it is never silently swapped for "
                "another backend; 'default' serves SM80 through SM90 and SM12x, and "
                "'cake' serves NVFP4 caches."
            )
    if backend == "specialized":
        return _qsa_sparse_paged_attention_specialized(
            q,
            k_cache,
            v_cache,
            logical_indices,
            block_table,
            token_to_req,
            out,
            output_gate=output_gate,
            automatic=automatic,
        )
    if backend == "cake":
        _qsa_check(
            output_gate is not None and sm_scale is None and kv_row_scales is None,
            "the cake backend needs output_gate and takes no sm_scale or kv_row_scales",
        )
        from .experimental.cake_qsa_nvfp4.cake_backend import (
            qsa_sparse_paged_attention as run_cake,
        )

        return run_cake(
            q,
            k_cache,
            v_cache,
            logical_indices,
            block_table,
            token_to_req,
            use_prefill_config,
            out,
            k_scale,
            v_scale,
            output_gate=output_gate,
            k_sf=k_sf,
            v_sf=v_sf,
        )
    if backend != "default":
        raise ValueError(f"unsupported qsa_sparse_paged_attention backend: {backend!r}")
    return _qsa_sparse_paged_attention_default(
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        use_prefill_config,
        out,
        k_scale,
        v_scale,
        output_gate=output_gate,
        k_sf=k_sf,
        v_sf=v_sf,
        sm_scale=sm_scale,
        kv_row_scales=kv_row_scales,
    )
