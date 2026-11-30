# Copyright (c) 2026 by FlashInfer team.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Public entry point for continuous MQA TopK."""

from __future__ import annotations

from typing import Literal

import torch

from ..api_logging import flashinfer_experimental_api, flashinfer_api


class FP8MQATopKWrapper:
    """Experimental selective TopK for packed prefill with continuous K storage.

    Plan once per step and run once per layer. Pack Q and K by request.
    KV lengths count tokens before compression. By default, K storage holds
    ``max_batch_size * (max_context_length // compression_ratio)`` physical
    rows. Pad MXFP4 and MXFP8 storage to a multiple of 256 rows.

    ``max_chunk_size`` bounds total Q rows. ``max_query_rows_per_request``
    bounds each worker's Q rows and defaults to the whole chunk. ``max_workers``
    (1–8, default 8) caps concurrent scoring workspaces.

    Model selection uses head count, head dimension, TopK and compression ratio.
    Kimi-K3.1-Pro and GLM-5.3 share a policy. Explicit Qwen selection requires
    weights equal to ``1/sqrt(128)`` rounded to the planned dtype, and unit K
    scales for FP8. Head arithmetic (``math_mode``) and logits precision are
    independent. ``logits_dtype`` defines score ordering, including ties.

    ``run`` returns shared int32 token indices local to each request, padded
    with -1. ``deterministic=True`` favors smaller indices at the cutoff.
    NaNs rank with -inf. ``sort=True`` orders the selected indices by token
    index. Both flags default to False. DS-V4.1-Flash can also publish or
    consume request-local candidate blocks.

    Construct the wrapper and prepare its K/scale pools before graph capture.
    Serialize calls on each wrapper and retain its inputs and wrapper for the
    lifetime of the graph. Avoid ``plan``, ``prepare_pool`` and ``clear_pools``
    while another thread performs global capture.

    See ``flashinfer/experimental/attn_scores/README.md`` for numerical
    contracts, candidate layouts and workspace sizing.
    """

    is_experimental = True

    @flashinfer_experimental_api(feature="FP8MQATopKWrapper")
    def __init__(
        self,
        *,
        max_context_length: int,
        max_chunk_size: int,
        max_batch_size: int,
        device,
        strategy: Literal["selective"] = "selective",
        backend: Literal["cutedsl"] = "cutedsl",
        num_heads: int,
        max_query_rows_per_request: int | None = None,
        max_workers: int = 8,
        head_dim=128,
        top_k=512,
        math_mode=None,
        compression_ratio=1,
        num_keys=None,
        qkv_dtype="fp8",
        logits_dtype=torch.float32,
        weights_dtype=torch.float32,
        model_config=None,
        publish_candidate_blocks: bool = False,
        candidate_capacity: int = 0,
        deterministic: bool = False,
        sort: bool = False,
    ):
        if strategy != "selective":
            raise ValueError("continuous TopK supports selective only")
        if backend != "cutedsl":
            raise ValueError("backend must be 'cutedsl'")
        from ..experimental.attn_scores import _continuous_plan_factory

        options = dict(
            max_context_length=max_context_length,
            max_chunk_size=max_chunk_size,
            max_batch_size=max_batch_size,
            max_query_rows_per_request=max_query_rows_per_request,
            max_workers=max_workers,
            device=device,
            num_heads=num_heads,
            head_dim=head_dim,
            top_k=top_k,
            compression_ratio=compression_ratio,
            math_mode=math_mode,
            num_keys=num_keys,
        )
        options.update(
            qkv_dtype=qkv_dtype,
            logits_dtype=logits_dtype,
            weights_dtype=weights_dtype,
            model_config=model_config,
            publish_candidate_blocks=publish_candidate_blocks,
            candidate_capacity=candidate_capacity,
            deterministic=deterministic,
            sort=sort,
        )
        self._capacity_plan = _continuous_plan_factory("cutedsl")(**options)
        self._compression_ratio = compression_ratio
        self._backend = backend
        self._strategy = strategy

    @flashinfer_api
    def plan(
        self,
        qo_indptr: torch.Tensor,
        kv_indptr: torch.Tensor,
        *,
        num_query_rows: int | None = None,
        next_n: int | None = None,
        host_length_hints: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> None:
        """Stage packed original-token prefixes int32[B+1].

        For query i, visible keys end at
        floor((KV - Q + i + 1) / compression_ratio).
        Invalid prefixes set error bits 1, 2 or 4. Read ``error`` and
        ``repair_error`` outside capture. Planning supports capture after
        eager preparation.

        Parameters
        ----------
        qo_indptr : torch.Tensor
            CUDA int32 query offsets ``[B+1]`` in the packed query buffer.
        kv_indptr : torch.Tensor
            CUDA int32 KV offsets ``[B+1]`` in original tokens. Pack physical K
            by concatenating floor(KV length / ratio) keys per request.
        num_query_rows : int, optional
            Extent of the supplied Q storage. Defaults to ``max_chunk_size``.
            Capture a separate run for each supplied row count. The live query
            prefix may change on replay within that extent. Single-request token-only
            plans can limit K1–K3 to that extent. Packed plans launch each
            worker at its prepared per-request capacity.
        next_n : int, optional
            Assert that each request has exactly this many query rows.
        host_length_hints : tuple[torch.Tensor, torch.Tensor], optional
            ``(query_prefix, kv_bounds)`` as contiguous CPU int32 or int64
            tensors of shapes ``[B+1]`` and ``[B]``. The query prefix must fit
            the supplied Q extent, and each KV bound must lie in
            ``[0, max_context_length]``. Device violations set error bit 2.
            Omit when capturing ``plan`` in a CUDA graph.

        Returns
        -------
        None
        """
        return self._capacity_plan.plan(
            qo_indptr,
            kv_indptr,
            num_query_rows=num_query_rows,
            next_n=next_n,
            host_length_hints=host_length_hints,
        )

    @flashinfer_api
    def run(
        self,
        q: torch.Tensor,
        weights: torch.Tensor,
        k: torch.Tensor,
        *,
        k_scale: torch.Tensor,
        out: torch.Tensor | None = None,
        q_scale: torch.Tensor | None = None,
        candidate_blocks: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Select token TopK from continuous K storage.

        The batch owns a packed K pool. Full-domain scoring uses the current
        request's keys. Candidate consumption gathers keys from that request
        according to the supplied block table.

        Parameters
        ----------
        q : torch.Tensor
            Contiguous CUDA queries. FP8 and MXFP8 use E4M3FN ``[Q, H, D]``;
            MXFP4 uses packed uint8 ``[Q, H, D/2]``.
        weights : torch.Tensor
            CUDA head weights ``[Q, H]`` with the configured FP32 or BF16 dtype.
            FP32 weights are contiguous; BF16 rows may be padded.
        k : torch.Tensor
            Contiguous CUDA keys: E4M3FN ``[N, D]`` for FP8 and MXFP8, or
            packed uint8 ``[N, D/2]`` for MXFP4. Block-scaled storage has
            ``N`` divisible by 256; the plan specifies the live extent.
        k_scale : torch.Tensor
            Contiguous CUDA FP32 ``[N]`` scales for FP8, or UE8M0 uint8
            ``[N, 4]`` block scales for MXFP4 and MXFP8. K and its scales
            must be 16-byte aligned and prepared before capture.
        out : torch.Tensor, optional
            Contiguous CUDA int32 output buffer ``[Q, top_k]``.
        q_scale : torch.Tensor, optional
            Required for MXFP4 and MXFP8: contiguous CUDA int32 ``[Q, H]``
            or UE8M0 uint8 ``[Q, H, 4]`` block scales. Must be None for FP8.

        candidate_blocks : torch.Tensor, optional
            Required with ``candidate_capacity=2048``: contiguous CUDA int32
            ``[Q, 2048]`` block IDs, sorted and unique in each live prefix.
            Blocks contain eight keys. The prefix has
            ``min(ceil(visible_keys / 8), 2048)`` entries, includes the latest
            visible block, and is followed by INT32_MAX padding. Every live
            block must address physical K rows within its own request. Use the candidate buffer
            from ``input_buffers()`` or a buffer disjoint from plan storage and
            bound inputs. The caller must satisfy these device-value preconditions.
            K1 rejects invalid active rows with -1 output and sets repair_error
            bit 0x20, which remains set across layers until the next plan() call.
            A wrapper with ``publish_candidate_blocks=True`` produces this format.

        Returns
        -------
        torch.Tensor
            CUDA int32 ``[Q, top_k]`` request-local indices, padded with -1.
            Storage is shared across calls unless ``out`` is supplied.
        """
        return self._capacity_plan.run(
            q,
            weights,
            k,
            k_scale=k_scale,
            out=out,
            q_scale=q_scale,
            candidate_blocks=candidate_blocks,
        )

    def prepare_pool(self, k, *, k_scale):
        """Compile/capture a K/scale binding outside caller graph capture."""
        return self._capacity_plan.prepare_pool(k, k_scale=k_scale)

    def clear_pools(self):
        return self._capacity_plan.clear_pools()

    def input_buffers(self):
        """Stable Q/weight/prefix buffers, plus scales and candidate IDs when enabled."""
        return self._capacity_plan.input_buffers()

    @property
    def candidate_blocks(self):
        """Published int32[Q,2048] block IDs, sorted with INT32_MAX padding.

        Available after preparing a publisher pool. Blocks contain eight keys;
        the latest visible block is always included. Storage is shared across
        layers and graph replays, like the token TopK output.
        """
        return self._capacity_plan.candidate_blocks

    @property
    def candidate_valid_lens(self):
        """Live token counts in the published candidate domain, per query."""
        return self._capacity_plan.candidate_valid_lens

    @property
    def strategy(self):
        return self._strategy

    @property
    def math_mode(self):
        return self._capacity_plan.math_mode

    @property
    def compression_ratio(self):
        return self._compression_ratio

    @property
    def error(self):
        return self._capacity_plan.error

    @property
    def repair_error(self):
        return self._capacity_plan.repair_error

    @property
    def num_workers(self) -> int:
        """Number of request-scoring workspaces selected for this plan."""
        return self._capacity_plan.num_workers

    @property
    def physical_kv_indptr(self):
        """Read-only CUDA int32 offsets of length ``max_batch_size + 1``.

        After ``plan``, use ``[:B + 1]`` for the current step. The remaining
        entries repeat the total number of live physical K rows.
        """
        return self._capacity_plan.physical_kv_indptr

    @property
    def active_shape(self):
        return self._capacity_plan.active_shape


__all__ = ["FP8MQATopKWrapper"]
