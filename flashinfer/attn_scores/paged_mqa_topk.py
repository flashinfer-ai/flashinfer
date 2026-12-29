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
"""Paged selective MQA TopK for decode."""

from typing import Literal

import torch

from ..api_logging import flashinfer_experimental_api
from .mqa_topk import ThrowawayTopKSpec, _validate_spec


class FP8PagedMQATopKWrapper:
    """Selective TopK over a serving runtime's paged FP8 key pool.

    PrimsTS scores samples and candidates. The sampler gathers paged keys
    and sizes samples from live lengths. Selection and bounded recovery
    share the contiguous stage contract.

    The pool is contiguous uint8 ``[num_pages, page_size, 1, 132]``. Within
    each page the first ``page_size * 128`` bytes hold FP8 keys and the final
    ``page_size * 4`` bytes hold per-key FP32 scales. ``plan`` binds compressed
    per-request lengths and an int32 logical-to-physical page table; query t
    sees ``max(0, length - next_n + t + 1)`` keys. Output contains logical
    per-request key indices and -1 padding. Q is FP8 ``[B,next_n,H,128]`` and
    weights are ``[B,next_n,H]`` in the accumulation dtype.

    ``max_batch_size`` bounds the number of requests per ``plan``.
    ``max_chunk_size`` bounds the total query rows per plan, not the rows per
    request. ``plan`` rejects ``batch * next_n > max_chunk_size``. For example,
    Q1 decode with 32 requests needs ``max_batch_size >= 32`` and
    ``max_chunk_size >= 32``.

    Construct outside capture, plan once per step, and run once per layer,
    as with ``FP8MQATopKWrapper``.
    Both ``plan`` and ``run`` use raw tensor storage and reject tensors with
    the negative bit set. Resolve these views with ``torch.resolve_neg``
    before passing them to the wrapper.

    Kernel scheduling is selected internally from prepared capacity and device
    resources and stays fixed across shorter graph replays. The scorer, selector
    and recovery launch with programmatic dependent launch (PDL). Decode layers
    rely on PDL completion order: a kernel launched with programmatic dependent
    launch between two indexer layers must wait for its predecessor before it
    exits.

    The wrapper prepares one workspace of kernels and scratch per input
    shape. Its first run must be eager, outside capture; a capture may then
    bind further inputs of that shape, which share the workspace's scratch.
    Each workspace serves one caller graph: graphs of different batch shapes
    can share a wrapper, while two graphs of the same shapes need separate
    wrappers. Keep the wrapper and all bound tensors alive until those graphs
    are discarded. Calls sharing a workspace must be serialized. Valid
    lengths, live page indices and fast-mode weights are preconditions on
    every run and replay: ``seq_lens`` entries outside ``[0, max_keys]`` or
    live ``block_table`` entries outside ``[0, num_pages)`` are unchecked on
    device and may return out-of-range indices or trigger an illegal memory
    access that faults the CUDA context.

    Autotuning profiles at the configured key capacity and may hold up to six
    trial workspaces. A short first call uses a separate synthetic KV pool.
    The trial inputs and workspaces are discarded before serving.

    Input pointers are part of each prepared binding. The bindings of one
    workspace share its scratch, including recovery scratch (up to 64 MiB),
    so new input buffers add no device storage; eager-only bindings are
    released when any of their caller tensors is collected (or beyond a
    bounded count, oldest first) so they do not keep caller storage alive.
    To recapture a shape after discarding its graph, call ``clear_pools``
    and run it eagerly again.
    Workspace-owned output is shared by the bindings of one shape and
    overwritten by the next run or replay of any of them.

    Dropping a wrapper defers recovery scratch retirement until another
    recovery workspace is prepared or closed on that device. Explicit
    ``clear_pools`` synchronizes the device and must run outside graph capture.
    """

    is_experimental = True
    experimental_backends = frozenset({"primsts"})

    @flashinfer_experimental_api(feature="FP8PagedMQATopKWrapper")
    def __init__(
        self,
        *,
        max_context_length: int,
        max_chunk_size: int,
        max_batch_size: int,
        device: torch.device | str,
        num_heads: int,
        strategy: Literal["selective"] = "selective",
        backend: Literal["primsts"] = "primsts",
        head_dim: int = 128,
        top_k: int = 512,
        math_mode: str | None = None,
        acc_dtype: torch.dtype = torch.float32,
        uniform_query_weight: bool | None = None,
        compression_ratio: int = 1,
        qkv_dtype: Literal["fp8"] = "fp8",
        logits_dtype: torch.dtype = torch.float32,
        weights_dtype: torch.dtype = torch.float32,
        model_config: str | None = None,
        spec: ThrowawayTopKSpec | None = None,
        page_size: int = 64,
        deterministic: bool = False,
        sort: bool = False,
        return_topk_scores: bool = False,
    ) -> None:
        """Create a capacity-planned paged TopK wrapper on an SM10x GPU.

        Keywords follow ``FP8MQATopKWrapper``; ``page_size`` is decode-only.

        Parameters
        ----------
        strategy : {"selective"}, optional
            TopK strategy. Only ``"selective"`` is supported.
        backend : {"primsts"}, optional
            Candidate scorer backend. Decode supports ``"primsts"`` only.
        num_heads : int
            Number of query heads: 4, 8, 32 or 64.
        head_dim : int, optional
            Head dimension. Only 128 is supported.
        qkv_dtype : {"fp8"}, optional
            Q and K storage format. Only FP8 E4M3FN is supported.
        logits_dtype, weights_dtype : torch.dtype, optional
            Score and head-weight dtypes, both defaulting to ``torch.float32``.
            FP16 accumulation requires both to be ``torch.float16``, even
            when ``uniform_query_weight=True``.
        model_config : str, optional
            Model name that must agree with ``num_heads``, ``head_dim``,
            ``top_k`` and ``compression_ratio``. ``"Qwen3.8-Flash-Next"``
            automatically enables ``uniform_query_weight`` when omitted
            (keeping real key scales in FP32 mode); pass
            ``uniform_query_weight=False`` explicitly to keep the
            ``[B, next_n, H]`` head-weight tensor contract. Only explicitly
            named Qwen skips query rescaling and requires unit key scales in
            FP16 mode.
        max_context_length : int
            Positive context capacity in original tokens. The compressed-key
            capacity ``max_keys = max_context_length // compression_ratio``
            must be in [1, 1048576]. At compression ratio 4 this supports
            4,194,304 original tokens. Kernel tile alignment can impose a
            tighter limit when preparing a binding.
        max_chunk_size : int
            Positive capacity for total query rows per plan, ``B * next_n``;
            this is not a per-request bound.
        max_batch_size : int
            Maximum number of requests B per plan, from 1 to 256.
        device : torch.device or str
            CUDA device with compute capability 10.x.
        spec : ThrowawayTopKSpec, optional
            Limit sampled keys or K2 banks, or override the proposal margin.
            Paged decode rejects ``max_candidates`` because dispatch fixes
            its storage.
        page_size : int, optional
            Compressed keys per page: 32, 64 or 128. Default is 64.
        top_k : int, optional
            Number of selected keys per query: 512, 1024 or 2048.
            Default is 512.
        compression_ratio : int, optional
            Positive original-token to compressed-key ratio. Default is 1.
            ``plan`` lengths and page indices already use compressed keys.
        math_mode : {"relu_fast", "relu_strict", "native_fp16"}, optional
            Head-reduction arithmetic. None selects ``"relu_fast"`` with
            FP32 accumulation. FP16 accumulation defaults to ``"native_fp16"``
            and rejects any other mode.
            Fast mode requires finite weights that are zero or have magnitude
            at least ``2**-125``. ``"native_fp16"`` requires FP16 accumulation.
        acc_dtype : torch.dtype, optional
            Filter QK accumulation defaults to FP32. Opt in with
            ``acc_dtype=torch.float16`` and ``torch.float16`` for both
            ``weights_dtype`` and ``logits_dtype`` with FP8 inputs, head
            dimension 128, 4/8/32/64 heads, and ``top_k`` 512, 1024 or 2048.
            This supports ordinary unsorted, nondeterministic index selection
            without ``spec`` or tactic overrides.
            Generic Q must fill the E4M3FN range (448 / amax per head).
            The filter multiplies Q by ``2**-9`` in shared memory before MMA
            and multiplies the weights by 512, using the actual per-key scales.
            Only explicitly named Qwen skips the Q and weight rescaling and
            requires unit key scales. On the Qwen pooled path, the selector
            uses FP32 dot products to refine ties in the FP16 cutoff bin
            only; distinct FP16 scores can still reverse the FP32 ranking.
            FP16 intermediates must remain finite on every run and replay.
            These numerical preconditions are not checked at runtime.
        uniform_query_weight : bool, optional
            Apply one runtime scalar weight to every head after ReLU instead of
            reading a per-head weight tensor. Pass a Python float as
            ``weights`` in ``run`` or omit it to use ``1.0``.
            ``None`` (the default) enables this automatically for
            ``model_config="Qwen3.8-Flash-Next"`` and leaves other configs
            opt-in.
        deterministic : bool, optional
            Prefer smaller logical key indices when scores tie at the cutoff.
        sort : bool, optional
            Return selected indices in ascending order with padding last.
        return_topk_scores : bool, optional
            Return indices and corresponding scores in ``logits_dtype``.
            Padding and NaN scores are negative infinity. The workspace reuses
            the score buffer on subsequent runs and graph replays.

        Returns
        -------
        None
            Initialize the wrapper; call ``plan`` before ``run``.

        Notes
        -----
        Construct outside CUDA graph capture. Eagerly run each input shape
        before capturing it, use one wrapper per caller graph of a shape,
        and keep the wrapper and bound tensors alive until those graphs are
        discarded.
        """
        if strategy != "selective":
            raise ValueError("paged TopK supports selective only")
        if backend != "primsts":
            raise ValueError("paged TopK supports backend='primsts' only")
        if uniform_query_weight is not None and type(uniform_query_weight) is not bool:
            raise TypeError("uniform_query_weight must be bool or None")
        for name, value in (
            ("deterministic", deterministic),
            ("sort", sort),
            ("return_topk_scores", return_topk_scores),
        ):
            if type(value) is not bool:
                raise TypeError(f"{name} must be a bool")
        from ..experimental.attn_scores.paged_decode import PagedSelectiveTopK

        spec = _validate_spec(spec, top_k, paged=True)
        self._strategy = strategy
        self._impl = PagedSelectiveTopK(
            max_context_length=max_context_length,
            max_chunk_size=max_chunk_size,
            max_batch_size=max_batch_size,
            device=device,
            num_heads=num_heads,
            strategy=strategy,
            head_dim=head_dim,
            top_k=top_k,
            math_mode=math_mode,
            acc_dtype=acc_dtype,
            uniform_query_weight=uniform_query_weight,
            compression_ratio=compression_ratio,
            qkv_dtype=qkv_dtype,
            logits_dtype=logits_dtype,
            weights_dtype=weights_dtype,
            model_config=model_config,
            spec=spec,
            page_size=page_size,
            deterministic=deterministic,
            sort=sort,
            return_topk_scores=return_topk_scores,
        )

    @flashinfer_experimental_api(feature="FP8PagedMQATopKWrapper")
    def plan(
        self,
        seq_lens: torch.Tensor,
        block_table: torch.Tensor,
        *,
        next_n: int = 1,
    ) -> None:
        """Bind per-request compressed lengths and a logical page table.

        Parameters
        ----------
        seq_lens : torch.Tensor
            Contiguous CUDA int32 ``[B]`` compressed-key lengths on the
            wrapper's device, with 16-byte-aligned storage. Each live length
            must be in ``[0, max_keys]`` and may change between graph replays.
        block_table : torch.Tensor
            Contiguous, 16-byte-aligned CUDA int32 ``[B, P]`` on the same
            device. P must be at least ``ceil(max_keys / page_size)`` even
            for shorter live lengths. Entry ``[b, p]`` maps logical page p
            of request b to a physical page in ``kv_fused``. Entries used by
            live lengths must be in ``[0, num_pages)``.
        next_n : int, optional
            Query rows per request from 1 to 8, default 1. Require
            ``1 <= B <= max_batch_size`` and ``B * next_n <= max_chunk_size``.
            Row t of request b sees ``max(0, seq_lens[b] - next_n + t + 1)``
            keys.

        Returns
        -------
        None
            Bind the supplied storage without copying it. Keep both tensors
            alive for every run or graph replay using the plan, and unchanged
            from the step's first run to its last. The step's first run of
            each workspace publishes request metadata from these lengths, as
            METADATA/BALANCE launches or K1's inline request bounds, for
            every chain layout; its later runs skip that work and reuse it:
            plan again after changing either tensor.
            A capture records that publication with its first run of each
            workspace, so every replay reads the current lengths. Layers whose
            compressed lengths or page tables differ, for example under
            another ``compression_ratio``, use their own wrapper.
        """
        self._impl.plan(seq_lens, block_table, next_n=next_n)

    @flashinfer_experimental_api(feature="FP8PagedMQATopKWrapper")
    def run(
        self,
        q: torch.Tensor,
        weights: torch.Tensor | float | None = None,
        kv_fused: torch.Tensor | None = None,
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Select request-local key indices from the current paged inputs.

        Parameters
        ----------
        q : torch.Tensor
            Contiguous CUDA E4M3FN ``[B, next_n, num_heads, 128]`` queries.
        weights : torch.Tensor, float, or None
            Contiguous CUDA ``[B, next_n, num_heads]`` head weights when
            ``uniform_query_weight=False``: FP16 tensors for FP16 accumulation,
            FP32 tensors otherwise. With
            ``uniform_query_weight=True``, pass a finite Python float scalar
            applied to every head at runtime without recompiling. Omit this
            operand to use ``1.0``.
            Fast-mode weights must be finite and zero or at least ``2**-125``
            in magnitude. A scalar uniform weight is validated when passed;
            per-head weight tensors are not checked. No head-dimension
            normalization is applied. CUDA graphs retain the captured scalar.
        kv_fused : torch.Tensor
            Contiguous CUDA uint8 ``[num_pages, page_size, 1, 132]`` with at
            least one page. Each page contains ``page_size * 128`` E4M3FN
            key bytes followed by ``page_size * 4`` FP32 scale bytes, rather
            than an interleaved 132-byte record for each key. All input and
            output tensors must be on the wrapper's device and have
            16-byte-aligned storage. Input storage is read directly.
            With FP16 accumulation, only explicitly named Qwen requires unit
            key scales. Other models use the actual per-key scales.
        out : torch.Tensor, optional
            Contiguous CUDA int32 ``[B * next_n, top_k]``, 16-byte aligned
            and disjoint from q, weights, kv_fused, both plan tensors and
            workspace-owned storage other than this shape's own output.
            When provided, this exact tensor is returned. Otherwise the
            workspace owns the output: every run without ``out`` on that
            input shape returns the same tensor, which the next such run or
            replay overwrites, including the next layer's.

        Returns
        -------
        torch.Tensor or tuple[torch.Tensor, torch.Tensor]
            CUDA int32 ``[B * next_n, top_k]`` logical per-request key indices,
            with row ``b * next_n + t`` belonging to query t of request b.
            Rows with fewer visible keys are padded with -1. With
            ``return_topk_scores=True``, returns ``(indices, scores)``, where
            scores has the same shape and dtype ``logits_dtype``.

        Notes
        -----
        Call ``plan`` first. The first run of each input shape prepares its
        workspace and must be eager, outside capture. Keep the wrapper and all
        bound tensors alive until caller graphs are discarded.
        """
        return self._impl.run(q, weights, kv_fused, out=out)

    @flashinfer_experimental_api(feature="FP8PagedMQATopKWrapper")
    def clear_pools(self) -> None:
        """Synchronize and discard all prepared bindings and cached plans.

        Returns
        -------
        None
            Release prepared scratch and reset the last-workspace selection.
            The next run needs eager preparation.

        Notes
        -----
        Discard every graph using these bindings first. This method
        synchronizes the device, so call it outside all graph captures on
        that device. Calling it on a capturing stream raises RuntimeError.
        """
        self._impl.clear_pools()

    @property
    def strategy(self) -> str:
        return self._strategy

    @property
    def resolved_backend(self) -> str:
        """Backend fixed at construction; decode always resolves to PrimsTS."""
        return "primsts"

    @property
    def compression_ratio(self) -> int:
        return self._impl.compression_ratio

    # Construction-time capacities and selection; the workspaces depend on them.
    @property
    def device(self) -> torch.device:
        return self._impl.device

    @property
    def num_heads(self) -> int:
        return self._impl.num_heads

    @property
    def page_size(self) -> int:
        return self._impl.page_size

    @property
    def top_k(self) -> int:
        return self._impl.top_k

    @property
    def math_mode(self) -> str:
        return self._impl.math_mode

    @property
    def acc_dtype(self) -> torch.dtype:
        """QK accumulation type of the paged candidate filter."""
        return self._impl.acc_dtype

    @property
    def deterministic(self) -> bool:
        """Whether smaller indices win ties at the cutoff."""
        return self._impl.deterministic

    @property
    def sort(self) -> bool:
        """Whether the returned indices are in ascending order."""
        return self._impl.sort

    @property
    def return_topk_scores(self) -> bool:
        """Whether run returns a score for each selected index."""
        return self._impl.return_topk_scores

    @property
    def uniform_query_weight(self) -> bool:
        """Whether this wrapper uses uniform per-head runtime scalar weights."""
        return self._impl.uniform_query_weight

    @property
    def max_keys(self) -> int:
        return self._impl.max_keys

    @property
    def max_batch_size(self) -> int:
        return self._impl.max_batch_size

    @property
    def max_chunk_size(self) -> int:
        return self._impl.max_chunk_size

    # Decode benchmarks and diagnostics read this implementation state.
    @property
    def _last_workspace(self):
        return self._impl._last_workspace

    @property
    def _candidate_plans(self):
        return self._impl._candidate_plans

    @property
    def _global_pooled(self):
        return self._impl._global_pooled

    @property
    def _split_kv(self):
        return self._impl._split_kv
