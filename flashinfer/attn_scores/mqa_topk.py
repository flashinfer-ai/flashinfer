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

import math
import warnings
from dataclasses import dataclass
from typing import Any, Literal

import torch

from ..api_logging import (
    experimental_auto_backends_allowed,
    flashinfer_experimental_api,
    require_experimental_auto_backends,
)


@dataclass(frozen=True, kw_only=True)
class ThrowawayTopKSpec:
    """Optional controls for experimental PrimsTS FP8 TopK.

    Each ``None`` retains the adaptive policy. K4 recomputes rows with too
    few candidates or an overflow, so these controls do not relax exactness.

    Parameters
    ----------
    max_samples : int, optional
        Maximum K1 draws per query. Draws grow with visible keys up to
        this cap, rounded down to a power of two. The usual prefill
        ceiling is 1024, with model-specific exceptions. Paged decode
        grows to 8192. Supported caps are 128 to 8192 for prefill and
        512 to 8192 for decode. A higher cap can improve the threshold
        estimate at the cost of sampling time and workspace.
    sample_rank_sigma : float, optional
        Positive safety margin for the proposal rank, typically 4.5 to
        6.0. Explicit values below 4.5 are honored. With S draws over R
        visible keys, K1 uses ``mu = top_k * S / max(1, R)`` and clamps
        ``floor(mu + sigma * sqrt(mu)) + 1`` to [1, S]. Larger margins
        generally admit more candidates, reducing underfill at the cost
        of greater overflow risk.
    max_candidates : int, optional
        K2 records reserved per prefill query, excluding headers. With
        four heads and ``top_k=512``, typical capacities range from 4096
        to 16384 records. Long rows commonly use 9216 with static splits
        or 16384 with balanced scheduling. The capacity must be a multiple
        of 8, at least ``top_k`` and compatible with the selected layout.
        Larger arenas cost more space and reduce overflow. A private
        segment can still overflow while other segments have room.
        Paged decode fixes its layout and rejects this override.
    max_num_banks : int, optional
        Positive limit on independent K2 candidate segments per query
        row. Globally pooled decode uses one bank. With one bank per
        writer warp, a single KV split uses four banks and two splits
        use eight. For automatic prefill, the host counts four banks per
        scheduled piece and checks the busiest query tile (up to 16
        banks). A smaller cap excludes tactics. It does not shrink the
        selected layout's reserved storage.
    """

    max_samples: int | None = None
    sample_rank_sigma: float | None = None
    max_candidates: int | None = None
    max_num_banks: int | None = None

    @property
    def _sample_limit(self):
        if self.max_samples is None:
            return None
        return 1 << (self.max_samples.bit_length() - 1)

    @property
    def _key(self):
        return (
            self.max_samples,
            self.sample_rank_sigma,
            self.max_candidates,
            self.max_num_banks,
        )


def _validate_spec(spec, top_k, *, paged=False):
    if spec is None:
        return None
    if not isinstance(spec, ThrowawayTopKSpec):
        raise TypeError("spec must be a ThrowawayTopKSpec or None")
    if spec == ThrowawayTopKSpec():
        return None
    samples, sigma, capacity, banks = spec._key
    if banks is not None and (type(banks) is not int or banks < 1):
        raise ValueError("max_num_banks must be a positive integer")
    minimum = 512 if paged else 128
    if samples is not None and (
        type(samples) is not int or not minimum <= samples <= 8192
    ):
        raise ValueError(f"max_samples must be an integer in [{minimum}, 8192]")
    # Even a one-key row must fit the signed conversion before rank clamping.
    max_mu = 8192 * max(1, top_k)
    if sigma is not None and not (
        type(sigma) in (float, int)
        and sigma >= 2**-126
        and sigma < (2**31 - max_mu - 256) / math.sqrt(max_mu)
    ):
        raise ValueError(
            "sample_rank_sigma must be positive and fit the FP32 rank calculation"
        )
    if capacity is not None:
        if paged:
            raise ValueError("max_candidates is unsupported for paged decode")
        if type(capacity) is not int or capacity < top_k:
            raise ValueError("max_candidates must be an integer at least top_k")
        # Four banks at minimum, with pair-aligned records in each bank.
        if capacity % 8:
            raise ValueError(
                "max_candidates must be a multiple of 8 for aligned segments"
            )
    return spec


class FP8MQATopKWrapper:
    """Experimental selective TopK for packed prefill with continuous K storage.

    Pack Q and K by request. Plan once per step and reuse the wrapper across
    layers with the same configuration and request layout.
    KV lengths count tokens before compression. K's row count is the storage
    extent; plan's prefixes describe live tokens before compression. Use
    capacity-sized K storage, ``max_batch_size * (max_context_length //
    compression_ratio)`` physical rows: each distinct row count builds and
    keeps an engine until ``clear_pools`` is called. Pad MXFP4 and MXFP8
    storage to a multiple of 256 rows.

    ``max_chunk_size`` bounds total Q rows. Batched prefill schedules query
    tiles on the caller's stream.

    The default backend is ``"cutedsl"``. ``backend="primsts"`` selects the
    PrimsTS candidate scorer with the shared sampling, selection and recovery
    stages. It supports FP8 prefill of one request or of packed requests with
    FP32 scales, weights and logits, and head dimension 128, including
    ``deterministic``, ``sort`` and ``return_topk_scores``. Candidate-block
    publication and consumption use cutedsl.
    With FP8 inputs, FP16 weights and FP16 logits, opt in
    to FP16 filter accumulation with ``acc_dtype=torch.float16``. Generic Q
    must fill the E4M3FN range (448 / amax); no range check is performed.
    An unsupported PrimsTS input contract uses cutedsl when supported there.
    Construction raises if neither backend supports the contract.
    ``resolved_backend`` reports the serving backend, including PrimsTS
    input-contract fallback and lazy auto resolution.
    Capture before eager tuning freezes the prepared legal fallback; tuning
    later does not update that graph. Recapture to use the selected chain.

    Model selection uses head count, head dimension, TopK and compression ratio.
    Kimi-K3.1-Pro and GLM-5.3 share a policy. Explicit Qwen selection on
    CuTeDSL requires weights equal to ``1/sqrt(128)`` rounded to the planned
    dtype and unit K scales for FP8. With FP32 accumulation, PrimsTS uses a
    runtime scalar (default ``1.0``) and retains K scales. Head arithmetic
    and logits precision are independent. ``logits_dtype`` defines score
    ordering, including ties.

    ``run`` returns shared int32 token indices local to each request, padded
    with -1. ``deterministic=True`` favors smaller indices at the cutoff.
    NaNs rank with -inf. ``sort=True`` orders the selected indices by token
    index. Both flags default to False. DS-V4.1-Flash can also publish or
    consume request-local candidate blocks.

    Parameters
    ----------
    max_context_length : int
        Maximum original KV tokens per request, including the current queries.
    max_chunk_size : int
        Maximum total query rows per step. It must be a positive multiple of
        the row alignment, ``max(256 // num_heads, 8 if num_heads == 32 else 1)``
        rows; ``plan`` takes the live row count.
    max_batch_size : int
        Maximum number of requests in a step.
    device : torch.device or str
        CUDA device that owns the plan.
    num_heads : int
        Number of indexer heads (4, 32 or 64; ``"primsts"`` also accepts 8).
    strategy : str
        Scoring strategy, currently ``"selective"``.
    backend : {"auto", "cutedsl", "primsts", "specialized"}, optional
        Kernel backend, default ``"cutedsl"``. ``"specialized"`` serves SM103
        full prefill. With ``FLASHINFER_ALLOW_EXPERIMENTAL_AUTO_BACKENDS=1``,
        ``"auto"`` prefers PrimsTS for single-request H4 FP16 accumulation
        within its capacity limits, with default index-only output. Named
        Qwen requires ``uniform_query_weight=True`` for this route; otherwise
        auto preserves the tensor-weight contract. Other auto requests use
        cutedsl or specialized as described below. Explicit
        ``"primsts"`` supports H4/H8/H32/H64,
        contiguous FP8 keys with FP32 key scales, TopK 512/1024/2048, FP32
        weights and logits with ``relu_fast`` or ``relu_strict`` arithmetic,
        and FP16 weights and logits with ``acc_dtype=torch.float16``
        (``native_fp16``).
        PrimsTS accepts up to 8,192 query rows and 1,048,576 compressed keys,
        the same key limit as paged decode. Larger capacities raise.
        Unsupported head, dtype or math contracts
        fall back to cutedsl when supported there; construction raises if
        neither backend supports the contract.
    head_dim : int
        Width of each head (128).
    top_k : int
        Selected token count per row (512, 1024 or 2048).
    math_mode : str, optional
        Head reduction mode. With FP32 accumulation, the default depends on
        the Q/K encoding and candidate options. FP16 accumulation defaults to
        ``"native_fp16"`` and rejects any other mode.
    acc_dtype : torch.dtype
        QK dot accumulation type in the filter (``torch.float32`` or
        ``torch.float16``). ``torch.float16`` requires FP8 inputs, FP16 logits
        (plus ``weights_dtype=torch.float16`` on ``backend="primsts"``; CuTeDSL
        also accepts FP32 or BF16 weights), and H4 (``top_k=512``, 1024 or 2048), H32
        (``top_k=2048`` or 512) or H64 (``top_k=2048``). PrimsTS also supports
        H8 with ``top_k=512`` or 2048 and serves FP16 across all H64 context
        lengths. On CuTeDSL, the dense H64 route with at most ``32 * top_k``
        keys keeps FP32 dots.
    compression_ratio : int
        Original tokens per physical key.
    num_keys : int, optional
        Fixed row count of the packed physical K pool when supplied.
    qkv_dtype : str
        Q/K encoding: ``"fp8"``, ``"mxfp8"`` or ``"mxfp4"``.
    logits_dtype : torch.dtype
        Score ranking precision (FP32, FP16 or BF16).
    uniform_query_weight : bool, optional
        With the PrimsTS FP8 backend, apply one runtime scalar weight to every
        head after ReLU instead of reading a per-head weight tensor. Pass a
        Python float as ``weights`` in ``run`` or ``run_scaled``, or omit
        ``weights`` to use ``1.0``. ``None`` (the default) enables this
        automatically for ``model_config="Qwen3.8-Flash-Next"`` when resolved
        to PrimsTS (keeping real key scales in FP32 accumulation) and leaves
        other configs opt-in. Only explicitly named Qwen with native FP16
        accumulation requires unit key scales; it does not rescale Q. Pass
        ``False`` explicitly to keep the ``[Q, H]`` head-weight tensor
        contract (including ``input_buffers()["weights"]``) for
        ``model_config="Qwen3.8-Flash-Next"`` on PrimsTS.
    weights_dtype : torch.dtype
        Head-weight storage dtype (FP32 or BF16 for FP32 accumulation).
        With ``acc_dtype=torch.float16``, ``backend="primsts"`` requires
        ``torch.float16`` (even when passing a scalar or ``None`` with
        ``uniform_query_weight=True``), while ``backend="cutedsl"`` accepts
        FP32, BF16, or FP16.
    model_config : str, optional
        Model policy matching the head geometry, TopK and compression ratio.
    publish_candidate_blocks : bool
        Publish up to 2048 block IDs per query.
    spec : ThrowawayTopKSpec, optional
        Sampling and candidate storage controls for ``backend="primsts"``
        with continuous FP8 keys. For example, ``ThrowawayTopKSpec(
        max_samples=1024, sample_rank_sigma=6.0, max_candidates=16384)``.
    candidate_capacity : int
        Set to 2048 to consume a candidate block table, or zero to disable it.
    deterministic : bool
        Prefer smaller indices at the cutoff when scores tie.
    sort : bool
        Return the selected indices in ascending order.
    return_topk_scores : bool
        Return a pair of indices and corresponding logits in ``logits_dtype``.
        The score buffer is reused on each run. Padding and NaNs have score negative infinity.
        PrimsTS K3 returns K2 record scores for resolved rows, and SelectedScores
        recomputes pending rows (short, underflow, overflow, or recovered by K4).
        Scores within each row come from one path, and scores across paths can differ by about one ulp.

    Notes
    -----
    The first eager ``run`` of each layer's K/scale binding prepares it
    (compiles and warms its engine); later runs and captures reuse it. Run each
    K binding once eagerly before graph capture.
    Serialize calls on each wrapper and retain its inputs and wrapper for the
    lifetime of the graph. Avoid ``plan``, ``clear_pools`` and a ``run`` that
    binds new K storage while another thread performs global capture.

    Outside the FP16 route, ``backend="auto"`` preserves the following
    common contract: the "specialized" backend's narrower numerical
    contract (unit ``k_scale``, positive per-row-constant ``weights``) is
    verified on every eager call, and a violating eager call falls back to
    "cutedsl" (when the configuration permits) instead of raising. Because
    those value checks cannot make host decisions inside a captured graph,
    auto REFUSES to capture a specialized run unless the wrapper was
    constructed with ``declare_specialized_contract=True`` — the caller's
    documented assertion that every graph's ``weights``/``k_scale`` satisfy
    the specialized contract for the graphs' lifetime. Declared captures
    still record device-side checks: a replay whose live values break the
    declaration returns all ``-1`` rows and sets ``repair_error`` bit 16
    rather than a selection computed from stale values.

    auto resolves to specialized only inside the region where it was
    measured against cutedsl on GB300 (SM103) and was faster in every lens
    (eager completed call, device time, CUDA-graph replay alone and back to
    back): CUDA 13.0 or 13.3 with the torch build and the JIT compiler on
    the same release, full prefill with ``max_batch_size`` up to 8, a
    supplied query extent (``num_query_rows``, else ``max_chunk_size``) up to
    16384 rows, and prepared key pools up to 2**20 keys. This is a measured
    policy, not a universal latency guarantee. Outside that region,
    including on the other validated toolkits and on mixed torch/compiler
    releases, auto uses cutedsl when cutedsl can serve the configuration,
    with the caller's arguments unchanged, and that resolution stays cutedsl
    on later replans. The region is decided from host metadata before any
    specialized plan storage is allocated, so a plan that goes to cutedsl
    costs no specialized memory. Explicit ``backend="specialized"`` is not
    bounded by this region.

    With ``acc_dtype=torch.float16``, standard 448 / amax callers rescale each Q
    tile by ``2**-9`` in shared memory (rounded to E4M3FN) and apply the 512
    factor to weights so partial sums stay within FP16; Q should fill the E4M3FN
    range because values with ``|q| < 8`` round to integers. Exception:
    ``model_config="Qwen3.8-Flash-Next"`` uses unit-scale FP8 inputs
    (``k_scale=1``) and a scalar weight, skips the ``2**-9`` Q
    rescale, and therefore requires raw ``Q . K`` dot products and partial sums
    to stay within FP16 range (``<= 65504``).

    See ``flashinfer/experimental/attn_scores/README.md`` for numerical
    contracts, candidate layouts and workspace sizing.
    """

    is_experimental = True
    experimental_backends = frozenset({"primsts"})

    @flashinfer_experimental_api(feature="FP8MQATopKWrapper")
    def __init__(
        self,
        *,
        max_context_length: int,
        max_chunk_size: int,
        max_batch_size: int,
        device: torch.device | str,
        num_heads: int,
        strategy: Literal["selective"] = "selective",
        backend: Literal["auto", "cutedsl", "primsts", "specialized"] = "cutedsl",
        head_dim: int = 128,
        top_k: int = 512,
        math_mode: str | None = None,
        acc_dtype: torch.dtype = torch.float32,
        uniform_query_weight: bool | None = None,
        compression_ratio: int = 1,
        num_keys: int | None = None,
        qkv_dtype: Literal["fp8", "mxfp8", "mxfp4"] = "fp8",
        logits_dtype: torch.dtype = torch.float32,
        weights_dtype: torch.dtype = torch.float32,
        model_config: str | None = None,
        publish_candidate_blocks: bool = False,
        spec: ThrowawayTopKSpec | None = None,
        candidate_capacity: int = 0,
        deterministic: bool = False,
        sort: bool = False,
        return_topk_scores: bool = False,
        declare_specialized_contract: bool = False,
    ) -> None:
        if strategy != "selective":
            raise ValueError("continuous TopK supports selective only")
        if backend not in ("auto", "cutedsl", "primsts", "specialized"):
            raise ValueError(
                "backend must be 'auto', 'cutedsl', 'primsts' or 'specialized'"
            )
        if declare_specialized_contract and backend in ("cutedsl", "primsts"):
            raise ValueError(
                "declare_specialized_contract applies to backend='auto' "
                "(and is implicit for backend='specialized')"
            )
        if uniform_query_weight is not None and type(uniform_query_weight) is not bool:
            raise TypeError("uniform_query_weight must be bool or None")

        spec = _validate_spec(spec, top_k)
        if spec is not None and (
            backend != "primsts" or candidate_capacity or publish_candidate_blocks
        ):
            raise ValueError(
                "spec requires backend='primsts' with continuous token TopK"
            )

        if acc_dtype == torch.float16:
            from ..experimental.attn_scores._selective_math_policy import (
                resolve_acc_math_mode,
            )

            math_mode = resolve_acc_math_mode(
                acc_dtype, math_mode, weights_dtype, backend=backend
            )

        options = dict(
            max_context_length=max_context_length,
            max_chunk_size=max_chunk_size,
            max_batch_size=max_batch_size,
            device=device,
            num_heads=num_heads,
            head_dim=head_dim,
            top_k=top_k,
            compression_ratio=compression_ratio,
            math_mode=math_mode,
            acc_dtype=acc_dtype,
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
            return_topk_scores=return_topk_scores,
        )
        auto_primsts = False
        if (
            backend == "auto"
            and acc_dtype == torch.float16
            and experimental_auto_backends_allowed()
            and not declare_specialized_contract
            and (model_config != "Qwen3.8-Flash-Next" or uniform_query_weight is True)
        ):
            from ..experimental.attn_scores._selective_math_policy import (
                prefer_fp16_prefill,
            )

            if prefer_fp16_prefill(options):
                require_experimental_auto_backends("FP8MQATopKWrapper -> primsts")
                backend = "primsts"
                auto_primsts = True
        if uniform_query_weight and backend != "primsts":
            raise ValueError("uniform_query_weight requires backend='primsts'")
        self._capacity_plan: Any
        if backend == "specialized":
            # Agent-generated SM103 kernel for aligned full prefill
            # (qo/kv_indptr of shape [B + 1]). Inherits the functional
            # entry's validated-toolkit refusal semantics. See
            # flashinfer/attn_scores/mqa_topk_specialized.py for the
            # validated contract and restrictions.
            from .mqa_topk_specialized import SpecializedTopKPlan

            self._capacity_plan = SpecializedTopKPlan(**options)
        elif backend == "auto":
            # "auto" is purely a router over the named backends (cutedsl,
            # specialized): it prefers "specialized" when the static
            # configuration and toolkit allow, demotes to "cutedsl" on the
            # first rejected prepare/plan (replaying prepared bindings),
            # falls back to "cutedsl" when an eager run supplies values
            # outside the specialized numerical contract, and refuses to
            # CAPTURE the specialized backend unless the caller declared
            # that contract (see _AutoTopKPlan).
            self._capacity_plan = _AutoTopKPlan(
                options, declared_contract=declare_specialized_contract
            )
        else:
            from ..experimental.attn_scores import _continuous_plan_factory

            options["uniform_query_weight"] = uniform_query_weight
            if spec is not None:
                options["spec"] = spec
            self._capacity_plan = _continuous_plan_factory(backend)(
                **options, backend=backend
            )
            if backend == "primsts" and self._capacity_plan._backend == "primsts":
                from ..api_logging import warn_experimental_backend_once

                warn_experimental_backend_once(
                    "FP8MQATopKWrapper", backend, automatic=auto_primsts
                )
        self._uniform_query_weight = bool(
            getattr(self._capacity_plan, "_uniform_query_weight", False)
        )
        self._compression_ratio = compression_ratio
        self._qkv_dtype = qkv_dtype
        self._deterministic = deterministic
        self._sort = sort
        self._return_topk_scores = return_topk_scores
        self._backend = backend
        self._strategy = strategy

    @property
    def resolved_backend(self) -> str:
        """The serving backend, including explicit PrimsTS fallback and lazy auto."""
        if self._backend == "auto":
            return self._capacity_plan.resolved_backend
        if self._backend == "primsts":
            return self._capacity_plan._backend
        return self._backend

    @flashinfer_experimental_api(feature="FP8MQATopKWrapper")
    def plan(
        self,
        qo_indptr: torch.Tensor,
        kv_indptr: torch.Tensor,
        *,
        num_query_rows: int | None = None,
        next_n: int | None = None,
        host_length_hints: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> None:
        """Read packed original-token prefixes int32[B+1] in place.

        Specialized (including auto resolved to specialized) takes a pair of
        CUDA int32 ``[B+1]`` prefixes for full prefill, with equal Q and KV
        lengths per request and 256-token-aligned KV starts. Plan eagerly;
        ``host_length_hints`` is unsupported. Discard graphs using the old
        specialized plan before replanning: replacing its metadata and scratch
        invalidates addresses recorded by those graphs. Capture a new run
        after eager preparation of the new plan.

        The error-bit and capturable-plan details below describe cutedsl
        (including auto resolved to cutedsl).

        For query i, visible keys end at
        floor((KV - Q + i + 1) / compression_ratio).
        Invalid prefixes set error bits 1, 2 or 4. Total-capacity bit 4 is
        checked when a layer runs with its bound K and stays set for the step.
        Read ``error`` and ``repair_error`` outside capture. Planning supports
        capture after eager preparation. Keep prefixes alive and unchanged
        until the step's last run. For graph replay, update their values in
        place at the captured addresses.

        The ``"cutedsl"`` backend stages prefixes shorter than
        ``max_batch_size + 1`` entries. Both selective backends stage the pair
        if either prefix is a lazy-negative view. Such a view must not alias
        its own staging buffer from ``input_buffers()``.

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
            plans can limit K1–K3 to that extent. Batched CTAs use device
            prefixes to map each active query tile to its KV windows.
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

    @flashinfer_experimental_api(feature="FP8MQATopKWrapper")
    def plan_ranges(
        self,
        starts: torch.Tensor,
        ends: torch.Tensor,
        *,
        qo_indptr: torch.Tensor | None = None,
        physical_kv_indptr: torch.Tensor | None = None,
    ) -> None:
        """Plan from packed physical key intervals [start, end), after compression.

        Call once per step before running the layers. Warm up this method before
        capture and retain the range and prefix tensors at their captured addresses.
        Invalid bounds set ``error`` and deactivate the step.

        Parameters
        ----------
        starts : torch.Tensor
            Contiguous CUDA int32 [Q]. Each live row starts at its request's
            offset in the packed physical K pool.
        ends : torch.Tensor
            Contiguous CUDA int32 [Q]. Exclusive causal end for each live row.
            Rows past the live query prefix are ignored.
        qo_indptr : torch.Tensor, optional
            Packed CUDA int32 query offsets [B+1]. Supply both prefixes for a batch.
        physical_kv_indptr : torch.Tensor, optional
            Packed CUDA int32 key offsets [B+1], counted after compression.
            Omitting both prefixes describes a single request, even for empty
            intervals. Two prefixes containing only zero describe zero requests.

        Returns
        -------
        None
            Updates step metadata for subsequent layer calls.
        """
        return self._capacity_plan.plan_ranges(
            starts, ends, qo_indptr=qo_indptr, physical_kv_indptr=physical_kv_indptr
        )

    @flashinfer_experimental_api(feature="FP8MQATopKWrapper")
    def run(
        self,
        q: torch.Tensor,
        weights: torch.Tensor | float | None = None,
        k: torch.Tensor | None = None,
        *,
        k_scale: torch.Tensor,
        out: torch.Tensor | None = None,
        q_scale: torch.Tensor | None = None,
        candidate_blocks: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Select token TopK from continuous K storage.

        Positional order is ``(q, weights, k)``. For ``(q, kv, weights)``,
        use ``run_scaled``. The pair ``(k, k_scale)`` corresponds to the scaled KV input of dense MQA.
        The batch owns a packed K pool. Full-domain scoring uses the current
        request's keys. Candidate consumption gathers keys from that request
        according to the supplied block table.

        Parameters
        ----------
        q : torch.Tensor
            Contiguous CUDA queries. FP8 and MXFP8 use E4M3FN ``[Q, H, D]``;
            MXFP4 uses packed int8 or uint8 ``[Q, H, D/2]``.
        weights : torch.Tensor, float, or None
            CUDA head weights ``[Q, H]`` with the configured dtype when
            ``uniform_query_weight=False``. On ``backend="primsts"``, FP16
            accumulation accepts only FP16 weight tensors; ``backend="cutedsl"``
            accepts FP32, BF16, or FP16. FP32 weights are contiguous and BF16
            rows may be padded. With
            ``uniform_query_weight=True``, pass a finite Python float scalar
            applied to every head at runtime without
            recompiling, or omit this operand to use ``1.0``.
            No head-dimension normalization is applied. CUDA graphs retain the
            captured scalar.
        k : torch.Tensor
            Contiguous CUDA keys: E4M3FN ``[N, D]`` for FP8 and MXFP8, or
            packed int8 or uint8 ``[N, D/2]`` for MXFP4. Block-scaled storage has
            ``N`` divisible by 256; the plan specifies the live extent.
        k_scale : torch.Tensor
            Contiguous CUDA FP32 ``[N]`` scales for FP8, or UE8M0 uint8
            ``[N, 4]`` block scales for MXFP4 and MXFP8. K and its scales
            must be 16-byte aligned. The first eager run of each K/scale
            binding prepares it, and each distinct row count prepares its own
            binding; run each binding once eagerly before capturing it. Block
            scales can also be packed into contiguous int32 ``[N]``.
        out : torch.Tensor, optional
            Contiguous CUDA int32 output buffer ``[Q, top_k]``. When ``Q``
            equals ``max_chunk_size`` and ``out`` is 16-byte aligned, a
            single-request token TopK plan writes it directly, avoiding a
            copy. Otherwise, including packed and candidate-block plans, the
            shared result is copied into it.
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
            The consumer rejects invalid active rows with -1 output and sets repair_error
            bit 0x20, which remains set across layers until the next plan() call.
            A wrapper with ``publish_candidate_blocks=True`` produces this format.

        Returns
        -------
        torch.Tensor or tuple of torch.Tensor
            CUDA int32 ``[Q, top_k]`` request-local indices, padded with -1.
            Index storage is shared across calls unless ``out`` is supplied.
            With ``return_topk_scores=True``, returns ``(indices, scores)`` in
            matching order. Scores have shape ``[Q, top_k]`` and dtype
            ``logits_dtype``. Padding and NaNs have score negative infinity.
            Clone the scores to retain them across calls.
        """
        return self._run(q, weights, k, k_scale, q_scale, out, candidate_blocks)

    def _run(self, q, weights, k, k_scale, q_scale, out, candidate_blocks):
        if not self._uniform_query_weight and isinstance(weights, (int, float)):
            raise ValueError("scalar weights require uniform_query_weight=True")
        k, k_scale = self._unpack_kv(k, k_scale)
        if not isinstance(q, torch.Tensor):
            raise TypeError("Q must be a tensor")
        if self._qkv_dtype == "mxfp4" and q.dtype == torch.int8:
            q = q.view(torch.uint8)
        return self._capacity_plan.run(
            q,
            weights,
            k,
            k_scale=k_scale,
            out=out,
            q_scale=q_scale,
            candidate_blocks=candidate_blocks,
        )

    def _unpack_kv(self, kv, k_scale=None):
        if isinstance(kv, tuple):
            if len(kv) != 2 or k_scale is not None:
                raise ValueError("pass (k, k_scale) or k with keyword k_scale")
            kv, k_scale = kv
        if not isinstance(kv, torch.Tensor) or not isinstance(k_scale, torch.Tensor):
            raise TypeError("K and k_scale must be tensors")
        if self._qkv_dtype == "mxfp4" and kv.dtype == torch.int8:
            kv = kv.view(torch.uint8)
        if self._qkv_dtype != "fp8" and k_scale.dtype == torch.int32:
            if k_scale.shape != kv.shape[:1] or not k_scale.is_contiguous():
                raise ValueError("packed K scales must be contiguous int32 [N]")
            k_scale = k_scale.unsqueeze(-1).view(torch.uint8)
        return kv, k_scale

    @flashinfer_experimental_api(feature="FP8MQATopKWrapper")
    def run_scaled(
        self,
        q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        kv: tuple[torch.Tensor, torch.Tensor],
        weights: torch.Tensor | float | None = None,
        *,
        out: torch.Tensor | None = None,
        candidate_blocks: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run in DeepGEMM order ``(q, kv, weights)`` after planning the step.

        Parameters
        ----------
        q : torch.Tensor or tuple of torch.Tensor
            FP8 query tensor with its scale folded into the weights, or an MX
            (query, block scale) pair with the layouts described in ``run``.
        kv : tuple of torch.Tensor
            Continuous (key, key scale) pair; ``k`` and ``k_scale`` follow
            ``run``, including eager preparation before capture.
        weights : torch.Tensor, float, or None
            Head weights [Q, H] in the configured dtype when
            ``uniform_query_weight=False``. With ``uniform_query_weight=True``,
            pass a finite Python float scalar applied to every head at runtime
            without recompiling, or omit this operand to use ``1.0``. CUDA graphs
            retain the captured scalar.
        out : torch.Tensor, optional
            Contiguous CUDA int32 [Q, top_k] destination, written as in
            ``run``.
        candidate_blocks : torch.Tensor, optional
            Request-local block table [Q, 2048] for a candidate consumer.

        Returns
        -------
        torch.Tensor or tuple of torch.Tensor
            As in ``run``, returns indices or the pair ``(indices, scores)``.
        """
        q_scale = None
        if isinstance(q, tuple):
            if len(q) != 2 or not isinstance(q[1], torch.Tensor):
                raise ValueError("scaled Q must be a (q, q_scale) tensor pair")
            q, q_scale = q
        return self._run(q, weights, kv, None, q_scale, out, candidate_blocks)

    @flashinfer_experimental_api(feature="FP8MQATopKWrapper")
    def prepare_pool(
        self,
        k: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        *,
        k_scale: torch.Tensor | None = None,
    ) -> None:
        """Bind a K/scale pool before its first run.

        For explicit cutedsl and PrimsTS, the first eager ``run`` also binds
        the pool, and explicit preparation is deprecated. The specialized
        and auto backends use this method to prepare the binding contract.

        Parameters
        ----------
        k : torch.Tensor or tuple of torch.Tensor
            Continuous keys or a (key, key scale) pair in the format of ``run``.
            Each distinct row count prepares its own binding.
        k_scale : torch.Tensor, optional
            Required when passing the keys alone. MX scales accept uint8 [N, 4]
            or contiguous packed int32 [N].

        Returns
        -------
        None
            Retains the binding until the pools are cleared. A bound pool can
            be captured without an eager run.
        """
        if self._backend in ("cutedsl", "primsts"):
            warnings.warn(
                "FP8MQATopKWrapper.prepare_pool() is deprecated: the first eager "
                "run of each K/scale binding binds it. Scheduled for removal in a "
                "future release.",
                DeprecationWarning,
                stacklevel=2,
            )
        k, k_scale = self._unpack_kv(k, k_scale)
        self._capacity_plan.prepare_pool(k, k_scale=k_scale)

    @flashinfer_experimental_api(feature="FP8MQATopKWrapper")
    def clear_pools(self) -> None:
        """Synchronize and release pool bindings after discarding their graphs."""
        return self._capacity_plan.clear_pools()

    def input_buffers(self) -> dict[str, torch.Tensor]:
        """Return stable Q, weight, staged prefix and optional scale and ID buffers.

        When ``plan`` reads the caller's prefixes in place, the staged prefix
        buffers do not hold them.

        After the first eager ``plan_ranges`` call, fetch this dictionary again
        for the ``starts`` and ``ends`` staging buffers. Write directly to their
        active slices for subsequent range plans. The dictionary omits
        ``"weights"`` when ``uniform_query_weight=True``.
        """
        return self._capacity_plan.input_buffers()

    @property
    def candidate_blocks(self) -> torch.Tensor:
        """Published int32[Q,2048] block IDs, sorted with INT32_MAX padding.

        Available after a publisher run. Blocks contain eight keys;
        the latest visible block is always included. Storage is shared across
        layers and graph replays, like the token TopK output.
        """
        return self._capacity_plan.candidate_blocks

    @property
    def candidate_valid_lens(self) -> torch.Tensor:
        """Live token counts in the published candidate domain, per query."""
        return self._capacity_plan.candidate_valid_lens

    @property
    def top_k(self) -> int:
        return self._capacity_plan.top_k

    @property
    def deterministic(self) -> bool:
        return self._deterministic

    @property
    def sort(self) -> bool:
        return self._sort

    @property
    def return_topk_scores(self) -> bool:
        """Whether run returns a score for each selected index."""
        return self._return_topk_scores

    @property
    def uniform_query_weight(self) -> bool:
        """Whether this wrapper uses uniform per-head runtime scalar weights."""
        return self._uniform_query_weight

    @property
    def strategy(self) -> str:
        return self._strategy

    @property
    def math_mode(self) -> str:
        return self._capacity_plan.math_mode

    @property
    def acc_dtype(self) -> torch.dtype:
        """The requested QK accumulation type. On CuTeDSL, an H64 wrapper whose
        K buffer holds at most ``32 * top_k`` keys accumulates in FP32 regardless."""
        return self._capacity_plan.acc_dtype

    @property
    def compression_ratio(self) -> int:
        return self._compression_ratio

    @property
    def error(self) -> torch.Tensor:
        """Step error bits; total-capacity bit 4 is set by a layer's bound K.

        Bit 4 remains set for the step, including later layers with adequate K.
        """
        return self._capacity_plan.error

    @property
    def repair_error(self) -> torch.Tensor:
        return self._capacity_plan.repair_error

    @property
    def active_shape(self) -> torch.Tensor:
        return self._capacity_plan.active_shape


class _AutoTopKPlan:
    """Router plan for ``backend="auto"``: prefers the "specialized"
    backend when the configuration, toolkit and planned workload allow and
    the plan lies inside the region where it was measured faster than
    cutedsl (``_outside_measured_region``), and demotes to "cutedsl" on the
    first ``prepare_pool``/``plan`` that is rejected or lies outside that
    region (replaying already-prepared bindings). "auto" carries no
    behavior of its own — every call is served by one of the named backends.

    Admission facts for the specialized resolution, which is narrower than
    the common wrapper contract (unit ``k_scale``, positive per-row-constant
    ``weights``) in values only ``run`` supplies:

    - ``prepare_pool`` verifies each binding's ``k_scale`` is all-ones at
      prepare time (a non-unit binding demotes or falls back to cutedsl);
    - every EAGER ``run`` re-verifies both value conditions, and a
      violation falls back to cutedsl (``_demote_active``) instead of
      raising — the common contract serves those values;
    - a CAPTURED ``run`` cannot fall back (cutedsl prepare/plan are not
      capturable), so capture of the specialized backend is REFUSED unless
      the caller declared the contract for the graphs' lifetime
      (``declare_specialized_contract=True``). Declared captures rely on
      the specialized plan's device-side replay checks, which fail closed
      (-1 rows, ``repair_error`` bit 16) on violation.

    While the specialized backend is active the router keeps the binding
    log and the latest plan arguments so a run-time fallback can rebuild
    cutedsl state; a retired specialized plan is kept alive because
    captured graphs may hold raw addresses into its plan-owned tensors.
    Once cutedsl is active the resolution is terminal and the logs are
    dropped."""

    def __init__(self, options, declared_contract=False):
        self._options = dict(options)
        self._declared = bool(declared_contract)
        self._bindings = []
        self._last_plan = None
        self._retired = []
        self._active = None
        self._cand = None
        self._demote_reason = None
        try:
            from .mqa_topk_specialized import SpecializedTopKPlan

            self._cand = SpecializedTopKPlan(**self._options)
            self._cand_name = "specialized"
        except ValueError as e:
            self._demote_reason = str(e)
            try:
                self._cand = self._make_cutedsl()
            except ValueError as e2:
                raise ValueError(
                    "auto: no backend can serve this configuration "
                    f"(specialized: {e}; cutedsl: {e2})"
                ) from e2
            self._cand_name = "cutedsl"

    def _make_cutedsl(self):
        from ..experimental.attn_scores import _continuous_plan_factory

        return _continuous_plan_factory("cutedsl")(**self._options)

    # Bounds of the region in which the specialized resolution was measured
    # against cutedsl (GB300: batch capacities 1 to 8, 1 to 16384
    # live tokens in even and skewed splits, query extents to 16384 rows, key
    # pools to 2**20 keys) and was faster in every lens. They are the edges
    # of what was measured, not a fitted crossover; nothing beyond them is
    # assumed. A full-prefill plan's live tokens never exceed its query
    # extent, so the row bound also bounds the live length.
    _MEASURED_MAX_BATCH = 8
    _MEASURED_MAX_QUERY_ROWS = 16384
    _MEASURED_MAX_POOL_KEYS = 1 << 20
    # Toolkit stacks the comparison was run on, as (torch CUDA build, nvcc
    # that compiled the loaded kernel) major.minor pairs. Both backends'
    # code generation depends on the toolkit, so a stack is listed only once
    # the comparison has been repeated on it; mixed stacks were not measured.
    _MEASURED_CUDA = (("13.0", "13.0"), ("13.3", "13.3"))

    def _outside_measured_region(self, cand, num_query_rows):
        """Why a plan is left to cutedsl, or None when it lies inside the
        measured region.

        Reads host metadata only (the wrapper's options, the plan keywords,
        the shapes of the prepared bindings and the loaded kernel's compiler
        release): no allocation, no device work and no read of the prefix
        tensors, so ``plan`` can decide before any specialized plan storage
        exists.
        """
        if self._options["max_batch_size"] > self._MEASURED_MAX_BATCH:
            return "batch capacity outside measured auto region"
        # The specialized plan rejects a packed total above this extent, so
        # it bounds the live rows as well.
        rows = (
            self._options["max_chunk_size"]
            if num_query_rows is None
            else num_query_rows
        )
        if not isinstance(rows, int) or rows > self._MEASURED_MAX_QUERY_ROWS:
            return "query extent outside measured auto region"
        # prepared bindings are paged views [pages, 64, 1, 128]
        keys = max(
            (pool.shape[0] * pool.shape[1] for pool in cand._pools.values()),
            default=0,
        )
        if keys > self._MEASURED_MAX_POOL_KEYS:
            return "key pool outside measured auto region"
        build = ".".join(str(torch.version.cuda).split(".")[:2])
        if all(build != torch_build for torch_build, _ in self._MEASURED_CUDA):
            return "CUDA toolkit outside measured auto region"
        from .prefill_indexer import get_fp8_paged_mqa_topk_indexer_module

        try:
            nvcc = get_fp8_paged_mqa_topk_indexer_module().compiled_nvcc_release()
        except Exception as e:
            return f"specialized kernel module unavailable ({type(e).__name__})"
        if (build, f"{nvcc >> 32}.{nvcc & 0xFFFFFFFF}") not in self._MEASURED_CUDA:
            return "CUDA toolkit outside measured auto region"
        return None

    @property
    def resolved_backend(self):
        return self._cand_name if self._active is None else self._active_name

    def _demote(self, reason):
        if self._cand_name != "specialized":
            raise RuntimeError(
                "auto: cutedsl candidate failed and no further backend "
                f"exists ({reason}; earlier: {self._demote_reason})"
            )
        # Build and fully prepare the replacement before publishing it: a
        # transient failure while replaying bindings must leave the router
        # retryable (candidate unchanged), not half-demoted with a binding
        # missing from the new candidate.
        cand = self._make_cutedsl()
        for k, k_scale in self._bindings:
            cand.prepare_pool(k, k_scale=k_scale)
        self._demote_reason = reason
        self._cand = cand
        self._cand_name = "cutedsl"

    def _demote_active(self, reason):
        """Run-time fallback: the active specialized backend rejected
        VALUES the common wrapper contract serves (ContractViolation).
        Rebuild cutedsl, replay the recorded bindings and the latest plan,
        and retire the specialized plan without freeing it (captured
        graphs may hold raw addresses into its plan-owned tensors)."""
        try:
            cand = self._make_cutedsl()
        except ValueError as e:
            raise ValueError(
                "auto: the specialized backend rejected runtime values "
                f"outside its contract ({reason}) and cutedsl cannot serve "
                f"this configuration ({e})"
            ) from e
        for bk, bk_scale in self._bindings:
            cand.prepare_pool(bk, k_scale=bk_scale)
        if self._last_plan is not None:
            qo, kv, kw = self._last_plan
            cand.plan(qo, kv, **kw)
        self._retired.append(self._active)
        self._demote_reason = reason
        self._cand = cand
        self._active = cand
        self._cand_name = "cutedsl"
        self._active_name = "cutedsl"
        self._bindings = []
        self._last_plan = None

    def prepare_pool(self, k, *, k_scale):
        if self._active is not None:
            if self._active_name != "specialized":
                return self._active.prepare_pool(k, k_scale=k_scale)
            from .mqa_topk_specialized import ContractViolation

            try:
                out = self._active.prepare_pool(k, k_scale=k_scale)
            except ContractViolation as e:
                self._demote_active(str(e))
                return self._active.prepare_pool(k, k_scale=k_scale)
            self._bindings.append((k, k_scale))
            return out
        try:
            out = self._cand.prepare_pool(k, k_scale=k_scale)
        except ValueError as e:
            self._demote(str(e))
            # _demote replayed only the earlier bindings; the binding that
            # was rejected must be prepared on the new candidate too, or a
            # caller who prepared every binding before capture would hit an
            # unprepared-binding raise from cutedsl under capture.
            out = self._cand.prepare_pool(k, k_scale=k_scale)
        self._bindings.append((k, k_scale))
        return out

    def plan(self, qo_indptr, kv_indptr, **kw):
        cand = self._cand if self._active is None else self._active
        name = self._cand_name if self._active is None else self._active_name
        reason = None
        if name == "specialized":
            # Choose the backend before any specialized plan storage exists.
            # The region test reads host metadata only and validation reads
            # the prefixes; neither allocates. A plan that goes to cutedsl
            # therefore never holds the packed scratch or score workspace of
            # a specialized candidate while cutedsl prepares.
            reason = self._outside_measured_region(cand, kw.get("num_query_rows"))
            performance_miss = reason is not None
            geometry = None
            if reason is None:
                try:
                    geometry = cand._validate_plan(qo_indptr, kv_indptr, **kw)
                except ValueError as e:
                    reason = str(e)
            out = None
            if reason is None:
                cand._commit_plan(cand._materialize_plan(geometry))
            else:
                unserved = None
                try:
                    replacement = self._make_cutedsl()
                    for k, k_scale in self._bindings:
                        replacement.prepare_pool(k, k_scale=k_scale)
                    out = replacement.plan(qo_indptr, kv_indptr, **kw)
                except ValueError as e:
                    if not performance_miss:
                        raise
                    # Drop the traceback: its frames would keep the failed
                    # replacement's buffers alive during the allocation below.
                    unserved = e.with_traceback(None)
                else:
                    # Publish only after bindings and the incoming plan succeed.
                    # A failed fallback leaves the prior specialized state usable.
                    cand, name = replacement, "cutedsl"
                if unserved is not None:
                    # Performance preference must not remove configurations
                    # that only specialized can serve (e.g. unaligned
                    # capacity): cutedsl declined, so specialized is the
                    # remaining backend, and its state is allocated only now.
                    replacement = None
                    try:
                        state = cand._prepare_plan(qo_indptr, kv_indptr, **kw)
                    except ValueError as e:
                        raise unserved from e
                    cand._commit_plan(state)
                    reason, out = None, None
        else:
            out = cand.plan(qo_indptr, kv_indptr, **kw)
        self._cand, self._cand_name = cand, name
        self._active, self._active_name = cand, name
        if reason is not None:
            self._demote_reason = reason
        if name == "specialized":
            self._last_plan = (qo_indptr, kv_indptr, dict(kw))
        else:
            # CuTe is terminal, including later replans back into the region.
            self._bindings = []
            self._last_plan = None
        return out

    def _resolved(self):
        if self._active is None:
            raise RuntimeError("auto: plan must run before this call")
        return self._active

    def plan_ranges(self, starts, ends, **kw):
        if self.resolved_backend == "specialized":
            # Range plans are outside the specialized packed full-prefill
            # surface, so cutedsl serves them. Build and prepare the
            # replacement before publishing it; a failure leaves the router
            # unchanged. Cutedsl is terminal, as in plan().
            replacement = self._make_cutedsl()
            for k, k_scale in self._bindings:
                replacement.prepare_pool(k, k_scale=k_scale)
            out = replacement.plan_ranges(starts, ends, **kw)
            if self._active is not None:
                # captured graphs may hold addresses into its tensors
                self._retired.append(self._active)
            self._demote_reason = "plan_ranges is served by cutedsl"
            self._cand, self._cand_name = replacement, "cutedsl"
            self._active, self._active_name = replacement, "cutedsl"
            self._bindings = []
            self._last_plan = None
            return out
        out = self._cand.plan_ranges(starts, ends, **kw)
        self._active, self._active_name = self._cand, "cutedsl"
        return out

    def run(
        self, q, weights, k, *, k_scale, out=None, q_scale=None, candidate_blocks=None
    ):
        plan_ = self._resolved()
        if self._active_name != "specialized":
            return plan_.run(
                q,
                weights,
                k,
                k_scale=k_scale,
                out=out,
                q_scale=q_scale,
                candidate_blocks=candidate_blocks,
            )
        if not self._declared and plan_._is_capturing():
            raise RuntimeError(
                "auto: refusing to capture the specialized backend. Its "
                "kernel reads neither weights nor k_scale, and a captured "
                "graph cannot fall back to cutedsl, so runtime updates to "
                "those tensors could not change the replayed selection. "
                "Construct the wrapper with declare_specialized_contract="
                "True to assert unit k_scale and positive per-row-constant "
                "weights for the graphs' lifetime, or use backend='cutedsl' "
                "for captured runs."
            )
        from .mqa_topk_specialized import ContractViolation

        try:
            return plan_.run(
                q,
                weights,
                k,
                k_scale=k_scale,
                out=out,
                q_scale=q_scale,
                candidate_blocks=candidate_blocks,
            )
        except ContractViolation as e:
            # an eager call with values the common contract serves: fall
            # back to cutedsl and serve the call (ContractViolation is only
            # raised outside capture)
            self._demote_active(str(e))
            return self._active.run(
                q,
                weights,
                k,
                k_scale=k_scale,
                out=out,
                q_scale=q_scale,
                candidate_blocks=candidate_blocks,
            )

    def clear_pools(self):
        backend = self._cand if self._active is None else self._active
        out = backend.clear_pools()
        # cleared bindings must neither be replayed by a later demotion
        # nor kept alive by the log after the backend dropped them
        self._bindings = []
        return out

    def input_buffers(self):
        if self._active is None and self._cand_name == "cutedsl":
            # the candidate is already the terminal backend (selected at
            # construction or by an earlier demotion): its stable buffers
            # exist before the first plan and no further demotion can
            # invalidate them, so expose them for staging the first plan
            return self._cand.input_buffers()
        return self._resolved().input_buffers()

    @property
    def candidate_blocks(self):
        return (self._active or self._cand).candidate_blocks

    @property
    def candidate_valid_lens(self):
        return (self._active or self._cand).candidate_valid_lens

    @property
    def top_k(self):
        return (self._active or self._cand).top_k

    @property
    def math_mode(self):
        return (self._active or self._cand).math_mode

    @property
    def acc_dtype(self):
        return (self._active or self._cand).acc_dtype

    @property
    def error(self):
        return (self._active or self._cand).error

    @property
    def repair_error(self):
        return (self._active or self._cand).repair_error

    @property
    def active_shape(self):
        return (self._active or self._cand).active_shape


__all__ = ["FP8MQATopKWrapper"]
