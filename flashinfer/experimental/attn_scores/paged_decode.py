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
"""PrimsTS paged decode plan behind ``FP8PagedMQATopKWrapper``."""

from collections import OrderedDict
from dataclasses import dataclass, replace
from typing import Any
import weakref

import torch

from ._selective_math_policy import (
    _PRIMS_TS_FP16_ACC_TOP_K,
    resolve_acc_math_mode,
    validate_acc_dtype,
)
from .indexer_config import (
    resolve_model_config,
    resolve_uniform_query_weight,
    validate_uniform_query_weight,
)


@dataclass
class _EagerBinding:
    workspace: Any
    watched: tuple[weakref.ref, ...] = ()


class _BindingCache:
    """Eager bindings live until a caller tensor dies or the LRU fills.
    Captured bindings must keep their launch addresses alive until clear().
    """

    def __init__(self, limit=4096):
        self._eager: OrderedDict[Any, _EagerBinding] = OrderedDict()
        self._pinned: dict[Any, Any] = {}
        self._limit = limit

    def get(self, key):
        if key in self._pinned:
            return self._pinned[key]
        entry = self._eager.get(key)
        if entry is None:
            return None
        if torch.cuda.is_current_stream_capturing():
            self._pinned[key] = self._eager.pop(key).workspace
        else:
            self._eager.move_to_end(key)
        return entry.workspace

    def put(self, key, workspace, watched):
        if key in self._pinned or torch.cuda.is_current_stream_capturing():
            self._eager.pop(key, None)
            self._pinned[key] = workspace
            return

        entry = _EagerBinding(workspace)
        cache_ref = weakref.ref(self)
        entry_ref = weakref.ref(entry)

        def evict(_):
            cache = cache_ref()
            # A replacement can reuse the same addresses before this callback runs.
            if cache is not None and cache._eager.get(key) is entry_ref():
                cache._eager.pop(key, None)

        entry.watched = tuple(weakref.ref(t, evict) for t in watched)
        self._eager[key] = entry
        self._eager.move_to_end(key)
        if len(self._eager) > self._limit:
            self._eager.popitem(last=False)

    def clear(self):
        self._eager.clear()
        self._pinned.clear()


def _check_tensor(name, tensor, device, dtype):
    if not (
        isinstance(tensor, torch.Tensor)
        and tensor.device == device
        and tensor.dtype == dtype
        and tensor.is_contiguous()
    ):
        raise ValueError(f"{name} must be contiguous {dtype} on {device}")
    # Launch views are rebuilt from storage, which carries no negation bit.
    if tensor.is_neg():
        raise ValueError(f"{name} must not be a negative view")


def _capacity_tuning_inputs(inputs, max_keys):
    if isinstance(inputs.weights, float):
        inputs = replace(inputs, weights=128**-0.5)
    lengths = torch.full_like(inputs.seq_lens, max_keys)
    if torch.equal(inputs.seq_lens, lengths):
        return replace(inputs, seq_lens=lengths)

    # Inactive page entries and backing pages need not be initialized.
    # Give every tactic the same valid full-capacity input.
    block_table = inputs.block_table
    page_size = inputs.pages.shape[1]
    pages_per_row = (max_keys + page_size - 1) // page_size
    batch, table_width = block_table.shape
    num_pages = batch * pages_per_row
    device = inputs.pages.device
    needed = num_pages * inputs.pages[0].nbytes
    free, total = torch.cuda.mem_get_info(device)
    allocated = torch.cuda.memory_allocated(device)
    # The allocator can reuse cached blocks that CUDA counts as occupied.
    available = free + torch.cuda.memory_reserved(device) - allocated
    limit = torch.cuda.get_per_process_memory_fraction(device) * total
    message = (
        f"Decode tuning pool requires {needed} bytes for batch={batch}, "
        f"max_keys={max_keys}"
    )
    if needed > min(available, limit - allocated):
        raise RuntimeError(message)
    try:
        pages = inputs.pages.new_empty((num_pages, *inputs.pages.shape[1:]))
    except torch.cuda.OutOfMemoryError as exc:
        # A concurrent allocation or fragmentation can invalidate the estimate.
        # The autotuner otherwise treats OOM as a request for the default tactic.
        raise RuntimeError(message) from exc
    # Preserve the caller's table stride. Only the capacity prefix is live.
    columns = torch.arange(
        table_width, dtype=block_table.dtype, device=block_table.device
    ).clamp_max_(pages_per_row - 1)
    offsets = torch.arange(batch, dtype=block_table.dtype, device=block_table.device)
    table = offsets[:, None] * pages_per_row + columns
    payload = pages.view(num_pages, -1)
    key_bytes = pages.shape[1] * 128
    from flashinfer.experimental.attn_scores.prims_ts.runner import _fill_profile_fp8

    generator = torch.Generator(device=pages.device).manual_seed(0)
    _fill_profile_fp8(payload[:, :key_bytes], generator)
    payload[:, key_bytes:].view(torch.float32).fill_(1)
    return replace(inputs, seq_lens=lengths, block_table=table, pages=pages)


def _layer_runner(workspace):
    """Publish this trial's bounds and schedule before any timed capture."""
    # A step shares one plan across layers. Only the first use of this
    # workspace publishes; the remaining layers reuse its bounds.
    workspace.run(step_metadata=True)
    return lambda: workspace.run(step_metadata=False)


class PagedSelectiveTopK:
    """PrimsTS paged decode TopK: validation, workspaces, tuning and launch.

    ``FP8PagedMQATopKWrapper`` checks the shared arguments and hands off here;
    its docstrings define the contract.
    """

    def __init__(
        self,
        *,
        max_context_length,
        max_chunk_size,
        max_batch_size,
        device,
        num_heads,
        strategy,
        head_dim,
        top_k,
        math_mode=None,
        acc_dtype=torch.float32,
        uniform_query_weight,
        compression_ratio,
        qkv_dtype,
        logits_dtype,
        weights_dtype,
        model_config,
        page_size,
        deterministic,
        sort,
        return_topk_scores,
        spec=None,
    ):
        self._spec = spec
        self._deterministic = deterministic
        self._sort = sort
        self._return_topk_scores = return_topk_scores
        math_mode = resolve_acc_math_mode(
            acc_dtype, math_mode, weights_dtype, default="relu_fast"
        )
        self.acc_dtype = validate_acc_dtype(
            acc_dtype,
            math_mode,
            qkv_dtype=qkv_dtype,
            num_heads=num_heads,
            logits_dtype=logits_dtype,
            weights_dtype=weights_dtype,
            top_k=top_k,
            backend="primsts",
            supported={h: (512, 1024, 2048) for h in _PRIMS_TS_FP16_ACC_TOP_K},
        )
        self._weights_dtype = weights_dtype
        if acc_dtype == torch.float16:
            if (
                head_dim != 128
                or deterministic
                or sort
                or return_topk_scores
                or spec is not None
            ):
                raise ValueError(
                    "acc_dtype=torch.float16 requires D128 and default index-only "
                    "selection without spec"
                )
        elif (
            head_dim != 128
            or qkv_dtype != "fp8"
            or logits_dtype != torch.float32
            or weights_dtype != torch.float32
        ):
            raise ValueError(
                "backend='primsts' requires head_dim 128, FP8 Q/K and FP32 weights and logits"
            )
        model_config = resolve_model_config(
            num_heads, head_dim, top_k, compression_ratio, model_config
        )
        self._unit_scale = model_config == "Qwen3.8-Flash-Next"
        uniform_query_weight = resolve_uniform_query_weight(
            uniform_query_weight,
            backend="primsts",
            model_config=model_config,
        )
        if type(num_heads) is not int or num_heads not in (4, 8, 32, 64):
            raise ValueError("backend='primsts' does not support this head geometry")
        if page_size not in (32, 64, 128) or top_k not in (512, 1024, 2048):
            raise ValueError(
                "backend='primsts' requires page size 32/64/128 and top_k=512/1024/2048"
            )
        dimensions = (
            max_context_length,
            max_chunk_size,
            max_batch_size,
            compression_ratio,
        )
        if any(type(x) is not int or x < 1 for x in dimensions):
            raise ValueError(
                "capacity dimensions and compression_ratio must be positive integers"
            )
        self._device = torch.device(device)
        if self._device.type != "cuda":
            raise ValueError("paged selective TopK requires a CUDA device")
        if self._device.index is None:
            self._device = torch.device("cuda", torch.cuda.current_device())
        self._num_heads, self._page_size, self._top_k = num_heads, page_size, top_k
        self._compression_ratio = compression_ratio
        self._max_keys = max_context_length // compression_ratio
        if self._max_keys < 1:
            raise ValueError(
                "context capacity must contain at least one compressed key"
            )
        if self._max_keys >= 1 << 31:
            raise ValueError(
                "context capacity requires fewer than 2**31 compressed keys"
            )
        from flashinfer.experimental.attn_scores.prims_ts.attn_score_config import (
            AttnScoreBindingEnvelope,
        )

        AttnScoreBindingEnvelope.validate_context(self._max_keys)
        if max_batch_size > AttnScoreBindingEnvelope.decode_batch:
            raise ValueError(
                f"PrimsTS paged shortlist supports at most {AttnScoreBindingEnvelope.decode_batch} requests"
            )
        self._max_chunk_size, self._max_batch_size = max_chunk_size, max_batch_size
        self._math_mode = math_mode
        self.uniform_query_weight = uniform_query_weight
        if acc_dtype == torch.float32 and self._math_mode not in (
            "relu_fast",
            "relu_strict",
        ):
            raise ValueError(
                "backend='primsts' with acc_dtype=torch.float32 requires "
                f"math_mode='relu_fast' or 'relu_strict'; got math_mode={self._math_mode!r}"
            )
        from flashinfer.experimental.attn_scores.selective_decode import decode_dispatch
        from flashinfer.experimental.attn_scores.prims_ts.attn_score_config import (
            attn_score_arch,
            warn_untuned_attn_score,
        )
        from flashinfer.experimental.attn_scores.prims_ts.attn_score_tactics import (
            active_sampler_tactic,
            active_tactic,
        )

        capability = torch.cuda.get_device_capability(self._device)
        arch = attn_score_arch(capability)
        if arch is None:
            raise ValueError("backend='primsts' requires an SM10x device")
        warn_untuned_attn_score(capability)
        dispatch = decode_dispatch(
            num_heads=num_heads,
            max_batch_size=max_batch_size,
            max_chunk_size=max_chunk_size,
            arch=arch,
        )
        self._global_pooled = dispatch.global_pooled
        self._split_kv = dispatch.balanced_kv
        self._l2_raster = dispatch.l2_raster
        self._construction_tactic = active_tactic()
        self._construction_sampler_tactic = active_sampler_tactic()
        self._strategy = strategy
        self._candidate_plans: dict[Any, Any] = {}
        self._plan: tuple[torch.Tensor, torch.Tensor, int] | None = None
        # Counts plans; a workspace publishes METADATA/BALANCE or request
        # bounds once per step.
        self._step = 0
        self._workspaces = _BindingCache()
        self._tactic_bindings = _BindingCache()
        self._tactic_plans: dict[Any, Any] = {}
        # The autotuned offer per decode geometry, reused by later bindings.
        self._tactic_selected: dict[Any, Any] = {}
        # The workspace owning scratch per (plan, input layout).
        self._templates: dict[Any, Any] = {}
        self._protected_ranges: tuple[tuple[int, int], ...] = ()
        self._last_binding_ref: weakref.ref[Any] | None = None
        self._last_template = None

    @property
    def _last_workspace(self):
        if self._last_binding_ref is not None:
            bound = self._last_binding_ref()
            if bound is not None:
                return bound
        return self._last_template

    def _record_last_workspace(self, workspace):
        self._last_binding_ref = weakref.ref(workspace)
        self._last_template = workspace._template or workspace

    def _cache_protected_ranges(self):
        from ._topk_runtime import _merge_byte_ranges

        self._protected_ranges = _merge_byte_ranges(
            tensor
            for _, template in self._templates.values()
            for tensor in template.owned_tensors
        )

    def _check_output(self, inputs, out, *, own_out=None):
        """Check each new pointer binding before it enters either cache."""
        if out is None:
            return
        from ._topk_runtime import _byte_range, _overlap, _overlaps_ranges

        bounds = _byte_range(out)
        if any(_overlap(bounds, _byte_range(t)) for _, t in inputs.named_tensors()):
            raise ValueError("out must not overlap inputs")
        if own_out is not None and bounds == _byte_range(own_out):
            return
        if _overlaps_ranges(bounds, self._protected_ranges):
            raise ValueError("out must not overlap plan-owned storage")

    def plan(self, seq_lens, block_table, *, next_n=1):
        if not isinstance(seq_lens, torch.Tensor) or not isinstance(
            block_table, torch.Tensor
        ):
            raise TypeError("seq_lens and block_table must be tensors")
        _check_tensor("seq_lens", seq_lens, self.device, torch.int32)
        _check_tensor("block_table", block_table, self.device, torch.int32)
        if seq_lens.ndim != 1 or block_table.ndim != 2:
            raise ValueError("seq_lens must be 1D and block_table must be 2D")
        if seq_lens.data_ptr() % 16 or block_table.data_ptr() % 16:
            raise ValueError("seq_lens and block_table must be 16-byte aligned")
        batch = seq_lens.numel()
        from flashinfer.experimental.attn_scores.prims_ts.attn_score_config import (
            AttnScoreBindingEnvelope,
        )

        if type(next_n) is int and next_n > AttnScoreBindingEnvelope.decode_query_rows:
            raise ValueError(
                f"PrimsTS paged shortlist supports at most {AttnScoreBindingEnvelope.decode_query_rows} query rows per request"
            )
        if (
            type(next_n) is not int
            or next_n < 1
            or batch < 1
            or batch > self.max_batch_size
            or batch * next_n > self.max_chunk_size
            or block_table.shape[0] != batch
            or block_table.shape[1]
            < (self.max_keys + self.page_size - 1) // self.page_size
        ):
            raise ValueError("paged plan exceeds its query or page-table capacity")
        self._plan = (seq_lens, block_table, next_n)
        self._step += 1

    def run(self, q, weights, kv_fused, *, out=None):
        with torch.cuda.device(self.device):
            return self._run(q, weights, kv_fused, out=out)

    def _run(self, q, weights, kv_fused, *, out):
        if self._plan is None:
            raise RuntimeError("plan must be called before run")
        seq_lens, block_table, next_n = self._plan
        batch = seq_lens.numel()
        _check_tensor("q", q, self.device, torch.float8_e4m3fn)
        if tuple(q.shape) != (batch, next_n, self.num_heads, 128):
            raise ValueError("q must be contiguous FP8 [B,next_n,H,128]")
        weights = validate_uniform_query_weight(
            weights,
            uniform_query_weight=self.uniform_query_weight,
            math_mode=self.math_mode,
        )
        if not self.uniform_query_weight:
            _check_tensor("weights", weights, self.device, self._weights_dtype)
            if tuple(weights.shape) != (batch, next_n, self.num_heads):
                raise ValueError(
                    f"weights must be contiguous {self._weights_dtype} [B,next_n,H]"
                )
        _check_tensor("kv_fused", kv_fused, self.device, torch.uint8)
        if (
            kv_fused.ndim != 4
            or kv_fused.shape[0] < 1
            or tuple(kv_fused.shape[1:]) != (self.page_size, 1, 132)
        ):
            raise ValueError(
                "kv_fused must be contiguous uint8 [pages,page_size,1,132]"
            )
        from .selective_decode import DecodeInputs, DecodeSelectiveWorkspace

        inputs = DecodeInputs(
            q=q,
            weights=weights,
            pages=kv_fused,
            seq_lens=seq_lens,
            block_table=block_table,
        )
        if out is not None:
            _check_tensor("out", out, self.device, torch.int32)
            if tuple(out.shape) != (batch * next_n, self.top_k):
                raise ValueError("out must be contiguous int32 [B*next_n,top_k]")
        tensors = tuple(t for _, t in inputs.named_tensors())
        if out is not None:
            tensors += (out,)
        if any(t.data_ptr() % 16 for t in tensors):
            raise ValueError("paged inputs and output must be 16-byte aligned")
        from flashinfer.experimental.attn_scores.prims_ts.attn_score_tactics import (
            active_sampler_tactic,
            active_tactic,
            use_tactic,
        )

        sampler_tactic = active_sampler_tactic() or self._construction_sampler_tactic
        requested = active_tactic() or self._construction_tactic
        tactic_key = requested.key() if requested is not None else None

        tuning_inputs = None
        layout = inputs.layout()

        def prepare_workspace(candidate_plan, *, tuning=False):
            nonlocal tuning_inputs
            if tuning:
                if tuning_inputs is None:
                    tuning_inputs = _capacity_tuning_inputs(inputs, self.max_keys)
                build_inputs = tuning_inputs
            else:
                tuning_inputs = None
                # New pointers of one plan and layout rebind its template.
                template_key = (id(candidate_plan), next_n, layout)
                entry = self._templates.get(template_key)
                template = entry[1] if entry is not None else None
                self._check_output(
                    inputs,
                    out,
                    own_out=template._own_out if template is not None else None,
                )
                if template is not None:
                    return template.rebind(inputs, out=out)
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError(
                        "run each input shape once eagerly before capture"
                    )
                build_inputs = inputs.canonical_views()
            with use_tactic(requested, sampler=sampler_tactic):
                workspace = DecodeSelectiveWorkspace(
                    build_inputs,
                    page_size=self.page_size,
                    max_keys=self.max_keys,
                    next_n=next_n,
                    top_k=self.top_k,
                    math_mode=self.math_mode,
                    uniform_query_weight=self.uniform_query_weight,
                    global_pooled=candidate_plan.dispatch.global_pooled,
                    candidate_plan=candidate_plan,
                    spec=self._spec,
                    compression_ratio=self._compression_ratio,
                    max_batch_size=self.max_batch_size,
                    max_chunk_size=self.max_chunk_size,
                    out=None,
                    deterministic=self.deterministic,
                    sort=self.sort,
                    return_topk_scores=self.return_topk_scores,
                )
            if not tuning:
                workspace.detach_inputs()
                self._templates[template_key] = (candidate_plan, workspace)
                # The step an eager run and a capture last published, shared
                # by every binding of this workspace's scratch.
                workspace.published_steps = [None, None]
                self._cache_protected_ranges()
                return workspace.rebind(inputs, out=out)
            return workspace

        binding = (
            layout,
            tuple(t.data_ptr() for t in tensors),
            weights if isinstance(weights, float) else None,
            next_n,
            out is None,
            sampler_tactic,
            tactic_key,
        )
        if requested is None and sampler_tactic is None:
            selected = self._tactic_workspace(
                binding,
                inputs,
                next_n,
                prepare_workspace,
                tensors,
            )
            if selected is not None:
                return self._launch(selected, out=out)
        elif self.acc_dtype == torch.float16:
            raise ValueError(
                "FP16 accumulation requires a supported paged shortlist plan without tactic overrides"
            )

        # The selected sampler determines whether K2 needs a written range.
        plan_key = (
            (batch, next_n, inputs.block_table.shape[1], inputs.pages.shape[0])
            if self.acc_dtype == torch.float16
            else (batch, next_n, tactic_key, sampler_tactic)
        )
        if plan_key not in self._candidate_plans:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("run each input shape once eagerly before capture")
            if self.acc_dtype == torch.float16:
                self._candidate_plans[plan_key] = self._fp16_planner_plan(
                    batch,
                    next_n,
                    inputs.block_table.shape[1],
                    inputs.pages.shape[0],
                )
            else:
                from flashinfer.experimental.attn_scores.selective_decode import (
                    decode_candidate_plan,
                )
                from flashinfer.experimental.attn_scores.prims_ts.attn_score_config import (
                    attn_score_arch,
                )

                props = torch.cuda.get_device_properties(self.device)

                def choice(name, default):
                    value = getattr(requested, name, None)
                    return default if value is None else value

                with use_tactic(requested, sampler=sampler_tactic):
                    self._candidate_plans[plan_key] = decode_candidate_plan(
                        compression_ratio=self._compression_ratio,
                        batch=batch,
                        num_heads=self.num_heads,
                        next_n=next_n,
                        page_size=self.page_size,
                        max_keys=self.max_keys,
                        top_k=self.top_k,
                        math_mode=self.math_mode,
                        uniform_query_weight=self.uniform_query_weight,
                        num_sms=props.multi_processor_count,
                        arch=attn_score_arch(
                            torch.cuda.get_device_capability(self.device)
                        ),
                        global_pooled=choice("_global_pooled", self._global_pooled),
                        balanced_kv=choice("_balanced_kv", self._split_kv),
                        l2_raster=choice("_l2_raster", self._l2_raster),
                        max_batch_size=self.max_batch_size,
                        max_chunk_size=self.max_chunk_size,
                        l2_cache_bytes=props.L2_cache_size,
                    )
        candidate_plan = self._candidate_plans[plan_key]
        mode = candidate_plan.dispatch
        key = (binding, mode.global_pooled, mode.balanced_kv, mode.l2_raster)
        selected = self._workspaces.get(key)
        if selected is None:
            # During capture only a shape with a prepared template may bind.
            selected = prepare_workspace(candidate_plan)
            self._workspaces.put(key, selected, tensors)
        return self._launch(selected, out=out)

    def _launch(self, workspace, *, out=None):
        """Run a layer; the step's first run of a workspace publishes bounds.

        That run launches the step's METADATA/BALANCE or publishes K1's inline
        request bounds; later runs skip both. A capture records that once per
        workspace and step, so each replay publishes the lengths it reads. A
        replay rewrites the shared bounds without updating the eager record,
        so once a workspace has been captured, every eager run publishes its
        own.
        """
        captured = int(torch.cuda.is_current_stream_capturing())
        published = workspace.published_steps
        stale = published[captured] != self._step or (
            not captured and published[1] is not None
        )
        output = workspace.run(step_metadata=stale)
        # A run that raises leaves the step unpublished.
        published[captured] = self._step
        self._record_last_workspace(workspace)
        if out is None:
            return output
        return (out, output[1]) if self.return_topk_scores else out

    def _tactic_workspace(
        self,
        binding,
        inputs,
        next_n,
        prepare_workspace,
        watched,
    ):
        bound = self._tactic_bindings.get(binding)
        geometry = (
            inputs.seq_lens.numel(),
            next_n,
            inputs.block_table.shape[1],
            inputs.pages.shape[0],
        )
        capturing = torch.cuda.is_current_stream_capturing()
        if capturing and (bound is not None or geometry not in self._tactic_selected):
            return bound

        from flashinfer.autotuner import AutoTuner, TuningConfig

        tuner = AutoTuner.get()
        if bound is not None and not tuner.is_tuning_mode:
            return bound

        if geometry not in self._tactic_plans:
            self._tactic_plans[geometry] = self._tactic_offers(*geometry)
        resolved = self._tactic_plans[geometry]
        if resolved is None:
            return None
        shape, indices, offers, plans, context, tactic_keys = resolved

        from flashinfer.experimental.attn_scores.prims_ts.runner import (
            PrimsTsAttnScoreRunner,
        )

        index = 0
        if capturing:
            # A new binding in capture reuses the offer an eager run selected.
            index = self._tactic_selected[geometry]
        elif len(offers) > 1:
            runner = PrimsTsAttnScoreRunner(
                "prims_ts_decode_chain",
                offers,
                lambda trial: _layer_runner(
                    prepare_workspace(plans[trial], tuning=True)
                ),
                context,
                tactic_keys=tactic_keys,
                tactic_indices=indices,
                capture_owned=True,
                # Decode reads layer-specific pages directly. Q and the new
                # keys are fresh, but attention and MLP work separates reads
                # of the same history. Use CUPTI to isolate one cold graph
                # call without including the flush or warming those pages.
                tuning_config=TuningConfig(
                    use_cuda_graph=True,
                    use_cold_l2_cache=True,
                    prefer_cupti=True,
                    profiling_repeat=40,
                ),
            )
            index = runner.choose_index(tuner, self.device)
        self._tactic_selected[geometry] = index
        tactic_key, plan = offers[index].key(), plans[index]
        key = (binding, tactic_key)
        state = self._workspaces.get(key)
        if state is None:
            state = prepare_workspace(plan)
            self._workspaces.put(key, state, watched)
        state.tactic = indices[index]
        if state._template is not None:
            state._template.tactic = indices[index]
        self._candidate_plans[("shortlist", shape, tactic_key)] = plan
        self._tactic_bindings.put(binding, state, watched)
        return state

    def _decode_shape(self, batch, next_n, page_table_extent):
        from flashinfer.experimental.attn_scores.prims_ts.attn_score_config import (
            attn_score_arch,
        )
        from flashinfer.experimental.attn_scores.prims_ts.attn_score_plans import (
            DecodeShape,
        )

        props = torch.cuda.get_device_properties(self.device)
        arch = attn_score_arch(torch.cuda.get_device_capability(self.device))
        return DecodeShape(
            arch=arch.name,
            uniform_query_weight=self.uniform_query_weight,
            num_sms=props.multi_processor_count,
            heads=self.num_heads,
            head_dim=128,
            next_n=next_n,
            rows=batch * next_n,
            keys=self.max_keys,
            page_size=self.page_size,
            page_table_extent=page_table_extent,
            top_k=self.top_k,
            math_mode=self.math_mode,
            compression_ratio=self._compression_ratio,
            max_batch_size=self.max_batch_size,
            max_chunk_size=self.max_chunk_size,
            l2_cache_bytes=props.L2_cache_size,
            global_pooled=self._global_pooled,
            balanced=self._split_kv,
            l2_raster=self._l2_raster,
        )

    def _fp16_planner_plan(self, batch, next_n, page_table_extent, num_pages):
        from flashinfer.experimental.attn_scores.prims_ts.attn_score_plans import (
            resolve_fp16_decode_planner_plan,
        )

        return resolve_fp16_decode_planner_plan(
            self._decode_shape(batch, next_n, page_table_extent),
            num_pages=num_pages,
            limits=dict(
                max_batch_size=self.max_batch_size,
                max_chunk_size=self.max_chunk_size,
            ),
            compression_ratio=self._compression_ratio,
            spec=self._spec,
            unit_scale=self._unit_scale,
        )

    def _tactic_offers(self, batch, next_n, page_table_extent, num_pages):
        from flashinfer.experimental.attn_scores.prims_ts.attn_score_plans import (
            decode_shortlist,
            table_decode_offers,
        )
        from flashinfer.experimental.attn_scores.prims_ts.attn_score_shortlists import (
            offer_key,
        )
        from flashinfer.experimental.attn_scores.prims_ts.runner import (
            decode_winner_source_digest,
        )

        shape = self._decode_shape(batch, next_n, page_table_extent)
        entries = tuple(
            table_decode_offers(
                shape,
                num_pages=num_pages,
                limits=dict(
                    max_batch_size=self.max_batch_size,
                    max_chunk_size=self.max_chunk_size,
                ),
                compression_ratio=self._compression_ratio,
                alternates=True,
                spec=self._spec,
                unit_scale=self._unit_scale,
            )
        )
        if not entries:
            return None
        indices, offers, plans = zip(*entries, strict=True)
        context, tactic_keys = (), ()
        if len(offers) > 1:
            choices = decode_shortlist(shape, max_tile_q=offers[0].k2.tile_q)
            tactic_keys = tuple((index, offer_key(choices[index])) for index in indices)
            context = (shape.tuning_key(), decode_winner_source_digest(), "layer_cupti")
            if self.acc_dtype == torch.float16:
                context = (*context, ("unit_scale", self._unit_scale))
            if self._spec is not None:
                context = (*context, ("spec", self._spec._key))
            options = (self.deterministic, self.sort, self.return_topk_scores)
            if any(options):
                context = (*context, options)
        return shape, indices, offers, plans, context, tactic_keys

    def clear_pools(self):
        with torch.cuda.device(self.device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("clear_pools must run outside CUDA graph capture")
            for _, workspace in self._templates.values():
                workspace.close()
        self._workspaces.clear()
        self._tactic_bindings.clear()
        self._tactic_plans.clear()
        self._tactic_selected.clear()
        self._candidate_plans.clear()
        self._templates.clear()
        self._cache_protected_ranges()
        self._last_binding_ref = None
        self._last_template = None

    @property
    def compression_ratio(self) -> int:
        return self._compression_ratio

    # Construction-time capacities and selection; the workspaces depend on them.
    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def num_heads(self) -> int:
        return self._num_heads

    @property
    def page_size(self) -> int:
        return self._page_size

    @property
    def top_k(self) -> int:
        return self._top_k

    @property
    def math_mode(self) -> str:
        return self._math_mode

    @property
    def deterministic(self) -> bool:
        """Whether smaller indices win ties at the cutoff."""
        return self._deterministic

    @property
    def sort(self) -> bool:
        """Whether the returned indices are in ascending order."""
        return self._sort

    @property
    def return_topk_scores(self) -> bool:
        """Whether run returns a score for each selected index."""
        return self._return_topk_scores

    @property
    def max_keys(self) -> int:
        return self._max_keys

    @property
    def max_batch_size(self) -> int:
        return self._max_batch_size

    @property
    def max_chunk_size(self) -> int:
        return self._max_chunk_size
