# Copyright (c) 2026 by FlashInfer team.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
"""Interval (DiDA) masks for the single-request selective plan.

The mask uses cuDNN DSA's int32 ``[1, F, Q]`` endpoint layout with odd ``F``:
key ``k`` is visible to query ``q`` iff an even number of ``q``'s endpoints
are ``<= k``, i.e. ``[0, e0) U [e1, e2) U ... U [e_{F-2}, e_{F-1})``.

An eager plan reads the mask once for its interval structure: intervals that
are empty for every query are dropped, and intervals whose hidden gap is empty
for every query are joined. Each remaining band runs one selective engine with
per-row bounds. The bands of a query are disjoint, so the union of their TopKs
contains the query's TopK, and one exact TopK over the band scores merges
them. A single band needs no merge and no scores.
"""

import copy
from dataclasses import replace

import torch

_INT32_MAX = 2**31 - 1
# Error bit of a mask that breaks its plan's structure or bounds on the device.
MASK_ERROR = 8


def _intervals(ends):
    """Bounds ``[lo, hi)`` [S, Q] of the visible intervals of endpoints [F, Q]."""
    return torch.cat((torch.zeros_like(ends[:1]), ends[1::2])), ends[0::2]


def mask_bands(ends, keys):
    """Bands, as (first, last) interval pairs, of endpoints [F, Q]; synchronizes."""
    lo, hi = _intervals(ends)
    flags = torch.cat(
        (
            ((ends < 0) | (ends > keys)).any().view(1),
            (ends[1:] < ends[:-1]).any().view(1),
            (hi > lo).any(1),
            (ends[1::2] > ends[:-1:2]).any(1),
        )
    ).tolist()
    if flags[0]:
        raise ValueError(f"mask endpoints must lie in [0, {keys}]")
    if flags[1]:
        raise ValueError("mask endpoints must be nondecreasing per query")
    count = lo.shape[0]
    live, gaps = flags[2 : 2 + count], flags[2 + count :]
    runs, first = [], 0
    for interval in range(1, count):
        if gaps[interval - 1]:
            runs.append((first, interval - 1))
            first = interval
    runs.append((first, count - 1))
    bands = tuple(run for run in runs if any(live[run[0] : run[1] + 1]))
    # A mask without visible keys keeps one (empty) band.
    return bands or (runs[0],)


def _alloc_score_block(cap, top_k, logits_dtype, device):
    """Allocate contiguous [indices, scores, lengths] block for K3/K4."""
    words = cap * top_k
    block = torch.empty(2 * words + cap, dtype=torch.int32, device=device)
    ids = block[:words].view(cap, top_k)
    logits = block[words : 2 * words].view(logits_dtype)[:words].view(cap, top_k)
    lengths = block[2 * words :]
    ids.fill_(-1)
    logits.fill_(float("-inf"))
    lengths.zero_()
    return block, ids, logits, lengths


def _rebind_engine(template, replacements):
    """Clone a band engine, rebinding keys/scales/bounds/outputs while sharing workspace."""
    from cutlass import testing

    from ._topk_runtime import _byte_range

    regions = [
        (*_byte_range(src), dst)
        for src, dst in replacements
        if src is not None and dst is not None and src.data_ptr() != dst.data_ptr()
    ]

    def rebind(arg):
        if not isinstance(arg, torch.Tensor) or not arg.numel():
            return arg
        begin, end = _byte_range(arg)
        for lo, hi, target in regions:
            if lo < end and begin < hi:
                if not lo <= begin < end <= hi:
                    raise ValueError("stage argument spans multiple pool bindings")
                offset, remainder = divmod(begin - lo, arg.element_size())
                if remainder:
                    raise ValueError("misaligned stage argument in pool binding")
                view = target.view(arg.dtype)
                return view.as_strided(
                    arg.shape, arg.stride(), view.storage_offset() + offset
                )
        return arg

    def bind_stage(stage):
        args = [rebind(arg) for arg in stage.arguments.args]
        kwargs = {k: rebind(v) for k, v in stage.arguments.kwargs.items()}
        return replace(stage, arguments=testing.JitArguments(*args, **kwargs))

    engine = copy.copy(template)
    order_full = engine.__dict__.pop("_order_full", None)
    engine.__dict__.pop("_order_rows", None)
    capacity_stages = engine.__dict__.pop("_row_stages", {}).get(
        template.output.shape[0], engine.stages
    )
    if order_full is not None and capacity_stages and capacity_stages[-1][0] == "K5":
        name, stage = capacity_stages[-1]
        capacity_stages = [
            *capacity_stages[:-1],
            (name, replace(stage, arguments=testing.JitArguments(*order_full))),
        ]
    engine.__dict__.pop("_bound_rows", None)
    engine.stages = [(name, bind_stage(stage)) for name, stage in capacity_stages]
    engine.output = rebind(engine.output)
    engine._stage_output = rebind(engine._stage_output)
    if hasattr(engine, "output_values"):
        engine.output_values = rebind(engine.output_values)
    if hasattr(engine, "output_lengths"):
        engine.output_lengths = rebind(engine.output_lengths)
    return engine


class _MaskedSelection:
    """Band bounds, engines and outputs of one interval structure."""

    def __init__(self, plan, endpoints, bands):
        cap = plan._capacity.max_chunk_size
        device = plan._state.device
        top_k = plan.top_k
        self.plan, self.endpoints, self.bands = plan, endpoints, bands
        count = (endpoints + 1) // 2
        covered = torch.zeros(count, dtype=torch.bool)
        joined = torch.zeros(count - 1, dtype=torch.bool)
        for first, last in bands:
            covered[first : last + 1] = True
            joined[first:last] = True
        # Intervals and gaps the structure assumes empty for every query.
        self.dropped = (~covered).to(device)[:, None]
        self.joined = joined.to(device)[:, None]
        self.values = len(bands) > 1 or plan._return_logits
        self.ordered = len(bands) == 1 and plan._ordered
        self._check_numerics = plan._fast or plan._qwen
        self.starts = torch.zeros((len(bands), cap), dtype=torch.int32, device=device)
        self.ends = torch.zeros_like(self.starts)
        if self._check_numerics:
            self._staged_starts = torch.zeros_like(self.starts)
            self._staged_ends = torch.zeros_like(self.ends)
        else:
            self._staged_starts = self._staged_ends = None
        self.engines, self.engine, self.rows = {}, None, 0
        self._pool_refs = {}
        self._template_engine = None
        self._template_keys = self._template_scales = None
        if self.values:
            # Scores and lengths 4 and 8 * cap * top_k bytes after the indices:
            # the layout a single band's selector publishes into.
            self._block, self.ids, self.logits, self.lengths = _alloc_score_block(
                cap, top_k, plan._logits_dtype, device
            )
        else:
            self._block = None
            self.ids = torch.full((cap, top_k), -1, dtype=torch.int32, device=device)
            self.logits = self.lengths = None
        if len(bands) > 1:
            allocs = [
                _alloc_score_block(cap, top_k, plan._logits_dtype, device)
                for _ in bands
            ]
            self._band_blocks = [a[0] for a in allocs]
            self._band_outputs = [a[1:] for a in allocs]
        else:
            self._band_blocks = None
            self._band_outputs = None

    def protected_tensors(self):
        tensors = [t for t in self.__dict__.values() if isinstance(t, torch.Tensor)]
        if self._band_blocks:
            tensors.extend(self._band_blocks)
        if self._template_engine is not None:
            tensors.extend(
                t
                for t in self._template_engine.__dict__.values()
                if isinstance(t, torch.Tensor)
            )
        for keys, scale in self._pool_refs.values():
            tensors.append(keys)
            tensors.append(scale)
        return tensors

    def clear_pools(self):
        self.engines.clear()
        self.engine = None
        self._pool_refs.clear()
        self._template_engine = None
        self._template_keys = self._template_scales = None

    def stage(self, ends):
        """Write the band bounds of endpoints [F, Q]; capturable.

        Returns the device flag of a mask outside the structure or bounds; such
        a mask sets ``error`` bit 8 and empties every row.
        """
        plan = self.plan
        rows = ends.shape[1]
        lo, hi = _intervals(ends)
        bad = ((ends < 0) | (ends > plan._num_keys)).any()
        bad |= (ends[1:] < ends[:-1]).any()
        bad |= ((hi > lo) & self.dropped).any()
        bad |= ((ends[1::2] > ends[:-1:2]) & self.joined).any()
        dst_starts = self._staged_starts if self._check_numerics else self.starts
        dst_ends = self._staged_ends if self._check_numerics else self.ends
        for band, (first, last) in enumerate(self.bands):
            start, end = lo[first], hi[last]
            live = end > start
            # The engine needs nondecreasing ends: an empty row takes the empty
            # range at the largest end above it, and so do capacity rows.
            seen = torch.where(live, end, -1).cummax(0).values
            above = torch.cat((torch.full_like(seen[:1], -1), seen[:-1]))
            bad |= (live & (end < above)).any()
            end = torch.where(live, end, above.clamp(min=0))
            dst_starts[band, :rows] = torch.where(live, start, end)
            dst_ends[band, :rows] = end
            dst_starts[band, rows:] = end[-1]
            dst_ends[band, rows:] = end[-1]
        keep = ~bad
        dst_starts.mul_(keep)
        dst_ends.mul_(keep)
        if self._check_numerics:
            self.starts.copy_(dst_starts)
            self.ends.copy_(dst_ends)
        plan._state.error.copy_(bad.view(1).to(torch.int32) * MASK_ERROR)
        plan._repair_error.zero_()
        self.rows = rows
        return bad

    def prepare(self, key, keys, scale):
        """Select the band engines of a K/scale binding, building them eagerly.

        Layers and bands share the scratch workspace of the first band engine.
        """
        engines = self.engines.get(key)
        if engines is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("prepare each K/k_scale binding before capture")
            from .kernels.selective_topk.api import ThrowawayTopK

            plan = self.plan
            single = len(self.bands) == 1
            prev_template = (
                self._template_engine,
                self._template_keys,
                self._template_scales,
            )
            try:
                if self._template_engine is None:
                    out0, vals0, lens0 = (
                        (self.ids, self.logits, self.lengths)
                        if single
                        else self._band_outputs[0]
                    )
                    band0 = ThrowawayTopK(
                        plan._state.q,
                        keys,
                        plan._state.weights,
                        self.starts[0],
                        self.ends[0],
                        k_scale=scale,
                        q_scale=plan._q_scale,
                        top_k=plan.top_k,
                        logits_dtype=plan._logits_dtype,
                        math_mode=plan.math_mode,
                        model_config=plan._model_config,
                        compression_ratio=1,
                        deterministic=plan._deterministic,
                        sort=plan._sort and not self.values,
                        values=self.values,
                        ordered=self.ordered,
                        out=out0,
                        out_values=vals0,
                        out_lengths=lens0,
                        _validate_numerics=False,
                        _filter_config={"flex_reduction": True}
                        if plan._paired_head_sum
                        else None,
                    )
                    self._template_engine = band0
                    self._template_keys, self._template_scales = keys, scale
                    engines = [band0]
                    for band in range(1, len(self.bands)):
                        engines.append(
                            _rebind_engine(
                                band0,
                                (
                                    (self.starts[0], self.starts[band]),
                                    (self.ends[0], self.ends[band]),
                                    (self._band_blocks[0], self._band_blocks[band]),
                                ),
                            )
                        )
                else:
                    engines = []
                    for band in range(len(self.bands)):
                        replacements = [
                            (self._template_keys, keys),
                            (self._template_scales, scale),
                            (self.starts[0], self.starts[band]),
                            (self.ends[0], self.ends[band]),
                        ]
                        if not single:
                            replacements.append(
                                (self._band_blocks[0], self._band_blocks[band])
                            )
                        engines.append(
                            _rebind_engine(self._template_engine, replacements)
                        )
                for engine in engines:
                    engine.run()
            except BaseException:
                (
                    self._template_engine,
                    self._template_keys,
                    self._template_scales,
                ) = prev_template
                raise
            self._pool_refs[key] = (keys, scale)
            self.engines[key] = engines
        self.engine = engines

    def _validate_layer(self, weights, q_scale, k_scale):
        """Enforce relu_fast and Qwen numerical contracts on replay; capturable."""
        plan = self.plan
        if plan._qwen:
            expected = torch.tensor(
                128**-0.5, device=weights.device, dtype=weights.dtype
            )
            bad = (weights != expected).any()
            if plan._qkv_dtype == "fp8":
                bad |= (k_scale != 1.0).any()
        else:
            mag = weights.float().abs()
            bad = (~(((mag == 0) | (mag >= 2**-125)) & (mag < float("inf")))).any()
        if plan._fast and plan._qkv_dtype != "fp8":
            bad |= (q_scale.view(torch.uint8) > 159).any() | (k_scale > 159).any()
        keep = ~bad
        torch.mul(self._staged_starts, keep, out=self.starts)
        torch.mul(self._staged_ends, keep, out=self.ends)
        plan._repair_error.bitwise_or_(bad.view(1).to(torch.int32) * 16)

    def run(self, out, *, weights=None, q_scale=None, k_scale=None):
        """Run the band engines on the staged inputs and publish the rows."""
        rows, engines, top_k = self.rows, self.engine, self.plan.top_k
        if self._check_numerics:
            self._validate_layer(weights, q_scale, k_scale)
        if self.ordered:
            self.plan._limit_order_stage(engines[0], rows)
        for engine in engines:
            engine.run()
        if len(engines) > 1:
            ids = torch.cat([e.output[:rows] for e in engines], 1)
            scores = torch.cat([e.output_values[:rows] for e in engines], 1)
            # Rank real entries above padding while preserving +inf and distinguishing
            # real -inf/NaN scores from finite extremes (-FLT_MAX in FP32).
            if scores.dtype == torch.float32:
                # 4-byte order-preserving int32 keys: +inf (+0x7F800000) > FLT_MAX >
                # 0 == -0 > -FLT_MAX > real -inf/NaN (-0x7F800000) > padding (INT32_MIN).
                bits = scores.view(torch.int32)
                mag = bits & _INT32_MAX
                rank = torch.where(bits < 0, -mag, mag)
                rank = torch.where(mag > 0x7F800000, -0x7F800000, rank)
                slots = rank.masked_fill(ids < 0, -(1 << 31)).topk(top_k, dim=1).indices
            else:
                lowest = torch.finfo(torch.float32).min
                rank = scores.float().nan_to_num(
                    nan=lowest, neginf=lowest, posinf=float("inf")
                )
                slots = rank.masked_fill(ids < 0, float("-inf")).topk(top_k, dim=1).indices
            chosen, picked = ids.gather(1, slots), scores.gather(1, slots)
            lengths = torch.stack([e.output_lengths[:rows] for e in engines]).sum(0)
            lengths = lengths.clamp(max=top_k)
            dead = torch.arange(top_k, device=ids.device) >= lengths[:, None]
            chosen.masked_fill_(dead, -1)
            picked.masked_fill_(dead, float("-inf"))
            if self.plan._sort:
                order = chosen.masked_fill(dead, _INT32_MAX).sort(1)
                chosen = order.values.masked_fill(dead, -1)
                picked = picked.gather(1, order.indices)
            self.ids[:rows] = chosen
            self.logits[:rows] = picked
            self.lengths[:rows] = lengths
        result = self.ids[:rows]
        if out is None:
            return result
        if out.data_ptr() != result.data_ptr():
            out.copy_(result)
        return out

    def valid_lengths(self):
        if self.lengths is not None:
            return self.lengths[: self.rows]
        # Sorted rows hold their valid indices first and -1 padding after.
        return (self.ids[: self.rows] >= 0).sum(1, dtype=torch.int32)
