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
        self.starts = torch.zeros((len(bands), cap), dtype=torch.int32, device=device)
        self.ends = torch.zeros_like(self.starts)
        self.engines, self.engine, self.rows = {}, None, 0
        if self.values:
            # Scores and lengths 4 and 8 * cap * top_k bytes after the indices:
            # the layout a single band's selector publishes into.
            words = cap * top_k
            block = torch.empty(2 * words + cap, dtype=torch.int32, device=device)
            self.ids = block[:words].view(cap, top_k)
            self.logits = (
                block[words : 2 * words]
                .view(plan._logits_dtype)[:words]
                .view(cap, top_k)
            )
            self.lengths = block[2 * words :]
            self.logits.fill_(float("-inf"))
            self.lengths.zero_()
        else:
            self.ids = torch.empty((cap, top_k), dtype=torch.int32, device=device)
            self.logits = self.lengths = None
        self.ids.fill_(-1)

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
        for band, (first, last) in enumerate(self.bands):
            start, end = lo[first], hi[last]
            live = end > start
            # The engine needs nondecreasing ends: an empty row takes the empty
            # range at the largest end above it, and so do capacity rows.
            seen = torch.where(live, end, -1).cummax(0).values
            above = torch.cat((torch.full_like(seen[:1], -1), seen[:-1]))
            bad |= (live & (end < above)).any()
            end = torch.where(live, end, above.clamp(min=0))
            self.starts[band, :rows] = torch.where(live, start, end)
            self.ends[band, :rows] = end
            self.starts[band, rows:] = end[-1]
            self.ends[band, rows:] = end[-1]
        keep = ~bad
        self.starts.mul_(keep)
        self.ends.mul_(keep)
        plan._state.error.copy_(bad.view(1).to(torch.int32) * MASK_ERROR)
        plan._repair_error.zero_()
        self.rows = rows
        return bad

    def prepare(self, key, keys, scale):
        """Select the band engines of a K/scale binding, building them eagerly."""
        engines = self.engines.get(key)
        if engines is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("prepare each K/k_scale binding before capture")
            from .kernels.selective_topk.api import ThrowawayTopK

            plan = self.plan
            single = len(self.bands) == 1
            engines = [
                ThrowawayTopK(
                    plan._state.q,
                    keys,
                    plan._state.weights,
                    self.starts[band],
                    self.ends[band],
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
                    # A single band publishes straight into the shared outputs.
                    out=self.ids if single else None,
                    out_values=self.logits if single else None,
                    out_lengths=self.lengths if single else None,
                    _filter_config={"flex_reduction": True}
                    if plan._paired_head_sum
                    else None,
                )
                for band in range(len(self.bands))
            ]
            for engine in engines:
                engine.run()
            self.engines[key] = engines
        self.engine = engines

    def run(self, out):
        """Run the band engines on the staged inputs and publish the rows."""
        rows, engines, top_k = self.rows, self.engine, self.plan.top_k
        if self.ordered:
            self.plan._limit_order_stage(engines[0], rows)
        for engine in engines:
            engine.run()
        if len(engines) > 1:
            ids = torch.cat([e.output[:rows] for e in engines], 1)
            scores = torch.cat([e.output_values[:rows] for e in engines], 1)
            # Rank real entries above padding; NaN scores were published as -inf.
            lowest = torch.finfo(torch.float32).min
            rank = scores.float().nan_to_num(nan=lowest, neginf=lowest)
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
        out.copy_(result)
        return out

    def valid_lengths(self):
        if self.lengths is not None:
            return self.lengths[: self.rows]
        # Sorted rows hold their valid indices first and -1 padding after.
        return (self.ids[: self.rows] >= 0).sum(1, dtype=torch.int32)
