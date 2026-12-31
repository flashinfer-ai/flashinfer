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

r"""Compare PrimsTS candidate (K2) or sample (K1) configurations on one GPU.

Quick start, from the repository root::

    # Paged decode, pooled and balanced: batch 8, Q1, 8192 keys, 64-key pages.
    python -m flashinfer.experimental.attn_scores.prims_ts.tools.bench_prims_ts_attn_score --kernel candidate --preset decode --num-heads 8

    # Time PrimsTS sample scoring through threshold publication.
    python -m flashinfer.experimental.attn_scores.prims_ts.tools.bench_prims_ts_attn_score --kernel sample --preset decode --num-heads 8 \
        --config k1.num_umma_stages=2

    # Time the prefill sample scorer through threshold publication.
    python -m flashinfer.experimental.attn_scores.prims_ts.tools.bench_prims_ts_attn_score --kernel sample --preset prefill \
        --query-rows 256 --num-heads 8 --compare-cutedsl

    # Preview a regular-METADATA decode sampler scheduling override without a GPU.
    python -m flashinfer.experimental.attn_scores.prims_ts.tools.bench_prims_ts_attn_score --kernel sample --preset decode \
        --num-heads 32 --config k1.sched_mode=regular --list-config

    # Prefill: one request, 8192 query rows, 32768 keys.
    python -m flashinfer.experimental.attn_scores.prims_ts.tools.bench_prims_ts_attn_score --preset prefill --num-heads 8

    # Diagnose fixed K2 with varying weights on compressed causal windows, not autotune.
    python -m flashinfer.experimental.attn_scores.prims_ts.tools.bench_prims_ts_attn_score --kernel candidate --preset prefill \
        --num-heads 4 --query-rows 8192 --kv-len 131072 --top-k 512 --math-mode relu_fast \
        --no-autotune --compression-ratio 4 --config k2.sched_mode=balanced --config k2.tile_q=128

    # Sweep two fields: the Dispatch baseline, then four combinations A to D;
    # one that resolves to the dispatch kernel joins Dispatch, timed once.
    python -m flashinfer.experimental.attn_scores.prims_ts.tools.bench_prims_ts_attn_score --preset decode --num-heads 8 \
        --config k2.tile_kv=128,256 --kv-per-work-item=512 --config k2.pdl=true,false

    # Preview the same sweep before spending GPU time: no GPU, no compile.
    python -m flashinfer.experimental.attn_scores.prims_ts.tools.bench_prims_ts_attn_score --preset decode --num-heads 8 \
        --config k2.tile_kv=128,256 --kv-per-work-item=512 --config k2.pdl=true,false --list-config

    # Keep the raw samples and identities; the path must not exist yet.
    python -m flashinfer.experimental.attn_scores.prims_ts.tools.bench_prims_ts_attn_score --preset decode --num-heads 8 \
        --output results/k2_decode.json

A run prints its tables and ends with ``BENCH_PASS``. Candidate mode is the
default. Sample mode uses CUPTI over grouped captures through K1 threshold
publication. Decode includes METADATA and candidate scheduling, whether fused
or separate. Prefill checks K1 against the CuTeDSL sampler, which
``--compare-cutedsl`` also times; decode checks the chain against the FP32 TopK
oracle. Use ``--config k1.FIELD=V1,V2``
for sampler tactics.
The full selective chain and Full + GVRv2 comparison are available in
``bench_mqa_topk.py``.

Workload
  - ``--num-heads`` is always required: the head count belongs to the model.
  - ``--preset decode`` or ``prefill`` sets the rest; explicit flags override it.
  - Without a preset, also give ``--batch``, ``--query-rows``, ``--kv-len``
    (compressed keys), ``--page-size``, ``--top-k`` and ``--math-mode``.

Routes (the workload picks one; every arm shares it)
  - Paged decode: Q1 on synthetic paged KV, or ``--preset decode --query-rows N``
    for N verify rows per request. Row t sees keys before
    ``max(0, length - next_n + t + 1)``. The production metadata/schedule
    stages run once outside timing; the timed graph is the count reset and K2.
  - Prefill: every other workload; the timed graph is the reset and K2.
  - Publication: ``k2.global_pooled=true`` is pooled (one record arena and
    reservation counter per row), ``false`` is banked. Decode dispatches pooled
    balanced publication by default.
  - ``--balanced`` (``k2.sched_mode=balanced``) applies to pooled paged decode;
    ``k2.split_kv`` then resolves to ``auto``.

Configs and arms
  - ``--config k2.FIELD=V1,V2`` overrides one K2 field after dispatch; ``auto``
    or ``none`` restores the route default. Every scalar ``AttnScoreConfig`` and
    ``AttnScoreTactic`` field is also a flag (``--tile-kv 256``) for all arms.
  - ``Dispatch``, the run without ``--config``, is the baseline (only
    ``k2.global_pooled`` stays, since it selects the route). The cartesian
    product of the comma lists follows as A, B, ... up to Z, in flag order.
  - A combination that resolves to the dispatch kernel joins Dispatch ("Same
    kernel as Dispatch") and is timed once; one that PrimsTS rejects is listed
    under "Skipped" with its reason. PrimsTS owns the validity rules; this
    script adds only the rules of its synthetic inputs and stages.
  - An arm on another input contract (heads, head dimension, page size, causal
    bounds) runs on its own inputs, with a note that it is not like for like.
  - ``--list-config`` resolves every arm on CPU for ``--gpu-arch`` and
    ``--num-sms``; a GPU run uses the actual device.

Timing
  - One block per arm, in label order: ``--warmup`` (0.1 s) of replays, then
    replay batches until ``--min-seconds`` (3 s); ``--pause-seconds`` (1)
    separates blocks. ``--replay-batch`` (64) launches share one host
    submission (1 for diagnosis); times are normalized to one replay.
    ``--timing-protocol block`` first measures A/A for every arm, then AB
    and reversed BA blocks, keeping Dispatch as the comparison baseline.
  - Headline: the median CUPTI K2 kernel
    interval over ``--activity-replays`` (3) batches recorded right after the
    measured window. Without CUPTI the run falls back to the reset + K2 CUDA
    events (``--activities required`` fails instead).
  - Verdict against the baseline (+ is faster): ``baseline``, ``identical to
    Dispatch`` (same config, cubins and admission), ``faster (>= 1%)``,
    ``slower (>= 1%)`` or ``within 1%``.

Admission and correctness
  - Each row admits its 2 x TopK highest dense scores.
  - ``--capacity`` defaults to the production prefill arena (6144 records per
    row at H8, TopK 512 and 32K keys) or 16 x TopK for paged decode; a row that
    overflows is reported, not an error.
  - Every row is checked against a dense reference three times before timing
    and once after. Inputs come from ``--seed``.

Report and output
  - Tables: skipped combinations, configs that match and differ (``*`` marks a
    value changed from dispatch), timing, correctness, then per-kernel times
    with ``-v`` (union includes PDL waits; exclusive excludes overlap).
  - Stages compile through the PrimsTS persistent CuTe-DSL cache; the Compile
    column shows ``hit`` or compile + load seconds, and REG/STACK come from the
    cached object file.
  - ``--output PATH`` (the path must not exist) writes one JSON object:
    resolved and dispatch configs, skipped combinations, samples and clocks,
    cubin and source identities, cache results, activities and correctness.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import functools
import hashlib
import itertools
import json
import math
import re
import string
import sys
import time
import typing
from dataclasses import asdict, fields, replace
from pathlib import Path

import torch

from flashinfer import FP8MQATopKWrapper, FP8PagedMQATopKWrapper
from flashinfer.experimental.attn_scores.indexer_config import (
    validate_uniform_query_weight,
)
from flashinfer.experimental.attn_scores.prims_ts import (
    attn_score_decode_binding as decode_binding,
    attn_score_prefill_binding as prefill_binding,
)
from flashinfer.experimental.attn_scores.prims_ts.attn_score_config import (
    AttnScoreArchitectures,
    AttnScoreConfig,
    StrEnum,
    TacticRejected,
    attn_score_arch,
)
from flashinfer.experimental.attn_scores.prims_ts.attn_score_prefill_binding import (
    prefill_capacity,
)
from flashinfer.experimental.attn_scores.prims_ts.attn_score_shortlists import (
    parse_shortlists,
    resolved_kernel_names,
    serving_key,
    shortlist,
    use_probe_table,
)
from flashinfer.experimental.attn_scores.prims_ts.attn_score_tactics import (
    AttnScoreTactic,
    use_tactic,
)
from flashinfer.experimental.attn_scores.prims_ts.sample.attn_score_tactics import (
    GATHER_DEPTH_REMOVED,
    SamplerTactic,
)
from flashinfer.experimental.attn_scores.prims_ts.sample.gmem_out_resources import (
    ThresholdOutLayout,
)
from flashinfer.experimental.attn_scores.prims_ts.tools.benchmark_utils import (
    TIMING_SCRIPT,
    K2Verdict as K2Verdict,
    _activity_stage,
    _capture_replays,
    _diagnostic_clocks,
    _per_call_activities,
    _save_result,
    _time_arms,
    _verdict,
    build_prefill_tensors,
    check_topk_equivalence,
    graph_activities,
    public_chain_autotune,
    source_identity,
)
from flashinfer.experimental.attn_scores.prims_ts.tools.decode_benchmark_inputs import (
    build_decode_inputs,
)


r"""Shared sweep geometry, stage compilation, and benchmark reports."""


BENCH_CLI = Path(__file__).resolve()


def time_stage_arms(args, replays, **stage_options):
    """Run the same block protocol on prepared K1, K2 or chain arms."""
    return _time_arms(
        replays,
        warmup_seconds=args.warmup,
        min_seconds=args.min_seconds,
        pause_seconds=args.pause_seconds,
        replay_batch=args.replay_batch,
        **stage_options,
    )


@dataclasses.dataclass(frozen=True, kw_only=True)
class SweepProblem:
    """Workload dimensions with explicit cell names and key intervals."""

    # NOTE: must sort field names alphabetically; each must write comment under 2 lines x 100 chars.

    # Requests; None takes the phase default.
    batch: int | None = None
    # First key of the swept key interval.
    key_start: int = 0
    # Compressed keys per request.
    kv_len: int
    # Score math policy; None takes the scorer default.
    math_mode: str | None = None
    # Query heads per token.
    num_heads: int
    # Tokens per KV page; None for contiguous prefill.
    page_size: int | None = None
    # Workload phase: prefill, decode, mixed_decode or mixed_prefill.
    phase: str
    # Query rows per request; None takes the phase default.
    query_rows: int | None = None
    # Selected keys per query row; None takes the sweep default.
    top_k: int | None = None

    def __post_init__(self):
        defaults = {
            "prefill": (1, 8192),
            "decode": (148, 1),
            "mixed_decode": (None, 1),
            "mixed_prefill": (None, 8),
        }
        if self.phase not in defaults:
            raise ValueError("unsupported workload phase")
        batch, rows = defaults[self.phase]
        if self.batch is None:
            object.__setattr__(self, "batch", batch)
        if self.query_rows is None:
            object.__setattr__(self, "query_rows", rows)
        if any(
            value is None or value <= 0
            for value in (self.num_heads, self.kv_len, self.batch, self.query_rows)
        ):
            raise ValueError("workload dimensions must be positive")
        if self.page_size is not None and self.page_size <= 0:
            raise ValueError("page size must be positive")
        if self.math_mode not in (None, "relu_fast", "relu_strict"):
            raise ValueError("unsupported math mode")
        if not 0 <= self.key_start < self.kv_len:
            raise ValueError("key interval must be nonempty and nonnegative")
        if self.top_k is not None and (type(self.top_k) is not int or self.top_k <= 0):
            raise ValueError("top_k must be a positive integer")


def with_cell_overrides(tactic, overrides, phase):
    """Apply benchmark overrides and store decode METADATA at offer level."""
    result = dict(tactic)
    for stage, values in overrides.items():
        if stage not in ("k1", "k2"):
            raise ValueError(f"unknown cell tactic stage {stage!r}")
        cls = AttnScoreTactic if stage == "k2" else SamplerTactic
        allowed = {
            f.name
            for f in fields(cls)
            if not f.name.startswith("_")
            and f.metadata.get("tunable", True)
            and f.name not in ("name", "backend", "tma_gather")
        }
        if invalid := values.keys() - allowed:
            raise ValueError(
                f"{stage}.{min(invalid)} is outside the public cell tactics"
            )
        if stage == "k2" and phase == "decode" and "inline_balanced" in values:
            values = dict(values)
            if values.pop("inline_balanced") is False:
                result["inline_meta"] = False
            else:
                result.pop("inline_meta", None)
        section = "k1_sample" if stage == "k1" else "k2_candidate"
        if values:
            result[section] = {**result.get(section, {}), **values}
        if stage == "k1" and phase == "decode":
            result["route"] = "sampled"
    return result


def preview_cell(
    path,
    *,
    arch_name,
    rows,
    keys,
    heads,
    dim,
    next_n,
    page_size,
    top_k,
    math_mode,
    compression_ratio,
    in_dtype,
    out_dtype,
    autotune,
    config_offers=(),
    base_tactic=None,
    live_plans=None,
    uniform_query_weight=False,
):
    """Preview the CPU binder and list the offers eligible for live autotuning."""
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_plans import (
        decode_shape,
        decode_shortlist_with_one_wave,
        one_wave_fits,
        pool_pages,
        prefill_binding_for,
        prefill_offers,
        resolve_decode_offer,
        resolve_decode_plan,
        resolve_prefill_plan,
    )

    from flashinfer.experimental.attn_scores._selective_math_policy import (
        base_relu_math_mode,
    )

    native = math_mode == "native_fp16"
    relu_mode = base_relu_math_mode(math_mode)
    arch = AttnScoreArchitectures.targets.get(arch_name, AttnScoreArchitectures.default)
    key = serving_key(
        arch_name,
        heads,
        dim,
        keys,
        rows=rows,
        sms=arch.num_sms,
        top_k=top_k,
        math_mode=relu_mode,
        next_n=next_n,
        qkv_dtype=in_dtype,
        logits_dtype="fp32" if native else out_dtype,
        uniform_query_weight=uniform_query_weight,
    )
    raw_table = Path(path).read_bytes()
    parsed = parse_shortlists(json.loads(raw_table))
    tactics = shortlist(key, parsed)
    if not tactics:
        raise ValueError(f"the draft shortlist has no cell for {key}")
    if next_n is not None:
        shape = decode_shape(
            arch,
            rows=rows,
            keys=keys,
            heads=heads,
            next_n=next_n,
            page_size=page_size,
            top_k=top_k,
            math_mode=math_mode,
            compression_ratio=compression_ratio,
            uniform_query_weight=uniform_query_weight,
        )
        pages = pool_pages(shape)
        incumbent_offer = resolve_decode_offer(
            replace(shape, math_mode=relu_mode) if native else shape,
            num_pages=pages,
        )
        # Live autotuning also offers a one-wave variant after the table rows.
        tactics, one_wave_indices = decode_shortlist_with_one_wave(
            shape, max_tile_q=incumbent_offer.k2.tile_q, base=tactics
        )
    else:
        with use_probe_table(parsed):
            binding = prefill_binding_for(
                arch,
                heads=heads,
                rows=rows,
                keys=keys,
                top_k=top_k,
                math_mode=relu_mode,
                compression_ratio=compression_ratio,
                uniform_query_weight=uniform_query_weight,
            )
            tactics = prefill_offers(binding)
    records, rejected = [], []

    def bind(tactic, index, *, arm=None, overrides=None):
        record = dict(route="sampled", config=tactic)
        if arm is None:
            record["tactic"] = index
        else:
            record.update(arm=arm, overrides=overrides)
        try:
            if next_n is not None:
                resolved = resolve_decode_plan(
                    shape,
                    tactic,
                    incumbent_offer,
                    num_pages=pages,
                    unit_scale=uniform_query_weight and heads == 4,
                )
                plan = resolved.plan
                if (
                    index is not None
                    and index in one_wave_indices
                    and not one_wave_fits(shape, plan)
                ):
                    raise TacticRejected("one-wave offer exceeds one wave")
                if resolved.sampler is not None:
                    scorer, grid, choice = resolved.sampler
                    config = scorer.cfg
                    if overrides and "k1" in overrides:
                        record["k1_tactic"] = asdict(plan.sampler)
                        record["k1_config"] = asdict(config)
                        record["k1_proposal"] = choice.proposal
                    record["k1"] = dict(
                        implementation=choice.implementation,
                        tma_gather=bool(choice.tma_gather),
                        grid_ctas=grid,
                        tile_q=config.tile_q,
                        kv_stages=config.num_kv_stages,
                        umma_stages=config.num_umma_stages,
                    )
                record["kernel_names"] = resolved.kernel_names
            else:
                resolved = resolve_prefill_plan(binding, records=(tactic,))
                plan = resolved.plan
                k2 = (
                    prefill_binding.fp16_prefill_offer(
                        resolved.k2,
                        unit_scale=uniform_query_weight and heads == 4,
                        resident=True,
                    )[0]
                    if native
                    else resolved.k2
                )
                record["k1_tactic"] = (
                    asdict(plan.sampler) if plan.sampler is not None else None
                )
                record["kernel_names"] = resolved_kernel_names(k2=k2)
            if overrides and (values := overrides.get("k2")):
                cfg = plan.kernel.cfg if next_n is not None else k2
                ConfigResolver._checked_config(
                    cfg,
                    {
                        name: value
                        for name, value in values.items()
                        if value is not None and hasattr(cfg, name)
                    },
                )
        # Binders reject illegal offers with TacticRejected, as the live offer
        # filters do. Other errors are bugs and must propagate.
        except TacticRejected as error:
            record["ineligible"] = str(error)
            rejected.append(record)
        else:
            records.append(record)
            if live_plans is not None and arm is not None and next_n is not None:
                live_plans[arm] = plan

    for index, tactic in enumerate(tactics):
        bind(tactic, index)
        if records and not autotune:
            break
    if not records:
        raise ValueError(f"no legal tactic for {key}: {rejected[0]['ineligible']}")
    base = records[0]["config"]
    if base_tactic is not None:
        matching = [r for r in records if r["tactic"] == base_tactic]
        if not matching:
            raise ValueError(f"served tactic {base_tactic} does not bind in this table")
        base = matching[0]["config"]
    for arm, overrides in (config_offers or {}).items():
        bind(
            with_cell_overrides(base, overrides, key.phase),
            None,
            arm=arm,
            overrides=overrides,
        )
    return dict(
        key=asdict(key),
        mode="eligible candidates" if autotune else "first legal tactic",
        cpu_preview=True,
        table_sha256=hashlib.sha256(raw_table).hexdigest(),
        candidates=records,
        rejected=rejected,
    )


class ConfigSweep:
    """``--config`` overrides: ordered ``(stage, field, values)`` entries.

    A comma list sweeps a field; the arms are the cartesian product of every
    list in flag order, first value first.
    """

    def __init__(self, items, *, stage_name="k2"):
        self.entries, seen = [], set()
        for item in items:
            try:
                path, text = item.split("=", 1)
                stage, field = path.split(".", 1)
            except ValueError:
                raise ValueError(
                    f"config {item!r}: expected STAGE.FIELD=V1[,V2,...]"
                ) from None
            if stage != stage_name and stage_name == "k1":
                raise ValueError(f"{path}: sample mode accepts only k1 fields")
            if stage not in ("k1", "k2") or (stage_name and stage != stage_name):
                raise ValueError(
                    f"{path}: only k2 fields are configurable (the BALANCE schedule "
                    "takes k2.kv_per_work_item and k2.tile_kv); use "
                    "bench_mqa_topk.py for the selective chain"
                )
            if path == "k1.gather_depth":
                raise ValueError(GATHER_DEPTH_REMOVED)
            if path in seen:
                raise ValueError(
                    f"{path}: given more than once; list every value in one "
                    f"--config {path}=V1,V2"
                )
            seen.add(path)
            self.entries.append((stage, field, self._values(path, text)))

    @staticmethod
    def _values(path, text):
        values = []
        for part in text.split(","):
            part = part.strip()
            if not part:
                raise ValueError(f"{path}: empty value in {text!r}")
            try:
                values.append(json.loads(part))
            except json.JSONDecodeError:
                values.append(part)
        return values

    def stage_values(self):
        """One arm's overrides; a comma list must first be expanded into arms."""
        result = {}
        for stage, field, values in self.entries:
            if len(values) > 1:
                raise ValueError(
                    f"{stage}.{field}: a comma list selects several arms; "
                    "resolve each arm from arm_args"
                )
            result.setdefault(stage, {})[field] = values[0]
        return result

    def combos(self, args):
        """Per-arm copies of ``args``, one per combination, in product order."""
        _check_arm_count(math.prod(len(values) for _, _, values in self.entries))
        combos = []
        for combo in itertools.product(*(values for _, _, values in self.entries)):
            arm = copy.copy(args)
            arm._auto_fields = set()
            pairs = list(zip(self.entries, combo, strict=True))
            arm.config = [
                f"{stage}.{field}={json.dumps(value)}"
                for (stage, field, _), value in pairs
            ]
            arm.swept = {
                f"{stage}.{field}": value
                for (stage, field, values), value in pairs
                if len(values) > 1
            }
            combos.append(arm)
        return combos

    @staticmethod
    def overrides(arm):
        """An arm's ``--config`` values by path, for skipped-config reports."""
        return arm.swept or {
            f"{stage}.{field}": values[0]
            for stage, field, values in ConfigSweep(arm.config).entries
        }

    @staticmethod
    def baseline(arm):
        """The dispatch kernel: ``arm`` without its ``--config`` overrides.

        ``k2.global_pooled`` stays applied: it selects the publication (banked
        or pooled) and with it the route that every arm of the run shares.
        """
        base = copy.copy(arm)
        base._auto_fields = set()
        base.config = [
            item for item in arm.config if item.startswith("k2.global_pooled=")
        ]
        base.swept = {}
        # Combinations that resolve to this kernel; supported_arms fills it.
        base.same_as = []
        return base


def _stage_values(items):
    """One arm's overrides; a comma list must first be expanded by arm_args."""
    return ConfigSweep(items).stage_values()


def _arm_combos(args):
    """Expand ``--config`` comma lists into per-arm namespaces, product order."""
    return ConfigSweep(args.config).combos(args)


# Label of the baseline arm that times the dispatch kernel.
DISPATCH = "Dispatch"


def _check_arm_count(count):
    if count > len(string.ascii_uppercase):
        raise ValueError(
            f"config: {count} arms exceed 26 (A-Z); sweep larger grids with "
            "python -m flashinfer.experimental.attn_scores.prims_ts.tools.tune_prims_ts_attn_score"
        )


def _label_arms(combos):
    _check_arm_count(len(combos))
    return dict(zip(string.ascii_uppercase, combos, strict=False))


def arm_args(args):
    """Expand ``--config`` comma lists into arms A, B, ... in product order."""
    return _label_arms(_arm_combos(args))


def _decode_route(args):
    """Q1 paged inputs use decode; its preset also accepts verify rows.

    With ``--preset decode``, ``query_rows`` is the request's ``next_n``.
    All sweep arms share these workload flags.
    """
    return bool(args.page_size) and (args.query_rows == 1 or args.preset == "decode")


def _max_kv_len(args):
    """Paged decode buffer capacity in compressed keys; ``--kv-len`` when unset."""
    capacity = getattr(args, "max_kv_len", None)
    return args.kv_len if capacity is None else capacity


def _decode_compression_ratio(args):
    ratio = getattr(args, "compression_ratio", None)
    return 4 if ratio is None else ratio


def _compile_options(arch, kernel=None):
    """Production compile options of a PrimsTS stage.

    The persistent cache keys the options, so the bench adds nothing that
    production does not pass. Only an unpersisted compile keeps its cubin in
    process, the one place its identity can come from.
    """
    from flashinfer.jit.cute_dsl_core import cute_dsl_cache_disabled
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_compile_cache import (
        ptxas_register_flags,
    )

    options = f"--enable-tvm-ffi --gpu-arch {arch}"
    options += ptxas_register_flags(kernel)
    return options + (" --keep-cubin" if cute_dsl_cache_disabled() else "")


def _resource_usage(cubins):
    """cuobjdump resource usage (REG, STACK, ...) of the stage cubins."""
    import shutil
    import subprocess
    import tempfile

    tool = shutil.which("cuobjdump")
    if tool is None:
        raise RuntimeError("cuobjdump is required for benchmark REG/STACK evidence")
    if not cubins:
        raise RuntimeError("no CUDA ELF found for benchmark identity/resources")
    reports = []
    with tempfile.TemporaryDirectory(prefix="primsts-scorer-") as directory:
        for index, cubin in enumerate(cubins):
            path = Path(directory) / f"{index}.cubin"
            path.write_bytes(cubin)
            reports.append(
                subprocess.run(
                    [tool, "--dump-resource-usage", str(path)],
                    check=True,
                    capture_output=True,
                    text=True,
                ).stdout
            )
    return "".join(reports)


def _cached_stage(name, resolve, compile_kernel):
    """Compile or load one stage through the PrimsTS persistent compile cache.

    ``resolve(compile_fn)`` is the production cache entry point; it calls
    ``compile_fn`` only on a miss. Hit and miss both load the cached object
    file, whose embedded cubin gives the stage's SHA-256 and resource usage;
    with persistence off, the in-process compile provides the cubin.
    """
    import cutlass.cute as cute

    from flashinfer.experimental.attn_scores.prims_ts.tools.benchmark_utils import (
        object_cubins,
    )

    compiled, loaded = [], []
    original = cute.runtime.load_module

    def compile_fn():
        compiled.append(compile_kernel())
        return compiled[-1]

    def load_module(path, *args, **kwargs):
        module = original(path, *args, **kwargs)
        loaded.append(Path(path))
        return module

    started = time.perf_counter()
    cute.runtime.load_module = load_module
    try:
        fn = resolve(compile_fn)
    finally:
        cute.runtime.load_module = original
    seconds = time.perf_counter() - started
    if loaded:
        cubins = object_cubins(loaded[-1])
    else:
        raw = getattr(compiled[-1], "__cubin__", None) if compiled else None
        if isinstance(raw, str):
            raw = Path(raw).read_bytes()
        exposed = isinstance(raw, (bytes, bytearray)) and raw.startswith(b"\x7fELF")
        cubins = [bytes(raw)] if exposed else []
    return fn, dict(
        stage=name,
        cubin_hash_format="cuda-elf-including-program-headers-v2",
        object_paths=[str(path) for path in loaded],
        cache=("miss" if loaded else "uncached") if compiled else "hit",
        compile_seconds=seconds,
        cubin_sha256=hashlib.sha256(b"".join(cubins)).hexdigest() if cubins else None,
        resources=_resource_usage(cubins),
    )


def _cupti_missing(mode):
    """Why CUPTI intervals are unavailable, or None; ``required`` fails early."""
    if mode == "off":
        return "activities off"
    try:
        from cupti import cupti  # noqa: F401
    except ImportError:
        if mode == "required":
            raise ValueError(
                "activities: cupti-python is required by --activities required"
            ) from None
        return "CUPTI unavailable"
    return None


def _shared_scope(blocks):
    """The timing scope of every arm, or the distinct scopes joined by ``; ``."""
    return "; ".join(
        dict.fromkeys(
            block.get("timing_scope", "complete graph (CUDA events)")
            for block in blocks.values()
        )
    )


def _static_environment(identity):
    """Snapshot source/toolchain provenance once before a frozen-source run."""
    import importlib.metadata

    return dict(
        revision=identity["commit"],
        dirty=identity["dirty"],
        command=sys.argv,
        benchmark_sha256=identity["script_sha256"],
        dsl_version=importlib.metadata.version("nvidia-cutlass-dsl"),
        tvm_ffi_version=importlib.metadata.version("apache-tvm-ffi"),
        torch_version=torch.__version__,
        cuda_version=torch.version.cuda,
    )


def _gpu_environment():
    """Read the device and current clocks outside the timing loop."""
    import pynvml

    pynvml.nvmlInit()
    device = torch.cuda.get_device_properties(torch.cuda.current_device())
    gpu_uuid = str(device.uuid)
    if not gpu_uuid.startswith("GPU-"):
        gpu_uuid = "GPU-" + gpu_uuid
    handle = pynvml.nvmlDeviceGetHandleByUUID(gpu_uuid.encode())
    return dict(
        gpu_uuid=gpu_uuid,
        sm_clock_mhz=pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM),
        memory_clock_mhz=pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_MEM),
        gpu_name=device.name,
    )


def _print_table(title, headers, rows):
    """Print text columns left-justified and numeric columns right-justified."""
    rows = [[str(cell) for cell in row] for row in rows]
    numeric = [
        all(re.fullmatch(r"[-+]?[\d.]+%?( \*)?|-", row[i]) for row in rows)
        if rows
        else False
        for i in range(len(headers))
    ]
    widths = [
        max(len(cell) for cell in (header, *(row[i] for row in rows)))
        for i, header in enumerate(headers)
    ]

    def line(cells):
        return "  ".join(
            cell.rjust(width) if right else cell.ljust(width)
            for cell, width, right in zip(cells, widths, numeric, strict=True)
        ).rstrip()

    print(f"\n{title}")
    print(line(headers))
    print(line(["-" * width for width in widths]))
    for row in rows:
        print(line(row))


def _config_text(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    return "null" if value is None else str(value)


r"""PrimsTS candidate, sampler and public-chain workloads."""


# Unwritten pooled record sentinel; its key index exceeds every valid row.
_RECORD_POISON = 0x5151515151515151


def _requested_work_item(args):
    """The K2 work-item length the user asked for, before any arm resolved it."""
    return getattr(
        args, "requested_kv_per_work_item", getattr(args, "kv_per_work_item", None)
    )


def supported_arms(args, arch, sms, *, resolve=None, allow_empty=False, labelled=True):
    """Label the combinations that resolve; report the others as skipped.

    With ``--config``, a labelled run times the dispatch kernel first, as the
    ``Dispatch`` baseline, then the combinations A, B, ... in product order; a
    combination that resolves to the dispatch kernel joins the baseline
    (``same_as``) rather than being timed twice. A combination whose K2
    config is rejected before compiling is dropped rather than stopping the
    sweep. API callers may supply a public-path resolver and request
    unlabelled, empty results; they get no baseline arm.
    """
    kept, skipped = [], []
    combos = _arm_combos(args)
    baseline = None
    if labelled and resolve is None and args.config:
        base = ConfigSweep.baseline(combos[0])
        try:
            baseline = resolve_configs(copy.copy(base), arch, sms)[2]
        except TacticRejected:
            # Without a resolvable dispatch kernel, A is the baseline.
            baseline = None
        else:
            kept.append(base)
    for arm in combos:
        try:
            resolved = (resolve or resolve_configs)(
                arm if resolve else copy.copy(arm), arch, sms
            )
        except TacticRejected as error:
            skipped.append(
                dict(
                    config=ConfigSweep.overrides(arm),
                    reason=str(error).replace("\n", " "),
                )
            )
        else:
            if baseline is not None and resolved[2] == baseline:
                base.same_as.append(ConfigSweep.overrides(arm))
            else:
                kept.append(arm)
    # A baseline alone compares nothing: the sweep needs a supported
    # combination of its own, possibly one that joined the baseline.
    own = len(kept) - 1 + len(base.same_as) if baseline is not None else len(kept)
    if not own:
        kept = []
    if not kept and not allow_empty:
        raise ValueError(
            skipped[0]["reason"]
            if len(skipped) == 1
            else f"no supported config among {len(skipped)} combinations; "
            f"first: {skipped[0]['reason']}"
        )
    if not labelled:
        return kept, skipped
    if baseline is not None and kept:
        return {DISPATCH: kept[0], **_label_arms(kept[1:])}, skipped
    return _label_arms(kept), skipped


def _baseline_label(arms):
    """The first arm is the baseline: ``Dispatch`` when the run has one, else A."""
    return next(iter(arms))


def _print_same_as(arms):
    same = getattr(arms.get(DISPATCH), "same_as", None)
    if same:
        print(
            "Same kernel as Dispatch, timed once: "
            + "; ".join(
                ", ".join(
                    f"{name}={_config_text(value)}" for name, value in item.items()
                )
                for item in same
            )
        )


def _print_skipped(skipped):
    if skipped:
        _print_table(
            f"Skipped {len(skipped)} unsupported configs",
            ["Config", "Reason"],
            [
                [
                    ", ".join(
                        f"{name}={_config_text(value)}"
                        for name, value in item["config"].items()
                    )
                    or "-",
                    item["reason"],
                ]
                for item in skipped
            ],
        )


def _candidate_rows(args, cfg):
    """K2 output rows: paged decode rows, or every request's padded query tiles."""
    if _decode_route(args):
        return args.batch * args.query_rows
    return -(-args.query_rows // cfg.tile_q) * cfg.tile_q * args.batch


def _request_offsets(args):
    """First token of each request in the concatenated contiguous keys."""
    return [request * args.kv_len for request in range(args.batch)]


def _prefill_binding(args, target, rows, keys, capacity):
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_plans import (
        prefill_binding_for,
    )

    return prefill_binding_for(
        target,
        heads=args.num_heads,
        rows=rows,
        keys=keys,
        top_k=args.top_k,
        math_mode=args.math_mode,
        compression_ratio=_decode_compression_ratio(args),
        capacity=capacity,
        uniform_query_weight=bool(
            getattr(args, "uniform_query_weight", _uniform_query_weights(args))
        ),
    )


class ConfigResolver:
    """Resolve one arm's K2 config, tactic and stage plan before any compilation.

    PrimsTS owns the validity rules: ``AttnScoreConfig`` validators, the
    tactic, the kernel constructor, the decode wrapper's dispatch and
    ``AttnScoreConfig.candidate_buffers`` reject a combination here, so
    ``--list-config`` and the skipped list see it before compiling. This class
    routes the arm to the matching PrimsTS resolver, applies ``--config k2.*``
    and adds only the rules of this script's own stages (``_bench_rules``).
    """

    def __init__(self, args, arch, sms):
        self.args, self.arch, self.sms = args, arch, sms
        self.paged = _decode_route(args)

    # -- --config k2.* values -------------------------------------------------

    @staticmethod
    def field_types(annotation):
        """Scalar types a config annotation accepts; string enums count as ``str``."""
        return tuple(
            str if isinstance(kind, type) and issubclass(kind, StrEnum) else kind
            for kind in (typing.get_args(annotation) or (annotation,))
        )

    @classmethod
    def coerce(cls, path, value, default, annotation=None):
        """Check one ``--config`` value against its field type; auto/none mean None."""
        if value in ("auto", "none"):
            value = None
        kinds = cls.field_types(annotation)
        kind = next((t for t in kinds if t in (bool, int, float, str)), type(default))
        if value is None:
            if default is not None and type(None) not in kinds:
                raise ValueError(f"{path}: null/auto is not supported")
        elif kind in (bool, int, float, str) and (
            not isinstance(value, kind)
            or (kind in (int, float) and isinstance(value, bool))
        ):
            raise ValueError(f"{path}: expected {kind.__name__}, got {value!r}")
        return value

    @staticmethod
    def annotations():
        """Type annotation of every configurable K2 field."""
        fields = AttnScoreTactic.configurable_annotations()
        fields["capacity"] = typing.Optional[int]
        return fields

    def _apply_overrides(self):
        """Copy ``--config k2.*`` onto the arm; the input contract stays on its flags."""
        args = self.args
        overrides = _stage_values(args.config)
        fields = self.annotations()
        semantic = {
            name: getattr(args, name) for name in ("num_heads", "head_dim", "page_size")
        }
        args._auto_fields = getattr(args, "_auto_fields", set())
        if getattr(
            args, "uniform_query_weight", None
        ) is None and _uniform_query_weights(args):
            args.uniform_query_weight = True
        for field, value in overrides.get("k2", {}).items():
            if field not in fields:
                raise ValueError(f"k2.{field}: unknown field; see --list-config")
            value = self.coerce(
                f"k2.{field}", value, getattr(args, field, None), fields[field]
            )
            if field in semantic and value != semantic[field]:
                raise ValueError(
                    f"k2.{field}: use --{field.replace('_', '-')} to change the input contract"
                )
            setattr(args, field, value)
            if field == "kv_per_work_item":
                args.requested_kv_per_work_item = value
            if value is None:
                args._auto_fields.add(field)
        if getattr(args, "uniform_query_weight", False) and not _constant_head_weights(
            args
        ):
            raise ValueError(
                "k2.uniform_query_weight: requires --head-weights uniform or constant"
            )

    # -- candidate capacity ---------------------------------------------------

    prefill_capacity = staticmethod(prefill_capacity)

    # -- the whole resolution -------------------------------------------------

    def resolve(self):
        """Return ``(cfg, tactic, plan)``; raise ValueError for an unsupported arm."""
        from flashinfer.experimental.attn_scores.prims_ts.attn_score_decode import (
            BalancedCandidateSchedule,
        )
        from flashinfer.experimental.attn_scores.prims_ts.attn_score_kernel import (
            PrimsTSFP8MQASelectiveLogitsKernel,
        )
        from flashinfer.experimental.attn_scores.prims_ts.attn_score_prefill import (
            direct_prefill_shape_supported,
        )

        args, arch, sms, paged = self.args, self.arch, self.sms, self.paged
        self._apply_overrides()
        if arch not in AttnScoreArchitectures.targets:
            raise ValueError(
                f"gpu_arch: unsupported target {arch!r}; use {tuple(AttnScoreArchitectures.targets)}"
            )
        if not direct_prefill_shape_supported(args.num_heads):
            raise ValueError("num_heads: PrimsTS does not support this head geometry")
        default_capacity = args.capacity is None
        if default_capacity:
            args.capacity = (
                16 * args.top_k
                if paged
                else self.prefill_capacity(
                    args.num_heads, args.top_k, args.batch * args.kv_len
                )
            )
        unit = _requested_work_item(args)
        try:
            if paged:
                cfg, tactic, unit = self._decode_config()
            elif args.global_pooled:
                raise ValueError("pooled publication requires paged decode")
            else:
                cfg, tactic = self._prefill_config()
        except TacticRejected as error:
            raise TacticRejected(f"k2: {error}") from None
        except (ValueError, AssertionError) as error:
            raise ValueError(f"k2: {error}") from None
        try:
            PrimsTSFP8MQASelectiveLogitsKernel.from_config(
                cfg, sms, allow_serial_accumulator=True
            )
        except TacticRejected:
            raise
        except (ValueError, AssertionError) as error:
            raise ValueError(f"k2: {error}") from None
        if default_capacity:
            if cfg.banked_raster:
                args.capacity = prefill_binding.raster_capacity(cfg, args.top_k)
            # The production prefill width is a multiple of 256 records and the
            # decode default of 16 x TopK fills whole bank pairs; a config that
            # needs another multiple rounds the default up.
            multiple = cfg.capacity_multiple
            args.capacity = -(-args.capacity // multiple) * multiple
        try:
            cfg.candidate_buffers(
                _candidate_rows(args, cfg), args.capacity, _request_offsets(args)
            )
        except ValueError as error:
            raise ValueError(f"k2: {error}") from None
        if (
            cfg.sched == "balanced"
            and BalancedCandidateSchedule.smem_bytes(
                args.batch * math.ceil(args.query_rows / cfg.tile_q),
            )
            > cfg.smem_capacity
        ):
            raise ValueError("k2: balanced prefix exceeds the shared-memory budget")
        cfg = self._bench_rules(cfg)
        if not paged and unit is None:
            unit = getattr(self, "_prefill_launch_unit", None)
            if unit is None:
                unit = prefill_binding.work_item_length(
                    cfg, args.batch * args.query_rows, sms, arch, tactic
                )
        args.kv_per_work_item = cfg.work_item_length(unit)
        plan = {
            "schedule": {"kv_per_work_item": args.kv_per_work_item},
            "k2": {
                **dataclasses.asdict(cfg),
                **{
                    k: v
                    for k, v in dataclasses.asdict(tactic).items()
                    if k not in dataclasses.asdict(cfg)
                },
            },
        }
        plan["k2"]["capacity"] = args.capacity
        # Derived from the publication layout; the counts buffer width.
        plan["k2"]["num_count_segments"] = cfg.num_count_segments
        if paged:
            plan["metadata"] = dict(
                next_n=args.query_rows, tile_q=cfg.tile_q, max_kv_len=_max_kv_len(args)
            )
        return cfg, tactic, plan

    # -- route resolvers ------------------------------------------------------

    def _prefill_cell_config(self, target, rows, keys, capacity):
        """Bind one prefill request as the wrapper and the tuner preview do.

        Public cell fields join the served offer before binding, so derived
        values (stage unroll, stages) match the wrapper's.
        """
        from flashinfer.experimental.attn_scores.prims_ts.attn_score_plans import (
            prefill_offers,
            resolve_prefill_plan,
        )

        args = self.args
        binding = _prefill_binding(args, target, rows, keys, capacity)
        public = {
            field.name: getattr(args, field.name, None)
            for field in dataclasses.fields(AttnScoreTactic)
            if not field.name.startswith("_")
            and (
                getattr(args, field.name, None) is not None
                or field.name in getattr(args, "_auto_fields", ())
            )
        }
        served = getattr(args, "base_tactic", None)
        for index, record in enumerate(prefill_offers(binding)):
            if served is not None and index != served:
                continue
            try:
                resolved = resolve_prefill_plan(binding, records=(record,))
            except TacticRejected:
                if served is not None:
                    raise
                continue
            if public:
                record = with_cell_overrides(record, {"k2": public}, "prefill")
                resolved = resolve_prefill_plan(binding, records=(record,))
            self._prefill_launch_unit = resolved.plan.kv_per_work_item
            return resolved.k2
        if served is not None:
            raise ValueError(f"autotuned prefill tactic {served} does not bind")
        return binding.incumbent[0]

    def _prefill_config(self):
        """Contiguous prefill: the production prefill dispatcher, then overrides."""
        from flashinfer.experimental.attn_scores.prims_ts.attn_score_plans import (
            prefill_dispatch_config,
        )

        args, sms = self.args, self.sms
        target = AttnScoreArchitectures.targets[self.arch]
        if sms and sms != target.num_sms:
            target = dataclasses.replace(target, num_sms=sms)
        rows, keys = args.batch * args.query_rows, args.batch * args.kv_len
        capacity = args.capacity or self.prefill_capacity(
            args.num_heads, args.top_k, keys
        )
        requested = {
            field.name: getattr(args, field.name)
            for field in dataclasses.fields(AttnScoreConfig)
            if getattr(args, field.name, None) is not None
            and (field.name != "page_size" or args.batch > 1)
        }
        tactic = AttnScoreTactic(
            **{
                field.name: getattr(args, field.name)
                for field in dataclasses.fields(AttnScoreTactic)
                if getattr(args, field.name, None) is not None
            }
        )
        if args.batch == 1:
            if tactic.sched_mode == "balanced":
                cfg = prefill_binding.banked_raster_config(
                    target,
                    args.num_heads,
                    args.math_mode,
                    True,
                    _uniform_query_weights(args),
                    tactic=tactic,
                )
                prefill_binding._banked_raster(
                    cfg, rows, keys, target.num_sms, args.compression_ratio
                )
                return self._checked_config(cfg, requested), tactic
            cfg = self._prefill_cell_config(target, rows, keys, capacity)
            fixed = {
                name: value
                for name, value in requested.items()
                if not hasattr(tactic, name) and getattr(cfg, name) != value
            }
            if fixed:
                cfg = dataclasses.replace(cfg, **fixed)
            return self._checked_config(cfg, requested), tactic
        else:
            cfg, _ = prefill_dispatch_config(
                args.num_heads,
                rows,
                keys,
                sms or getattr(args, "num_sms", None) or target.num_sms,
                capacity,
                args.math_mode,
                target,
                args.top_k,
                uniform_query_weight=bool(getattr(args, "uniform_query_weight", False)),
                offline=not any(
                    getattr(args, field.name, None) is not None
                    for field in dataclasses.fields(AttnScoreTactic)
                    if field.name != "name" and not field.metadata.get("launch")
                ),
            )
        data = dataclasses.asdict(cfg)
        # Banked publication owns one request. Batched benchmark inputs use the
        # query-group stream for its synthetic multi-request workload.
        if args.batch > 1 and data.get("banked_candidates", False):
            data.update(
                banked_candidates=False,
                epi_wg_kv=1,
                epi_wg_q=4,
                split_kv=1,
                count_segment_span=32,
                sched_mode="grid_stride",
                causal_bounds=False,
            )
        data.update(
            num_heads=args.num_heads,
            head_dim=args.head_dim,
            math_mode=args.math_mode,
            smem_capacity=target.smem_capacity,
            tmem_columns=target.tmem_columns,
        )
        for name in (
            "epi_ldtm_layout",
            "query_interleaved",
            "weight_in_smem",
            "task_range_local",
        ):
            data[name] = None
        data.update(requested)
        data.update(AttnScoreConfig.store_warpgroup_defaults(requested))
        if "stage_unroll" not in requested:
            # An inherited unroll must still visit every stream after overrides.
            blocks = max(1, data["tile_kv"] // data["mma_m"])
            stream_period = max(1, data["epi_wg_kv"] // blocks)
            if data["stage_unroll"] % stream_period:
                data["stage_unroll"] = None
        if args.batch > 1:
            data["page_size"] = args.page_size
        cfg = AttnScoreConfig(**data)
        cfg = tactic.apply_to_config(cfg, allow_serial_accumulator=True)
        return self._checked_config(cfg, requested), tactic

    @staticmethod
    def _checked_config(cfg, requested):
        for name, value in requested.items():
            if getattr(cfg, name) != value:
                raise TacticRejected(
                    f"requested {name}={value!r} resolved to {getattr(cfg, name)!r}"
                )
        return cfg

    def _decode_config(self):
        """Bind Dispatch and its overrides through the production planner."""
        from flashinfer.experimental.attn_scores.prims_ts.attn_score_plans import (
            resolve_decode_offer,
            resolve_decode_plan,
        )

        args = self.args
        tactic_fields = tuple(
            field.name for field in dataclasses.fields(AttnScoreTactic)
        )
        requested = {
            name: getattr(args, name)
            for name in tactic_fields
            if getattr(args, name, None) is not None
        }
        tactic = AttnScoreTactic(**requested)
        shape, pages = self.decode_shape()
        _, index, choices = self.served_tactics(shape, pages)
        record = choices[index]
        if requested:
            record = with_cell_overrides(record, {"k2": requested}, "decode")
        incumbent = resolve_decode_offer(shape, num_pages=pages)
        plan = resolve_decode_plan(shape, record, incumbent, num_pages=pages).plan
        cfg = plan.kernel.cfg
        # Fixed fixture fields such as PDL are outside the exported tactic.
        changes = {
            field.name: getattr(args, field.name)
            for field in dataclasses.fields(AttnScoreConfig)
            if field.name not in tactic_fields
            and getattr(args, field.name, None) is not None
        }
        if changes:
            cfg = dataclasses.replace(cfg, **changes)
        self._checked_config(
            cfg,
            {name: value for name, value in requested.items() if hasattr(cfg, name)},
        )
        unit = _requested_work_item(args)
        if cfg != plan.kernel.cfg:
            plan = self._explicit_decode_plan(cfg)
        return cfg, tactic, plan.kv_per_work_item if unit is None else unit

    def _decode_problem(self):
        args = self.args
        return dict(
            batch=args.batch,
            max_batch_size=args.batch,
            max_chunk_size=args.batch * args.query_rows,
            num_heads=args.num_heads,
            next_n=args.query_rows,
            page_size=args.page_size,
            compression_ratio=_decode_compression_ratio(args),
            max_keys=_max_kv_len(args),
            top_k=args.top_k,
            math_mode=args.math_mode,
            uniform_query_weight=bool(getattr(args, "uniform_query_weight", False)),
            num_sms=self.sms,
            arch=AttnScoreArchitectures.targets[self.arch],
            tile_q=args.tile_q,
        )

    def decode_shape(self):
        """The serving shape and pool size this arm's paged decode binds."""
        from flashinfer.experimental.attn_scores.prims_ts.attn_score_plans import (
            DecodeShape,
            pool_pages,
        )

        args, problem = self.args, self._decode_problem()
        balanced = args.balanced and bool(args.global_pooled)
        shape = DecodeShape(
            arch=AttnScoreArchitectures.targets[self.arch].name,
            uniform_query_weight=problem["uniform_query_weight"],
            rows=problem["max_chunk_size"],
            keys=problem["max_keys"],
            heads=args.num_heads,
            next_n=args.query_rows,
            page_size=args.page_size,
            top_k=args.top_k,
            math_mode=args.math_mode,
            compression_ratio=problem["compression_ratio"],
            num_sms=self.sms,
            head_dim=args.head_dim,
            l2_cache_bytes=132644864,
            global_pooled=bool(args.global_pooled),
            balanced=balanced,
            l2_raster=bool(args.l2_raster),
        )
        return shape, pool_pages(shape)

    def served_tactics(self, shape=None, pages=None):
        """``(first, served, tactics)`` of this shape's band.

        ``first`` is the first tactic that binds, which serves with autotune
        off and anchors the tuner's cell preview. ``served`` is the tactic the
        autotuned public chain picked (``base_tactic``), else ``first``.
        """
        from flashinfer.experimental.attn_scores.prims_ts.attn_score_plans import (
            decode_shortlist,
            table_decode_offers,
        )

        if shape is None:
            shape, pages = self.decode_shape()
        first_entry = next(
            table_decode_offers(
                shape, num_pages=pages, compression_ratio=shape.compression_ratio
            ),
            None,
        )
        if first_entry is None:
            raise ValueError("paged decode shape is outside the serving envelope")
        first, first_offer, _ = first_entry
        choices = decode_shortlist(shape, max_tile_q=first_offer.k2.tile_q)
        served = getattr(self.args, "base_tactic", None)
        if served is None:
            served = first
        elif not 0 <= served < len(choices):
            raise ValueError(
                f"autotuned tactic {served} is outside this band's {len(choices)} tactics"
            )
        return first, served, choices

    def _explicit_decode_plan(self, cfg):
        from flashinfer.experimental.attn_scores.selective_decode import (
            decode_candidate_plan,
        )

        return decode_candidate_plan(
            **self._decode_problem(), kernel_cfg=cfg, kernel_capacity=self.args.capacity
        )

    # -- this script's own stage rules ----------------------------------------

    def _bench_rules(self, cfg):
        """Rules of this script's stages and checks; PrimsTS owns every other rule.

        Paged decode uses the production metadata/schedule stages and checks
        banked or global pooled records. Prefill builds no BALANCE stage.
        Architecture capacities are the target's.
        """
        arch, paged = self.arch, self.paged
        target = AttnScoreArchitectures.targets[arch]
        if (
            cfg.smem_capacity > target.smem_capacity
            or cfg.tmem_columns > target.tmem_columns
        ):
            raise ValueError(
                "k2.smem_capacity/tmem_columns: exceed the selected GPU architecture"
            )
        if paged and cfg.banked_candidates == cfg.global_pooled:
            raise ValueError(
                "k2.banked_candidates: paged decode publishes banked candidates "
                "exactly when global_pooled is false"
            )
        if not paged and cfg.sched == "balanced" and not cfg.banked_raster:
            raise ValueError(
                "k2.sched_mode: the prefill route has no BALANCE stage; balanced "
                "scheduling runs on paged decode"
            )
        return cfg


def resolve_configs(args, arch, sms):
    """Resolve every stage of one arm before any compilation or device allocation."""
    return ConfigResolver(args, arch, sms).resolve()


def _print_prefill_autotune_offers(args, arch, sms):
    """Print distinct K2 autotune offers for a contiguous single-batch prefill shape."""
    if _decode_route(args) or args.batch != 1:
        return
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_plans import (
        table_prefill_choices,
    )

    target = AttnScoreArchitectures.targets[arch]
    if sms and sms != target.num_sms:
        target = dataclasses.replace(target, num_sms=sms)
    binding = _prefill_binding(
        args, target, args.query_rows, args.kv_len, args.capacity
    )
    try:
        choices = table_prefill_choices(**vars(binding), pdl=True, allow_outside=True)
    except TacticRejected:
        return
    if not choices:
        return
    distinct = {}
    for plan, (index, cfg) in choices.items():
        key = (cfg, plan.partitions, plan.raw_segments, plan.kv_per_work_item)
        if key not in distinct or index < distinct[key][0]:
            distinct[key] = (index, plan, cfg)
    ordered = sorted(distinct.values(), key=lambda item: item[0])
    print(
        f"\nPrefill K2 autotune offers ({len(ordered)} distinct K2 configs across "
        f"{len(choices)} offers; offer 0 = cold default):"
    )
    for index, plan, cfg in ordered:
        tag = (
            " (default)" if index == 0 else (" (cluster)" if cfg.cluster_q > 1 else "")
        )
        fb = f" fallback={cfg.fallback_cluster}" if cfg.fallback_cluster else ""
        print(
            f"  tactic {index:2d}{tag}: cluster_q={cfg.cluster_q} "
            f"preferred={cfg.preferred_cluster}{fb} sched={cfg.sched} "
            f"tile=({cfg.tile_q},{cfg.tile_kv}) "
            f"stages=(q{cfg.num_q_stages},kv{cfg.num_kv_stages},u{cfg.num_umma_stages}) "
            f"tmem_ld={cfg.tmem_ld_wait}/{cfg.tmem_ld_width} "
            f"alu={cfg.relu_alu_count}/{cfg.relu_alu_period} wi={plan.kv_per_work_item}"
        )


def list_config(args):
    """Print the resolved configs of every arm without compiling."""
    print(f"CPU resolution for {args.gpu_arch}, {args.num_sms} SMs")
    print("dispatch = value before --config; * = overridden")
    arms, skipped = supported_arms(args, args.gpu_arch, args.num_sms)
    configs = {
        label: resolve_configs(arm, args.gpu_arch, args.num_sms)
        for label, arm in arms.items()
    }
    dispatch = _dispatch_config(
        arms[_baseline_label(arms)], args.gpu_arch, args.num_sms
    )
    _print_dispatch_wrapper(args, dispatch)
    ConfigTables(
        dispatch, {label: config[2] for label, config in configs.items()}
    ).print()
    _print_prefill_autotune_offers(args, args.gpu_arch, args.num_sms)
    _print_skipped(skipped)
    _print_same_as(arms)
    plans = {}
    for label, arm in arms.items():
        plans.setdefault(_timing_plan(arm, configs[label][0]), []).append(label)
    for plan, labels in plans.items():
        print(f"Timing {', '.join(labels)}: {plan}")


def _dispatch_wrapper(args, dispatch):
    """Public wrapper inputs mirrored by the paged Dispatch baseline."""
    if not _decode_route(args) or dispatch is None:
        return None
    pooled = bool(dispatch["k2"]["global_pooled"])
    return dict(
        global_pooled=pooled,
        split_kv=bool(args.balanced and pooled),
        max_keys=_max_kv_len(args),
        next_n=args.query_rows,
        compression_ratio=_decode_compression_ratio(args),
    )


def _autotuned_tactic(args):
    """Autotune the public chain at this shape; return the tactic it serves.

    Dispatch and every ``--config`` arm then resolve from that tactic, so the
    baseline is what serving runs here with autotune on.
    """
    probe = copy.copy(args)
    probe.compression_ratio = _decode_compression_ratio(args)
    _, _, _, identity = prepare_public_chain(_Workload(probe), enabled=True)
    torch.cuda.synchronize()
    args.dispatch_autotune = identity
    print(
        f"Dispatch: tactic {identity['tactic']}, autotuned on the public chain "
        f"(K2 {', '.join(identity['kernel_names'].get('K2', ()))})",
        flush=True,
    )
    return identity["tactic"]


def _dispatch_tactic(arm, arch, sms):
    """Which band tactic the baseline resolves from, for the receipt."""
    if not _decode_route(arm):
        return dict(
            index=getattr(arm, "base_tactic", None),
            source="autotune"
            if getattr(arm, "base_tactic", None) is not None
            else "table",
        )
    first, served, _ = ConfigResolver(arm, arch, sms).served_tactics()
    return dict(
        index=served,
        first_binding=first,
        source="autotune" if getattr(arm, "base_tactic", None) is not None else "table",
    )


def _preview_offers(options, labels):
    """Arm overrides for the tuner's preview of the served tactic."""
    offers = {label: _stage_values(options[label].config) for label in labels}
    if same := getattr(options.get(DISPATCH), "same_as", None):
        # An arm that resolved to the Dispatch kernel was measured as Dispatch.
        merged = {}
        for path, value in same[0].items():
            stage, field = path.split(".", 1)
            merged.setdefault(stage, {})[field] = value
        offers[DISPATCH] = merged
    return offers


def _print_dispatch_wrapper(args, dispatch):
    contract = _dispatch_wrapper(args, dispatch)
    if contract is not None:
        print(
            "Dispatch internal overrides: FP8PagedMQATopKWrapper; "
            + ", ".join(f"{name}={value}" for name, value in contract.items()),
            flush=True,
        )


def _dispatch_config(arm, arch, sms):
    """Resolved stages before ``--config``, or None when they do not resolve."""
    try:
        return resolve_configs(ConfigSweep.baseline(arm), arch, sms)[2]
    except TacticRejected:
        return None


_CONTRACT_FIELDS = ("num_heads", "head_dim", "page_size", "causal_bounds")


def _input_groups(arms, arch, sms):
    """Group arms that can share inputs; describe the arms that cannot.

    Arms share synthetic inputs and output buffers only with arms on the same
    route and input contract. Arms outside A's group still run, on their own
    inputs, and the returned notes say their times are not like for like.
    """
    groups = {}
    for label, arm in arms.items():
        cfg = resolve_configs(copy.copy(arm), arch, sms)[0]
        groups[label] = (
            _decode_route(arm),
            *(getattr(cfg, name) for name in _CONTRACT_FIELDS),
        )
    baseline = next(iter(groups))
    notes = []
    for key in dict.fromkeys(groups.values()):
        if key == groups[baseline]:
            continue
        labels = [label for label, value in groups.items() if value == key]
        changed = [
            name
            for name, a, b in zip(
                ("route", *_CONTRACT_FIELDS), groups[baseline], key, strict=True
            )
            if a != b
        ]
        route = "paged decode" if key[0] else "prefill candidate"
        many = len(labels) > 1
        notes.append(
            f"{'arms' if many else 'arm'} {', '.join(labels)} ({route} route) "
            f"{'differ' if many else 'differs'} from {baseline} in "
            f"{', '.join(changed)}: separate inputs, so the timing is not like for like"
        )
    return groups, notes


def _print_notes(notes):
    for note in notes:
        print(f"Note: {note}", flush=True)


def make_problem(args):
    return SweepProblem(
        phase="decode" if _decode_route(args) else "prefill",
        num_heads=args.num_heads,
        kv_len=args.kv_len,
        batch=args.batch,
        query_rows=args.query_rows,
        page_size=args.page_size or None,
        math_mode=args.math_mode,
    )


def _uniform_query_weights(args):
    return getattr(args, "head_weights", "random") == "uniform"


def _constant_head_weights(args):
    return getattr(args, "head_weights", "random") in ("constant", "uniform")


def _uniform_query_weight_arg(args):
    value = getattr(args, "uniform_query_weight_value", None)
    if value is None:
        return None
    if not _constant_head_weights(args):
        raise ValueError(
            "--uniform-query-weight requires --head-weights uniform or constant"
        )
    return validate_uniform_query_weight(
        value, uniform_query_weight=True, math_mode=args.math_mode
    )


def _uniform_weight_value(args):
    value = _uniform_query_weight_arg(args)
    # Default to the model's head weight 1/sqrt(D): a unit weight is unrealistic.
    return args.head_dim**-0.5 if value is None else value


def _load_inputs(args, cfg):
    rows = args.query_rows * args.batch
    q, keys, scales, weights = build_prefill_tensors(
        args.batch,
        args.query_rows,
        args.num_heads,
        args.head_dim,
        args.kv_len,
        args.seed,
    )
    if _constant_head_weights(args):
        weights.fill_(_uniform_weight_value(args))
    starts = torch.zeros(rows, dtype=torch.int32, device="cuda")
    ends = torch.full_like(starts, args.kv_len)
    if cfg.causal_bounds or args.compression_ratio is not None:
        ratio = args.compression_ratio or 1
        if args.kv_len * ratio < args.query_rows:
            raise ValueError("causal query rows must fit in the context length")
        ends = (
            (
                torch.arange(args.query_rows, device="cuda", dtype=torch.int32)
                + args.kv_len * ratio
                - args.query_rows
                + 1
            )
            .floor_divide_(ratio)
            .repeat(args.batch)
        )
    return q, keys, weights, scales, starts, ends


def _candidate_tile_inputs(cfg, args, starts, ends):
    """Bind synthetic tile descriptors to production split preparation.

    Arbitrary row windows and paged prefill use this bench-only descriptor ABI;
    the public pooled prefill binding reads row bounds directly instead.
    """
    tiles = []
    contexts = []
    for batch in range(args.batch):
        base = batch * args.query_rows
        for offset in range(0, args.query_rows, cfg.tile_q):
            valid = min(cfg.tile_q, args.query_rows - offset)
            row_ends = ends[base + offset : base + offset + valid].tolist()
            max_end = max(row_ends, default=0)
            contexts.append(max_end)
            row_starts = starts[base + offset : base + offset + valid].tolist()
            row_starts += [0] * (cfg.tile_q - valid)
            lengths = (row_ends) + [0] * (cfg.tile_q - valid)
            causal_base = row_ends[0] - 1 if row_ends else 0
            if cfg.causal_bounds and any(
                start != 0 or end != causal_base + i + 1
                for i, (start, end) in enumerate(
                    zip(row_starts, row_ends, strict=False)
                )
            ):
                raise ValueError("causal_bounds requires prefix-causal row bounds")
            tiles.append(
                [base + offset, batch, valid, causal_base, *row_starts, *lengths]
            )
    sms = torch.cuda.get_device_properties(ends.device).multi_processor_count
    context = torch.tensor(contexts, device=ends.device, dtype=torch.int32)
    # The static and CLC walks only read the total tile count from the sentinel.
    schedule = torch.zeros((sms + 1, 2), device=ends.device, dtype=torch.int32)
    schedule[-1, 0] = len(tiles)
    return (
        context,
        schedule,
        torch.tensor(tiles, device=ends.device, dtype=torch.int32),
    )


class CandidateOracle:
    """Dense reference of prefill K2 candidate records, shared by a cell's arms.

    One dense score allocation backs the admission thresholds, the per-segment
    count bands of every publication layout and each replay's record check.
    """

    def __init__(self, args, inputs):
        self.args, self.inputs = args, inputs
        q, keys, _, _, starts, ends = inputs
        self.scores = torch.empty(
            (q.shape[0], keys[0].shape[0]), device=q.device, dtype=torch.float32
        )
        self.starts, self.ends = starts.to(torch.int64), ends.to(torch.int64)
        self._ready = set()
        self.layouts = {}

    @staticmethod
    def reference_scores(q, keys, weights, scales, query_rows, row):
        """Dense FP32 reference scores of one prefill row over every key of its request."""
        batch = row // query_rows
        return (
            torch.matmul(q[row].float(), keys[batch].float().T).clamp_min_(0)
            * weights[row, :, None]
        ).sum(0) * scales[batch]

    @classmethod
    def admission(cls, args, inputs, oracle=None):
        """Per-row prefill K2 thresholds over each row's ``[start, end)`` keys."""
        q, keys, weights, scales, starts, ends = inputs

        def score(row):
            low, high = int(starts[row]), int(ends[row])
            return (
                cls.reference_scores(q, keys, weights, scales, args.query_rows, row)
                if oracle is None
                else oracle.score(row)
            )[low:high]

        thresholds, admission = _row_thresholds(q.shape[0], score, args)
        # The prefill reference is the same for both math modes.
        admission["math_mode"] = "relu reference for every math mode"
        return thresholds, admission

    def score(self, row):
        if row not in self._ready:
            q, keys, weights, scales, _, _ = self.inputs
            self.scores[row].copy_(
                self.reference_scores(
                    q, keys, weights, scales, self.args.query_rows, row
                )
            )
            self._ready.add(row)
        return self.scores[row]

    def bind(self, thresholds):
        thresholds = tuple(float(value) for value in thresholds)
        if hasattr(self, "thresholds"):
            if thresholds != self.thresholds:
                raise ValueError("candidate oracle thresholds changed")
            return
        self.thresholds = thresholds
        for row in range(len(thresholds)):
            self.score(row)
        # Match the row check's Python arithmetic before conversion to FP32.
        bands = [1e-4 + 1e-4 * abs(t) if math.isfinite(t) else 0.0 for t in thresholds]
        self.lower = self.scores.new_tensor(
            [t - b for t, b in zip(thresholds, bands, strict=True)]
        )
        self.upper = self.scores.new_tensor(
            [t + b for t, b in zip(thresholds, bands, strict=True)]
        )

    def chunks(self, capacity):
        # Bound masks, ownership and record maps independently of dense scores.
        rows, keys = self.scores.shape
        size = max(1, (256 * 1024 * 1024) // max(1, keys * 24 + capacity * 48))
        for first in range(0, rows, size):
            yield first, min(rows, first + size)

    def masks(self, first, last):
        keys = torch.arange(self.scores.shape[1], device=self.scores.device)
        inside = (keys >= self.starts[first:last, None]) & (
            keys < self.ends[first:last, None]
        )
        scores = self.scores[first:last]
        return (
            inside & (scores >= self.lower[first:last, None]),
            inside & (scores >= self.upper[first:last, None]),
        )

    @staticmethod
    def raster_order(cfg, keys, contexts):
        """Invert the two even/odd shuffles in _raster_stripe for each live tile."""
        stages = (contexts[:, None] + cfg.tile_kv - 1) // cfg.tile_kv
        stage = keys // cfg.tile_kv
        for _ in range(2):
            stage = stage // 2 + (stage % 2) * ((stages + 1) // 2)
        return stage * cfg.tile_kv + keys % cfg.tile_kv

    def owners(self, cfg, first, last, contexts, work_item, cuts):
        keys = torch.arange(self.scores.shape[1], device=self.scores.device)[None, :]
        if cfg.global_pooled:
            return torch.zeros(
                (last - first, keys.numel()), device=keys.device, dtype=torch.int64
            )
        if cfg.banked_raster:
            # Only the last piece extends with the live end. The other cuts
            # stay fixed even when a replay clips a piece to zero stages.
            logical = self.raster_order(cfg, keys, contexts[first:last])
            tile = torch.arange(first, last, device=keys.device) // cfg.tile_q
            piece = torch.searchsorted(cuts[tile], logical // cfg.tile_kv, right=True)
            return 4 * piece + (keys % cfg.tile_kv) // 32
        unit = cfg.work_item_length(work_item)
        units = (contexts[first:last, None] + unit - 1) // unit
        splits = units.clamp(min=1, max=cfg.kv_splits)
        split = (keys // unit * splits) // units.clamp(min=1)
        if not cfg.has_store_wg and cfg.epi_wg_kv == 1:
            # Four math warps publish their own 32-lane quarter.
            return split * 4 + (keys % cfg.mma_m) // 32
        if not cfg.has_store_wg and cfg.banked_candidates:
            from cutlass.cute.arch import WARP_SIZE

            # Enumerate the direct schedule's active streams in block order.
            streams = [
                stream
                for stage in range(cfg.stream_stage_stride)
                for _ in range(cfg.blocks_per_epi_wg)
                for stream in range(cfg.epi_wg_kv)
                if cfg.stage_has_stream(stage, stream)
            ]
            stream_ids = keys.new_tensor(streams)
            stream = stream_ids[(keys // cfg.mma_m) % len(streams)]
            _, writers, _ = cfg.count_partitions
            return (split * cfg.epi_wg_kv + stream) * writers + (
                keys % cfg.mma_m
            ) // WARP_SIZE
        if cfg.count_segment_span == 1:
            # A store lane reads four keys and owns their cursor.
            return split * 32 + (keys % cfg.mma_m) // 4
        if cfg.has_store_wg and cfg.count_segment_span == 32:
            # Store lanes read four consecutive keys; element v of each
            # vector appends to striped cursor v of its split.
            return split * 4 + keys % 4
        return split

    def layout(self, cfg, capacity, work_item, raster):
        key = (
            ("global",)
            if cfg.global_pooled
            else (
                cfg.banked_raster,
                cfg.num_count_segments,
                cfg.tile_q,
                cfg.work_item_length(work_item),
                cfg.kv_splits,
                cfg.epi_wg_kv,
                cfg.count_segment_span,
                cfg.mma_m,
                cfg.has_store_wg,
                raster,
            )
        )
        if key not in self.layouts:
            contexts = self.ends
            if not cfg.global_pooled:
                # Each row's context is the longest row end of its query tile.
                ends = self.ends.tolist()
                rows, tile_q = self.args.query_rows, cfg.tile_q
                contexts = []
                for row in range(len(ends)):
                    first = row // rows * rows
                    tile = first + (row % rows // tile_q) * tile_q
                    contexts.append(max(ends[tile : min(tile + tile_q, first + rows)]))
                contexts = self.ends.new_tensor(contexts)
            segments = cfg.num_count_segments
            cuts = None
            if cfg.banked_raster:
                cuts = self.ends.new_tensor(
                    [
                        ends[:-1] + [2**31 - 1] * (cfg.selector_kv_parts - len(ends))
                        for ends in prefill_binding.raster_cuts(raster)
                    ]
                )
            allowed = self.ends.new_empty((len(self.ends), segments))
            required = torch.empty_like(allowed)
            for first, last in self.chunks(capacity):
                allowed_mask, required_mask = self.masks(first, last)
                owners = self.owners(cfg, first, last, contexts, work_item, cuts)
                for segment in range(segments):
                    own = owners == segment
                    allowed[first:last, segment] = (allowed_mask & own).sum(1)
                    required[first:last, segment] = (required_mask & own).sum(1)
            self.layouts[key] = contexts, allowed, required, cuts
        return self.layouts[key]

    def check(
        self,
        cfg,
        thresholds,
        values,
        counts,
        work_item,
        *,
        capacity,
        offsets=None,
        raster=None,
    ):
        """Check every candidate row of one replay in batches; returns row evidence.

        ``work_item`` is the arm's resolved K2 work-item length; arms of one
        sweep share this oracle but not their stage unroll.
        """
        self.bind(thresholds)
        contexts, allowed_counts, required_counts, cuts = self.layout(
            cfg, capacity, work_item, raster
        )
        values, counts = values[: len(thresholds)], counts[: len(thresholds)]
        segments = cfg.num_count_segments
        span = capacity // segments
        banked = not cfg.global_pooled and cfg.banked_candidates
        header = cfg.candidate_header_words

        def reject(bad, message, first=0, kind="segment", owners=None):
            if bool(bad.any()):
                position = bad.nonzero()[0].tolist()
                row = first + position[0]
                segment = "total" if bad.ndim == 1 else position[1]
                if kind == "slot":
                    segment = int(
                        segment_ids[position[0] if offsets is not None else 0, segment]
                    )
                elif kind == "key":
                    segment = int(owners[position[0], position[1]])
                elif kind == "row":
                    segment = 0
                raise AssertionError(f"{message} on row {row}, segment {segment}")

        raw = (values[:, :segments] if banked else counts[:, 1 : 1 + segments]).to(
            torch.int64
        )
        reject(
            (raw < required_counts) | (raw > allowed_counts),
            "producer count is outside the dense range",
        )
        limits = (
            span if offsets is None else offsets.diff().repeat_interleave(cfg.tile_q, 0)
        )
        stored = raw.clamp(max=limits)
        overflow = raw > limits
        packed = values[:, header : header + capacity]
        slots = torch.arange(capacity, device=values.device)[None, :]
        if offsets is None:
            segment_ids = slots // span
        keys = self.scores.shape[1]
        for first, last in self.chunks(capacity):
            if offsets is None:
                valid = slots % span < stored[first:last].repeat_interleave(span, dim=1)
            else:
                rows = torch.arange(first, last, device=values.device) // cfg.tile_q
                bounds = offsets[rows].long()
                segment_ids = (
                    torch.searchsorted(
                        bounds, slots.expand(last - first, -1).contiguous(), right=True
                    )
                    - 1
                )
                local = slots - bounds.gather(1, segment_ids)
                valid = local < stored[first:last].gather(1, segment_ids)
            records = packed[first:last]
            if cfg.global_pooled:
                for bad in (
                    values[first:last, :8] != _RECORD_POISON,
                    (records != _RECORD_POISON) & ~valid,
                    values[first:last, header + capacity :] != _RECORD_POISON,
                ):
                    reject(
                        bad, "pooled header or unwritten tail modified", first, "row"
                    )
            indices = records & 0xFFFFFFFF
            if cfg.banked_raster:
                order = self.raster_order(cfg, indices, contexts[first:last])
                reject(
                    valid[:, 1:]
                    & (local[:, 1:] != 0)
                    & (order[:, 1:] <= order[:, :-1]),
                    "keys are not in raster order inside a segment",
                    first,
                    "slot",
                )
            in_bounds = (indices >= 0) & (indices < keys)
            if cfg.global_pooled:
                in_bounds &= (indices >= self.starts[first:last, None]) & (
                    indices < self.ends[first:last, None]
                )
            reject(
                ~in_bounds & valid,
                "candidate out-of-row or outside the admitted keys",
                first,
                "slot",
            )
            if not keys:
                continue
            safe = indices.clamp(max=keys - 1)
            owners = self.owners(cfg, first, last, contexts, work_item, cuts)
            present = torch.zeros(
                (last - first, keys), device=values.device, dtype=torch.int32
            )
            present.scatter_add_(1, safe, valid.to(torch.int32))
            reject(present > 1, "duplicate candidates", first, "key", owners)
            allowed_mask, required_mask = self.masks(first, last)
            allowed = allowed_mask.gather(1, safe)
            correct_owner = owners.gather(1, safe) == segment_ids
            reject(
                ~(allowed & correct_owner) & valid,
                "candidate below the threshold or outside the admitted keys or wrong owner",
                first,
                "slot",
            )
            # Only represented segments have the required-membership contract.
            missing = required_mask & (present == 0) & (owners < segments)
            permitted = overflow[first:last].gather(1, owners.clamp(max=segments - 1))
            reject(missing & ~permitted, "admitted key missing", first, "key", owners)
            actual = (records >> 32).to(torch.int32).contiguous().view(torch.float32)
            expected = self.scores[first:last].gather(1, safe)
            close = torch.isclose(actual, expected, atol=1e-4, rtol=1e-4)
            reject(
                ~close & valid,
                "candidate score differs from dense reference",
                first,
                "slot",
            )
        producer = raw.sum(1)
        if banked:
            reject(
                counts.to(torch.int64) + (overflow.sum(1) << 24) != producer,
                "candidate total differs",
            )
        producers, stored_rows, overflows = (
            producer.tolist(),
            stored.sum(1).tolist(),
            overflow.any(1).tolist(),
        )
        if cfg.global_pooled:
            lengths = (self.ends - self.starts).tolist()
            boundaries = (allowed_counts - required_counts).sum(1).tolist()
            return [
                dict(
                    row=row,
                    producer_count=p,
                    stored_count=n,
                    achieved_fraction=p / length if length else 0,
                    overflow=over,
                    boundary_keys=boundary,
                )
                for row, (p, n, over, length, boundary) in enumerate(
                    zip(
                        producers,
                        stored_rows,
                        overflows,
                        lengths,
                        boundaries,
                        strict=True,
                    )
                )
            ]
        return [
            dict(row=row, producer_count=p, stored_count=n, overflow=over)
            for row, (p, n, over) in enumerate(
                zip(producers, stored_rows, overflows, strict=True)
            )
        ]


def _work_estimate(cfg, args, starts, ends):
    """Count dense valid-domain work and the whole MMA tiles scheduled."""
    useful = 2 * sum(end - start for start, end in zip(starts, ends, strict=True))
    useful *= cfg.num_heads * cfg.head_dim
    units = 0
    work_item = cfg.work_item_length(getattr(args, "kv_per_work_item", None))
    stages = 0
    for batch in range(args.batch):
        base = batch * args.query_rows
        for offset in range(0, args.query_rows, cfg.tile_q):
            first = base + offset
            last = min(first + cfg.tile_q, base + args.query_rows)
            extent = max(ends[first:last], default=0)
            units += (extent + work_item - 1) // work_item
            stages += (extent + cfg.tile_kv - 1) // cfg.tile_kv
    issued = 2 * stages * cfg.tile_kv * cfg.padded_mma_n * cfg.head_dim
    return useful, issued, units


def _metrics(cfg, args, starts, ends, input_bytes, output_elements, median_ms):
    useful, issued, units = _work_estimate(cfg, args, starts, ends)
    outputs = {
        name: {"elements": int(count), "bytes": int(count) * size}
        for name, (count, size) in output_elements.items()
    }
    total_bytes = sum(input_bytes.values()) + sum(
        item["bytes"] for item in outputs.values()
    )
    return {
        "tensor_core": {
            "median_ms": median_ms,
            "useful_flops": useful,
            "issued_flops": issued,
            "logical_n": cfg.tile_q * cfg.num_heads,
            "physical_mma_n": cfg.padded_mma_n,
            "work_units": units,
            "useful_tflops": useful / (median_ms * 1e9),
            "issued_tflops": issued / (median_ms * 1e9),
            "useful_to_issued": useful / issued if issued else None,
            "useful_definition": "full valid QK domain",
        },
        "bandwidth": {
            "model": "minimum unique logical-buffer traffic; K re-reads are excluded",
            "input_scope": "whole logical inputs and metadata buffers counted once; untouched elements may be included, so this is not a strict physical lower bound",
            "output_method": "read back after a sentinel-initialized launch outside the timed interval",
            "input_bytes": input_bytes,
            "output": outputs,
            "total_bytes": total_bytes,
            "gb_per_second": total_bytes / (median_ms * 1e6),
        },
    }


def _probe_writes(cfg, args, values, counts, launch, offsets=None):
    """Read a single poisoned output after timing, outside the timed interval."""
    marker32 = 0x7FA12345
    marker64 = -(1 << 63)
    sizes = {}
    segments = cfg.num_count_segments
    span = args.capacity // segments
    if cfg.banked_candidates:
        values[:, : cfg.candidate_header_words].fill_(marker64)
        counts.zero_()
    elif cfg.global_pooled:
        # Reservations accumulate from zero; the launch writes no headers.
        counts.zero_()
    else:
        counts.fill_(marker32)
    launch()
    torch.cuda.synchronize()
    if cfg.global_pooled:
        span = args.capacity
        observed = counts[:, 1:]
        sizes["reservations"] = (int((observed != 0).sum()), counts.element_size())
    elif cfg.banked_candidates:
        headers = values[:, : cfg.candidate_header_words]
        changed = headers != marker64
        record_counts = headers[:, :segments]
        observed = torch.where(record_counts == marker64, 0, record_counts)
        sizes["segment_headers"] = (int(changed.sum()), headers.element_size())
        sizes["count_headers"] = (
            int(changed.any(dim=1).sum()),
            counts.element_size(),
        )
    else:
        headers = counts[:, 1:]
        changed = headers != marker32
        observed = torch.where(changed, headers, 0)
        sizes["segment_headers"] = (int(changed.sum()), headers.element_size())
    if bool((observed < 0).any()):
        raise RuntimeError("negative candidate count in output probe")
    if offsets is not None:
        span = offsets.diff().repeat_interleave(cfg.tile_q, 0)
    sizes["candidate_records"] = (
        int(observed.clamp(max=span).sum()),
        values.element_size(),
    )
    return sizes


def _dense_scores(inputs, row, math_mode):
    """Dense FP32 scores for one flattened (request, verify-row) causal domain."""
    batch, verify = divmod(row, inputs.q.shape[1])
    length = int(inputs.row_lengths()[batch, verify])
    dots = inputs.q[batch, verify].float() @ inputs.keys[batch][:length].float().T
    weights = inputs.weights[batch, verify].float()
    if math_mode == "relu_fast":
        positive = dots + dots.abs()
        weights = weights * 0.5
    else:
        positive = dots.relu()
    chains = [torch.zeros(length, device=dots.device) for _ in range(4)]
    for head in range(dots.shape[0]):
        chains[head % 4] = torch.addcmul(
            chains[head % 4], positive[head], weights[head]
        )
    return (chains[0] + chains[1] + chains[2] + chains[3]) * inputs.scales[batch][
        :length
    ]


def _row_thresholds(rows, score, args):
    """Per-row K2 admission thresholds from dense scores, fixed outside timing.

    ``score(row)`` returns one row's dense scores over its valid keys.
    Each row admits its
    min(length, 2 x TopK) highest dense scores, including ties at the cutoff. Returns
    the thresholds as floats and the admission record.
    """
    thresholds, achieved = [], []
    for row in range(rows):
        values = score(row)
        length = values.numel()
        count = min(length, 2 * args.top_k)
        if not count:
            threshold = math.inf
        elif count == length:
            threshold = -math.inf
        else:
            threshold = float(values.topk(count).values[-1])
        thresholds.append(threshold)
        admitted = int((values >= threshold).sum())
        achieved.append(
            {
                "length": length,
                "requested_count": count,
                "admitted": admitted,
                "fraction": admitted / length if length else 0,
                "threshold": threshold if math.isfinite(threshold) else str(threshold),
                "predicate": "score >= threshold",
            }
        )
    return thresholds, {
        "mode": "2 x TopK",
        "math_mode": args.math_mode,
        "count_definition": "dense Torch estimate; actual K2 counts are in correctness",
        "rows": achieved,
        "ties": "all keys equal to the cutoff are admitted",
    }


def _admission_thresholds(inputs, args):
    """Per-row paged decode K2 thresholds, fixed outside timing."""
    thresholds, admission = _row_thresholds(
        inputs.q.shape[0] * inputs.q.shape[1],
        lambda row: _dense_scores(inputs, row, args.math_mode),
        args,
    )
    return torch.tensor(
        thresholds, device=inputs.q.device, dtype=torch.float32
    ), admission


def _check_decode_row(row, score, threshold, raw, packed, overflow, first_key=0):
    """Check one row's stored records against its dense scores.

    ``raw`` is the producer count and ``packed`` the stored records, whose
    request-local key index ``first_key`` is ``score[0]``. Keys within the
    score tolerance of the threshold may fall on either side; an overflowed
    row stores a subset of the admitted keys.
    """
    band = 1e-4 + 1e-4 * abs(threshold) if math.isfinite(threshold) else 0.0
    required = torch.nonzero(score >= threshold + band).flatten()
    allowed = score >= threshold - band
    if not required.numel() <= raw <= int(allowed.sum()):
        raise AssertionError(
            f"admitted count {raw} on row {row} is outside the dense range "
            f"[{required.numel()}, {int(allowed.sum())}]"
        )
    indices = (packed & 0xFFFFFFFF).long() - first_key
    count = indices.numel()
    if indices.unique().numel() != count or not bool(
        ((indices >= 0) & (indices < score.numel())).all()
    ):
        raise AssertionError(f"duplicate or out-of-row candidates on row {row}")
    if not bool(allowed[indices].all()):
        raise AssertionError(f"candidate below the threshold on row {row}")
    if not overflow and not bool(torch.isin(required, indices).all()):
        raise AssertionError(f"admitted key missing on row {row}")
    actual = (packed >> 32).to(torch.int32).contiguous().view(torch.float32)
    torch.testing.assert_close(actual, score[indices], atol=1e-4, rtol=1e-4)
    return {
        "row": row,
        "producer_count": raw,
        "stored_count": count,
        "achieved_fraction": raw / score.numel() if score.numel() else 0,
        "overflow": overflow,
        "boundary_keys": int(allowed.sum()) - required.numel(),
    }


def _check_pooled_records(score, thresholds, capacity, counts, records):
    """Compare every row's global pooled records with the dense admitted set.

    ``score(row)`` returns the row's dense scores and the request-local index
    of its first scored key.
    """
    evidence = []
    for row in range(len(thresholds)):
        scores, first_key = score(row)
        raw = int(counts[row, 1])
        count = min(max(raw, 0), capacity)
        if not bool((records[row, :8] == _RECORD_POISON).all()) or not bool(
            (records[row, 8 + count :] == _RECORD_POISON).all()
        ):
            raise AssertionError(
                f"pooled header or unwritten tail modified on row {row}"
            )
        evidence.append(
            _check_decode_row(
                row,
                scores,
                float(thresholds[row]),
                raw,
                records[row, 8 : 8 + count],
                raw > capacity,
                first_key,
            )
        )
    return evidence


def _check_banked_records(inputs, thresholds, math_mode, banks, span, counts, records):
    """Compare every row's banked records with the dense admitted set.

    The first ``banks`` header words hold each bank's producer count; bank b
    stores its first ``span`` records at ``8 + b * span``. A bank above its
    span overflowed and subtracted 2**24 from the int32 row counter.
    """
    evidence = []
    for row in range(len(thresholds)):
        sizes = [int(size) for size in records[row, :banks]]
        if any(size == _RECORD_POISON for size in sizes):
            raise AssertionError(f"bank header not written on row {row}")
        if any(size < 0 for size in sizes):
            raise AssertionError(f"negative bank size on row {row}")
        overflowed = sum(size > span for size in sizes)
        if int(counts[row]) + (overflowed << 24) != sum(sizes):
            raise AssertionError(
                f"banked row counter {int(counts[row])} differs from the bank "
                f"sizes on row {row}"
            )
        stored = [min(size, span) for size in sizes]
        base = [8 + bank * span for bank in range(banks)]
        if any(
            not bool((records[row, b + n : b + span] == _RECORD_POISON).all())
            for b, n in zip(base, stored, strict=True)
        ):
            raise AssertionError(f"banked unwritten tail modified on row {row}")
        evidence.append(
            _check_decode_row(
                row,
                _dense_scores(inputs, row, math_mode),
                float(thresholds[row]),
                sum(sizes),
                torch.cat(
                    [records[row, b : b + n] for b, n in zip(base, stored, strict=True)]
                ),
                overflowed > 0 or int(counts[row]) < 0,
            )
        )
    return evidence


def _reset_counters(tensor):
    """Zero a contiguous counter or row-header slice with a CUDA memset node.

    A memset is a completion dependency for the following scorer, including
    PDL launches. A reset kernel can overlap K2 and charge its wait to K2's
    CUPTI interval. Row headers use a pitched memset to preserve the records.
    Single-row resets split even byte widths across two contiguous rows so
    PyTorch's CUDA graph capture keeps them as memset nodes instead of
    rewriting 1D memsets into ATen fill kernels.
    """
    from cuda.bindings import runtime

    width = tensor.shape[-1] * tensor.element_size()
    height = tensor.numel() // tensor.shape[-1]
    pitch = tensor.stride(0) * tensor.element_size() if tensor.ndim > 1 else width
    if height == 1 and width >= 2 and width % 2 == 0:
        width //= 2
        pitch = width
        height = 2
    stream = torch.cuda.current_stream(tensor.device).cuda_stream
    (status,) = runtime.cudaMemset2DAsync(
        tensor.data_ptr(), pitch, 0, width, height, stream
    )
    if status != runtime.cudaError_t.cudaSuccess:
        raise RuntimeError(f"counter reset failed: {status}")


class PreparedScorer:
    """The scorer that runs one arm: a compiled, captured CUDA graph plus its check and report.

    ``run`` replays ``graph`` for timing, calls ``capture`` to record the timed
    launches again for CUPTI windows, ``check`` for each correctness replay and
    ``report`` once for the arm's result. ``stages`` names the kernels the
    graph launches. Scorers of one input group pass the first one as ``shared``
    and reuse its inputs, thresholds and output buffers.
    """

    stages = ("K2",)

    def capture(self):
        raise NotImplementedError

    def check(self):
        raise NotImplementedError

    def report(self, median_ms, samples_ms):
        raise NotImplementedError


class DecodeScorer(PreparedScorer):
    """Paged decode: reset, METADATA, BALANCE when needed, and K2.

    The production builder owns fusion and fallback.
    Isolated K2 synchronizes all prep.
    """

    def __init__(self, args, shared=None):
        import cutlass
        from cutlass import cute
        from cutlass.cute.runtime import from_dlpack

        from flashinfer.experimental.attn_scores.prims_ts.attn_score_compile_cache import (
            candidate_signature,
            compile_decode_stage,
            metadata_signature,
            signature_arguments,
        )
        from flashinfer.experimental.attn_scores.prims_ts.attn_score_decode import (
            BalancedCandidateSchedule,
            DecodeMetadata,
            build_decode_metadata_stages,
            inline_candidate_schedule,
            make_candidate_schedule,
        )
        from flashinfer.experimental.attn_scores.prims_ts.attn_score_kernel import (
            PrimsTSFP8MQASelectiveLogitsKernel,
        )

        if not torch.cuda.is_available():
            raise RuntimeError("a supported CUDA device is required")
        torch.backends.cuda.matmul.allow_tf32 = False
        device = torch.device("cuda", torch.cuda.current_device())
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        arch = attn_score_arch(torch.cuda.get_device_capability(device))
        if arch is None:
            raise ValueError("gpu_arch: unsupported GPU architecture")
        cfg, tactic, stage_config = resolve_configs(args, arch.name, sms)
        l2_raster = getattr(
            args, "l2_raster", None
        ) is not False and decode_binding.decode_l2_raster_eligible(
            cfg=cfg,
            batch=args.batch,
            max_keys=_max_kv_len(args),
            query_tiles_per_request=(args.query_rows + cfg.tile_q - 1) // cfg.tile_q,
            num_sms=sms,
            l2_cache_bytes=torch.cuda.get_device_properties(device).L2_cache_size,
        )
        compression_ratio = _decode_compression_ratio(args)
        inputs = (
            build_decode_inputs(
                batch=args.batch,
                heads=args.num_heads,
                original_tokens=args.kv_len * compression_ratio,
                max_context_length=_max_kv_len(args) * compression_ratio,
                compression_ratio=compression_ratio,
                page_size=args.page_size,
                top_k=args.top_k,
                seed=args.seed,
                next_n=args.query_rows,
                request_lengths=getattr(args, "request_lengths", None),
            )
            if shared is None
            else shared.inputs
        )
        if shared is None and _constant_head_weights(args):
            inputs.weights.fill_(_uniform_weight_value(args))
        rows, capacity = inputs.q.shape[0] * inputs.q.shape[1], args.capacity
        tiles = args.batch * math.ceil(args.query_rows / cfg.tile_q)
        buffers = cfg.candidate_buffers(rows, capacity)
        banks, span = cfg.num_count_segments, buffers.segment_capacity
        admission_key = (args.math_mode, args.top_k)
        if shared is not None and shared.admission_key == admission_key:
            thresholds, admission = shared.thresholds, shared.admission
        else:
            thresholds, admission = _admission_thresholds(inputs, args)
        # Pooled K2 reserves from column 1 of [rows, 2] counters; banked K2 adds
        # each bank's size to one int32 row counter, less 2**24 per overflowing
        # bank, and writes the sizes to the first ``banks`` header words.
        reuse = (
            shared is not None
            and getattr(shared, "records", None) is not None
            and tuple(shared.records.shape) == buffers.values
        )
        records = (
            shared.records
            if reuse
            else torch.empty(buffers.values, device=device, dtype=torch.int64)
        )
        reuse_counts = reuse and tuple(shared.counts.shape) == buffers.counts
        counts = (
            shared.counts
            if reuse_counts
            else torch.zeros(buffers.counts, device=device, dtype=torch.int32)
        )
        starts, ends = (
            torch.empty(rows, device=device, dtype=torch.int32) for _ in range(2)
        )
        tile_ends = torch.empty(tiles, device=device, dtype=torch.int32)
        metadata = torch.empty(
            (tiles, 4 + 2 * cfg.tile_q), device=device, dtype=torch.int32
        )
        schedule = (
            inline_candidate_schedule(inputs.lengths, l2_raster=l2_raster)
            if cfg.inline_balanced
            else make_candidate_schedule(
                rows,
                sms,
                device,
                prepared_first_item=cfg.sched == "balanced",
                query_tiles_per_request=(args.query_rows + cfg.tile_q - 1)
                // cfg.tile_q,
                l2_raster=l2_raster,
            )
        )
        qview = inputs.q.view(torch.uint8).reshape(-1, 128, 1)
        wview = (
            _uniform_weight_value(args)
            if cfg.uniform_query_weight
            else inputs.weights.reshape(rows, cfg.num_heads)
        )
        pageview = inputs.pool.reshape(inputs.pool.shape[0], -1)
        stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        binaries = []

        def compile_arg(value):
            if isinstance(value, torch.Tensor):
                return from_dlpack(value, assumed_align=16)
            if isinstance(value, float):
                return cutlass.Float32(value)
            return None if value is None else cutlass.Int32(value)

        def compile_stage(name, stage, arguments, *, registers=False):
            if registers:
                stage, signature = candidate_signature(stage, arguments)
            else:
                stage, signature = metadata_signature(stage, arguments)
            operands = (
                signature_arguments(signature)
                if signature is not None
                else tuple(compile_arg(value) for value in arguments)
            )
            options = _compile_options(arch.name, stage if registers else None)
            fn, binary = _cached_stage(
                name,
                lambda compile_fn: compile_decode_stage(
                    stage,
                    arguments if signature is None else signature,
                    options,
                    arch.name,
                    compile_fn,
                ),
                lambda: cute.compile(
                    stage,
                    *operands,
                    stream,
                    options=options,
                ),
            )
            binaries.append(binary)
            return name, fn, arguments

        metadata_stage = DecodeMetadata(
            next_n=args.query_rows,
            tile_q=cfg.tile_q,
            max_keys=inputs.capacity,
        )
        metadata_args = (
            inputs.lengths,
            starts,
            ends,
            tile_ends,
            metadata,
        )
        balance = prefix = None
        if cfg.sched == "balanced" and not cfg.inline_balanced:
            prefix = torch.empty(tiles + 1, device=device, dtype=torch.int64)
            balance = BalancedCandidateSchedule(
                tile_kv=cfg.tile_kv,
                num_sms=sms,
                query_tiles_per_request=(args.query_rows + cfg.tile_q - 1)
                // cfg.tile_q,
                l2_raster=l2_raster,
            )
        launches = list(
            build_decode_metadata_stages(
                metadata_stage,
                metadata_args,
                balance=balance,
                prefix=prefix,
                schedule=schedule,
                kv_per_work_item=cfg.work_item_length(
                    getattr(args, "kv_per_work_item", None)
                ),
                smem_capacity=cfg.smem_capacity,
                compile_stage=lambda name, kernel, args: compile_stage(
                    name, kernel, args
                )[1],
            )
        )
        launches.append(
            compile_stage(
                "K2",
                PrimsTSFP8MQASelectiveLogitsKernel.from_config(
                    cfg, sms, allow_serial_accumulator=True
                ),
                (
                    pageview,
                    qview,
                    wview,
                    records,
                    inputs.table,
                    counts,
                    tile_ends,
                    schedule,
                    metadata,
                    thresholds
                    if cfg.float_thresholds
                    else thresholds.view(torch.int32),
                    None,
                    inputs.pool.shape[0],
                    tiles,
                    capacity,
                    span,
                    cfg.work_item_length(getattr(args, "kv_per_work_item", None)),
                ),
                registers=True,
            )
        )

        for _, fn, arguments in launches[:-1]:
            fn(*arguments)
        torch.cuda.synchronize()
        self.counts, self.launches = counts, launches
        self.capture()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self.capture()
        graph.replay()
        torch.cuda.synchronize()

        identity = dict(
            aot_spec=_candidate_launch_spec(cfg, sms, launches[-1][2], inputs.q),
            variant=cfg.variant_name,
            config=dataclasses.asdict(cfg),
            resolved_config=stage_config,
            tactic=dataclasses.asdict(tactic),
            explicit_auto_fields=sorted(args._auto_fields),
            stages=["K2"],
            binaries=binaries,
            cubin_sha256=binaries[-1]["cubin_sha256"],
            resources=binaries[-1]["resources"],
            l2_raster=l2_raster,
            l2_raster_requested=getattr(args, "l2_raster", False),
            admission=admission,
        )
        self.args, self.cfg, self.sms, self.inputs = args, cfg, sms, inputs
        self.rows, self.tiles, self.capacity = rows, tiles, capacity
        self.banks, self.span = banks, span
        self.thresholds, self.admission = thresholds, admission
        self.admission_key = admission_key
        self.records = records
        self.schedule, self.tile_ends = schedule, tile_ends
        self.reuse, self.reuse_counts = reuse, reuse_counts
        self.graph, self.identity = graph, identity
        self.stages = identity["stages"]

    def capture(self):
        _reset_counters(self.counts)
        _, fn, arguments = self.launches[-1]
        fn(*arguments)

    def check(self):
        cfg, inputs, thresholds = self.cfg, self.inputs, self.thresholds
        self.records.fill_(_RECORD_POISON)
        self.counts.fill_(0x51515151)
        # Correctness replays may change lengths after the timing plan.
        for _, fn, arguments in self.launches[:-1]:
            fn(*arguments)
        torch.cuda.synchronize()
        self.graph.replay()
        torch.cuda.synchronize()
        if cfg.banked_candidates:
            return _check_banked_records(
                inputs,
                thresholds,
                cfg.math_mode,
                self.banks,
                self.span,
                self.counts,
                self.records,
            )
        return _check_pooled_records(
            lambda row: (_dense_scores(inputs, row, cfg.math_mode), 0),
            thresholds,
            self.capacity,
            self.counts,
            self.records,
        )

    def report(self, median_ms, samples_ms):
        args, cfg, inputs = self.args, self.cfg, self.inputs
        rows, banks, capacity = self.rows, self.banks, self.capacity
        records, counts = self.records, self.counts
        self.graph.replay()
        torch.cuda.synchronize()
        stored = int(
            records[:, :banks].clamp(0, self.span).sum()
            if cfg.banked_candidates
            else counts[:, 1].clamp(0, capacity).sum()
        )
        input_bytes = {
            name: tensor.numel() * tensor.element_size()
            for name, tensor in (
                ("query", inputs.q),
                ("pages", inputs.pool),
                ("weights", inputs.weights),
                ("block_table", inputs.table),
                ("context_lens", inputs.lengths),
                ("thresholds", self.thresholds),
            )
        }
        if cfg.uniform_query_weight:
            input_bytes["weights"] = 0
        metrics = _metrics(
            cfg,
            args,
            [0] * rows,
            inputs.row_lengths().flatten().tolist(),
            input_bytes,
            {
                "candidate_records": (stored, 8),
                "counts": (rows, 4),
                **(
                    {"bank_headers": (rows * banks, 8)} if cfg.banked_candidates else {}
                ),
            },
            median_ms,
        )
        metrics["bandwidth"]["output_method"] = (
            "producer counts read after a replay outside timing"
        )
        return dict(
            problem=dataclasses.asdict(make_problem(args)),
            scorer="paged-decode",
            request_lengths=inputs.lengths.tolist(),
            publication="banked" if cfg.banked_candidates else "pooled",
            **self.identity,
            samples_ms=[float(t) for t in samples_ms],
            median_ms=median_ms,
            tensor_core=metrics["tensor_core"],
            bandwidth=metrics["bandwidth"],
            timing_method="one block per arm; prepared K2 and counter reset",
            warmup_seconds=args.warmup,
            min_seconds=args.min_seconds,
            capacity=capacity,
            top_k=args.top_k,
            seed=args.seed,
            buffers={
                "records_ptr": records.data_ptr(),
                "counts_ptr": counts.data_ptr(),
                "thresholds_ptr": self.thresholds.data_ptr(),
                "shared_records": self.reuse,
                "shared_counts": self.reuse_counts,
            },
            correctness=True,
        )


def _k2_graph_edges(handle, checked):
    """Query annotated edges and return an owned snapshot of Python integers."""
    import ctypes

    # cuda.bindings edgeData objects point into a C array the binding frees
    # before returning, so the edge array must be owned here.
    class EdgeData(ctypes.Structure):
        _fields_ = [
            ("from_port", ctypes.c_ubyte),
            ("to_port", ctypes.c_ubyte),
            ("type", ctypes.c_ubyte),
            ("reserved", ctypes.c_ubyte * 5),
        ]

    try:
        library = ctypes.CDLL("libcuda.so.1")
        get_edges = library.cuGraphGetEdges_v2
    except (OSError, AttributeError) as error:
        raise RuntimeError(
            "K2 graph inspection requires an annotated graph-edge query; "
            "libcuda.so.1 must expose cuGraphGetEdges_v2"
        ) from error
    get_edges.restype = ctypes.c_int
    get_edges.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(EdgeData),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    count = ctypes.c_size_t()
    checked((get_edges(int(handle), None, None, None, ctypes.byref(count)),))
    sources = (ctypes.c_void_p * count.value)()
    destinations = (ctypes.c_void_p * count.value)()
    annotations = (EdgeData * count.value)()
    checked(
        (
            get_edges(
                int(handle), sources, destinations, annotations, ctypes.byref(count)
            ),
        )
    )
    sources = sources[: count.value]
    destinations = destinations[: count.value]
    annotations = annotations[: count.value]

    return [
        dict(
            source=int(source),
            destination=int(destination),
            type=int(annotation.type),
            from_port=int(annotation.from_port),
            to_port=int(annotation.to_port),
        )
        for source, destination, annotation in zip(
            sources, destinations, annotations, strict=True
        )
    ]


class K2ResetGuard:
    """Proof that every timed K2 interval follows its counter reset.

    ``captured`` holds the K2 and memset node counts of the captured graph.
    """

    def __init__(self, captured):
        self.captured = captured

    @classmethod
    def from_graph(cls, graph):
        """Verify the captured reset dependencies before accepting K2 intervals."""
        from cuda.bindings import runtime

        def checked(result):
            if int(result[0]) != 0:
                raise RuntimeError(f"K2 graph inspection failed: {result[0]}")
            return result[1:]

        handle = graph.raw_cuda_graph()
        _, count = checked(runtime.cudaGraphGetNodes(handle, 0))
        captured, _ = checked(runtime.cudaGraphGetNodes(handle, count))
        nodes = {}
        for node in captured:
            (kind,) = checked(runtime.cudaGraphNodeGetType(node))
            if kind == runtime.cudaGraphNodeType.cudaGraphNodeTypeMemset:
                nodes[int(node)] = "memset"
            elif kind == runtime.cudaGraphNodeType.cudaGraphNodeTypeKernel:
                # Only scorers belong between the memset resets in this graph.
                # Match the kernel count to CUPTI's named K2 nodes below.
                nodes[int(node)] = "K2"
            else:
                raise RuntimeError(f"unexpected K2 headline graph node: {kind}")

        edges = _k2_graph_edges(handle, checked)
        return cls(cls.validate(nodes, edges))

    @staticmethod
    def validate(nodes, edges):
        """A pure-K2 graph contains only scorers and fully ordered memset resets."""
        if not nodes or "K2" not in nodes.values():
            raise RuntimeError("K2 headline graph has no scorer")
        if any(kind not in ("memset", "K2") for kind in nodes.values()):
            raise RuntimeError("K2 headline graph has a kernel predecessor")
        incoming = {node: [] for node in nodes}
        for edge in edges:
            if edge["source"] not in nodes or edge["destination"] not in nodes:
                raise RuntimeError("K2 headline graph has an unknown endpoint")
            if any(edge[key] != 0 for key in ("type", "from_port", "to_port")):
                raise RuntimeError(
                    "K2 headline graph requires full default dependencies"
                )
            incoming[edge["destination"]].append(edge["source"])
        for node, kind in nodes.items():
            if kind == "K2" and (
                not incoming[node]
                or any(nodes[parent] != "memset" for parent in incoming[node])
            ):
                raise RuntimeError("K2 headline requires a memset predecessor")
        return {
            kind: sum(value == kind for value in nodes.values())
            for kind in ("K2", "memset")
        }

    def check_counts(self, index, window):
        """Each window holds exactly the captured K2 and memset nodes."""
        captured = self.captured
        stages = [node["stage"] for node in window["nodes"]]
        k2 = stages.count("K2")
        resets = stages.count("reset or unclassified")
        if (
            k2 == captured["K2"]
            and resets == captured["memset"]
            and k2 + resets == len(stages)
        ):
            return
        raise RuntimeError(
            "K2 activities do not match the captured reset graph "
            f"in window {index}: CUPTI K2={k2}, memset={resets}, "
            f"other={len(stages) - k2 - resets}; "
            f"captured K2={captured['K2']}, memset={captured['memset']}"
        )

    def check(self, activity):
        """Use full memset edges, and kernel timestamps for kernel predecessors.

        Runtime memset graph nodes can appear as internal kernels in CUPTI, with
        end stamps after the next kernel's start even when PDL is disabled. Their
        default graph edges prove completion; kernel predecessors still must end
        before K2 starts.
        """
        for index, window in enumerate(activity["replays"]):
            self.check_counts(index, window)
            saw_reset, kernel_end = False, 0
            for node in sorted(window["nodes"], key=lambda node: node["start_ns"]):
                if node["stage"] == "reset or unclassified":
                    saw_reset = True
                else:
                    if node["stage"] == "K2" and (
                        not saw_reset or kernel_end > node["start_ns"]
                    ):
                        raise RuntimeError(
                            "K2 interval overlaps or lacks its counter reset"
                        )
                    kernel_end = max(kernel_end, node["end_ns"])
                    saw_reset = False


def _k2_intervals(
    replay,
    windows,
    mode,
    settle_seconds,
):
    """CUPTI scorer intervals; PrimsTS requires graph-verified counter resets."""
    graph = getattr(replay, "__self__", None)
    if graph is None or not hasattr(graph, "raw_cuda_graph"):
        raise RuntimeError("K2 timing requires an inspectable CUDA graph")
    guard = K2ResetGuard.from_graph(graph)
    activity = graph_activities(
        replay,
        windows,
        mode,
        required=("K2",),
        settle_seconds=settle_seconds,
    )
    guard.check(activity)
    return [
        node["duration_us"]
        for window in activity["replays"]
        for node in window["nodes"]
        if node["stage"] == "K2"
    ]


def _timing_scope(missing):
    """What one arm's headline times, as the timing table names it."""
    if missing is None:
        return "K2 kernel interval (CUPTI)"
    return f"reset + K2 graph, CUDA events ({missing})"


def _comparison_identity(comparison, arms):
    """Mark arms whose resolved config and stage cubins match the baseline's."""

    def identity(arm):
        if not arm.get("resolved_config"):
            return None
        binaries = arm.get("binaries", [{"cubin_sha256": arm.get("cubin_sha256")}])
        hashes = [(item.get("stage"), item.get("cubin_sha256")) for item in binaries]
        if not hashes or any(value is None for _, value in hashes):
            return None
        return (
            arm["resolved_config"],
            hashes,
            arm.get("threshold"),
            arm.get("admission"),
        )

    baseline, *others = comparison["blocks"]
    expected = identity(arms[baseline])
    for label in others:
        if expected is not None and identity(arms[label]) == expected:
            comparison["verdicts"][label] = (
                f"{K2Verdict.IDENTICAL_PREFIX.value}{baseline}"
            )


def _candidate_launch_spec(cfg, num_sms, raw, q):
    """Record the measured argument layouts for the packaged CPU build path."""
    names = (
        "kv_fused",
        "q",
        "weights",
        "values",
        "block_table",
        "index_counts",
        "context_lens",
        "schedule_meta",
        "tile_meta",
        "policy_words",
        "key_scales",
    )
    tensors = dict(zip(names, raw[: len(names)], strict=True), q=q)
    return dict(
        kernel="PrimsTSFP8MQASelectiveLogitsKernel",
        num_heads=cfg.num_heads,
        head_dim=cfg.head_dim,
        num_sms=num_sms,
        cfg=dataclasses.asdict(cfg),
        schema_version=2,
        tensors={
            name: None
            if tensor is None
            else dict(
                shape=list(tensor.shape),
                stride=list(tensor.stride()),
                dtype=str(tensor.dtype).removeprefix("torch."),
            )
            if isinstance(tensor, torch.Tensor)
            else dict(scalar=float(tensor), dtype="float32")
            for name, tensor in tensors.items()
        },
    )


def _candidate_kv_inputs(cfg, args, keys, scales):
    """Pack keys and scales for the resolved kernel's physical layout."""
    from flashinfer.experimental.attn_scores.prims_ts.tools.benchmark_utils import (
        _fuse_paged_kv,
    )

    device = keys[0].device
    if cfg.contiguous_kv:
        return (
            torch.cat(keys).view(torch.uint8),
            torch.tensor(
                [[i * args.kv_len] for i in range(args.batch)],
                device=device,
                dtype=torch.int32,
            ),
            torch.cat(scales).view(1, -1),
        )
    pools = [
        _fuse_paged_kv(k, scale, cfg.page_size).flatten(1)
        for k, scale in zip(keys, scales, strict=True)
    ]
    offsets = [sum(p.shape[0] for p in pools[:i]) for i in range(len(pools))]
    return (
        torch.cat(pools),
        torch.stack(
            [
                torch.arange(p.shape[0], device=device, dtype=torch.int32) + offset
                for p, offset in zip(pools, offsets, strict=True)
            ]
        ),
        None,
    )


class CandidateScorer(PreparedScorer):
    """Contiguous or paged prefill: one reset + K2 graph checked by ``CandidateOracle``."""

    def __init__(self, args, shared=None):
        import cutlass.cute as cute

        from flashinfer.experimental.attn_scores.prims_ts.attn_score_compile_cache import (
            _decode_compile_spec,
            candidate_signature,
            compile_or_load,
            signature_arguments,
        )
        from flashinfer.experimental.attn_scores.prims_ts.attn_score_kernel import (
            PrimsTSFP8MQASelectiveLogitsKernel,
        )

        if not torch.cuda.is_available():
            raise RuntimeError("a supported CUDA device is required")
        torch.backends.cuda.matmul.allow_tf32 = False
        arch = attn_score_arch(torch.cuda.get_device_capability())
        if arch is None:
            raise ValueError("unsupported GPU architecture")
        cfg, tactic, stage_config = resolve_configs(
            args,
            arch.name,
            torch.cuda.get_device_properties(
                torch.cuda.current_device()
            ).multi_processor_count,
        )
        spec_key = None
        q, keys, weights, scales, starts, ends = (
            _load_inputs(args, cfg) if shared is None else shared.inputs
        )
        if (
            q.dtype != torch.float8_e4m3fn
            or weights.dtype != torch.float32
            or weights.shape != q.shape[:2]
            or starts.dtype != torch.int32
            or ends.dtype != torch.int32
            or starts.shape != (q.shape[0],)
            or ends.shape != starts.shape
            or any(
                k.dtype != q.dtype or k.shape != (args.kv_len, args.head_dim)
                for k in keys
            )
            or any(
                scale.dtype != torch.float32 or scale.shape != (args.kv_len,)
                for scale in scales
            )
            or not bool(
                ((starts >= 0) & (ends >= starts) & (ends <= args.kv_len)).all()
            )
        ):
            raise ValueError(
                "invalid FP8 tensors, FP32 scales/weights, or per-row key bounds"
            )
        offsets = None
        raster = None
        if (
            shared is not None
            and cfg == shared.cfg
            and (not cfg.banked_raster or args.capacity == shared.args.capacity)
        ):
            context, schedule, tiles, tile_count = shared.metadata
            offsets = shared.offsets
            raster = shared.raster
        elif cfg.banked_candidates and cfg.contiguous_kv:
            # Banked contiguous publication reads row bounds of one request.
            context, schedule, tiles = ends, starts, starts
            tile_count = math.ceil(args.query_rows / cfg.tile_q)
            if cfg.banked_raster:
                sms = torch.cuda.get_device_properties(q.device).multi_processor_count
                raster = prefill_binding._banked_raster(
                    cfg, args.query_rows, args.kv_len, sms, args.compression_ratio
                )
                schedule = ends.new_tensor(raster)
                raster = tuple(map(tuple, raster))
                offsets = ends.new_tensor(
                    prefill_binding.raster_offsets(cfg, raster, args.capacity)
                )
        else:
            context, schedule, tiles = _candidate_tile_inputs(cfg, args, starts, ends)
            tile_count = len(context)
        if shared is not None:
            kv, table, aux = shared.kv, shared.table, shared.aux
        else:
            kv, table, aux = _candidate_kv_inputs(cfg, args, keys, scales)
        padded = _candidate_rows(args, cfg)
        buffers = cfg.candidate_buffers(padded, args.capacity, _request_offsets(args))
        reuse_values = (
            shared is not None
            and cfg.float_thresholds == shared.cfg.float_thresholds
            and tuple(shared.values.shape) == buffers.values
        )
        values = (
            shared.values
            if reuse_values
            else torch.empty(buffers.values, device="cuda", dtype=torch.int64)
        )
        reuse_counts = reuse_values and tuple(shared.counts.shape) == buffers.counts
        counts = (
            shared.counts
            if reuse_counts
            else torch.zeros(buffers.counts, device="cuda", dtype=torch.int32)
        )
        inputs = (q, keys, weights, scales, starts, ends)
        # Thresholds depend on the inputs and admission settings only.
        admission_key = args.top_k
        oracle = (
            shared.oracle
            if shared is not None and shared.admission_key == admission_key
            else CandidateOracle(args, inputs)
        )
        if shared is not None and shared.admission_key == admission_key:
            thresholds, admission = shared.thresholds, shared.admission
        else:
            thresholds, admission = CandidateOracle.admission(args, inputs, oracle)
        reuse_policy = reuse_values and shared.admission_key == admission_key
        if reuse_policy:
            policy = shared.policy
        else:
            # Padded rows past the last query admit nothing.
            policy = torch.full((padded,), math.inf, device="cuda", dtype=torch.float32)
            policy[: len(thresholds)] = torch.tensor(thresholds, dtype=torch.float32)
        if not cfg.float_thresholds:
            policy = policy.view(torch.int32)
        cls = PrimsTSFP8MQASelectiveLogitsKernel
        kernel = cls.from_config(
            cfg,
            torch.cuda.get_device_properties(0).multi_processor_count,
            allow_serial_accumulator=True,
        )
        raw = (
            kv,
            q.reshape(-1, args.head_dim, 1).view(torch.uint8),
            _uniform_weight_value(args) if cfg.uniform_query_weight else weights,
            values,
            offsets if cfg.banked_raster else table,
            counts,
            context,
            schedule,
            tiles,
            policy,
            aux,
            kv.shape[0],
            tile_count,
            args.capacity,
            buffers.segment_capacity,
            cfg.work_item_length(getattr(args, "kv_per_work_item", None)),
        )

        kernel, signature = candidate_signature(kernel, raw)
        options = _compile_options(arch.name, kernel)
        stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        fn, binary = _cached_stage(
            "K2",
            lambda compile_fn: compile_or_load(
                kernel,
                (stream,),
                options,
                arch.name,
                compile_fn,
                enable_tvm_ffi=True,
                tensor_specs=_decode_compile_spec(kernel, signature)[1:],
            ),
            lambda: cute.compile(
                kernel, *signature_arguments(signature), stream, options=options
            ),
        )
        cubin_hash, resources = binary["cubin_sha256"], binary["resources"]

        self.fn, self.raw, self.binary = fn, raw, binary
        if cfg.banked_candidates:
            values.zero_()
        else:
            values.fill_(_RECORD_POISON if cfg.global_pooled else -1)
        counts.zero_()
        self._launch()
        torch.cuda.synchronize()
        first_check = oracle.check(
            cfg,
            thresholds,
            values,
            counts,
            args.kv_per_work_item,
            capacity=args.capacity,
            offsets=offsets,
            raster=raster,
        )

        self.cfg, self.values, self.counts = cfg, values, counts
        self.work_item = args.kv_per_work_item
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self.capture()
        graph.replay()
        torch.cuda.synchronize()

        self.args, self.tactic, self.stage_config = args, tactic, stage_config
        self.inputs, self.oracle = inputs, oracle
        self.thresholds, self.admission = thresholds, admission
        self.admission_key = admission_key
        self.kv, self.table, self.aux, self.policy = kv, table, aux, policy
        self.metadata = (context, schedule, tiles, tile_count)
        self.offsets = offsets
        self.raster = raster
        self.reuse_values, self.reuse_counts = reuse_values, reuse_counts
        self.first_check, self.graph = first_check, graph
        self.identity = dict(
            variant=cfg.variant_name,
            config=dataclasses.asdict(cfg),
            tactic=dataclasses.asdict(tactic),
            explicit_auto_fields=sorted(args._auto_fields),
            spec_key=spec_key,
            binaries=[binary],
            cubin_sha256=cubin_hash,
            resources=resources,
        )

    def _launch(self):
        self.fn(*self.raw)

    def capture(self):
        if self.cfg.banked_candidates and not self.cfg.banked_raster:
            _reset_counters(self.values[:, :8])
        _reset_counters(self.counts)
        self._launch()

    def check(self):
        self.values.fill_(_RECORD_POISON)
        self.counts.fill_(0x51515151)
        self.graph.replay()
        torch.cuda.synchronize()
        return self.oracle.check(
            self.cfg,
            self.thresholds,
            self.values,
            self.counts,
            self.work_item,
            capacity=self.args.capacity,
            offsets=self.offsets,
            raster=self.raster,
        )

    def report(self, median_ms, samples_ms):
        args, cfg, values, counts = self.args, self.cfg, self.values, self.counts
        q, keys, weights, scales, starts, ends = self.inputs
        context, schedule, tiles, _ = self.metadata
        table, policy, first_check = self.table, self.policy, self.first_check
        # Each logical input and metadata buffer is counted once, not per reload.
        input_bytes = {
            "query": q.numel() * q.element_size(),
            "keys": sum(key.numel() * key.element_size() for key in keys),
            "key_scales": sum(scale.numel() * scale.element_size() for scale in scales),
            "weights": (
                0
                if cfg.uniform_query_weight
                else weights.numel() * weights.element_size()
            ),
        }
        metadata = [("context_lens", context), ("tile_meta", tiles)]
        if cfg.banked_raster:
            metadata.append(("schedule_meta", schedule))
            metadata.append(("segment_offsets", self.offsets))
        elif not cfg.contiguous_kv or not cfg.banked_candidates:
            metadata.append(("block_table", table))
            if cfg.epi_wg_kv > 1 or cfg.schedule_has_sentinel:
                metadata.append(("schedule_meta", schedule))
        metadata.append(("thresholds", policy))
        seen = {q.untyped_storage().data_ptr(), weights.untyped_storage().data_ptr()}
        seen.update(t.untyped_storage().data_ptr() for t in (*keys, *scales))
        for name, tensor in metadata:
            ptr = tensor.untyped_storage().data_ptr()
            if ptr not in seen:
                input_bytes[name] = tensor.numel() * tensor.element_size()
                seen.add(ptr)
        output_elements = _probe_writes(
            cfg, args, values, counts, self.graph.replay, self.offsets
        )
        metrics = _metrics(
            cfg,
            args,
            starts.tolist(),
            ends.tolist(),
            input_bytes,
            output_elements,
            median_ms,
        )
        metrics["bandwidth"]["output_method"] = (
            "sentinel probe of the reset-inclusive candidate graph outside timing"
        )
        binary = self.binary
        return dict(
            problem=dataclasses.asdict(make_problem(args)),
            scorer="candidate",
            resolved_config=self.stage_config,
            variant=cfg.variant_name,
            config=dataclasses.asdict(cfg),
            tactic=dataclasses.asdict(self.tactic),
            aot_spec=_candidate_launch_spec(
                cfg,
                torch.cuda.get_device_properties(0).multi_processor_count,
                self.raw,
                q,
            ),
            explicit_auto_fields=sorted(args._auto_fields),
            spec_key=None,
            binaries=[binary],
            cubin_sha256=binary["cubin_sha256"],
            samples_ms=[float(t) for t in samples_ms],
            median_ms=median_ms,
            tensor_core=metrics["tensor_core"],
            bandwidth=metrics["bandwidth"],
            timing_method="one block per arm; K2 graph includes header/count reset",
            resources=binary["resources"],
            warmup_seconds=args.warmup,
            min_seconds=args.min_seconds,
            capacity=args.capacity,
            top_k=args.top_k,
            seed=args.seed,
            admission=self.admission,
            buffers={
                "values_ptr": values.data_ptr(),
                "counts_ptr": counts.data_ptr(),
                "shared_values": self.reuse_values,
                "shared_counts": self.reuse_counts,
            },
            correctness=True,
            total_candidates=None
            if first_check is None
            else sum(item["stored_count"] for item in first_check),
            overflow_rows=None
            if first_check is None
            else [item["row"] for item in first_check if item["overflow"]],
        )


def _stage_timing_orders(args, calls, **timing_options):
    """Warm and time each arm in A/A and both orders when requested."""
    aa = {}
    if args.timing_protocol == "block":
        for label, call in calls.items():
            aa[label] = [
                time_stage_arms(
                    args, {label: call}, **(timing_options | {"baseline_label": label})
                )["blocks"][label]
                for _ in range(2)
            ]
    comparison = time_stage_arms(args, calls, **timing_options)
    timing_orders = {"AB": comparison}
    if args.timing_protocol == "block":
        timing_orders["BA"] = time_stage_arms(
            args, dict(reversed(calls.items())), **timing_options
        )
    return comparison, timing_orders, aa


def run_candidate(args):
    from flashinfer.experimental.attn_scores.prims_ts.tools.benchmark_utils import (
        GPUClockMonitor,
        full_check_status,
    )

    arch = attn_score_arch(torch.cuda.get_device_capability())
    if arch is None:
        raise ValueError("gpu_arch: unsupported GPU architecture")
    sms = torch.cuda.get_device_properties(
        torch.cuda.current_device()
    ).multi_processor_count
    if args.autotune:
        args.base_tactic = _autotuned_tactic(args)
    options, skipped = supported_arms(args, arch.name, sms)
    _print_skipped(skipped)
    _print_same_as(options)
    groups, notes = _input_groups(options, arch.name, sms)
    _print_notes(notes)
    dispatch = _dispatch_config(options[_baseline_label(options)], arch.name, sms)
    _print_dispatch_wrapper(args, dispatch)
    identity = source_identity(script=BENCH_CLI)
    identity["timing_script_sha256"] = hashlib.sha256(
        TIMING_SCRIPT.read_bytes()
    ).hexdigest()
    provenance = _static_environment(identity)
    arms, shared = {}, {}
    for label, arm_options in options.items():
        group = groups[label]
        scorer = DecodeScorer if _decode_route(arm_options) else CandidateScorer
        arms[label] = scorer(arm_options, shared.get(group))
        shared[group] = arms[label]
    before = {label: [arm.check() for _ in range(3)] for label, arm in arms.items()}
    missing = _cupti_missing(args.activities)
    if missing is not None:
        notes.append(
            f"{missing}: the headline is the CUDA-event median of the reset + K2 "
            "graph; install cupti-python for the K2 kernel interval"
        )
        _print_notes(notes[-1:])

    sample_k2 = functools.partial(
        _k2_intervals,
        windows=args.activity_replays,
        mode=args.activities,
        settle_seconds=args.warmup,
    )
    calls = {label: arm.graph.replay for label, arm in arms.items()}
    timing_options = dict(
        capture_calls={label: arm.capture for label, arm in arms.items()},
        kernel_samples=dict.fromkeys(arms, sample_k2) if missing is None else None,
        baseline_label=next(iter(arms)),
    )
    comparison, timing_orders, aa = _stage_timing_orders(args, calls, **timing_options)
    for order in timing_orders.values():
        for block in order["blocks"].values():
            block["timing_scope"] = _timing_scope(missing)
    activities = {}
    with GPUClockMonitor() as monitor:
        for label, arm in arms.items():
            begin = time.time_ns()
            activity = graph_activities(
                arm.graph.replay,
                args.activity_replays,
                args.activities,
                arm.stages,
                capture=arm.capture,
                replay_batch=args.replay_batch,
                settle_seconds=args.warmup,
            )
            activity["clocks"] = (
                _diagnostic_clocks(monitor, begin, time.time_ns())
                if activity.get("available", True)
                else None
            )
            activities[label] = activity
    after = {label: arm.check() for label, arm in arms.items()}
    reports = {}
    for label, arm in arms.items():
        block = comparison["blocks"][label]
        reports[label] = arm.report(
            block["median_us"] / 1000, [sample / 1000 for sample in block["samples_us"]]
        )
        reports[label].update(
            time_graph="k2",
            timing_scope=block["timing_scope"],
            **provenance,
            **_gpu_environment(),
        )
    _comparison_identity(comparison, reports)
    result = dict(
        status=full_check_status((before, after)),
        source=identity,
        scorer="/".join(
            dict.fromkeys(
                "paged-decode" if _decode_route(arm) else "candidate"
                for arm in options.values()
            )
        ),
        dispatch_config=dispatch,
        dispatch_tactic=_dispatch_tactic(
            options[_baseline_label(options)], arch.name, sms
        ),
        dispatch_wrapper=_dispatch_wrapper(args, dispatch),
        dispatch_autotune=getattr(args, "dispatch_autotune", None),
        skipped=skipped,
        notes=notes,
        time_graph="k2",
        timing_scope=_shared_scope(comparison["blocks"]),
        arms=reports,
        activities=activities,
        comparison=comparison,
        correctness=dict(before=before, after=after),
        timing_orders=timing_orders,
        aa=aa,
        aa_floor_pct=max(
            (
                100 * abs(pair[1]["median_us"] / pair[0]["median_us"] - 1)
                for pair in aa.values()
            ),
            default=None,
        ),
    )
    if getattr(args, "explore_shape_cells", None) and result["status"] == "complete":
        record_cell_measurements(
            result,
            cell_benchmark_preview(
                args,
                args.explore_shape_cells,
                offers=_preview_offers(
                    options,
                    [label for label in result["arms"] if label != DISPATCH],
                ),
                arch_name=arch.name,
            ),
        )
    if args.output:
        _save_result(args.output, result)
    print_summary(result, verbose=getattr(args, "verbose", False))
    return result


def validate_args(args, *, gpu=False):
    """Check the scalar flags, then resolve every arm (``supported_arms``)."""
    if (
        min(
            args.batch,
            args.query_rows,
            args.kv_len,
            args.top_k,
            args.activity_replays,
            args.num_sms,
            args.replay_batch,
        )
        <= 0
    ):
        raise ValueError(
            "workload/timing: dimensions, activity-replays and num-sms must be positive"
        )
    if args.warmup < 0 or args.pause_seconds < 0 or not args.min_seconds > 0:
        raise ValueError(
            "timing: warmup and pause-seconds must be nonnegative, min-seconds positive"
        )
    _uniform_query_weight_arg(args)
    lengths = getattr(args, "request_lengths", None)
    if lengths is not None and (
        not _decode_route(args)
        or len(lengths) != args.batch
        or any(n < 0 or n > args.kv_len for n in lengths)
    ):
        raise ValueError(
            "request-lengths requires paged decode and one length in [0, kv-len] per request"
        )
    if getattr(args, "kernel", "candidate") == "chain":
        if args.compression_ratio is None:
            args.compression_ratio = 4
        validate_public_chain(args, gpu=gpu)
        return
    if getattr(args, "kernel", "candidate") == "sample":
        if args.compression_ratio is None:
            args.compression_ratio = 4
        validate_sample(args, gpu=gpu)
        return
    if getattr(args, "compare_cutedsl", False):
        raise ValueError("compare-cutedsl requires --kernel sample")
    if _decode_compression_ratio(args) <= 0:
        raise ValueError("compression-ratio must be positive")
    combos = _arm_combos(args)
    if getattr(args, "l2_raster", False) and not _decode_route(args):
        raise ValueError("--l2-raster requires paged decode")
    if getattr(args, "max_kv_len", None) is not None:
        if args.max_kv_len < args.kv_len:
            raise ValueError("max-kv-len: must cover --kv-len")
        if not all(_decode_route(arm) for arm in combos):
            raise ValueError(
                "max-kv-len: sizes the paged decode KV pool; prefill inputs "
                "are sized to --kv-len"
            )
    if args.balanced and not any(_decode_route(arm) for arm in combos):
        raise ValueError("balanced requires paged decode with synthetic paged KV")
    make_problem(args)
    arch, sms = args.gpu_arch, args.num_sms
    if gpu:
        if not torch.cuda.is_available():
            raise ValueError("gpu_arch: a supported CUDA device is required")
        device = torch.cuda.current_device()
        target = attn_score_arch(torch.cuda.get_device_capability(device))
        if target is None:
            raise ValueError("gpu_arch: unsupported GPU architecture")
        arch, sms = (
            target.name,
            torch.cuda.get_device_properties(device).multi_processor_count,
        )
    supported_arms(args, arch, sms)


def cell_benchmark_preview(
    args, table, *, offers=None, arch_name=None, live_plans=None
):
    decode = _decode_route(args)
    return preview_cell(
        table,
        arch_name=arch_name or args.gpu_arch,
        rows=args.batch * args.query_rows if decode else args.query_rows,
        keys=_max_kv_len(args) if decode else args.kv_len,
        heads=args.num_heads,
        dim=args.head_dim,
        next_n=args.query_rows if decode else None,
        page_size=args.page_size,
        top_k=args.top_k,
        math_mode=args.math_mode,
        compression_ratio=_decode_compression_ratio(args),
        in_dtype="fp8",
        out_dtype="fp32",
        autotune=args.autotune,
        config_offers=offers,
        uniform_query_weight=_uniform_query_weights(args),
        base_tactic=getattr(args, "base_tactic", None),
        live_plans=live_plans,
    )


def record_cell_measurements(result, preview):
    """Keep only exploration offers that match a measured stage."""
    # The sampler bench passes; the candidate bench completes its full check.
    if result["status"] not in ("pass", "complete"):
        return
    retained = []
    for candidate in preview["candidates"]:
        overrides = candidate.get("overrides")
        measured = result["arms"].get(candidate.get("arm"))
        if not overrides or measured is None:
            continue
        if "k2" in overrides:
            same = measured["variant"] in candidate["kernel_names"]["K2"]
        elif preview["key"]["phase"] == "prefill":
            live = measured["resolved_config"]["k1"]
            same = all(
                live.get(
                    "sample_occupancy_multiplier" if field == "ctas_per_sm" else field
                )
                == value
                for field, value in overrides["k1"].items()
                if value is not None
            )
        else:
            live = measured["resolved_config"]["k1"]
            same = (
                "k1_config" in candidate
                and all(
                    live.get(field) == value
                    for field, value in candidate["k1_config"].items()
                )
                and live.get("score_ctas") == candidate["k1"]["grid_ctas"]
                and measured["tactic"]["proposal"] == candidate["k1_proposal"]
            )
        if same:
            retained.append(candidate)
        else:
            candidate["ineligible"] = "the measured stage differs from the draft bind"
            preview["rejected"].append(candidate)
    result["cell_exploration"] = {
        **preview,
        "candidates": retained,
        "cpu_preview": False,
    }


class SamplerInspection:
    """Owner-side adapter for sampler timing, exact draws and chain state.

    Decode timing uses the production PDL stages. For standalone probes, omit
    the paged sampler's reset pointer so it cannot write chain-owned storage.
    Non-PDL paged sampler builds read bounds from the previous completed replay.
    Prefill uses the standalone sampler for both timing and probes.
    """

    def __init__(self, owner, *, phase, heads, page_size):
        self.phase, self.heads, self.page_size = phase, heads, page_size
        self.engine = (
            owner._last_workspace if phase == "decode" else owner._capacity_plan._engine
        )
        self.kernel = self.engine._sampler_build(pdl=False)
        self.arguments = self.engine._sampler_args
        if phase == "decode":
            self.arguments = (*self.arguments[:-1], None)
        self.kind = self.engine._sampler_kind

    @property
    def tactic(self):
        tactic = self.engine.sampler_tactic
        return {"backend": "cutedsl"} if tactic is None else dataclasses.asdict(tactic)

    @property
    def resolved(self):
        state = self.engine if self.phase == "decode" else self.engine._backend
        return dict(state.sampler_config)

    def run(self):
        return self.kernel(*self.arguments)

    @property
    def row_bounds(self):
        offset = 4 if self.phase == "decode" else 5
        return self.arguments[offset : offset + 2]

    def timing_stages(self):
        """Use production PDL from paged metadata through proposal in both routes.

        This includes the candidate schedule, whether built separately or in
        fused METADATA. Contiguous prefill measures the standalone sampler.
        """
        if self.phase == "decode":
            return tuple(
                (name, functools.partial(fn, *args))
                for name, fn, args in self.engine._stages
                if name in ("METADATA", "BALANCE") or name.startswith("K1")
            )
        return (("K1", self.run),)

    def admission(self, rows):
        """Report the K2 boundary counts' failures and the chain's recovery rows."""
        snapshot = self.snapshot(rows)
        return {
            field: snapshot[field]
            for field in ("overflow_rows", "underflow_rows", "recovery_rows")
        }

    def threshold_bits(self, rows):
        return self.thresholds[:rows].contiguous().view(torch.int32).clone()

    @property
    def thresholds(self):
        return self.arguments[8] if self.phase == "decode" else self.engine.thresholds

    def probe(self):
        return sampler_probe(self.kind, self.arguments, self.heads, self.page_size)

    def score_evidence(self, rows):
        """Observe the complete sample plane, outside timed launches."""
        if self.kind == "prefill_fp8":
            scores, upper = self.arguments[4], self.arguments[9]
        elif self.kind == "decode_primsts":
            scores, upper = self.arguments[6:8]
        else:
            raise ValueError(f"sampler has no score evidence adapter: {self.kind}")
        scores.fill_(float("nan"))
        upper.fill_(float("nan"))
        self.run()
        torch.cuda.synchronize()
        return sampler_probe_positions(self.kind, (scores, upper))[0][:rows].view(
            torch.float32
        )

    def snapshot(self, rows):
        """Observe K2 counts and K3 recovery membership outside timing.

        K3 rewrites the counts and paged K4 retires the queue. Observe each
        producer before its consumer and finish the paged chain so the next
        public call can reuse its workspace.
        """
        state = self.engine
        if self.phase == "decode":
            queue = state._reset[5]
            calls = (
                (name, functools.partial(fn, *args)) for name, fn, args in state._stages
            )
            qtile = 1
        else:
            queue = state.recovery_queue
            calls = ((name, stage.run) for name, stage in state.stages)
            qtile = state.recovery_qtile
            # Prefill keeps its recovery queue after a full public replay.
            tasks = int(queue[0])
            ids = queue[1 : 1 + tasks].cpu().tolist()
        bits = self.threshold_bits(rows).cpu().tolist()
        for name, call in calls:
            call()
            if name == "K2":
                break
        torch.cuda.synchronize()
        if self.phase == "decode":
            args = next(a for name, _, a in state._stages if name == "K2")
            counts, capacity, top_k = args[5], args[-3], state.out.shape[1]
            if counts.ndim == 2:
                counts = counts[:, 1]
        else:
            counts, capacity, top_k = state.counts, state.capacity, state.top_k
        producer_counts = counts[:rows].cpu().tolist()
        if self.phase == "decode":
            for _, call in calls:
                call()
            tasks = int(queue[0])
            ids = queue[1 : 1 + tasks].cpu().tolist()
            if state._recovery is not None:
                state._recovery.run(
                    reset_scratch=False, request_recovery=state._request_recovery
                )
        recovery = sorted(
            {
                row
                for index in ids
                for row in range(index * qtile, min((index + 1) * qtile, rows))
            }
        )
        starts, ends = self.row_bounds
        lengths = (ends[:rows] - starts[:rows]).tolist()
        # Selection emits the whole visible interval for rows at or below TopK.
        return dict(
            threshold_bits=bits,
            producer_counts=producer_counts,
            candidate_capacity=capacity,
            overflow_rows=[
                row
                for row, count in enumerate(producer_counts)
                if count < 0 or count > capacity
            ],
            underflow_rows=[
                row
                for row, (count, length) in enumerate(
                    zip(producer_counts, lengths, strict=True)
                )
                if length > top_k and 0 <= count < top_k
            ],
            recovery_rows=recovery,
        )


def sampler_probe(kind, arguments, heads, page_size):
    """Encode key positions injectively using the sampler's owned FP8 layout."""
    clones = {}

    def clone(x):
        if not isinstance(x, torch.Tensor):
            return x
        if id(x) not in clones:
            clones[id(x)] = x.clone()
        return clones[id(x)]

    args = [clone(x) for x in arguments]
    one = torch.ones((), dtype=torch.float8_e4m3fn).view(torch.uint8).item()
    if kind == "prefill_fp8":
        k, scale, q, w = args[:4]
        k.zero_()
        k[:, 0] = one
        scale.copy_(
            torch.arange(1, len(scale) + 1, device=scale.device, dtype=scale.dtype)
        )
        samples, upper = args[4], args[9]
    elif kind == "decode_primsts":
        pages, q, w, table = args[:4]
        pattern = torch.zeros((page_size, 128), device=pages.device, dtype=torch.uint8)
        pattern[:, 0] = one
        pages[:, : page_size * 128].copy_(pattern.reshape(1, -1))
        scales = pages[:, page_size * 128 :].view(torch.float32)
        positions = torch.arange(
            1, table.shape[1] * page_size + 1, device=pages.device, dtype=torch.float32
        ).reshape(-1, page_size)
        scales[table.long().flatten()] = positions.repeat(table.shape[0], 1)
        samples, upper = args[6], args[7]
        args[-1] = None
    else:
        raise ValueError(f"sampler has no exact index probe adapter: {kind}")
    q.zero_()
    q.reshape(-1, heads, 128)[:, 0, 0] = one
    if isinstance(w, torch.Tensor):
        w.zero_()
        w.reshape(-1, heads)[:, 0] = 1
    else:
        # Position codes must stay injective even when the measured weight is zero.
        args[3 if kind == "prefill_fp8" else 2] = 1.0
    samples.fill_(float("nan"))
    upper.fill_(float("nan"))
    # Prefill score storage includes collector padding beyond the live Q rows.
    buffers = (samples, upper)
    if kind == "prefill_fp8":
        buffers = tuple(value[: arguments[12]] for value in buffers)
    return tuple(args), buffers


def sampler_grid_signature(row):
    """Resolved backend and launch footprint, shared by measurement and ranking."""
    resolved, tactic = row.get("resolved", {}), row["tactic"]
    backend = tactic.get("backend", "cutedsl")
    if resolved:
        return (
            backend,
            *(
                resolved.get(f)
                for f in (
                    "parallel",
                    "num_sms",
                    "_score_slots",
                    "threads",
                    "sample_occupancy_multiplier",
                    "score_ctas",
                    "sample_copy_warps",
                )
            ),
            *(
                tuple(
                    resolved.get(field)
                    for field in (
                        "implementation",
                        "gather_warps",
                        "proposal_warps",
                        "pdl_trigger",
                        "tile_q",
                    )
                )
                if resolved.get("implementation") == "max_ctas"
                else ()
            ),
        )
    return (
        backend,
        *(tactic.get(f) for f in ("mode", "ctas_per_sm", "cta_shards", "tile_q")),
    )


def sampler_ranking_basis(default, candidate, *, phase=None):
    """Choose the metric from the resolved launch, never its display label."""
    if any(
        default["tactic"].get(field, fallback)
        != candidate["tactic"].get(field, fallback)
        for field, fallback in (
            ("proposal", "reference"),
            ("proposal_ctas", None),
            ("proposal_cluster_size", None),
            ("score_tile_extrema", False),
            ("pdl_prologue", None),
        )
    ):
        return "chain_proposal_choice"
    if any(
        default["tactic"].get(field, fallback)
        != candidate["tactic"].get(field, fallback)
        for field, fallback in (("sched_mode", None),)
    ):
        return "chain_schedule_choice"
    if sampler_grid_signature(default) == sampler_grid_signature(candidate):
        if phase == "decode" and candidate["tactic"].get("backend") == "primsts":
            return "chain_schedule_choice"
        return "pure_k1"
    if (
        default["tactic"].get("backend", "cutedsl"),
        default.get("resolved", {}).get("parallel"),
    ) != (
        candidate["tactic"].get("backend", "cutedsl"),
        candidate.get("resolved", {}).get("parallel"),
    ):
        return "chain_sampler_choice"
    return "chain_grid_choice"


def sampler_score_magnitude(q, k, scales, weights):
    """Bound sum_h |w_h| sum_d |q_hd k_jd scale_j| for every sampled key.

    This is validation work, outside the timed sampler. Chunked FP64 reductions
    bound every key without materializing a [queries, heads, keys] tensor.
    """
    maximum = torch.zeros(k.shape[-1], dtype=torch.float64, device=k.device)
    for first in range(0, len(k), 4096):
        keys = k[first : first + 4096].double().abs()
        keys *= scales[first : first + len(keys)].double().abs()[:, None]
        maximum = torch.maximum(maximum, keys.amax(0))
    result = torch.empty(len(q), dtype=torch.float64, device=q.device)
    for first in range(0, len(q), 64):
        queries = q[first : first + 64].double().abs()
        products = (queries * maximum).sum(-1)
        result[first : first + len(queries)] = (
            products * weights[first : first + len(queries)].double().abs()
        ).sum(-1)
    return result


def sampler_probe_positions(kind, buffers):
    """Normalize index-encoded output, excluding proposal metadata and scratch.

    The compact reference keeps up to 256 sampled scores in shared memory and
    exports them only in the retained prefix. Other prefill providers export
    the whole score plane. Unwritten and masked positions have no key reader
    and share the -inf sentinel; every finite encoded key must match exactly.
    """
    scores, upper = buffers
    if kind != "prefill_fp8":
        return tuple(value.contiguous().view(torch.int32).clone() for value in buffers)
    scores = scores.clone()
    width = min(scores.shape[1], ThresholdOutLayout.retained_scores)
    scores[:, :width] = upper[:, :width]
    scores.masked_fill_(torch.isnan(scores), -torch.inf)
    return (scores.contiguous().view(torch.int32),)


def check_sampler_admission(admission, reference):
    """Require zero overflow and no new underflow or recovery rows."""
    return (
        not (admission["overflow_rows"] or reference["overflow_rows"])
        and set(admission["underflow_rows"]).issubset(reference["underflow_rows"])
        and set(admission["recovery_rows"]).issubset(reference["recovery_rows"])
    )


def check_sampler_footprint(*, phase, cross_backend, equivalence=None, snapshots=None):
    """Validate chain state across a sampler arm's snapshots or summary.

    Summary checks use the recorded equivalence fields. Enabling a table uses
    four raw snapshots and checks that every exact field is stable.
    Numerical threshold bounds are checked by ``check_sampler_equivalence``.
    """
    exact = ("threshold_bits", "producer_counts", "recovery_rows")
    if snapshots is not None:
        return (
            len(snapshots) == 4
            and all(field in snapshot for snapshot in snapshots for field in exact)
            and all(
                snapshot[field] == snapshots[0][field]
                for snapshot in snapshots[1:]
                for field in exact
            )
        )
    # Decode has one sampler backend; only prefill compares across backends.
    equivalence = equivalence or {}
    required = exact if not cross_backend else ()
    return all(equivalence.get(field) is True for field in required)


def check_sampler_equivalence(
    *,
    reference_backend,
    backend,
    reference_positions,
    positions,
    reference_thresholds,
    thresholds,
    topk,
    reference_scores=None,
    scores=None,
    score_magnitude=None,
    heads=None,
    head_dim=None,
    allow_fp32_threshold_delta=False,
):
    """Check fixed draws and the backend-specific threshold contract.

    Within one backend thresholds must be bit-identical unless the caller
    requests the FP32 bound for an independent scorer implementation. Under
    that bound, sampled scores may differ by 2 gamma_(D+H+6) A, where u=2**-24,
    gamma_n=n*u/(1-n*u), and A is ``sampler_score_magnitude``. This covers
    both FP32 dot/scale/head-reduction orders; ReLU is 1-Lipschitz. Masks must
    agree exactly. Nonfinite padding does not contribute to a numeric bound.

    Both proposals select the lower edge of the adaptive 256-bin histogram
    containing the same ranked sample. The order statistic is Lipschitz in
    the maximum score error, but the bin index is discontinuous. Therefore
    the threshold bound is that score error plus the larger bin width and
    two gamma_8 * max_abs_score for range, reciprocal and edge arithmetic.
    Equal finite ranges have zero bin width. This is a histogram-aware bound,
    not an absolute/relative tolerance on threshold values.

    ``topk`` must be the all-row FP32-rounding-bound set-equivalence result,
    such as topk_equivalence.py, never an index-order comparison.
    """
    if reference_backend not in ("cutedsl", "primsts") or backend not in (
        "cutedsl",
        "primsts",
    ):
        raise ValueError("unknown sampler backend")
    use_fp32_bound = backend != reference_backend or allow_fp32_threshold_delta
    draw_equal = len(positions) == len(reference_positions) and all(
        a.shape == b.shape and torch.equal(a, b)
        for a, b in zip(positions, reference_positions, strict=True)
    )
    rows = reference_thresholds.numel()
    shape_equal = thresholds.shape == reference_thresholds.shape
    bits_equal = shape_equal and torch.equal(
        thresholds.contiguous().view(torch.int32),
        reference_thresholds.contiguous().view(torch.int32),
    )
    final_equal = topk.get("ok") is True and topk.get("rows") == rows
    result = dict(
        rows=rows,
        reference_backend=reference_backend,
        backend=backend,
        rule="fp32_histogram" if use_fp32_bound else "threshold_bits",
        sample_set_equal=draw_equal,
        threshold_bits_equal=bits_equal,
        topk_equivalent=final_equal,
        thresholds_within_bound=bits_equal,
    )
    if use_fp32_bound:
        if any(value is None for value in (scores, reference_scores, score_magnitude)):
            raise ValueError("FP32 comparison needs sampled scores and FP32 bounds")
        if (
            not heads
            or not head_dim
            or not shape_equal
            or scores.shape != reference_scores.shape
        ):
            raise ValueError(
                "sampler equivalence shapes or reduction dimensions differ"
            )
        if scores.ndim != 2 or len(scores) != rows or score_magnitude.shape != (rows,):
            raise ValueError(
                "sampler equivalence needs one score plane and bound per row"
            )
        unit = 2.0**-24
        operations = head_dim + heads + 6
        gamma = operations * unit / (1 - operations * unit)
        edge_gamma = 8 * unit / (1 - 8 * unit)
        score_bound = 2 * gamma * score_magnitude.double()
        if not torch.isfinite(score_bound).all() or (score_bound < 0).any():
            raise ValueError("invalid FP32 score bound")
        score_equal, threshold_equal, max_bound, max_delta = True, True, 0.0, 0.0
        for first in range(0, rows, 32):
            a = reference_scores[first : first + 32].double()
            b = scores[first : first + 32].double()
            finite = torch.isfinite(a)
            masks = torch.equal(finite, torch.isfinite(b))
            masks = masks and not bool(
                torch.isposinf(a).any() | torch.isposinf(b).any()
            )
            limit = score_bound[first : first + len(a)]
            score_equal &= masks and bool(
                ((a - b).abs().masked_fill(~finite, 0) <= limit[:, None]).all()
            )
            widths, magnitudes = [], []
            for values in (a, b):
                high = values.masked_fill(~torch.isfinite(values), -torch.inf).amax(1)
                low = values.masked_fill(~torch.isfinite(values), torch.inf).amin(1)
                valid = torch.isfinite(high) & torch.isfinite(low)
                widths.append(
                    torch.where(
                        valid,
                        (high - low) / (ThresholdOutLayout.histogram_bins - 1),
                        0,
                    )
                )
                magnitudes.append(
                    torch.where(valid, torch.maximum(high.abs(), low.abs()), 0)
                )
            bound = (
                limit
                + torch.maximum(*widths)
                + 2 * edge_gamma * torch.maximum(*magnitudes)
            )
            ta = reference_thresholds[first : first + len(a)].double()
            tb = thresholds[first : first + len(a)].double()
            delta = (ta - tb).abs()
            allowed = (ta == tb) | (torch.isfinite(delta) & (delta <= bound))
            threshold_equal &= bool(allowed.all())
            max_bound = max(max_bound, float(bound.max()))
            max_delta = max(max_delta, float(delta.nan_to_num().max()))
        result.update(
            sampled_scores_within_bound=score_equal,
            thresholds_within_bound=threshold_equal,
            max_threshold_bound=max_bound,
            max_threshold_delta=max_delta,
        )
    result["ok"] = all(
        result[field]
        for field in ("sample_set_equal", "thresholds_within_bound", "topk_equivalent")
    ) and (not use_fp32_bound or result["sampled_scores_within_bound"])
    return result


REFERENCE = "CuTeDSL"


def _phase(args):
    return "decode" if _decode_route(args) else "prefill"


def _overrides(args):
    configs = ConfigSweep(args.config, stage_name="k1")
    if not configs.entries:
        return {}
    labels = _label_arms(
        [
            ConfigSweep(arm.config, stage_name="k1").stage_values()["k1"]
            for arm in configs.combos(args)
        ]
    )
    fields = {f.name for f in dataclasses.fields(SamplerTactic)}
    for values in labels.values():
        unknown = values.keys() - fields
        if unknown:
            raise ValueError(f"unknown K1 tactic field: {min(unknown)}")
    return labels


def validate_sample(args, *, gpu):
    """Check benchmark-only inputs and defer construction to the wrappers."""
    if args.activities == "off":
        raise ValueError("sample mode requires CUPTI activities")
    if args.compression_ratio <= 0:
        raise ValueError("compression-ratio must be positive")
    if args.max_kv_len is not None and args.max_kv_len < args.kv_len:
        raise ValueError("max-kv-len: must cover --kv-len")
    if _phase(args) == "decode" and args.compare_cutedsl:
        raise ValueError(
            "compare-cutedsl requires prefill; decode has no CuTeDSL sampler"
        )
    if _phase(args) == "prefill" and args.batch != 1:
        raise ValueError("prefill sampler requires batch=1")
    if _phase(args) == "prefill" and args.max_kv_len is not None:
        raise ValueError("max-kv-len is for paged decode")
    if args.head_dim != 128:
        raise ValueError("synthetic sample inputs use head-dim 128")
    if gpu:
        if not torch.cuda.is_available() or not attn_score_arch(
            torch.cuda.get_device_capability()
        ):
            raise ValueError("sample mode requires a supported CUDA device")
        _cupti_missing("required")


def list_sample_config(args):
    """List overrides; the provider and unset fields resolve on the device."""
    arms = {DISPATCH: {}, **_overrides(args)}
    if args.compare_cutedsl:
        arms[REFERENCE] = {"backend": "cutedsl"}
    if _uniform_query_weights(args):
        for label, tactic in arms.items():
            tactic.setdefault("uniform_query_weight", label != REFERENCE)
    ConfigTables(
        None,
        {label: {"k1": tactic} for label, tactic in arms.items()},
    ).print()
    print(_scope(_phase(args)))


def _scope(phase):
    if phase == "decode":
        return "Paged METADATA, BALANCE and K1 through threshold proposal (CUPTI)"
    return "K1 scoring and threshold proposal (CUPTI)"


def _draw_count(width, top_k, capacity):
    target = max(512, min(8192, (width * 32 + top_k - 1) // top_k))
    return min(capacity, 1 << (target - 1).bit_length())


def _stratified_keys(position, request, width, count):
    """Host reference for the paged sampler's unsigned request-seeded hash."""
    mask = (1 << 32) - 1
    value = (position + request * 0x9E3779B9 + 0x243F6A88) & mask
    value = ((value ^ (value >> 16)) * 0x85EBCA6B) & mask
    value = ((value ^ (value >> 13)) * 0xC2B2AE35) & mask
    value ^= value >> 16
    lo = position * width // count
    hi = (position + 1) * width // count
    return (lo + ((value * (hi - lo).clamp_min(1)) >> 32)).clamp_max(width - 1)


def _shared_draws(widths, request, top_k, capacity, device):
    """Return the exact ordered draw slots of a request-aligned max_ctas sampler."""
    keys = torch.full((len(widths), capacity), -1, dtype=torch.int64, device=device)
    widest = max(widths)
    count = _draw_count(widest, top_k, capacity)
    slots = torch.arange(capacity, device=device)
    if widest > count:
        lattice = _stratified_keys(slots[:count], request, widest, count)
        common = max(1, widest - len(widths) + 1)
        repair = _stratified_keys(slots[:count], request, common, count)
        lattice = torch.where(lattice < common, lattice, repair)
    for row, width in enumerate(widths):
        if width == 0:
            continue
        draws = _draw_count(width, top_k, capacity)
        if widest > count:
            selected = lattice[:: count // draws]
        else:
            selected = _stratified_keys(slots[:draws], request, width, draws)
        keys[row, :draws] = selected.masked_fill(selected >= width, -1)
    return keys


def _prefill_draws(widths, config, capacity, device):
    """Independent base-policy draws for contracts without a native reference.

    The unsigned hash and strata follow policy_q4_128. Each query tile shares
    its draw set, then each row masks keys outside its own causal bound.
    """
    if any(
        config[field]
        for field in (
            "sample_dsv4",
            "sample_shape_keys",
            "sample_common_domain",
            "sample_fixed",
            "sample_count_override",
            "sample_rank_sigma",
        )
    ):
        raise ValueError("independent prefill oracle requires the base sample policy")
    keys = torch.full((len(widths), capacity), -1, dtype=torch.int64, device=device)
    counts = []
    tile = config["tile_q"]
    top_k = config["sample_top_k"]
    for first in range(0, len(widths), tile):
        upper = widths[min(first + tile, len(widths)) - 1]
        target = max(256, min(2048, (upper * 4 + top_k - 1) // top_k))
        if top_k == 2048 and upper <= 8 * top_k:
            target = 128
        count = 2 * (1 << (target - 1).bit_length())
        if count > capacity:
            raise ValueError("independent prefill oracle exceeds the sample plane")
        seed = 0 if top_k == 2048 and upper <= 8 * top_k else first // tile
        slots = torch.arange(count, device=device)
        chosen = _stratified_keys(slots, seed, max(1, upper), count)
        for row in range(first, min(first + tile, len(widths))):
            keys[row, :count] = chosen.masked_fill(chosen >= widths[row], -1)
            counts.append(count)
    return keys, counts


def _histogram_edge(scores, width, count, top_k, score_error, *, sigma=6):
    """Return the adaptive 256-bin edge and its FP32 error bound."""
    if not width:
        return scores.new_full((), -torch.inf), score_error, False
    active = scores[:count]
    low = active.masked_fill(~torch.isfinite(active), torch.inf).amin()
    high = active.amax()
    if high <= low:
        return high, score_error, False
    last_bin = 255
    span = high - low
    scale = last_bin / span
    mu = count * top_k / width
    rank = min(count, int(mu + sigma * mu**0.5) + 1)
    ranked = active.kthvalue(count - rank + 1).values
    distance = high - ranked
    bucket = (distance * scale).clamp(0, last_bin).trunc()
    edge = torch.maximum(low, high - (bucket + 1) / scale)

    # Each bin edge interpolates the two extrema, so score rounding moves it
    # by one score error. The ranked sample can move by another score error.
    unit = 2.0**-24
    edge_error = 2 * (8 * unit / (1 - 8 * unit)) * torch.maximum(high.abs(), low.abs())
    radius = 2 * score_error + edge_error
    first = ((distance - radius) * scale).clamp(0, last_bin).trunc()
    last = ((distance + radius) * scale).clamp(0, last_bin).trunc()
    ambiguous = bool(first != last)
    return (
        edge,
        score_error + edge_error + (span / last_bin if ambiguous else 0),
        ambiguous,
    )


def _shared_draw_capacity(arm):
    inspection = arm[2]
    # One sweep can contain both draw policies at the same shape. Inspect only
    # the chosen policy; keys, scores and bounds come from the independent input.
    config = inspection.resolved
    if (
        inspection.phase == "decode"
        and config.get("implementation") == "max_ctas"
        and config.get("tile_q") is not None
    ):
        return inspection.arguments[6].shape[1]
    return None


class _Workload:
    """Shared inputs and independent row bounds for every sampler arm."""

    def __init__(self, args):
        self.args, self.phase = args, _phase(args)
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.decode = None
        if self.phase == "decode":
            self.decode = data = build_decode_inputs(
                batch=args.batch,
                heads=args.num_heads,
                next_n=args.query_rows,
                original_tokens=args.kv_len * args.compression_ratio,
                max_context_length=_max_kv_len(args) * args.compression_ratio,
                compression_ratio=args.compression_ratio,
                page_size=args.page_size,
                top_k=args.top_k,
                seed=args.seed,
                request_lengths=args.request_lengths,
            )
            if args.math_mode == "native_fp16":
                data.weights = data.weights.half()
            self.requests = tuple(
                zip(
                    data.q,
                    data.weights,
                    data.keys,
                    data.scales,
                    data.row_lengths(),
                    strict=True,
                )
            )
        else:
            self.q, (self.k,), (self.scale,), self.weights = build_prefill_tensors(
                1,
                args.query_rows,
                args.num_heads,
                128,
                args.kv_len,
                args.seed,
                distribution="normalized",
                positive_weights=True,
            )
            if args.math_mode == "native_fp16":
                self.weights = self.weights.half()
            self.qo = self._prefix(args.query_rows)
            self.kv = self._prefix(args.kv_len * args.compression_ratio)
            end = (
                args.kv_len * args.compression_ratio
                - args.query_rows
                + torch.arange(
                    1, args.query_rows + 1, device=self.device, dtype=torch.int32
                )
            ) // args.compression_ratio
            self.requests = (
                (self.q, self.weights, self.k, self.scale, end.clamp_min(0)),
            )
        if _constant_head_weights(args):
            weights = self.decode.weights if self.decode is not None else self.weights
            weights.fill_(_uniform_weight_value(args))
        self.rows = sum(q.shape[0] for q, *_ in self.requests)
        self.ends = torch.cat([request[-1] for request in self.requests])
        self.starts = torch.zeros_like(self.ends)

    def _prefix(self, end):
        return torch.tensor([0, end], dtype=torch.int32, device=self.device)

    def arm(
        self,
        tactic=None,
        *,
        required_backend=None,
        native_prefill=False,
        autotune=None,
        candidate_plan=None,
    ):
        """Build one owner per arm so provider scopes never share a workspace."""
        if native_prefill and required_backend != "cutedsl":
            raise ValueError("native prefill comparison requires CuTeDSL")
        args = self.args
        k2 = (
            AttnScoreTactic(
                _global_pooled=args.global_pooled,
                _balanced_kv=args.balanced,
                _l2_raster=args.l2_raster,
            )
            if self.decode is not None and not autotune and candidate_plan is None
            else None
        )
        reference = required_backend == "cutedsl"
        with use_tactic(k2, sampler=tactic, reference_sampler=reference):
            owner, launch = _public_owner(
                self,
                reference=reference,
                native_prefill=native_prefill,
                align_rows=False,
            )
            if self.decode is not None and candidate_plan is not None:
                # Sampler offers share the canonical K2 register and schedule budget.
                owner._candidate_plans[(args.batch, args.query_rows, None, tactic)] = (
                    candidate_plan
                )

        def call():
            with use_tactic(k2, sampler=tactic, reference_sampler=reference):
                return launch()

        begin = time.perf_counter()
        with public_chain_autotune(autotune) as profiling:
            call()
            torch.cuda.synchronize()
        if autotune is not None:
            self.dispatch_autotune = _details(owner, self.decode is not None) | {
                "autotune": autotune,
                "autotune_profiling": profiling,
                "prepare_seconds": time.perf_counter() - begin,
            }
        state = (
            owner._last_workspace
            if self.decode is not None
            else owner._capacity_plan._engine
        )
        if getattr(state, "_sampler_kind", None) is None:
            raise ValueError(
                "public dispatch has no K1 sampler; --no-autotune forces the sampled route"
            )
        inspection = SamplerInspection(
            owner,
            phase=self.phase,
            heads=args.num_heads,
            page_size=args.page_size if self.decode is not None else 0,
        )
        actual = inspection.engine.sampler_tactic
        if (tactic is not None and actual != tactic) or (
            required_backend is not None
            and inspection.tactic["backend"] != required_backend
        ):
            raise ValueError(
                "the workload does not resolve to the requested sampler tactic"
            )
        return owner, call, inspection

    def reference(self, shared_capacity, *, prefill_config=None):
        expected, magnitude = [], []
        shared_positions, shared_scores, shared_thresholds = [], [], []
        shared_limits, ambiguous_rows = [], 0
        old = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            for request, (q, weights, keys, scale, ends) in enumerate(self.requests):
                ref = torch.full(
                    (len(q), self.args.top_k), -1, dtype=torch.int32, device=self.device
                )
                k = keys.float()
                columns = torch.arange(len(k), device=self.device)
                width = min(len(k), self.args.top_k)
                positions = torch.arange(width, device=self.device)
                if shared_capacity is not None or prefill_config is not None:
                    widths = ends.tolist()
                    if prefill_config is None:
                        draws = _shared_draws(
                            widths,
                            request,
                            self.args.top_k,
                            shared_capacity,
                            self.device,
                        )
                        draw_counts = [
                            _draw_count(w, self.args.top_k, shared_capacity)
                            for w in widths
                        ]
                    else:
                        draws, draw_counts = _prefill_draws(
                            widths,
                            prefill_config,
                            prefill_config["sample_capacity"] + 32,
                            self.device,
                        )
                    sampled = torch.empty_like(draws, dtype=torch.float32)
                for first in range(0, len(q), 8):
                    rows = slice(first, first + 8)
                    score = (q[rows].float() @ k.T).relu_()
                    score = (score * weights[rows, :, None]).sum(1) * scale
                    score.masked_fill_(columns >= ends[rows, None], -torch.inf)
                    if shared_capacity is not None or prefill_config is not None:
                        row_keys = draws[rows]
                        sampled[rows] = score.gather(
                            1, row_keys.clamp_min(0)
                        ).masked_fill(row_keys < 0, -torch.inf)
                    indices = score.topk(width).indices.int()
                    ref[rows, :width] = indices.masked_fill(
                        positions >= ends[rows, None], -1
                    )
                row_magnitude = sampler_score_magnitude(q, keys, scale, weights)
                if shared_capacity is not None or prefill_config is not None:
                    shared_positions.append(
                        (draws + 1).float().masked_fill(draws < 0, -torch.inf)
                    )
                    shared_scores.append(sampled)
                    operations = self.args.head_dim + self.args.num_heads + 6
                    unit = 2.0**-24
                    score_error = (
                        2
                        * (operations * unit / (1 - operations * unit))
                        * row_magnitude
                    )
                    edges, limits, ambiguous = zip(
                        *(
                            _histogram_edge(
                                scores,
                                length,
                                count,
                                self.args.top_k,
                                error,
                                sigma=max(4.5, prefill_config["sample_sigma"])
                                if prefill_config is not None
                                else 6,
                            )
                            for length, scores, error, count in zip(
                                widths, sampled, score_error, draw_counts, strict=True
                            )
                        ),
                        strict=True,
                    )
                    shared_thresholds.append(torch.stack(edges))
                    shared_limits.append(torch.stack(limits))
                    ambiguous_rows += sum(ambiguous)
                expected.append(ref)
                magnitude.append(row_magnitude)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = old
        shared_reference = None
        if shared_capacity is not None or prefill_config is not None:
            shared_reference = (
                (torch.cat(shared_positions).view(torch.int32),),
                torch.cat(shared_scores),
                torch.cat(shared_thresholds),
                torch.cat(shared_limits),
                ambiguous_rows,
            )
        return expected, torch.cat(magnitude), shared_reference

    def prove(self, arm, expected):
        owner, call, inspection = arm
        out = call()
        torch.cuda.synchronize()
        if self.decode is None and bool(owner.error.any()):
            raise RuntimeError(
                f"sampler chain returned invalid input status: {owner.error.tolist()}"
            )
        starts, ends = inspection.row_bounds
        if not torch.equal(self.starts, starts[: self.rows]) or not torch.equal(
            self.ends, ends[: self.rows]
        ):
            raise RuntimeError("sampler row bounds differ from the workload")
        checks = []
        offset = 0
        for ref, (q, weights, k, scale, bounds) in zip(
            expected, self.requests, strict=True
        ):
            rows = slice(offset, offset + len(q))
            checks.append(
                check_topk_equivalence(
                    out[rows],
                    ref,
                    q,
                    k,
                    scale,
                    weights,
                    self.starts[rows],
                    bounds,
                )
            )
            offset += len(q)
        topk = dict(
            ok=all(check["ok"] for check in checks), rows=self.rows, requests=checks
        )
        admission = inspection.admission(self.rows)
        args, buffers = inspection.probe()
        inspection.kernel(*args)
        torch.cuda.synchronize()
        positions = sampler_probe_positions(inspection.kind, buffers)
        scores = inspection.score_evidence(self.rows)
        thresholds = inspection.threshold_bits(self.rows).view(torch.float32)
        return topk, admission, (positions, scores, thresholds)


def _proof(workload, arm, expected, magnitude, reference, reference_admission):
    shared = _shared_draw_capacity(arm) is not None
    independent = shared or getattr(workload, "prefill_sample_oracle", False)
    topk, admission, (positions, scores, thresholds) = workload.prove(arm, expected)
    if reference is None:
        # Decode has no reference sampler outside request-aligned draws; the FP32
        # TopK oracle judges the arm.
        result = dict(ok=topk["ok"])
    else:
        if independent:
            # Compare key positions from the score plane. The upper buffer also
            # contains proposal statistics, which are not sample indices.
            probe = positions[0][: workload.rows].view(torch.float32).clone()
            probe.masked_fill_(torch.isnan(probe), -torch.inf)
            positions = (probe.view(torch.int32),)
            *reference, threshold_limit, ambiguous = reference
        ref_positions, ref_scores, ref_thresholds = reference
        result = check_sampler_equivalence(
            reference_backend="primsts" if independent else "cutedsl",
            allow_fp32_threshold_delta=independent,
            backend=arm[2].tactic["backend"],
            reference_positions=ref_positions,
            positions=positions,
            reference_thresholds=ref_thresholds,
            thresholds=thresholds,
            topk=topk,
            reference_scores=ref_scores,
            scores=scores,
            score_magnitude=magnitude,
            heads=workload.args.num_heads,
            head_dim=workload.args.head_dim,
        )
        if independent:
            deltas = (thresholds.double() - ref_thresholds.double()).abs()
            within = bool(
                ((thresholds == ref_thresholds) | (deltas <= threshold_limit)).all()
            )
            result.update(
                thresholds_within_bound=within,
                histogram_edge_ambiguous_rows=ambiguous,
                max_threshold_bound=float(threshold_limit.max()),
            )
            result["ok"] &= within
    draws = (
        "prefill_stratified"
        if getattr(workload, "prefill_sample_oracle", False)
        else "request_aligned"
        if shared
        else "cutedsl"
        if reference
        else "none"
    )
    result.update(admission=admission, topk=topk, draw_reference=draws)
    if reference_admission is None:
        # Without a reference sampler's admission, K4 repairs underflow and
        # recovery rows, so only candidate overflow fails the arm.
        result["ok"] &= not admission["overflow_rows"]
    else:
        result["ok"] &= check_sampler_admission(admission, reference_admission)
    return result


def _windows(replay, args, *, calls, activities, label):
    """Report a replay's first sampler launch through its last completion."""
    activity = graph_activities(
        replay,
        args.activity_replays,
        mode="required",
        required=(),
        settle_seconds=args.warmup,
    )
    activities[label] = activity
    times = []
    for index, window in enumerate(activity["replays"]):
        nodes = window["nodes"]
        if len(nodes) != calls or any(node["stage"] == "K2" for node in nodes):
            raise RuntimeError(
                f"K1 CUPTI window {index}: expected {calls} sampler nodes, got {len(nodes)}"
            )
        times.append(window["end_to_end_us"] / args.replay_batch)
    if args.replay_batch > 1:
        _per_call_activities(activity["summary"], args.replay_batch)
        activity["replays_per_capture"] = args.replay_batch
    return times


def _node_count(graph):
    from cuda.bindings import runtime

    status, _, count = runtime.cudaGraphGetNodes(graph.raw_cuda_graph(), 0)
    if int(status) != 0 or count <= 0:
        raise RuntimeError(f"cannot inspect captured K1 graph: {status}")
    return count


def run_sample(args):
    """Time dispatch and overrides on shared inputs with one block per arm.

    Dispatch uses the autotuned public plan. With --no-autotune, paged sample
    mode forces the sampled route, including shapes served by dense selection.
    Timing covers production PDL from METADATA and candidate scheduling through
    threshold publication. Prefill uses the standalone K1.
    """
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as file:
            file.write('{"status": "starting"}\n')
    workload = _Workload(args)
    scope = _scope(workload.phase)
    dispatch = workload.arm(autotune=args.autotune)
    args.dispatch_autotune = workload.dispatch_autotune
    args.base_tactic = args.dispatch_autotune["tactic"]
    dispatched = dispatch[2].engine.sampler_tactic
    arms = {DISPATCH: dispatch}
    overrides = _overrides(args)
    cell_table = getattr(args, "explore_shape_cells", None)
    skipped = []
    live_plans = {}
    if cell_table:
        arch = attn_score_arch(torch.cuda.get_device_capability(workload.device))
        preview = cell_benchmark_preview(
            args,
            cell_table,
            offers={label: {"k1": values} for label, values in overrides.items()},
            arch_name=arch.name,
            live_plans=live_plans,
        )
        offers = {
            offer["arm"]: SamplerTactic(**offer["k1_tactic"])
            for offer in preview["candidates"]
            if "arm" in offer
            and "k1" in offer.get("overrides", {})
            and offer.get("k1_tactic") is not None
        }
    else:
        offers = {
            label: dataclasses.replace(dispatched, **values)
            for label, values in overrides.items()
        }
    for label, tactic in offers.items():
        try:
            tactic.validate_backend(workload.phase)
            arms[label] = workload.arm(tactic, candidate_plan=live_plans.get(label))
        except TacticRejected as error:
            skipped.append(dict(arm=label, tactic=asdict(tactic), reason=str(error)))
    compared = None
    exclusions = {}
    if args.compare_cutedsl:
        try:
            compared = workload.arm(required_backend="cutedsl", native_prefill=True)
        except ValueError as error:
            if not str(error).startswith("backend='cutedsl' does not support "):
                raise
            exclusions[REFERENCE] = str(error)
        else:
            arms[REFERENCE] = compared
    shared_capacities = {
        capacity
        for arm in arms.values()
        if (capacity := _shared_draw_capacity(arm)) is not None
    }
    if len(shared_capacities) > 1:
        raise ValueError("request-aligned sample arms need the same score capacity")
    reference = reference_admission = oracle_arm = None
    prefill_config = None
    if workload.decode is None:
        from flashinfer.experimental.attn_scores._selective_math_policy import (
            resolve_prefill_backend,
        )

        try:
            resolve_prefill_backend(
                "cutedsl",
                num_heads=args.num_heads,
                head_dim=args.head_dim,
                qkv_dtype="fp8",
                weights_dtype=torch.float32,
                logits_dtype=torch.float32,
                math_mode=args.math_mode,
            )
            oracle_arm = compared or workload.arm(required_backend="cutedsl")
        except ValueError as error:
            if not str(error).startswith("backend='cutedsl' does not support "):
                raise
            # A private native sampler can compile outside its public contract,
            # but its epilogue covers only the narrowest head group, so it is not a
            # reference for wider head groups.
            prefill_config = dispatch[2].resolved
            workload.prefill_sample_oracle = True
            fields = tuple(
                f
                for f in prefill_config
                if f.startswith("sample_") and f != "sample_occupancy_multiplier"
            ) + ("tile_q",)
            if any(
                any(arm[2].resolved[f] != prefill_config[f] for f in fields)
                for arm in arms.values()
            ):
                raise ValueError(
                    "prefill sampler offers must preserve the draw policy"
                ) from error
    expected, magnitude, shared_reference = workload.reference(
        next(iter(shared_capacities), None), prefill_config=prefill_config
    )
    if oracle_arm is not None:
        ref_topk, reference_admission, reference = workload.prove(oracle_arm, expected)
        if not ref_topk["ok"]:
            raise RuntimeError(f"CuTeDSL reference failed the TopK oracle: {ref_topk}")
    elif prefill_config is not None:
        reference = shared_reference
        reference_admission = dispatch[2].admission(workload.rows)

    def check():
        return {
            label: _proof(
                workload,
                arm,
                expected,
                magnitude,
                shared_reference
                if _shared_draw_capacity(arm) is not None
                else reference,
                reference_admission,
            )
            for label, arm in arms.items()
        }

    before = check()
    failed = [label for label, proof in before.items() if not proof["ok"]]
    if failed:
        if args.output is not None:
            _save_result(
                args.output,
                dict(
                    status="failed",
                    source=source_identity(script=BENCH_CLI),
                    scorer=f"{workload.phase}-sample",
                    timing_orders={},
                    arms={},
                    correctness={"before": before},
                ),
            )
        raise RuntimeError(f"K1 pre-timing oracle failed for {', '.join(failed)}")
    graphs, activities, timers, reports = {}, {}, {}, {}
    for label, (_, _, inspection) in arms.items():
        stages = inspection.timing_stages()

        def launch():
            for _, run in stages:
                run()

        single = _node_count(_capture_replays(launch, 1))
        graph = _capture_replays(launch, args.replay_batch)
        count = _node_count(graph)
        if count != single * args.replay_batch:
            raise RuntimeError(
                f"K1 grouped graph has {count} nodes for {single} per call"
            )
        threshold_bits = inspection.threshold_bits(workload.rows)
        inspection.thresholds[: workload.rows].fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        before[label]["timed_threshold_bits_equal"] = torch.equal(
            inspection.threshold_bits(workload.rows), threshold_bits
        )
        before[label]["ok"] &= before[label]["timed_threshold_bits_equal"]
        graphs[label] = graph
        timers[label] = functools.partial(
            _windows, args=args, calls=count, activities=activities, label=label
        )
        reports[label] = {
            "tactic": inspection.tactic,
            "resolved_config": {"k1": inspection.resolved},
            "bound_chain": _details(arms[label][0], workload.decode is not None),
            "timing_stages": [name for name, _ in stages],
            "timing_scope": scope,
        }
    comparison, timing_orders, aa = _stage_timing_orders(
        args,
        {label: graph.replay for label, graph in graphs.items()},
        kernel_samples=timers,
        captured_graphs=graphs,
        baseline_label=DISPATCH,
    )
    for order in timing_orders.values():
        for block in order["blocks"].values():
            block["timing_scope"] = scope
    after = check()
    ok = all(item["ok"] for items in (before, after) for item in items.values())
    result = dict(
        status="pass" if ok else "failed",
        source=source_identity(script=BENCH_CLI),
        scorer=f"{workload.phase}-sample",
        dispatch_autotune=args.dispatch_autotune,
        aa=aa,
        aa_floor_pct=max(
            (
                100 * abs(pair[0]["median_us"] / pair[1]["median_us"] - 1)
                for pair in aa.values()
            ),
            default=None,
        ),
        dispatch_config=next(iter(reports.values()))["resolved_config"],
        skipped=skipped,
        notes=list(exclusions.values()),
        comparator_exclusions=exclusions,
        time_graph="sample",
        timing_scope=scope,
        arms=reports,
        comparison=comparison,
        correctness={
            "before": {label: [proof] for label, proof in before.items()},
            "after": after,
            "between": None,
        },
        activities=activities,
        timing_orders=timing_orders,
    )
    if cell_table:
        record_cell_measurements(result, preview)
    if args.output is not None:
        _save_result(args.output, result)
    print_summary(result, verbose=args.verbose)
    if not ok:
        failed = sorted(
            {
                label
                for items in (before, after)
                for label, proof in items.items()
                if not proof["ok"]
            }
        )
        raise RuntimeError(f"K1 sampler correctness failed for {', '.join(failed)}")
    return result


def validate_public_chain(args, *, gpu):
    if args.config or args.compare_cutedsl:
        raise ValueError("chain mode uses the production plan and natural thresholds")
    if args.correctness_only and args.autotune:
        raise ValueError(
            "correctness-only checks the cold default with the oracle and no timing"
        )
    if args.head_dim != 128 or args.compression_ratio <= 0:
        raise ValueError("chain mode requires D128 and a positive compression ratio")
    if args.kv_len > _max_kv_len(args):
        raise ValueError("max-kv-len: must cover --kv-len")
    if not _decode_route(args):
        if args.batch != 1 or args.max_kv_len is not None:
            raise ValueError("synthetic prefill requires one request at its KV length")
        if args.query_rows > args.kv_len * args.compression_ratio:
            raise ValueError(
                "prefill KV length in original tokens must cover the query rows"
            )
    if gpu and not torch.cuda.is_available():
        raise ValueError("chain mode requires CUDA")


def _public_owner(workload, *, reference=False, native_prefill=False, align_rows=True):
    args = workload.args
    uniform = _uniform_query_weights(args) and not reference
    common = dict(
        num_heads=args.num_heads,
        top_k=args.top_k,
        device=workload.device,
        max_context_length=_max_kv_len(args) * args.compression_ratio,
        max_batch_size=args.batch,
        max_chunk_size=workload.rows,
        compression_ratio=args.compression_ratio,
        math_mode=args.math_mode,
    )
    if args.math_mode == "native_fp16":
        common.update(
            acc_dtype=torch.float16,
            weights_dtype=torch.float16,
            logits_dtype=torch.float16,
        )
    uniform_weight = _uniform_weight_value(args) if uniform else None
    if uniform:
        common["uniform_query_weight"] = True
    if (data := workload.decode) is not None:
        owner = FP8PagedMQATopKWrapper(page_size=args.page_size, **common)
        owner.plan(data.lengths, data.table, next_n=args.query_rows)
        return owner, functools.partial(
            owner.run, data.q, uniform_weight if uniform else data.weights, data.pool
        )
    from flashinfer.experimental.attn_scores.selective_prefill import (
        prefill_row_alignment,
    )

    if align_rows:
        align = prefill_row_alignment(args.num_heads)
        common["max_chunk_size"] = (workload.rows + align - 1) // align * align
    owner = FP8MQATopKWrapper(
        backend="cutedsl" if native_prefill else "primsts", **common
    )
    owner.plan(workload.qo, workload.kv, num_query_rows=workload.rows)
    return owner, functools.partial(
        owner.run,
        workload.q,
        uniform_weight if uniform else workload.weights,
        workload.k,
        k_scale=workload.scale,
    )


def prepare_public_chain(workload, *, enabled, cache=None):
    """Bind and resolve one public arm before any timing or capture."""
    owner, call = _public_owner(workload)
    begin = time.perf_counter()
    with public_chain_autotune(enabled, cache) as profiling:
        output = call()
        torch.cuda.synchronize()
    identity = _details(owner, workload.decode is not None) | {
        "dispatch_source": "table",
        "autotune": enabled,
        "autotune_profiling": profiling,
        "prepare_seconds": time.perf_counter() - begin,
    }
    return owner, call, output, identity


def explore_rescaled_prefill(args):
    """Match --config against packed offers and check the public wrapper's launch.

    Rescaling belongs to the input ABI, not the FP32 shortlist. Filter the
    resolved FP16 offers instead of writing that ABI into a tuning record.
    """
    from flashinfer.experimental.attn_scores._selective_math_policy import (
        base_relu_math_mode,
    )
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_plans import (
        prefill_offers,
        table_prefill_choices,
    )

    if _decode_route(args) or args.batch != 1 or args.kernel != "candidate":
        raise ValueError("k2.rescale_q requires single-request prefill exploration")
    arch = attn_score_arch(torch.cuda.get_device_capability())
    args.compression_ratio = _decode_compression_ratio(args)
    args.math_mode = base_relu_math_mode("native_fp16")
    table = parse_shortlists(json.loads(args.explore_shape_cells.read_bytes()))
    with use_probe_table(table):
        binding = _prefill_binding(
            args, arch, args.query_rows, args.kv_len, args.capacity
        )
        records = prefill_offers(binding)
        choices = table_prefill_choices(**vars(binding), pdl=True)
    offers = prefill_binding.prefill_choices(
        choices,
        False,
        lambda sampler: sampler,
        resident=True,
        packed=True,
    )
    key = serving_key(
        arch.name,
        args.num_heads,
        args.head_dim,
        args.kv_len,
        rows=args.query_rows,
        sms=arch.num_sms,
        top_k=args.top_k,
        math_mode=args.math_mode,
        uniform_query_weight=binding.uniform_query_weight,
    )
    args.math_mode = "native_fp16"
    workload = _Workload(args)
    candidates, arms = [], {}
    for label, arm in arm_args(args).items():
        requested = _stage_values(arm.config)["k2"]
        if requested.get("rescale_q") is not True:
            raise ValueError("k2.rescale_q=true selects the full-range FP16 contract")
        matching = {
            index: cfg
            for _, (index, cfg) in offers.items()
            if all(getattr(cfg, k, None) == v for k, v in requested.items())
        }
        if not matching:
            raise ValueError(f"no rescaled prefill offer matches {requested}")
        with use_probe_table({key: tuple(records[i] for i in matching)}):
            owner, _, _, report = prepare_public_chain(workload, enabled=True)
        engine = owner._capacity_plan._engine
        if int(owner.error) or int(owner.repair_error):
            raise RuntimeError("public FP16 launch reported invalid inputs")
        cfg = ConfigResolver._checked_config(engine._candidate_config, requested)
        plan = engine._candidate_plan
        if "epi_wg_kv" in requested:
            ConfigResolver._checked_config(plan, {"epi_wg_kv": requested["epi_wg_kv"]})
        ConfigResolver._checked_config(
            plan.tactic,
            {
                k: v
                for k, v in requested.items()
                if k in cfg.TACTIC_FIELDS and k != "epi_wg_kv"
            },
        )
        expected = tuple(matching.values())[engine.tactic]
        if cfg != expected:
            raise RuntimeError("public FP16 launch differs from the draft bind")
        report["variant"] = cfg.variant_name
        arms[label] = report
        candidates.append(
            dict(
                arm=label,
                overrides={"k2": requested},
                kernel_names=resolved_kernel_names(k2=expected),
            )
        )
    result = dict(status="pass", arms=arms, time_graph="public prefill autotune")
    record_cell_measurements(
        result, dict(key=asdict(key), candidates=candidates, rejected=[])
    )
    _save_result(args.output, result)


def _details(owner, paged):
    if paged:
        state = owner._last_workspace
        plan = state.candidate_plan
        index = getattr(state, "tactic", 0)
        return dict(
            tactic=index,
            metadata=state.metadata_mode,
            kernel_names=resolved_kernel_names(
                k1=getattr(state, "_sampler_variant", None),
                k2=plan.kernel.cfg,
                launches=state._stages,
            ),
            resolved_config=dict(
                k1=state.sampler_config,
                k2=asdict(plan.kernel.cfg)
                | {"kv_per_work_item": plan.kv_per_work_item},
            ),
        )
    engine = owner._capacity_plan._engine
    plan = getattr(engine, "_candidate_plan", None)
    index = (
        engine._candidate_choices.index(plan)
        if plan in engine._candidate_choices
        else 0
    )
    config = engine._candidate_config
    return dict(
        tactic=getattr(engine, "tactic", index),
        kernel_names=resolved_kernel_names(
            k1=getattr(engine, "_sampler_variant", None),
            k2=config,
            launches=engine.stages,
        ),
        resolved_config=dict(
            k1=engine.sampler_config,
            k2=asdict(config)
            | {"kv_per_work_item": getattr(plan, "kv_per_work_item", None)},
        ),
    )


def _prove(workload, graph, output, expected, *, poison=None):
    if poison is not None:
        if workload.decode is not None:
            # The recovery queues keep their prepared endpoints and retire in K4.
            scratch = poison._last_workspace._reset[3:5]
        else:
            engine = poison._capacity_plan._engine
            scratch = engine.candidates, engine.counts
        for tensor in scratch:
            if tensor is not None:
                tensor.fill_(0x51515151)
    output.fill_(-17)
    graph.replay()
    torch.cuda.synchronize()
    first, checks = 0, []
    for target, (q, weights, keys, scale, ends) in zip(
        expected, workload.requests, strict=True
    ):
        rows = slice(first, first + len(q))
        checks.append(
            check_topk_equivalence(
                output[rows],
                target,
                q,
                keys,
                scale,
                weights,
                workload.starts[rows],
                ends,
            )
        )
        first += len(q)
    return dict(ok=all(item["ok"] for item in checks), rows=first, requests=checks)


def _chain_stage(name):
    for tokens, stage in (
        (
            ("SampleProposal", "WideReferenceProposal", "indexer_samp_hist"),
            "K1_PROPOSAL",
        ),
        (("Recovery", "recovery", "queue_gemm"), "K4"),
        (("PooledSelector", "SegmentedSelector", "Crossing"), "K3"),
    ):
        if any(token in name for token in tokens):
            return stage
    return _activity_stage(name)


def _table_digest():
    return hashlib.sha256(
        Path(__file__)
        .resolve()
        .parents[1]
        .joinpath("prims_ts_attn_score_configs.json")
        .read_bytes()
    ).hexdigest()


def _reserve_output(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as output:
        output.write('{"status": "starting"}\n')


def run_public_chain(args, *, table_sha256=None):
    """Tune before capture, then time the deterministic public chain."""
    if args.output:
        _reserve_output(args.output)
    workload = _Workload(args)
    choices = {"Tuned" if args.autotune else "Top": args.autotune}
    if args.compare_top and args.autotune:
        choices = {"Top": False, "Tuned": True}
    expected = workload.reference(None)[0]
    arms, graphs, calls, owners, outputs = {}, {}, {}, {}, {}
    for label, enabled in choices.items():
        owners[label], calls[label], outputs[label], arms[label] = prepare_public_chain(
            workload, enabled=enabled
        )
        graphs[label] = _capture_replays(
            calls[label], 1 if args.correctness_only else args.replay_batch
        )

    def prove(*, poison=False):
        return {
            label: _prove(
                workload,
                graph,
                outputs[label],
                expected,
                poison=owners[label] if poison else None,
            )
            for label, graph in graphs.items()
        }

    before = prove()
    comparison = None
    if args.correctness_only:
        activities = {}
    else:
        comparison = time_stage_arms(
            args,
            {label: graph.replay for label, graph in graphs.items()},
            captured_graphs=graphs,
            baseline_label="Top" if "Top" in choices else next(iter(choices)),
        )
    if not args.correctness_only:
        activities = {
            label: graph_activities(
                graph.replay,
                args.activity_replays,
                args.activities,
                captured_replay_batch=args.replay_batch,
                activity_stage=_chain_stage,
            )
            for label, graph in graphs.items()
        }
        for label, arm in arms.items():
            arm["kernel_names"].update(
                resolved_kernel_names(activities=activities[label])
            )
    after = prove(poison=args.correctness_only)
    ok = all(item["ok"] for checks in (before, after) for item in checks.values())
    result = dict(
        source=source_identity(script=BENCH_CLI),
        status="pass" if ok else "failed",
        scorer=f"{workload.phase}-public-chain",
        table_sha256=table_sha256 or _table_digest(),
        workload=dict(
            arch="sm_%d%da" % torch.cuda.get_device_capability(workload.device),
            num_sms=torch.cuda.get_device_properties(
                workload.device
            ).multi_processor_count,
            phase=workload.phase,
            batch=args.batch,
            heads=args.num_heads,
            query_rows=args.query_rows,
            keys=args.kv_len,
            capacity=_max_kv_len(args),
            top_k=args.top_k,
            compression_ratio=args.compression_ratio,
            page_size=args.page_size if workload.decode is not None else None,
            math_mode=args.math_mode,
            head_weights=getattr(args, "head_weights", "random"),
            uniform_query_weight=_uniform_query_weights(args),
            uniform_query_weight_value=_uniform_weight_value(args)
            if _constant_head_weights(args)
            else None,
        ),
        time_graph=None if args.correctness_only else "full",
        timing_scope=None
        if args.correctness_only
        else "public K1-K4 CUDA graph elapsed",
        comparison=comparison,
        dispatch_config=next(iter(arms.values()))["resolved_config"],
        arms=arms,
        activities=activities,
        correctness=dict(
            before={key: [value] for key, value in before.items()} if before else None,
            after=after,
            poisoned_candidate_replay=args.correctness_only,
        ),
    )
    if args.output is not None:
        _save_result(args.output, result)
    for label, arm in arms.items():
        if (profiling := arm["autotune_profiling"]) is not None:
            print(
                f"{label} autotune profiling {profiling['profiling_seconds']:.3f} s "
                f"({len(profiling['profiles'])} tactic trials; preparation excluded)"
            )
        print(
            label,
            "tactic index",
            arm["tactic"],
            arm["kernel_names"],
            f"prepare {arm['prepare_seconds']:.2f} s",
            "oracle only"
            if comparison is None
            else f"chain {comparison['blocks'][label]['median_us']:.3f} us",
        )
        for stage in activities.get(label, {}).get("summary", {}).get("stages", ()):
            print(
                f"  {stage['stage']}: {stage['median_raw_interval_sum_us']:.3f} us "
                f"({stage['median_exclusive_us']:.3f} us exclusive)"
            )
    if not ok:
        raise RuntimeError("public chain failed the all-row TopK oracle")
    return result


def normalize_workload(cell):
    """Use the same exact-shape defaults for probing and ranking."""
    workload = {
        "head_dim": 128,
        "compression_ratio": 4,
        "uniform_query_weight": False,
        **cell,
    }
    if type(workload["uniform_query_weight"]) is not bool:
        raise ValueError("uniform_query_weight must be bool")
    if workload["phase"] == "decode":
        workload.setdefault("page_size", 64)
        if workload["page_size"] not in (32, 64, 128):
            raise ValueError("decode page_size must be 32, 64 or 128")
        # Seed and rank also accept compact cells with only next_n and total rows.
        queries = workload.setdefault("next_n", workload.get("query_rows", 1))
        if "query_rows" in workload and queries != workload["query_rows"]:
            raise ValueError("decode next_n must match query_rows")
        if (
            "batch" in workload
            and workload["max_chunk_size"] != workload["batch"] * queries
        ):
            raise ValueError("decode max_chunk_size must equal batch * query_rows")
    else:
        workload.update(page_size=None, next_n=None)
    return workload


def run_tune_plan(args):
    """Measure exact bindings from the tuner plan with fresh winner state."""
    from flashinfer.autotuner import AutoTuner

    if (
        args.kernel != "chain"
        or not (args.autotune or args.correctness_only)
        or args.output is None
        or args.compare_top
    ):
        raise ValueError(
            "--tune-plan requires chain mode with --autotune or --correctness-only, the oracle and an output directory"
        )
    if args.list_config:
        raise ValueError("--tune-plan measures on CUDA")
    workloads = [
        normalize_workload(cell)
        for cell in json.loads(args.tune_plan.read_text())["cells"]
    ]
    args.output.mkdir(parents=True, exist_ok=True)
    tuner = AutoTuner.get()
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    arch = "sm_%d%da" % torch.cuda.get_device_capability()
    configurations = []
    for index, workload in enumerate(workloads):
        if (
            workload["arch"] != arch
            or workload["num_sms"] != props.multi_processor_count
        ):
            raise ValueError(
                "tuner plan does not match the GPU architecture and SM count"
            )
        config = copy.copy(args)
        config.preset = workload["phase"]
        if workload["uniform_query_weight"]:
            if args.head_weights == "constant":
                raise ValueError(
                    "--head-weights constant conflicts with a uniform-weight tune cell"
                )
            config.head_weights = "uniform"
        elif _uniform_query_weights(args):
            raise ValueError(
                "--head-weights uniform conflicts with an explicit-weight tune cell"
            )
        config.batch = workload["batch"]
        config.query_rows = workload["query_rows"]
        config.num_heads = workload["num_heads"]
        config.head_dim = workload["head_dim"]
        config.kv_len = workload["max_keys"]
        config.max_kv_len = None
        config.page_size = workload["page_size"] or 0
        config.compression_ratio = workload["compression_ratio"]
        config.math_mode = workload["math_mode"]
        config.top_k = workload["top_k"]
        config.output = args.output / f"cell-{index:04d}.json"
        validate_args(config, gpu=True)
        configurations.append((workload, config))

    if args.probe_table is None:
        table, digest = None, _table_digest()
    else:
        raw = args.probe_table.read_bytes()
        table, digest = (
            parse_shortlists(json.loads(raw)),
            hashlib.sha256(raw).hexdigest(),
        )

    with use_probe_table(table):
        for index, (workload, config) in enumerate(configurations, 1):
            print(f"[{index}/{len(configurations)}] {workload}", flush=True)
            tuner.clear_cache()
            try:
                run_public_chain(config, table_sha256=digest)
            finally:
                tuner.clear_cache()


def _timing_plan(arm, cfg):
    """What a run times for one arm, before CUPTI availability is known."""
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_decode import (
        DecodeMetadataSchedule,
    )

    prepared = (
        list(
            DecodeMetadataSchedule.stage_names(
                arm.batch * math.ceil(arm.query_rows / cfg.tile_q),
                balanced=cfg.sched == "balanced",
                smem_capacity=cfg.smem_capacity,
            )
        )
        if _decode_route(arm)
        else []
    )
    return "K2 kernel interval (CUPTI) of the reset + K2 graph" + (
        f"; {' and '.join(prepared)} once before timing" if prepared else ""
    )


class ConfigTables:
    """Resolved configs that match across arms, then those that differ.

    ``resolved`` maps arm labels to stage configs and ``dispatch`` holds the
    values before ``--config`` (None when unknown); ``*`` marks a resolved
    value that differs from its dispatch value.
    """

    STAGES = ("k2", "metadata")

    def __init__(self, dispatch, resolved):
        # The Dispatch arm resolves to the Dispatch column; print it once, but
        # still compare it with the other arms.
        self.baseline = (
            dispatch is not None and DISPATCH in resolved and len(resolved) > 1
        )
        if self.baseline:
            resolved = {k: v for k, v in resolved.items() if k != DISPATCH}
        self.dispatch, self.resolved = dispatch, resolved
        self.labels = list(resolved)

    @staticmethod
    def typename(annotation):
        if isinstance(annotation, type) and issubclass(annotation, StrEnum):
            return "str"
        parts = typing.get_args(annotation)
        if parts:
            return "|".join(ConfigTables.typename(part) for part in parts)
        return "null" if annotation is type(None) else annotation.__name__

    def fields(self):
        """Stage-ordered (stage, field) pairs; private fields stay in the JSON only."""
        return sorted(
            {
                (stage, field)
                for config in self.resolved.values()
                for stage, fields in config.items()
                for field in fields
                if not field.startswith("_")
            },
            key=lambda item: (
                self.STAGES.index(item[0])
                if item[0] in self.STAGES
                else len(self.STAGES),
                item,
            ),
        )

    def rows(self):
        """``(match, differ)`` table rows."""
        annotations = ConfigResolver.annotations()
        differ, match = [], []
        for stage, field in self.fields():
            values = [
                self.resolved[label].get(stage, {}).get(field) for label in self.labels
            ]
            known = self.dispatch is not None and field in self.dispatch.get(stage, {})
            original = self.dispatch[stage][field] if known else None

            def cell(value, known=known, original=original):
                return _config_text(value) + (
                    " *" if known and value != original else ""
                )

            row = [
                f"{stage}.{field}",
                self.typename(annotations[field])
                if stage == "k2" and field in annotations
                else type(values[0]).__name__,
                _config_text(original) if known else "-",
            ]
            if any(value != values[0] for value in values[1:]) or (
                self.baseline and known and values[0] != original
            ):
                differ.append(row + [cell(value) for value in values])
            else:
                match.append(row + [cell(values[0])])
        return match, differ

    def print(self):
        match, differ = self.rows()
        _print_table(
            "Resolved configs that match",
            ["Field", "Type", "Dispatch", "Resolved"],
            match,
        )
        if differ:
            _print_table(
                "Resolved configs that differ",
                ["Field", "Type", "Dispatch", *self.labels],
                differ,
            )
        else:
            print("\nResolved configs that differ: none")


class SummaryReport:
    """Console report of a run: configs, notes, timing, correctness, kernels, status."""

    TIMING_HEADERS = (
        "Arm",
        "Median us",
        None,  # "vs <baseline> %"
        "Verdict",
        "Check",
        "Issued TFLOPS",
        "Logical GB/s",
        "REG",
        "STACK",
        "BANKS",
        "Compile",
        "Replays",
        "Timed s",
    )
    STATUS = {
        "unchecked": "BENCH_UNCHECKED",
        "full_mismatch": "BENCH_FULL_MISMATCH",
        "failed": "BENCH_FAILED",
    }

    def __init__(self, result, *, verbose=False):
        self.result = result
        self.verbose = verbose
        comparison = result["comparison"]
        self.blocks = comparison["blocks"]
        self.baseline = next(iter(self.blocks))
        self.pcts = comparison.get("vs_baseline_pct", {})
        self.verdicts = comparison.get("verdicts", {})
        self.arms = result.get("arms", {})

    @staticmethod
    def registers(arm):
        usage = re.search(r"REG:(\d+)\s+STACK:(\d+)", arm.get("resources") or "")
        return usage.groups() if usage else ("-", "-")

    @staticmethod
    def banks(arm):
        """Candidate count partitions per row (``num_count_segments``)."""
        banks = ((arm or {}).get("resolved_config") or {}).get("k2", {})
        banks = banks.get("num_count_segments")
        return "-" if banks is None else str(banks)

    @staticmethod
    def compile_cell(arm):
        """``hit`` when every stage loaded from the cache, else compile + load seconds."""
        binaries = arm.get("binaries") or []
        if not binaries or any("cache" not in item for item in binaries):
            return "-"
        if all(item["cache"] == "hit" for item in binaries):
            return "hit"
        return f"{sum(item['compile_seconds'] for item in binaries):.1f} s"

    @staticmethod
    def candidate_count(check):
        """Candidates found by one correctness check (candidate or paged decode)."""
        if isinstance(check, list):
            return sum(row["stored_count"] for row in check), sum(
                row["overflow"] for row in check
            )
        if isinstance(check, dict):
            return 0, 0
        return check, 0

    def timing_row(self, label, block):
        arm = self.arms.get(label)
        reg, stack = self.registers(arm) if arm else ("-", "-")
        pct = self.pcts.get(
            label,
            100 * (1 - block["median_us"] / self.blocks[self.baseline]["median_us"]),
        )
        first = label == self.baseline
        return [
            label,
            f"{block['median_us']:.3f}",
            "-" if first else f"{pct:+.3f}",
            self.verdicts.get(
                label, K2Verdict.BASELINE.value if first else _verdict(pct)
            ),
            "FULL_MISMATCH" if block.get("full_mismatch") else "pass",
            f"{arm['tensor_core']['issued_tflops']:.1f}"
            if arm and "tensor_core" in arm
            else "-",
            f"{arm['bandwidth']['gb_per_second']:.0f}"
            if arm and "bandwidth" in arm
            else "-",
            reg,
            stack,
            self.banks(arm),
            self.compile_cell(arm) if arm else "-",
            block.get("replays", "-"),
            f"{block['measured_seconds']:.2f}" if "measured_seconds" in block else "-",
        ]

    def print_configs(self):
        if served := self.result.get("dispatch_tactic"):
            source = (
                "autotuned public chain"
                if served["source"] == "autotune"
                else "first binding tactic"
            )
            print(f"Dispatch: tactic {served['index']} ({source})")
        if self.arms:
            ConfigTables(
                self.result.get("dispatch_config"),
                {
                    label: arm.get("resolved_config", {"k2": arm.get("config", {})})
                    for label, arm in self.arms.items()
                    if arm.get("resolved_config")
                },
            ).print()
        if self.result.get("notes"):
            print()
            _print_notes(self.result["notes"])

    def print_timing(self):
        headers = [header or f"vs {self.baseline} %" for header in self.TIMING_HEADERS]
        _print_table(
            f"Timing: {_shared_scope(self.blocks)} median per arm "
            f"(+ = faster than {self.baseline})",
            headers,
            [self.timing_row(label, block) for label, block in self.blocks.items()],
        )
        if reverse := self.result.get("timing_orders", {}).get("BA"):
            _print_table(
                f"BA check vs {self.baseline}; A/A max {self.result['aa_floor_pct']:.3f}%",
                ["Arm", "BA median us", "Saved %"],
                [
                    [
                        label,
                        f"{block['median_us']:.3f}",
                        f"{reverse['vs_baseline_pct'].get(label, 0):+.3f}",
                    ]
                    for label, block in reverse["blocks"].items()
                ],
            )
        sampled = [
            block["kernel_samples"]
            for block in self.blocks.values()
            if "graph" in block
        ]
        if sampled:
            count = "-".join(str(n) for n in sorted({min(sampled), max(sampled)}))
            if self.result.get("time_graph") == "sample":
                print(f"K1 median of {count} grouped CUPTI intervals per arm")
                return
            print(
                f"{'Scorer' if 'Full' in self.blocks else 'K2'} median of {count} "
                "CUPTI kernel intervals per arm, sampled right after its measured "
                "window; Replays and Timed s describe the CUDA-event graph window "
                "(PrimsTS includes counter reset)"
            )

    def correctness_runs(self, label):
        """Checks before timing, then the check after timing."""
        checks = self.result.get("correctness") or {}
        after = (checks.get("after") or {}).get(label)
        return [
            *((checks.get("before") or {}).get(label) or []),
            *([after] if after is not None else []),
        ]

    def print_correctness(self):
        if self.result.get("time_graph") == "sample":
            rows = []
            for label in self.blocks:
                for check in self.correctness_runs(label):
                    admission = check["admission"]
                    rows.append(
                        [
                            label,
                            check.get("draw_reference", "cutedsl"),
                            # Without a reference sampler the TopK oracle alone
                            # judges the arm; draw and threshold checks are absent.
                            check.get("sample_set_equal", "-"),
                            check.get("thresholds_within_bound", "-"),
                            len(admission["overflow_rows"]),
                            len(admission["underflow_rows"]),
                            "pass" if check["ok"] else "fail",
                        ]
                    )
            if rows:
                _print_table(
                    "K1 correctness by draw policy",
                    [
                        "Arm",
                        "Draw policy",
                        "Ordered draws",
                        "Threshold bound",
                        "Overflow",
                        "Underflow",
                        "Status",
                    ],
                    rows,
                )
            return
        rows = []
        for label in self.blocks:
            runs = self.correctness_runs(label)
            if not runs:
                continue
            counts = {self.candidate_count(run) for run in runs}
            mismatch = any(
                isinstance(run, dict) and not run.get("ok", True) for run in runs
            )
            rows.append(
                [
                    label,
                    len(runs),
                    "/".join(str(count) for count, _ in sorted(counts)),
                    max(overflow for _, overflow in counts),
                    "Full mismatch (recorded)" if mismatch else "pass",
                ]
            )
        if rows:
            _print_table(
                "Correctness vs the dense reference (before and after timing)",
                ["Arm", "Checks", "Candidates", "Overflow rows", "Status"],
                rows,
            )

    def print_kernels(self):
        activities = self.result.get("activities", {}) if self.verbose else {}
        for label, activity in activities.items():
            if "summary" not in activity:
                continue
            kernels = activity["summary"]["kernels"]
            counters, rows = {}, []
            for kernel in kernels:
                stage = kernel["stage"]
                counters[stage] = counters.get(stage, 0) + 1
                many = sum(item["stage"] == stage for item in kernels) > 1
                rows.append(
                    [
                        f"{stage} #{counters[stage]}" if many else stage,
                        f"{kernel['median_union_us']:.3f}",
                        f"{kernel['median_exclusive_us']:.3f}",
                    ]
                )
            _print_table(
                f"{label} kernels (union includes PDL waits; exclusive excludes overlap)",
                ["Kernel", "Union us", "Exclusive us"],
                rows,
            )
        if activities and not any("summary" in item for item in activities.values()):
            print(
                "Per-kernel breakdown unavailable; CUDA-event whole-graph timing only"
            )

    def print(self):
        self.print_configs()
        self.print_timing()
        self.print_correctness()
        self.print_kernels()
        print("\n" + self.STATUS.get(self.result["status"], "BENCH_PASS"), flush=True)


def print_summary(result, *, verbose=False):
    SummaryReport(result, verbose=verbose).print()


# Workload shapes only; the head count comes from the model (--num-heads).
_PRESETS = {
    "decode": dict(
        batch=8,
        query_rows=1,
        kv_len=8192,
        page_size=64,
        global_pooled=True,
        balanced=True,
        math_mode="relu_fast",
    ),
    # Prefill gate shape.
    "prefill": dict(
        batch=1,
        query_rows=8192,
        kv_len=32768,
        page_size=128,
        math_mode="relu_fast",
    ),
}


class BenchmarkParser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, f"{self.prog}: error: {message}\n")

    def parse_args(self, args=None, namespace=None):
        probe = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
        probe.add_argument("--preset", choices=tuple(_PRESETS))
        probe.add_argument("--kv-len", type=int)
        chosen, _ = probe.parse_known_args(args)
        if chosen.preset:
            self.set_defaults(**_PRESETS[chosen.preset])
        result = super().parse_args(args, namespace)
        if result.num_heads is None and result.tune_plan is None:
            self.error("supply --num-heads: the head count comes from the model")
        if result.max_kv_len is not None and chosen.kv_len is None:
            # Only the capacity was given: run the full context it sizes.
            result.kv_len = result.max_kv_len
        # Each arm resolves its own work item from the request; the resolved
        # length is written back to the arm's copy of the arguments.
        result.requested_kv_per_work_item = result.kv_per_work_item
        return result


def parser():
    p = BenchmarkParser(
        description="Compare PrimsTS candidate (K2) or sample (K1) configurations.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Examples:\n  %(prog)s --preset decode --num-heads 8\n  %(prog)s --preset prefill --num-heads 32\n"
        "  %(prog)s --preset decode --num-heads 8 --config k2.store_warpgroup=true "
        "--config k2.epi_wg_kv=1 --config k2.tile_kv=128,256 --kv-per-work-item=512\n"
        "  %(prog)s --preset prefill --num-heads 8 --config k2.pdl=false,true\n"
        "  %(prog)s --preset decode --num-heads 8 --config k2.tile_kv=128,256 --kv-per-work-item=512 --list-config\n"
        "Arms: Dispatch is the baseline; the product of every comma list follows as A, B, ...\n"
        "Timing: one block per arm, Dispatch first; + delta means faster than Dispatch. "
        "CUPTI is optional.\n"
        "Config/tactic overrides are applied after dispatch.\n"
        "Full selective chain: bench_mqa_topk.py.",
    )
    workload = p.add_argument_group("Workload and presets")
    timing = p.add_argument_group("Timing and output")
    tuning = p.add_argument_group("Stage configuration (applied after dispatch)")
    timing.add_argument(
        "--kernel",
        choices=("candidate", "sample", "chain"),
        default="candidate",
        help="Time the candidate scorer (K2), the sampler (K1), or the full public chain.",
    )
    timing.add_argument(
        "--timing-protocol",
        choices=("natural", "block"),
        default="natural",
        help="K1/K2 timing: natural order, or each arm's A/A followed by AB/BA.",
    )
    workload.add_argument(
        "--head-weights",
        choices=("random", "constant", "uniform"),
        default="random",
        help="Head weights: explicit random weights, an explicit constant tensor, or uniform_query_weight.",
    )
    workload.add_argument(
        "--uniform-query-weight",
        dest="uniform_query_weight_value",
        type=float,
        default=None,
        help="Constant head-weight multiplier for --head-weights uniform or constant "
        "(default: 1/sqrt(head_dim)).",
    )
    tuning.add_argument(
        "--autotune",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Tune the public chain before capture (enabled by default).",
    )
    tuning.add_argument(
        "--autotune-l2",
        choices=("hot", "cold"),
        default="hot",
        help="L2 policy for autotune ranking (default: hot).",
    )
    tuning.add_argument(
        "--preview-shape-cells",
        type=Path,
        help="Preview a draft shortlist with the CPU binders; omit to run the benchmark.",
    )
    tuning.add_argument(
        "--explore-shape-cells",
        type=Path,
        help="Record a measured candidate or sampler sweep against a draft cell.",
    )
    tuning.add_argument(
        "--correctness-only",
        action="store_true",
        help="Chain mode: check the oracle and poisoned candidate replay without timing.",
    )
    tuning.add_argument(
        "--probe-table",
        type=Path,
        help="Use a temporary shortlist table for this tune plan only.",
    )
    tuning.add_argument(
        "--tune-plan",
        type=Path,
        help="Measure exact workloads from a tuner plan in chain mode.",
    )
    tuning.add_argument(
        "--compare-top", action="store_true", help="Time entry zero on the same inputs."
    )
    timing.add_argument(
        "--compare-cutedsl",
        action="store_true",
        help="Sample mode, prefill: also time the CuTeDSL K1 reference.",
    )
    workload.add_argument(
        "--compression-ratio",
        type=int,
        help="Original tokens per compressed key for paged decode or prefill causal windows.",
    )
    tuning.add_argument(
        "--kv-per-work-item",
        type=int,
        help="Runtime K2 scheduler quantum in keys. Defaults to the unroll footprint.",
    )
    tuning.add_argument(
        "--config",
        action="append",
        default=[],
        metavar="STAGE.FIELD=V1[,V2,...]",
        help="Override one field; a comma list sweeps it. Arms are the product of "
        "every list, in flag order.",
    )
    tuning.add_argument(
        "--list-config",
        action="store_true",
        help="List resolved configs that match across arms and those that differ, "
        "without compiling.",
    )
    tuning.add_argument(
        "--gpu-arch",
        choices=tuple(AttnScoreArchitectures.targets),
        default="sm_103a",
        help="Architecture for CPU --list-config; GPU runs use the actual device.",
    )
    tuning.add_argument(
        "--num-sms", type=int, default=148, help="SM count for CPU --list-config only."
    )
    workload.add_argument(
        "--preset",
        choices=tuple(_PRESETS),
        help="Starting configuration; explicit flags override it.",
    )
    workload.add_argument("--num-heads", type=int)
    workload.add_argument("--head-dim", type=int, default=128)
    workload.add_argument(
        "--query-rows",
        type=int,
        default=256,
        help="Query rows per request; next_n on paged decode (presets: decode 1, "
        "prefill 8192).",
    )
    workload.add_argument("--kv-len", type=int, default=32768)
    workload.add_argument(
        "--max-kv-len",
        type=int,
        help="Paged decode: compressed-key capacity of the KV page pool, block "
        "table and metadata; unset means --kv-len, and without an explicit "
        "--kv-len the live length is this capacity. Fixing it across runs keeps "
        "buffer shapes, so a --kv-len sweep reuses compiled kernels.",
    )
    workload.add_argument("--batch", type=int, default=1)
    workload.add_argument(
        "--page-size", type=int, choices=(0, 32, 64, 128), default=128
    )
    workload.add_argument("--top-k", type=int, default=512)
    workload.add_argument(
        "--math-mode", choices=("relu_strict", "relu_fast"), default="relu_strict"
    )
    workload.add_argument("--seed", type=int, default=1)
    workload.add_argument(
        "--request-lengths",
        type=lambda value: tuple(int(n) for n in value.split(",")),
        help="Paged decode compressed-key lengths, one per request; --kv-len fixes capacity.",
    )
    workload.add_argument(
        "--balanced",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Paged decode: balanced K2 schedule (k2.sched_mode=balanced).",
    )
    workload.add_argument(
        "--l2-raster",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Paged balanced decode: pair query-tile readers when prepared KV exceeds L2.",
    )
    timing.add_argument(
        "--pause-seconds", type=float, default=1.0, help="Sleep between arm blocks."
    )
    timing.add_argument(
        "--activity-replays",
        type=int,
        default=3,
        help="CUPTI windows per arm for scorer timing and stage attribution.",
    )
    workload.add_argument("--capacity", type=int)
    timing.add_argument(
        "--warmup", type=float, default=0.1, help="Warmup seconds before each arm."
    )
    timing.add_argument(
        "--min-seconds",
        type=float,
        default=3.0,
        help="Minimum measured replay time per arm; at least one replay completes.",
    )
    timing.add_argument(
        "--replay-batch",
        type=int,
        default=64,
        help="Replays captured per host submission (1 includes host submission gaps).",
    )
    timing.add_argument(
        "--output", type=Path, help="Optional JSON result; destination must not exist."
    )
    timing.add_argument(
        "--activities",
        choices=("auto", "off", "required"),
        default="auto",
        help="auto uses CUPTI if installed; off uses CUDA events only.",
    )
    timing.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Also print each arm's per-kernel CUPTI union/exclusive times.",
    )
    existing = {a.dest for a in p._actions}
    existing.add("uniform_query_weight")  # Its CLI flag accepts the multiplier.
    for cls in (AttnScoreConfig, AttnScoreTactic):
        hints = typing.get_type_hints(cls)
        for field in dataclasses.fields(cls):
            name = field.name
            if not field.metadata.get("tunable", True):
                continue
            annotation = hints[name]
            types = ConfigResolver.field_types(annotation)
            scalar = next((t for t in types if t in (int, float, str, bool)), None)
            if scalar is None or name in existing:
                continue
            kwargs = {"default": None}
            if scalar is bool:
                kwargs["action"] = argparse.BooleanOptionalAction
            else:
                kwargs["type"] = scalar
            tuning.add_argument("--" + name.replace("_", "-"), **kwargs)
            existing.add(name)
    return p


def _run_with_l2_policy(args, run):
    """Keep tuning and subsequent capture lookups in the same policy scope."""
    from flashinfer.autotune_cache import MeasurementPolicy, autotune_v2

    if not args.autotune:
        return run(args)
    policy = MeasurementPolicy(cold_l2=args.autotune_l2 == "cold")
    print(f"Autotune L2 policy: {args.autotune_l2}", flush=True)
    # The individual build calls enable tuning only where they collect a
    # ranking. Capture and benchmark calls reuse those in-memory winners.
    with autotune_v2(
        mode="replay",
        persistent_cache=False,
        cache_scope="context",
        measurement_policy=policy,
    ):
        return run(args)


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    try:
        if args.probe_table is not None and args.tune_plan is None:
            raise ValueError("--probe-table requires --tune-plan")
        if args.tune_plan is not None:
            _run_with_l2_policy(args, run_tune_plan)
            return
        if args.preview_shape_cells is not None:
            _uniform_query_weight_arg(args)
            if args.config and not args.autotune:
                raise ValueError("config exploration requires --autotune")
            sweep = ConfigSweep(args.config, stage_name=None)
            offers = (
                _label_arms(
                    [
                        ConfigSweep(arm.config, stage_name=None).stage_values()
                        for arm in sweep.combos(args)
                    ]
                )
                if args.config
                else {}
            )
            preview = cell_benchmark_preview(
                args, args.preview_shape_cells, offers=offers
            )
            if args.output:
                _reserve_output(args.output)
                _save_result(args.output, preview)
            print(json.dumps(preview, indent=2))
            return
        if args.explore_shape_cells and (
            not args.autotune
            or not args.config
            or not args.output
            or args.list_config
            or args.kernel == "chain"
        ):
            raise ValueError(
                "measured cell exploration requires an autotune-on candidate or sampler sweep "
                "with --config and --output"
            )
        if args.explore_shape_cells and any(
            item.startswith("k2.rescale_q=") for item in args.config
        ):
            _reserve_output(args.output)
            _run_with_l2_policy(args, explore_rescaled_prefill)
            return
        validate_args(args, gpu=not args.list_config)
        if args.list_config:
            if args.kernel == "chain":
                print("Public plans resolve on the device. Autotune:", args.autotune)
                _print_prefill_autotune_offers(args, args.gpu_arch, args.num_sms)
            else:
                (list_sample_config if args.kernel == "sample" else list_config)(args)
            return
        if args.kernel == "candidate" and args.output:
            _reserve_output(args.output)
        runners = {
            "candidate": run_candidate,
            "sample": run_sample,
            "chain": run_public_chain,
        }
        _run_with_l2_policy(args, runners[args.kernel])
    except (ValueError, RuntimeError, AssertionError, OSError, ImportError) as error:
        cli.error(str(error).replace("\n", " "))


if __name__ == "__main__":
    main()
