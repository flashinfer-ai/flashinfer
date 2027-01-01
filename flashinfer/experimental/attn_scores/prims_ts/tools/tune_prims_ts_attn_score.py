# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Prepare, measure and export PrimsTS attention-score shortlists.

`seed` reads a shortlist table and a tuner plan with exact workloads. It keeps each
band's offers; autotune adds their K1 x K2 pairings. Run
the packaged public-chain bench with autotune and the all-row oracle on each
workload. `rank` reads those receipts using the same plan and seed table.
It rejects workloads that exceed the D7 profiling budget. `format` rewrites a
table in the tuner's own form, including its stage templates.

`aot` regenerates the manifest and optionally compiles its fixtures on the CPU.
`shortlist --metric k1|k2` summarizes isolated kernel diagnostics.
`report-autotune-time` reports profiling wall time from public-chain receipts.
Both direct and module invocation are supported.
"""

import argparse
import collections
import hashlib
import json
import math
import os
import statistics
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[5]))

from flashinfer.experimental.attn_scores.prims_ts.attn_score_shortlists import (
    SHORTLIST_FIELDS,
    ShortlistKey,
    expand_templates,
    parse_shortlists,
    serving_key,
    shortlist,
    shortlist_key_dict,
)
from flashinfer.experimental.attn_scores.prims_ts.tools.bench_prims_ts_attn_score import (
    K2Verdict,
    normalize_workload,
    preview_cell as preview_cell,
    with_cell_overrides,
)
from flashinfer.experimental.attn_scores.prims_ts.tools.benchmark_utils import (
    AUTOTUNE_PROFILE_BUDGET_S,
    atomic_output,
)

# NOTE: Do NOT add global constants here.


def _read_json(path):
    with open(path) as f:
        return json.load(f)


def _write_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)
        f.write("\n")


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_k2_sweep_record(record):
    """Check the portable K2 sweep schema before ranking saved measurements."""
    if record.get("kind") != "prims_ts_k2_sweep" or record.get("schema_version") != 3:
        raise ValueError("unsupported K2 sweep schema")
    if record.get("tactic_schema_version") != 2:
        raise ValueError("K2 sweep needs stage/work schema 2; rerun the sweep")
    if record.get("status") != "complete":
        raise ValueError("K2 sweep is incomplete")
    if (
        not record.get("session_id")
        or not record.get("source", {}).get("commit")
        or not record.get("gpu", {}).get("gpu_uuid")
    ):
        raise ValueError("K2 sweep requires session, source commit and GPU identity")
    if not record.get("cell") or not isinstance(record.get("skipped"), list):
        raise ValueError("K2 sweep requires a cell and skipped-arm list")
    for row in record.get("candidates", []):
        if row.get("correctness") is not True:
            raise ValueError("K2 sweep candidate correctness did not pass")
        if set(row.get("resolved_configs", {})) != {"default", "candidate"}:
            raise ValueError("K2 sweep requires both resolved K2 configs")
        times = row.get(
            "k2_us" if record.get("timing_basis") == "k2" else "block_us", {}
        )
        deltas = row.get("time_saved_pct", {})
        if set(times) != {"default", "candidate"} or not all(
            math.isfinite(x) and x > 0 for x in times.values()
        ):
            raise ValueError("K2 times must be finite and positive")
        if type(deltas) not in (int, float) or not math.isfinite(deltas):
            raise ValueError("K2 sweep requires a finite block delta")
    return record


def rank_k2_records(records, *, top=3, max_loss=0.02):
    """Rank default-relative K2 measurements; do not create policy entries."""
    if top < 1 or not math.isfinite(max_loss) or not 0 <= max_loss < 1:
        raise ValueError("top must be positive; max-loss must be a fraction in [0, 1)")
    ranked = []
    for record in records:
        validate_k2_sweep_record(record)
        choices = [
            row
            for row in record["candidates"]
            if row["verdict"] in (K2Verdict.FASTER, K2Verdict.WITHIN)
            and row["time_saved_pct"] >= -100 * max_loss
        ]
        times = "k2_us" if record.get("timing_basis") == "k2" else "block_us"
        choices.sort(key=lambda row: row[times]["candidate"] / row[times]["default"])
        ranked.append(
            dict(
                cell=record["cell"],
                session_id=record["session_id"],
                source=record["source"],
                gpu=record["gpu"],
                controls=[
                    row
                    for row in record["candidates"]
                    if K2Verdict.is_control(row["verdict"])
                ],
                tactics=[
                    {
                        key: row[key]
                        for key in (
                            "overrides",
                            "resolved_configs",
                            "block_us",
                            "k2_exclusive_us",
                            "k2_us",
                            "time_saved_pct",
                            "verdict",
                        )
                        if key in row
                    }
                    for row in choices[:top]
                ],
            )
        )
    return dict(schema_version=1, kind="prims_ts_k2_shortlist", records=ranked)


def _k1_record_basis(record):
    from flashinfer.experimental.attn_scores.prims_ts.tools.bench_prims_ts_attn_score import (
        sampler_ranking_basis,
    )

    candidates = record.get("candidates", [])
    if len(candidates) == 1 and record.get("timing_orders"):
        return sampler_ranking_basis(
            record["default"], candidates[0], phase=record["cell"]["phase"]
        )
    return "pure_k1"


def validate_k1_sweep_record(record):
    """Require measured, exact-policy, all-row-checked pure K1 sweep arms."""
    from flashinfer.experimental.attn_scores.prims_ts.sample.attn_score_tactics import (
        SamplerTactic,
    )
    from flashinfer.experimental.attn_scores.prims_ts.tools.bench_prims_ts_attn_score import (
        check_sampler_footprint,
    )

    if (
        record.get("kind") != "prims_ts_k1_sweep"
        or record.get("schema_version") != 1
        or record.get("status") != "complete"
        or record.get("timing_basis") != "pure_k1"
    ):
        raise ValueError("K1 sweep must be complete schema 1 pure K1")
    if not (
        record.get("session_id")
        and record.get("source", {}).get("commit")
        and record.get("gpu", {}).get("gpu_uuid")
    ):
        raise ValueError("K1 sweep needs session, source and GPU identity")
    cell = record["cell"]
    basis = _k1_record_basis(record)
    candidates = record.get("candidates", [])
    default = record.get("default", {})
    default_tactic = default.get("tactic", {})
    phase, rows = cell["phase"], cell["batch"] * cell["query_rows"]
    chain = basis.startswith("chain_")
    default_proposal = default_tactic.get("proposal", "reference")
    if (
        any(
            row["tactic"].get("proposal", "reference") != default_proposal
            for row in candidates
        )
        and not chain
    ):
        raise ValueError("proposal changes require fresh chain AB/BA qualification")
    if basis not in (
        "pure_k1",
        "chain_sampler_choice",
        "chain_grid_choice",
        "chain_proposal_choice",
        "chain_schedule_choice",
    ):
        raise ValueError("unknown K1 ranking basis")
    reference_backend = default_tactic.get("backend", "cutedsl")
    cross_backend = any(
        row["tactic"].get("backend", "cutedsl") != reference_backend
        for row in candidates
    )
    if chain:
        if not check_sampler_footprint(
            phase=phase,
            cross_backend=cross_backend,
            equivalence=record.get("footprint_equivalence", {}),
        ):
            raise ValueError(
                "footprint choice requires identical thresholds, counts and recovery rows"
            )
        orders = record.get("timing_orders", {})
        if set(orders) != {"AB", "BA"} or len(candidates) != 1:
            raise ValueError("sampler choice requires two arms in AB and BA")
        for label, arm in zip("AB", (default, candidates[0]), strict=True):
            values = [orders[order][label] for order in ("AB", "BA")]
            if not all(math.isfinite(value) and value > 0 for value in values):
                raise ValueError("sampler choice requires positive chain medians")
            if not math.isclose(
                arm["chain"]["median_us"], sum(values) / 2, rel_tol=1e-12
            ):
                raise ValueError("sampler choice must equally weight AB and BA")
    for row in (record.get("default"), *candidates):
        if row is None:
            raise ValueError("K1 sweep needs a default arm")
        tactic = row["tactic"]
        backend = tactic.get("backend", "cutedsl")
        if backend == "primsts":
            SamplerTactic(
                **{
                    key: value
                    for key, value in tactic.items()
                    if key not in ("name", "backend")
                }
            ).validate_backend(phase)
        elif backend != "cutedsl":
            raise ValueError(f"unknown K1 sweep backend {backend!r}")
        evidence = row.get("sampler_equivalence", {})
        threshold_equal = row.get("threshold_bits_equal") is True
        if backend != reference_backend:
            # Numerical policy and bounds are owned by the sampler helper;
            # the ranker consumes its recorded all-row validation result.
            threshold_equal = (
                evidence.get("ok") is True
                and evidence.get("reference_backend") == reference_backend
                and evidence.get("backend") == backend
                and evidence.get("rule") == "fp32_histogram"
                and evidence.get("rows") == rows
            )
        if not (row.get("sample_set_equal") is True and threshold_equal):
            raise ValueError("K1 sample set or threshold bits changed")
        if backend == "primsts" and phase == "decode":
            if not chain or not all(
                row.get("correctness", {}).get(moment, {}).get("poisoned_replays", 0)
                >= 1
                for moment in ("before", "after")
            ):
                raise ValueError(
                    "PrimsTS decode K1 needs poisoned replay and chain AB/BA"
                )
        if not all(
            row.get("correctness", {}).get(moment, {}).get("ok") is True
            and row["correctness"][moment].get("rows") == rows
            for moment in ("before", "after")
        ):
            raise ValueError("K1 sweep needs all-row checks before and after timing")
        for stage in ("k1", "chain"):
            block = row[stage]
            if (
                not math.isfinite(block["median_us"])
                or block["median_us"] <= 0
                or block.get("measured_seconds", 0) < 3
            ):
                raise ValueError(
                    "K1 timing requires finite positive times and >= 3 s blocks"
                )
        if not row["k1"].get("kernel_samples") or row.get("pdl") is not False:
            raise ValueError("K1 ranking needs CUPTI and a PDL-free isolated graph")
    return record


def _k1_resolved_signature(row):
    # Display labels do not distinguish generated work; backend identity does.
    return (
        row["tactic"].get("backend", "cutedsl"),
        json.dumps(row.get("resolved", row["tactic"]), sort_keys=True),
    )


def rank_k1_records(records, *, top=3):
    """Rank fixed-grid knobs by pure K1 and footprint changes by chain AB/BA."""
    from flashinfer.experimental.attn_scores.prims_ts.tools.bench_prims_ts_attn_score import (
        sampler_grid_signature,
    )

    if top < 1:
        raise ValueError("top must be positive")
    result, seen, sources = [], set(), set()
    for record in records:
        validate_k1_sweep_record(record)
        cell = record["cell"]
        key = tuple(sorted(cell.items()))
        if key in seen:
            raise ValueError("duplicate K1 sweep cell")
        seen.add(key)
        sources.add(json.dumps(record["source"], sort_keys=True))
        basis = _k1_record_basis(record)
        rows = [record["default"], *record["candidates"]]
        if basis.startswith("chain_"):
            # Sampler choice changes PDL overlap with the rest of the chain.
            orders = record["timing_orders"]
            wins = all(
                100 * (1 - orders[order]["B"] / orders[order]["A"]) >= 1
                for order in ("AB", "BA")
            )
            distinct = _k1_resolved_signature(rows[1]) != _k1_resolved_signature(
                rows[0]
            )
            rows = [rows[1], rows[0]] if wins and distinct else [rows[0]]
        else:
            # A changed CTA footprint affects overlap with the rest of the chain.
            # Ring/stage changes at a fixed launch still rank on isolated K1.
            default = rows[0]
            grid = sampler_grid_signature(default)
            signature = _k1_resolved_signature(default)
            rows = [
                row
                for row in record["candidates"]
                if sampler_grid_signature(row) == grid
                and _k1_resolved_signature(row) != signature
                and 100 * (1 - row["k1"]["median_us"] / default["k1"]["median_us"]) >= 1
            ]
            rows.sort(key=lambda row: row["k1"]["median_us"])
            rows.append(default)
        result.append(
            dict(
                cell=cell,
                source=record["source"],
                gpu=record["gpu"],
                default=record["default"],
                choices=rows[:top],
                ranking_basis=basis,
                session_id=record["session_id"],
            )
        )
    if not result or len(sources) != 1:
        raise ValueError("K1 shortlist requires nonempty sweeps from one exact source")
    metric = (
        "k1"
        if any(row["ranking_basis"].startswith("chain_") for row in result)
        else "pure_k1"
    )
    return dict(schema_version=1, metric=metric, records=result)


def run_shortlist(args):
    """Summarize isolated kernel sweeps without writing a serving table."""
    if args.metric not in ("k1", "k2"):
        raise ValueError("rank ranks complete public chains")
    directory = Path(args.work_dir)
    paths = sorted(directory.glob(f"{args.metric}sweep-*.json"))
    records = [_read_json(path) for path in paths]
    output = directory / f"shortlist-{args.metric}.json"
    if args.metric == "k1":
        manifest = {path.name: _sha256_file(path) for path in paths}
        result = rank_k1_records(records, top=args.top)
        result["inputs"] = manifest
        _write_json(result, output)
        print(
            f"K1 shortlist: {len(records)} cells -> {args.work_dir}/shortlist-k1.json"
        )
        return
    for record in records:
        if isinstance(record, dict) and record.get("kind") == "prims_ts_k2_sweep":
            record.pop("measurement", None)
    if not records:
        raise ValueError("no API K2 sweep records")
    result = rank_k2_records(records, top=args.top, max_loss=args.max_loss)
    _write_json(result, output)


def append_cell_offer(
    table, result, *, arm=None, promotions=(), dry_run=False, max_aa_pct=None
):
    """Append a qualified stage alternative while keeping the cell's default."""
    if max_aa_pct is not None and not 0 < max_aa_pct <= 100:
        raise ValueError("max A/A percentage must be in (0, 100]")
    preview = (
        result
        if dry_run and result.get("cpu_preview")
        else result.get("cell_exploration")
    )
    if preview is None:
        raise ValueError("use a canonical cell exploration receipt")
    candidates = {
        offer["arm"]: offer for offer in preview["candidates"] if offer.get("overrides")
    }
    if not preview.get("cpu_preview"):
        if result.get("status") not in ("pass", "complete"):
            raise ValueError("the measured sweep must pass its correctness check")
        orders = result.get("timing_orders", {})
        if set(orders) != {"AB", "BA"}:
            raise ValueError("the measured sweep must time both AB and BA orders")
        aa = result.get("aa_floor_pct")
        if aa is None or not math.isfinite(aa):
            raise ValueError("the measured sweep must report a finite A/A spread")
        gains = result["comparison"]["vs_baseline_pct"]
        candidates = {
            name: offer
            for name, offer in candidates.items()
            if result["comparison"]["verdicts"].get(name) == K2Verdict.FASTER.value
            and all(
                order["vs_baseline_pct"].get(name, 0) >= 1 for order in orders.values()
            )
        }
        if aa >= 0.5 if max_aa_pct is None else aa > max_aa_pct:
            bound = "below 0.5%" if max_aa_pct is None else f"at most {max_aa_pct}%"
            raise ValueError(f"the measured sweep's A/A spread must be {bound}")
        if arm is None and candidates:
            arm = max(candidates, key=gains.__getitem__)
    if arm is None or arm not in candidates:
        raise ValueError(
            "select a legal --cell-arm in a dry run, or supply a measured winner"
        )
    key = preview["key"]
    # Receipts may spell out uniform_query_weight=False while the table omits it.
    try:
        band = ShortlistKey(**key)
        cell = next(
            (row for row in table["shortlists"] if ShortlistKey(**row["key"]) == band),
            None,
        )
    except TypeError as error:
        raise ValueError(f"invalid shortlist key: {error}") from error
    if cell is None:
        raise ValueError(f"exploration key {key} is missing from the input table")
    candidate = candidates[arm]
    overrides = candidate["overrides"]
    paths = {
        f"{stage}.{field}" for stage, values in overrides.items() for field in values
    }
    # Offer blocks are named after their CLI stage: k1_sample is k1.
    defined = {
        f"{section.split('_')[0]}.{field}"
        for section, configured in SHORTLIST_FIELDS[key["phase"]].items()
        for field in configured
    }
    if key["phase"] == "decode":
        defined.add("k2.inline_balanced")
    for record in cell["tactics"]:
        for section in ("k1_sample", "k2_candidate"):
            stage = section.split("_")[0]
            defined.update(f"{stage}.{field}" for field in record.get(section, {}))
    required = paths - defined
    if required != set(promotions):
        raise ValueError(
            "pass --promote once for each newly stored field in the arm: "
            + (", ".join(sorted(required)) or "none")
        )
    if paths & {"k1.gather_warps", "k1.gather_completion"}:
        raise ValueError("gather warps and completion follow the resolved gather mode")
    tactic = with_cell_overrides(candidate["config"], overrides, key["phase"])
    tactic["route"] = candidate["route"]
    if tactic in cell["tactics"]:
        raise ValueError("the measured tactic is already in this shortlist")
    cell["tactics"].append(tactic)
    return key, len(cell["tactics"]) - 1, tactic, candidate.get("kernel_names", {})


def _band_key(workload):
    workload = normalize_workload(workload)
    return serving_key(
        workload["arch"],
        workload["num_heads"],
        workload.get("head_dim", 128),
        workload["max_keys"],
        rows=workload["max_chunk_size"],
        sms=workload["num_sms"],
        top_k=workload["top_k"],
        math_mode=workload["math_mode"],
        next_n=workload.get("next_n") if workload["phase"] == "decode" else None,
        uniform_query_weight=workload["uniform_query_weight"],
    )


def _sampler_fields(options):
    """Return the SamplerTactic fields of a recorded sampler configuration."""
    return {name: value for name, value in options.items() if name != "backend"}


def _line(value):
    return json.dumps(value, separators=(", ", ": "))


def _inherit(block, template, name):
    """Store a stage block as its template plus overrides when it has every field."""
    if template is None or not block.keys() >= template.keys():
        return block
    overrides = {
        k: v for k, v in block.items() if k not in template or template[k] != v
    }
    return {"_template": name, **overrides}


def _template_name(key, stage):
    """Template for one architecture, phase and stage block, e.g. sm100f.decode.k1_sample."""
    return f"{key['arch'].replace('_', '')}.{key['phase']}.{stage}"


def _stage_templates(entries):
    """Choose one template per architecture, phase and stage block: the block that
    shortens the table most, or the most common block when none shortens it.
    """
    blocks = collections.defaultdict(list)
    for entry in entries:
        for tactic in entry["tactics"]:
            for stage in ("k1_sample", "k2_candidate"):
                if tactic.get(stage):
                    name = _template_name(entry["key"], stage)
                    blocks[name].append(tactic[stage])
    templates = {}
    for name, values in sorted(blocks.items()):
        serialized = [(_line(value), value) for value in values]
        unique = dict(serialized)
        counts = collections.Counter(text for text, _ in serialized)
        plain = sum(len(text) * count for text, count in counts.items())
        stored = {
            text: sum(
                count * len(_line(_inherit(unique[item], template, name)))
                for item, count in counts.items()
            )
            + len(text)
            for text, template in unique.items()
        }
        if min(stored.values()) < plain:
            best = min(unique, key=lambda text: (stored[text], text))
        else:
            best = min(unique, key=lambda text: (-counts[text], stored[text], text))
        templates[name] = unique[best]
    return templates


def _table_text(document):
    """Write stage templates and keep METADATA with its offer."""
    document = expand_templates(document)
    entries = []
    for entry in document["shortlists"]:
        tactics = []
        for tactic in entry["tactics"]:
            record = dict(tactic)
            if "k1_sample" in record:
                record["k1_sample"] = _sampler_fields(record["k1_sample"])
            for stage in ("k1_sample", "k2_candidate"):
                if stage in record:
                    record[stage] = dict(sorted(record[stage].items()))
            tactics.append(record)
        entries.append(dict(key=entry["key"], tactics=tactics))
    templates = _stage_templates(entries)
    items = []
    for entry in entries:
        tactics = []
        for tactic in entry["tactics"]:
            record = dict(tactic)
            for stage in ("k1_sample", "k2_candidate"):
                if record.get(stage):
                    name = _template_name(entry["key"], stage)
                    record[stage] = _inherit(record[stage], templates.get(name), name)
            tactics.append("    " + _line(record))
        items.append(
            '  {"key": '
            + _line(entry["key"])
            + ', "tactics": [\n'
            + ",\n".join(tactics)
            + "\n  ]}"
        )
    head = "{\n"
    if templates:
        rows = ",\n".join(f"  {_line(n)}: {_line(t)}" for n, t in templates.items())
        head += ' "templates": {\n' + rows + "\n },\n"
    return head + ' "shortlists": [\n' + ",\n".join(items) + "\n ]\n}\n"


def seed_shortlists(table, plan):
    """Build an unranked probe table for the plan's bands from a shortlist table.

    Each band keeps its offers in order, so tactic 0 stays the cold default; a band
    the table lacks starts from the tactics of the band it borrows. Autotune
    profiles each K1 pairing with the band's K2 and METADATA choices per shape, and
    rank rejects shapes over the D7 budget.
    """
    table = parse_shortlists(table)
    grouped = {}
    for workload in plan["cells"]:
        band = _band_key(workload)
        if band in grouped:
            continue
        # Table offers stay verbatim, duplicates included, so their ranks hold.
        grouped[band] = [dict(offer) for offer in shortlist(band, table, stored=True)]
    document = dict(
        shortlists=[
            dict(key=shortlist_key_dict(key), tactics=offers)
            for key, offers in sorted(grouped.items())
        ],
    )
    parse_shortlists(document)
    return document


def run_seed(args):
    if args.cell_table is None or args.tune_plan is None:
        raise ValueError("seed requires --cell-table and --tune-plan")
    destination = Path(args.out).resolve()
    if destination == args.cell_table.resolve():
        raise ValueError("seed requires a separate probe table output")
    document = seed_shortlists(_read_json(args.cell_table), _read_json(args.tune_plan))
    with atomic_output(destination) as stream:
        stream.write(_table_text(document))
    print(f"Wrote {len(document['shortlists'])} shortlist bands for measurement")


def _tuning_cell(workload):
    workload = normalize_workload(workload)
    return (
        workload["phase"],
        workload["arch"],
        workload["num_sms"],
        workload["num_heads"],
        workload["max_chunk_size"],
        workload["max_keys"],
        workload["top_k"],
        workload["math_mode"],
        workload.get("compression_ratio", 4),
        workload.get("next_n"),
        workload.get("page_size"),
        workload["uniform_query_weight"],
    )


def _receipt_cell(workload):
    phase = workload["phase"]
    rows = workload["batch"] * workload["query_rows"]
    # Older receipts stored the multiplier under the ABI flag's name.
    uniform_mode = workload.get("head_weights") == "uniform"
    uniform = workload.get("uniform_query_weight", uniform_mode)
    if "head_weights" in workload:
        if isinstance(uniform, bool) and uniform != uniform_mode:
            raise ValueError("receipt head_weights conflicts with uniform_query_weight")
        uniform = uniform_mode
    return dict(
        uniform_query_weight=uniform,
        phase=phase,
        arch=workload["arch"],
        num_sms=workload["num_sms"],
        num_heads=workload["heads"],
        max_chunk_size=rows,
        max_keys=workload["capacity"],
        top_k=workload["top_k"],
        math_mode=workload["math_mode"],
        compression_ratio=workload["compression_ratio"],
        next_n=workload["query_rows"] if phase == "decode" else None,
        page_size=workload["page_size"],
    )


def rank_shortlists(seed, plan, paths, *, table_sha256, autotune_l2="hot"):
    """Aggregate measured exact-shape winners and near ties by band."""
    from datetime import date

    # Uniform receipts index the merged ABI-specific and promoted generic offers.
    table = parse_shortlists(seed)
    offers = {key: shortlist(key, table) for key in table}
    cells = {_tuning_cell(cell): cell for cell in plan["cells"]}
    if len(cells) != len(plan["cells"]):
        raise ValueError("duplicate exact workloads in tuner plan")
    exceptions = {}
    for approval in plan.get("d7_exceptions", ()):
        cell = _tuning_cell(approval["workload"])
        if cell not in cells or not approval.get("human_quote", "").strip():
            raise ValueError("D7 exception must name a workload and quote the human")
        date.fromisoformat(approval["date"])
        exceptions[cell] = approval

    wins = collections.defaultdict(collections.Counter)
    coverage = collections.defaultdict(collections.Counter)
    completed = {}
    source = None
    for path in paths:
        receipt = _read_json(path)
        if receipt.get("table_sha256") != table_sha256:
            raise ValueError(f"{path}: benchmark used a different shortlist table")
        if receipt.get("status") != "pass":
            raise ValueError(f"{path}: a passing all-row oracle is required")
        incoming = tuple(
            receipt["source"].get(name)
            for name in ("commit", "diff_sha256", "script_sha256")
        )
        if not all(incoming) or (source is not None and source != incoming):
            raise ValueError(f"{path}: incompatible source for this tuner run")
        source = incoming
        workload = _receipt_cell(receipt["workload"])
        cell = _tuning_cell(workload)
        if cell not in cells or cell in completed:
            raise ValueError(f"{path}: unexpected or duplicate tuning workload {cell}")
        key = _band_key(workload)
        arm = receipt["arms"]["Tuned"]
        profile = arm["autotune_profiling"]
        cold = autotune_l2 == "cold"
        if profile.get("cold_l2", cold) != cold or any(
            trial["cold_l2"] != cold for trial in profile["profiles"]
        ):
            raise ValueError(f"{path}: expected {autotune_l2}-L2 autotune ranking")
        seconds = profile["profiling_seconds"]
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError(f"{path}: invalid autotune profiling time")
        winner = arm["tactic"]
        times = {
            trial["tactic"]: trial["chain_ms"]
            for trial in profile["profiles"]
            if trial["chain_ms"] is not None
        }
        if profile["profiles"] and winner not in times:
            raise ValueError(
                f"{path}: no successful profiling time for the selected offer"
            )
        close = [winner]
        if times:
            limit = min(times.values()) * 1.01
            close = sorted(
                {index for index, ms in times.items() if ms <= limit} | {winner}
            )
        if not all(
            type(index) is int and 0 <= index < len(offers[key]) for index in close
        ):
            raise ValueError(f"{path}: reported tactic index is outside the seed band")
        wins[key][winner] += 1
        coverage[key].update(close)
        completed[cell] = dict(
            workload=cells[cell],
            key=shortlist_key_dict(key),
            source=receipt["source"],
            receipt=str(path),
            profiling_seconds=seconds,
            candidates_profiled=len(profile["profiles"]),
            autotune_l2=autotune_l2,
            profiling_protocol=[
                {
                    name: trial[name]
                    for name in ("tactic", "cold_l2", "cuda_graph", "repeat")
                }
                for trial in profile["profiles"]
            ],
            spill_warnings=receipt.get("spill_warnings"),
            selected=winner,
            near_ties=close,
            d7_pass=seconds < AUTOTUNE_PROFILE_BUDGET_S or cell in exceptions,
            exception=exceptions.get(cell),
        )

    missing = cells.keys() - completed.keys()
    if missing:
        raise ValueError(f"missing {len(missing)} exact-shape benchmark receipts")
    ranked = []
    for key, candidates in offers.items():
        if not coverage[key]:
            raise ValueError(f"missing measured offers for {key}")
        indices = sorted(
            coverage[key],
            key=lambda index: (-coverage[key][index], -wins[key][index], index),
        )
        ranked.append(
            dict(
                key=shortlist_key_dict(key),
                tactics=[candidates[index] for index in indices],
            )
        )
    return dict(shortlists=ranked), list(completed.values())


def _report_profile_sections(directory, cells):
    """Report tuning wall time separately for prefill and decode."""
    by_phase = collections.defaultdict(list)
    for cell in cells:
        by_phase[cell["workload"]["phase"]].append(cell)
    summary = {}
    for phase, rows in sorted(by_phase.items()):
        seconds = [row["profiling_seconds"] for row in rows]
        summary[phase] = dict(
            shapes=len(rows),
            profiled_shapes=sum(bool(row["candidates_profiled"]) for row in rows),
            median_seconds=statistics.median(seconds),
            max_seconds=max(seconds),
            max_tactic_trials=max(row["candidates_profiled"] for row in rows),
            over_budget=sum(s >= AUTOTUNE_PROFILE_BUDGET_S for s in seconds),
        )
    _write_json(summary, directory / "D7_BY_PHASE.json")


def run_rank(args):
    if args.cell_table is None or args.tune_plan is None or args.work_dir is None:
        raise ValueError("rank requires --cell-table, --tune-plan and --work-dir")
    raw = args.cell_table.read_bytes()
    directory = Path(args.work_dir)
    document, report = rank_shortlists(
        json.loads(raw),
        _read_json(args.tune_plan),
        sorted(directory.glob("cell-*.json")),
        table_sha256=hashlib.sha256(raw).hexdigest(),
        autotune_l2=args.autotune_l2,
    )
    _write_json(report, directory / "TUNER_REPORT.json")
    _report_profile_sections(directory, report)
    blocked = [row for row in report if not row["d7_pass"]]
    if blocked:
        raise ValueError(f"D7: {len(blocked)} exact workloads took at least 10 s")
    destination = Path(args.out).resolve()
    if destination.exists():
        original = parse_shortlists(_read_json(destination))
        merged = original | parse_shortlists(document)
        document = dict(
            shortlists=[
                dict(key=shortlist_key_dict(key), tactics=list(offers))
                for key, offers in sorted(merged.items())
            ]
        )
    text = _table_text(document)
    if parse_shortlists(json.loads(text)) != parse_shortlists(document):
        raise ValueError("formatted shortlist changed serving coverage or tactics")
    with atomic_output(destination) as stream:
        stream.write(text)
    print(f"Wrote {len(document['shortlists'])} shortlist bands")


def report_autotune_time(directory):
    directory = Path(directory)
    cells = []
    for path in sorted(directory.glob("cell-*.json")):
        receipt = _read_json(path)
        profile = receipt["arms"]["Tuned"]["autotune_profiling"]
        seconds = profile["profiling_seconds"]
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError(f"{path}: invalid autotune profiling time")
        cells.append(
            dict(
                workload=receipt["workload"],
                profiling_seconds=seconds,
                candidates_profiled=len(profile["profiles"]),
                under_budget=seconds < AUTOTUNE_PROFILE_BUDGET_S,
                receipt=path.name,
            )
        )
    if not cells:
        raise ValueError(f"{directory}: no cell-*.json chain receipts")
    path = directory / "AUTOTUNE_TIME.json"
    _write_json(cells, path)
    _report_profile_sections(directory, cells)
    over_budget = sum(not row["under_budget"] for row in cells)
    print(
        f"{len(cells)} autotune workloads, {over_budget} took at least 10 s. "
        f"See {path}."
    )


def prune_shortlists(document, plan):
    """Remove approved offers by exact band/index, preserving every other offer."""
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_shortlists import (
        chain_product,
    )

    result = json.loads(json.dumps(document))
    expanded = expand_templates(document)
    seen = set()
    for removal in plan["remove"]:
        key = removal["key"]
        identity = json.dumps(key, sort_keys=True)
        if identity in seen:
            raise ValueError("duplicate prune band")
        seen.add(identity)
        index = next(
            (i for i, row in enumerate(result["shortlists"]) if row["key"] == key), None
        )
        if index is None:
            raise ValueError("unknown prune band")
        offers = result["shortlists"][index]["tactics"]
        indices = set(removal["indices"])
        if (
            not indices
            or 0 in indices
            or any(type(i) is not int or not 0 <= i < len(offers) for i in indices)
        ):
            raise ValueError(
                "prune indices must name alternatives and preserve the incumbent"
            )
        for i in indices:
            offer = expanded["shortlists"][index]["tactics"][i]
            for stage, fields in removal["match"].items():
                if any(offer.get(stage, {}).get(k) != v for k, v in fields.items()):
                    raise ValueError("prune offer does not match the approved fields")

        def matches(offer):
            return all(
                all(offer.get(stage, {}).get(k) == v for k, v in fields.items())
                for stage, fields in removal["match"].items()
            )

        original = expanded["shortlists"][index]["tactics"]
        if indices != {i for i, offer in enumerate(original) if matches(offer)}:
            raise ValueError(
                "prune indices must cover the approved sampler alternative"
            )
        wanted = [offer for offer in chain_product(original) if not matches(offer)]
        kept = [offer for i, offer in enumerate(offers) if i not in indices]
        # Preserve the served order, including the table's implicit K1 x K2 pairs.
        for count in range(len(wanted) - len(kept) + 1):
            proposed = kept + wanted[len(kept) : len(kept) + count]
            expanded_proposed = expand_templates(
                dict(
                    templates=document.get("templates", {}),
                    shortlists=[dict(key=key, tactics=proposed)],
                )
            )["shortlists"][0]["tactics"]
            if list(chain_product(expanded_proposed)) == wanted:
                break
        else:
            raise ValueError("cannot preserve the remaining offer sequence")
        result["shortlists"][index]["tactics"] = proposed
    parse_shortlists(result)
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Build shortlists and config tables from existing tuning records."
    )
    ap.add_argument(
        "step",
        choices=(
            "shortlist",
            "aot",
            "write-concrete-cells",
            "report-autotune-time",
            "seed",
            "rank",
            "format",
            "prune",
        ),
    )
    ap.add_argument("--work-dir", help="record and table directory")
    ap.add_argument("--tune-plan", type=Path, help="Exact workloads to tune")
    ap.add_argument(
        "--autotune-l2",
        choices=("hot", "cold"),
        default="hot",
        help="Expected L2 policy of benchmark receipts for rank (default: hot).",
    )
    ap.add_argument(
        "--cell-table", type=Path, help="Draft input table for a cell append"
    )
    ap.add_argument("--cell-result", type=Path, help="Benchmark cell exploration JSON")
    ap.add_argument(
        "--prune-plan",
        type=Path,
        help="Exact table digest, band keys and offer indices to remove",
    )
    ap.add_argument(
        "--append-plan",
        type=Path,
        help="List of {result, arm, promote} appends measured against --cell-table",
    )
    ap.add_argument(
        "--package-cells",
        action="store_true",
        help="Install generated serving cells in --out",
    )
    ap.add_argument("--cell-arm", help="Exploration arm label, such as B")
    ap.add_argument(
        "--max-aa-pct",
        type=float,
        help="Explicit inclusive A/A limit for cell promotion; default is below 0.5%%.",
    )
    ap.add_argument(
        "--promote",
        action="append",
        default=[],
        metavar="STAGE.FIELD",
        help="Store an explored resolved field on the appended tactic",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Show the cell append without writing the table",
    )
    ap.add_argument(
        "--out",
        default=os.path.join(
            Path(__file__).resolve().parents[5],
            "flashinfer/experimental/attn_scores/prims_ts/prims_ts_attn_score_configs.json",
        ),
    )
    ap.add_argument(
        "--aot-specs", type=Path, help="With aot, write the compile fixture inventory"
    )
    ap.add_argument(
        "--aot-build-jobs",
        type=int,
        help="With aot, compile the regenerated CPU fixtures using this many workers",
    )
    ap.add_argument(
        "--aot-build-report",
        type=Path,
        help="Checkpoint fixture results and resume on the same source and inventory",
    )
    ap.add_argument(
        "--aot-mode",
        choices=("representative",),
        default="representative",
        help="Regenerate legal serving and retained launch fixtures",
    )
    ap.add_argument(
        "--metric",
        choices=("k1", "k2"),
        default="k2",
        help="Rank isolated K1 or K2 sweep records",
    )
    ap.add_argument("--top", type=int, default=3)
    ap.add_argument("--max-loss", type=float, default=0.02)
    ap.add_argument("--gpu-arch", help="architecture of the imported records")
    a = ap.parse_args(argv)
    if a.max_aa_pct is not None and a.step != "write-concrete-cells":
        ap.error("--max-aa-pct requires write-concrete-cells")
    if a.aot_build_report is not None and (a.step != "aot" or a.aot_build_jobs is None):
        ap.error("--aot-build-report requires aot with --aot-build-jobs")
    if (
        a.step not in ("seed", "rank", "format", "prune")
        and (
            a.cell_table
            or a.cell_result
            or a.append_plan
            or a.cell_arm
            or a.promote
            or a.dry_run
        )
        and (
            a.step != "write-concrete-cells"
            or not (a.cell_table and (a.cell_result or a.append_plan))
        )
    ):
        ap.error(
            "shortlist promotion requires --cell-table and --cell-result "
            "or --append-plan"
        )
    if a.work_dir is None and (
        a.step in ("shortlist", "report-autotune-time")
        or (a.step == "write-concrete-cells" and not a.dry_run)
    ):
        ap.error(f"{a.step} requires --work-dir")
    if a.step in ("seed", "rank"):
        try:
            (run_seed if a.step == "seed" else run_rank)(a)
        except ValueError as error:
            ap.error(str(error))
    elif a.step == "prune":
        if not a.cell_table or not a.prune_plan:
            ap.error("prune requires --cell-table and --prune-plan")
        raw = a.cell_table.read_bytes()
        plan = _read_json(a.prune_plan)
        if plan.get("complete") is not True:
            ap.error("prune plan is incomplete or has unqualified controls")
        if plan.get("table_sha256") != hashlib.sha256(raw).hexdigest():
            ap.error("prune plan names a different input table")
        try:
            result = prune_shortlists(json.loads(raw), plan)
        except (ValueError, KeyError, TypeError) as error:
            ap.error(str(error))
        Path(a.out).write_text(_table_text(result))
        print(
            f"Pruned {sum(len(v['indices']) for v in plan['remove'])} alternatives from {len(plan['remove'])} bands"
        )
    elif a.step == "format":
        if a.cell_table is None:
            ap.error("format requires --cell-table")
        try:
            document = _read_json(a.cell_table)
            parse_shortlists(document)
        except ValueError as error:
            ap.error(str(error))
        Path(a.out).write_text(_table_text(document))
    elif a.step == "report-autotune-time":
        report_autotune_time(a.work_dir)
    elif a.step == "write-concrete-cells":
        if a.cell_table is None or bool(a.cell_result) == bool(a.append_plan):
            ap.error(
                "write-concrete-cells requires --cell-table and one of --cell-result or --append-plan"
            )
        if a.append_plan and (a.cell_arm or a.promote):
            ap.error("--append-plan stores arm and promote in each entry")
        raw = a.cell_table.read_bytes()
        table = expand_templates(json.loads(raw))
        entries = (
            _read_json(a.append_plan)
            if a.append_plan
            else [dict(result=str(a.cell_result), arm=a.cell_arm, promote=a.promote)]
        )
        if not isinstance(entries, list) or not entries:
            ap.error("--append-plan must contain a nonempty list")
        for entry in entries:
            if not isinstance(entry, dict) or not isinstance(entry.get("result"), str):
                ap.error("each append entry requires a result path")
            result = _read_json(entry["result"])
            receipt = result.get("cell_exploration", result)
            if receipt.get("table_sha256") != hashlib.sha256(raw).hexdigest():
                ap.error("the benchmark explored a different input table")
            try:
                key, index, config, kernel_names = append_cell_offer(
                    table,
                    result,
                    arm=entry.get("arm"),
                    promotions=entry.get("promote", ()),
                    dry_run=a.dry_run,
                    max_aa_pct=a.max_aa_pct,
                )
                parse_shortlists(table)
            except ValueError as error:
                ap.error(str(error))
            print(
                json.dumps(
                    dict(
                        key=key, tactic=index, config=config, kernel_names=kernel_names
                    ),
                    sort_keys=True,
                )
            )
        if a.dry_run:
            return
        formatted = _table_text(table)
        output = Path(a.work_dir)
        output.mkdir(parents=True, exist_ok=True)
        (output / "SHORTLISTS.json").write_text(formatted)
        if a.package_cells:
            Path(a.out).write_text(formatted)

        print(f"Wrote {len(table['shortlists'])} attention-score cells")
    elif a.step == "aot":
        from flashinfer.experimental.attn_scores.prims_ts.attn_score_aot import (
            format_inventory,
            regenerate_inventory,
        )
        from flashinfer.experimental.attn_scores.prims_ts.attn_score_config import (
            AttnScoreArchitectures,
        )

        if a.gpu_arch not in AttnScoreArchitectures.targets:
            ap.error("aot requires --gpu-arch and --aot-mode representative")
        if a.aot_specs is None and a.aot_build_jobs is None:
            ap.error("aot requires --aot-specs, --aot-build-jobs or both")
        document = regenerate_inventory()
        if a.aot_specs is not None:
            a.aot_specs.write_text(format_inventory(document))
        count = len(document["cell_specs"])
        print(f"{count} CPU compile fixtures resolved", flush=True)
        if a.aot_build_jobs is not None:
            if a.aot_build_jobs < 1:
                ap.error("--aot-build-jobs must be positive")
            from flashinfer.experimental.attn_scores.prims_ts.tools.aot_fixtures import (
                build_inventory,
            )

            build_inventory(document, a.aot_build_jobs, report_path=a.aot_build_report)
    elif a.step == "shortlist":
        run_shortlist(a)


if __name__ == "__main__":
    main()
