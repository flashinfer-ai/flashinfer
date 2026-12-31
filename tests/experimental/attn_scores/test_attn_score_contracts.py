# Copyright (c) 2026 by FlashInfer team.
# Licensed under the Apache License, Version 2.0.
"""Contracts that wrong indices alone would not reveal.

CPU tests check the shipped shortlist table and the human-operated tools:
- the table loads;
- every shape inside the binding envelope binds every offer without a miss;
- each sampler family binds where the tables offer it;
- the tuner round-trips the table and inventories its offers;
- the bench previews a cell.

GPU tests check compile reuse, the bench CLIs, and that the kernels the CPU
preview names are the ones the public wrapper launches.
"""

import hashlib
import json
import os
import shlex
import subprocess
import sys
import weakref
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch

from tests.experimental.attn_scores.attn_score_reference import (
    check_decode,
    decode_case,
    requires_packaged_shortlist,
    requires_sm100f,
)

# NOTE: Keep this test file lean. Add a test or parameter combination only when it
# covers a meaningful failure that existing cases would miss. Use the simplest setup and
# assertion that expose the failure. Keep temporary repros, diagnostic checks, and
# exploratory sweeps local.

REPO = Path(__file__).resolve().parents[3]
TOOLS = REPO / "flashinfer" / "experimental" / "attn_scores" / "prims_ts" / "tools"
PACKAGED = (
    REPO
    / "flashinfer"
    / "experimental"
    / "attn_scores"
    / "prims_ts"
    / "prims_ts_attn_score_configs.json"
)
ARCH = "sm_100f"
gpu = requires_sm100f
# A plain pipeline K1 sampler. K1 overrides apply on top of the served packaged
# tactic, so reset every public sampler field to its default and set only the
# fields a test is about. tma_gather is not a cell tactic field.
PIPELINE_K1_DEFAULTS = {
    "implementation": "pipeline",
    "mode": "auto",
    "proposal": "reference",
    **dict.fromkeys(("allow_serial_accumulator", "row_aligned"), "false"),
    "score_tile_extrema": "false",
    **dict.fromkeys(
        (
            "cta_shards",
            "ctas_per_sm",
            "gather_bytes",
            "gather_completion",
            "gather_lookahead",
            "gather_warps",
            "kv_per_work_item",
            "num_epi_wg",
            "num_kv_stages",
            "num_q_stages",
            "num_umma_stages",
            "pdl_prologue",
            "pdl_trigger",
            "proposal_cluster_size",
            "proposal_ctas",
            "proposal_warps",
            "relu_alu_count",
            "relu_alu_period",
            "samples_per_stage",
            "sched_mode",
            "shared_sample_bounds",
            "stage_unroll",
            "tile_kv",
            "tile_q",
        ),
        "null",
    ),
}


def pipeline_k1(**fields):
    """``--config`` flags for a default pipeline sampler with ``fields`` set."""
    values = PIPELINE_K1_DEFAULTS | fields
    return " ".join(f"--config k1.{name}={value}" for name, value in values.items())


def run_tool(script, *args, env=None, returncode=0):
    result = subprocess.run(
        [sys.executable, str(TOOLS / script), *map(str, args)],
        capture_output=True,
        text=True,
        cwd=REPO,
        env={"PYTHONPATH": str(REPO), **os.environ, **(env or {})},
        timeout=600,
    )
    assert result.returncode == returncode, (
        result.stdout[-2000:] + result.stderr[-4000:]
    )
    return result.stdout


@pytest.fixture(scope="module")
def serving_table():
    return json.loads(PACKAGED.read_text())


# CPU: shipped table and binding envelope


L0_KEYS = [
    # (heads, compressed keys, rows, next_n): decode B128 Q1/Q5 and prefill Q256.
    *[(h, 32768, 128 * n, n) for h in (4, 8, 32, 64) for n in (1, 5)],
    *[(h, 32768, 256, None) for h in (4, 8, 32, 64)],
]


@pytest.fixture(scope="module")
def parsed_shortlists(serving_table):
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_shortlists import (
        parse_shortlists,
    )

    return parse_shortlists(serving_table)


@pytest.mark.parametrize(("heads", "keys", "rows", "next_n"), L0_KEYS)
def test_packaged_table_has_offers_for_every_l0_cell(
    parsed_shortlists, heads, keys, rows, next_n
):
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_shortlists import (
        serving_key,
    )

    key = serving_key(
        ARCH,
        heads,
        128,
        keys,
        rows=rows,
        sms=148,
        next_n=next_n,
        top_k=512,
        math_mode="relu_fast",
    )
    assert parsed_shortlists.get(key), key


def test_untuned_arch_uses_planner():
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_shortlists import (
        serving_key,
        shortlist,
    )

    for next_n in (None, 1):
        key = serving_key(
            "sm_107a",
            8,
            128,
            32768,
            rows=8,
            sms=148,
            top_k=512,
            math_mode="relu_fast",
            next_n=next_n,
            allow_outside=True,
        )
        assert shortlist(key) == ()


def test_probe_table_is_scoped_to_tuning(parsed_shortlists):
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_shortlists import (
        shortlist,
        use_probe_table,
    )

    key = next(iter(parsed_shortlists))
    original = shortlist(key, stored=True)
    probe = ({"route": "auto"}, {"route": "sampled"})
    with (
        pytest.raises(RuntimeError, match="failed probe"),
        use_probe_table({key: probe}),
    ):
        assert shortlist(key, stored=True) is probe
        assert shortlist(key, parsed_shortlists, stored=True) == original
        raise RuntimeError("failed probe")
    assert shortlist(key, stored=True) == original


def test_partial_sampler_rejects_overlapping_draws():
    """A partial-width K1 stage binds alone; unrolling it would overlap draws."""
    flags = shlex.split(
        "--num-heads 8 --batch 8 --query-rows 1 --kv-len 32768 --page-size 64 "
        "--top-k 512 --math-mode relu_fast "
        + pipeline_k1(
            tile_kv=128,
            samples_per_stage=32,
            allow_serial_accumulator="true",
            stage_unroll="1,2",
        )
    )
    stdout = run_tool(
        "bench_prims_ts_attn_score.py", "--preview-shape-cells", PACKAGED, *flags
    )
    result = json.loads(stdout)
    arms = [offer for offer in result["candidates"] if "arm" in offer]
    assert [offer["arm"] for offer in arms] == ["A"], result["rejected"]
    [rejected] = [offer for offer in result["rejected"] if "arm" in offer]
    assert rejected["arm"] == "B" and "stage_unroll" in rejected["ineligible"]


def test_reference_sampler_rejects_inherited_tactic():
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_config import (
        TacticRejected,
    )
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_tactics import (
        use_tactic,
    )
    from flashinfer.experimental.attn_scores.prims_ts.sample.attn_score_tactics import (
        SamplerTactic,
    )

    with (
        use_tactic(sampler=SamplerTactic()),
        pytest.raises(TacticRejected, match="explicit sampler"),
        use_tactic(reference_sampler=True),
    ):
        pass


def test_cold_offers_survive_binding():
    for next_n in (1, None):
        result = preview(
            PACKAGED, rows=128, keys=32768, heads=8, next_n=next_n, autotune=True
        )
        assert 0 in {candidate["tactic"] for candidate in result["candidates"]}, result[
            "rejected"
        ]


def test_matching_decode_fields_keep_default_sharding_with_sampler_override():
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_config import (
        AttnScoreArchitectures,
    )
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_plans import (
        bind_decode_cell_tactic,
        decode_shape,
        pool_pages,
        resolve_decode_offer,
    )

    shape = decode_shape(
        AttnScoreArchitectures.targets["sm_103a"],
        rows=8,
        keys=131072,
        heads=8,
        next_n=1,
        page_size=64,
        top_k=512,
        math_mode="relu_fast",
        compression_ratio=4,
    )
    pages = pool_pages(shape)
    incumbent = resolve_decode_offer(shape, num_pages=pages)
    assert incumbent.k2.cta_shards is not None
    sampler = {"k1_sample": {"proposal": "reference"}}
    expected, _ = bind_decode_cell_tactic(shape, sampler, incumbent, num_pages=pages)
    assert expected.sampler != incumbent.sampler
    stored = dict(
        sampler,
        k2_candidate=dict(
            tile_kv=incumbent.k2.tile_kv, store_warpgroup=incumbent.k2.has_store_wg
        ),
    )
    actual, _ = bind_decode_cell_tactic(shape, stored, incumbent, num_pages=pages)
    assert actual == expected


def test_legacy_table_layout_is_rejected():
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_shortlists import (
        parse_shortlists,
    )

    with pytest.raises(ValueError, match="unsupported shortlist fields.*configs"):
        parse_shortlists({"schema_version": 3, "configs": []})


def test_mixed_relu_mask_keeps_packed_head_pairs():
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_config import (
        TacticRejected,
        validate_relu_alu_mask,
    )

    for count, period in ((0, 0), (2, 4), (2, 6), (4, 8), (4, 32)):
        validate_relu_alu_mask(count, period)
    for count, period in ((1, 4), (2, 3), (6, 4), (0, 4)):
        with pytest.raises(TacticRejected, match="head pairs"):
            validate_relu_alu_mask(count, period)
    for count, period, slot_period in ((2, 4, 2), (2, 6, 3), (4, 8, 4)):
        validate_relu_alu_mask(count, period, slot_period)
    validate_relu_alu_mask(2, 8, heads=32)
    for count, period, heads in ((2, 6, 8), (2, 8, 4)):
        with pytest.raises(TacticRejected, match="divide the head count"):
            validate_relu_alu_mask(count, period, heads=heads)
    for count, period, slot_period in (
        (2, 4, -2),
        (2, 4, 1),
        (2, 4, 2.0),
        (0, 0, 2),
    ):
        with pytest.raises(TacticRejected, match="slot period"):
            validate_relu_alu_mask(count, period, slot_period)
    for count, period in ((1, 4), (2, 3)):
        with pytest.raises(TacticRejected, match="head pairs"):
            validate_relu_alu_mask(count, period, 2)


@pytest.mark.parametrize(
    ("flags", "expected"),
    [
        pytest.param(
            "--preset prefill --num-heads 8 --query-rows 256 --kv-len 8192 "
            "--config k2.math_registers=96 --config k2.weight_in_smem=true",
            {
                "k2.math_registers": ["112", "96", "*"],
                "k2.weight_in_smem": ["false", "true", "*"],
            },
            id="prefill-register-and-weight-overrides",
        ),
        pytest.param(
            "--preset decode --num-heads 4 --query-rows 5 --batch 1 --page-size 64 "
            "--kv-len 131072 --math-mode relu_fast --kv-per-work-item 512 "
            "--config k2.tile_kv=128 --config k2.relu_alu_count=2 "
            "--config k2.relu_alu_period=4",
            {
                "schedule.kv_per_work_item": ["512", "512"],
                "k2.tile_kv": ["128", "128"],
                "k2.relu_alu_count": ["0", "2", "*"],
                "k2.relu_alu_period": ["0", "4", "*"],
            },
            id="decode-mixed-relu-work-item",
        ),
    ],
)
def test_bench_list_config_honors_overrides(flags, expected):
    stdout = run_tool(
        "bench_prims_ts_attn_score.py",
        *shlex.split(flags),
        "--list-config",
        env={"CUDA_VISIBLE_DEVICES": ""},
    )
    fields = {
        parts[0]: parts[2:] for parts in map(str.split, stdout.splitlines()) if parts
    }
    assert {name: fields[name] for name in expected} == expected


@pytest.mark.parametrize(
    ("field", "message"),
    [
        ("positional", "named fields"),
        ("page_size", "unknown shortlist key fields.*page_size"),
        ("top_k", "unknown shortlist key fields.*top_k"),
        ("missing", "missing shortlist key fields.*num_heads"),
        ("gather_depth", "gather_depth was removed; use num_kv_stages"),
        ("backend", "unknown k1_sample fields.*backend"),
        ("k2", "unknown k2_candidate fields.*padded_mma_n"),
        (
            "inline_balanced",
            r"use top-level inline_meta=false.*k2_candidate\.inline_balanced",
        ),
        ("sampler", "not tactic blocks; use k1_sample and k2_candidate"),
        ("invalid_template", "unknown shortlist template"),
        ("missing_template", "unknown shortlist template 'k1'"),
        ("template_cycle", "shortlist template cycle: k1 -> k1"),
    ],
)
def test_table_rejects_legacy_or_nonserving_fields(serving_table, field, message):
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_shortlists import (
        parse_shortlists,
    )

    key = dict(
        next(
            row["key"]
            for row in serving_table["shortlists"]
            if row["key"]["phase"] == "decode"
        )
    )
    offer = {"route": "auto"}
    if field == "positional":
        key = list(key.values())
    elif field == "missing":
        del key["num_heads"]
    elif field in ("page_size", "top_k"):
        key[field] = 64
    elif field in ("k2", "sampler"):
        offer[field if field == "sampler" else "k2_candidate"] = {"padded_mma_n": 128}
    elif field == "inline_balanced":
        offer["k2_candidate"] = {field: False}
    elif "template" in field:
        offer["k1_sample"] = {"_template": [] if field == "invalid_template" else "k1"}
    else:
        offer["k1_sample"] = {field: 2}
    table = {"shortlists": [{"key": key, "tactics": [offer]}]}
    if field == "template_cycle":
        table["templates"] = {"k1": {"_template": "k1"}}
    with pytest.raises(ValueError, match=message):
        parse_shortlists(table)


def envelope_cells():
    """A covering set of the binding envelope: every heads x next_n x TopK pairing,
    with batch, context and page size cycled through their boundary values."""
    batches, keys, pages = (1, 37, 148, 256), (1024, 8192, 32768, 262144), (32, 64, 128)
    cells, i = [], 0
    for heads in (4, 8, 32, 64):
        for top_k in (512, 1024, 2048):
            for next_n in (1, 5, 8):
                cell = (batches[i % 4], keys[i % 4], pages[i % 3])
                cells.append(("decode", heads, top_k, next_n, *cell, "relu_fast"))
                i += 1
            # Causal prefill rows never exceed the keys they attend to.
            for rows, k in (
                (1, keys[i % 4]),
                (256, 8192),
                (8192, max(8192, keys[(i + 1) % 4])),
            ):
                cells.append(
                    ("prefill", heads, top_k, None, rows, k, None, "relu_fast")
                )
                i += 1
    cells.extend(
        [
            ("decode", 4, 512, 5, 1, 131072, 64, "native_fp16"),
            ("decode", 32, 512, 5, 1, 131072, 64, "native_fp16"),
            ("prefill", 4, 512, None, 8192, 32768, None, "native_fp16"),
        ]
    )
    return cells


def preview(path, *, page_size=64, top_k=512, compression_ratio=1, **cell):
    from flashinfer.experimental.attn_scores.prims_ts.tools.tune_prims_ts_attn_score import (
        preview_cell,
    )

    cell = (
        dict(next_n=None, autotune=False, math_mode="relu_fast", out_dtype="fp32")
        | cell
    )
    return preview_cell(
        path,
        arch_name=ARCH,
        dim=128,
        page_size=page_size,
        top_k=top_k,
        compression_ratio=compression_ratio,
        in_dtype="fp8",
        **cell,
    )


@pytest.mark.parametrize(
    ("phase", "heads", "top_k", "next_n", "size", "keys", "page", "math_mode"),
    envelope_cells(),
)
def test_every_envelope_shape_binds_every_offer(
    phase, heads, top_k, next_n, size, keys, page, math_mode
):
    """No miss path: every envelope shape has a legal plan, and a binder bug in
    any offer fails instead of hiding as an ineligible offer."""
    fp16 = math_mode == "native_fp16"
    result = preview(
        PACKAGED,
        rows=size * next_n if phase == "decode" else size,
        keys=keys,
        heads=heads,
        next_n=next_n,
        page_size=page or 64,
        top_k=top_k,
        math_mode=math_mode,
        out_dtype="fp16" if fp16 else "fp32",
        compression_ratio=4 if fp16 and heads == 4 else 1,
        uniform_query_weight=fp16 and heads == 4,
        autotune=True,
    )
    assert result["cpu_preview"] and result["candidates"], result["rejected"]


@pytest.mark.parametrize(
    ("next_n", "families"), [(1, ("pipeline", "max_ctas")), (5, ("max_ctas",))]
)
def test_each_sampler_family_binds(next_n, families):
    """A family whose every offer is rejected would vanish from tuning silently."""
    arms = {name: {"k1": {"implementation": name}} for name in families}
    # Larger batches rank a 16-byte gather first, which pipeline sampling rejects.
    result = preview(
        PACKAGED,
        rows=next_n,
        keys=32768,
        heads=32,
        next_n=next_n,
        autotune=True,
        config_offers=arms,
    )
    assert {c.get("arm") for c in result["candidates"]} >= set(arms), result


def test_regular_metadata_keeps_static_k2_shards():
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_config import (
        AttnScoreArchitectures,
    )
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_plans import (
        decode_shape,
        pool_pages,
        table_decode_offers,
    )

    shape = decode_shape(
        AttnScoreArchitectures.targets["sm_103a"],
        rows=80,
        keys=32768,
        heads=8,
        next_n=5,
        page_size=64,
        top_k=512,
        math_mode="relu_fast",
        compression_ratio=4,
    )
    inline, regular = list(
        table_decode_offers(shape, num_pages=pool_pages(shape), alternates=True)
    )
    assert (inline[1].metadata, regular[1].metadata) == ("none", "regular")
    assert inline[1].k2.cta_shards
    assert regular[1] == replace(inline[1], metadata="regular")
    assert regular[2].kv_per_work_item == inline[2].kv_per_work_item


def test_regular_metadata_keeps_nonsharded_inline_k2_geometry():
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_config import (
        AttnScoreArchitectures,
    )
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_plans import (
        bind_decode_cell_tactic,
        decode_shape,
        pool_pages,
        resolve_decode_offer,
    )

    shape = decode_shape(
        AttnScoreArchitectures.targets["sm_103a"],
        rows=1,
        keys=8192,
        heads=8,
        next_n=1,
        page_size=64,
        top_k=512,
        math_mode="relu_fast",
        compression_ratio=4,
    )
    pages = pool_pages(shape)
    incumbent = resolve_decode_offer(shape, num_pages=pages)
    record = dict(route="auto", k2_candidate=dict(tile_kv=incumbent.k2.tile_kv))
    inline, _ = bind_decode_cell_tactic(shape, record, incumbent, num_pages=pages)
    regular, plan = bind_decode_cell_tactic(
        shape, dict(record, inline_meta=False), incumbent, num_pages=pages
    )
    assert inline == incumbent
    assert inline.metadata == "none" and inline.k2.inline_balanced
    assert inline.k2.cta_shards is None
    assert regular == replace(
        inline, metadata="regular", k2=replace(inline.k2, inline_balanced=False)
    )
    assert plan.metadata_mode == "regular"


def test_decode_preview_shares_serving_band_across_page_sizes_and_top_k():
    cell = dict(rows=8, keys=8192, heads=64, next_n=1, compression_ratio=4)
    small = preview(PACKAGED, **cell, page_size=32, top_k=512)
    large = preview(PACKAGED, **cell, page_size=128, top_k=2048)
    assert small["key"] == large["key"]
    assert small["candidates"] and large["candidates"]


def test_preview_stores_decode_metadata_at_offer_level(tmp_path):
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_shortlists import (
        serving_key,
    )
    from flashinfer.experimental.attn_scores.prims_ts.tools.tune_prims_ts_attn_score import (
        append_cell_offer,
    )

    key = serving_key(
        ARCH, 8, 128, 8192, rows=1, sms=148, top_k=512, math_mode="relu_fast", next_n=1
    )
    tactics = [{"route": "auto"}]
    table = {"shortlists": [{"key": asdict(key), "tactics": tactics}]}
    path = tmp_path / "shortlists.json"
    path.write_text(json.dumps(table))
    result = preview(
        path,
        rows=1,
        keys=8192,
        heads=8,
        next_n=1,
        compression_ratio=4,
        config_offers={"B": {"k2": {"inline_balanced": False}}},
    )
    [inline, regular] = result["candidates"]
    assert inline["kernel_names"]["K2"] != regular["kernel_names"]["K2"]
    assert "METADATA" in regular["kernel_names"]
    _, index, stored, _ = append_cell_offer(table, result, arm="B", dry_run=True)
    assert index == 1 and tactics[-1] == stored == {
        "route": "sampled",
        "inline_meta": False,
    }


def test_prefill_preview_rejects_illegal_offer_and_accepts_joint_fallback(tmp_path):
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_shortlists import (
        serving_key,
    )

    key = serving_key(
        ARCH, 8, 128, 32768, rows=256, sms=148, top_k=512, math_mode="relu_fast"
    )
    table = tmp_path / "shortlists.json"
    offers = [
        {"route": "sampled", "k1_sample": {"implementation": "max_ctas"}},
        {"route": "sampled", "k1_sample": {"num_kv_stages": 3}},
    ]
    table.write_text(
        json.dumps({"shortlists": [{"key": asdict(key), "tactics": offers}]})
    )
    result = preview(
        table, rows=256, keys=32768, heads=8, compression_ratio=4, autotune=True
    )
    [candidate] = result["candidates"]
    [rejected] = result["rejected"]
    assert (candidate["tactic"], candidate["route"]) == (1, "sampled")
    assert rejected["tactic"] == 0
    assert "does not bind" in rejected["ineligible"]


def test_prefill_alu_relu_keeps_incumbent_drain_geometry():
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_config import (
        AttnScoreArchitectures,
    )
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_plans import (
        prefill_binding_for,
        prefill_mixed_incumbent,
        resolve_prefill_plan,
    )

    binding = prefill_binding_for(
        AttnScoreArchitectures.targets["sm_103a"],
        heads=32,
        rows=8192,
        keys=131072,
        top_k=512,
        math_mode="relu_fast",
        compression_ratio=4,
    )
    fields = dict(
        epi_wg_kv=1,
        epi_wg_q=4,
        skip_popc=True,
        store_warpgroup=False,
        tile_kv=128,
        tile_q=8,
        tmem_ld_wait="eager",
    )
    ratio = dict(relu_alu_count=2, relu_alu_period=16)
    fma = resolve_prefill_plan(binding, records=({"k2_candidate": fields},))
    mixed = resolve_prefill_plan(binding, records=({"k2_candidate": fields | ratio},))

    assert fma.k2.tmem_ld_width == 32
    assert mixed.k2 == replace(fma.k2, **ratio)
    assert mixed.plan == replace(fma.plan, tactic=replace(fma.plan.tactic, **ratio))
    incumbent, plan = binding.incumbent
    assert (
        prefill_mixed_incumbent(
            mixed.k2, incumbent, mixed.plan.kv_per_work_item, plan.kv_per_work_item
        )
        is mixed.k2
    )


def test_tuner_round_trips_the_packaged_table(tmp_path):
    output = tmp_path / "shortlists.json"
    run_tool(
        "tune_prims_ts_attn_score.py",
        "format",
        "--cell-table",
        PACKAGED,
        "--out",
        output,
    )
    assert output.read_text() == PACKAGED.read_text()


@pytest.mark.parametrize(
    "override, field",
    [
        ({"next_n": 2}, "next_n"),
        ({"max_chunk_size": 16}, "max_chunk_size"),
        ({"page_size": None}, "page_size"),
        ({"page_size": 0}, "page_size"),
        ({"uniform_query_weight": "false"}, "uniform_query_weight"),
    ],
)
def test_seed_rejects_inconsistent_decode_geometry(tmp_path, capsys, override, field):
    from flashinfer.experimental.attn_scores.prims_ts.tools.tune_prims_ts_attn_score import (
        main,
    )

    cell = dict(
        phase="decode",
        arch=ARCH,
        num_sms=148,
        num_heads=8,
        batch=8,
        query_rows=1,
        max_chunk_size=8,
        max_keys=32768,
        top_k=512,
        math_mode="relu_fast",
    )
    plan = tmp_path / "plan.json"
    output = tmp_path / "probe.json"
    plan.write_text(json.dumps({"cells": [cell | override]}))
    flags = ["--cell-table", PACKAGED, "--tune-plan", plan, "--out", output]
    with pytest.raises(SystemExit) as error:
        main(["seed", *map(str, flags)])
    assert error.value.code == 2 and field in capsys.readouterr().err
    assert not output.exists()


def test_seeded_band_serves_every_k1_k2_pairing(tmp_path):
    """Seeding keeps a band's offers; serving adds each K1 x K2 pairing they lack."""
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_shortlists import (
        expand_templates,
        parse_shortlists,
        serving_key,
        shortlist,
    )

    band = dict(rows=8, sms=148, top_k=512, math_mode="relu_fast", next_n=1)
    serving = serving_key(ARCH, 8, 128, 32768, **band)
    key = asdict(serving)
    k1 = [{"implementation": "pipeline"}, {"implementation": "max_ctas"}]
    k1 += [{"implementation": "max_ctas", "proposal": "parallel_histogram"}]
    k2 = [
        {"k2_candidate": {"tile_kv": 128}},
        {"k2_candidate": {"tile_kv": 256}},
        {"k2_candidate": {"kv_per_work_item": 512}},
        {"k2_candidate": {"tile_kv": 256}, "inline_meta": False},
    ]
    tactics = [{"route": "auto"}, *({"route": "sampled", "k1_sample": a} for a in k1)]
    tactics[2:2] = [tactics[1]]  # Duplicates stay, so later ranks hold.
    tactics += [dict(route="auto", **b) for b in k2]
    other = dict(key=asdict(replace(serving, num_heads=4)), tactics=[{"route": "auto"}])
    table = {"shortlists": [{"key": key, "tactics": tactics}, other]}
    cell = dict(phase="decode", arch=ARCH, num_sms=148, num_heads=8, next_n=1)
    cell |= dict(max_keys=32768, max_chunk_size=8, top_k=512, math_mode="relu_fast")
    paths = [tmp_path / f"{name}.json" for name in ("table", "plan", "seed")]
    for path, body in zip(paths[:2], (table, {"cells": [cell]}), strict=True):
        path.write_text(json.dumps(body))
    # Publishing through another name for the input must preserve the serving table.
    os.link(paths[0], paths[2])
    flags = ["--cell-table", paths[0], "--tune-plan", paths[1], "--out", paths[2]]
    run_tool("tune_prims_ts_attn_score.py", "seed", *flags)
    assert json.loads(paths[0].read_text()) == table
    seeded = json.loads(paths[2].read_text())
    [band] = expand_templates(seeded)["shortlists"]
    assert band["tactics"] == tactics
    # The only K1 x K2 pairings the band lacks are each sampler with each K2 block.
    crossed = [dict(route="sampled", k1_sample=a, **b) for a in k1 for b in k2]
    served = shortlist(serving, parse_shortlists(seeded))
    assert list(served) == tactics + crossed


@pytest.mark.parametrize(
    ("orders", "message"), [(["AB"], "both AB and BA"), (["AB", "BA"], "finite A/A")]
)
def test_cell_offer_export_requires_both_orders_and_aa(
    tmp_path, capsys, orders, message
):
    """A measured offer needs AB and BA timings and a finite A/A spread."""
    from flashinfer.experimental.attn_scores.prims_ts.tools.tune_prims_ts_attn_score import (
        main,
    )

    table, receipt = tmp_path / "table.json", tmp_path / "receipt.json"
    table.write_bytes(PACKAGED.read_bytes())
    digest = hashlib.sha256(table.read_bytes()).hexdigest()
    receipt.write_text(
        json.dumps(
            dict(
                status="complete",
                cell_exploration=dict(key={}, candidates=[], table_sha256=digest),
                timing_orders=dict.fromkeys(orders, {}),
                aa_floor_pct=None,
            )
        )
    )
    output = tmp_path / "out"
    argv = ["write-concrete-cells", "--cell-table", table, "--cell-arm", "A"]
    argv += ["--cell-result", receipt, "--work-dir", output]
    with pytest.raises(SystemExit) as caught:
        main(list(map(str, argv)))
    assert caught.value.code == 2 and message in capsys.readouterr().err
    assert table.read_bytes() == PACKAGED.read_bytes()
    assert not output.exists()


def test_ranker_requires_complete_passing_receipts(tmp_path, capsys):
    from flashinfer.experimental.attn_scores.prims_ts.tools.tune_prims_ts_attn_score import (
        main,
    )

    cell = dict(
        phase="decode",
        arch="sm_103a",
        num_sms=148,
        num_heads=8,
        max_chunk_size=32,
        max_keys=32768,
        top_k=512,
        math_mode="relu_fast",
        next_n=1,
        compression_ratio=4,
    )
    table, plan, output = (
        tmp_path / f"{name}.json" for name in ("table", "plan", "out")
    )
    # The plan omits the default page size. The benchmark records its resolved value.
    plan.write_text(json.dumps({"cells": [cell]}))
    flags = ["--cell-table", PACKAGED, "--tune-plan", plan, "--out", table]
    main(["seed", *map(str, flags)])
    paths = ("--cell-table", table, "--tune-plan", plan, "--work-dir", tmp_path)
    argv = ["rank", *map(str, paths), "--out", str(output)]
    with pytest.raises(SystemExit) as missing:
        main(argv)
    assert (
        missing.value.code == 2 and "missing 1 exact-shape" in capsys.readouterr().err
    )
    receipt = dict(
        table_sha256=hashlib.sha256(table.read_bytes()).hexdigest(),
        status="failed",
        source=dict(commit="commit", diff_sha256="diff", script_sha256="script"),
        workload=dict(
            phase="decode",
            arch="sm_103a",
            num_sms=148,
            heads=8,
            batch=32,
            query_rows=1,
            capacity=32768,
            top_k=512,
            math_mode="relu_fast",
            compression_ratio=4,
            page_size=64,
        ),
        arms={
            "Tuned": dict(
                tactic=1,
                autotune_profiling=dict(
                    profiling_seconds=0.01,
                    profiles=[
                        dict(
                            tactic=1,
                            chain_ms=0.1,
                            cold_l2=True,
                            cuda_graph=True,
                            repeat=10,
                        )
                    ],
                ),
            )
        },
    )
    path = tmp_path / "cell-0000.json"
    path.write_text(json.dumps(receipt))
    with pytest.raises(SystemExit) as failed:
        main(argv)
    assert (
        failed.value.code == 2 and "passing all-row oracle" in capsys.readouterr().err
    )
    path.write_text(json.dumps(receipt | {"status": "pass"}))
    with pytest.raises(SystemExit) as wrong_policy:
        main(argv)
    assert (
        wrong_policy.value.code == 2
        and "expected hot-L2 autotune ranking" in capsys.readouterr().err
    )
    # Preserve an unrelated band, and distinguish the two offered ranks
    # without depending on the winner of a live timing run.
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_shortlists import (
        expand_templates,
    )

    [seed] = expand_templates(json.loads(table.read_text()))["shortlists"]
    other = dict(key=seed["key"] | {"num_heads": 4}, tactics=[{"route": "auto"}])
    output.write_text(json.dumps({"shortlists": [other]}))
    trials = receipt["arms"]["Tuned"]["autotune_profiling"]["profiles"]
    trials.append(trials[0] | {"tactic": 0})
    path.write_text(json.dumps(receipt | {"status": "pass"}))
    main([*argv, "--autotune-l2", "cold"])
    bands = expand_templates(json.loads(output.read_text()))["shortlists"]
    assert other in bands
    [ranked] = [band for band in bands if band["key"] == seed["key"]]
    assert ranked["tactics"] == seed["tactics"][:2][::-1]
    [report] = json.loads((tmp_path / "TUNER_REPORT.json").read_text())
    assert report["autotune_l2"] == "cold"
    assert report["candidates_profiled"] == len(report["profiling_protocol"]) == 2
    for policy in report["profiling_protocol"]:
        assert policy["cold_l2"] is True and policy["cuda_graph"] is True
        assert type(policy["repeat"]) is int and policy["repeat"] > 0


@requires_packaged_shortlist
def test_tuner_profiles_unstored_pairing(tmp_path):
    """Probe with two stored pairings. The cross pairs get indices 2 and 3."""
    cell = dict(
        phase="decode",
        arch="sm_%d%da" % torch.cuda.get_device_capability(),
        num_sms=torch.cuda.get_device_properties(0).multi_processor_count,
        num_heads=8,
        batch=8,
        query_rows=1,
        max_chunk_size=8,
        max_keys=16384,
        top_k=512,
        math_mode="relu_fast",
        compression_ratio=1,
    )
    plan, probe = tmp_path / "plan.json", tmp_path / "probe.json"
    plan.write_text(json.dumps({"cells": [cell]}))
    run_tool(
        "tune_prims_ts_attn_score.py",
        "seed",
        "--cell-table",
        PACKAGED,
        "--tune-plan",
        plan,
        "--out",
        probe,
    )
    seed = json.loads(probe.read_text())
    [band] = seed["shortlists"]
    band["tactics"] = [
        dict(
            route="sampled",
            k1_sample=dict(implementation=kind, proposal="reference"),
            k2_candidate=dict(tile_kv=128),
        )
        for kind in ("max_ctas", "pipeline")
    ]
    band["tactics"][1]["inline_meta"] = False
    probe.write_text(json.dumps(seed))
    run_tool(
        "bench_prims_ts_attn_score.py",
        "--kernel=chain",
        "--autotune",
        "--tune-plan",
        plan,
        "--probe-table",
        probe,
        *shlex.split(SMOKE_TIMING),
        "--output",
        tmp_path,
    )
    result = json.loads((tmp_path / "cell-0000.json").read_text())
    assert result["status"] == "pass"
    trials = result["arms"]["Tuned"]["autotune_profiling"]["profiles"]
    assert {2, 3} & {row["tactic"] for row in trials if row["chain_ms"] is not None}


def test_tuner_inventories_every_packaged_offer(tmp_path, serving_table):
    inventory = tmp_path / "aot_specs.json"
    flags = shlex.split("aot --gpu-arch sm_103a --aot-mode representative")
    run_tool("tune_prims_ts_attn_score.py", *flags, "--aot-specs", inventory)
    inventory = json.loads(inventory.read_text())
    expected = {
        (target, tuple(sorted(cell["key"].items())), index)
        for target in ("sm_100a", "sm_103a")
        for cell in serving_table["shortlists"]
        for index in range(len(cell["tactics"]))
    }
    witnessed = {
        (fixture["target"], tuple(sorted(fixture["cell"].items())), index)
        for fixture in inventory["cell_specs"]
        for index in fixture["tactics"]
    }
    # The inventory also witnesses the K1 x K2 pairings that bind.
    assert expected <= witnessed and len(witnessed) > len(expected)


@gpu
def test_uniform_weight_math_contract():
    from flashinfer import FP8MQATopKWrapper, FP8PagedMQATopKWrapper
    from flashinfer.experimental.attn_scores.kernels.selective_topk.api import (
        ThrowawayTopK,
    )
    from tests.experimental.attn_scores.attn_score_reference import prefill_case

    case = prefill_case(128, 2048, 4)
    paged = decode_case([2048], 1, 4, page_size=64, max_keys=2048)
    options = dict(
        num_heads=4,
        max_context_length=2048,
        max_batch_size=1,
        device="cuda",
        uniform_query_weight=True,
        math_mode="relu_fast",
        top_k=512,
    )
    pre = FP8MQATopKWrapper(backend="primsts", max_chunk_size=case.rows, **options)
    pre.plan(case.qo_indptr, case.kv_indptr, num_query_rows=case.rows)
    dec = FP8PagedMQATopKWrapper(page_size=64, max_chunk_size=1, **options)
    dec.plan(paged.seq_lens, paged.block_table, next_n=1)
    ends = case.visible(2048).int().cuda()
    starts = torch.zeros_like(ends)

    def cutedsl(w, mode="relu_fast"):
        # CuTeDSL validates the scalar before rejecting scalar-mode execution.
        ThrowawayTopK(
            case.q,
            case.keys,
            w,
            starts,
            ends,
            k_scale=case.key_scales,
            backend="cutedsl",
            math_mode=mode,
            uniform_query_weight=True,
            top_k=512,
        )

    for w in (2**-149, -(2**-149), 2**-126, -(2**-126), float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finite|2\\*\\*-125"):
            cutedsl(w)
        with pytest.raises(ValueError, match="finite|2\\*\\*-125"):
            pre.run(case.q, w, case.keys, k_scale=case.key_scales)
        with pytest.raises(ValueError, match="finite|2\\*\\*-125"):
            dec.run(paged.q, w, paged.pool)
    with pytest.raises(ValueError, match="requires PrimsTS"):
        cutedsl(2**-149, "relu_strict")
    for w in (0.0, 2**-125, -(2**-125)):
        with pytest.raises(ValueError, match="requires PrimsTS"):
            cutedsl(w)
        pre.run(case.q, w, case.keys, k_scale=case.key_scales)
        assert pre.error.item() == pre.repair_error.item() == 0
        paged.weights.fill_(w)
        check_decode(dec.run(paged.q, w, paged.pool), paged, 512)


def test_bench_previews_a_cell_on_cpu(tmp_path):
    """The preview writes its receipt once and never replaces an existing one."""
    output = tmp_path / "preview.json"
    flags = shlex.split(
        "--num-heads 8 --batch 8 --query-rows 1 --kv-len 32768 --page-size 64 "
        f"--top-k 512 --math-mode relu_fast --no-autotune --output {output}"
    )
    command = ("bench_prims_ts_attn_score.py", "--preview-shape-cells", PACKAGED)
    stdout = run_tool(*command, *flags)
    assert json.loads(stdout)["candidates"]
    receipt = output.read_text()
    assert json.loads(receipt) == json.loads(stdout)
    run_tool(*command, *flags, returncode=2)
    assert list(tmp_path.iterdir()) == [output] and output.read_text() == receipt


@pytest.mark.parametrize(
    ("flags", "message"),
    [
        ("--num-heads 8 --kv-len 8192 --max-kv-len 4096", "max-kv-len"),
        ("--num-heads 8 --config k2.not_a_field=1", "unknown field"),
        ("--num-heads 8 --uniform-query-weight 0.25", "head-weights"),
        ("", "supply --num-heads"),
    ],
)
def test_bench_cli_rejects_invalid_inputs(capsys, flags, message):
    from flashinfer.experimental.attn_scores.prims_ts.tools.bench_prims_ts_attn_score import (
        main,
    )

    with pytest.raises(SystemExit) as caught:
        main(["--preset", "decode", "--list-config", *shlex.split(flags)])
    error = capsys.readouterr().err
    assert caught.value.code == 2 and message in error and "Traceback" not in error


# GPU: compile reuse and bench CLI


def decode_wrapper(heads, max_keys, max_batch, next_n=1):
    from flashinfer import FP8PagedMQATopKWrapper

    return FP8PagedMQATopKWrapper(
        num_heads=heads,
        max_context_length=max_keys,
        max_chunk_size=max_batch * next_n,
        max_batch_size=max_batch,
        device="cuda",
        page_size=64,
    )


@gpu
def test_new_plan_sizes_and_wrappers_compile_nothing(monkeypatch):
    """Batch sizes, lengths and wrapper lifetimes share JIT for one tactic and ABI."""
    from flashinfer.jit import MissingJITCacheError

    # Even the smallest batch needs a full grid of 512-key units to keep
    # the planner's scale interleaving unchanged across these batch sizes.
    max_keys = 24576
    first = decode_case(
        [16000, 300, 0, 9000, max_keys, 1, 5000, 12000],
        1,
        8,
        page_size=64,
        max_keys=max_keys,
    )
    wrapper = decode_wrapper(8, max_keys, max_batch=8)
    wrapper.plan(first.seq_lens, first.block_table)
    check_decode(wrapper.run(first.q, first.weights, first.pool), first, 512)

    monkeypatch.setenv("FLASHINFER_DISABLE_JIT", "1")

    def check_reuse(wrapper, case):
        wrapper.plan(case.seq_lens, case.block_table)
        try:
            output = wrapper.run(case.q, case.weights, case.pool)
        except MissingJITCacheError as error:
            module = error.spec.name if error.spec is not None else str(error)
            raise AssertionError(
                f"Batch {case.seq_lens.numel()} required a new compile for {module}"
            ) from error
        check_decode(output, case, 512)

    # These batches share the same tactic, including its scale-load schedule.
    for lengths in ([7000, 12, 16384, 4096, 999], [1, 2, 3, 512, 513, 0]):
        batch = len(lengths)
        case = replace(
            first,
            q=first.q[:batch],
            weights=first.weights[:batch],
            seq_lens=torch.tensor(
                lengths, device=first.seq_lens.device, dtype=torch.int32
            ),
            block_table=first.block_table[:batch].flip(1).contiguous(),
        )
        check_reuse(wrapper, case)
    again = decode_wrapper(8, max_keys, max_batch=8)
    check_reuse(again, first)


# A public decode run checked against the reference; exit status 0 means it passed.
DECODE_PROBE = """
from tests.experimental.attn_scores.attn_score_reference import check_decode, decode_case
from tests.experimental.attn_scores.test_attn_score_contracts import decode_wrapper

case = decode_case([16000, 300, 0, 9000], 1, 8, page_size=64, max_keys=16384)
wrapper = decode_wrapper(8, 16384, max_batch=4)
wrapper.plan(case.seq_lens, case.block_table)
check_decode(wrapper.run(case.q, case.weights, case.pool), case, 512)
"""

D16_DECODE_PROBE = """
import torch
from flashinfer import FP8PagedMQATopKWrapper

wrapper = FP8PagedMQATopKWrapper(
    max_context_length=8192,
    max_chunk_size=10,
    max_batch_size=2,
    device="cuda",
    num_heads=8,
    page_size=32,
    math_mode="native_fp16",
    acc_dtype=torch.float16,
    weights_dtype=torch.float16,
    logits_dtype=torch.float16,
)
lengths = torch.full((2,), 8192, device="cuda", dtype=torch.int32)
table = torch.zeros((2, 256), device="cuda", dtype=torch.int32)
table[0, 16:32] = 1
table[1, 32:48] = 1
pool = torch.zeros((2, 32, 1, 132), device="cuda", dtype=torch.uint8)
pages = pool.view(2, -1)
pages[:, : 32 * 128].view(torch.float8_e4m3fn).fill_(2)
scales = pages[:, 32 * 128 :].view(torch.float32)
scales[0].fill_(0.25)
scales[1].fill_(0.5)
q = torch.full((2, 5, 8, 128), 448.0, device="cuda").to(torch.float8_e4m3fn)
weights = torch.full((2, 5, 8), 1 / 128, device="cuda", dtype=torch.float16)
wrapper.plan(lengths, table, next_n=5)
actual = wrapper.run(q, weights, pool)
expected = torch.arange(512, device="cuda", dtype=torch.int32)[None, None, :]
expected = (
    expected
    + torch.tensor([512, 1024], device="cuda", dtype=torch.int32)[:, None, None]
)
assert torch.equal(actual.view(2, 5, 512).sort().values, expected.expand(-1, 5, -1))
"""


@gpu
@pytest.mark.parametrize(
    "probe",
    [
        pytest.param(DECODE_PROBE, id="fp32"),
        pytest.param(D16_DECODE_PROBE, id="fp16"),
    ],
)
def test_jit_cache_fills_once_across_processes_and_serves_read_only(tmp_path, probe):
    """Concurrent cold processes build each kernel once; a read-only cache serves hits."""
    from collections import Counter

    env = {
        **os.environ,
        "PYTHONPATH": str(REPO),
        "FLASHINFER_WORKSPACE_BASE": str(tmp_path),
        "FLASHINFER_JIT_BUILD_LOG": str(tmp_path / "builds.jsonl"),
    }
    env.pop("FLASHINFER_DISABLE_JIT", None)
    env.pop("FLASHINFER_CUTE_DSL_DISABLE_CACHE", None)

    def run_probes(count, **extra):
        probes = []
        try:
            for _ in range(count):
                process = subprocess.Popen(
                    [sys.executable, "-c", probe],
                    cwd=REPO,
                    env={**env, **extra},
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
                probes.append(process)
            for process in probes:
                output, _ = process.communicate(timeout=1800)
                assert process.returncode == 0, output[-4000:]
        finally:
            for process in probes:
                if process.poll() is None:
                    process.kill()
                    process.communicate()

    run_probes(3)
    builds = Counter(
        record["name"]
        for line in (tmp_path / "builds.jsonl").read_text().splitlines()
        if (record := json.loads(line))["toolchain"] == "cute_dsl"
    )
    assert builds and set(builds.values()) == {1}, builds

    (cache,) = tmp_path.glob(".cache/flashinfer/*/*/cached_ops")
    paths = [cache, *cache.rglob("*")]

    def snapshot():
        return {path: (path.stat().st_mtime_ns, path.stat().st_size) for path in paths}

    before = snapshot()
    try:
        for path in paths:
            path.chmod(0o555 if path.is_dir() else 0o444)
        run_probes(1, FLASHINFER_DISABLE_JIT="1")
        # Root ignores file modes; a cache hit must still add or change nothing here.
        assert sorted(cache.rglob("*")) == sorted(paths[1:]) and snapshot() == before
    finally:
        for path in paths:
            path.chmod(0o755 if path.is_dir() else 0o644)


# Event timing requires a clock sample, collected every 100 ms.
# Allow several 100 ms clock samples per block, including on busy CI hosts.
SMOKE_TIMING = "--min-seconds=0.5 --warmup=0 --pause-seconds=0 --replay-batch=1 --activity-replays=1"


@gpu
@requires_packaged_shortlist
@pytest.mark.parametrize(
    ("phase", "rows", "proposal"),
    [
        pytest.param("prefill", 128, "reference", id="prefill-load"),
        pytest.param("prefill", 8192, "reference", id="prefill-mma"),
        pytest.param("decode", 1, "reference", id="decode-fused"),
        pytest.param("decode", 1, "standalone", id="decode-standalone"),
    ],
)
def test_sampler_cli_proves_each_proposal(tmp_path, phase, rows, proposal):
    """The bench proves a K1 override before and after timing, and across replay.

    K4 can repair TopK even if the proposal was wrong, so prefill also checks
    the fixed draws and thresholds against an independent sampler.
    """
    pytest.importorskip("cupti.cupti")
    output = tmp_path / "sample.json"
    gather = "--config k1.tma_gather=true" if phase == "decode" else ""
    flags = shlex.split(
        f"--kernel sample --preset {phase} --num-heads 8 --query-rows {rows} "
        "--kv-len 8192 --top-k 512 --compression-ratio 4 --seed 7 --no-autotune "
        f"{pipeline_k1(proposal=proposal)} {gather} "
        f"{SMOKE_TIMING} --output {output}"
    )
    run_tool("bench_prims_ts_attn_score.py", *flags)
    result = json.loads(output.read_text())
    assert result["status"] == "pass" and not result["skipped"]
    [before] = result["correctness"]["before"]["A"]
    assert before["ok"] and before["timed_threshold_bits_equal"], before
    assert result["correctness"]["after"]["A"]["ok"]
    if phase == "prefill":
        assert before["draw_reference"] != "none", before


@gpu
@pytest.mark.parametrize("phase", ["decode", "prefill"])
def test_bench_chain_cli_reports_a_passing_cell(tmp_path, phase):
    batch, rows = (8, 1) if phase == "decode" else (1, 255)
    flags = shlex.split(
        f"--preset {phase} --kernel=chain --num-heads=8 --batch={batch} "
        f"--query-rows={rows} --kv-len=8192 --page-size=64 --math-mode=relu_fast "
        f"{SMOKE_TIMING}"
    )
    output = tmp_path / "chain.json"
    run_tool("bench_prims_ts_attn_score.py", *flags, "--output", output)
    assert json.loads(output.read_text())["status"] == "pass"
    # A second process must find every stage it needs under the same keys.
    cached = tmp_path / "cached.json"
    env = {"FLASHINFER_DISABLE_JIT": "1"}
    run_tool("bench_prims_ts_attn_score.py", *flags, "--output", cached, env=env)
    assert json.loads(cached.read_text())["status"] == "pass"


def run_natural_decode(tmp_path, *options):
    output = tmp_path / "decode_ab.json"
    flags = shlex.split(
        "--phase=decode --num-heads=8 --batch-size=8 --q=1 --keys=8192 "
        "--page-size=64 --top-k=512 --compression-ratio=4 --global-pooled --split-kv "
        "--b-config=inline_balanced=false --timing-protocol=natural "
        "--construction-order=a-first --min-seconds=0.5 --replay-batch=2 "
        "--settle-seconds=0 --pause-seconds=0"
    )
    bench = REPO / "benchmarks/bench_mqa_topk.py"
    run_tool(bench, *flags, *options, "--output", output)
    result = json.loads(output.read_text())
    assert result["status"] == "complete"
    return result["rows"][0]


@gpu
def test_api_bench_decode_ab_reports_success(tmp_path):
    row = run_natural_decode(tmp_path)
    assert row["routes"]["a"]["route"] == "native_paged_full_gvr2"
    assert row["routes"]["b"]["requested_config"] == {"inline_balanced": False}
    for role, check in row["correctness"]["after"].items():
        assert check["layer_checked"] == (role == "b")
        assert 0 <= check["batch_tie_rows"] <= check["rows"]


@gpu
def test_natural_decode_captures_each_tree_under_its_own_config(tmp_path):
    # Even the same checkout gets a fresh module namespace for each tree arm.
    row = run_natural_decode(tmp_path, "--a-tree", REPO, "--b-tree", REPO)
    assert row["routes"]["a"]["resolved_config"]["inline_balanced"] is True
    assert row["routes"]["b"]["resolved_config"]["inline_balanced"] is False
    for role in ("a", "b"):
        check = row["correctness"]["after"][role]
        assert 0 <= check["batch_tie_rows"] <= check["rows"]


@gpu
def test_decode_route_check_validates_layer_graph():
    """Decode route checking must validate the timed layer graph, not only replay()."""
    from flashinfer.experimental.attn_scores.prims_ts.tools.decode_benchmark_inputs import (
        build_decode_inputs,
        build_decode_public_route,
        check_decode_routes,
    )

    inputs = build_decode_inputs(
        batch=2,
        heads=8,
        original_tokens=4096,
        compression_ratio=4,
        page_size=64,
        top_k=512,
        seed=19,
        next_n=1,
    )
    route = build_decode_public_route(inputs, plan_autotune=False)
    assert route.layer_graph is not None
    check_decode_routes(inputs, {"b": route})

    bad_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(bad_graph):
        route.output.fill_(-1)
    with pytest.raises(AssertionError, match="layer"):
        check_decode_routes(inputs, {"b": replace(route, layer_graph=bad_graph)})
    with pytest.raises(AssertionError, match="timed batch"):
        check_decode_routes(inputs, {"b": route}, timed_graphs={"b": bad_graph})

    # A factory retaining its route can defer graph destruction into another capture.
    reference = weakref.ref(route)
    del route
    assert reference() is None


SAMPLER = "--kernel sample --config k1.implementation="
MULTI_GROUP_STORE = (
    "--preset decode --num-heads 4 --query-rows 5 --kv-len 262144 "
    "--compression-ratio 4 --config k2.warp_local_store=true "
    "--config k2.store_warps_q=2 --config k2.store_warps_kv=2 "
    "--config k2.kv_per_work_item=256"
)


@gpu
@requires_packaged_shortlist
@pytest.mark.parametrize(
    "flags",
    [
        f"--preset decode --query-rows 1 {SAMPLER}pipeline,max_ctas",
        f"--preset decode --query-rows 5 {SAMPLER}max_ctas",
        "--preset decode --query-rows 1 --kv-len 2048 --config k2.tile_kv=128",
        f"{MULTI_GROUP_STORE} --config k2.num_umma_stages=2 "
        "--config k2.early_store_reservation=false",
        "--preset prefill --query-rows 255 --config k2.tile_kv=128",
        # The autotuned public plan needs an H8-aligned Q capacity.
        "--preset prefill --num-heads 8 --query-rows 16 --config k2.tile_kv=128",
        "--preset prefill --num-heads 8 --query-rows 8192 --top-k 512 "
        "--config k2.rescale_q=true --config k2.cluster_q=4 --config k2.tmem_ld_width=32",
        # The resident drain must be recorded as offered, not retiled after selection.
        "--preset prefill --query-rows 1024 --kv-len 8192 --top-k 512 "
        "--config k2.rescale_q=true --config k2.ctas_per_sm=2",
    ],
)
def test_bench_explores_the_kernels_the_wrapper_launches(tmp_path, flags):
    """Each family's previewed K1 or K2 must be the one the public wrapper ran."""
    pytest.importorskip("cupti.cupti")
    output = tmp_path / "explore.json"
    flags = shlex.split(
        f"--batch 1 --num-heads 32 --kv-len 32768 {SMOKE_TIMING} "
        f"{flags} --output {output} --explore-shape-cells {PACKAGED}"
    )
    run_tool("bench_prims_ts_attn_score.py", *flags)
    result = json.loads(output.read_text())
    explored = result["cell_exploration"]
    passed = result["status"] in ("pass", "complete")
    assert passed and explored["candidates"], (
        explored["rejected"],
        result.get("skipped"),
    )
    assert not [c for c in explored["rejected"] if "differs" in c["ineligible"]]
    if "--kernel" in flags:
        assert result["time_graph"] == "sample"


@gpu
@requires_packaged_shortlist
def test_exported_k2_offer_keeps_the_measured_work_item(tmp_path):
    """Arms sharing one K2 symbol export the kv_per_work_item each one measured.

    A measured receipt exports only a timing win, so the export comes from the
    CPU preview of the same sweep through the tuner's dry run.
    """
    pytest.importorskip("cupti.cupti")
    measured, preview = tmp_path / "measured.json", tmp_path / "preview.json"
    # Both values differ from the derived default, so neither arm joins Dispatch.
    cell = shlex.split(
        "--preset prefill --batch 1 --num-heads 32 --query-rows 255 --kv-len 32768 "
        f"--gpu-arch {ARCH} --config k2.kv_per_work_item=1024,2048"
    )
    bench = "bench_prims_ts_attn_score.py"
    explore = ["--explore-shape-cells", PACKAGED, "--output", measured]
    run_tool(
        bench,
        *cell,
        *shlex.split(SMOKE_TIMING),
        *explore,
        env={"GIT_DIR": str(tmp_path / "missing.git")},
    )
    run_tool(bench, *cell, "--preview-shape-cells", PACKAGED, "--output", preview)
    receipt = json.loads(measured.read_text())
    assert receipt["status"] == "complete"
    assert receipt["source"]["commit"] is None
    assert receipt["source"]["dirty"] is None
    assert receipt["source"]["provenance_error"]
    for arm in ("A", "B"):
        stdout = run_tool(
            "tune_prims_ts_attn_score.py",
            "write-concrete-cells",
            "--cell-table",
            PACKAGED,
            "--cell-result",
            preview,
            "--cell-arm",
            arm,
            "--dry-run",
        )
        exported = json.loads(stdout)["config"]["k2_candidate"]
        report = receipt["arms"][arm]
        assert report["revision"] is None and report["dirty"] is None
        assert report["benchmark_sha256"] == receipt["source"]["script_sha256"]
        schedule = report["resolved_config"]["schedule"]
        assert exported["kv_per_work_item"] == schedule["kv_per_work_item"]


@pytest.mark.parametrize(
    "wrapper_name", ["FP8MQATopKWrapper", "FP8PagedMQATopKWrapper"]
)
def test_uniform_query_weight_requires_bool(wrapper_name):
    import flashinfer

    wrapper = getattr(flashinfer, wrapper_name)
    with pytest.raises(TypeError, match="uniform_query_weight must be bool"):
        wrapper(
            num_heads=8,
            max_context_length=32768,
            max_chunk_size=32,
            max_batch_size=1,
            device="cuda",
            uniform_query_weight=1,
        )


def test_qwen38_uniform_query_weight_resolution_and_conflicts():
    import flashinfer
    from flashinfer.experimental.attn_scores.indexer_config import (
        resolve_uniform_query_weight,
    )

    assert (
        resolve_uniform_query_weight(
            None, backend="primsts", model_config="Qwen3.8-Flash-Next"
        )
        is True
    )
    assert (
        resolve_uniform_query_weight(
            True, backend="primsts", model_config="Qwen3.8-Flash-Next"
        )
        is True
    )
    assert (
        resolve_uniform_query_weight(
            False, backend="primsts", model_config="Qwen3.8-Flash-Next"
        )
        is False
    )
    assert (
        resolve_uniform_query_weight(None, backend="primsts", model_config=None)
        is False
    )
    assert (
        resolve_uniform_query_weight(
            None, backend="cutedsl", model_config="Qwen3.8-Flash-Next"
        )
        is False
    )
    assert (
        resolve_uniform_query_weight(
            False, backend="cutedsl", model_config="Qwen3.8-Flash-Next"
        )
        is False
    )

    qwen_common = dict(
        num_heads=4,
        head_dim=128,
        top_k=512,
        compression_ratio=4,
        max_context_length=32768,
        max_chunk_size=64,
        max_batch_size=1,
        device="cuda",
        model_config="Qwen3.8-Flash-Next",
    )
    with pytest.raises(ValueError, match="requires backend='primsts'"):
        flashinfer.FP8MQATopKWrapper(
            backend="cutedsl", uniform_query_weight=True, **qwen_common
        )


def test_balanced_direct_publish_config_contracts():
    from flashinfer.experimental.attn_scores.prims_ts import (
        AttnScoreTactic,
        attn_score_prefill_binding as prefill_binding,
    )
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_config import (
        TacticRejected,
        attn_score_arch,
    )

    arch = attn_score_arch((10, 3))
    for heads, tile_q in ((8, 32), (32, 8), (64, 4)):
        tactic = AttnScoreTactic(
            sched_mode="balanced",
            tile_q=tile_q,
            tile_kv=128,
            num_q_stages=2,
            num_kv_stages=4,
            num_umma_stages=2,
            stage_unroll=4,
            tmem_ld_wait="chunk",
            tmem_ld_width=16 if heads == 8 else 32,
            relu_alu_count=2,
            relu_alu_period=heads,
            raster_q_streams=1,
            raster_direct_publish=True,
            raster_wide_tma=True,
            raster_parts=2,
        )
        cfg = prefill_binding.banked_raster_config(
            arch, heads, "relu_fast", True, tactic=tactic
        )
        assert cfg.banked_raster
        assert not cfg.uses_raster_exchange
        assert cfg.epi_stream_q == 1
        assert cfg.kv_page_rows == 128
        assert cfg.selector_kv_parts == 2
        assert cfg.num_count_segments == 8
        assert cfg.transpose_floats == 0

    for bad in (
        dict(raster_q_streams=3),
        dict(raster_parts=3),
        dict(raster_direct_publish=1),
        dict(raster_wide_tma=1),
    ):
        with pytest.raises(TacticRejected):
            tactic = AttnScoreTactic(sched_mode="balanced", tile_q=32, **bad)
            prefill_binding.banked_raster_config(
                arch, 8, "relu_fast", True, tactic=tactic
            )

    promoted = prefill_binding.balanced_direct_scorer(
        {"tile_q": 32, "sched_mode": "grid_stride", "skip_popc": True}
    )
    assert promoted == {
        "tile_q": 32,
        "sched_mode": "balanced",
        "raster_q_streams": 1,
        "raster_direct_publish": True,
        "raster_wide_tma": True,
        "raster_parts": 2,
    }

    # Packed FP16 raster requires 32 queries/math-WG (tile_q=128 at H=4) and 2 Q streams.
    ok_paired = prefill_binding.banked_raster_config(
        arch,
        4,
        "native_fp16",
        True,
        uniform_query_weight=True,
        tactic=AttnScoreTactic(
            sched_mode="balanced",
            tile_q=128,
            raster_q_streams=2,
            raster_direct_publish=False,
        ),
    )
    assert ok_paired.paired_raster and ok_paired.queries_per_epi_wg == 32
    for overrides, match in (
        (dict(tile_q=16, raster_q_streams=2), "32 queries per math warpgroup"),
        (dict(tile_q=32, raster_q_streams=2), "32 queries per math warpgroup"),
        (dict(tile_q=64, raster_q_streams=2), "32 queries per math warpgroup"),
        (dict(tile_q=128, raster_q_streams=1), "two Q streams"),
    ):
        with pytest.raises(TacticRejected, match=match):
            prefill_binding.banked_raster_config(
                arch,
                4,
                "native_fp16",
                True,
                uniform_query_weight=True,
                tactic=AttnScoreTactic(
                    sched_mode="balanced", raster_direct_publish=False, **overrides
                ),
            )

    # CodeRabbit #4: direct-publish balanced layouts require MMA N = queries_per_epi_wg * num_heads % 16 == 0.
    for heads, tile_q in ((4, 4), (4, 8), (8, 4)):
        for q_streams in (1, 2):
            with pytest.raises(TacticRejected):
                prefill_binding.banked_raster_config(
                    arch,
                    heads,
                    "relu_fast",
                    True,
                    tactic=AttnScoreTactic(
                        sched_mode="balanced",
                        tile_q=tile_q,
                        raster_q_streams=q_streams,
                        raster_direct_publish=True,
                        raster_wide_tma=True,
                        raster_parts=2,
                    ),
                )

    # AttnScoreTactic.key() and prefill_tuning_tactics distinguish all four raster_* fields.
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_tactics import (
        CandidatePlan,
    )

    base_tactic = AttnScoreTactic(sched_mode="balanced")
    variants = [
        base_tactic,
        *(
            AttnScoreTactic(sched_mode="balanced", **{field_name: value})
            for field_name, value in (
                ("raster_direct_publish", True),
                ("raster_parts", 2),
                ("raster_q_streams", 1),
                ("raster_wide_tma", True),
            )
        ),
    ]
    assert len({t.key() for t in variants}) == len(variants)
    plans = tuple(
        CandidatePlan(split_kv="auto", epi_wg_kv=1, tactic=t) for t in variants
    )
    assert len(prefill_binding.prefill_tuning_tactics(plans, 16)) == len(plans)


def test_banked_raster_caps_ctas_on_high_sm_count_devices():
    """High-SM-count devices use the largest CTA count that respects piece/bank limits."""
    from flashinfer.experimental.attn_scores.prims_ts import (
        attn_score_prefill_binding as prefill_binding,
    )
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_config import (
        TacticRejected,
        attn_score_arch,
    )

    arch = attn_score_arch((10, 3))
    cfg = prefill_binding.banked_raster_config(arch, 4, "relu_fast", True)
    for high_sms in (224, 256, 512):
        for max_banks in (None, 16):
            table = prefill_binding._banked_raster(
                cfg, 8192, 32768, high_sms, 4, max_num_banks=max_banks
            )
            active_ctas = len(table) - 1
            assert 1 <= active_ctas <= high_sms
            assert table[-1][0] == 64
            assert all(row[0] >= 0 for row in table[:-1])
            cuts = prefill_binding.raster_cuts(table)
            assert len(cuts) == 64
            assert all(
                1 <= len(tile_cuts) <= cfg.selector_kv_parts for tile_cuts in cuts
            )
            cap = prefill_binding.raster_capacity(cfg, 512)
            offsets = prefill_binding.raster_offsets(cfg, table, cap)
            assert len(offsets) == 64

    # Narrow bank budgets (< 2 pieces) still reject cleanly.
    for too_few in (3, 4):
        with pytest.raises(TacticRejected, match="max_num_banks"):
            prefill_binding._banked_raster(
                cfg, 8192, 32768, 224, 4, max_num_banks=too_few
            )

    # Automatic raster_offer requires full-device occupancy on SM100/SM103.
    assert prefill_binding.raster_offer(
        arch, 8, 256, 8192, 512, "relu_fast", 148, 4, True, False
    ) == (None, None, False)
    assert prefill_binding.raster_offer(
        arch, 4, 2048, 32768, 512, "relu_fast", 148, 1, True, False
    ) == (None, None, False)
    assert (
        prefill_binding.raster_offer(
            arch, 4, 8192, 32768, 512, "relu_fast", 148, 1, True, False
        )[0]
        is not None
    )


def test_decode_nonsharded_preserves_explicit_pipeline_overrides():
    """Non-sharded single-stream decode honors explicit pipeline/register overrides."""
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_config import (
        attn_score_arch,
    )
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_tactics import (
        AttnScoreTactic,
        use_tactic,
    )
    from flashinfer.experimental.attn_scores.selective_decode import (
        decode_candidate_plan,
    )

    arch = attn_score_arch((10, 3))
    override = AttnScoreTactic(
        epi_wg_kv=1,
        num_q_stages=1,
        num_kv_stages=4,
        tmem_ld_width=16,
        math_registers=112,
        weight_in_smem=True,
        _auto_shards=False,
    )
    with use_tactic(override):
        plan = decode_candidate_plan(
            compression_ratio=1,
            batch=8,
            num_heads=8,
            next_n=1,
            page_size=64,
            max_keys=8192,
            top_k=512,
            math_mode="relu_fast",
            num_sms=148,
            arch=arch,
            global_pooled=True,
            balanced_kv=True,
            l2_raster=False,
        )
    cfg = plan.kernel.cfg
    assert cfg.num_q_stages == 1
    assert cfg.num_kv_stages == 4
    assert cfg.tmem_ld_width == 16
    assert cfg.math_registers == 112
    assert cfg.weight_in_smem is True


def test_decode_tuning_pool_limit_non_shortlisted_and_high_memory(monkeypatch):
    """Non-shortlisted SM100-family probe offers and high-memory fraction bound both work."""
    from types import SimpleNamespace

    from flashinfer.experimental.attn_scores.paged_decode import _capacity_tuning_inputs
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_plans import (
        DecodeShape,
        table_decode_offers,
    )
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_shortlists import (
        serving_key,
        shortlist,
        use_probe_table,
    )

    non_shortlisted_arch = next(
        name
        for name in (
            __import__(
                "flashinfer.experimental.attn_scores.prims_ts.attn_score_config",
                fromlist=["AttnScoreArchitectures"],
            ).AttnScoreArchitectures.targets
        )
        if name not in ("sm_100f", "sm_103a")
    )
    key = serving_key(
        non_shortlisted_arch,
        8,
        128,
        1 << 20,
        rows=256,
        sms=224,
        top_k=512,
        math_mode="relu_fast",
        next_n=1,
    )
    assert shortlist(key) == ()
    shape = DecodeShape(
        arch=non_shortlisted_arch,
        num_sms=224,
        heads=8,
        head_dim=128,
        next_n=1,
        rows=256,
        keys=1 << 20,
        page_size=64,
        page_table_extent=(1 << 20) // 64,
        top_k=512,
        math_mode="relu_fast",
        compression_ratio=1,
        max_batch_size=256,
        max_chunk_size=256,
        l2_cache_bytes=128 << 20,
        global_pooled=True,
        balanced=True,
        l2_raster=False,
    )
    probe_offers = (
        {"route": "sampled", "k2_candidate": {"tile_kv": 128}},
        {"route": "sampled", "k2_candidate": {"tile_kv": 128}, "inline_meta": False},
    )
    import dataclasses

    with use_probe_table({key: probe_offers}):
        entries = list(table_decode_offers(shape, num_pages=4096, alternates=True))
        small_shape = dataclasses.replace(shape, rows=1)
        small_entries = list(
            table_decode_offers(small_shape, num_pages=16, alternates=True)
        )
    assert len(entries) >= 2
    assert len(small_entries) >= 2

    # High-memory GPU simulation (1 TiB total where 0.05 * total > needed).
    batch, keys, page = 256, 1 << 20, 64
    needed = batch * keys * 132
    total = 1 << 40
    allocated = 1 << 30
    fraction = min(1.0, 0.05, max(1e-4, (allocated + 0.5 * needed) / total))
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda dev=None: (total - allocated, total)
    )
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda dev=None: allocated)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda dev=None: allocated)
    monkeypatch.setattr(
        torch.cuda, "get_per_process_memory_fraction", lambda dev=None: fraction
    )
    fake_pages = torch.empty((1, page, 132), dtype=torch.uint8)
    fake_inputs = SimpleNamespace(
        weights=torch.ones(1),
        seq_lens=torch.full((batch,), 1024, dtype=torch.int32),
        block_table=torch.zeros((batch, keys // page), dtype=torch.int32),
        pages=fake_pages,
    )
    with pytest.raises(
        RuntimeError, match=rf"{needed} bytes.*batch={batch}.*max_keys={keys}"
    ):
        _capacity_tuning_inputs(fake_inputs, keys)


def test_non_shortlisted_fp16_decode_uses_planner_twin(monkeypatch):
    """Non-shortlisted SM10x targets return empty shortlist offers for FP16 decode
    and fall back to a planner-derived FP16 twin without weakening shortlisted checks."""
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_config import (
        AttnScoreArchitectures,
        AttnScoreConfig,
        TacticRejected,
    )
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_plans import (
        decode_shape,
        pool_pages,
        resolve_fp16_decode_planner_plan,
        table_decode_offers,
    )
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_shortlists import (
        serving_key,
        shortlist,
        use_probe_table,
    )

    arch = AttnScoreArchitectures.targets["sm_107a"]
    cases = [
        (2, 5, 8, 8192, 32, 512, 1, False, False),
        (2, 5, 4, 8192, 32, 1024, 1, False, False),
        (2, 5, 32, 8192, 32, 1024, 1, False, False),
        (2, 5, 8, 8192, 32, 2048, 1, False, False),
        (2, 5, 64, 8192, 32, 2048, 1, False, False),
        (2, 1, 4, 131072 + 64, 64, 512, 1, False, False),
        (32, 1, 4, 131072, 64, 512, 4, True, True),
        (1, 2, 4, 16384, 64, 512, 1, False, False),
    ]
    for batch, next_n, heads, keys, page, top_k, cr, uqw, unit_scale in cases:
        shape = decode_shape(
            arch,
            rows=batch * next_n,
            keys=keys,
            heads=heads,
            next_n=next_n,
            page_size=page,
            top_k=top_k,
            math_mode="native_fp16",
            compression_ratio=cr,
            uniform_query_weight=uqw,
        )
        pages = max(5, pool_pages(shape))
        assert (
            list(
                table_decode_offers(
                    shape,
                    num_pages=pages,
                    compression_ratio=cr,
                    alternates=True,
                    unit_scale=unit_scale,
                )
            )
            == []
        )
        plan = resolve_fp16_decode_planner_plan(
            shape,
            num_pages=pages,
            compression_ratio=cr,
            unit_scale=unit_scale,
        )
        assert plan.kernel.cfg.math_mode == "native_fp16"
        assert plan.kernel.cfg.rescale_q == (not unit_scale)
        assert plan.kernel.cfg.uniform_query_weight == uqw

    # When a probe table supplies a shortlist on sm_107a, table_decode_offers still
    # binds FP16 twins and still raises when no twin binds a non-empty shortlist.
    probe_shape = decode_shape(
        arch,
        rows=10,
        keys=8192,
        heads=8,
        next_n=5,
        page_size=32,
        top_k=512,
        math_mode="native_fp16",
        compression_ratio=1,
    )
    key = serving_key(
        arch.name,
        8,
        128,
        8192,
        rows=10,
        sms=arch.num_sms,
        top_k=512,
        math_mode="relu_fast",
        next_n=5,
    )
    assert shortlist(key) == ()
    probe_offers = ({"route": "sampled", "k2_candidate": {"tile_kv": 128}},)
    with use_probe_table({key: probe_offers}):
        entries = list(
            table_decode_offers(
                probe_shape, num_pages=pool_pages(probe_shape), alternates=True
            )
        )
        assert len(entries) >= 1
        assert entries[0][1].k2.math_mode == "native_fp16"

        def _reject_twin(self, *, unit_scale):
            raise TacticRejected("forced FP16 twin rejection")

        monkeypatch.setattr(AttnScoreConfig, "fp16_twin", _reject_twin)
        with pytest.raises(
            TacticRejected, match="no FP16 twin binds this paged shortlist"
        ):
            list(
                table_decode_offers(
                    probe_shape, num_pages=pool_pages(probe_shape), alternates=True
                )
            )


def test_bench_decode_audit_uses_whole_row_capacity():
    """Decode audit checks counts against whole-row capacity (args[-3]), not per-bank span (args[-2])."""
    from types import SimpleNamespace

    from flashinfer.experimental.attn_scores.prims_ts.tools.bench_prims_ts_attn_score import (
        SamplerInspection,
    )

    counts = torch.tensor([600, -1, 1600, 1700], dtype=torch.int32)
    queue = torch.zeros(8, dtype=torch.int32)
    # args[-3]=1600 (whole-row capacity), args[-2]=400 (per-bank span), args[-1]=512 (kv_per_work_item)
    k2_args = (
        None,
        None,
        None,
        None,
        None,
        counts,
        None,
        None,
        None,
        None,
        None,
        1,
        1,
        1600,
        400,
        512,
    )

    class _FakeInspection(SamplerInspection):
        @property
        def row_bounds(self):
            return (
                torch.zeros(4, dtype=torch.int32),
                torch.full((4,), 4096, dtype=torch.int32),
            )

    runner = object.__new__(_FakeInspection)
    runner.phase = "decode"
    runner.threshold_bits = lambda rows: torch.zeros(rows, dtype=torch.int32)
    runner.engine = SimpleNamespace(
        _reset=(None, None, None, None, None, queue),
        _stages=[("K2", lambda *a: None, k2_args)],
        _recovery=None,
        out=torch.empty((4, 512), dtype=torch.int32),
    )
    old_sync = torch.cuda.synchronize
    torch.cuda.synchronize = lambda: None
    try:
        report = runner.snapshot(4)
    finally:
        torch.cuda.synchronize = old_sync
    assert report["candidate_capacity"] == 1600
    # Row 0 (600 <= 1600) and Row 2 (1600 <= 1600) must NOT be flagged as overflow!
    # Row 1 (-1 < 0, bank overflow) and Row 3 (1700 > 1600) MUST be flagged.
    assert report["overflow_rows"] == [1, 3]


@gpu
def test_k2_reset_counters_keeps_memset_node_in_cuda_graph():
    from flashinfer.experimental.attn_scores.prims_ts.tools import (
        bench_prims_ts_attn_score as bench,
    )

    dummy = torch.ones((64,), dtype=torch.float32, device="cuda")
    pitched = torch.full((1, 64), 0x5A, dtype=torch.int64, device="cuda")
    cases = [
        (torch.full((256,), 7, dtype=torch.int32, device="cuda"), None),
        (torch.full((1, 2), 7, dtype=torch.int32, device="cuda"), None),
        (pitched[:, :8], pitched[:, 8:]),
    ]
    for target, untouched in cases:
        bench._reset_counters(target)
        dummy.add_(1.0)
        torch.cuda.synchronize()
        target.fill_(7)
        if untouched is not None:
            untouched.fill_(0x5A)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(graph):
            bench._reset_counters(target)
            dummy.add_(1.0)

        guard = bench.K2ResetGuard.from_graph(graph)
        assert guard.captured == {"K2": 1, "memset": 1}
        graph.replay()
        torch.cuda.synchronize()
        assert torch.all(target == 0)
        if untouched is not None:
            assert torch.all(untouched == 0x5A)
