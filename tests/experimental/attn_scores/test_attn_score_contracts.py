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
from types import SimpleNamespace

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


def run_tool(script, *args, env=None):
    result = subprocess.run(
        [sys.executable, str(TOOLS / script), *map(str, args)],
        capture_output=True,
        text=True,
        cwd=REPO,
        env={"PYTHONPATH": str(REPO), **os.environ, **(env or {})},
        timeout=600,
    )
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-4000:]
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
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_config import (
        TacticRejected,
    )
    from flashinfer.experimental.attn_scores.prims_ts.sample.attn_score_tactics import (
        SamplerTactic,
    )
    from flashinfer.experimental.attn_scores.prims_ts.sample.attn_score_sample_max_ctas_kernel import (
        _sample_stage_width,
    )

    tactic = SamplerTactic(
        samples_per_stage=32, stage_unroll=2, allow_serial_accumulator=True
    )
    with pytest.raises(TacticRejected, match="stage_unroll"):
        _sample_stage_width(tactic, 2048, 148, 128)
    assert _sample_stage_width(replace(tactic, stage_unroll=1), 2048, 148, 128) == 32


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


def test_bogus_cached_tactic_falls_back_to_first_offer(monkeypatch):
    from types import SimpleNamespace
    from flashinfer.experimental.attn_scores.prims_ts import runner

    monkeypatch.setattr(runner, "_key_inputs", lambda device: [])
    tuner = SimpleNamespace(
        is_tuning_mode=True, search_cache=lambda *a, **kw: (True, None, 2, None)
    )
    choices = runner.PrimsTsAttnScoreRunner("test", (0, 1), None, ())
    assert choices.choose_index(tuner, "cpu", lookup_only=True) == 0


def test_b_first_mismatch_survives_aggregation():
    from flashinfer.experimental.attn_scores.prims_ts.tools import (
        benchmark_utils as bench,
    )

    row = dict(
        bs=1,
        num_heads=8,
        q=1,
        kv=8192,
        physical_keys=8192,
        compression_ratio=1,
        top_k=512,
        page_size=64,
        physical_capacity=8192,
        routes={},
        full_unavailable=True,
        comparison={"blocks": {"b": {"median_us": 1}}},
    )
    strata = [
        dict(device="same", rows=[dict(row, full_mismatch=failed)])
        for failed in (False, True)
    ]
    [combined] = bench._aggregate_decode_rows(strata)
    assert combined["status"] == "full_mismatch"
    assert combined["full_mismatch"]
    assert bench.full_check_status([combined]) == "full_mismatch"


def test_failed_receipt_preserves_destination(tmp_path):
    from flashinfer.experimental.attn_scores.prims_ts.tools.benchmark_utils import (
        _save_result,
    )
    from flashinfer.experimental.attn_scores.prims_ts.tools.bench_prims_ts_attn_score import (
        _reserve_output,
    )

    path = tmp_path / "run.json"
    _reserve_output(path)
    with pytest.raises(FileExistsError):
        _reserve_output(path)
    with pytest.raises(ValueError):
        _save_result(path, {"value": float("nan")})
    assert list(tmp_path.iterdir()) == [path]
    assert json.loads(path.read_text()) == {"status": "starting"}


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


def test_mixed_relu_bench_preserves_decode_work_item():
    flags = shlex.split(
        "--preset decode --num-heads 4 --query-rows 5 --batch 1 --page-size 64 "
        "--kv-len 131072 --math-mode relu_fast "
        "--kv-per-work-item 512 --config k2.tile_kv=128 "
        "--config k2.relu_alu_count=2 --config k2.relu_alu_period=4 --list-config"
    )
    stdout = run_tool(
        "bench_prims_ts_attn_score.py", *flags, env={"CUDA_VISIBLE_DEVICES": ""}
    )
    fields = {
        parts[0]: parts[2:] for parts in map(str.split, stdout.splitlines()) if parts
    }
    assert fields["schedule.kv_per_work_item"] == ["512", "512"]
    assert fields["k2.tile_kv"] == ["128", "128"]
    assert fields["k2.relu_alu_count"] == ["0", "2", "*"]
    assert fields["k2.relu_alu_period"] == ["0", "4", "*"]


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
                cells.append(("decode", heads, top_k, next_n, *cell))
                i += 1
            # Causal prefill rows never exceed the keys they attend to.
            for rows, k in (
                (1, keys[i % 4]),
                (256, 8192),
                (8192, max(8192, keys[(i + 1) % 4])),
            ):
                cells.append(("prefill", heads, top_k, None, rows, k, None))
                i += 1
    return cells


def preview(path, *, page_size=64, top_k=512, compression_ratio=1, **cell):
    from flashinfer.experimental.attn_scores.prims_ts.tools.tune_prims_ts_attn_score import (
        preview_cell,
    )

    cell = dict(next_n=None, autotune=False) | cell
    return preview_cell(
        path,
        arch_name=ARCH,
        dim=128,
        page_size=page_size,
        top_k=top_k,
        math_mode="relu_fast",
        compression_ratio=compression_ratio,
        in_dtype="fp8",
        out_dtype="fp32",
        **cell,
    )


@pytest.mark.parametrize(
    ("phase", "heads", "top_k", "next_n", "size", "keys", "page"), envelope_cells()
)
def test_every_envelope_shape_binds_every_offer(
    phase, heads, top_k, next_n, size, keys, page
):
    """No miss path: every envelope shape has a legal plan, and a binder bug in
    any offer fails instead of hiding as an ineligible offer."""
    result = preview(
        PACKAGED,
        rows=size * next_n if phase == "decode" else size,
        keys=keys,
        heads=heads,
        next_n=next_n,
        page_size=page or 64,
        top_k=top_k,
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
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_shortlists import (
        expand_templates,
        serving_key,
        shortlist_key_dict,
    )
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
    band = dict(rows=32, sms=148, top_k=512, math_mode="relu_fast", next_n=1)
    key = serving_key("sm_103a", 8, 128, 32768, **band)
    offers = [
        {"route": "sampled"},
        {"route": "sampled", "k2_candidate": {"tile_kv": 256}},
    ]
    table, plan, output = (
        tmp_path / f"{name}.json" for name in ("table", "plan", "out")
    )
    # The two ABIs share an exact shape. In the uniform band index 1 is
    # the first promoted offer, not the generic band's second offer.
    uniform_key = shortlist_key_dict(replace(key, uniform_query_weight=True))
    table.write_text(
        json.dumps(
            {
                "shortlists": [
                    dict(key=shortlist_key_dict(key), tactics=offers),
                    dict(key=uniform_key, tactics=[{"route": "auto"}]),
                ]
            }
        )
    )
    # The plan omits the default page size. The benchmark records its resolved value.
    plan.write_text(json.dumps({"cells": [cell]}))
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
    plan.write_text(
        json.dumps({"cells": [cell, dict(cell, uniform_query_weight=True)]})
    )
    workload = dict(
        receipt["workload"], head_weights="uniform", uniform_query_weight=False
    )
    uniform_path = tmp_path / "cell-0001.json"
    uniform_path.write_text(json.dumps(dict(receipt, status="pass", workload=workload)))
    with pytest.raises(SystemExit):
        main([*argv, "--autotune-l2", "cold"])
    assert "conflicts" in capsys.readouterr().err
    # Legacy receipts store the multiplier here. Zero still means the scalar ABI.
    workload["uniform_query_weight"] = 0.0
    uniform_path.write_text(json.dumps(dict(receipt, status="pass", workload=workload)))
    other = dict(key=shortlist_key_dict(replace(key, num_heads=4)), tactics=offers)
    serving = tmp_path / "serving.json"
    serving.write_text(json.dumps({"shortlists": [other]}))
    output.symlink_to(serving)
    main([*argv, "--autotune-l2", "cold"])
    assert output.is_symlink()
    ranked = expand_templates(json.loads(output.read_text()))
    assert other in ranked["shortlists"]
    assert dict(key=shortlist_key_dict(key), tactics=offers[1:]) in ranked["shortlists"]
    assert dict(key=uniform_key, tactics=offers[:1]) in ranked["shortlists"]
    rankings = json.loads((tmp_path / "TUNER_REPORT.json").read_text())
    assert all(row["autotune_l2"] == "cold" for row in rankings)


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


def test_bench_checks_interleaved_candidate_records():
    from flashinfer.experimental.attn_scores.prims_ts import (
        attn_score_prefill_binding as binding,
    )
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_config import (
        attn_score_arch,
    )
    from flashinfer.experimental.attn_scores.prims_ts.tools.bench_prims_ts_attn_score import (
        CandidateOracle,
    )

    cfg = binding.banked_raster_config(
        attn_score_arch((10, 3)), 4, "relu_fast", True, True
    )
    rows = cfg.tile_q
    raster = binding._banked_raster(cfg, rows, 640, 2, 1)
    offsets = torch.tensor(binding.raster_offsets(cfg, raster, 64))
    # Five stages visit 0,4 | 3,2,1. The two CTAs split after stage 4;
    # key 32 belongs to a different writer from key 0 in the same stage.
    records = {0: [0, 512], 1: [32], 4: [384, 256, 128]}
    keys = torch.zeros(640, 1)
    values = torch.zeros(rows, 16 + 64, dtype=torch.int64)
    for segment, ids in records.items():
        keys[ids] = 1
        values[:, segment] = len(ids)
        start = 16 + int(offsets[0, segment])
        values[:, start : start + len(ids)] = torch.tensor(ids) | (
            0x40800000 << 32
        )  # 4.0
    starts = torch.zeros(rows, dtype=torch.int32)
    oracle = CandidateOracle(
        SimpleNamespace(query_rows=rows),
        (
            torch.ones(rows, 4, 1),
            [keys],
            torch.ones(rows, 4),
            [torch.ones(640)],
            starts,
            starts + 640,
        ),
    )

    def check():
        oracle.check(
            cfg,
            [2.0] * rows,
            values,
            starts + 6,
            None,
            capacity=64,
            offsets=offsets,
            raster=tuple(map(tuple, raster)),
        )

    check()
    values[:, 16:18] = values[:, [17, 16]]
    with pytest.raises(AssertionError, match="raster order"):
        check()


def test_bench_previews_a_cell_on_cpu():
    flags = shlex.split(
        "--num-heads 8 --batch 8 --query-rows 1 --kv-len 32768 --page-size 64 "
        "--top-k 512 --math-mode relu_fast --no-autotune"
    )
    stdout = run_tool(
        "bench_prims_ts_attn_score.py", "--preview-shape-cells", PACKAGED, *flags
    )
    assert json.loads(stdout)["candidates"]


@pytest.mark.parametrize(
    ("flags", "message"),
    [
        ("--num-heads 8 --kv-len 8192 --max-kv-len 4096", "max-kv-len"),
        ("--num-heads 8 --config k2.not_a_field=1", "unknown field"),
        ("--num-heads 8 --config k2.uniform_query_weight=true", "head-weights"),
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


@gpu
def test_jit_cache_fills_once_across_processes_and_serves_read_only(tmp_path):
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
                    [sys.executable, "-c", DECODE_PROBE],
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


@gpu
@requires_packaged_shortlist
@pytest.mark.parametrize(
    "flags",
    [
        f"--preset decode --query-rows 1 {SAMPLER}pipeline,max_ctas",
        f"--preset decode --query-rows 5 {SAMPLER}max_ctas",
        "--preset decode --query-rows 1 --kv-len 2048 --config k2.tile_kv=128",
        "--preset prefill --query-rows 255 --config k2.tile_kv=128",
        # The autotuned public plan needs an H8-aligned Q capacity.
        "--preset prefill --num-heads 8 --query-rows 16 --config k2.tile_kv=128",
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


@pytest.mark.parametrize(("registers", "cap"), [(65536, 96), (57344, None)])
def test_staged_scale_sampler_cap_uses_target_budget(registers, cap):
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_config import (
        AttnScoreArchitectures,
    )
    from flashinfer.experimental.attn_scores.prims_ts.sample.attn_score_config import (
        SampleConfigMaxCtas,
    )

    arch = replace(AttnScoreArchitectures.default, registers_per_sm=registers)
    cfg = SampleConfigMaxCtas(
        arch=arch,
        smem_capacity=arch.smem_capacity,
        heads=64,
        next_n=1,
        top_k=512,
        page_size=64,
        math_mode="relu_fast",
        score_slots=1,
        tma_gather=True,
        gather_lookahead=1,
        num_kv_stages=2,
    )
    assert cfg.scorer_register_cap == cap


@pytest.mark.parametrize("spills", [False, True])
def test_scorer_compiler_falls_back_on_register_spills(monkeypatch, spills):
    from types import SimpleNamespace

    from flashinfer.experimental.attn_scores.prims_ts import attn_score_compile_cache

    kernel = SimpleNamespace(ptxas_max_registers=96, ptxas_override_directives=True)
    calls = []

    def compile_scorer(flags):
        calls.append(flags)
        for flag in shlex.split(flags):
            if flag.startswith("--dump-dir="):
                (Path(flag.split("=", 1)[1]) / "scorer.cubin").write_bytes(b"trial")
        return flags

    monkeypatch.setattr(
        attn_score_compile_cache,
        "compile_decode_stage",
        lambda _kernel, _args, _flags, _arch, build: build(),
    )
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(
        attn_score_compile_cache, "_cubin_has_no_stack", lambda _: not spills
    )
    flags, capped = attn_score_compile_cache.compile_spill_free_decode_scorer(
        kernel, (), "--enable-tvm-ffi", "sm_103a", compile_scorer
    )
    assert "--maxrregcount=96" in calls[0] and "--keep-cubin" in calls[0]
    assert capped is not spills
    assert ("--maxrregcount=96" in flags) is capped


def test_split_kv_prefill_uses_grid_stride():
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_config import (
        AttnScoreArchitectures,
    )
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_plans import (
        prefill_binding_for,
    )

    cfg, _ = prefill_binding_for(
        AttnScoreArchitectures.default,
        heads=32,
        rows=256,
        keys=32768,
        top_k=512,
        math_mode="relu_fast",
        compression_ratio=4,
    ).incumbent
    assert (cfg.split_kv, cfg.sched) == (2, "grid_stride")


@pytest.mark.parametrize(
    "rows, keys, extra",
    [
        (5, 8192, [(2, 256)]),
        (5, 32768, [(3, 512)]),
        (15, 32768, []),
    ],
)
def test_decode_one_wave_offers(rows, keys, extra):
    """Use wider work items when needed; three requests no longer fit one wave."""
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_config import (
        AttnScoreArchitectures,
    )
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_plans import (
        decode_shape,
        pool_pages,
        table_decode_offers,
    )
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_shortlists import (
        shortlist,
    )

    shape = decode_shape(
        AttnScoreArchitectures.default,
        rows=rows,
        keys=keys,
        heads=32,
        next_n=5,
        page_size=64,
        top_k=512,
        math_mode="relu_fast",
        compression_ratio=4,
    )
    base = shortlist(shape.band(next_n=5, allow_outside=True))
    offers = table_decode_offers(shape, num_pages=pool_pages(shape), alternates=True)
    assert [
        (offer.k2.tile_q, plan.kv_per_work_item)
        for i, offer, plan in offers
        if i >= len(base)
    ] == extra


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


def test_uniform_weight_rejects_invalid_scalars():
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_math import (
        validate_uniform_query_weight,
    )

    with pytest.raises(TypeError, match="uniform query weight"):
        validate_uniform_query_weight(True, uniform_query_weight=True)
    for weight in (float("nan"), 1e100, -1e100, 10**1000):
        with pytest.raises(ValueError, match="finite"):
            validate_uniform_query_weight(weight, uniform_query_weight=True)


def test_uniform_decode_promotes_generic_offer():
    """A generic-only band must use the scalar ABI in both scoring stages."""
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_config import (
        AttnScoreArchitectures,
    )
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_plans import (
        decode_shape,
        pool_pages,
        resolve_shape_decode,
        table_decode_offers,
    )
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_shortlists import (
        shortlist,
    )

    shape = decode_shape(
        AttnScoreArchitectures.default,
        rows=128,
        keys=32768,
        heads=64,
        next_n=1,
        page_size=64,
        top_k=512,
        math_mode="relu_fast",
        compression_ratio=4,
    )
    uniform = replace(shape, uniform_query_weight=True)
    assert uniform.tuning_key() != shape.tuning_key()
    assert shortlist(uniform.band(next_n=1)) == shortlist(shape.band(next_n=1))
    pages = pool_pages(uniform)
    _, _, plan = next(table_decode_offers(uniform, num_pages=pages))
    bound = resolve_shape_decode(uniform, plan, num_pages=pages)
    assert bound.k2.uniform_query_weight and bound.sampler[0].cfg.uniform_query_weight


@pytest.mark.parametrize(
    "phase, kernel, stage", [("prefill", "sample", "k1"), ("decode", "candidate", "k2")]
)
def test_bench_cli_lists_uniform_head_weights(capsys, phase, kernel, stage):
    from flashinfer.experimental.attn_scores.prims_ts.tools.bench_prims_ts_attn_score import (
        main,
    )

    main(
        shlex.split(
            f"--preset {phase} --kernel {kernel} --num-heads 32 --kv-len 8192 "
            "--head-weights uniform --uniform-query-weight 0.25 --list-config"
        )
    )
    assert any(
        f"{stage}.uniform_query_weight" in line and "true" in line
        for line in capsys.readouterr().out.splitlines()
    )


def test_uniform_sampler_probe_uses_unit_weight():
    from flashinfer.experimental.attn_scores.prims_ts.tools.bench_prims_ts_attn_score import (
        sampler_probe,
    )

    args = (
        torch.zeros(2, 128, dtype=torch.uint8),
        torch.zeros(2),
        torch.zeros(8, 128, dtype=torch.uint8),
        0.0,
        torch.zeros(1, 2),
        None,
        None,
        None,
        None,
        torch.zeros(1, 2),
        None,
        None,
        1,
    )
    probe, _ = sampler_probe("prefill_fp8", args, 8, None)
    assert probe[3] == 1.0 and args[3] == 0.0
    assert probe[1].tolist() == [1.0, 2.0] and not args[1].any()


def test_uniform_weight_survives_late_prefill_choice():
    """A new winner can reuse a sampler and packed recovery built for an old weight."""
    from dataclasses import dataclass
    from types import SimpleNamespace
    from cutlass import testing
    from flashinfer.experimental.attn_scores.selective_prefill import (
        _CapacitySelectiveTopKPlan,
    )
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_prefill import (
        _prepare_prefill_chain,
    )

    @dataclass(frozen=True)
    class Choice:
        sampler: str | None = None

    @dataclass
    class Launch:
        arguments: object

    operands = (None, None, None, 0.25, 9.0)
    stages = [
        ("K1", Launch(testing.JitArguments(*operands))),
        ("K2", Launch(testing.JitArguments(*operands[1:]))),
        ("K4", Launch(testing.JitArguments(operands, 12))),
    ]
    engine = SimpleNamespace(
        stages=stages,
        _uniform_query_weight=0.25,
        _bound_rows=4,
        _row_stages={4: stages, 8: stages},
        _candidate_chains={},
        _candidate_build=lambda _: stages[1:],
        _candidate_sample=lambda _: (stages[0], None),
        _capacity_profile=lambda **kw: kw["uniform_weight"],
    )
    owner = SimpleNamespace(_score_bindings={0: (None, (*operands[:3], 9.0, 0.25))})
    for weight in (0.0, -2.0):
        _CapacitySelectiveTopKPlan._rebind_engine_uniform_query_weight(
            owner, engine, 0, weight
        )
        late, _ = _prepare_prefill_chain(engine, Choice("other"))
        assert engine._capacity_profile() == weight
        assert owner._score_bindings[0][1][-2:] == (9.0, weight)
        assert engine._sampler_args[-2:] == (weight, 9.0)
        for chain in (engine.stages, engine._row_stages[8], late):
            k1, k2, k4 = [stage.arguments.args for _, stage in chain]
            assert k1[3:] == k2[2:] == k4[0][3:] == (weight, 9.0)
        assert stages[0][1].arguments.args == operands


def test_qwen38_uniform_query_weight_resolution_and_conflicts():
    import flashinfer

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
    with pytest.raises(ValueError, match="uniform_query_weight=True"):
        flashinfer.FP8MQATopKWrapper(
            backend="primsts", uniform_query_weight=False, **qwen_common
        )
    with pytest.raises(ValueError, match="uniform_query_weight=True"):
        flashinfer.FP8PagedMQATopKWrapper(uniform_query_weight=False, **qwen_common)
    with pytest.raises(ValueError, match="requires backend='primsts'"):
        flashinfer.FP8MQATopKWrapper(
            backend="cutedsl", uniform_query_weight=True, **qwen_common
        )


def test_cluster_q_contract_validation_and_default_identity():
    """The default ABI stays unchanged; runtime fallback must not alias static 2x1."""
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_config import (
        AttnScoreArchitectures,
        TacticRejected,
    )
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_plans import (
        prefill_binding_for,
    )

    base, _ = prefill_binding_for(
        AttnScoreArchitectures.default,
        heads=64,
        rows=8192,
        keys=8192,
        top_k=512,
        math_mode="relu_fast",
        compression_ratio=4,
    ).incumbent
    assert "cluster_q" not in base.cache_fields()
    for size in (2, 4, 8):
        cfg = replace(base, cluster_q=size)
        assert cfg.cache_fields()["cluster_q"] == size
        assert cfg.preferred_cluster == (size, 1, 1)
        assert cfg.fallback_cluster == (None if size == 2 else (2, 1, 1))
    with pytest.raises(TacticRejected, match="cluster_q must be"):
        replace(base, cluster_q=3)
    with pytest.raises(TacticRejected, match="contiguous prefill"):
        replace(base, cluster_q=4, page_size=64, next_n=1, tile_q=1, epi_wg_q=1)
    with pytest.raises(TacticRejected, match="non-pooled split_kv=1"):
        replace(base, cluster_q=4, split_kv=2)
    with pytest.raises(TacticRejected, match="non-pooled split_kv=1"):
        replace(base, cluster_q=4, packed_kv_origin=True)


def test_prefill_cluster_offer_requires_a_full_wave(capsys):
    """The listing must preserve the default and omit underfilled clusters."""
    from flashinfer.experimental.attn_scores.prims_ts.tools.bench_prims_ts_attn_score import (
        main,
    )

    flags = shlex.split(
        "--preset prefill --kernel candidate --num-heads 64 "
        "--kv-len 8192 --head-weights uniform --list-config"
    )
    main([*flags, "--query-rows", "8192"])
    listing = capsys.readouterr().out
    assert "(default): cluster_q=1" in listing
    assert "(cluster): cluster_q=4" in listing
    main([*flags, "--query-rows", "512"])
    assert "(cluster)" not in capsys.readouterr().out


def test_decode_autotune_runner_uses_cuda_graph_cold_l2_policy(monkeypatch):
    """A decode graph prewarm consumes its workspace; profiling needs a fresh one."""
    from flashinfer.experimental.attn_scores.prims_ts.runner import (
        PrimsTsAttnScoreRunner,
    )

    class CudaInput(torch.Tensor):
        is_cuda = True

    runner = PrimsTsAttnScoreRunner(
        "prims_ts_decode_chain", (0, 1), lambda _: object(), (), capture_owned=True
    )
    assert (
        runner.tuning_config.use_cuda_graph and runner.tuning_config.use_cold_l2_cache
    )
    warmed = []

    def capture(device, call):
        warmed.append(call)
        return True

    monkeypatch.setattr(runner, "_prewarm", capture)
    runner.precompile_tactics([torch.empty(0).as_subclass(CudaInput)], [0, 1], None)
    assert runner._call(0) is not warmed[0]
