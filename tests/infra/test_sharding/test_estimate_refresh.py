from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path

import pytest

from scripts.infra.rebuild_test_duration_estimates import _prune_scope
from scripts.infra.test_sharding.models import CollectedNode, Plan, PlanningOptions
from scripts.infra.test_sharding.observations import (
    EstimateRefresh,
    ObservedCase,
    adjust_first_case_warmup,
    refresh_estimates,
)


def _observation(
    nodeid: str,
    seconds: float,
    *,
    outcome: str = "passed",
    first: bool = False,
    synthetic: bool = False,
) -> ObservedCase:
    return ObservedCase(
        profile="profile",
        nodeid=nodeid,
        source_file="tests/test_sample.py",
        base_function="tests/test_sample.py::test_case",
        outcome=outcome,
        seconds=seconds,
        adjusted_seconds=seconds,
        synthetic=synthetic,
        run_id="run",
        batch_id="batch",
        first_in_batch=first,
    )


def test_first_case_outlier_is_reclassified_as_source_warmup() -> None:
    observations = [
        _observation("tests/test_sample.py::test_case[slow]", 20, first=True)
    ]
    observations.extend(
        _observation(f"tests/test_sample.py::test_case[{index}]", 1)
        for index in range(10)
    )

    adjusted, warmup = adjust_first_case_warmup(observations)

    slow = next(item for item in adjusted if item.first_in_batch)
    assert slow.adjusted_seconds == 1
    assert warmup[("run", "batch")] == 19


def test_refresh_is_byte_reproducible_and_decreases_gradually(tmp_path: Path) -> None:
    duration_file = tmp_path / "estimates.csv.gz"
    with gzip.open(duration_file, "wt", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["profile", "nodeid", "estimated_seconds", "sample_count"])
        writer.writerow(
            ["profile", "tests/test_sample.py::test_case[pass]", "100", "2"]
        )
        writer.writerow(
            ["profile", "tests/test_sample.py::test_case[fail]", "100", "2"]
        )
    overhead_file = tmp_path / "overhead.csv"
    overhead_file.write_text(
        "profile,source_file,process_startup_seconds,source_warmup_seconds,sample_count\n",
        encoding="utf-8",
    )
    summary_file = tmp_path / "summary.csv"
    observations = [
        _observation("tests/test_sample.py::test_case[pass]", 50),
        _observation("tests/test_sample.py::test_case[fail]", 200, outcome="failed"),
        _observation("tests/test_sample.py::test_case[new]", 10),
    ]

    refresh_estimates(
        observations,
        [],
        EstimateRefresh(
            duration_file=duration_file,
            overhead_file=overhead_file,
            summary_file=summary_file,
        ),
    )
    first_bytes = duration_file.read_bytes()
    with gzip.open(duration_file, "rt", newline="", encoding="utf-8") as stream:
        rows = {row["nodeid"]: row for row in csv.DictReader(stream)}

    assert (
        float(rows["tests/test_sample.py::test_case[pass]"]["estimated_seconds"]) == 90
    )
    assert (
        float(rows["tests/test_sample.py::test_case[fail]"]["estimated_seconds"]) == 240
    )
    assert (
        float(rows["tests/test_sample.py::test_case[new]"]["estimated_seconds"]) == 12
    )

    # Refreshing an identical starting file with identical observations is
    # byte-for-byte stable, including the gzip header timestamp.
    second_file = tmp_path / "second.csv.gz"
    with gzip.open(second_file, "wt", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["profile", "nodeid", "estimated_seconds", "sample_count"])
        writer.writerow(
            ["profile", "tests/test_sample.py::test_case[pass]", "100", "2"]
        )
        writer.writerow(
            ["profile", "tests/test_sample.py::test_case[fail]", "100", "2"]
        )
    refresh_estimates(
        observations,
        [],
        EstimateRefresh(
            duration_file=second_file,
            overhead_file=tmp_path / "second-overhead.csv",
            summary_file=tmp_path / "second-summary.csv",
        ),
    )
    assert second_file.read_bytes() == first_bytes


def _write_durations(path: Path, rows: list[tuple[str, str, str]]) -> None:
    with gzip.open(path, "wt", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["profile", "nodeid", "estimated_seconds", "sample_count"])
        for nodeid, seconds, count in rows:
            writer.writerow(["profile", nodeid, seconds, count])


def _refresh_rows(
    tmp_path: Path, observations: list[ObservedCase]
) -> dict[str, dict[str, str]]:
    duration_file = tmp_path / "estimates.csv.gz"
    refresh_estimates(
        observations,
        [],
        EstimateRefresh(
            duration_file=duration_file,
            overhead_file=tmp_path / "overhead.csv",
            summary_file=tmp_path / "summary.csv",
        ),
    )
    with gzip.open(duration_file, "rt", newline="", encoding="utf-8") as stream:
        return {row["nodeid"]: row for row in csv.DictReader(stream)}


def test_skipped_cases_are_estimated_from_measured_time(tmp_path: Path) -> None:
    case = "tests/test_sample.py::test_case"
    observations = [
        # A skip from a marker or an early pytest.skip() costs almost nothing.
        _observation(f"{case}[early-skip]", 0.01, outcome="skipped"),
        _observation(f"{case}[early-skip]", 0.02, outcome="skipped"),
        # A skip after setup work, or an xfail run, costs its whole duration.
        _observation(f"{case}[late-skip]", 40, outcome="skipped"),
        # A timed-out batch's synthetic skips were never executed.
        _observation(f"{case}[synthetic]", 0, outcome="skipped", synthetic=True),
        _observation(f"{case}[unknown]", 3, outcome="unknown"),
    ]

    rows = _refresh_rows(tmp_path, observations)

    assert float(rows[f"{case}[early-skip]"]["estimated_seconds"]) == pytest.approx(
        0.024
    )
    assert rows[f"{case}[early-skip]"]["sample_count"] == "2"
    assert float(rows[f"{case}[late-skip]"]["estimated_seconds"]) == 48
    assert f"{case}[synthetic]" not in rows
    assert f"{case}[unknown]" not in rows


def test_real_runs_take_precedence_over_skips_in_the_same_window(
    tmp_path: Path,
) -> None:
    case = "tests/test_sample.py::test_case"
    observations = [
        _observation(f"{case}[sometimes-passes]", 10),
        _observation(f"{case}[sometimes-passes]", 0.01, outcome="skipped"),
        _observation(f"{case}[sometimes-fails]", 5, outcome="failed"),
        _observation(f"{case}[sometimes-fails]", 100, outcome="skipped"),
    ]

    rows = _refresh_rows(tmp_path, observations)

    assert float(rows[f"{case}[sometimes-passes]"]["estimated_seconds"]) == 12
    assert rows[f"{case}[sometimes-passes]"]["sample_count"] == "1"
    assert float(rows[f"{case}[sometimes-fails]"]["estimated_seconds"]) == 6
    assert rows[f"{case}[sometimes-fails]"]["sample_count"] == "1"


def test_skips_lower_an_existing_estimate_gradually(tmp_path: Path) -> None:
    case = "tests/test_sample.py::test_case"
    _write_durations(
        tmp_path / "estimates.csv.gz",
        [(f"{case}[ran-before]", "100", "3"), (f"{case}[slower-skip]", "1", "2")],
    )
    observations = [
        _observation(f"{case}[ran-before]", 0.01, outcome="skipped"),
        _observation(f"{case}[slower-skip]", 5, outcome="skipped"),
    ]

    rows = _refresh_rows(tmp_path, observations)

    assert float(rows[f"{case}[ran-before]"]["estimated_seconds"]) == 90
    assert rows[f"{case}[ran-before]"]["sample_count"] == "4"
    assert float(rows[f"{case}[slower-skip]"]["estimated_seconds"]) == 6


def test_prune_scope_resolves_test_path_from_repository_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    node = CollectedNode.from_nodeid("tests/test_sample.py::test_case", 0)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "selection": {"sanity_test": False},
                "test_path": "tests",
                "plan": Plan(
                    options=PlanningOptions(), nodes=(node,), units=()
                ).to_dict(),
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)

    assert _prune_scope(manifest) == {node.nodeid}
