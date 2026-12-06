"""Pytest plugin used by the sharding runner.

The plugin communicates through JSON files so the coordinator never has to parse
pytest's terminal output and never passes hundreds of thousands of node IDs on a
command line.
"""

from __future__ import annotations

from collections.abc import Iterator
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from .gpu_resources import RESOURCE_SKIP_PREFIX, resources_for_item as _gpu_resources
from .io import atomic_write_json
from .models import CollectedNode
from .progress import encode_pytest_event


def _emit_progress(event: str, **fields: Any) -> None:
    if os.environ.get("FLASHINFER_TEST_RANK", "0") != "0":
        return
    stream = sys.__stdout__
    stream.write(encode_pytest_event(event, **fields) + "\n")
    stream.flush()


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("flashinfer-sharding")
    group.addoption("--flashinfer-collection-json", metavar="PATH")
    group.addoption("--flashinfer-node-file", metavar="PATH")
    group.addoption("--flashinfer-result-json", metavar="PATH")
    group.addoption("--flashinfer-telemetry-json", metavar="PATH")
    # Native subprocesses need --full even when their scope has no root conftest.
    from .pytest_options import register_full_option

    register_full_option(parser)


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "shard_group(name): keep marked nodes from one source in one pytest batch",
    )
    config.addinivalue_line(
        "markers",
        "node_exclusive: run this whole file alone across the allocation, after "
        "parallel work; GPU visibility is declared separately; use for allocation-wide "
        "requirements such as multi-GPU execution or host-memory OOM risk",
    )
    config.addinivalue_line(
        "markers",
        "long_running: prioritize runnable units from this source over normal work",
    )
    config.addinivalue_line(
        "markers", "gpu_exclusive: run this source alone on its assigned GPU"
    )
    config.addinivalue_line(
        "markers",
        "host_memory_heavy: serialize this source with other host-heavy sources",
    )
    config.addinivalue_line(
        "markers",
        "gpu_resources(count, launcher='self', ranks=None): physical GPUs and process launcher",
    )
    session_start = time.time()
    state = {
        "session_start": session_start,
        "collection_complete": None,
        "first_case_start": None,
        "report_complete": None,
        "nodes": {},
    }
    config._flashinfer_sharding = state  # type: ignore[attr-defined]


def _marker_name(item: pytest.Item) -> str | None:
    marker = item.get_closest_marker("shard_group")
    if marker is None:
        return None
    if len(marker.args) != 1 or marker.kwargs or not isinstance(marker.args[0], str):
        raise pytest.UsageError("shard_group requires exactly one string argument")
    if not marker.args[0]:
        raise pytest.UsageError("shard_group name must not be empty")
    return marker.args[0]


@pytest.hookimpl(tryfirst=True, hookwrapper=True)
def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> Iterator[None]:
    selection_path = config.getoption("--flashinfer-node-file")
    if selection_path:
        try:
            selected_data = json.loads(Path(selection_path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise pytest.UsageError(
                f"cannot read node selection {selection_path}: {error}"
            ) from error
        if not isinstance(selected_data, list) or not all(
            isinstance(nodeid, str) for nodeid in selected_data
        ):
            raise pytest.UsageError("node selection must be a JSON array of node IDs")
        selected = set(selected_data)
        available = {item.nodeid for item in items}
        missing = sorted(selected - available)
        if missing:
            raise pytest.UsageError(
                "selected node IDs were not collected: " + ", ".join(missing[:5])
            )
        keep = [item for item in items if item.nodeid in selected]
        deselected = [item for item in items if item.nodeid not in selected]
        if deselected:
            config.hook.pytest_deselected(items=deselected)
        items[:] = keep

    # Batch selection must precede the root conftest's strict launcher checks.
    # Record the collection after its GPU-mode filtering has also completed.
    yield
    # Resolve each source file once. A full suite has ~200k items but ~1k files,
    # and on Lustre the per-item resolve() calls alone took ~40s.
    resolved_paths: dict[str, Path] = {}

    def resolved_path(item: pytest.Item) -> Path:
        key = str(item.path)
        path = resolved_paths.get(key)
        if path is None:
            path = resolved_paths[key] = Path(key).resolve()
        return path

    node_exclusive_sources = {
        resolved_path(item)
        for item in items
        if item.get_closest_marker("node_exclusive") is not None
    }
    long_running_sources = {
        resolved_path(item)
        for item in items
        if item.get_closest_marker("long_running") is not None
    }
    gpu_exclusive_sources = {
        resolved_path(item)
        for item in items
        if item.get_closest_marker("gpu_exclusive") is not None
    }
    host_memory_heavy_sources = {
        resolved_path(item)
        for item in items
        if item.get_closest_marker("host_memory_heavy") is not None
    }
    cwd = Path.cwd().resolve()
    collected = []
    for order, item in enumerate(items):
        node = CollectedNode.from_nodeid(item.nodeid, order, _marker_name(item))
        item_path = resolved_path(item)
        try:
            source_file = item_path.relative_to(cwd).as_posix()
        except ValueError:
            source_file = str(item_path)
        collected.append(
            CollectedNode(
                nodeid=node.nodeid,
                source_file=source_file,
                base_function=node.base_function,
                order=node.order,
                shard_group=node.shard_group,
                node_exclusive=item_path in node_exclusive_sources,
                long_running=item_path in long_running_sources,
                gpu_exclusive=item_path in gpu_exclusive_sources,
                host_memory_heavy=item_path in host_memory_heavy_sources,
                gpu_resources=_gpu_resources(item),
            )
        )
    collection_path = config.getoption("--flashinfer-collection-json")
    if collection_path:
        atomic_write_json(
            Path(collection_path),
            {"schema_version": 1, "nodes": [node.to_dict() for node in collected]},
        )

    for item in items:
        item.user_properties.append(("pytest_nodeid", item.nodeid))


def pytest_collection_finish(session: pytest.Session) -> None:
    state = session.config._flashinfer_sharding  # type: ignore[attr-defined]
    state["collection_complete"] = time.time()


def pytest_runtest_logstart(nodeid: str, location: tuple[str, int | None, str]) -> None:
    del location
    record = _REPORTS.setdefault(
        nodeid,
        {"nodeid": nodeid, "setup": 0.0, "call": 0.0, "teardown": 0.0},
    )
    record["started_at"] = time.time()
    _emit_progress("start", nodeid=nodeid, started_at=record["started_at"])


def pytest_runtest_logfinish(
    nodeid: str, location: tuple[str, int | None, str]
) -> None:
    del location
    record = _REPORTS.setdefault(
        nodeid,
        {"nodeid": nodeid, "setup": 0.0, "call": 0.0, "teardown": 0.0},
    )
    record["finished_at"] = time.time()
    _emit_progress(
        "finish",
        nodeid=nodeid,
        outcome=_final_outcome(record),
        duration_seconds=sum(
            float(record.get(phase, 0.0)) for phase in ("setup", "call", "teardown")
        ),
        finished_at=record["finished_at"],
    )


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item: pytest.Item) -> None:
    state = item.config._flashinfer_sharding  # type: ignore[attr-defined]
    resources = _gpu_resources(item)
    capacity = os.environ.get("FLASHINFER_GPU_CAPACITY")
    if (
        resources is not None
        and capacity is not None
        and resources.count > int(capacity)
    ):
        pytest.skip(
            RESOURCE_SKIP_PREFIX
            + f"requires {resources.count} GPUs, allocation has {capacity}"
        )
    if resources is not None and resources.architecture is not None:
        import torch

        expected = divmod(resources.architecture, 10)
        if (
            not torch.cuda.is_available()
            or torch.cuda.get_device_capability() != expected
        ):
            pytest.skip(f"requires compute capability {expected}")
        if (
            resources.architecture == 107
            and int((torch.version.cuda or "0").split(".")[0]) < 13
        ):
            pytest.skip("requires CUDA 13+ on Rubin")
    if state["first_case_start"] is None:
        state["first_case_start"] = time.time()


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    report = yield
    if (
        report.skipped
        and _gpu_resources(item) is not None
        and "FLASHINFER_GPU_CAPACITY" in os.environ
    ):
        reason = report.longrepr[2] if isinstance(report.longrepr, tuple) else ""
        if reason.startswith("Skipped: " + RESOURCE_SKIP_PREFIX):
            report.outcome = "failed"
            report.longrepr = f"Declared GPU test did not execute despite its reserved resources: {report.longrepr}"
    return report


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    config = getattr(report, "config", None)
    del config
    # TestReport does not expose Config. The per-process recorder is attached to
    # the plugin module by pytest_runtest_makereport below.
    record = _REPORTS.setdefault(
        report.nodeid,
        {"nodeid": report.nodeid, "setup": 0.0, "call": 0.0, "teardown": 0.0},
    )
    record[report.when] = float(report.duration)
    record[f"{report.when}_outcome"] = report.outcome
    if report.failed:
        diagnostic = str(report.longrepr)
        prior_diagnostic = str(record.get("longrepr", ""))
        record["longrepr"] = (
            f"{prior_diagnostic}\n\n[{report.when} failure]\n{diagnostic}"
            if prior_diagnostic
            else diagnostic
        )
        encoded = diagnostic.encode("utf-8")
        truncated = len(encoded) > 32 * 1024
        if truncated:
            diagnostic = encoded[: 32 * 1024].decode("utf-8", errors="replace")
        _emit_progress(
            "failure",
            nodeid=report.nodeid,
            phase=report.when,
            diagnostic=diagnostic,
            diagnostic_truncated=truncated,
        )


_REPORTS: dict[str, dict[str, Any]] = {}


def _final_outcome(record: dict[str, Any]) -> str:
    outcomes = [
        record.get(f"{phase}_outcome") for phase in ("setup", "call", "teardown")
    ]
    if "failed" in outcomes:
        return "failed"
    if "skipped" in outcomes:
        return "skipped"
    if record.get("call_outcome") == "passed":
        return "passed"
    return "unknown"


def pytest_sessionfinish(
    session: pytest.Session, exitstatus: int | pytest.ExitCode
) -> None:
    now = time.time()
    state = session.config._flashinfer_sharding  # type: ignore[attr-defined]
    state["report_complete"] = now
    result_path = session.config.getoption("--flashinfer-result-json")
    if result_path:
        results = []
        for nodeid in sorted(_REPORTS, key=lambda value: value.encode("utf-8")):
            record = dict(_REPORTS[nodeid])
            record["outcome"] = _final_outcome(record)
            results.append(record)
        atomic_write_json(
            Path(result_path),
            {
                "schema_version": 1,
                "exitstatus": int(exitstatus),
                "results": results,
            },
        )
    telemetry_path = session.config.getoption("--flashinfer-telemetry-json")
    if telemetry_path:
        atomic_write_json(
            Path(telemetry_path),
            {
                "schema_version": 1,
                "process_id": os.getpid(),
                "session_start": state["session_start"],
                "collection_complete": state["collection_complete"],
                "first_case_start": state["first_case_start"],
                "report_complete": state["report_complete"],
                "process_exit": now,
            },
        )
    _REPORTS.clear()
