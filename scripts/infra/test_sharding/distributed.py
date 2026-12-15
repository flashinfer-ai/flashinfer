"""Launch one rank group and retain a complete verdict from every rank."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import shlex
import sys
import xml.etree.ElementTree as ET

from .gpu_resources import GpuResources
from .io import atomic_write_json
from .junit import element_properties, test_suites, testcase_outcome, validate_batch_xml


def has_fixed_rendezvous(*, uses_torchrun: bool) -> bool:
    """Whether independent packed groups must share a caller-owned endpoint."""
    prefix = os.environ.get("TORCHRUN_PREFIX")
    return bool(
        os.environ.get("MASTER_PORT")
        or (uses_torchrun and prefix and "--standalone" not in shlex.split(prefix))
    )


def rank_path(directory: Path, rank: int, kind: str) -> Path:
    return directory / f"rank-{rank}.{kind}"


def _without_rank_count(command: list[str], flags: set[str]) -> list[str]:
    result = []
    arguments = iter(command)
    for argument in arguments:
        if argument in flags:
            next(arguments, None)
        elif argument.split("=", 1)[0] not in flags:
            result.append(argument)
    return result


def launch_command(
    resources: GpuResources,
    pytest_args: list[str],
    *,
    rendezvous_port: int | None = None,
) -> list[str]:
    module = "scripts.infra.test_sharding.distributed"
    if resources.launcher == "torchrun":
        command = _without_rank_count(
            shlex.split(
                os.environ.get("TORCHRUN_PREFIX", "torchrun --standalone --nnodes=1")
            ),
            {"--nproc-per-node", "--nproc_per_node"},
        )
        if rendezvous_port is not None and "--standalone" in command:
            # Standalone replaces MASTER_PORT with a random bootstrap port.
            # Static local rendezvous retains the worker's auxiliary-port block.
            command = [argument for argument in command if argument != "--standalone"]
            command.extend(
                [
                    "--nnodes=1",
                    "--node-rank=0",
                    "--rdzv-backend=static",
                    f"--rdzv-endpoint=127.0.0.1:{rendezvous_port}",
                ]
            )
        return [
            *command,
            f"--nproc-per-node={resources.ranks}",
            "--module",
            module,
            *pytest_args,
        ]
    command = _without_rank_count(
        shlex.split(
            os.environ.get(
                "UNIT_TEST_MPI_PREFIX",
                os.environ.get("PYTEST_COMMAND_PREFIX", "mpirun"),
            )
        ),
        {"-np", "-n", "--np"},
    )
    return [
        *command,
        "-np",
        str(resources.ranks),
        sys.executable,
        "-m",
        module,
        *pytest_args,
    ]


def merge_rank_artifacts(
    xml_path: Path,
    results_path: Path,
    telemetry_path: Path,
    ranks: int,
    nodeids: tuple[str, ...],
    rank_directory: Path,
) -> None:
    cases: dict[str, list[ET.Element]] = {nodeid: [] for nodeid in nodeids}
    rank_results = []
    telemetry = []
    for rank in range(ranks):
        path = rank_path(rank_directory, rank, "xml")
        validation = validate_batch_xml(path, nodeids)
        if not validation.valid:
            raise ValueError(f"rank {rank}: {'; '.join(validation.diagnostics)}")
        root = ET.parse(path).getroot()
        for suite in test_suites(root):
            for case in suite.findall("./testcase"):
                cases[element_properties(case)["pytest_nodeid"]].append(case)
        rank_results.append(
            json.loads(rank_path(rank_directory, rank, "results.json").read_text())
        )
        telemetry.append(
            json.loads(rank_path(rank_directory, rank, "telemetry.json").read_text())
        )
    root = ET.Element("testsuites")
    suite = ET.SubElement(
        root, "testsuite", name="distributed", tests=str(len(nodeids))
    )
    outcomes = {"passed": 0, "skipped": 1, "failed": 2}
    results = []
    for nodeid, records in cases.items():
        # A failure or skip on any rank prevents this case from claiming full coverage.
        index = max(
            range(ranks), key=lambda rank: outcomes[testcase_outcome(records[rank])]
        )
        case = copy.deepcopy(records[index])
        properties = case.find("./properties")
        ET.SubElement(
            properties, "property", name="distributed_ranks", value=str(ranks)
        )
        suite.append(case)
        result = next(
            value
            for value in rank_results[index]["results"]
            if value["nodeid"] == nodeid
        )
        results.append(
            {
                **result,
                "rank_results": [
                    next(
                        value
                        for value in rank_result["results"]
                        if value["nodeid"] == nodeid
                    )
                    for rank_result in rank_results
                ],
            }
        )
    ET.ElementTree(root).write(xml_path, encoding="utf-8", xml_declaration=True)
    atomic_write_json(results_path, {"schema_version": 1, "results": results})
    atomic_write_json(
        telemetry_path,
        {
            **telemetry[0],
            "process_exit": max(value["process_exit"] for value in telemetry),
        },
    )


def main() -> int:
    import pytest

    # Launchers can inherit another launcher's rank variables from a Slurm task.
    rank_names = (
        ("RANK",)
        if os.environ.get("FLASHINFER_TEST_LAUNCHER") == "torchrun"
        else ("OMPI_COMM_WORLD_RANK", "PMI_RANK", "PMIX_RANK", "RANK")
    )
    rank = next(
        (os.environ[name] for name in rank_names if name in os.environ),
        None,
    )
    if rank is None or not rank.isdecimal():
        raise RuntimeError("distributed test launcher did not provide a rank")
    os.environ["FLASHINFER_TEST_RANK"] = rank
    options = {
        "--junitxml": "xml",
        "--flashinfer-result-json": "results.json",
        "--flashinfer-telemetry-json": "telemetry.json",
    }
    directory = Path(os.environ["FLASHINFER_RANK_ARTIFACT_DIR"])
    directory.mkdir(parents=True, exist_ok=True)
    arguments = []
    for argument in sys.argv[1:]:
        name, separator, value = argument.partition("=")
        arguments.append(
            f"{name}={rank_path(directory, int(rank), options[name])}"
            if separator and name in options
            else argument
        )
    return int(pytest.main(arguments))


if __name__ == "__main__":
    raise SystemExit(main())
