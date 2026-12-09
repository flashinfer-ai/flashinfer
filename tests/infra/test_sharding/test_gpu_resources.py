"""Exercise resource assignment and distributed receipts through the real coordinator."""

import json
import sys

import pytest

from scripts.infra.test_sharding.models import Plan
from tests.infra.test_sharding.test_runner_cli import _run


MASK = "4,5,6,7"


def test_resource_batches_resume_without_changing_visibility(tmp_path):
    suite = tmp_path / "suite"
    suite.mkdir()
    (suite / "test_multi.py").write_text("""
import os
import pytest
@pytest.mark.parametrize("count", [pytest.param(2, marks=pytest.mark.gpu_resources(count=2)), pytest.param(4, marks=pytest.mark.gpu_resources(count=4))])
def test_group(count):
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ",".join("4567"[:count])
""")
    (suite / "test_isolated.py").write_text("""
import os
import pytest
pytestmark = pytest.mark.node_exclusive
def test_one_gpu():
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "4"
""")
    env = {"CUDA_VISIBLE_DEVICES": MASK}
    first = _run(tmp_path, "run", suite, "--workers", "4", env_override=env)
    assert first.returncode == 0, first.stdout + first.stderr
    manifest = json.loads((tmp_path / "junit/manifest.json").read_text())
    plan = Plan.from_dict(manifest["plan"])
    assert {
        batch.gpu_resources.count
        for unit in plan.units
        for batch in unit.batches
        if batch.gpu_resources
    } == {2, 4}
    resumed = _run(tmp_path, "run", suite, "--workers", "4", env_override=env)
    assert resumed.returncode == 0, resumed.stdout + resumed.stderr
    assert "PYTEST BATCH START" not in resumed.stdout


@pytest.mark.parametrize(
    "reason,failed",
    [
        ("GPU resource requirement unmet: requires 2 physical GPUs", True),
        (
            "GPU resource requirement unmet: requires mpi launch with at least 2 ranks",
            True,
        ),
        ("needs >= 80 GiB free VRAM", False),
        ("world_size 2 is greater than available_gpus 1", False),
    ],
)
def test_only_resource_guard_skips_fail_reserved_cases(tmp_path, reason, failed):
    suite = tmp_path / "suite"
    suite.mkdir()
    (suite / "test_skip.py").write_text(f"""
import pytest
@pytest.mark.gpu_resources(count=2)
def test_wrong_skip():
    pytest.skip({reason!r})
""")
    result = _run(tmp_path, "run", suite, env_override={"CUDA_VISIBLE_DEVICES": MASK})
    assert result.returncode == int(failed), result.stdout + result.stderr
    summary = json.loads((tmp_path / "junit/run-summary.json").read_text())
    assert summary["outcomes"]["failed" if failed else "skipped"] == 1


def test_modes_partition_new_tests_outside_comm(tmp_path):
    suite = tmp_path / "attention"
    suite.mkdir()
    (suite / "test_cases.py").write_text("""
import os
import pytest
from tests.comm.test_helpers.distributed import gpu_cases
@pytest.mark.parametrize("count", [1])
def test_ordinary(count):
    assert len(os.environ["CUDA_VISIBLE_DEVICES"].split(",")) == count
@pytest.mark.parametrize("count", gpu_cases([2]))
def test_resources(count):
    assert len(os.environ["CUDA_VISIBLE_DEVICES"].split(",")) == count
""")
    with (suite / "test_cases.py").open("a") as stream:
        stream.write("""
@pytest.mark.gpu_resources(count=2, launcher="torchrun", ranks=2, nodes=(2,))
def test_remote_only():
    assert False, "a local job must not execute cross-node-only cases"
""")
    for mode in ("all", "single", "multi"):
        result = _run(
            tmp_path / mode,
            "run",
            suite,
            "--gpu-mode",
            mode,
            env_override={"CUDA_VISIBLE_DEVICES": MASK},
        )
        assert result.returncode == 0, result.stdout + result.stderr
        summary = json.loads((tmp_path / mode / "junit/run-summary.json").read_text())
        assert (
            summary["planned_nodes"]
            == summary["outcomes"]["passed"]
            == (2 if mode == "all" else 1)
        )


@pytest.mark.parametrize(
    "marker",
    [
        "",
        "@pytest.mark.gpu_resources(count=1)",
        "@pytest.mark.gpu_resources(count=2, launcher='torchrun', ranks=2, nodes=(2,))",
    ],
)
def test_multi_mode_accepts_empty_local_selection(tmp_path, marker):
    suite = tmp_path / "suite"
    suite.mkdir()
    (suite / "test_cases.py").write_text(
        f"import pytest\n{marker}\ndef test_other_mode():\n    assert False\n"
    )
    result = _run(
        tmp_path,
        "run",
        suite,
        "--gpu-mode",
        "multi",
        env_override={"CUDA_VISIBLE_DEVICES": MASK},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    summary = json.loads((tmp_path / "junit/run-summary.json").read_text())
    assert summary["planned_nodes"] == 0


@pytest.mark.parametrize(
    "launcher,fault",
    [
        ("mpi", ""),
        ("torchrun", ""),
        ("mpi", "failure"),
        ("torchrun", "missing"),
        ("mpi", "inherited-rank"),
        ("mpi", "inherited-pmi-rank"),
        ("torchrun", "inherited-mpi-rank"),
    ],
)
def test_external_launch_requires_every_rank(tmp_path, launcher, fault):
    adapter = tmp_path / "launcher.py"
    adapter.write_text("""
import os, subprocess, sys
args = sys.argv[1:]
if args[0] == "-np":
    count = int(args[1]); command = args[2:]; mpi = True
else:
    count = int(args[0].split("=")[1]); command = [sys.executable, "-m", *args[2:]]; mpi = False
children = []
for rank in range(count):
    if rank == 1 and os.environ["FAULT"] == "missing":
        continue
    env = dict(os.environ)
    if mpi:
        if os.environ["FAULT"] == "inherited-pmi-rank":
            env.update(PMI_RANK=str(rank), PMI_SIZE=str(count))
        else:
            env.update(OMPI_COMM_WORLD_RANK=str(rank), OMPI_COMM_WORLD_SIZE=str(count))
    else:
        env.update(RANK=str(rank), WORLD_SIZE=str(count), LOCAL_RANK=str(rank), LOCAL_WORLD_SIZE=str(count))
    children.append(subprocess.Popen(command, env=env))
raise SystemExit(max(child.wait() for child in children))
""")
    suite = tmp_path / "suite"
    suite.mkdir()
    (suite / "test_ranks.py").write_text(f"""
import os
import pytest
@pytest.mark.gpu_resources(count=2, launcher={launcher!r}, ranks=2)
def test_rank():
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "4,5"
    rank = int(os.environ.get("OMPI_COMM_WORLD_RANK", os.environ.get("PMI_RANK")) if {launcher!r} == "mpi" else os.environ["RANK"])
    assert os.environ["FLASHINFER_TEST_RANK"] == str(rank)
    assert not (rank == 1 and os.environ["FAULT"] == "failure"), "rank one failed"
""")
    result = _run(
        tmp_path,
        "run",
        suite,
        env_override={
            "CUDA_VISIBLE_DEVICES": MASK,
            "FAULT": fault,
            **(
                {"RANK": "7"}
                if fault in ("inherited-rank", "inherited-pmi-rank")
                else {}
            ),
            **({"OMPI_COMM_WORLD_RANK": "7"} if fault == "inherited-mpi-rank" else {}),
            "UNIT_TEST_MPI_PREFIX": f"{sys.executable} {adapter}",
            "TORCHRUN_PREFIX": f"{sys.executable} {adapter}",
        },
    )
    if fault == "missing":
        assert result.returncode != 0
        assert "rank 1" in result.stdout
    else:
        assert result.returncode == (1 if fault == "failure" else 0), (
            result.stdout + result.stderr
        )
        summary = json.loads((tmp_path / "junit/run-summary.json").read_text())
        assert summary["outcomes"]["failed" if fault == "failure" else "passed"] == 1


def test_single_mode_rejects_unroutable_dynamic_declarations(tmp_path):
    suite = tmp_path / "suite"
    suite.mkdir()
    (suite / "test_dynamic.py").write_text("""
import pytest
resource = getattr(pytest.mark, "gpu_resources")
@resource(count=2)
def test_case():
    pass
""")
    result = _run(
        tmp_path,
        "run",
        suite,
        "--gpu-mode",
        "single",
        env_override={"CUDA_VISIBLE_DEVICES": MASK},
    )
    assert result.returncode == 3
    assert "not discoverable" in result.stdout + result.stderr


@pytest.mark.parametrize(
    "cuda,capability,executed",
    [("13.4", (10, 7), 1), ("12.9", (10, 7), 0), ("13.4", (10, 0), 0), (None, None, 0)],
)
def test_architecture_requirement_gates_execution(tmp_path, cuda, capability, executed):
    suite = tmp_path / "suite"
    suite.mkdir()
    (suite / "torch.py").write_text(
        f"from types import SimpleNamespace\nversion = SimpleNamespace(cuda={cuda!r})\ncuda = SimpleNamespace(is_available=lambda: {capability is not None}, get_device_capability=lambda: {capability!r})\n"
    )
    (suite / "test_arch.py").write_text("""
import os
import pytest
pytestmark = pytest.mark.gpu_resources(count=2, architecture=107)
def test_rubin():
    assert os.environ["CUTE_DSL_ARCH"] == "sm_107a"
    assert os.environ["FAIL_ON_DISTRIBUTED_SKIP"] == "1"
""")
    result = _run(
        tmp_path,
        "run",
        suite,
        env_override={"CUDA_VISIBLE_DEVICES": MASK, "PYTHONPATH": str(suite)},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    summary = json.loads((tmp_path / "junit/run-summary.json").read_text())
    assert summary["outcomes"]["passed"] == executed


@pytest.mark.parametrize("launcher", ["mpi", "torchrun"])
def test_unavailable_allocation_skips_before_launching_ranks(tmp_path, launcher):
    suite = tmp_path / "suite"
    suite.mkdir()
    (suite / "test_capacity.py").write_text(f"""
import pytest
@pytest.mark.gpu_resources(count=4, launcher={launcher!r}, ranks=4)
@pytest.mark.parametrize("case", [0, 1])
def test_capacity(case):
    raise AssertionError("unavailable cases must not execute")
""")
    result = _run(
        tmp_path,
        "run",
        suite,
        env_override={
            "CUDA_VISIBLE_DEVICES": "0",
            "UNIT_TEST_MPI_PREFIX": "/not-a-launcher",
            "TORCHRUN_PREFIX": "/not-a-launcher",
        },
    )
    assert result.returncode == 0, result.stdout + result.stderr
    summary = json.loads((tmp_path / "junit/run-summary.json").read_text())
    assert summary["outcomes"]["skipped"] == 2
    assert summary["synthetic"] == 0


def test_invalid_environment_mode_fails_but_explicit_mode_overrides_it(tmp_path):
    suite = tmp_path / "suite"
    suite.mkdir()
    (suite / "test_mode.py").write_text(
        "import pytest\n@pytest.mark.gpu_resources(count=2)\ndef test_mode(): pass\n"
    )
    env = {"CUDA_VISIBLE_DEVICES": MASK, "UNIT_TEST_GPU_MODE": "mutli"}
    bad = _run(tmp_path / "bad", "plan", suite, env_override=env)
    assert bad.returncode != 0
    assert "invalid GPU mode" in bad.stdout + bad.stderr
    good = _run(
        tmp_path / "good", "plan", suite, "--gpu-mode", "multi", env_override=env
    )
    assert good.returncode == 0, good.stdout + good.stderr


@pytest.mark.parametrize("mode", ["all", "single"])
def test_exclusions_prevent_imports_and_discovery_in_every_collection_partition(
    tmp_path, mode
):
    suite = tmp_path / "suite"
    suite.mkdir()
    (suite / "test_keep.py").write_text("def test_keep(): pass\n")
    (suite / "test_moe_ep_sm120_keep_mega_multirank.py").write_text(
        "def test_keep_isolated(): pass\n"
    )
    (suite / "test_keep_architecture.py").write_text("""
import os
import pytest
assert os.environ["CUTE_DSL_ARCH"] == "sm_107a"
@pytest.mark.gpu_resources(count=1, architecture=107)
def test_keep_architecture(): pass
""")
    excluded = [
        tmp_path / "test_explicit.py",
        suite / "test_invalid.py",
        suite / "test_moe_ep_sm90_pull_fp8_mega_multirank.py",
        suite / "test_invalid_architecture.py",
    ]
    for path in excluded:
        path.write_text("""
import pytest
pytestmark = pytest.mark.gpu_resources(count=2, architecture=107)
raise RuntimeError("excluded module was imported")
""")
    excluded_directory = suite / "excluded"
    excluded_directory.mkdir()
    (excluded_directory / "test_invalid_syntax.py").write_text("not valid Python (\n")
    exclusions = [
        arg
        for path in [*excluded, excluded_directory]
        for arg in ("--exclude-test-path", str(path))
    ]
    result = _run(
        tmp_path,
        "plan",
        suite,
        "--test-path",
        str(excluded[0]),
        str(suite),
        "--gpu-mode",
        mode,
        *exclusions,
        env_override={"CUDA_VISIBLE_DEVICES": MASK},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    plan = Plan.from_dict(
        json.loads((tmp_path / "junit/manifest.json").read_text())["plan"]
    )
    # Collection and execution must retain the same root even when the first
    # requested path is excluded.
    assert "suite/test_keep.py::test_keep" in {node.nodeid for node in plan.nodes}
    assert {node.nodeid.rsplit("::", 1)[-1] for node in plan.nodes} == {
        "test_keep",
        "test_keep_isolated",
        "test_keep_architecture",
    }
