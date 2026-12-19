"""Run real wrappers as simulated Slurm tasks, without CUDA or cluster access."""

from contextlib import suppress
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import uuid

import pytest

ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize(
    "fault",
    [
        "",
        "gloo",
        "default-id",
        "ci-id",
        "startup-skew",
        "mismatch",
        "skip",
        "crash",
        "missing",
        "mpi",
        "assert",
        "nan",
        "collect-crash",
    ],
)
def test_existing_ranks_select_together_and_stop_on_peer_failure(tmp_path, fault):
    if fault == "gloo":
        pytest.importorskip("torch")
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    for name in (
        "task_test_multi_node_comm_kernels.sh",
        "test_utils.sh",
        "test_path_scope.sh",
        "test_run_status.sh",
        "test_run_status.py",
    ):
        shutil.copy(ROOT / "scripts/infra" / name, scripts / name)
    (scripts / "setup_test_env.sh").write_text("install_and_verify() { :; }\n")
    suite = tmp_path / "tests/new_backend"
    suite.mkdir(parents=True)
    (suite / "conftest.py").write_text("""
import os, socket, sys
if os.environ["FAULT"] == "collect-crash":
    os._exit(139)
from types import SimpleNamespace
if os.environ["FAULT"] == "assert":
    # Simulate losing the separate summary write after a durable checkpoint.
    import __main__
    _write = __main__.atomic_write_json
    def _checkpoint_only(path, value):
        if path.name == "run-summary.json" and value.get("outcomes", {}).get("failed"):
            return
        _write(path, value)
    __main__.atomic_write_json = _checkpoint_only
socket.gethostname = lambda: "node-" + os.environ["RANK"]
if os.environ["FAULT"] == "mpi":
    sys.modules["mpi4py"] = SimpleNamespace(MPI=SimpleNamespace(COMM_WORLD=SimpleNamespace(Get_size=lambda: 1, Get_rank=lambda: 0)))
""")
    (suite / "test_group.py").write_text("""
import os, time
from pathlib import Path
import pytest
rank = int(os.environ["RANK"])
launcher = "mpi" if os.environ["FAULT"] == "mpi" else "torchrun"
@pytest.fixture
def ready():
    if os.environ["FAULT"] == "skip" and rank == 1:
        pytest.skip("only this rank skipped setup")
placement = dict(nodes=(1, 2))
@pytest.mark.gpu_resources(count=2, launcher=launcher, ranks=2, **placement)
@pytest.mark.parametrize("case", [rank] if os.environ["FAULT"] == "mismatch" else [0, 1])
def test_group(case, ready):
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "5"
    os.fstat(int(os.environ["PMI_FD"]))
    Path("entered-" + str(rank)).touch()
    if os.environ["FAULT"] == "assert" and case == 1:
        if rank == 1:
            assert False, "intentional distributed assertion\\x00"
        time.sleep(60)
    if os.environ["FAULT"] == "gloo":
        import torch
        import torch.distributed as dist
        dist.init_process_group("gloo", init_method=(Path.cwd() / f"rendezvous-{case}").as_uri(), rank=rank, world_size=2)
        try:
            value = torch.tensor(rank + 1)
            dist.all_reduce(value)
            assert value.item() == 3
        finally:
            dist.destroy_process_group()
    if os.environ["FAULT"] == "crash":
        if rank == 1:
            import subprocess, sys
            subprocess.Popen([sys.executable, "-c", "import os, signal, time; from pathlib import Path; signal.signal(signal.SIGTERM, signal.SIG_IGN); Path('descendant.pid').write_text(str(os.getpid())); time.sleep(60)"])
            while not Path("descendant.pid").exists():
                time.sleep(0.01)
            os._exit(139)
        time.sleep(60)
def test_ordinary_must_not_run():
    assert False
""")
    descriptor, write_descriptor = os.pipe()
    env = dict(
        os.environ,
        PYTHONPATH=str(ROOT),
        PYTEST_ADDOPTS="",
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        PIP_CONSTRAINT=os.devnull,
        MAX_JOBS="1",
        CUDA_VISIBLE_DEVICES="5,7",
        WORLD_SIZE="2",
        LOCAL_RANK="0",
        SLURM_NTASKS_PER_NODE="1",
        FLASHINFER_DISTRIBUTED_RUN_ID=uuid.uuid4().hex,
        UNIT_TEST_DISTRIBUTED_TIMEOUT_SECONDS="3",
        UNIT_TEST_DISTRIBUTED_STARTUP_TIMEOUT_SECONDS="3",
        UNIT_TEST_TIMEOUT_SECONDS="15",
        TEST_PATH=str(suite),
        FAULT=fault,
        PMI_FD=str(descriptor),
    )
    if fault == "default-id":
        env.pop("FLASHINFER_DISTRIBUTED_RUN_ID")
        env.update(SLURM_JOB_ID="123", SLURM_STEP_ID="4")
    if fault == "ci-id":
        env.pop("FLASHINFER_DISTRIBUTED_RUN_ID")
        env.pop("SLURM_JOB_ID", None)
        env.update(CI_JOB_ID="456")
    if fault == "startup-skew":
        env.update(
            UNIT_TEST_DISTRIBUTED_TIMEOUT_SECONDS="1",
            UNIT_TEST_DISTRIBUTED_STARTUP_TIMEOUT_SECONDS="6",
        )
    if fault == "nan":
        env.update(
            UNIT_TEST_DISTRIBUTED_TIMEOUT_SECONDS="nan", UNIT_TEST_TIMEOUT_SECONDS="nan"
        )
    children, logs = [], []
    started = time.monotonic()
    try:
        for rank in range(1 if fault == "missing" else 2):
            if fault == "startup-skew" and rank == 1:
                time.sleep(2)
            report = tmp_path / "junit" / f"rank-{rank}"
            if fault == "collect-crash":
                report.mkdir(parents=True)
                (report / "multi-node.checkpoint.json").write_text(
                    json.dumps(dict(xml="<old-results />", summary={}))
                )
            rank_env = dict(
                env,
                RANK=str(rank),
                JUNIT_DIR=str(report),
                UNIT_TEST_RUN_STATUS_DIR=str(report / "status"),
            )
            log = (tmp_path / f"rank-{rank}.log").open("w+")
            logs.append(log)
            children.append(
                subprocess.Popen(
                    ["bash", str(scripts / "task_test_multi_node_comm_kernels.sh")],
                    cwd=tmp_path,
                    env=rank_env,
                    pass_fds=(descriptor,),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            )
        statuses = [child.wait(timeout=25) for child in children]
        output = ""
        for log in logs:
            log.seek(0)
            output += log.read()
        if fault not in ("", "gloo", "default-id", "ci-id", "startup-skew"):
            assert all(status != 0 for status in statuses), output
            assert time.monotonic() - started < 20
            if fault in ("mismatch", "skip", "mpi", "missing", "nan"):
                assert not list(tmp_path.glob("entered-*")), output
            if fault == "collect-crash":
                assert not list((tmp_path / "junit").glob("rank-*/multi-node.xml")), (
                    output
                )
            if fault == "assert":
                import xml.etree.ElementTree as ET

                report = tmp_path / "junit/rank-1"
                summary = json.loads((report / "run-summary.json").read_text())
                assert (
                    summary["outcomes"]["passed"] == summary["outcomes"]["failed"] == 1
                )
                receipt = json.loads((report / "status/script-result.json").read_text())
                assert receipt["tests_executed"] == 2
                assert receipt["complete"] is False
                failures = list(ET.parse(report / "multi-node.xml").iter("failure"))
                assert any(
                    "intentional distributed assertion" in (failure.text or "")
                    for failure in failures
                )
                abort = next((tmp_path / "junit").glob("distributed-*/abort-1.json"))
                assert "intentional distributed assertion" in abort.read_text()
            if fault == "crash":
                pid = int((tmp_path / "descendant.pid").read_text())
                state = Path(f"/proc/{pid}/stat")
                assert not state.exists() or state.read_text().split(") ", 1)[
                    1
                ].startswith("Z"), output
        else:
            assert statuses == [0, 0], output
            for rank in range(2):
                result = json.loads(
                    (
                        tmp_path / f"junit/rank-{rank}/status/script-result.json"
                    ).read_text()
                )
                assert result["complete"] is True
                assert result["tests_executed"] == 2
            assert len(list(tmp_path.glob("entered-*"))) == 2
    finally:
        descendant = tmp_path / "descendant.pid"
        if descendant.exists():
            with suppress(ProcessLookupError):
                os.kill(int(descendant.read_text()), signal.SIGKILL)
        for child in children:
            if child.poll() is None:
                child.kill()
            child.wait()
        for log in logs:
            log.close()
        os.close(descriptor)
        os.close(write_descriptor)


def test_wrapper_exports_default_junit_directory(tmp_path):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    for name in (
        "task_test_multi_node_comm_kernels.sh",
        "test_utils.sh",
        "test_path_scope.sh",
        "test_run_status.sh",
        "test_run_status.py",
    ):
        shutil.copy(ROOT / "scripts/infra" / name, scripts / name)
    (scripts / "setup_test_env.sh").write_text("install_and_verify() { :; }\n")
    executable = tmp_path / "python"
    executable.write_text(f"""#!{sys.executable}
import os, sys
from pathlib import Path
if sys.argv[2] == "scripts.infra.test_sharding.discovery":
    print("tests/test_rank.py")
else:
    assert Path(os.environ["JUNIT_DIR"]) == Path.cwd() / "junit"
    Path("executed").touch()
""")
    executable.chmod(0o755)
    env = dict(
        os.environ,
        PATH=f"{tmp_path}:{os.environ['PATH']}",
        MAX_JOBS="1",
        PIP_CONSTRAINT=os.devnull,
    )
    for key in ("JUNIT_DIR", "TEST_PATH", "UNIT_TEST_RUN_STATUS_DIR"):
        env.pop(key, None)
    result = subprocess.run(
        ["bash", str(scripts / "task_test_multi_node_comm_kernels.sh")],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert (tmp_path / "executed").exists()
