import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SCOPE_SH = REPO_ROOT / "scripts" / "infra" / "test_path_scope.sh"


def _filter(test_path: str, files: str) -> str:
    env = os.environ.copy()
    env["TEST_PATH"] = test_path
    result = subprocess.run(
        [
            "bash",
            "-c",
            f'source {SCOPE_SH} && filter_files_by_test_path "$1"',
            "filter_files_by_test_path",
            files,
        ],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    return result.stdout


def test_empty_test_path_keeps_all_files() -> None:
    files = (
        "tests/comm/test_allreduce_unified_api.py "
        "tests/attention/test_parallel_attention.py"
    )
    assert _filter("", files) == files


def test_directory_keeps_nested_files_only() -> None:
    files = (
        "tests/comm/test_allreduce_unified_api.py "
        "tests/comm/test_quantized_allreduce.py "
        "tests/attention/test_parallel_attention.py "
        "tests/gemm/test_multi_gpu_cute_dsl_blockscaled_gemm_fusion.py"
    )
    assert _filter("tests/comm", files) == (
        "tests/comm/test_allreduce_unified_api.py "
        "tests/comm/test_quantized_allreduce.py"
    )


def test_file_token_selects_only_that_file() -> None:
    files = (
        "tests/comm/test_allreduce_unified_api.py "
        "tests/comm/test_quantized_allreduce.py"
    )
    assert (
        _filter("tests/comm/test_quantized_allreduce.py", files)
        == "tests/comm/test_quantized_allreduce.py"
    )


def test_unrelated_paths_select_nothing() -> None:
    files = "tests/comm/test_allreduce_unified_api.py tests/attention/test_parallel_attention.py"
    assert _filter("tests/cli tests/trace_apply", files) == ""


def test_multi_token_union() -> None:
    files = (
        "tests/comm/test_allreduce_unified_api.py "
        "tests/attention/test_parallel_attention.py "
        "tests/gemm/test_multi_gpu_cute_dsl_blockscaled_gemm_fusion.py"
    )
    assert _filter("tests/cli tests/attention", files) == (
        "tests/attention/test_parallel_attention.py"
    )


def test_prefix_does_not_match_sibling_name() -> None:
    files = "tests/comm/foo.py tests/communication/bar.py"
    assert _filter("tests/comm", files) == "tests/comm/foo.py"


@pytest.mark.parametrize(
    "wrapper",
    ["task_test_multi_gpu_comm_kernels.sh", "task_test_multi_node_comm_kernels.sh"],
)
def test_unmatched_scope_does_not_prepare_gpu_dependencies(tmp_path, wrapper):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    for name in (
        wrapper,
        "test_utils.sh",
        "test_path_scope.sh",
        "test_run_status.sh",
        "test_run_status.py",
    ):
        shutil.copy(REPO_ROOT / "scripts/infra" / name, scripts / name)
    marker = tmp_path / "setup-called"
    (scripts / "setup_test_env.sh").write_text(f'touch "{marker}"\nexit 77\n')
    scope = tmp_path / "tests/cli"
    scope.mkdir(parents=True)
    (scope / "test_plain.py").write_text("def test_plain(): pass\n")
    env = dict(
        os.environ,
        PYTHONPATH=str(REPO_ROOT),
        TEST_PATH="tests/cli",
        PIP_CONSTRAINT=os.devnull,
        JUNIT_DIR=str(tmp_path / "junit"),
    )
    result = subprocess.run(
        ["bash", str(scripts / wrapper)],
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert not marker.exists()


@pytest.mark.parametrize("dry_run,absolute", [(False, False), (True, True)])
def test_bi_only_scope_runs_qualifier_instead_of_claiming_an_empty_pass(
    tmp_path, dry_run, absolute
):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    for name in (
        "task_test_multi_gpu_comm_kernels.sh",
        "test_utils.sh",
        "test_path_scope.sh",
        "test_run_status.sh",
        "test_run_status.py",
    ):
        shutil.copy(REPO_ROOT / "scripts/infra" / name, scripts / name)
    marker = tmp_path / "setup-called"
    (scripts / "setup_test_env.sh").write_text(
        f'install_and_verify() {{ touch "{marker}"; }}\n'
    )
    scope = tmp_path / "tests/moe_ep"
    scope.mkdir(parents=True)
    (scope / "test_bf16_megamoe_batch_invariant.py").write_text(
        "import pytest\n@pytest.mark.gpu_resources(count=2, launcher='torchrun', ranks=2)\ndef test_placeholder(): raise AssertionError('qualifier owns this case')\n"
    )
    output = tmp_path / "qualifier-args"
    (scope / "qualify_batch_invariant.py").write_text(
        f'import sys\nfrom pathlib import Path\nPath({str(output)!r}).write_text(" ".join(sys.argv[1:]))\n'
    )
    env = dict(
        os.environ,
        PYTHONPATH=str(REPO_ROOT),
        TEST_PATH=str(scope / "test_bf16_megamoe_batch_invariant.py")
        if absolute
        else "tests/moe_ep/test_bf16_megamoe_batch_invariant.py",
        PIP_CONSTRAINT=os.devnull,
        JUNIT_DIR=str(tmp_path / "junit"),
    )
    result = subprocess.run(
        [
            "bash",
            str(scripts / "task_test_multi_gpu_comm_kernels.sh"),
            *(["--dry-run"] if dry_run else []),
        ],
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    arguments = output.read_text().split()
    assert ("--plan" in arguments) is dry_run
    assert marker.exists() is not dry_run


@pytest.mark.parametrize(
    "paths,cuda,installed",
    [
        ("tests/moe_ep", "13", True),
        ("tests/comm/a.py tests/moe_ep/test_sm107_auto_multirank.py", "13", True),
        ("tests/comm", "13", False),
        ("tests/moe_ep_extra", "13", False),
        ("tests/moe_ep", "12", False),
    ],
)
def test_ep_runtime_setup_matches_the_selected_files(tmp_path, paths, cuda, installed):
    source = (REPO_ROOT / "scripts/infra/setup_test_env.sh").read_text()
    start = source.index("setup_moe_ep_test_env() {")
    end = source.index("\n}\n", start) + 3
    definition = source[start:end]
    script = (
        definition
        + r"""
set -e
REPO_ROOT=/source
TEST_PATH=
LD_LIBRARY_PATH=/existing
python() {
  case "$*" in
    *'import torch'*) printf '%s\n' "$MOCK_CUDA" ;;
    *'import nvidia.nccl'*) printf '%s\n' /wheel/nccl/lib ;;
    *) return 1 ;;
  esac
}
bash() {
  test "$FI_SRC" = /source
  test "$1" = /source/docker/install/build_flashinfer_ep_pytorch.sh
  printf '%s\n' installed > "$INSTALL_LOG"
}
setup_moe_ep_test_env "$SELECTED_FILES"
printf '%s\n' "$LD_LIBRARY_PATH"
"""
    )
    log = tmp_path / "installed"
    result = subprocess.run(
        ["bash", "-c", script],
        check=True,
        text=True,
        capture_output=True,
        env={
            **os.environ,
            "MOCK_CUDA": cuda,
            "SELECTED_FILES": paths,
            "INSTALL_LOG": str(log),
        },
    )
    assert log.exists() is installed
    assert result.stdout.strip() == (
        "/wheel/nccl/lib:/existing" if installed else "/existing"
    )


def test_directory_handoff_preserves_scope_exclusions_and_python_encodings(tmp_path):
    import json
    import shlex
    import sys

    scripts = tmp_path / "scripts"
    scripts.mkdir()
    shutil.copy(
        REPO_ROOT / "scripts/infra/task_test_multi_gpu_comm_kernels.sh", scripts
    )
    (scripts / "test_utils.sh").write_text("""
test_status_begin() { :; }
test_status_complete() { :; }
parse_args() { DRY_RUN=true; EXIT_CODE=0; }
print_test_mode_banner() { :; }
""")
    (scripts / "task_run_unit_tests.sh").write_text(
        f'exec {shlex.quote(sys.executable)} {shlex.quote(str(REPO_ROOT / "scripts/infra/unit_test_runner.py"))} plan "$@"\n'
    )
    scope = tmp_path / "tests/moe_ep"
    scope.mkdir(parents=True)
    for index in range(17):
        source = "import pytest\n@pytest.mark.gpu_resources(count=2)\ndef test_case(): pass\n"
        if index == 0:
            content = source.encode("utf-8-sig")
        elif index == 1:
            content = ("# coding: latin-1\n# café\n" + source).encode("latin-1")
        else:
            content = source.encode()
        (scope / f"test_case_{index}.py").write_bytes(content)
    (scope / "test_bf16_megamoe_batch_invariant.py").write_text(
        "import pytest\n@pytest.mark.gpu_resources(count=4)\ndef test_owned(): pass\nraise AssertionError('qualifier owns collection')\n"
    )
    qualifier = tmp_path / "qualified"
    (scope / "qualify_batch_invariant.py").write_text(
        f"from pathlib import Path\nPath({str(qualifier)!r}).touch()\n"
    )
    result = subprocess.run(
        ["bash", str(scripts / "task_test_multi_gpu_comm_kernels.sh")],
        cwd=tmp_path,
        env=dict(
            os.environ,
            TEST_PATH=str(scope),
            JUNIT_DIR=str(tmp_path / "junit"),
            PYTHONPATH=str(REPO_ROOT),
            PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
            PYTEST_ADDOPTS="",
            MONITOR_TEST_MEMORY="false",
            CUDA_VISIBLE_DEVICES="0,1",
        ),
        text=True,
        capture_output=True,
        timeout=45,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    manifest = json.loads((tmp_path / "junit/multi-gpu/manifest.json").read_text())
    assert len(manifest["plan"]["nodeids"]) == 17
    assert qualifier.exists()


def test_multi_node_dry_run_preserves_execution_reports(tmp_path):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    for name in (
        "task_test_multi_node_comm_kernels.sh",
        "test_utils.sh",
        "test_path_scope.sh",
        "test_run_status.sh",
        "test_run_status.py",
    ):
        shutil.copy(REPO_ROOT / "scripts/infra" / name, scripts)
    suite = tmp_path / "tests/new_backend"
    suite.mkdir(parents=True)
    (suite / "test_group.py").write_text(
        'import pytest\n@pytest.mark.gpu_resources(count=4, launcher="mpi", ranks=4, nodes=(4,))\ndef test_group(): pass\n'
    )
    report = tmp_path / "junit"
    report.mkdir()
    originals = {
        name: name.encode()
        for name in ("run-summary.json", "multi-node.xml", "multi-node.checkpoint.json")
    }
    for name, content in originals.items():
        (report / name).write_bytes(content)
    result = subprocess.run(
        ["bash", str(scripts / "task_test_multi_node_comm_kernels.sh"), "--dry-run"],
        cwd=tmp_path,
        env=dict(
            os.environ,
            TEST_PATH=str(suite),
            JUNIT_DIR=str(report),
            PYTHONPATH=str(REPO_ROOT),
            PIP_CONSTRAINT=os.devnull,
        ),
        text=True,
        capture_output=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert {name: (report / name).read_bytes() for name in originals} == originals
