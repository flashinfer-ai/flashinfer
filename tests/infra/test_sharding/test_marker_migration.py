"""Exercise migrated direct-pytest and qualification selection without CUDA."""

import ast
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import xml.etree.ElementTree as ET

import pytest

ROOT = Path(__file__).resolve().parents[3]


def _suite(tmp_path):
    # Keep the actual root selection hooks while replacing GPU/package imports.
    tree = ast.parse((ROOT / "tests/conftest.py").read_text())
    hooks = "\n\n".join(
        ast.unparse(node)
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name in {"pytest_addoption", "pytest_collection_modifyitems"}
    )
    (tmp_path / "conftest.py").write_text(
        """
import os, sys, pytest
from types import SimpleNamespace
cuda = SimpleNamespace(is_available=lambda: True, device_count=lambda: 2, get_device_capability=lambda _: (10, 0))
torch = SimpleNamespace(cuda=cuda, version=SimpleNamespace(cuda="13.0"), int64=object())
sys.modules["torch"] = torch
sys.modules["flashinfer.moe_ep"] = SimpleNamespace(available_backends=lambda: [])
"""
        + hooks
        + """
def pytest_configure(config):
    config.addinivalue_line("markers", "gpu_resources: test GPU requirements")
    config.addinivalue_line("markers", "arch_blackwell: test architecture")
    config.addinivalue_line("markers", "megamoe_bi: strict BI qualification")
"""
    )
    (tmp_path / "test_cases.py").write_text(
        """
import pytest
def test_ordinary(): pass
@pytest.mark.gpu_resources(count=2)
def test_local_devices(): pass
@pytest.mark.gpu_resources(count=4, launcher="torchrun", ranks=4)
def test_torchrun(): pass
@pytest.mark.gpu_resources(count=4, launcher="mpi", ranks=4)
def test_mpi(): pass
@pytest.mark.gpu_resources(count=1, launcher="torchrun", ranks=4)
def test_shared_gpu(): pass
"""
    )


def _environment(world=None, mpi=None):
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in ("WORLD_SIZE", "OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_SIZE")
    }
    env.pop("FLASHINFER_GPU_CAPACITY", None)
    env.update(
        PYTHONPATH=str(ROOT),
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        PYTEST_ADDOPTS="",
        FAIL_ON_DISTRIBUTED_SKIP="0",
    )
    if world:
        env["WORLD_SIZE"] = world
    if mpi:
        env["OMPI_COMM_WORLD_SIZE"] = mpi
    return env


def _run(tmp_path, *arguments, world=None, mpi=None, capacity=None):
    env = _environment(world, mpi)
    if capacity is not None:
        env["FLASHINFER_GPU_CAPACITY"] = str(capacity)
    if "--collect-only" in arguments:
        env["FAIL_ON_DISTRIBUTED_SKIP"] = "1"
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "scripts.infra.test_sharding.pytest_plugin",
            f"--confcutdir={tmp_path}",
            f"--junitxml={tmp_path / 'results.xml'}",
            *arguments,
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )


@pytest.mark.parametrize(
    "mode,world,mpi,passed,skipped",
    [
        (
            "all",
            None,
            None,
            {"ordinary", "local_devices"},
            {"torchrun", "mpi", "shared_gpu"},
        ),
        ("single", "4", "4", {"ordinary"}, set()),
        ("multi", None, "4", {"local_devices", "mpi"}, {"torchrun", "shared_gpu"}),
    ],
)
def test_direct_modes_use_requirements(tmp_path, mode, world, mpi, passed, skipped):
    _suite(tmp_path)
    result = _run(
        tmp_path, "--gpu-resources-mode", mode, "test_cases.py", world=world, mpi=mpi
    )
    assert result.returncode == 0, result.stdout + result.stderr
    cases = list(ET.parse(tmp_path / "results.xml").iter("testcase"))
    assert {
        case.attrib["name"].removeprefix("test_")
        for case in cases
        if case.find("skipped") is None
    } == passed
    assert {
        case.attrib["name"].removeprefix("test_")
        for case in cases
        if case.find("skipped") is not None
    } == skipped


@pytest.mark.parametrize("case", ["local_devices", "torchrun", "mpi"])
def test_reserved_resource_guards_fail_instead_of_skipping(tmp_path, case):
    _suite(tmp_path)
    if case == "local_devices":
        source = tmp_path / "conftest.py"
        source.write_text(
            source.read_text().replace(
                "device_count=lambda: 2", "device_count=lambda: 1"
            )
        )
    result = _run(tmp_path, f"test_cases.py::test_{case}", capacity=4)
    assert result.returncode == 1, result.stdout + result.stderr
    case_result = next(ET.parse(tmp_path / "results.xml").iter("testcase"))
    assert case_result.find("error") is not None
    assert case_result.find("skipped") is None


def test_bi_qualification_plan_runs_without_site_packages(tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            str(ROOT / "tests/moe_ep/qualify_batch_invariant.py"),
            "--suite",
            "multi",
            "--output-dir",
            str(tmp_path),
            "--plan",
        ],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    plan = json.loads(result.stdout)
    assert plan["status"] == "planned"
    assert [stage["suite"] for stage in plan["stages"]] == ["multi"]


@pytest.mark.parametrize("mode,expected", [("single", 1), ("multi", 5)])
def test_qualification_worker_selects_the_requested_resource_mode(
    tmp_path, mode, expected
):
    _suite(tmp_path)
    source = tmp_path / "test_cases.py"
    source.write_text(
        source.read_text()
        + """
from tests.comm.test_helpers.distributed import gpu_cases
@pytest.mark.megamoe_bi
@pytest.mark.parametrize("ep_world_size", gpu_cases([2, 4], launcher="torchrun"))
@pytest.mark.parametrize("kind", ["bf16", "nvfp4"])
def test_sized_ep(ep_world_size, kind): pass
"""
    )
    bootstrap = tmp_path / "qualify.py"
    bootstrap.write_text(
        f"""
import sys
from types import SimpleNamespace
sys.modules["torch"] = SimpleNamespace(cuda=SimpleNamespace(set_device=lambda _: None))
from tests.moe_ep import qualify_batch_invariant as qualify
qualify.preflight_gpu = lambda *args: "sm_100"
qualify.suite_files = lambda *args: ["test_cases.py"]
qualify.worker(SimpleNamespace(suite={mode!r}, output_dir={str(tmp_path / "qualified")!r}, arch=None, families=("bf16",)))
"""
    )
    env = _environment(
        "4" if mode == "multi" else None, "4" if mode == "multi" else None
    )
    env["FAIL_ON_DISTRIBUTED_SKIP"] = "1"
    result = subprocess.run(
        [sys.executable, str(bootstrap)],
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads((tmp_path / "qualified/rank-0.json").read_text())
    assert report["passed"] == expected
    assert not report["skipped"]

    ep_cases = [
        case.attrib["name"]
        for case in ET.parse(tmp_path / "qualified/rank-0.xml").iter("testcase")
        if case.attrib["name"].startswith("test_sized_ep")
    ]
    assert ep_cases == (["test_sized_ep[bf16-4]"] if mode == "multi" else [])


def test_native_collection_retains_unlaunched_rank_requirements(tmp_path):
    _suite(tmp_path)
    result = _run(
        tmp_path,
        "--collect-only",
        "--flashinfer-collection-json=collection.json",
        "test_cases.py",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    nodes = json.loads((tmp_path / "collection.json").read_text())["nodes"]
    assert len(nodes) == 5
    assert {
        node["gpu_resources"]["launcher"] for node in nodes if node["gpu_resources"]
    } == {"self", "torchrun", "mpi"}


def test_native_batch_deselects_other_launchers_before_strict_checks(tmp_path):
    _suite(tmp_path)
    (tmp_path / "selected.json").write_text(
        json.dumps(["test_cases.py::test_ordinary"])
    )
    result = _run(
        tmp_path,
        "--collect-only",
        "--flashinfer-node-file=selected.json",
        "test_cases.py",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "1/5 tests collected" in result.stdout


def test_sm103_fixture_keeps_ep1_and_ep8_coverage_separate(tmp_path):
    _suite(tmp_path)
    (tmp_path / "test_cases.py").write_text(
        (ROOT / "tests/moe_ep/test_moe_ep_sm103_w4a16_cake_mega.py").read_text()
    )
    for mode, count in (("single", 1), ("multi", 8)):
        result = _run(
            tmp_path,
            "--collect-only",
            "--flashinfer-collection-json=collection.json",
            "--gpu-resources-mode",
            mode,
            "test_cases.py",
        )
        assert result.returncode == 0, result.stdout + result.stderr
        nodes = json.loads((tmp_path / "collection.json").read_text())["nodes"]
        assert nodes and {node["gpu_resources"]["count"] for node in nodes} == {count}
        wide_scan = any(
            "test_world1_rows_past_the_scan_bound" in node["nodeid"] for node in nodes
        )
        assert wide_scan is (mode == "single")


def test_communication_cases_retain_two_and_four_rank_declarations(tmp_path):
    _suite(tmp_path)
    source = (ROOT / "tests/moe_ep/test_moe_ep_communication_multirank.py").read_text()
    source = source.replace(
        "from ._mpi_launch import", "from tests.moe_ep._mpi_launch import"
    )
    (tmp_path / "test_cases.py").write_text(source)
    result = _run(
        tmp_path,
        "--collect-only",
        "--flashinfer-collection-json=collection.json",
        "test_cases.py",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    nodes = json.loads((tmp_path / "collection.json").read_text())["nodes"]
    by_function = {}
    for node in nodes:
        resources = node["gpu_resources"]
        assert resources["launcher"] == "torchrun"
        assert resources["ranks"] == resources["count"]
        by_function.setdefault(node["base_function"], set()).add(resources["ranks"])
    assert len(by_function) == 10
    assert all(ranks == {2, 4} for ranks in by_function.values())


@pytest.mark.parametrize(
    "filename,expected",
    [
        (
            "test_ulysses_communicator.py",
            {
                "test_pcie_dependency_probe_requires_development_headers": {1},
                "test_out_storage_overlap_is_rejected_before_backend_launch": {1},
                "test_forced_portable_nvlink_kernel": {2},
                "test_api_auto_ws3_falls_back_to_nccl": {3},
                "test_correctness_forced_pcie_ws8_all_p2p": {8},
                "test_correctness_forced_nvlink": {2, 4, 6, 8},
            },
        ),
        (
            "test_trtllm_allreduce_fusion_mxfp8.py",
            {
                "test_allreduce_fusion_mxfp8_unified_api": {2},
                "test_trtllm_allreduce_fusion_mxfp8": {2, 4, 8},
            },
        ),
        (
            "test_pcie_ipc_compatibility.py",
            {
                "test_pcie_ipc_module_loads_on_non_sm120": {1},
                "test_pcie_ipc_original_paths_and_graphs_on_non_sm120": {4, 8},
            },
        ),
    ],
)
def test_mixed_comm_files_assign_resources_per_case(tmp_path, filename, expected):
    _suite(tmp_path)
    # Collect the real scheduling declarations without importing CUDA backends
    # or running the kernels. Unrelated parameter axes do not affect resources.
    tree = ast.parse((ROOT / "tests/comm" / filename).read_text())
    declarations = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "pytestmark" for t in node.targets
        ):
            declarations.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
            node.decorator_list = [
                d
                for d in node.decorator_list
                if "gpu_resources" in ast.unparse(d) or "gpu_cases(" in ast.unparse(d)
            ]
            node.args = ast.arguments(
                posonlyargs=[],
                args=(
                    [ast.arg(arg="world_size")]
                    if any("gpu_cases(" in ast.unparse(d) for d in node.decorator_list)
                    else []
                ),
                kwonlyargs=[],
                kw_defaults=[],
                defaults=[],
            )
            # Multi-axis GPU parameters keep their argument names.
            for d in node.decorator_list:
                if isinstance(d, ast.Call) and "gpu_cases(" in ast.unparse(d):
                    names = ast.literal_eval(d.args[0])
                    names = names.split(",") if isinstance(names, str) else names
                    node.args.args = [ast.arg(arg=name.strip()) for name in names]
            node.body = [ast.Pass()]
            declarations.append(node)
    tree.body = declarations
    source = (
        "import pytest\nfrom tests.comm.test_helpers.distributed import gpu_cases\n"
        + ast.unparse(ast.fix_missing_locations(tree))
    )
    (tmp_path / "test_cases.py").write_text(source)
    for mode in ("single", "multi"):
        result = _run(
            tmp_path,
            "--collect-only",
            "--gpu-resources-mode",
            mode,
            "--flashinfer-collection-json=collection.json",
            "test_cases.py",
        )
        assert result.returncode in (0, 5), result.stdout + result.stderr
        nodes = json.loads((tmp_path / "collection.json").read_text())["nodes"]
        by_function = {}
        for node in nodes:
            count = (node["gpu_resources"] or {}).get("count", 1)
            by_function.setdefault(node["base_function"].split("::")[-1], set()).add(
                count
            )
        for function, counts in expected.items():
            selected = {n for n in counts if (n > 1) == (mode == "multi")}
            assert by_function.get(function, set()) == selected


def _bi_suite(tmp_path, *, capability=(10, 0), check_reports=False):
    _suite(tmp_path)
    conftest = tmp_path / "conftest.py"
    conftest.write_text(
        conftest.read_text()
        .replace("device_count=lambda: 2", "device_count=lambda: 4")
        .replace("(10, 0)", repr(capability))
        + "\ncuda.can_device_access_peer = lambda source, destination: True\n"
    )
    source = tmp_path / "test_cudnn_megamoe_batch_invariant.py"
    world_sizes = (2,) if check_reports else (2, 4, 8)
    kinds = ("bf16", "nvfp4", "mxfp4_mxfp8")
    if not check_reports:
        kinds += ("mxfp4", "w4a16", "w8a16_e4m3", "w8a16_e5m2")
    action = (
        "if kind == 'bf16':\n"
        "        pytest.skip('missing backend')\n"
        "    if kind == 'nvfp4':\n"
        "        pytest.xfail('known failure')"
        if check_reports
        else "pass"
    )
    source.write_text(
        f"""
import pytest
from tests.comm.test_helpers.distributed import gpu_cases
pytestmark = pytest.mark.megamoe_bi
@pytest.mark.parametrize("ep_world_size", gpu_cases({world_sizes}, launcher="torchrun"))
@pytest.mark.parametrize("kind", {kinds})
def test_bi(ep_world_size, kind):
    {action}
"""
    )
    return source


@pytest.mark.parametrize(
    "capability,compiler,extra_kinds",
    [
        ((10, 0), (12, 9), set()),
        ((10, 3), (13, 0), {"w8a16_e4m3", "w8a16_e5m2"}),
        ((10, 7), (13, 4), {"mxfp4", "w4a16", "w8a16_e4m3", "w8a16_e5m2"}),
    ],
    ids=["cu129-sm100", "cu130-sm103", "cu134-sm107"],
)
def test_native_bi_collection_preserves_supported_rank_coverage(
    tmp_path, monkeypatch, capability, compiler, extra_kinds
):
    from scripts.infra.test_sharding.runner import _collect_nodes

    source = _bi_suite(tmp_path, capability=capability)
    conftest = tmp_path / "conftest.py"
    with conftest.open("a") as patch:
        patch.write(
            '\nsys.modules["cutlass"] = SimpleNamespace(CUDA_VERSION='
            f"SimpleNamespace(major={compiler[0]}, minor={compiler[1]}))\n"
        )
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    monkeypatch.setenv("PYTEST_ADDOPTS", "")
    nodes = _collect_nodes(ROOT, source, 15, 1)
    kinds = {"bf16", "nvfp4", "mxfp4_mxfp8"} | extra_kinds
    assert {
        (
            node["nodeid"].split("::")[1],
            node["gpu_resources"]["count"],
            node["gpu_resources"]["ranks"],
            node["gpu_resources"]["launcher"],
        )
        for node in nodes
    } == {
        (f"test_bi[{kind}-{count}]", count, count, "torchrun")
        for count in (2, 4, 8)
        for kind in kinds
    }


@pytest.mark.parametrize("capability", [(10, 0), (9, 0)], ids=["sm100", "sm90"])
def test_native_bi_runner_reports_rank_verdicts(tmp_path, capability):
    pytest.importorskip("torch.distributed.run")
    source = _bi_suite(tmp_path, capability=capability, check_reports=True)
    # Exercise the real runner, torchrun and rank artifact merge.
    output = tmp_path / "native"
    env = _environment()
    env.pop("MEGA_NO_DIST", None)
    env.pop("CUTE_DSL_ARCH", None)
    env["CUDA_VISIBLE_DEVICES"] = "0,1"
    env["TORCHRUN_PREFIX"] = shlex.join(
        [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nnodes=1"]
    )
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/infra/unit_test_runner.py"),
            "run",
            "--gpu-mode",
            "multi",
            "--workers",
            "1",
            "--test-path",
            str(source),
            "--junit-dir",
            str(output),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
    )
    unsupported = capability == (9, 0)
    assert result.returncode == (0 if unsupported else 1), result.stdout + result.stderr
    summary = json.loads((output / "run-summary.json").read_text())
    cases = [
        case
        for xml in output.glob("shards/*/units/*/batches/*.xml")
        for case in ET.parse(xml).iter("testcase")
    ]
    assert len(cases) == 3
    if unsupported:
        assert summary["outcomes"] == {"failed": 0, "passed": 0, "skipped": 3}
        assert all(
            case.find("skipped").attrib["message"]
            == "MegaMoE BI requires SM100, SM103 or SM107"
            for case in cases
        )
        return
    assert summary["outcomes"] == {"failed": 2, "passed": 1, "skipped": 0}
    assert all(case.find("skipped") is None for case in cases)
    failures = [failure.text for case in cases for failure in case.findall("failure")]
    assert len(failures) == 2
    assert all("BI qualification forbids skipped cases" in text for text in failures)
    assert any("missing backend" in text for text in failures)
    assert any("known failure" in text for text in failures)


def test_bi_preflight_checks_sm107_compiler(monkeypatch):
    from types import SimpleNamespace

    from tests.moe_ep.qualify_batch_invariant import preflight_gpu

    monkeypatch.delenv("CUTE_DSL_ARCH", raising=False)
    cuda = SimpleNamespace(
        device_count=lambda: 1, get_device_capability=lambda _: (10, 7)
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    error = "SM107 requires a CuTe DSL compiler with CUDA 13.4 or newer"
    buffers = SimpleNamespace(
        cutedsl_compiler_requirement_error=lambda cc: error if cc == (10, 7) else None
    )
    monkeypatch.setitem(sys.modules, "cudnn.frost.buffers", buffers)
    with pytest.raises(RuntimeError, match=error):
        preflight_gpu(1)
    buffers.cutedsl_compiler_requirement_error = lambda cc: None
    assert preflight_gpu(1) == "sm_107"


def test_native_bi_rejects_non_peer_accessible_group(tmp_path):
    source = _bi_suite(tmp_path)
    conftest = tmp_path / "conftest.py"
    conftest.write_text(
        conftest.read_text().replace(
            "lambda source, destination: True", "lambda source, destination: False"
        )
    )
    (tmp_path / "selected.json").write_text(
        json.dumps([f"{source.name}::test_bi[bf16-2]"])
    )
    result = _run(
        tmp_path,
        "--flashinfer-node-file=selected.json",
        source.name,
        world="2",
    )
    assert result.returncode != 0
    assert "full peer access" in result.stdout + result.stderr
