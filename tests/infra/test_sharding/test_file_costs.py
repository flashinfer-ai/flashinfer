"""Static partition hints reuse runtime timing semantics without CUDA imports."""

import gzip
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from scripts.infra.test_sharding.estimates import EstimateBook
from scripts.infra.test_sharding.file_costs import file_costs


@pytest.mark.parametrize(
    "configuration,width",
    [("", 2), ("port", 8), ("prefix", 8), ("malformed", 8), ("serial", 8)],
)
def test_cost_cli_prices_serial_rendezvous_conservatively(
    tmp_path, configuration, width
):
    path = tmp_path / "test_gpu.py"
    path.write_text(
        "pytestmark = pytest.mark.gpu_resources(count=2)\ndef test_case(): pass\n"
    )
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"MASTER_PORT", "TORCHRUN_PREFIX"}
    }
    if configuration == "port":
        env["MASTER_PORT"] = "31000"
    elif configuration == "prefix":
        env["TORCHRUN_PREFIX"] = "torchrun --rdzv-endpoint=localhost:31000"
    elif configuration == "malformed":
        env["TORCHRUN_PREFIX"] = "'"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.infra.test_sharding.file_costs",
            "--capacity",
            "8",
            *(["--serial"] if configuration == "serial" else []),
            str(path),
        ],
        env=env,
        text=True,
        capture_output=True,
        check=True,
    )
    cost = json.loads(result.stdout)[str(path)]
    assert cost["gpu_width"] == width


def test_costs_deduplicate_profiles_pad_missing_cases_and_drop_removed_functions(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    path = Path("test_gpu.py")
    path.write_text("""
raise RuntimeError("must never import the test")
pytestmark = pytest.mark.gpu_resources(count=2)
class TestGroup:
    @pytest.mark.parametrize("x", [1, 2, 3])
    def test_run(self, x): pass
""")
    timing = tmp_path / "timing.csv.gz"
    with gzip.open(timing, "wt") as stream:
        stream.write(
            "profile,nodeid,estimated_seconds,sample_count\n"
            "first,test_gpu.py::TestGroup::test_run[1],10,5\n"
            "second,test_gpu.py::TestGroup::test_run[1],100,9\n"
            "first,test_gpu.py::TestGroup::test_run[2],20,1\n"
            "first,test_gpu.py::test_removed,1000,1\n"
            "first,test_other.py::test_case,9999,1\n"
        )
    costs = file_costs(
        [path],
        EstimateBook.from_files(timing, source_files=frozenset({str(path)})),
        8,
        default_case_seconds=3,
        default_source_overhead_seconds=7,
    )
    assert costs[str(path)] == dict(
        seconds=40, gpu_seconds=80, gpu_width=2, measured_cases=2, estimated_cases=3
    )


@pytest.mark.parametrize(
    "declaration,width",
    [
        ("pytestmark = pytest.mark.gpu_resources(count=4)", 4),
        (
            "pytestmark = [pytest.mark.gpu_resources(count=2), pytest.mark.node_exclusive]",
            8,
        ),
        (
            "pytestmark = [pytest.mark.gpu_resources(count=2), pytest.mark.host_memory_heavy]",
            8,
        ),
        ('@pytest.mark.parametrize("n", gpu_cases([2, 4]))', 4),
        (
            '@pytest.mark.parametrize("n,kind", gpu_cases([(2,"a"), (4,"b")], index=0))',
            4,
        ),
        ('@pytest.mark.parametrize("n", gpu_cases(dynamic_values))', 8),
        ("pytestmark = pytest.mark.gpu_resources(count=dynamic_count)", 8),
        ("pytestmark = COMMON_MARKS\n@pytest.mark.gpu_resources(count=2)", 8),
        (
            "pytestmark = [pytest.mark.gpu_resources(count=2), *COMMON_MARKS]",
            8,
        ),
        (
            "class TestGroup:\n    pytestmark: list = shared_marks()\n"
            "    def test_group(self): pass\n"
            "@pytest.mark.gpu_resources(count=2)",
            8,
        ),
        (
            '@pytest.mark.parametrize("n", [pytest.param(2, marks=pytest.mark.gpu_resources(count=2))])',
            2,
        ),
    ],
)
def test_resource_hints_conservatively_price_packing(tmp_path, declaration, width):
    path = tmp_path / "test_gpu.py"
    path.write_text(declaration + "\ndef test_case(): pass\n")
    packed = file_costs([path], EstimateBook(), 8, default_source_overhead_seconds=0)[
        str(path)
    ]
    assert packed["gpu_width"] == width
    assert packed["gpu_seconds"] == packed["seconds"] * width


def test_observed_dynamic_cases_exceed_static_count_and_use_source_overhead(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    path = Path("test_gpu.py")
    path.write_text("""
@pytest.mark.parametrize("n", gpu_cases(values))
def test_case(n): pass
""")
    (tmp_path / "timing.csv").write_text(
        "nodeid,estimated_seconds\ntest_gpu.py::test_case[1],2\ntest_gpu.py::test_case[2],3\n"
    )
    (tmp_path / "overhead.csv").write_text(
        "source_file,process_startup_seconds,source_warmup_seconds\ntest_gpu.py,5,10\n"
    )
    costs = file_costs(
        [path], EstimateBook.from_files(Path("timing.csv"), Path("overhead.csv")), 4
    )[str(path)]
    assert costs == dict(
        seconds=20, gpu_seconds=80, gpu_width=4, measured_cases=2, estimated_cases=2
    )


def test_cost_cli_uses_repo_relative_timings_for_absolute_paths(tmp_path):
    path = tmp_path / "tests" / "test_gpu.py"
    path.parent.mkdir()
    path.write_text("@pytest.mark.gpu_resources(count=2)\ndef test_case(): pass\n")
    (tmp_path / "timing.csv").write_text(
        "nodeid,estimated_seconds\ntests/test_gpu.py::test_case,9\n"
    )
    (tmp_path / "overhead.csv").write_text(
        "source_file,process_startup_seconds,source_warmup_seconds\n"
        "tests/test_gpu.py,3,4\n"
    )
    relative = path.relative_to(tmp_path)
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"MASTER_PORT", "TORCHRUN_PREFIX"}
    }
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[3])
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.infra.test_sharding.file_costs",
            "--capacity",
            "8",
            "--duration-estimates",
            "timing.csv",
            "--overhead-estimates",
            "overhead.csv",
            str(relative),
            str(path),
        ],
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
        check=True,
    )
    expected = dict(
        seconds=16, gpu_seconds=32, gpu_width=2, measured_cases=1, estimated_cases=1
    )
    assert json.loads(result.stdout) == {str(relative): expected, str(path): expected}


@pytest.mark.parametrize(
    "source,cases",
    [
        (
            """
@pytest.mark.gpu_resources(count=2)
@pytest.mark.parametrize(argnames="x", argvalues=[1, 2, 3])
@pytest.mark.parametrize("y", argvalues=[1, 2])
def test_keyword(x, y): pass
""",
            6,
        ),
        (
            """
pytestmark = [
    pytest.mark.gpu_resources(count=2),
    pytest.mark.parametrize("backend", ["a", "b"]),
]
@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
class TestGroup:
    pytestmark = pytest.mark.parametrize("width", [2, 4, 8])
    @pytest.mark.parametrize("check", [False, True])
    def test_case(self, backend, dtype, width, check): pass
    def test_other(self, backend, dtype, width): pass
""",
            36,
        ),
        (
            """
if condition:
    pytestmark = pytest.mark.gpu_resources(count=2)
    def test_branch(): pass
    def test_redefined(): pass
else:
    @pytest.mark.gpu_resources(count=2)
    @pytest.mark.parametrize("x", [1, 2])
    def test_redefined(x): pass
def test_inherits_mark(): pass
class TestGroup:
    try:
        @pytest.mark.gpu_resources(count=2)
        def test_method(self): pass
    except ImportError:
        pass
def helper():
    @pytest.mark.gpu_resources(count=2)
    def test_not_collected(): pass
""",
            5,
        ),
    ],
)
def test_file_costs_count_static_parametrization_and_scoped_tests(
    tmp_path, source, cases
):
    path = tmp_path / "test_gpu.py"
    path.write_text(source)
    cost = file_costs([path], EstimateBook(), 8, default_source_overhead_seconds=0)[
        str(path)
    ]
    assert cost["estimated_cases"] == cases
    assert cost["gpu_seconds"] == cases * 2


def test_mixed_files_only_price_local_distributed_and_uncertain_functions(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    path = Path("test_mixed.py")
    path.write_text("""
def test_ordinary(): pass
@pytest.mark.gpu_resources(count=2)
def test_local(): pass
class TestGroup:
    pytestmark = pytest.mark.gpu_resources(count=4)
    def test_inherited(self): pass
    @pytest.mark.gpu_resources(count=1)
    def test_single(self): pass
    @pytest.mark.gpu_resources(count=4, launcher="torchrun", ranks=4, nodes=(4,))
    def test_remote(self): pass
    @pytest.mark.gpu_resources(count=1, launcher="torchrun", ranks=1)
    def test_external(self): pass
    @pytest.mark.gpu_resources(count=dynamic_count)
    def test_unknown(self): pass
    @pytest.mark.parametrize("n", [pytest.param(1, marks=pytest.mark.gpu_resources(count=1)), 2])
    def test_partially_single(self, n): pass
@pytest.mark.parametrize("n", gpu_cases(values))
def test_dynamic(n): pass
class TestDynamic:
    pytestmark = custom_marks()
    def test_unknown(self): pass
class TestInherited(ExternalTestBase):
    def test_unknown(self): pass
@pytest.mark.parametrize("n", dynamic_parameters)
def test_dynamic_parameters(n): pass
@pytest.mark.parametrize("n", [pytest.param(1, marks=custom_marks)])
def test_dynamic_parameter_marks(n): pass
@pytest.mark.parametrize("n", [make_gpu_case(2)])
def test_dynamic_parameter_factory(n): pass
@pytest.mark.parametrize(argnames="n", argvalues=dynamic_parameters)
def test_keyword_parameters(n): pass
""")
    Path("timing.csv").write_text(
        "nodeid,estimated_seconds\n"
        "test_mixed.py::test_ordinary,10000\n"
        "test_mixed.py::test_local,10\n"
        "test_mixed.py::TestGroup::test_inherited,20\n"
        "test_mixed.py::TestGroup::test_single,10000\n"
        "test_mixed.py::TestGroup::test_remote,10000\n"
        "test_mixed.py::TestGroup::test_external,7\n"
        "test_mixed.py::test_dynamic[2],3\n"
    )
    cost = file_costs([path], EstimateBook.from_files(Path("timing.csv")), 4)[str(path)]
    # Four measured cases total 40s; nine uncertain cases add 9s, plus 30s overhead.
    assert cost == dict(
        seconds=79, gpu_seconds=316, gpu_width=4, measured_cases=4, estimated_cases=13
    )
