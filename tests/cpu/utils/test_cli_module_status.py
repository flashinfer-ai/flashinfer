"""CPU tests for ``flashinfer module-status`` CLI formatting and filtering."""

from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner
from packaging.version import Version


@pytest.fixture
def cli_main(monkeypatch):
    """Import ``flashinfer.__main__`` on CPU-only machines without nvcc."""
    import flashinfer.jit.cpp_ext as cpp_ext

    monkeypatch.setattr(cpp_ext, "get_cuda_version", lambda: Version("12.9"))
    import flashinfer.__main__ as main_mod

    return main_mod


@pytest.fixture
def sample_statuses():
    """Mix of AOT-compiled, JIT-compiled, and uncompiled module statuses."""
    now = datetime(2026, 1, 2, 0, 0, 0)
    return [
        SimpleNamespace(
            name="batch_decode_fp16",
            created_at=now,
            is_compiled=True,
            is_aot=True,
            library_path=Path("/tmp/batch_decode_fp16.so"),
            sources=[Path("/tmp/a.cu"), Path("/tmp/b.cu")],
            needs_device_linking=True,
            status="Compiled",
        ),
        SimpleNamespace(
            name="single_prefill_fp16",
            created_at=now,
            is_compiled=True,
            is_aot=False,
            library_path=Path("/tmp/single_prefill_fp16.so"),
            sources=[Path("/tmp/c.cu")],
            needs_device_linking=False,
            status="Compiled",
        ),
        SimpleNamespace(
            name="norm_fp16",
            created_at=now,
            is_compiled=False,
            is_aot=False,
            library_path=None,
            sources=[Path("/tmp/d.cu"), Path("/tmp/e.cu"), Path("/tmp/f.cu")],
            needs_device_linking=False,
            status="Not Compiled",
        ),
    ]


def _patch_registry(monkeypatch, cli_main, statuses):
    monkeypatch.setattr(cli_main, "_ensure_modules_registered", lambda: list(statuses))
    monkeypatch.setattr(
        cli_main.jit_spec_registry,
        "get_stats",
        lambda: {
            "total": len(statuses),
            "compiled": sum(1 for s in statuses if s.is_compiled),
            "not_compiled": sum(1 for s in statuses if not s.is_compiled),
        },
    )


def _parse_github_table(output: str) -> tuple[list[str], list[list[str]]]:
    lines = [
        line.strip() for line in output.splitlines() if line.strip().startswith("|")
    ]
    assert len(lines) >= 2, f"Expected markdown table in output:\n{output}"
    headers = [cell.strip() for cell in lines[0].strip("|").split("|")]
    rows = [[cell.strip() for cell in line.strip("|").split("|")] for line in lines[2:]]
    return headers, rows


@pytest.mark.cpu_only
def test_module_status_table_aligns_all_five_columns(
    monkeypatch, cli_main, sample_statuses
):
    """Every row must supply all five columns matching the table headers."""
    _patch_registry(monkeypatch, cli_main, sample_statuses)

    result = CliRunner().invoke(cli_main.cli, ["module-status"])
    assert result.exit_code == 0, result.output

    headers, rows = _parse_github_table(result.output)
    assert headers == ["Module Name", "Type", "Status", "Sources", "Device Linking"]

    by_name = {row[0]: dict(zip(headers, row, strict=True)) for row in rows}
    assert by_name["batch_decode_fp16"] == {
        "Module Name": "batch_decode_fp16",
        "Type": "AOT",
        "Status": "Compiled",
        "Sources": "2",
        "Device Linking": "Yes",
    }
    assert by_name["single_prefill_fp16"] == {
        "Module Name": "single_prefill_fp16",
        "Type": "JIT",
        "Status": "Compiled",
        "Sources": "1",
        "Device Linking": "No",
    }
    assert by_name["norm_fp16"] == {
        "Module Name": "norm_fp16",
        "Type": "JIT",
        "Status": "Not Compiled",
        "Sources": "3",
        "Device Linking": "No",
    }


@pytest.mark.cpu_only
def test_module_status_filter_aot_and_jit(monkeypatch, cli_main, sample_statuses):
    """--filter aot and --filter jit must filter modules by compilation type."""
    _patch_registry(monkeypatch, cli_main, sample_statuses)

    aot_res = CliRunner().invoke(cli_main.cli, ["module-status", "--filter", "aot"])
    assert aot_res.exit_code == 0, aot_res.output
    _, aot_rows = _parse_github_table(aot_res.output)
    assert [row[0] for row in aot_rows] == ["batch_decode_fp16"]

    jit_res = CliRunner().invoke(cli_main.cli, ["module-status", "--filter", "jit"])
    assert jit_res.exit_code == 0, jit_res.output
    _, jit_rows = _parse_github_table(jit_res.output)
    assert [row[0] for row in jit_rows] == ["norm_fp16", "single_prefill_fp16"]

    compiled_res = CliRunner().invoke(
        cli_main.cli, ["module-status", "--filter", "compiled"]
    )
    assert compiled_res.exit_code == 0, compiled_res.output
    _, compiled_rows = _parse_github_table(compiled_res.output)
    assert [row[0] for row in compiled_rows] == [
        "batch_decode_fp16",
        "single_prefill_fp16",
    ]

    not_compiled_res = CliRunner().invoke(
        cli_main.cli, ["module-status", "--filter", "not-compiled"]
    )
    assert not_compiled_res.exit_code == 0, not_compiled_res.output
    _, not_compiled_rows = _parse_github_table(not_compiled_res.output)
    assert [row[0] for row in not_compiled_rows] == ["norm_fp16"]


@pytest.mark.cpu_only
def test_module_status_detailed_shows_module_type_and_handles_legacy_mock(
    monkeypatch, cli_main, sample_statuses
):
    """--detailed prints Type and remains compatible with status objects lacking is_aot."""
    legacy_status = SimpleNamespace(
        name="legacy_mod",
        created_at=datetime(2026, 1, 2, 0, 0, 0),
        is_compiled=True,
        library_path=Path("/tmp/legacy.so"),
        sources=[Path("/tmp/x.cu")],
        needs_device_linking=False,
        status="Compiled",
    )
    _patch_registry(monkeypatch, cli_main, [*sample_statuses, legacy_status])

    res = CliRunner().invoke(cli_main.cli, ["module-status", "--detailed"])
    assert res.exit_code == 0, res.output
    assert "Type: AOT" in res.output
    assert "Type: JIT" in res.output
    assert "Module: legacy_mod" in res.output


@pytest.mark.cpu_only
def test_jit_spec_registry_get_spec_status_populates_is_aot():
    """JitSpecRegistry.get_spec_status must propagate is_aot from the spec."""
    from flashinfer.jit.core import JitSpecRegistry

    reg = JitSpecRegistry()
    aot_spec = SimpleNamespace(
        name="aot_mod",
        is_compiled=True,
        is_aot=True,
        get_library_path=lambda: Path("/tmp/aot_mod.so"),
        sources=[Path("/tmp/a.cu")],
        needs_device_linking=False,
    )
    jit_spec = SimpleNamespace(
        name="jit_mod",
        is_compiled=False,
        is_aot=False,
        get_library_path=lambda: Path("/tmp/jit_mod.so"),
        sources=[Path("/tmp/b.cu")],
        needs_device_linking=False,
    )
    reg.register(aot_spec)
    reg.register(jit_spec)

    aot_status = reg.get_spec_status("aot_mod")
    jit_status = reg.get_spec_status("jit_mod")
    assert aot_status is not None and aot_status.is_aot is True
    assert jit_status is not None and jit_status.is_aot is False
