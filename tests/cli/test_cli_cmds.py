"""
Test that the CLI commands work as expected.

In general there can be two types of tests for each command:
- Real tests (with suffix `_real`) that invoke the commands without any mocking
- Mocked tests (with suffix `_mocked`) that use monkeypatch to mock logic that would
  otherwise be slow (e.g. downloading cubins, filesystem calls, etc), and also to
  create deterministic state so we can check for expected output (e.g. number of cubins)

These tests don't require a GPU. CLI tests that require a GPU are in test_cli_cmds_gpu.py.

Note: The `replay` command is tested in tests/utils/test_logging_replay.py alongside
the other logging/replay functionality tests, since it's tightly coupled with that feature.
"""

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import click
from packaging.version import Version
import pytest

from flashinfer.artifacts import ArtifactPath
from flashinfer.__main__ import _find_uv

from .cli_cmd_helpers import (
    _test_cmd_helper,
    _assert_output_contains_all,
    _assert_output_contains_any,
)

_SOURCE_CUDA_CONFIG_PATH = Path(__file__).parents[2] / "ci" / "cuda-versions.json"


def _mock_jit_cache_provider_inventory(monkeypatch, *provider_tags):
    monkeypatch.setattr(
        "flashinfer.__main__._get_available_jit_cache_provider_tags",
        lambda *_args, **_kwargs: tuple(provider_tags),
    )


_SHIM_METADATA = """\
Metadata-Version: 2.4
Name: flashinfer-jit-cache
Version: 0.4.1+cu134
Requires-Dist: flashinfer-jit-cache-sm80==0.4.1+cu134
Requires-Dist: flashinfer-jit-cache-sm107f==0.4.1+cu134

"""


def _write_shim_metadata(target_dir, metadata=_SHIM_METADATA):
    dist_info = Path(target_dir) / "flashinfer_jit_cache-0.4.1+cu134.dist-info"
    dist_info.mkdir(parents=True)
    (dist_info / "METADATA").write_text(metadata)


@pytest.fixture(autouse=True)
def _default_pip_installer(monkeypatch):
    monkeypatch.setattr("flashinfer.__main__._find_uv", lambda: None)
    monkeypatch.setattr("flashinfer.__main__.find_spec", lambda _name: object())


@pytest.mark.parametrize(
    "config,pip_available,uv_available,use_uv",
    [
        ("uv = 0.11.16\n", True, True, True),
        ("uv = 0.11.16\n", False, True, True),
        ("uv = 0.11.16\n", True, False, False),
        ("virtualenv = 20.0\n", True, True, False),
        (None, True, True, False),
        (None, False, True, True),
        (b"\xff", True, True, False),
    ],
)
def test_pip_install_cmd_selects_installer_without_execution(
    monkeypatch, tmp_path, config, pip_available, uv_available, use_uv
):
    import flashinfer.__main__ as main

    if config is not None:
        (tmp_path / "pyvenv.cfg").write_bytes(
            config if isinstance(config, bytes) else config.encode()
        )
    monkeypatch.setattr(main.sys, "prefix", str(tmp_path))
    monkeypatch.setenv("VIRTUAL_ENV", "/another/environment")
    monkeypatch.setattr(
        main, "find_spec", lambda _name: object() if pip_available else None
    )
    monkeypatch.setattr(main, "_find_uv", lambda: "/tools/uv" if uv_available else None)

    def fail_run(*_args, **_kwargs):
        pytest.fail("Installer discovery must not execute subprocesses")

    monkeypatch.setattr(main.subprocess, "run", fail_run)
    cmd = main._build_pip_install_cmd(
        "flashinfer-cubin==0.6.18", "https://flashinfer.ai/whl", True
    )
    prefix = (
        ["/tools/uv", "pip", "install", "--python", sys.executable]
        if use_uv
        else [sys.executable, "-m", "pip", "install"]
    )
    assert cmd == [
        *prefix,
        "--upgrade",
        "--no-deps",
        "--pre",
        "--index-url",
        "https://flashinfer.ai/whl",
        "flashinfer-cubin==0.6.18",
    ]


def test_pip_install_cmd_requires_pip_or_uv(monkeypatch):
    import click

    import flashinfer.__main__ as main

    monkeypatch.setattr(main, "find_spec", lambda _name: None)

    message = None
    try:
        main._get_pip_install_cmd()
    except click.ClickException as e:
        message = e.message
    assert message is not None
    assert "Neither pip nor uv" in message


@pytest.mark.parametrize(
    "stdout,stderr,suffix",
    [
        ("out text", "err text", ":\nerr text"),
        ("out text", "", ":\nout text"),
        ("", "", "."),
    ],
)
def test_get_available_jit_cache_provider_tags_failure_output(
    monkeypatch, stdout, stderr, suffix
):
    import click

    import flashinfer.__main__ as main

    monkeypatch.setattr(main, "_find_uv", lambda: "/tools/uv")
    monkeypatch.setattr(main, "find_spec", lambda _name: None)
    monkeypatch.setattr(
        main.subprocess,
        "run",
        lambda cmd, **_kwargs: subprocess.CompletedProcess(cmd, 2, stdout, stderr),
    )

    message = None
    try:
        main._get_available_jit_cache_provider_tags(
            "flashinfer-jit-cache==0.4.1+cu134",
            "0.4.1+cu134",
            "https://example.invalid/cu134",
            nightly=False,
        )
    except click.ClickException as e:
        message = e.message
    assert message is not None
    assert "/tools/uv exited with 2" in message
    assert message.endswith(suffix)


def _installer_cli_args():
    """Every mode of every command that installs packages, so a new command or
    mode is covered without being added here."""
    from flashinfer.__main__ import cli

    for name, command in sorted(cli.commands.items()):
        params = {param.name: param for param in command.params}
        if "dry_run" not in params:
            continue
        args = [name]
        if "cuda_version" in params:
            args += ["--cuda-version", "13.4"]
        yield args
        if "mode" in params:
            yield from (args + ["--mode", mode] for mode in params["mode"].type.choices)
        if "sm_architectures" in params:
            yield args + ["--sm", "sm80"]


@pytest.mark.parametrize("args", list(_installer_cli_args()), ids=" ".join)
def test_installer_commands_use_uv_without_pip(monkeypatch, args):
    """Every subprocess must go through the selected installer, so uv
    environments without pip keep working."""
    import flashinfer.__main__ as main

    monkeypatch.setattr(main, "__version__", "0.4.1")
    monkeypatch.setattr(main, "_find_uv", lambda: "/tools/uv")
    monkeypatch.setattr(main, "find_spec", lambda _name: None)
    monkeypatch.setattr(
        main.current_compilation_context, "TARGET_CUDA_ARCHS", {(8, "0")}
    )
    recorded = []

    class RecordingPopen:
        """Every subprocess API starts a Popen."""

        def __init__(self, cmd, **_kwargs):
            recorded.append(list(cmd))
            if "--target" in cmd:
                _write_shim_metadata(cmd[cmd.index("--target") + 1])
            self.args, self.returncode = cmd, 0

        def communicate(self, *_args, **_kwargs):
            return "", ""

        def poll(self):
            return 0

        wait = poll

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            pass

    monkeypatch.setattr(subprocess, "Popen", RecordingPopen)

    _test_cmd_helper(args)

    uv_prefix = ["/tools/uv", "pip", "install", "--python", sys.executable]
    assert recorded
    assert all(cmd[:5] == uv_prefix for cmd in recorded), recorded
    minimal = "--sm" in args or "minimal" in args
    assert any("--target" in cmd for cmd in recorded) == minimal


@pytest.mark.parametrize("location", ["UV", "scripts", "PATH", None])
def test_find_uv_outside_activated_environment(monkeypatch, tmp_path, location):
    """`uv run` exports uv as UV and `pip install uv` puts it in the
    environment's scripts directory, neither of which is on PATH unless the
    environment is activated. A stale UV is ignored."""
    import flashinfer.__main__ as main

    uv = tmp_path / str(location) / ("uv.exe" if os.name == "nt" else "uv")
    uv.parent.mkdir()
    uv.write_text("#!/bin/sh\n")
    uv.chmod(0o755)
    empty = str(tmp_path / "empty")
    monkeypatch.setenv("UV", str(uv) if location == "UV" else empty)
    monkeypatch.setenv("PATH", str(uv.parent) if location == "PATH" else empty)
    scripts = str(uv.parent) if location == "scripts" else empty
    monkeypatch.setattr(main.sysconfig, "get_path", lambda _name: scripts)

    # The autouse fixture replaces main._find_uv, so call the original.
    found = _find_uv()
    if location:
        assert found is not None
        assert os.path.normcase(found) == os.path.normcase(str(uv))
    else:
        assert found is None


def test_pip_install_cmd_does_not_import_pip(monkeypatch, tmp_path):
    import flashinfer.__main__ as main

    (tmp_path / "pip.py").write_text(
        "raise AssertionError('pip must not be imported')\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "pip", raising=False)
    monkeypatch.setattr(main, "find_spec", importlib.util.find_spec)
    monkeypatch.setattr(main.sys, "prefix", str(tmp_path))
    monkeypatch.setattr(main, "_find_uv", lambda: "/tools/uv")

    assert main._get_pip_install_cmd() == [sys.executable, "-m", "pip", "install"]
    assert "pip" not in sys.modules


def test_show_config_cmd_real():
    """
    Test that show-config command works as expected
    """
    out = _test_cmd_helper(["show-config"])

    # Basic sections present
    _assert_output_contains_all(
        out,
        "=== Torch Version Info ===",
        "=== Environment Variables ===",
        "=== Artifact Path ===",
        "=== Downloaded Cubins ===",
    )


def test_show_config_cmd_mocked(monkeypatch):
    """
    Test that show-config command works as but with mocked cubin status
    """
    monkeypatch.delenv("FLASHINFER_SHOW_CONFIG_OFFLINE", raising=False)
    # Don't check filesystem for cubins
    monkeypatch.setattr(
        "flashinfer.__main__.get_artifacts_status",
        lambda: (("foo.cubin", True), ("bar.cubin", False)),
    )
    # Avoid module registration/inspection
    monkeypatch.setattr(
        "flashinfer.__main__._ensure_modules_registered",
        lambda: [],
    )

    out = _test_cmd_helper(["show-config"])

    # Uses our monkeypatched data
    assert "Downloaded 1/2 cubins" in out


@pytest.mark.parametrize(
    "args,offline_env",
    [
        (["show-config", "--offline"], None),
        (["show-config"], "1"),
    ],
)
def test_show_config_cmd_offline_mocked(monkeypatch, tmp_path, args, offline_env):
    """
    Test that show-config --offline counts local cubins and contacts no server
    """
    if offline_env is None:
        monkeypatch.delenv("FLASHINFER_SHOW_CONFIG_OFFLINE", raising=False)
    else:
        monkeypatch.setenv("FLASHINFER_SHOW_CONFIG_OFFLINE", offline_env)

    def _network(*_args, **_kwargs):
        raise AssertionError("show-config --offline must not reach the network")

    # Listing the repository and registering modules can both download files.
    monkeypatch.setattr("flashinfer.__main__.get_artifacts_status", _network)
    monkeypatch.setattr("flashinfer.__main__._ensure_modules_registered", _network)

    cubin_dir = tmp_path / "cubins"
    (cubin_dir / "pin" / "include").mkdir(parents=True)
    (cubin_dir / "pin" / "kernel.cubin").write_bytes(b"")
    (cubin_dir / "pin" / "fmha.so").write_bytes(b"")
    (cubin_dir / "pin" / "checksums.txt").write_text("")
    (cubin_dir / "pin" / "include" / "flashinferMetaInfo.h").write_text("")
    monkeypatch.setattr("flashinfer.__main__.FLASHINFER_CUBIN_DIR", cubin_dir)

    out = _test_cmd_helper(args)

    _assert_output_contains_all(
        out,
        "=== Environment Variables ===",
        f"2 cubins in {cubin_dir} (offline: repository not listed)",
        "=== Module Status ===\nSkipped (offline)",
    )


def test_cli_group_help_real():
    """
    Test that the CLI group runs without error and sanity checks the output
    """
    out = _test_cmd_helper([])
    _assert_output_contains_any(out, "FlashInfer CLI", "Usage")


def test_download_cubin_flag_mocked(monkeypatch):
    # This just tests that the flag is parsed correctly, so we can monkeypatch
    # download_artifacts to avoid the latency of downloading cubins
    monkeypatch.setattr("flashinfer.__main__.download_artifacts", lambda: None)

    out = _test_cmd_helper(["--download-cubin"])
    assert "All cubin download tasks completed successfully" in out


def test_download_cubin_cmd_mocked(monkeypatch, tmp_path):
    """
    Test that download-cubin downloads raw cubin artifacts using a mocked cubin path.
    """
    # download_artifacts() prunes every cached file missing from the (mocked)
    # manifest, so keep it off the shared cubin cache that concurrent JIT
    # builds read from.
    monkeypatch.setattr(
        "flashinfer.artifacts.FLASHINFER_CUBIN_DIR", tmp_path / "cubins"
    )
    fmha_cubin = "fmhaSm100aKernel_QE4m3KvE2m1OE4m3H128PagedKvCausalP32VarSeqQ128Kv128PersistentContext.cubin"

    def mock_get_subdir_file_list():
        return [(f"{ArtifactPath.TRTLLM_GEN_FMHA}/{fmha_cubin}", "fake_checksum_12345")]

    monkeypatch.setattr(
        "flashinfer.artifacts.get_subdir_file_list", mock_get_subdir_file_list
    )
    monkeypatch.setattr(
        "flashinfer.artifacts.download_file", lambda *_args, **_kwargs: True
    )
    monkeypatch.setattr("flashinfer.artifacts.verify_cubin", lambda *_args: True)

    out = _test_cmd_helper(["download-cubin"])
    assert "All cubin download tasks completed successfully" in out


def test_install_cubin_wheel_cmd_mocked(monkeypatch):
    recorded = {}

    def mock_run(cmd, check=False):
        recorded["cmd"] = cmd
        recorded["check"] = check

        class Result:
            returncode = 0

        return Result()

    monkeypatch.setattr("flashinfer.__main__.__version__", "0.4.1")
    monkeypatch.setattr("flashinfer.__main__.subprocess.run", mock_run)

    out = _test_cmd_helper(["install-cubin-wheel"])

    _assert_output_contains_all(
        out,
        "=== Cubin Wheel Install ===",
        "FlashInfer version:",
        "Wheel index:",
        "Requirement:",
        "flashinfer-cubin==0.4.1",
    )
    assert recorded["cmd"] == [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--upgrade",
        "--no-deps",
        "--index-url",
        "https://flashinfer.ai/whl",
        "flashinfer-cubin==0.4.1",
    ]
    assert recorded["check"] is False


def test_install_jit_cache_wheel_cmd_minimal_does_not_add_sm80(monkeypatch):
    import flashinfer.__main__ as flashinfer_main

    recorded = {}

    def mock_run(cmd, check=False):
        recorded["cmd"] = cmd

        class Result:
            returncode = 0

        return Result()

    monkeypatch.setattr(flashinfer_main.torch.version, "cuda", "13.0")
    monkeypatch.setattr("flashinfer.__main__.__version__", "0.4.1")
    monkeypatch.setattr("flashinfer.__main__.subprocess.run", mock_run)
    _mock_jit_cache_provider_inventory(monkeypatch, "sm120f")

    out = _test_cmd_helper(
        [
            "install-jit-cache-wheel",
            "--mode",
            "minimal",
            "--sm",
            "12.0f",
        ]
    )

    _assert_output_contains_all(out, "Install mode: minimal", "Providers: sm120f")
    assert recorded["cmd"] == [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--upgrade",
        "--no-deps",
        "--index-url",
        "https://flashinfer.ai/whl/cu130",
        "flashinfer-jit-cache==0.4.1+cu130",
        "flashinfer-jit-cache-sm120f==0.4.1+cu130",
    ]


def test_install_jit_cache_wheel_cmd_sm_implies_minimal(monkeypatch):
    import flashinfer.__main__ as flashinfer_main

    monkeypatch.setattr(flashinfer_main.torch.version, "cuda", "12.9")
    monkeypatch.setattr("flashinfer.__main__.__version__", "0.4.1")
    _mock_jit_cache_provider_inventory(monkeypatch, "sm80", "sm90a")

    out = _test_cmd_helper(["install-jit-cache-wheel", "--sm", "sm90a", "--dry-run"])

    _assert_output_contains_all(
        out,
        "Install mode: minimal",
        "Providers: sm90a",
        "--no-deps",
        "flashinfer-jit-cache==0.4.1+cu129 flashinfer-jit-cache-sm90a==0.4.1+cu129",
    )
    assert "flashinfer-jit-cache-sm80" not in out


def test_install_jit_cache_wheel_cmd_rejects_sm_with_mode_all(monkeypatch):
    from click.testing import CliRunner

    from flashinfer.__main__ import cli

    def fail_run(*_args, **_kwargs):
        pytest.fail("Conflicting options must not execute subprocesses")

    monkeypatch.setattr("flashinfer.__main__.subprocess.run", fail_run)

    result = CliRunner().invoke(
        cli,
        [
            "install-jit-cache-wheel",
            "--cuda-version",
            "12.9",
            "--mode",
            "all",
            "--sm",
            "sm90a",
        ],
    )

    assert result.exit_code != 0
    assert "--sm cannot be combined with --mode all." in result.output


def test_install_jit_cache_wheel_cmd_minimal_detects_visible_sm(monkeypatch):
    import flashinfer.__main__ as flashinfer_main

    monkeypatch.setattr(flashinfer_main.torch.version, "cuda", "12.9")
    monkeypatch.setattr("flashinfer.__main__.__version__", "0.4.1")
    monkeypatch.setattr(
        flashinfer_main.current_compilation_context,
        "TARGET_CUDA_ARCHS",
        {(9, "0a")},
    )
    _mock_jit_cache_provider_inventory(monkeypatch, "sm80", "sm90a")

    out = _test_cmd_helper(
        ["install-jit-cache-wheel", "--mode", "minimal", "--dry-run"]
    )

    _assert_output_contains_all(
        out,
        "Providers: sm90a",
        "flashinfer-jit-cache-sm90a==0.4.1+cu129",
    )


@pytest.mark.parametrize("explicit", [False, True])
def test_install_jit_cache_wheel_cmd_minimal_uses_compatible_provider(
    monkeypatch, explicit
):
    import flashinfer.__main__ as flashinfer_main

    monkeypatch.setattr(flashinfer_main.torch.version, "cuda", "13.0")
    monkeypatch.setattr("flashinfer.__main__.__version__", "0.4.1")
    monkeypatch.setattr(
        flashinfer_main.current_compilation_context,
        "TARGET_CUDA_ARCHS",
        {(8, "6")},
    )
    _mock_jit_cache_provider_inventory(monkeypatch, "sm80", "sm89")
    args = ["install-jit-cache-wheel", "--mode", "minimal", "--dry-run"]
    if explicit:
        args.extend(["--sm", "sm86"])

    out = _test_cmd_helper(args)

    _assert_output_contains_all(
        out,
        "Providers: sm80",
        "flashinfer-jit-cache-sm80==0.4.1+cu130",
    )
    assert "flashinfer-jit-cache-sm86" not in out


def test_install_jit_cache_wheel_cmd_minimal_keeps_arch_specific_target_exact(
    monkeypatch,
):
    import flashinfer.__main__ as flashinfer_main

    monkeypatch.setattr(flashinfer_main.torch.version, "cuda", "13.0")
    monkeypatch.setattr("flashinfer.__main__.__version__", "0.4.1")
    monkeypatch.setattr(
        flashinfer_main.current_compilation_context,
        "TARGET_CUDA_ARCHS",
        {(12, "1a")},
    )
    _mock_jit_cache_provider_inventory(monkeypatch, "sm120f", "sm121a")

    out = _test_cmd_helper(
        ["install-jit-cache-wheel", "--mode", "minimal", "--dry-run"]
    )

    _assert_output_contains_all(
        out,
        "Providers: sm121a",
        "flashinfer-jit-cache-sm121a==0.4.1+cu130",
    )
    assert "flashinfer-jit-cache-sm120f" not in out


@pytest.mark.parametrize(
    ("target", "available", "expected"),
    [
        ("sm86", ("sm80", "sm89"), ("sm80",)),
        ("sm107a", ("sm100f", "sm103f", "sm107f"), ("sm107f",)),
        ("sm121a", ("sm120f", "sm121a"), ("sm121a",)),
    ],
)
def test_select_jit_cache_provider_tags_prefers_best_available(
    target, available, expected
):
    from flashinfer.__main__ import _select_jit_cache_provider_tags

    assert _select_jit_cache_provider_tags((target,), available) == expected


def test_select_jit_cache_provider_tags_keeps_heterogeneous_targets():
    from flashinfer.__main__ import _select_jit_cache_provider_tags

    assert _select_jit_cache_provider_tags(
        ("sm103a", "sm120f"), ("sm100f", "sm103a", "sm120f")
    ) == ("sm103a", "sm120f")


def test_read_jit_cache_provider_tags_from_shim_metadata(tmp_path):
    from flashinfer.__main__ import _read_jit_cache_provider_tags

    _write_shim_metadata(tmp_path)

    assert _read_jit_cache_provider_tags(tmp_path, "0.4.1+cu134") == (
        "sm107f",
        "sm80",
    )


def test_get_available_jit_cache_provider_tags_installs_only_shim(monkeypatch):
    import flashinfer.__main__ as flashinfer_main

    recorded = {}

    def mock_run(cmd, **kwargs):
        recorded["cmd"] = cmd
        recorded["kwargs"] = kwargs
        _write_shim_metadata(cmd[cmd.index("--target") + 1])
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(flashinfer_main.subprocess, "run", mock_run)

    assert flashinfer_main._get_available_jit_cache_provider_tags(
        "flashinfer-jit-cache==0.4.1+cu134",
        "0.4.1+cu134",
        "https://example.invalid/cu134",
        nightly=False,
    ) == ("sm107f", "sm80")
    assert recorded["cmd"][:4] == [sys.executable, "-m", "pip", "install"]
    assert "--no-deps" in recorded["cmd"]
    assert "--only-binary=:all:" in recorded["cmd"]
    assert recorded["cmd"][-2:] == [
        "https://example.invalid/cu134",
        "flashinfer-jit-cache==0.4.1+cu134",
    ]
    assert recorded["kwargs"] == {
        "check": False,
        "capture_output": True,
        "text": True,
    }


def test_get_available_jit_cache_provider_tags_nightly_and_uv_target(monkeypatch):
    import flashinfer.__main__ as flashinfer_main

    monkeypatch.setattr("flashinfer.__main__._find_uv", lambda: "/usr/bin/uv")
    monkeypatch.setattr("flashinfer.__main__.find_spec", lambda _name: None)
    recorded = {}

    def mock_run(cmd, **kwargs):
        recorded["cmd"] = cmd
        _write_shim_metadata(cmd[cmd.index("--target") + 1])
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(flashinfer_main.subprocess, "run", mock_run)

    tags = flashinfer_main._get_available_jit_cache_provider_tags(
        "flashinfer-jit-cache==0.4.1+cu134",
        "0.4.1+cu134",
        "https://example.invalid/nightly/cu134",
        nightly=True,
    )
    assert tags == ("sm107f", "sm80")
    cmd = recorded["cmd"]
    assert cmd[:5] == ["/usr/bin/uv", "pip", "install", "--python", sys.executable]
    assert "--target" in cmd
    assert "--pre" in cmd


@pytest.mark.parametrize(
    "old,new",
    [
        ("Name: flashinfer-jit-cache", "Name: other-package"),
        ("Version: 0.4.1+cu134", "Version: 0.4.2+cu134"),
        ("==0.4.1+cu134", ">=0.4.1+cu134"),
    ],
)
def test_read_jit_cache_provider_tags_rejects_invalid_shim(tmp_path, old, new):
    from flashinfer.__main__ import _read_jit_cache_provider_tags

    assert old in _SHIM_METADATA
    _write_shim_metadata(tmp_path, _SHIM_METADATA.replace(old, new, 1))

    with pytest.raises(click.ClickException, match="Could not read"):
        _read_jit_cache_provider_tags(tmp_path, "0.4.1+cu134")


def test_install_cubin_wheel_cmd_nightly_dry_run(monkeypatch):
    monkeypatch.setattr("flashinfer.__main__.__version__", "0.4.1.dev20260421")

    def fail_run(*_args, **_kwargs):
        raise AssertionError("subprocess.run should not be called for dry-run")

    monkeypatch.setattr("flashinfer.__main__.subprocess.run", fail_run)

    out = _test_cmd_helper(["install-cubin-wheel", "--nightly", "--dry-run"])

    _assert_output_contains_all(
        out,
        "https://flashinfer.ai/whl/nightly",
        "flashinfer-cubin==0.4.1.dev20260421",
        "Dry run requested; pip install was not executed.",
    )


def test_list_cubins_cmd_real():
    out = _test_cmd_helper(["list-cubins"])

    _assert_output_contains_all(out, "Cubin", "Status")


def test_list_cubins_cmd_mocked(monkeypatch):
    monkeypatch.setattr(
        "flashinfer.__main__.get_artifacts_status",
        lambda: (("foo.cubin", True), ("bar.cubin", False)),
    )

    out = _test_cmd_helper(["list-cubins"])
    _assert_output_contains_all(out, "foo.cubin", "bar.cubin")


def test_clear_cache_cmd_mocked(monkeypatch):
    """
    Test that clear-cache command works without actually clearing the cache.

    This doesn't test much, just a basic sanity check.
    """
    monkeypatch.setattr("flashinfer.__main__.clear_cache_dir", lambda: None)

    out = _test_cmd_helper(["clear-cache"])
    assert "Cache cleared successfully" in out


def test_clear_cache_cmd_real(monkeypatch, tmp_path):
    """
    Test that clear-cache command actually clears the cache directory.

    Uses a temporary directory to avoid side effects on the real cache.
    """
    # Create a temporary JIT directory with some dummy cache files
    temp_jit_dir = tmp_path / "cached_ops"
    temp_jit_dir.mkdir(parents=True, exist_ok=True)

    # Create some dummy cached files to simulate a real cache
    dummy_module_dir = temp_jit_dir / "test_module_abc123"
    dummy_module_dir.mkdir(parents=True, exist_ok=True)
    (dummy_module_dir / "test_module.so").write_text("dummy shared library")
    (dummy_module_dir / "build.ninja").write_text("dummy build file")

    # Monkeypatch the FLASHINFER_JIT_DIR to point to our temp directory
    monkeypatch.setattr("flashinfer.jit.core.jit_env.FLASHINFER_JIT_DIR", temp_jit_dir)

    # Verify the cache directory exists before clearing
    assert temp_jit_dir.exists()
    assert (dummy_module_dir / "test_module.so").exists()

    # Run the clear-cache command
    out = _test_cmd_helper(["clear-cache"])
    assert "Cache cleared successfully" in out

    # Verify the cache directory has been removed
    assert not temp_jit_dir.exists()


def test_clear_cubin_cmd_mocked(monkeypatch):
    """
    Test that clear-cubin command works without actually clearing the cubin.

    This doesn't test much, just a basic sanity check.
    """
    monkeypatch.setattr("flashinfer.__main__.clear_cubin", lambda: None)

    out = _test_cmd_helper(["clear-cubin"])
    assert "Cubin cleared successfully" in out


def test_clear_cubin_cmd_real(monkeypatch, tmp_path):
    """
    Test that clear-cubin command actually clears the cubin directory.

    Uses a temporary directory to avoid side effects on the real cubins.
    """
    # Create a temporary cubin directory with some dummy cubin files
    temp_cubin_dir = tmp_path / "cubins"
    temp_cubin_dir.mkdir(parents=True, exist_ok=True)

    # Create some dummy cubin files to simulate real cubins
    dummy_cubin_subdir = temp_cubin_dir / "trtllm_gen_fmha"
    dummy_cubin_subdir.mkdir(parents=True, exist_ok=True)
    (dummy_cubin_subdir / "test_kernel.cubin").write_text("dummy cubin data")
    (dummy_cubin_subdir / "checksums.txt").write_text("abc123 test_kernel.cubin")

    # Monkeypatch FLASHINFER_CUBIN_DIR to point to our temp directory
    # Need to patch it in multiple places where it's imported
    monkeypatch.setattr("flashinfer.artifacts.FLASHINFER_CUBIN_DIR", temp_cubin_dir)
    monkeypatch.setattr(
        "flashinfer.jit.cubin_loader.FLASHINFER_CUBIN_DIR", temp_cubin_dir
    )

    # Verify the cubin directory exists before clearing
    assert temp_cubin_dir.exists()
    assert (dummy_cubin_subdir / "test_kernel.cubin").exists()

    # Run the clear-cubin command
    out = _test_cmd_helper(["clear-cubin"])
    assert "Cubin cleared successfully" in out

    # Verify the cubin directory has been removed
    assert not temp_cubin_dir.exists()


def test_install_jit_cache_wheel_cmd_mocked(monkeypatch):
    import flashinfer.__main__ as flashinfer_main

    recorded = {}

    def mock_run(cmd, check=False):
        recorded["cmd"] = cmd
        recorded["check"] = check

        class Result:
            returncode = 0

        return Result()

    def fail_get_cuda_version():
        raise AssertionError("get_cuda_version should not be called")

    monkeypatch.setattr(flashinfer_main.torch.version, "cuda", "12.9")
    monkeypatch.setattr("flashinfer.__main__.get_cuda_version", fail_get_cuda_version)
    monkeypatch.setattr("flashinfer.__main__.__version__", "0.4.1")
    monkeypatch.setattr("flashinfer.__main__.subprocess.run", mock_run)

    out = _test_cmd_helper(["install-jit-cache-wheel"])

    _assert_output_contains_all(
        out,
        "=== JIT Cache Wheel Install ===",
        "FlashInfer version:",
        "CUDA version:",
        "Wheel index:",
        "Requirement:",
    )
    assert recorded["cmd"] == [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--upgrade",
        "--index-url",
        "https://flashinfer.ai/whl/cu129",
        "flashinfer-jit-cache==0.4.1+cu129",
    ]
    assert recorded["check"] is False


def test_install_jit_cache_wheel_cmd_falls_back_without_torch_cuda(monkeypatch):
    import flashinfer.__main__ as flashinfer_main

    monkeypatch.setattr(flashinfer_main.torch.version, "cuda", None)
    monkeypatch.setattr("flashinfer.__main__.get_cuda_version", lambda: Version("12.9"))
    monkeypatch.setattr("flashinfer.__main__.__version__", "0.4.1")

    def fail_run(*_args, **_kwargs):
        raise AssertionError("subprocess.run should not be called for dry-run")

    monkeypatch.setattr("flashinfer.__main__.subprocess.run", fail_run)

    out = _test_cmd_helper(["install-jit-cache-wheel", "--dry-run"])

    _assert_output_contains_all(
        out,
        "CUDA version: 12.9",
        "Wheel CUDA label: cu129",
        "flashinfer-jit-cache==0.4.1+cu129",
    )


def test_install_jit_cache_wheel_cmd_nightly_dry_run(monkeypatch):
    monkeypatch.setattr("flashinfer.__main__.__version__", "0.4.1.dev20260421")

    def fail_run(*_args, **_kwargs):
        raise AssertionError("subprocess.run should not be called for dry-run")

    monkeypatch.setattr("flashinfer.__main__.subprocess.run", fail_run)

    out = _test_cmd_helper(
        [
            "install-jit-cache-wheel",
            "--cuda-version",
            "cu130",
            "--nightly",
            "--dry-run",
        ]
    )

    _assert_output_contains_all(
        out,
        "https://flashinfer.ai/whl/nightly/cu130",
        "flashinfer-jit-cache==0.4.1.dev20260421+cu130",
        "Dry run requested; pip install was not executed.",
    )


def test_install_jit_cache_wheel_cmd_floors_newer_cuda_minor(monkeypatch):
    monkeypatch.setattr("flashinfer.__main__.__version__", "0.4.1")

    def fail_run(*_args, **_kwargs):
        raise AssertionError("subprocess.run should not be called for dry-run")

    monkeypatch.setattr("flashinfer.__main__.subprocess.run", fail_run)

    out = _test_cmd_helper(
        [
            "install-jit-cache-wheel",
            "--cuda-version",
            "13.3",
            "--dry-run",
        ]
    )

    _assert_output_contains_all(
        out,
        "CUDA version: 13.3",
        "Wheel CUDA label: cu130",
        "https://flashinfer.ai/whl/cu130",
        "flashinfer-jit-cache==0.4.1+cu130",
    )


def test_install_jit_cache_wheel_cmd_supports_cu134(monkeypatch):
    monkeypatch.setattr("flashinfer.__main__.__version__", "0.4.1")

    def fail_run(*_args, **_kwargs):
        raise AssertionError("subprocess.run should not be called for dry-run")

    monkeypatch.setattr("flashinfer.__main__.subprocess.run", fail_run)

    out = _test_cmd_helper(
        [
            "install-jit-cache-wheel",
            "--cuda-version",
            "13.4",
            "--dry-run",
        ]
    )

    _assert_output_contains_all(
        out,
        "CUDA version: 13.4",
        "Wheel CUDA label: cu134",
        "https://flashinfer.ai/whl/cu134",
        "flashinfer-jit-cache==0.4.1+cu134",
    )


def test_install_jit_cache_wheel_cmd_rejects_unsupported_cuda_floor():
    from click.testing import CliRunner

    from flashinfer.__main__ import cli

    runner = CliRunner()
    result = runner.invoke(
        cli,
        [
            "install-jit-cache-wheel",
            "--cuda-version",
            "12.7",
            "--dry-run",
        ],
    )

    assert result.exit_code != 0
    _assert_output_contains_all(
        result.output,
        "No compatible flashinfer-jit-cache wheel found for CUDA 12.7",
        "Supported wheel labels: cu129, cu130, cu134",
    )


def test_download_jit_cache_alias_cmd_mocked(monkeypatch):
    recorded = {}

    def mock_run(cmd, check=False):
        recorded["cmd"] = cmd

        class Result:
            returncode = 0

        return Result()

    monkeypatch.setattr("flashinfer.__main__.__version__", "0.4.1")
    monkeypatch.setattr("flashinfer.__main__.subprocess.run", mock_run)

    out = _test_cmd_helper(
        [
            "download-jit-cache",
            "--cuda-version",
            "12.9",
            "--flashinfer-version",
            "0.4.2",
        ]
    )

    _assert_output_contains_all(
        out,
        "https://flashinfer.ai/whl/cu129",
        "flashinfer-jit-cache==0.4.2+cu129",
    )
    assert recorded["cmd"][-1] == "flashinfer-jit-cache==0.4.2+cu129"


@pytest.mark.skipif(
    not _SOURCE_CUDA_CONFIG_PATH.is_file(),
    reason="requires the source-tree CUDA configuration",
)
def test_supported_jit_cache_versions_match_cuda_config():
    from flashinfer.__main__ import _SUPPORTED_JIT_CACHE_CUDA_VERSIONS

    config = json.loads(_SOURCE_CUDA_CONFIG_PATH.read_text())

    assert [str(version) for version in _SUPPORTED_JIT_CACHE_CUDA_VERSIONS] == [
        entry["version"] for entry in config["jit_cache"]
    ]


def test_download_kernels_cmd_mocked(monkeypatch):
    recorded = []

    def mock_run(cmd, check=False):
        recorded.append((cmd, check))

        class Result:
            returncode = 0

        return Result()

    monkeypatch.setattr("flashinfer.__main__.subprocess.run", mock_run)

    out = _test_cmd_helper(
        ["download-kernels", "--cuda-version", "12.9", "--flashinfer-version", "0.4.1"]
    )

    _assert_output_contains_all(
        out,
        "=== Cubin Wheel Install ===",
        "=== JIT Cache Wheel Install ===",
        "flashinfer-cubin==0.4.1",
        "flashinfer-jit-cache==0.4.1+cu129",
    )
    assert recorded == [
        (
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--upgrade",
                "--no-deps",
                "--index-url",
                "https://flashinfer.ai/whl",
                "flashinfer-cubin==0.4.1",
            ],
            False,
        ),
        (
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--upgrade",
                "--index-url",
                "https://flashinfer.ai/whl/cu129",
                "flashinfer-jit-cache==0.4.1+cu129",
            ],
            False,
        ),
    ]


def test_download_kernels_cmd_sm_installs_only_compatible_provider(monkeypatch):
    recorded = []

    def mock_run(cmd, check=False):
        recorded.append((cmd, check))

        class Result:
            returncode = 0

        return Result()

    monkeypatch.setattr("flashinfer.__main__.subprocess.run", mock_run)
    _mock_jit_cache_provider_inventory(monkeypatch, "sm80", "sm89")

    out = _test_cmd_helper(
        [
            "download-kernels",
            "--cuda-version",
            "12.9",
            "--flashinfer-version",
            "0.4.1",
            "--sm",
            "sm86",
        ]
    )

    _assert_output_contains_all(
        out,
        "=== Cubin Wheel Install ===",
        "=== JIT Cache Wheel Install ===",
        "Install mode: minimal",
        "Providers: sm80",
        "flashinfer-jit-cache-sm80==0.4.1+cu129",
    )
    assert recorded == [
        (
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--upgrade",
                "--no-deps",
                "--index-url",
                "https://flashinfer.ai/whl",
                "flashinfer-cubin==0.4.1",
            ],
            False,
        ),
        (
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--upgrade",
                "--no-deps",
                "--index-url",
                "https://flashinfer.ai/whl/cu129",
                "flashinfer-jit-cache==0.4.1+cu129",
                "flashinfer-jit-cache-sm80==0.4.1+cu129",
            ],
            False,
        ),
    ]


def test_download_kernels_cmd_minimal_detects_visible_sm(monkeypatch):
    import flashinfer.__main__ as flashinfer_main

    def fail_run(*_args, **_kwargs):
        raise AssertionError("subprocess.run should not be called for dry-run")

    monkeypatch.setattr("flashinfer.__main__.subprocess.run", fail_run)
    monkeypatch.setattr(flashinfer_main.torch.version, "cuda", "12.9")
    monkeypatch.setattr("flashinfer.__main__.__version__", "0.4.1")
    monkeypatch.setattr(
        flashinfer_main.current_compilation_context,
        "TARGET_CUDA_ARCHS",
        {(9, "0a")},
    )
    _mock_jit_cache_provider_inventory(monkeypatch, "sm80", "sm90a")

    out = _test_cmd_helper(["download-kernels", "--mode", "minimal", "--dry-run"])

    _assert_output_contains_all(
        out,
        "flashinfer-cubin==0.4.1",
        "Install mode: minimal",
        "Providers: sm90a",
        "flashinfer-jit-cache-sm90a==0.4.1+cu129",
    )
    assert "flashinfer-jit-cache-sm80" not in out


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (
            ["--mode", "all", "--sm", "sm90a"],
            "--sm cannot be combined with --mode all.",
        ),
        (["--sm", "hopper"], "Invalid SM architecture 'hopper'."),
        (
            ["--cuda-version", "12.7"],
            "No compatible flashinfer-jit-cache wheel found for CUDA 12.7",
        ),
    ],
)
def test_download_kernels_cmd_rejects_invalid_selection_before_install(
    monkeypatch, args, message
):
    from click.testing import CliRunner

    from flashinfer.__main__ import cli

    def fail_run(*_args, **_kwargs):
        pytest.fail("Invalid options must not install any wheel")

    monkeypatch.setattr("flashinfer.__main__.subprocess.run", fail_run)

    result = CliRunner().invoke(
        cli, ["download-kernels", "--flashinfer-version", "0.4.1", *args]
    )

    assert result.exit_code != 0
    assert message in result.output
    assert "=== Cubin Wheel Install ===" not in result.output


@pytest.mark.parametrize(
    ("command", "flag", "expected_url"),
    [
        ("install-cubin-wheel", "--index-url", "https://mirror.example/cubin"),
        ("install-cubin-wheel", "--cubin-index-url", "https://mirror.example/cubin"),
        ("install-jit-cache-wheel", "--index-url", "https://mirror.example/jit"),
        (
            "install-jit-cache-wheel",
            "--jit-cache-index-url",
            "https://mirror.example/jit",
        ),
    ],
)
def test_install_wheel_cmds_accept_download_kernels_index_url_spelling(
    monkeypatch, command, flag, expected_url
):
    def fail_run(*_args, **_kwargs):
        raise AssertionError("subprocess.run should not be called for dry-run")

    monkeypatch.setattr("flashinfer.__main__.subprocess.run", fail_run)

    out = _test_cmd_helper(
        [
            command,
            "--flashinfer-version",
            "0.4.1",
            *(
                ["--cuda-version", "12.9"]
                if command == "install-jit-cache-wheel"
                else []
            ),
            flag,
            expected_url,
            "--dry-run",
        ]
    )

    _assert_output_contains_all(out, f"--index-url {expected_url}")


def test_kernel_wheel_install_cmds_share_option_help():
    """Options the install commands share must not drift apart."""
    import click

    from flashinfer.__main__ import cli

    def option_help(command_name):
        command = cli.commands[command_name]
        return {
            option: param.help
            for param in command.params
            for option in param.opts
            if isinstance(param, click.Option)
        }

    cubin = option_help("install-cubin-wheel")
    jit_cache = option_help("install-jit-cache-wheel")
    kernels = option_help("download-kernels")

    for option in ("--cuda-version", "--mode", "--sm"):
        assert jit_cache[option] == kernels[option], option
    for option in ("--flashinfer-version", "--nightly", "--dry-run"):
        assert cubin[option] == jit_cache[option] == kernels[option], option
    assert cubin["--cubin-index-url"] == kernels["--cubin-index-url"]
    assert jit_cache["--jit-cache-index-url"] == kernels["--jit-cache-index-url"]


def test_download_kernels_cmd_allows_local_flashinfer_version(monkeypatch):
    def fail_run(*_args, **_kwargs):
        raise AssertionError("subprocess.run should not be called for dry-run")

    monkeypatch.setattr("flashinfer.__main__.subprocess.run", fail_run)

    out = _test_cmd_helper(
        [
            "download-kernels",
            "--cuda-version",
            "12.9",
            "--flashinfer-version",
            "0.4.1+cu124",
            "--dry-run",
        ]
    )

    _assert_output_contains_all(
        out,
        "FlashInfer version: 0.4.1+cu124",
        "flashinfer-cubin==0.4.1",
        "flashinfer-jit-cache==0.4.1+cu129",
        "Dry run requested; pip install was not executed.",
    )


def test_download_kernels_cmd_attempts_jit_cache_after_cubin_failure(monkeypatch):
    from click.testing import CliRunner

    from flashinfer.__main__ import cli

    recorded = []

    def mock_run(cmd, check=False):
        recorded.append((cmd, check))

        class Result:
            returncode = 1 if cmd[-1].startswith("flashinfer-cubin==") else 0

        return Result()

    monkeypatch.setattr("flashinfer.__main__.subprocess.run", mock_run)

    runner = CliRunner()
    result = runner.invoke(
        cli,
        ["download-kernels", "--cuda-version", "12.9", "--flashinfer-version", "0.4.1"],
    )

    assert result.exit_code != 0
    _assert_output_contains_all(
        result.output,
        "flashinfer-cubin install failed: pip install failed with exit code 1.",
        "=== JIT Cache Wheel Install ===",
        "flashinfer-jit-cache==0.4.1+cu129",
        "flashinfer-jit-cache installed successfully",
        "One or more kernel wheel installs failed:",
    )
    assert len(recorded) == 2
    assert recorded[0][0][-1] == "flashinfer-cubin==0.4.1"
    assert recorded[1][0][-1] == "flashinfer-jit-cache==0.4.1+cu129"


@pytest.mark.parametrize("dry_run", [False, True])
def test_download_kernels_cmds_as_invoked_by_vllm(monkeypatch, dry_run):
    """Keep the commands vLLM's ``vllm download-kernels`` wrapper runs working.

    vLLM (vllm/entrypoints/cli/download_kernels.py) runs ``python -m flashinfer
    download-kernels`` when PyTorch's CUDA is 12.9 or newer and
    ``install-cubin-wheel`` otherwise, appending only ``--dry-run``. Both must
    keep working with no other flags and with the CUDA version detected from
    PyTorch.
    """
    import flashinfer.__main__ as flashinfer_main

    recorded = []

    def mock_run(cmd, check=False):
        recorded.append(cmd)

        class Result:
            returncode = 0

        return Result()

    monkeypatch.setattr("flashinfer.__main__.subprocess.run", mock_run)
    monkeypatch.setattr("flashinfer.__main__.__version__", "0.4.1")
    monkeypatch.setattr(flashinfer_main.torch.version, "cuda", "13.0")
    dry_run_args = ["--dry-run"] if dry_run else []

    out = _test_cmd_helper(["download-kernels", *dry_run_args])
    _assert_output_contains_all(
        out,
        "flashinfer-cubin==0.4.1",
        "Install mode: all",
        "https://flashinfer.ai/whl/cu130",
        "flashinfer-jit-cache==0.4.1+cu130",
    )

    out = _test_cmd_helper(["install-cubin-wheel", *dry_run_args])
    _assert_output_contains_all(out, "flashinfer-cubin==0.4.1")

    if dry_run:
        assert recorded == []
    else:
        assert [cmd[-1] for cmd in recorded] == [
            "flashinfer-cubin==0.4.1",
            "flashinfer-jit-cache==0.4.1+cu130",
            "flashinfer-cubin==0.4.1",
        ]
        # mode "all" lets pip resolve every provider from the shim.
        assert "--no-deps" not in recorded[1]


def test_download_kernels_cmd_with_stale_kernel_wheels_real(tmp_path):
    """Kernel wheels left behind by an upgrade must not block their replacement.

    Regression test for #5886. The mismatch is detected while ``flashinfer`` is
    imported, before the CLI runs, so this has to start a fresh interpreter.
    """
    import flashinfer

    if flashinfer.__version__ == "0.0.0+unknown":
        pytest.skip("Source checkouts without build metadata skip the version check.")

    for package, version, entry_point in (
        ("flashinfer_cubin", "0.0.1", "get_cubin_dir"),
        ("flashinfer_jit_cache", "0.0.1+cu130", "get_jit_cache_providers"),
    ):
        (tmp_path / package).mkdir()
        (tmp_path / package / "__init__.py").write_text(
            f"__version__ = {version!r}\n"
            f"def {entry_point}():\n"
            f"    raise AssertionError('stale {package} must not be used')\n"
        )
    env = {
        name: value
        for name, value in os.environ.items()
        if name not in ("FLASHINFER_CUBIN_DIR", "FLASHINFER_DISABLE_VERSION_CHECK")
    }
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, (str(tmp_path), env.get("PYTHONPATH")))
    )

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "flashinfer",
            "download-kernels",
            "--cuda-version",
            "13.0",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )

    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    public_version = Version(flashinfer.__version__).public
    _assert_output_contains_all(
        output,
        "Ignoring incompatible flashinfer-cubin package",
        "Ignoring incompatible flashinfer-jit-cache package",
        "flashinfer download-kernels",
        f"flashinfer-cubin=={public_version}",
        f"flashinfer-jit-cache=={public_version}+cu130",
    )


class MockJitSpec:
    """Mock JitSpec for testing export-compile-commands."""

    def __init__(self, name, compile_commands):
        self.name = name
        self._compile_commands = compile_commands

    def get_compile_commands(self):
        return self._compile_commands


def test_export_compile_commands_mocked(monkeypatch, tmp_path):
    """
    Test that export-compile-commands writes correct JSON output.
    """
    # Create mock specs with compile commands
    mock_specs = {
        "module_a": MockJitSpec(
            "module_a",
            [
                {
                    "directory": "/path/to/build",
                    "command": "nvcc -c kernel_a.cu",
                    "file": "kernel_a.cu",
                }
            ],
        ),
        "module_b": MockJitSpec(
            "module_b",
            [
                {
                    "directory": "/path/to/build",
                    "command": "nvcc -c kernel_b.cu",
                    "file": "kernel_b.cu",
                }
            ],
        ),
    }

    monkeypatch.setattr("flashinfer.__main__._ensure_modules_registered", lambda: [])
    monkeypatch.setattr(
        "flashinfer.__main__.jit_spec_registry.get_all_specs", lambda: mock_specs
    )

    # Use tmp_path to write output file
    output_file = tmp_path / "compile_commands.json"
    out = _test_cmd_helper(["export-compile-commands", str(output_file)])

    assert "Successfully exported 2 compile commands" in out
    assert output_file.exists()

    # Verify JSON content
    import json

    with open(output_file) as f:
        commands = json.load(f)

    assert len(commands) == 2
    assert commands[0]["file"] == "kernel_a.cu"
    assert commands[1]["file"] == "kernel_b.cu"


def test_export_compile_commands_output_option(monkeypatch, tmp_path):
    """
    Test that --output option overrides PATH argument.
    """
    mock_specs = {
        "module_a": MockJitSpec(
            "module_a",
            [{"directory": "/build", "command": "nvcc -c a.cu", "file": "a.cu"}],
        ),
    }

    monkeypatch.setattr("flashinfer.__main__._ensure_modules_registered", lambda: [])
    monkeypatch.setattr(
        "flashinfer.__main__.jit_spec_registry.get_all_specs", lambda: mock_specs
    )

    # PATH argument should be ignored when --output is specified
    output_file = tmp_path / "custom_output.json"
    ignored_file = tmp_path / "ignored.json"
    out = _test_cmd_helper(
        ["export-compile-commands", str(ignored_file), "--output", str(output_file)]
    )

    assert "Successfully exported 1 compile commands" in out
    assert output_file.exists()
    assert not ignored_file.exists()


def test_export_compile_commands_no_modules(monkeypatch, tmp_path):
    """
    Test that export-compile-commands handles empty module registry.
    """
    monkeypatch.setattr("flashinfer.__main__._ensure_modules_registered", lambda: [])
    monkeypatch.setattr(
        "flashinfer.__main__.jit_spec_registry.get_all_specs", lambda: {}
    )

    output_file = tmp_path / "compile_commands.json"
    out = _test_cmd_helper(["export-compile-commands", str(output_file)])

    assert "No modules found" in out
    # File should not be created when no modules exist
    assert not output_file.exists()
