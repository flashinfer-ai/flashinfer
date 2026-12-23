"""
Copyright (c) 2025 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

import copy
from email.parser import BytesParser
from importlib.util import find_spec
import os
from pathlib import Path
import re
from shutil import which
import subprocess
import sys
import sysconfig
import tempfile

import click
from packaging.requirements import InvalidRequirement, Requirement
from packaging.utils import canonicalize_name
from packaging.version import InvalidVersion, Version
from tabulate import tabulate  # type: ignore[import-untyped]
import torch

from .jit._cuda_architecture import (
    select_compatible_cuda_architecture,
)

from .artifacts import (
    ArtifactPath,
    download_artifacts,
    clear_cubin,
    get_artifacts_status,
)
from .jit import clear_cache_dir, jit_spec_registry
from .jit.cubin_loader import FLASHINFER_CUBINS_REPOSITORY
from .jit.env import FLASHINFER_CACHE_DIR, FLASHINFER_CUBIN_DIR
from .jit.core import current_compilation_context
from .jit.cpp_ext import get_cuda_path, get_cuda_version

# Import __version__ from centralized version module
from .version import __version__

# Keep this in sync with ci/cuda-versions.json. The CLI tests enforce it.
_SUPPORTED_JIT_CACHE_CUDA_VERSIONS = tuple(
    Version(version) for version in ("12.9", "13.0", "13.4", "13.5")
)


def _download_cubin():
    """Helper function to download cubin artifacts into FLASHINFER_CUBIN_DIR."""
    try:
        download_artifacts()
        click.secho("✅ All cubin download tasks completed successfully.", fg="green")
    except Exception as e:
        click.secho(f"❌ Cubin download failed: {e}", fg="red")


def _ensure_modules_registered():
    """Helper function to ensure modules are registered"""
    statuses = jit_spec_registry.get_all_statuses()
    if not statuses:
        click.secho("No modules found. Registering default modules...", fg="yellow")
        try:
            from .aot import register_default_modules

            num_registered = register_default_modules()
            click.secho(f"✅ Registered {num_registered} modules", fg="green")
            statuses = jit_spec_registry.get_all_statuses()
        except Exception as e:
            click.secho(f"❌ Module registration failed: {e}", fg="red")
    return statuses


def _parse_cuda_version(cuda_version: str | None) -> Version:
    if cuda_version is None:
        return _detect_cuda_version()

    normalized = cuda_version.strip().lower()
    if normalized.startswith("cu"):
        digits = normalized[2:]
        if not digits.isdigit() or len(digits) < 3:
            raise click.ClickException("CUDA version must look like '12.9' or 'cu129'.")
        normalized = f"{int(digits[:2])}.{int(digits[2:])}"

    try:
        return Version(normalized)
    except InvalidVersion as e:
        raise click.ClickException(
            f"Invalid CUDA version '{cuda_version}'. Use formats like '12.9' or 'cu129'."
        ) from e


def _detect_cuda_version() -> Version:
    if torch.version.cuda is not None:
        try:
            return Version(torch.version.cuda)
        except InvalidVersion as e:
            raise click.ClickException(
                f"Invalid PyTorch CUDA version '{torch.version.cuda}'."
            ) from e

    return get_cuda_version()


def _cuda_version_to_index_label(cuda_version: Version) -> str:
    return f"cu{cuda_version.major}{cuda_version.minor}"


def _resolve_jit_cache_cuda_version(cuda_version: Version) -> Version:
    compatible_versions = [
        supported_version
        for supported_version in _SUPPORTED_JIT_CACHE_CUDA_VERSIONS
        if supported_version.major == cuda_version.major
        and supported_version <= cuda_version
    ]
    if not compatible_versions:
        supported_labels = ", ".join(
            _cuda_version_to_index_label(version)
            for version in _SUPPORTED_JIT_CACHE_CUDA_VERSIONS
        )
        raise click.ClickException(
            f"No compatible flashinfer-jit-cache wheel found for CUDA {cuda_version}. "
            f"Supported wheel labels: {supported_labels}."
        )
    return max(compatible_versions)


def _get_public_flashinfer_version(flashinfer_version: str) -> str:
    if flashinfer_version == "0.0.0+unknown":
        raise click.ClickException(
            "Could not determine the installed FlashInfer version."
        )

    try:
        parsed_version = Version(flashinfer_version)
    except InvalidVersion as e:
        raise click.ClickException(
            f"Invalid FlashInfer version '{flashinfer_version}'."
        ) from e

    return parsed_version.public


def _build_jit_cache_requirement(flashinfer_version: str, cuda_index_label: str) -> str:
    public_version = _get_public_flashinfer_version(flashinfer_version)
    return f"flashinfer-jit-cache=={public_version}+{cuda_index_label}"


def _normalize_jit_cache_provider_tag(cuda_architecture: str) -> str:
    normalized = cuda_architecture.strip().lower()
    for prefix in ("compute_", "sm_", "sm"):
        if normalized.startswith(prefix):
            normalized = normalized[len(prefix) :]
            break
    normalized = normalized.replace(".", "").replace("_", "")
    if not re.fullmatch(r"\d{2,3}[af]?", normalized):
        raise click.ClickException(
            f"Invalid SM architecture '{cuda_architecture}'. "
            "Use a value such as 'sm80', 'sm90a', or 'sm120f'."
        )
    return f"sm{normalized}"


def _detect_jit_cache_target_tags() -> tuple[str, ...]:
    target_tags = tuple(
        sorted(
            {
                _normalize_jit_cache_provider_tag(f"{major}{minor}")
                for major, minor in current_compilation_context.TARGET_CUDA_ARCHS
            }
        )
    )
    if not target_tags:
        raise click.ClickException(
            "No CUDA architecture could be detected. Pass --sm explicitly when "
            "installing minimal jit-cache providers on a host without a visible GPU."
        )
    return target_tags


def _read_jit_cache_provider_tags(
    shim_dir: Path, expected_version: str
) -> tuple[str, ...]:
    """Read the provider inventory from an exact shim installed into shim_dir."""
    try:
        metadata_paths = sorted(shim_dir.glob("*.dist-info/METADATA"))
        if len(metadata_paths) != 1:
            raise ValueError(f"expected one METADATA file, found {len(metadata_paths)}")
        metadata = BytesParser().parsebytes(metadata_paths[0].read_bytes())

        if canonicalize_name(metadata["Name"] or "") != "flashinfer-jit-cache":
            raise ValueError(f"unexpected distribution {metadata['Name']!r}")
        if Version(metadata["Version"] or "") != Version(expected_version):
            raise ValueError(
                f"shim version {metadata['Version']!r} does not match {expected_version}"
            )

        provider_tags = []
        for requirement_text in metadata.get_all("Requires-Dist", []):
            requirement = Requirement(requirement_text)
            name = canonicalize_name(requirement.name)
            match = re.fullmatch(r"flashinfer-jit-cache-(sm[0-9]{2,3}[af]?)", name)
            if match is None:
                raise ValueError(f"unexpected shim dependency {requirement_text!r}")
            if str(requirement.specifier) != f"=={expected_version}":
                raise ValueError(
                    f"provider dependency is not pinned to {expected_version}: "
                    f"{requirement_text!r}"
                )
            provider_tags.append(match.group(1))
    except (
        InvalidRequirement,
        InvalidVersion,
        OSError,
        ValueError,
    ) as error:
        raise click.ClickException(
            f"Could not read the flashinfer-jit-cache {expected_version} provider "
            f"inventory: {error}"
        ) from error

    if not provider_tags:
        raise click.ClickException(
            f"The flashinfer-jit-cache {expected_version} shim has no providers."
        )
    return tuple(sorted(set(provider_tags)))


def _get_available_jit_cache_provider_tags(
    shim_requirement: str,
    expected_version: str,
    index_url: str,
    nightly: bool,
) -> tuple[str, ...]:
    """Install the small shim into a temporary directory and return its published
    provider set."""
    with tempfile.TemporaryDirectory(prefix="flashinfer-jit-cache-shim-") as temp_dir:
        cmd = [
            *_get_pip_install_cmd(),
            "--target",
            temp_dir,
            "--no-deps",
            "--only-binary=:all:",
        ]
        if nightly:
            cmd.append("--pre")
        cmd.extend(["--index-url", index_url, shim_requirement])
        result = subprocess.run(cmd, check=False, capture_output=True, text=True)
        if result.returncode != 0:
            output = (result.stderr or result.stdout).strip()
            raise click.ClickException(
                "Could not resolve the flashinfer-jit-cache shim needed to select "
                f"a minimal provider ({cmd[0]} exited with {result.returncode})"
                + (f":\n{output}" if output else ".")
            )
        return _read_jit_cache_provider_tags(Path(temp_dir), expected_version)


def _select_jit_cache_provider_tags(
    target_tags: tuple[str, ...], available_provider_tags: tuple[str, ...]
) -> tuple[str, ...]:
    """Select the best published provider for every requested CUDA target."""
    selected = set()
    for target in target_tags:
        provider = select_compatible_cuda_architecture(target, available_provider_tags)
        if provider is None:
            available = ", ".join(available_provider_tags)
            raise click.ClickException(
                f"No published jit-cache provider is compatible with {target}. "
                f"Available providers: {available}."
            )
        selected.add(provider)
    return tuple(sorted(selected))


def _build_jit_cache_provider_requirement(
    flashinfer_version: str, cuda_index_label: str, provider_tag: str
) -> str:
    public_version = _get_public_flashinfer_version(flashinfer_version)
    return f"flashinfer-jit-cache-{provider_tag}=={public_version}+{cuda_index_label}"


def _build_cubin_requirement(flashinfer_version: str) -> str:
    public_version = _get_public_flashinfer_version(flashinfer_version)
    return f"flashinfer-cubin=={public_version}"


def _build_cubin_index_url(nightly: bool) -> str:
    if nightly:
        return "https://flashinfer.ai/whl/nightly"
    return "https://flashinfer.ai/whl"


def _build_jit_cache_index_url(cuda_index_label: str, nightly: bool) -> str:
    base_url = _build_cubin_index_url(nightly)
    return f"{base_url}/{cuda_index_label}"


def _find_uv() -> str | None:
    """Find uv where it may be when this environment has no pip. `uv run`
    exports its own path as UV, and `pip install uv` puts it in the
    environment's scripts directory, which is only on PATH when activated."""
    candidates = (
        os.environ.get("UV"),
        which("uv", path=sysconfig.get_path("scripts")),
        which("uv"),
    )
    return next((uv for uv in candidates if uv and which(uv)), None)


def _get_pip_install_cmd() -> list[str]:
    uv = _find_uv()
    if uv is not None:
        try:
            config = (Path(sys.prefix) / "pyvenv.cfg").read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            config = ""
        created_by_uv = any(
            line.partition("=")[0].strip() == "uv" for line in config.splitlines()
        )
        if created_by_uv or find_spec("pip") is None:
            return [uv, "pip", "install", "--python", sys.executable]
    elif find_spec("pip") is None:
        raise click.ClickException(
            f"Neither pip nor uv is available to install packages into "
            f"{sys.prefix}. Install pip into this environment or put uv on PATH."
        )
    return [sys.executable, "-m", "pip", "install"]


def _build_pip_install_cmd(
    requirements: str | list[str],
    index_url: str,
    nightly: bool,
    no_deps: bool = True,
) -> list[str]:
    if isinstance(requirements, str):
        requirements = [requirements]
    cmd = [*_get_pip_install_cmd(), "--upgrade"]
    if no_deps:
        cmd.append("--no-deps")
    if nightly:
        cmd.append("--pre")
    cmd.extend(["--index-url", index_url, *requirements])
    return cmd


def _run_pip_install_cmd(cmd: list[str], dry_run: bool, success_message: str) -> None:
    click.secho("Command:", fg="magenta", nl=False)
    click.secho(f" {' '.join(cmd)}", fg="cyan")

    if dry_run:
        click.secho("Dry run requested; pip install was not executed.", fg="yellow")
        return

    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        raise click.ClickException(
            f"pip install failed with exit code {result.returncode}."
        )

    click.secho(success_message, fg="green")


def _install_cubin_wheel(
    flashinfer_version: str | None,
    index_url: str | None,
    nightly: bool,
    dry_run: bool,
) -> None:
    resolved_flashinfer_version = flashinfer_version or __version__
    requirement = _build_cubin_requirement(resolved_flashinfer_version)
    resolved_index_url = index_url or _build_cubin_index_url(nightly)
    cmd = _build_pip_install_cmd(requirement, resolved_index_url, nightly)

    click.secho("=== Cubin Wheel Install ===", fg="yellow")
    click.secho("FlashInfer version:", fg="magenta", nl=False)
    click.secho(f" {resolved_flashinfer_version}", fg="cyan")
    click.secho("Wheel index:", fg="magenta", nl=False)
    click.secho(f" {resolved_index_url}", fg="cyan")
    click.secho("Requirement:", fg="magenta", nl=False)
    click.secho(f" {requirement}", fg="cyan")
    _run_pip_install_cmd(cmd, dry_run, "✅ flashinfer-cubin installed successfully.")


def _install_jit_cache_wheel(
    cuda_version: str | None,
    flashinfer_version: str | None,
    index_url: str | None,
    nightly: bool,
    dry_run: bool,
    mode: str | None = None,
    sm_architectures: tuple[str, ...] = (),
) -> None:
    if mode is None:
        mode = "minimal" if sm_architectures else "all"
    elif sm_architectures and mode != "minimal":
        raise click.ClickException("--sm cannot be combined with --mode all.")

    detected_cuda_version = _parse_cuda_version(cuda_version)
    wheel_cuda_version = _resolve_jit_cache_cuda_version(detected_cuda_version)
    cuda_index_label = _cuda_version_to_index_label(wheel_cuda_version)
    resolved_flashinfer_version = flashinfer_version or __version__
    shim_requirement = _build_jit_cache_requirement(
        resolved_flashinfer_version, cuda_index_label
    )
    resolved_index_url = index_url or _build_jit_cache_index_url(
        cuda_index_label, nightly
    )

    provider_tags: tuple[str, ...] = ()
    requirements = [shim_requirement]
    if mode == "minimal":
        target_tags = tuple(
            sorted(
                {
                    _normalize_jit_cache_provider_tag(architecture)
                    for architecture in sm_architectures
                }
            )
        )
        if not target_tags:
            target_tags = _detect_jit_cache_target_tags()
        expected_version = (
            f"{_get_public_flashinfer_version(resolved_flashinfer_version)}"
            f"+{cuda_index_label}"
        )
        available_provider_tags = _get_available_jit_cache_provider_tags(
            shim_requirement,
            expected_version,
            resolved_index_url,
            nightly,
        )
        provider_tags = _select_jit_cache_provider_tags(
            target_tags, available_provider_tags
        )
        requirements.extend(
            _build_jit_cache_provider_requirement(
                resolved_flashinfer_version, cuda_index_label, provider_tag
            )
            for provider_tag in provider_tags
        )

    cmd = _build_pip_install_cmd(
        requirements,
        resolved_index_url,
        nightly,
        no_deps=mode == "minimal",
    )

    click.secho("=== JIT Cache Wheel Install ===", fg="yellow")
    click.secho("FlashInfer version:", fg="magenta", nl=False)
    click.secho(f" {resolved_flashinfer_version}", fg="cyan")
    click.secho("CUDA version:", fg="magenta", nl=False)
    click.secho(f" {detected_cuda_version}", fg="cyan")
    click.secho("Wheel CUDA label:", fg="magenta", nl=False)
    click.secho(f" {cuda_index_label}", fg="cyan")
    click.secho("Install mode:", fg="magenta", nl=False)
    click.secho(f" {mode}", fg="cyan")
    if provider_tags:
        click.secho("Providers:", fg="magenta", nl=False)
        click.secho(f" {', '.join(provider_tags)}", fg="cyan")
    click.secho("Wheel index:", fg="magenta", nl=False)
    click.secho(f" {resolved_index_url}", fg="cyan")
    click.secho("Requirement:", fg="magenta", nl=False)
    click.secho(f" {' '.join(requirements)}", fg="cyan")
    _run_pip_install_cmd(
        cmd, dry_run, "✅ flashinfer-jit-cache installed successfully."
    )


def _install_kernel_wheels(
    cuda_version: str | None,
    flashinfer_version: str | None,
    cubin_index_url: str | None,
    jit_cache_index_url: str | None,
    nightly: bool,
    dry_run: bool,
    sm_architectures: tuple[str, ...] = (),
    mode: str | None = None,
) -> None:
    # Reject invalid jit-cache selections before installing the cubin wheel, so a
    # bad flag does not first spend a multi-GB download and then fail.
    if mode is None:
        mode = "minimal" if sm_architectures else "all"
    elif sm_architectures and mode != "minimal":
        raise click.ClickException("--sm cannot be combined with --mode all.")
    for architecture in sm_architectures:
        _normalize_jit_cache_provider_tag(architecture)
    # Only an explicit --cuda-version is checked here: auto-detection may fail on
    # a host without CUDA, which must not block the architecture-independent
    # cubin wheel.
    if cuda_version is not None:
        _resolve_jit_cache_cuda_version(_parse_cuda_version(cuda_version))

    failures = []
    installers = [
        (
            "flashinfer-cubin",
            lambda: _install_cubin_wheel(
                flashinfer_version, cubin_index_url, nightly, dry_run
            ),
        ),
        (
            "flashinfer-jit-cache",
            lambda: _install_jit_cache_wheel(
                cuda_version,
                flashinfer_version,
                jit_cache_index_url,
                nightly,
                dry_run,
                mode=mode,
                sm_architectures=sm_architectures,
            ),
        ),
    ]

    for package_name, install in installers:
        try:
            install()
        except click.ClickException as e:
            message = e.format_message()
            failures.append(f"{package_name}: {message}")
            click.secho(f"❌ {package_name} install failed: {message}", fg="red")

    if failures:
        details = "\n".join(f"- {failure}" for failure in failures)
        raise click.ClickException(
            f"One or more kernel wheel installs failed:\n{details}"
        )


def _tolerate_console_encoding() -> None:
    """Keep status markers from failing on a legacy Windows console code page."""
    if os.name != "nt":
        return
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(errors="replace")


@click.group(invoke_without_command=True)
@click.option(
    "--download-cubin",
    "download_cubin_flag",
    is_flag=True,
    help="Download raw cubin artifacts to the local cache.",
)
@click.pass_context
def cli(ctx, download_cubin_flag):
    """FlashInfer CLI"""
    _tolerate_console_encoding()
    if download_cubin_flag:
        _download_cubin()
    elif ctx.invoked_subcommand is None:
        click.echo(ctx.get_help())


# list of environment variables
env_variables = {
    "FLASHINFER_CACHE_DIR": FLASHINFER_CACHE_DIR,
    "FLASHINFER_CUBIN_DIR": FLASHINFER_CUBIN_DIR,
    "FLASHINFER_CUDA_ARCH_LIST": current_compilation_context.TARGET_CUDA_ARCHS,
    "FLASHINFER_CUDA_VERSION": get_cuda_version(),
    "FLASHINFER_CUBINS_REPOSITORY": FLASHINFER_CUBINS_REPOSITORY,
    "CUDA_VERSION": get_cuda_version(),
}
try:
    env_variables["CUDA_HOME"] = get_cuda_path()
    found_nvcc = os.path.isfile(os.path.join(env_variables["CUDA_HOME"], "bin", "nvcc"))
except Exception:
    env_variables["CUDA_HOME"] = ""
    found_nvcc = False


@cli.command("collect-env")
@click.option("--json", "as_json", is_flag=True, help="Emit JSON instead of text")
def collect_env_cmd(as_json):
    """Dump a full environment report for bug reports.

    Covers versions (flashinfer/torch/vllm/sglang/cudnn/...), GPU and driver
    properties, and loaded-vs-installed GPU library disambiguation. Paste the
    output into GitHub issues.
    """
    from .collect_env import collect_env_info, format_report
    import json as json_mod

    report = collect_env_info()
    if as_json:
        click.echo(json_mod.dumps(report, indent=2))
    else:
        click.echo(format_report(report))


def _count_local_cubins() -> int:
    """Count the kernel binaries in FLASHINFER_CUBIN_DIR without any download."""
    return sum(
        1
        for _, _, names in os.walk(FLASHINFER_CUBIN_DIR)
        for name in names
        if name.endswith((".cubin", ".so"))
    )


@cli.command("show-config")
@click.option(
    "--offline",
    is_flag=True,
    help=(
        "Report local state only: count the cubins already in "
        "FLASHINFER_CUBIN_DIR instead of listing the cubin repository, and "
        "skip module registration, which can download kernel headers. "
        "FLASHINFER_SHOW_CONFIG_OFFLINE=1 does the same."
    ),
)
def show_config_cmd(offline):
    """Show configuration"""
    offline = offline or os.environ.get("FLASHINFER_SHOW_CONFIG_OFFLINE", "0") == "1"

    click.secho("=== Version Info ===", fg="yellow")
    click.secho("FlashInfer version:", fg="magenta", nl=False)
    click.secho(f" {__version__}", fg="cyan")

    # Check for additional packages
    try:
        import importlib.metadata

        try:
            cubin_version = importlib.metadata.version("flashinfer-cubin")
            click.secho("flashinfer-cubin version:", fg="magenta", nl=False)
            click.secho(f" {cubin_version}", fg="cyan")
        except importlib.metadata.PackageNotFoundError:
            click.secho("flashinfer-cubin:", fg="magenta", nl=False)
            click.secho(" Not installed", fg="red")

        try:
            jit_cache_version = importlib.metadata.version("flashinfer-jit-cache")
            click.secho("flashinfer-jit-cache version:", fg="magenta", nl=False)
            click.secho(f" {jit_cache_version}", fg="cyan")
        except importlib.metadata.PackageNotFoundError:
            click.secho("flashinfer-jit-cache:", fg="magenta", nl=False)
            click.secho(" Not installed", fg="red")
    except Exception as e:
        click.secho(f"Error checking package versions: {e}", fg="yellow")

    # Section: Torch Version Info
    import torch

    click.secho("=== Torch Version Info ===", fg="yellow")
    click.secho("Torch version:", fg="magenta", nl=False)
    click.secho(f" {torch.__version__}", fg="cyan")
    click.secho("CUDA runtime available:", fg="magenta", nl=False)
    if torch.cuda.is_available():
        click.secho(" Yes", fg="green")
    else:
        click.secho(" No", fg="red")
    click.secho("", fg="white")

    # Section: Environment Variables
    click.secho("=== Environment Variables ===", fg="yellow")
    for name, value in env_variables.items():
        click.secho(f"{name}:", fg="magenta", nl=False)
        click.secho(f" {value}", fg="cyan")
    click.secho("NVCC found:", fg="magenta", nl=False)
    if found_nvcc:
        click.secho(" Yes", fg="green")
    else:
        click.secho(" No", fg="red")
    click.secho("", fg="white")

    # Section: Artifact path
    click.secho("=== Artifact Path ===", fg="yellow")
    # list all artifact paths
    for name, path in ArtifactPath.__dict__.items():
        if not name.startswith("__"):
            click.secho(f"{name}:", fg="magenta", nl=False)
            click.secho(f" {path}", fg="cyan")
    click.secho("", fg="white")

    # Section: Downloaded Cubins
    click.secho("=== Downloaded Cubins ===", fg="yellow")

    if offline:
        click.secho(
            f"{_count_local_cubins()} cubins in {FLASHINFER_CUBIN_DIR}"
            " (offline: repository not listed)",
            fg="cyan",
        )
    else:
        status = get_artifacts_status()
        num_downloaded = sum(1 for _, exists in status if exists)
        total_cubins = len(status)

        click.secho(f"Downloaded {num_downloaded}/{total_cubins} cubins", fg="cyan")
    click.secho("", fg="white")

    # Section: Module Status
    click.secho("=== Module Status ===", fg="yellow")

    if offline:
        click.secho("Skipped (offline)", fg="cyan")
        return

    module_statuses = _ensure_modules_registered()
    if module_statuses:
        stats = jit_spec_registry.get_stats()
        click.secho(f"Total modules: {stats['total']}", fg="cyan")
        click.secho(f"compiled: {stats['compiled']}", fg="magenta")
        click.secho(f"Not compiled: {stats['not_compiled']}", fg="red")


@cli.command("list-cubins")
def list_cubins_cmd():
    """List downloaded cubins"""
    status = get_artifacts_status()
    table_data = []

    for file_name, exists in status:
        status_str = "Downloaded" if exists else "Missing"
        color = "green" if exists else "red"
        table_data.append([file_name, click.style(status_str, fg=color)])

    click.echo(tabulate(table_data, headers=["Cubin", "Status"], tablefmt="github"))
    click.secho("", fg="white")


@cli.command("download-cubin")
def download_cubin_cmd():
    """Download cubin artifacts into FLASHINFER_CUBIN_DIR."""
    _download_cubin()


# Options shared by the kernel-wheel install commands (install-cubin-wheel,
# install-jit-cache-wheel, download-kernels). Defining each option once keeps
# their names, help text and order identical across the commands.
_CUDA_VERSION_OPTION = click.option(
    "--cuda-version",
    default=None,
    help=(
        "Override CUDA version detection for the jit-cache wheel, e.g. '12.9' "
        "or 'cu129'. Defaults to the CUDA version of the installed PyTorch."
    ),
)
_FLASHINFER_VERSION_OPTION = click.option(
    "--flashinfer-version",
    default=None,
    help=(
        "Override the FlashInfer version to install matching wheels for. "
        "Defaults to the installed flashinfer-python version."
    ),
)
_MODE_OPTION = click.option(
    "--mode",
    type=click.Choice(("all", "minimal")),
    default=None,
    help=(
        "jit-cache providers to install: 'all' installs every provider "
        "declared by the shim; 'minimal' installs only the best compatible "
        "provider for each --sm target or, without --sm, each visible GPU (no "
        "baseline provider is added). Defaults to minimal when --sm is given, "
        "otherwise all."
    ),
)
_SM_OPTION = click.option(
    "--sm",
    "sm_architectures",
    multiple=True,
    help=(
        "CUDA architecture to install a jit-cache provider for, such as sm80, "
        "sm90a, or sm120f; the best compatible published provider is "
        "selected. Implies --mode minimal. May be repeated."
    ),
)
_CUBIN_INDEX_URL_HELP = (
    "Explicit flashinfer-cubin wheel index URL (overrides the FlashInfer index URL)."
)
_JIT_CACHE_INDEX_URL_HELP = (
    "Explicit flashinfer-jit-cache wheel index URL (overrides the CUDA-specific "
    "FlashInfer index URL)."
)
_NIGHTLY_OPTION = click.option(
    "--nightly",
    is_flag=True,
    help="Install from the nightly wheel indexes instead of the release indexes.",
)
_DRY_RUN_OPTION = click.option(
    "--dry-run",
    is_flag=True,
    help="Print the pip commands without executing them.",
)


@cli.command("install-cubin-wheel")
@_FLASHINFER_VERSION_OPTION
# --cubin-index-url matches the download-kernels spelling; --index-url is kept
# for existing callers.
@click.option(
    "--index-url",
    "--cubin-index-url",
    "index_url",
    default=None,
    help=_CUBIN_INDEX_URL_HELP,
)
@_NIGHTLY_OPTION
@_DRY_RUN_OPTION
def install_cubin_wheel_cmd(flashinfer_version, index_url, nightly, dry_run):
    """Install the matching flashinfer-cubin wheel."""
    _install_cubin_wheel(flashinfer_version, index_url, nightly, dry_run)


@cli.command("clear-cache")
def clear_cache_cmd():
    """Clear cache"""
    try:
        clear_cache_dir()
        click.secho("✅ Cache cleared successfully.", fg="green")
    except Exception as e:
        click.secho(f"❌ Cache clear failed: {e}", fg="red")


@cli.command("clear-cubin")
def clear_cubin_cmd():
    """Clear cubin"""
    try:
        clear_cubin()
        click.secho("✅ Cubin cleared successfully.", fg="green")
    except Exception as e:
        click.secho(f"❌ Cubin clear failed: {e}", fg="red")


@cli.command("install-jit-cache-wheel")
@_CUDA_VERSION_OPTION
@_FLASHINFER_VERSION_OPTION
@_MODE_OPTION
@_SM_OPTION
# --jit-cache-index-url matches the download-kernels spelling; --index-url is
# kept for existing callers.
@click.option(
    "--index-url",
    "--jit-cache-index-url",
    "index_url",
    default=None,
    help=_JIT_CACHE_INDEX_URL_HELP,
)
@_NIGHTLY_OPTION
@_DRY_RUN_OPTION
def install_jit_cache_wheel_cmd(
    cuda_version,
    flashinfer_version,
    mode,
    sm_architectures,
    index_url,
    nightly,
    dry_run,
):
    """Install the matching flashinfer-jit-cache wheel."""
    _install_jit_cache_wheel(
        cuda_version,
        flashinfer_version,
        index_url,
        nightly,
        dry_run,
        mode,
        sm_architectures,
    )


download_jit_cache_cmd = copy.copy(install_jit_cache_wheel_cmd)
download_jit_cache_cmd.hidden = True
cli.add_command(download_jit_cache_cmd, "download-jit-cache")


@cli.command("download-kernels")
@_CUDA_VERSION_OPTION
@_FLASHINFER_VERSION_OPTION
@_MODE_OPTION
@_SM_OPTION
@click.option("--cubin-index-url", default=None, help=_CUBIN_INDEX_URL_HELP)
@click.option("--jit-cache-index-url", default=None, help=_JIT_CACHE_INDEX_URL_HELP)
@_NIGHTLY_OPTION
@_DRY_RUN_OPTION
def download_kernels_cmd(
    cuda_version,
    flashinfer_version,
    mode,
    sm_architectures,
    cubin_index_url,
    jit_cache_index_url,
    nightly,
    dry_run,
):
    """Install matching flashinfer-cubin and flashinfer-jit-cache wheels.

    The flashinfer-cubin wheel covers every architecture; --mode and --sm only
    select which jit-cache providers are installed.
    """
    _install_kernel_wheels(
        cuda_version,
        flashinfer_version,
        cubin_index_url,
        jit_cache_index_url,
        nightly,
        dry_run,
        sm_architectures,
        mode,
    )


@cli.command("module-status")
@click.option("--detailed", is_flag=True, help="Show detailed information")
@click.option(
    "--filter",
    type=click.Choice(["all", "aot", "jit", "compiled", "not-compiled"]),
    default="all",
    help="Filter modules by compilation type or status",
)
def module_status_cmd(detailed, filter):
    """Show module compilation status"""
    statuses = _ensure_modules_registered()
    if not statuses:
        return

    # Apply filter
    filter_map = {
        "compiled": lambda s: s.is_compiled,
        "not-compiled": lambda s: not s.is_compiled,
    }
    if filter in filter_map:
        statuses = [s for s in statuses if filter_map[filter](s)]

    # Sort by name for consistent output
    statuses.sort(key=lambda x: x.name)

    if detailed:
        # Detailed view
        for status in statuses:
            click.secho(f"Module: {status.name}", fg="cyan", bold=True)
            click.secho(
                f"  Status: {click.style(status.status, fg='green' if status.is_compiled else 'red')}"
            )
            if status.library_path:
                click.secho(f"  Library: {status.library_path}", fg="white")
            click.secho(f"  Sources: {len(status.sources)} file(s)", fg="white")
            if status.needs_device_linking:
                click.secho("  Device Linking: Required", fg="yellow")
            click.secho(
                f"  Created: {status.created_at.strftime('%Y-%m-%d %H:%M:%S')}",
                fg="white",
            )
            click.echo()
    else:
        # Table view
        table_data = []
        for status in statuses:
            status_color = "green" if status.is_compiled else "red"
            table_data.append(
                [
                    status.name,
                    click.style(status.status, fg=status_color),
                    len(status.sources),
                    "Yes" if status.needs_device_linking else "No",
                ]
            )

        headers = ["Module Name", "Type", "Status", "Sources", "Device Linking"]
        click.echo(tabulate(table_data, headers=headers, tablefmt="github"))

    # Show summary statistics
    stats = jit_spec_registry.get_stats()
    click.echo()
    click.secho("=== Summary ===", fg="yellow")
    click.secho(f"Total modules: {stats['total']}", fg="cyan")
    click.secho(f"Compiled: {stats['compiled']}", fg="magenta")
    click.secho(f"Not compiled: {stats['not_compiled']}", fg="red")


@cli.command("list-modules")
@click.argument("module_name", required=False)
def list_modules_cmd(module_name):
    """List or inspect compilation modules"""
    # Register default modules if none exist
    statuses = _ensure_modules_registered()
    if not statuses:
        return

    if module_name:
        # Show specific module
        status = jit_spec_registry.get_spec_status(module_name)
        if not status:
            click.secho(f"Module '{module_name}' not found.", fg="red")
            return

        click.secho(f"Module: {status.name}", fg="cyan", bold=True)
        click.secho(
            f"Status: {click.style(status.status, fg='green' if status.is_compiled else 'red')}"
        )
        if status.library_path:
            click.secho(f"Library Path: {status.library_path}", fg="white")
        click.secho(
            f"Created: {status.created_at.strftime('%Y-%m-%d %H:%M:%S')}", fg="white"
        )
        click.secho(
            f"Device Linking: {'Required' if status.needs_device_linking else 'Not required'}",
            fg="white",
        )
        click.secho("Source Files:", fg="white")
        for i, source in enumerate(status.sources, 1):
            click.secho(f"  {i}. {source}", fg="white")
    else:
        # List all modules
        statuses = _ensure_modules_registered()
        if not statuses:
            return

        statuses.sort(key=lambda x: x.name)
        click.secho("Available compilation modules:", fg="cyan", bold=True)
        for status in statuses:
            status_color = "green" if status.is_compiled else "red"
            click.secho(
                f"  {status.name} - {click.style(status.status, fg=status_color)}"
            )


@cli.command("export-compile-commands")
@click.argument("path", required=False, default="compile_commands.json")
@click.option(
    "--output",
    "-o",
    default=None,
    help="Output file path (overrides PATH argument)",
)
def export_compile_commands_cmd(path, output):
    """Export compile commands to compile_commands.json

    PATH: Output file path (default: compile_commands.json)
    """
    import json

    # --output option overrides PATH argument
    output_path = output if output is not None else path

    # Register default modules if none exist
    _ensure_modules_registered()

    # Get all registered specs
    all_specs = jit_spec_registry.get_all_specs()

    if not all_specs:
        click.secho("No modules found to export.", fg="yellow")
        return

    # Collect all compile commands
    all_compile_commands = []
    for spec in all_specs.values():
        try:
            compile_commands = spec.get_compile_commands()
            all_compile_commands.extend(compile_commands)
        except Exception as e:
            click.secho(
                f"Warning: Failed to generate compile commands for {spec.name}: {e}",
                fg="yellow",
            )

    # Write to output file
    try:
        with open(output_path, "w") as f:
            json.dump(all_compile_commands, f, indent=2)
        click.secho(
            f"✅ Successfully exported {len(all_compile_commands)} compile commands to {output_path}",
            fg="green",
        )
    except Exception as e:
        click.secho(f"❌ Failed to write compile commands: {e}", fg="red")


@cli.command("generate-tactics-blocklist")
@click.option(
    "--output",
    "-o",
    default=None,
    help="Output JSON path. Default: tactics_<gpu_name>.json",
)
@click.option(
    "--quant-modes",
    multiple=True,
    help=(
        "Quant mode(s) to probe; repeat the flag to pass several. "
        "Defaults to all. Choices: NvFP4xNvFP4, Fp8-Block, NvFP4-CUTLASS, "
        "Fp8-PerTensor-CUTLASS, BF16-CUTLASS, BF16-Relu2-CUTLASS"
    ),
)
@click.option("--num-tokens", type=int, default=64, show_default=True)
@click.option("--num-experts", type=int, default=256, show_default=True)
@click.option("--hidden-size", type=int, default=7168, show_default=True)
@click.option("--intermediate-size", type=int, default=2048, show_default=True)
@click.option("--top-k", type=int, default=8, show_default=True)
@click.option(
    "--device", default="cuda:0", show_default=True, help="CUDA device to probe"
)
def generate_tactics_blocklist_cmd(
    output,
    quant_modes,
    num_tokens,
    num_experts,
    hidden_size,
    intermediate_size,
    top_k,
    device,
):
    """Probe the local GPU and write an offline tactics blocklist JSON.

    The autotuner consumes the file at runtime via the
    FLASHINFER_TACTICS_BLOCKLIST environment variable, skipping known-invalid
    tactics before profiling. Requires a GPU.
    """
    from .tactics_blocklist_gen import generate

    try:
        generate(
            output=output,
            quant_modes=list(quant_modes) or None,
            num_tokens=num_tokens,
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            top_k=top_k,
            device=device,
        )
    except ValueError as e:
        raise click.BadParameter(str(e)) from e


@cli.command("replay")
@click.option(
    "--dir",
    "dump_dir",
    required=True,
    help="Directory containing dump files (or root directory of session)",
)
def replay_cmd(dump_dir):
    """Replay API calls from dump directory"""
    from .api_logging import replay_sequence, replay_from_dump

    device = "cuda"

    if not os.path.exists(dump_dir):
        click.secho(f"❌ Directory not found: {dump_dir}", fg="red")
        return

    # Check if this is a single dump or a session / sequence root
    is_single_dump = os.path.exists(os.path.join(dump_dir, "metadata.jsonl"))

    try:
        if is_single_dump:
            click.secho(f"Replaying single dump from {dump_dir}...", fg="cyan")
            result = replay_from_dump(
                dump_dir, compare_outputs=True, device=device, run=True
            )
            if result.get("comparison_match"):
                click.secho("✅ Replay passed (outputs matched)", fg="green")
            elif result.get("execution_error"):
                click.secho(
                    f"❌ Execution failed: {result['execution_error']}", fg="red"
                )
            elif result.get("comparison_error"):
                click.secho(
                    f"⚠️  Replay unverified: {result['comparison_error']}", fg="yellow"
                )
            else:
                click.secho("⚠️  Replay finished but outputs did not match", fg="yellow")
        else:
            # Session / sequence replay
            click.secho(f"Replaying session from {dump_dir}...", fg="cyan")
            results = replay_sequence(dump_dir, device=device)

            passed = 0
            failed = 0
            unverified = 0

            for i, res in enumerate(results):
                dump_name = (
                    os.path.basename(res.get("dump_dir", ""))
                    if "dump_dir" in res
                    else f"call_{i + 1}"
                )
                # If replay_from_dump returned successfully, metadata might have the name
                if "metadata" in res and "function_name" in res["metadata"]:
                    func_name = res["metadata"]["function_name"]
                    dump_name = f"{func_name} ({dump_name})"

                if "error" in res:
                    click.secho(
                        f"[{i + 1}] {dump_name}: ❌ Error: {res['error']}", fg="red"
                    )
                    failed += 1
                elif res.get("comparison_match"):
                    click.secho(f"[{i + 1}] {dump_name}: ✅ Passed", fg="green")
                    passed += 1
                elif res.get("comparison_error"):
                    click.secho(
                        f"[{i + 1}] {dump_name}: ⚠️  Unverified: {res['comparison_error']}",
                        fg="yellow",
                    )
                    unverified += 1
                else:
                    click.secho(f"[{i + 1}] {dump_name}: ⚠️  Mismatch", fg="yellow")
                    failed += 1

            click.secho(
                f"\nSummary: {passed} passed, {failed} failed/mismatch, {unverified} unverified",
                fg="white",
            )

    except Exception as e:
        click.secho(f"❌ Replay failed: {e}", fg="red")


if __name__ == "__main__":
    cli()
