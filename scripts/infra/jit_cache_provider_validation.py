"""Shared validation primitives for FlashInfer JIT-cache provider artifacts."""

from __future__ import annotations

import configparser
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
import tempfile
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from email.parser import BytesParser
from pathlib import Path
from typing import Any, Callable, Mapping

_CUDA_ARCHITECTURE_PATH = (
    Path(__file__).resolve().parents[2] / "flashinfer/jit/_cuda_architecture.py"
)
_CUDA_ARCHITECTURE_SPEC = importlib.util.spec_from_file_location(
    "_flashinfer_jit_cuda_architecture", _CUDA_ARCHITECTURE_PATH
)
if _CUDA_ARCHITECTURE_SPEC is None or _CUDA_ARCHITECTURE_SPEC.loader is None:
    raise ImportError(
        f"Could not load CUDA architecture helpers from {_CUDA_ARCHITECTURE_PATH}"
    )
_cuda_architecture = importlib.util.module_from_spec(_CUDA_ARCHITECTURE_SPEC)
sys.modules[_CUDA_ARCHITECTURE_SPEC.name] = _cuda_architecture
_CUDA_ARCHITECTURE_SPEC.loader.exec_module(_cuda_architecture)
cuda_binary_target_compatibility_score = (
    _cuda_architecture.cuda_binary_target_compatibility_score
)
provider_cute_dsl_targets = _cuda_architecture.provider_cute_dsl_targets


_CUDA_VERSIONS_PATH = Path(__file__).resolve().parents[2] / "ci/cuda-versions.json"


def provider_runtime_stack() -> dict[str, str]:
    """The exact TVM-FFI / CuTe-DSL versions CuTe-DSL objects must be built with."""
    config = json.loads(_CUDA_VERSIONS_PATH.read_text(encoding="utf-8"))
    return dict(config["provider_runtime_stack"])


def cute_dsl_stack_issues(recorded: str, expected: Mapping[str, str]) -> list[str]:
    """Differences between a ``cute_dsl_provider_version`` and the expected stack.

    The DSL ships as several ``nvidia-cutlass-dsl*`` distributions that must
    all carry the DSL version.
    """
    versions: dict[str, str] = {}
    for item in filter(None, recorded.split(";")):
        name, sep, version = item.partition("==")
        if not sep:
            return [f"malformed entry {item!r}"]
        name = canonicalize_distribution(name)
        if name in versions:
            return [f"duplicate entry {name}"]
        versions[name] = version
    issues = []
    for package, version in expected.items():
        package = canonicalize_distribution(package)
        family = [
            name
            for name in versions
            if name == package
            or (package == "nvidia-cutlass-dsl" and name.startswith(package + "-"))
        ]
        if package not in versions:
            issues.append(f"{package} missing")
        issues.extend(
            f"{name}=={versions[name]} (expected {version})"
            for name in sorted(family)
            if versions[name] != version
        )
    return issues


def canonicalize_distribution(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


@dataclass(frozen=True)
class Wheel:
    path: Path
    distribution: str
    version: str
    requirements: tuple[str, ...]
    contents: tuple[str, ...]
    metadata_path: str

    @classmethod
    def open(cls, path: Path) -> "Wheel":
        with zipfile.ZipFile(path) as archive:
            contents = tuple(sorted(archive.namelist()))
            metadata_paths = [
                name for name in contents if name.endswith(".dist-info/METADATA")
            ]
            if len(metadata_paths) != 1:
                raise ValueError(
                    f"{path.name}: expected one METADATA file, found "
                    f"{len(metadata_paths)}"
                )
            metadata_path = metadata_paths[0]
            metadata = BytesParser().parsebytes(archive.read(metadata_path))
        return cls(
            path=path,
            distribution=metadata["Name"],
            version=metadata["Version"],
            requirements=tuple(metadata.get_all("Requires-Dist", [])),
            contents=contents,
            metadata_path=metadata_path,
        )


def linux_library_name(module: str) -> str:
    """Provider library file name on Linux: ``<module>/<module>.so``."""
    return f"{module}.so"


def windows_library_name(module: str) -> str:
    """Provider library file name on Windows: ``<module>/module.dll``.

    Matches ``flashinfer.jit.env.jit_library_name`` from the Windows build port,
    which shortens the file name to stay under MAX_PATH.
    """
    return "module.dll"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def cuda_binary_target_is_compatible(
    binary_target: str, device_architecture: str
) -> bool:
    """Return whether a SASS target can execute on a device architecture."""
    return (
        cuda_binary_target_compatibility_score(binary_target, device_architecture)
        is not None
    )


def _cuda_architecture_issues(
    binary_targets: list[str], device_architectures: list[str]
) -> tuple[list[str], list[str]]:
    incompatible_targets = [
        target
        for target in binary_targets
        if not any(
            cuda_binary_target_is_compatible(target, architecture)
            for architecture in device_architectures
        )
    ]
    uncovered_architectures = [
        architecture
        for architecture in device_architectures
        if not any(
            cuda_binary_target_is_compatible(target, architecture)
            for target in binary_targets
        )
    ]
    return incompatible_targets, uncovered_architectures


def normalize_requirement(requirement: str) -> tuple[str, str]:
    match = re.fullmatch(r"\s*([A-Za-z0-9_.-]+)\s*==\s*([^\s;]+)\s*", requirement)
    if match is None:
        raise ValueError(f"Expected an exact provider pin, got {requirement!r}")
    return canonicalize_distribution(match.group(1)), match.group(2)


def read_provider_manifest(wheel: Wheel, provider: str) -> tuple[dict[str, Any], str]:
    package_suffix = f"flashinfer_jit_cache/providers/{provider}/manifest.json"
    manifest_paths = [
        path
        for path in wheel.contents
        if path == package_suffix or path.endswith(f".data/purelib/{package_suffix}")
    ]
    require(
        len(manifest_paths) == 1,
        f"{wheel.path.name}: expected one {package_suffix}, found {manifest_paths}",
    )
    manifest_path = manifest_paths[0]
    package_prefix = manifest_path.removesuffix("/manifest.json")
    with zipfile.ZipFile(wheel.path) as archive:
        manifest = json.loads(archive.read(manifest_path))
    return manifest, package_prefix


def validate_provider(
    wheel: Wheel,
    provider: str,
    expected_version: str,
    expected_platform_tag: str | None = None,
    library_name: Callable[[str], str] = linux_library_name,
    cute_dsl_stack: Mapping[str, str] | None = None,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Check one provider wheel; ``library_name`` maps a module to its file name.

    ``cute_dsl_stack`` defaults to ``provider_runtime_stack()``.
    """
    expected_distribution = f"flashinfer-jit-cache-{provider}"
    require(
        canonicalize_distribution(wheel.distribution) == expected_distribution,
        f"Unexpected provider distribution: {wheel.distribution}",
    )
    require(
        wheel.version == expected_version,
        f"Provider version {wheel.version} does not match {expected_version}",
    )
    require(not wheel.requirements, "Provider wheel must not depend on other wheels")
    if expected_platform_tag:
        require(
            wheel.path.name.endswith(f"-{expected_platform_tag}.whl"),
            f"Provider wheel {wheel.path.name} does not use {expected_platform_tag}",
        )

    manifest, package_prefix = read_provider_manifest(wheel, provider)
    require(manifest.get("schema_version") == 1, "Unsupported provider manifest")
    require(manifest.get("provider_id") == provider, "Provider ID mismatch")
    require(
        canonicalize_distribution(str(manifest.get("distribution", "")))
        == expected_distribution,
        "Provider manifest distribution mismatch",
    )
    require(manifest.get("version") == expected_version, "Manifest version mismatch")
    require(
        manifest.get("cuda_architectures") == [provider],
        "Provider manifest must declare exactly its own architecture",
    )

    module_paths: dict[str, str] = {}
    so_prefix = f"{package_prefix}/jit_cache/"
    library_suffix = Path(library_name("module")).suffix
    for path in wheel.contents:
        if not path.startswith(so_prefix) or not path.endswith(library_suffix):
            continue
        relative = path.removeprefix(so_prefix)
        parts = relative.split("/")
        require(
            len(parts) == 2 and parts[1] == library_name(parts[0]),
            f"Unexpected provider shared-library path: {path}",
        )
        module_paths[parts[0]] = path

    require(module_paths, "Provider wheel contains no shared libraries")
    # CuTe-DSL modules: <module>_<target>_cute_dsl/{*.o, meta.json}, where the
    # target is the provider's own tag or, for a family provider, a member's.
    targets = provider_cute_dsl_targets(provider)
    cute_dsl_modules: dict[str, str] = {}
    for path in wheel.contents:
        if not path.startswith(so_prefix) or not path.endswith(".o"):
            continue
        parts = path.removeprefix(so_prefix).split("/")
        target = next((t for t in targets if parts[0].endswith(f"_{t}_cute_dsl")), None)
        require(
            len(parts) == 2 and target is not None,
            f"Unexpected provider CuTe-DSL object path: {path}",
        )
        cute_dsl_modules[parts[0]] = target
    with zipfile.ZipFile(wheel.path) as archive:
        for module, target in cute_dsl_modules.items():
            meta_path = f"{so_prefix}{module}/meta.json"
            require(meta_path in wheel.contents, f"Missing {meta_path}")
            meta = json.loads(archive.read(meta_path))
            require(
                meta.get("arch") == target
                and bool(meta.get("cute_dsl_provider_version"))
                and bool(meta.get("source_sha256")),
                f"Invalid CuTe-DSL provider metadata: {meta_path}",
            )
            if cute_dsl_stack is None:
                cute_dsl_stack = provider_runtime_stack()
            issues = cute_dsl_stack_issues(
                meta["cute_dsl_provider_version"], cute_dsl_stack
            )
            require(
                not issues,
                f"{meta_path} was built on a stack the serving engines cannot "
                f"load ({'; '.join(issues)}); see provider_runtime_stack in "
                "ci/cuda-versions.json",
            )
    manifest_modules = set(manifest.get("modules", []))
    require(
        manifest_modules == set(module_paths) | set(cute_dsl_modules),
        "Provider manifest modules do not match packaged shared libraries",
    )

    entry_points_path = wheel.metadata_path.replace("METADATA", "entry_points.txt")
    require(
        entry_points_path in wheel.contents,
        f"{wheel.path.name}: missing provider entry point",
    )
    parser = configparser.ConfigParser(interpolation=None)
    with zipfile.ZipFile(wheel.path) as archive:
        parser.read_string(archive.read(entry_points_path).decode())
    group = "flashinfer.jit_cache.providers"
    require(parser.has_section(group), f"Missing {group} entry-point group")
    expected_entry_point = f"flashinfer_jit_cache.providers.{provider}:get_provider"
    require(
        parser.get(group, provider, fallback="").strip() == expected_entry_point,
        f"Provider entry point does not match {expected_entry_point}",
    )
    return manifest, module_paths


def validate_shim(
    wheel: Wheel,
    expected_version: str,
    expected_providers: set[str],
    expected_platform_tag: str | None = None,
) -> None:
    require(
        canonicalize_distribution(wheel.distribution) == "flashinfer-jit-cache",
        f"Unexpected shim distribution: {wheel.distribution}",
    )
    require(
        wheel.version == expected_version,
        f"Shim version {wheel.version} does not match {expected_version}",
    )
    require(
        not any(path.endswith((".so", ".dll")) for path in wheel.contents),
        "Shim wheel must not contain shared libraries",
    )
    if expected_platform_tag:
        require(
            wheel.path.name.endswith(f"-{expected_platform_tag}.whl"),
            f"Shim wheel {wheel.path.name} does not use {expected_platform_tag}",
        )

    normalized_requirements = [
        normalize_requirement(requirement) for requirement in wheel.requirements
    ]
    requirements = dict(normalized_requirements)
    require(
        len(requirements) == len(normalized_requirements),
        "Shim contains duplicate provider requirements",
    )
    expected_requirements = {
        f"flashinfer-jit-cache-{provider}": expected_version
        for provider in expected_providers
    }
    require(
        requirements == expected_requirements,
        f"Shim requirements {requirements} do not match {expected_requirements}",
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_validation_report(
    output_dir: Path,
    wheels: Mapping[str, Wheel],
    provider: str,
    manifest: Mapping[str, Any],
    module_architectures: Mapping[str, list[str]],
    ptx_modules: list[str],
    report_filename: str,
) -> None:
    def is_compatible(targets: list[str]) -> bool:
        if not targets:
            return False
        incompatible, uncovered = _cuda_architecture_issues(targets, [provider])
        return not incompatible and not uncovered

    architecture_summary = {
        "provider_target_only": sum(
            targets == [provider] for targets in module_architectures.values()
        ),
        "compatible_targets": sum(
            targets != [provider] and is_compatible(targets)
            for targets in module_architectures.values()
        ),
        "incompatible_targets": sum(
            bool(targets) and not is_compatible(targets)
            for targets in module_architectures.values()
        ),
        "no_cubin": sum(not targets for targets in module_architectures.values()),
    }
    report = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "provider_id": provider,
        "version": manifest["version"],
        "cuda_architectures": manifest["cuda_architectures"],
        "module_count": len(manifest["modules"]),
        "modules": sorted(manifest["modules"]),
        "module_cuda_architectures": module_architectures,
        "module_cuda_architecture_summary": architecture_summary,
        "ptx_module_count": len(ptx_modules),
        "ptx_modules": ptx_modules,
        "wheels": {
            distribution: {
                "filename": wheel.path.name,
                "size_bytes": wheel.path.stat().st_size,
                "sha256": sha256(wheel.path),
            }
            for distribution, wheel in sorted(wheels.items())
        },
    }
    (output_dir / report_filename).write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )
    checksum_lines = [
        f"{details['sha256']}  {details['filename']}"
        for details in report["wheels"].values()
    ]
    (output_dir / "SHA256SUMS").write_text("\n".join(checksum_lines) + "\n")


def inspect_cuda_architectures(
    wheel: Wheel,
    module_paths: dict[str, str],
    provider: str,
    cuobjdump: Path,
    strict: bool,
) -> tuple[dict[str, list[str]], list[str]]:
    require(cuobjdump.is_file(), f"cuobjdump not found: {cuobjdump}")
    result: dict[str, list[str]] = {}
    ptx_modules: list[str] = []
    architecture_pattern = re.compile(r"\bsm[_-]?([0-9]{2,3}[af]?)\b", re.IGNORECASE)

    with tempfile.TemporaryDirectory(prefix="flashinfer-cuobjdump-") as temp_dir:
        temp_root = Path(temp_dir)
        with zipfile.ZipFile(wheel.path) as archive:
            for index, (module, archive_path) in enumerate(
                sorted(module_paths.items())
            ):
                extracted_path = temp_root / f"{index}.so"
                extracted_path.write_bytes(archive.read(archive_path))
                process = subprocess.run(
                    [str(cuobjdump), "--list-elf", str(extracted_path)],
                    check=False,
                    capture_output=True,
                    text=True,
                )
                if (
                    process.returncode != 0
                    and "does not contain device code" in process.stderr
                ):
                    result[module] = []
                    continue
                require(
                    process.returncode == 0,
                    f"cuobjdump failed for {module}: {process.stderr.strip()}",
                )
                targets = sorted(
                    {
                        f"sm{match.lower()}"
                        for match in architecture_pattern.findall(process.stdout)
                    }
                )
                result[module] = targets
                ptx_process = subprocess.run(
                    [str(cuobjdump), "--list-ptx", str(extracted_path)],
                    check=False,
                    capture_output=True,
                    text=True,
                )
                ptx_output = "\n".join(
                    output.strip()
                    for output in (ptx_process.stdout, ptx_process.stderr)
                    if output.strip()
                )
                require(
                    ptx_process.returncode == 0,
                    f"cuobjdump PTX inspection failed for {module}: {ptx_output}",
                )
                if "No PTX file found" not in ptx_output:
                    ptx_modules.append(module)

    architecture_issues = {}
    for module, targets in result.items():
        if not targets:
            continue
        incompatible_targets, uncovered_architectures = _cuda_architecture_issues(
            targets, [provider]
        )
        if incompatible_targets or uncovered_architectures:
            architecture_issues[module] = {
                "targets": targets,
                "incompatible": incompatible_targets,
                "uncovered": uncovered_architectures,
            }
    if strict and architecture_issues:
        examples = ", ".join(
            f"{module}={issues}"
            for module, issues in list(sorted(architecture_issues.items()))[:10]
        )
        require(
            False,
            f"{len(architecture_issues)} modules contain CUDA targets incompatible "
            f"with provider target {provider}: {examples}",
        )
    if strict and ptx_modules:
        examples = ", ".join(sorted(ptx_modules)[:10])
        require(
            False,
            f"{len(ptx_modules)} native-provider modules contain PTX: {examples}",
        )
    return result, sorted(ptx_modules)
