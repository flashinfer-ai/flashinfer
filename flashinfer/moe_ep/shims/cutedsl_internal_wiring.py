"""What FlashInfer uses from the vendored ``kernels/cutedsl_internal`` snapshot.

A refresh replaces every file under ``kernels/cutedsl_internal``. This module
stays outside it and lists the parts of the snapshot that FlashInfer depends
on: the registered kernel names with the snapshot entry points they build, the
modules the provider loader imports, and the entry points that are left
unexposed on purpose. The kernel registrations, the loader and the SM100 and
SM107 shims read these tables, and ``tests/cpu/moe_ep/test_cutedsl_internal_wiring.py``
checks them against the snapshot's ``_exports``.

Keep this module free of FlashInfer and third-party imports: the wiring test
loads it by file path so that it also runs where PyTorch is not installed.
"""

from __future__ import annotations

import hashlib
from functools import cache
from pathlib import Path
from typing import NamedTuple

SNAPSHOT_PACKAGE = "flashinfer.moe_ep.kernels.cutedsl_internal"
SNAPSHOT_ROOT = Path(__file__).resolve().parents[1] / "kernels" / "cutedsl_internal"


class InternalKernel(NamedTuple):
    """One registered kernel that runs on the internal provider.

    ``name`` is the name of the matching ``cutedsl_megamoe`` kernel with
    ``_internal`` appended. ``inference`` and ``genphase`` are the keys of the
    snapshot's ``_exports`` that the shim builds for that ``kernel_variant``.
    """

    name: str
    arch: str
    activation: str
    weights: str
    inference: str
    genphase: str

    @property
    def public_name(self) -> str:
        return self.name.removesuffix("_internal")


_SM100 = ("BlackwellInferenceMegaMoE", "BlackwellInferenceGenphaseMegaMoE")
_SM107 = ("RubinInferenceMegaMoE", "RubinInferenceGenphaseMegaMoE")

# Registered names are public API: add rows, never rename one.
INTERNAL_KERNELS = (
    InternalKernel(
        "sm100_nvfp4_nvfp4_bf16_cutedsl_internal", "sm100", "nvfp4", "nvfp4", *_SM100
    ),
    InternalKernel(
        "sm100_mxfp8_mxfp8_bf16_cutedsl_internal", "sm100", "mxfp8", "mxfp8", *_SM100
    ),
    InternalKernel(
        "sm100_mxfp8_mxfp4_bf16_cutedsl_internal", "sm100", "mxfp8", "mxfp4", *_SM100
    ),
    InternalKernel(
        "sm107_mxfp4_mxfp4_bf16_cutedsl_internal", "sm107", "mxfp4", "mxfp4", *_SM107
    ),
    InternalKernel(
        "sm107_mxfp8_mxfp4_bf16_cutedsl_internal", "sm107", "mxfp8", "mxfp4", *_SM107
    ),
    InternalKernel(
        "sm107_mxfp8_mxfp8_bf16_cutedsl_internal", "sm107", "mxfp8", "mxfp8", *_SM107
    ),
    InternalKernel(
        "sm107_nvfp4_nvfp4_bf16_cutedsl_internal", "sm107", "nvfp4", "nvfp4", *_SM107
    ),
)

# Modules the provider loader imports, relative to the snapshot package.
PROVIDER_MODULES = {
    "api": "sources.api",
    "quant_def": "sources.quant_def",
    "symmetric_buffer": "sources.communication.nvlink_domain.symmetric_buffer",
}

# Keys of ``_exports`` that no registered kernel builds, with the reason. An
# entry point belongs either here or in INTERNAL_KERNELS, so a refresh that
# adds, renames or removes one has to change this module.
UNEXPOSED_ENTRY_POINTS = {
    "BlackwellInferenceFc12": "no cutedsl_megamoe kernel to match",
    "RubinInferenceLocalMegaMoE": "no cutedsl_megamoe kernel to match",
}


def internal_kernels(arch: str) -> tuple[InternalKernel, ...]:
    return tuple(kernel for kernel in INTERNAL_KERNELS if kernel.arch == arch)


def entry_point(arch: str, variant: str) -> str:
    """Name of the snapshot entry point the ``arch`` shim builds for ``variant``.

    A shim builds one kernel class per architecture and variant, so the rows
    of one architecture have to agree.
    """
    names = {getattr(kernel, variant) for kernel in internal_kernels(arch)}
    if len(names) != 1:
        raise LookupError(
            f"cutedsl_internal has no single {variant!r} entry point for {arch}: "
            f"{sorted(names)}"
        )
    return names.pop()


@cache
def snapshot_digest(root: Path | None = None) -> str:
    """SHA-256 over the path and bytes of every Python file in the snapshot."""
    root = SNAPSHOT_ROOT if root is None else Path(root)
    files = sorted(
        (path.relative_to(root).as_posix(), path) for path in root.rglob("*.py")
    )
    digest = hashlib.sha256()
    for relative, path in files:
        data = path.read_bytes()
        for part in (relative.encode(), data):
            digest.update(len(part).to_bytes(8, "little"))
            digest.update(part)
    return digest.hexdigest()


def snapshot_revision() -> str:
    """Short snapshot digest for tuning keys.

    Tuning records made with the internal provider carry it, so records made
    with older kernels stop matching once a refresh changes any snapshot file.
    """
    return snapshot_digest()[:16]
