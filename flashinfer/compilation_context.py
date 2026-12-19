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


Global compilation context management for FlashInfer.
"""

import functools
import os
import platform
import logging
from typing import Callable, Optional

import torch

logger = logging.getLogger(__name__)


def _visible_nvml_handles(pynvml) -> list:
    """NVML handles of the CUDA-visible devices, in CUDA ordinal order.

    NVML enumerates every GPU in the system and ignores
    ``CUDA_VISIBLE_DEVICES``, so a CUDA ordinal is not an NVML index: with
    ``CUDA_VISIBLE_DEVICES=1,0`` CUDA device 0 is NVML index 1. Entries are
    either NVML indices or ``GPU-``/``MIG-`` UUIDs, and CUDA drops the first
    entry it cannot resolve together with everything after it.

    Numeric entries, and the order without ``CUDA_VISIBLE_DEVICES``, are NVML
    indices. They match CUDA's ordinals only under
    ``CUDA_DEVICE_ORDER=PCI_BUS_ID``; :func:`_nvml_order_matches_cuda` says
    when the result can be trusted.
    """
    all_handles = [
        pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(pynvml.nvmlDeviceGetCount())
    ]
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        return all_handles
    uuids = [_as_str(pynvml.nvmlDeviceGetUUID(h)) for h in all_handles]
    handles = []
    for entry in visible.split(","):
        entry = entry.strip()
        if entry.startswith("MIG-"):
            try:
                handles.append(pynvml.nvmlDeviceGetHandleByUUID(entry))
            except pynvml.NVMLError:
                break  # CUDA ignores this entry and all later ones
        elif entry.startswith("GPU-"):
            # CUDA accepts any unique UUID prefix; NVML lookups need the full UUID.
            matches = [
                h
                for h, u in zip(all_handles, uuids, strict=True)
                if u.startswith(entry)
            ]
            if len(matches) != 1:
                break
            handles.append(matches[0])
        else:
            try:
                index = int(entry)
            except ValueError:
                break
            if not 0 <= index < len(all_handles):
                break  # CUDA stops at a negative or out-of-range ordinal too
            handles.append(all_handles[index])
    return handles


def _nvml_order_matches_cuda(
    visible: str | None, all_caps: list[tuple[int, int]]
) -> bool:
    """Whether NVML indices name the devices CUDA would.

    NVML indexes GPUs in PCI bus order. CUDA does so only under
    ``CUDA_DEVICE_ORDER=PCI_BUS_ID``; under the default ``FASTEST_FIRST`` it puts
    the device it guesses is fastest first. On a GB300 + RTX PRO 6000 host that
    made ``CUDA_VISIBLE_DEVICES=0`` the GB300 to CUDA and the RTX to NVML. CUDA's
    order cannot be read without initializing CUDA, so NVML's order is trusted
    only when it cannot matter: PCI bus order, devices named by UUID alone, or
    GPUs (``all_caps``, every GPU on the host) that share one compute capability.
    """
    if os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID":
        return True
    if visible is not None and all(
        entry.strip().startswith(("GPU-", "MIG-")) for entry in visible.split(",")
    ):
        return True
    return len(set(all_caps)) <= 1


def _as_str(value) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


def _nvml_capability(pynvml, handle) -> tuple[int, int]:
    major, minor = pynvml.nvmlDeviceGetCudaComputeCapability(handle)
    return int(major), int(minor)


# NVML answers by (CUDA_VISIBLE_DEVICES, CUDA_DEVICE_ORDER): the capabilities
# and whether they are in CUDA ordinal order. Every CompilationContext() probes
# the devices, and resolving one module's AOT artifacts builds a new context, so
# before CUDA is initialized each lookup paid an NVML init/shutdown. On 8-GPU
# hosts that made `flashinfer show-config` spend 0.15-0.6 s per registered
# module, 8-23 minutes per CI job. A device's capability never changes, so a
# non-empty answer is kept; an empty one is not, so callers that retry empty
# detection still probe again.
_nvml_capabilities: dict[
    tuple[str | None, str | None], tuple[tuple[tuple[int, int], ...], bool]
] = {}


def _nvml_visible_capabilities() -> tuple[list[tuple[int, int]], bool] | None:
    """NVML's (capabilities, in CUDA ordinal order) or None if NVML can't answer.

    When the order is unknown (:func:`_nvml_order_matches_cuda`), CUDA sees as
    many devices as ``CUDA_VISIBLE_DEVICES`` resolves to, but which ones depends
    on its order, so the capabilities of every GPU on the host are returned: a
    superset of the visible ones.
    """
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    key = (visible, os.environ.get("CUDA_DEVICE_ORDER"))
    cached = _nvml_capabilities.get(key)
    if cached is not None:
        return list(cached[0]), cached[1]

    try:
        import pynvml

        pynvml.nvmlInit()
    except Exception as e:  # pynvml missing or NVML unavailable (e.g. no libnvidia-ml)
        logger.debug("NVML unavailable (%s); querying capabilities through torch", e)
        return None
    try:
        all_caps = [
            _nvml_capability(pynvml, pynvml.nvmlDeviceGetHandleByIndex(i))
            for i in range(pynvml.nvmlDeviceGetCount())
        ]
        ordered = _nvml_order_matches_cuda(visible, all_caps)
        caps = [_nvml_capability(pynvml, h) for h in _visible_nvml_handles(pynvml)]
        if caps and not ordered:
            logger.debug(
                "Mixed GPUs without CUDA_DEVICE_ORDER=PCI_BUS_ID; CUDA's device "
                "order is unknown until CUDA is initialized, so reporting every GPU"
            )
            caps = all_caps
        if caps:
            _nvml_capabilities[key] = (tuple(caps), ordered)
        return caps, ordered
    except pynvml.NVMLError as e:
        logger.debug("NVML query failed (%s); querying capabilities through torch", e)
        return None
    finally:
        pynvml.nvmlShutdown()


def get_visible_device_capabilities() -> list[tuple[int, int]]:
    """Return (major, minor) of the CUDA-visible devices without creating a context.

    ``torch.cuda.get_device_capability`` calls ``_lazy_init`` and forces a CUDA
    context. Import-time callers (JIT workspace naming, availability probes)
    must not do that — it breaks frameworks that need to control when and where
    the context is created (#4889). NVML answers the same question with no
    context, so it is used until CUDA is initialized.

    The list is per CUDA ordinal except before CUDA is initialized on a host
    with GPUs of different compute capability whose CUDA order NVML cannot know
    (no ``CUDA_DEVICE_ORDER=PCI_BUS_ID``, numeric or no ``CUDA_VISIBLE_DEVICES``).
    Then it holds every GPU's capability, a superset of the visible ones: right
    for choosing target architectures, not for indexing by device. Callers that
    index use :func:`get_visible_device_capabilities_by_ordinal`.
    """
    if torch.cuda.is_initialized():
        return _torch_capabilities()
    answer = _nvml_visible_capabilities()
    return _torch_capabilities() if answer is None else answer[0]


def get_visible_device_capabilities_by_ordinal() -> list[tuple[int, int]] | None:
    """Like :func:`get_visible_device_capabilities`, indexed by CUDA ordinal.

    None when that order is unknown without initializing CUDA (mixed GPUs, see
    :func:`get_visible_device_capabilities`); callers should then accept only
    what every GPU in ``get_visible_device_capabilities()`` supports.
    """
    if torch.cuda.is_initialized():
        return _torch_capabilities()
    answer = _nvml_visible_capabilities()
    if answer is None:
        return _torch_capabilities()
    caps, ordered = answer
    return caps if ordered or not caps else None


def _torch_capabilities() -> list[tuple[int, int]]:
    return [
        torch.cuda.get_device_capability(device)
        for device in range(torch.cuda.device_count())
    ]


@functools.cache
def cutlass_supports_sm107() -> bool:
    """Return True if the bundled CUTLASS submodule natively supports SM107.

    CUTLASS declares each supported architecture as a ``struct SmXXX`` in
    ``cutlass/arch/arch.h``; the presence of ``struct Sm107`` is the canonical
    signal that its arch tag, TMA macros, and tile schedulers recognise
    compute_107a. Until CUTLASS adds it, SM107 CUTLASS kernels must be built
    for the sm100f family target instead (see ``map_sm107_to_100f``).

    Falls back to False (treat as unsupported, keep the sm100f mapping) when the
    header cannot be located or read, preserving the safe default.
    """
    from flashinfer.jit import env as jit_env

    for include_dir in jit_env.CUTLASS_INCLUDE_DIRS:
        arch_header = include_dir / "cutlass" / "arch" / "arch.h"
        try:
            text = arch_header.read_text()
        except OSError:
            continue
        # CUTLASS declaring Sm107 is necessary but not sufficient; nvcc must agree.
        return "struct Sm107" in text and _nvcc_supports_sm107()
    return False


@functools.lru_cache(maxsize=1)
def _nvcc_supports_sm107() -> bool:
    """Can the nvcc we will actually invoke emit compute_107a? False on any error."""
    import subprocess

    from flashinfer.jit.cpp_ext import get_cuda_path

    try:
        nvcc = os.path.join(get_cuda_path(), "bin", "nvcc")
        out = subprocess.run(
            [nvcc, "--list-gpu-arch"], capture_output=True, text=True, timeout=60
        )
        if out.returncode != 0:
            return False
        return "compute_107" in out.stdout
    except Exception as e:
        logger.warning(f"Could not query nvcc for compute_107a support: {e}.")
        return False


class CompilationContext:
    COMMON_NVCC_FLAGS = [
        "-DFLASHINFER_ENABLE_FP8_E8M0",
        "-DFLASHINFER_ENABLE_FP4_E2M1",
    ] + (["-Xcompiler /Zc:preprocessor"] if platform.system() == "Windows" else [])

    @staticmethod
    def _normalize_cuda_arch(major: int, minor: int) -> tuple[int, str]:
        """Normalize a (major, minor) capability pair into a (major, minor_str)
        tuple with the correct architecture suffix for nvcc.

        SM 9.x  -> 'a' suffix (e.g. compute_90a)
        SM 12.0 -> allow CUDA 12.8+; prefer the ``f`` suffix on CUDA 12.9+
        (compute_120f). Keep the 12.8 path available because some consumer
        Blackwell environments ship torch/cu130 while exposing a 12.8 toolkit.
        SM 12.1+ -> preserve the minor version and require CUDA >= 12.9
        (e.g. compute_121a for SM121) so each variant still gets its own cubin.
        SM 10+  -> 'a' suffix (e.g. compute_100a)
        SM < 9  -> no suffix
        """
        if major == 9:
            return (major, str(minor) + "a")
        elif major == 12:
            from flashinfer.jit.cpp_ext import is_cuda_version_at_least

            if minor == 0:
                if is_cuda_version_at_least("12.9"):
                    return (major, "0f")
                if is_cuda_version_at_least("12.8"):
                    return (major, "0a")
                raise RuntimeError("SM 120 requires CUDA >= 12.8")
            if is_cuda_version_at_least("12.9"):
                return (major, str(minor) + "a")
            raise RuntimeError("SM 12.1+ requires CUDA >= 12.9")
        elif major >= 10:
            return (major, str(minor) + "a")
        return (major, str(minor))

    def __init__(self):
        self.TARGET_CUDA_ARCHS = set()
        if "FLASHINFER_CUDA_ARCH_LIST" in os.environ:
            for arch in os.environ["FLASHINFER_CUDA_ARCH_LIST"].split(" "):
                major, minor = arch.split(".")
                major = int(major)
                # If the user already provided a suffix (e.g. "12.0f"),
                # respect it as-is; otherwise normalise.
                if minor[-1].isalpha():
                    self.TARGET_CUDA_ARCHS.add((major, minor))
                else:
                    self.TARGET_CUDA_ARCHS.add(
                        self._normalize_cuda_arch(major, int(minor))
                    )
        else:
            try:
                for major, minor in get_visible_device_capabilities():
                    self.TARGET_CUDA_ARCHS.add(self._normalize_cuda_arch(major, minor))
            except Exception as e:
                try:
                    cuda_available = torch.cuda.is_available()
                except Exception as availability_error:  # pragma: no cover - defensive
                    cuda_available = f"<error: {availability_error!r}>"
                try:
                    device_count = torch.cuda.device_count()
                except Exception as device_count_error:  # pragma: no cover - defensive
                    device_count = f"<error: {device_count_error!r}>"
                logger.warning(
                    "Failed to get device capability: %r. "
                    "torch.cuda.is_available()=%s, torch.cuda.device_count()=%s",
                    e,
                    cuda_available,
                    device_count,
                )

    def get_nvcc_flags_list(
        self,
        supported_major_versions: list[int] = None,
        map_sm107_to_100f: bool = False,
        arch_filter: Optional[Callable[[int, str], bool]] = None,
    ) -> list[str]:
        supported_cuda_archs = self.TARGET_CUDA_ARCHS
        if supported_major_versions:
            supported_cuda_archs = [
                major_minor_tuple
                for major_minor_tuple in supported_cuda_archs
                if major_minor_tuple[0] in supported_major_versions
            ]
        if arch_filter is not None:
            supported_cuda_archs = [
                major_minor_tuple
                for major_minor_tuple in supported_cuda_archs
                if arch_filter(major_minor_tuple[0], major_minor_tuple[1])
            ]
        if len(supported_cuda_archs) == 0:
            raise RuntimeError(
                "No supported CUDA architectures found for major versions "
                f"{supported_major_versions} and arch filter {arch_filter!r}."
            )

        # SM107 (Rubin) falls back to the sm100f family target only while the
        # bundled CUTLASS lacks native compute_107a support; once CUTLASS adds
        # it, callers that opt in with map_sm107_to_100f get native sm107a
        # automatically, with no code change.
        # Second clause is unconditional: callers that never opt in must not emit it.
        apply_sm107_mapping = (
            map_sm107_to_100f and not cutlass_supports_sm107()
        ) or not _nvcc_supports_sm107()

        flags = []
        for major, minor in sorted(supported_cuda_archs):
            if apply_sm107_mapping and major == 10 and minor == "7a":
                flags.append("-gencode=arch=compute_100f,code=sm_100f")
            else:
                flags.append(
                    f"-gencode=arch=compute_{major}{minor},code=sm_{major}{minor}"
                )

        return flags + self.COMMON_NVCC_FLAGS
