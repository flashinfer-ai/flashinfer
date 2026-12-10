# Copyright 2026 Co-developed by KDA (Kernel Design Agents)
# Copyright (c) 2026 KDA Team
# SPDX-License-Identifier: MIT
# See LICENSE.kda-for-kda.txt for the full license.

"""Load retained PTX kernels through the shared CUDA host shim.

Drivers supporting CUDA 13.2 can JIT PTX ISA 9.2 directly. Prefer that compiler
for the retained SM103a programs; older drivers use cubins assembled with
ptxas >= 13.2. Assembled cubins are cached in ``FLASHINFER_KDA_PTX_CACHE_DIR``
(default: the FlashInfer JIT cache); ``FLASHINFER_KDA_PTXAS`` selects ptxas.

``programs.json`` supplies the shared argument plan and launch parameters.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

from functools import cache
from pathlib import Path

import torch

from ...jit import env as jit_env

SHIMS = jit_env.FLASHINFER_CSRC_DIR / "kda" / "ptx"
PTX_ARCH = "sm_103a"
PTXAS_MIN_VERSION = (13, 2)


def _cuda_include() -> str:
    import triton

    root = Path(triton.__file__).resolve().parent
    include = root / "backends/nvidia/include"
    if not (include / "cuda.h").is_file():
        raise RuntimeError("CUDA driver headers are unavailable")
    return str(include)


def _ptxas_version(path: str) -> tuple[int, int]:
    text = subprocess.run(
        [path, "--version"], capture_output=True, text=True, check=True
    ).stdout
    match = re.search(r"release (\d+)\.(\d+)", text)
    return (int(match[1]), int(match[2])) if match else (0, 0)


@cache
def _ptxas() -> tuple[str, tuple[int, int]]:
    """Find a ptxas new enough for PTX ISA 9.2.

    Order: ``FLASHINFER_KDA_PTXAS``, the nvidia-cuda-nvcc wheel, ``CUDA_HOME``, ``PATH``.
    """
    candidates = [os.environ.get("FLASHINFER_KDA_PTXAS")]
    candidates += [str(Path(p) / "nvidia/cu13/bin/ptxas") for p in sys.path if p]
    cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if cuda_home:
        candidates.append(str(Path(cuda_home) / "bin/ptxas"))
    candidates += [shutil.which("ptxas"), "/usr/local/cuda/bin/ptxas"]
    for candidate in candidates:
        if not candidate or not os.access(candidate, os.X_OK):
            continue
        try:
            version = _ptxas_version(candidate)
        except (OSError, subprocess.CalledProcessError):
            continue
        if version >= PTXAS_MIN_VERSION:
            return candidate, version
    raise RuntimeError(
        "the retained PTX needs ptxas >= 13.2 (install nvidia-cuda-nvcc>=13.2 "
        "or set FLASHINFER_KDA_PTXAS)"
    )


def _validate_device() -> None:
    """Require the retained SM103a target before loading either image format."""
    major, minor = torch.cuda.get_device_capability()
    if (major, minor) != (10, 3):
        raise RuntimeError(
            f"the retained PTX targets {PTX_ARCH} (B300); this GPU is sm_{major}{minor}"
        )


def _cubin(name: str) -> bytes:
    """Assemble one retained PTX file for sm_103a, cached by content."""

    source = SHIMS / f"{name}.ptx"
    ptxas, version = _ptxas()
    digest = hashlib.sha256(source.read_bytes() + Path(ptxas).read_bytes()).hexdigest()[
        :16
    ]
    cache_dir = Path(
        os.environ.get(
            "FLASHINFER_KDA_PTX_CACHE_DIR", jit_env.FLASHINFER_JIT_DIR / "kda_ptx"
        )
    )
    cubin = cache_dir / (
        f"{name}-{digest}-ptxas{version[0]}.{version[1]}.{PTX_ARCH}.cubin"
    )
    if not cubin.exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache_dir) as temp_dir:
            partial = Path(temp_dir) / "kernel.cubin"
            subprocess.run(
                [ptxas, f"-arch={PTX_ARCH}", "-o", str(partial), str(source)],
                check=True,
            )
            partial.replace(cubin)
    return cubin.read_bytes()


@cache
def _image_kind() -> str:
    """Choose driver JIT when PTX ISA 9.2 is supported, otherwise ptxas."""
    driver = ctypes.CDLL("nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1")
    version = ctypes.c_int()
    get_version = driver.cuDriverGetVersion
    get_version.argtypes = [ctypes.POINTER(ctypes.c_int)]
    get_version.restype = ctypes.c_int
    if get_version(ctypes.byref(version)) != 0:
        raise RuntimeError("cannot query the CUDA driver version")
    return "driver_ptx" if version.value >= 13020 else "assembled_cubin"


def _kernel_image(name: str) -> bytes:
    """Validate the launch device and return its PTX or assembled cubin image."""
    _validate_device()
    if _image_kind() == "driver_ptx":
        return (SHIMS / f"{name}.ptx").read_bytes() + b"\0"
    return _cubin(name)


@cache
def _program_table() -> dict:
    return json.loads((SHIMS / "programs.json").read_text())


def _shim_source(program: dict) -> str:
    """Prepend one program's launch parameters to the shared shim source."""

    defines = {
        "MODULE_IDENT": program["module_ident"],
        "KERNEL_NAME": json.dumps(program["kernel"]),
        "DYNAMIC_SMEM_BYTES": program["dynamic_smem_bytes"],
        "V_BOX_ROWS": program["v_box_rows"],
        "OUT_BOX_DEPTH": program["out_box_depth"],
        "HANDOFF_FLAGS": int(program["handoff_flags"]),
        "CLUSTER_X": program["cluster_x"],
    }
    lines = [f"#define KDA_PTX_{key} {value}" for key, value in defines.items()]
    return "\n".join(lines) + "\n" + (SHIMS / "shim.cc").read_text()


@cache
def _load(name: str):
    """Compile and cache one shared FFI shim with its validated PTX or cubin image."""
    from ...jit.inline_cubin import load_inline_with_cubin
    from ...jit.core import MissingJITCacheError

    if os.environ.get("FLASHINFER_DISABLE_JIT"):
        raise MissingJITCacheError(
            "The PTX KDA backend needs JIT enabled to load its embedded-cubin shims"
        )
    table = _program_table()
    program = table["programs"][name]
    module = load_inline_with_cubin(
        f"flashinfer_ptx_{program['module_ident']}",
        cpp_sources=_shim_source(program),
        embed_cubin={program["module_ident"]: _kernel_image(name)},
        extra_include_paths=[_cuda_include()],
        extra_ldflags=["-lcuda"],
    )
    keys = [key for kind, key in table["arg_plan"] if kind != "grid"]
    tma_keys = [key for kind, key in table["arg_plan"] if kind == "tma_buffer"]
    return module[table["entry"]], keys, tma_keys


class StaticPTXModule:
    """Kernel-module surface used by the retained host scheduler.

    Each module owns a device table with one TMA descriptor per ``tma_buffer``
    argument. ``bind`` encodes and uploads it for a set of bindings (outside
    CUDA Graph capture); ``launch`` re-uploads only when a TMA tensor changed,
    so a prepared launch does no host-to-device work.
    """

    def __init__(self, name: str):
        self.name = name
        self.cluster_x = _program_table()["programs"][name]["cluster_x"]
        self._tma_key = None
        self._tma_table = None

    def bind(self, bindings):
        """Upload the TMA descriptor table for these bindings if it changed."""

        import tvm_ffi

        entry, keys, tma_keys = _load(self.name)
        tensors = [bindings[key] for key in tma_keys]
        key = tuple(
            (t.data_ptr(), tuple(t.shape), t.stride(), t.dtype) for t in tensors
        )
        if key == self._tma_key:
            return
        table = torch.empty(
            len(tma_keys) * 128, dtype=torch.uint8, device=tensors[0].device
        )
        upload = {**bindings, "tma_table": table, "tma_upload": 1}
        with tvm_ffi.use_torch_stream():
            # An upload call launches nothing; the grid only has to pass the
            # shim's checks (cluster kernels need a grid multiple of the cluster).
            entry(*[upload[k] for k in keys], self.cluster_x, 1, 1)
        self._tma_key, self._tma_table = key, table

    def launch(self, *, grid, **bindings):
        import tvm_ffi

        entry, keys, _ = _load(self.name)
        self.bind(bindings)
        bindings["tma_table"] = self._tma_table
        bindings["tma_upload"] = 0
        remainder = grid[0] % self.cluster_x
        if remainder:
            # Pad the grid to whole clusters with empty CTA rows.
            padding = self.cluster_x - remainder
            bindings["cta_table"] = torch.cat(
                (
                    bindings["cta_table"],
                    torch.zeros(
                        3 * padding,
                        dtype=torch.int32,
                        device=bindings["cta_table"].device,
                    ),
                )
            )
            grid = (grid[0] + padding, grid[1], grid[2])
        missing = set(keys) - set(bindings)
        if missing:
            raise ValueError(f"missing PTX launch bindings: {sorted(missing)}")
        args = [bindings[key] for key in keys]
        with tvm_ffi.use_torch_stream():
            entry(*args, *grid)


def compiled_stream_m64_fixed_final(*, split_major=False):
    return StaticPTXModule("fixed_h64") if split_major else None


def compiled_stream_m128_fixed_h96_final():
    return StaticPTXModule("fixed_h96")


def compiled_stream_m128_cluster2(
    *, full_chunks=False, store_final_state=True, handoff=False
):
    if not full_chunks and store_final_state and handoff:
        return StaticPTXModule("varlen_mixed_h64")
    return None


def compiled_stream_m128(*, full_chunks=False, store_final_state=True, handoff=False):
    if full_chunks and store_final_state:
        return StaticPTXModule("varlen_uniform_h64")
    if not full_chunks and store_final_state:
        return StaticPTXModule("varlen_mixed_h64")
    return None


__all__ = [
    "StaticPTXModule",
    "compiled_stream_m64_fixed_final",
    "compiled_stream_m128",
    "compiled_stream_m128_cluster2",
    "compiled_stream_m128_fixed_h96_final",
]
