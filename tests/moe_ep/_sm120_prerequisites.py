"""Check existing runtime prerequisites before single-rank integration tests."""

import importlib.util
import os
from pathlib import Path
import re
import sys

_ROOT = (
    Path(__file__).resolve().parents[2]
    / "flashinfer/moe_ep/kernels/flashinfer/sm120_nvfp4_split/moe_sm120_nvfp4_split"
)


def _load(name, relative):
    # Loading these stdlib-only guard modules avoids importing/building the
    # kernel package before its environment has been qualified.
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, _ROOT / relative)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            sys.modules.pop(name, None)
            raise
    return sys.modules[name]


def prerequisite_reason(guard, discover, device):
    try:
        guard()
        discover(device, 0)
    except RuntimeError as error:
        reason = str(error)
        if reason.startswith(
            "The NCCL-only MegaMoE runtime cannot use a process that already loads NVSHMEM."
        ):
            return reason
        if re.fullmatch(
            r"CUDA device \d+ \([^)]+\) has unknown NUMA node -1; hybrid transport fails closed",
            reason,
        ):
            return reason
        raise
    return None


def runtime_prerequisite_reason(device):
    # Under MEGA_NO_DIST=1 the runtime runs neither guard.
    if bool(int(os.environ.get("MEGA_NO_DIST", "0"))):
        return None
    gin = _load("_sm120_test_gin_prerequisite", "transport/gin_runtime.py")
    topology = _load("_sm120_test_topology_prerequisite", "runtime/gpu_topology.py")
    return prerequisite_reason(
        gin.require_nccl_only_process, topology.discover_gpu_topology, device
    )
