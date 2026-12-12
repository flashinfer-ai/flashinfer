# Copyright 2026 Co-developed by KDA (Kernel Design Agents)
# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Load checked PTX modules and launch their exported CUDA ABI."""

import hashlib
import inspect
import json
from functools import cache
from pathlib import Path
from zipfile import ZipFile

from torch.utils.cpp_extension import CUDA_HOME

ROOT = Path(__file__).absolute().parent


def binding_key(frame, ordinal):
    names = inspect.getargvalues(frame).args
    signature = json.dumps(
        [
            frame.f_globals["__name__"].split(".")[-1],
            frame.f_code.co_name,
            {name: frame.f_locals[name] for name in names},
        ],
        sort_keys=True,
    )
    return f"{signature}:{ordinal}"


@cache
def records():
    manifest = json.loads((ROOT / "manifest.json").read_text())
    if not manifest["complete"]:
        raise ValueError("Incomplete PTX manifest")
    return manifest["bindings"]


def load_ptx(record):
    """Read one deduplicated program and verify its original export digest."""
    with ZipFile(ROOT / "ptx/kernels.zip") as archive:
        payload = archive.read(record["ptx"])
    if hashlib.sha256(payload).hexdigest() != record["ptx_sha256"]:
        raise ValueError(f"Artifact digest mismatch: {record['ptx']}")
    return payload


@cache
def require_geometry(module, hq, hv):
    """Reject head pairs absent from the selected module's exported kernels."""
    for key in records():
        owner, factory, arguments = json.loads(key.rsplit(":", 1)[0])
        if owner == module and factory == "modules":
            if arguments["hq"] == hq and arguments["hv"] == hv:
                return
    raise NotImplementedError(f"No exported {module} kernel for Hq={hq}, Hv={hv}")


@cache
def require_specialization(module, factory, **arguments):
    signature = json.dumps([module, factory, arguments], sort_keys=True) + ":"
    if not any(key.startswith(signature) for key in records()):
        raise NotImplementedError(
            f"No exported {module}.{factory} kernel for this configuration"
        )


class KernelRef:
    def retrace_with_globals(self, _globals):
        return self


class Module:
    def __init__(self, record):
        from flashinfer.jit.inline_cubin import load_inline_with_cubin
        from flashinfer.jit import env as jit_env

        if CUDA_HOME is None:
            raise RuntimeError(
                "qla_ptx requires CUDA toolkit headers; install the CUDA toolkit and set CUDA_HOME"
            )
        payload = load_ptx(record)
        launcher = ROOT / record["shim"]
        variant = record["launcher_variant"]
        if type(variant) is not int or not 0 <= variant < 30:
            raise ValueError("Invalid QLA PTX launcher variant")
        if hashlib.sha256(launcher.read_bytes()).hexdigest() != record["shim_sha256"]:
            raise ValueError(f"Artifact digest mismatch: {launcher.name}")
        module = load_inline_with_cubin(
            f"qla_ptx_{Path(record['ptx']).stem}_v{variant}",
            cpp_sources=launcher.read_text().replace(
                "qla_embedded", record["module_ident"]
            ),
            embed_cubin={record["module_ident"]: payload + b"\0"},
            extra_include_paths=[str(Path(CUDA_HOME) / "include")],
            extra_cflags=[f"-DQLA_PTX_VARIANT={variant}"],
            extra_ldflags=["-lcuda"],
            build_directory=str(
                jit_env.FLASHINFER_JIT_DIR
                / "qla_ptx"
                / (record["ptx_sha256"] + record["shim_sha256"] + f"_v{variant}")
            ),
        )
        self.run = module[record["entry"]]
        self.module = module
        self.keys = [name for kind, name in record["arg_plan"] if kind != "grid"]

    def launch(self, *, grid, **bindings):
        if set(bindings) != set(self.keys):
            raise ValueError("Bindings do not match the exported kernel ABI")
        self.run(*(bindings[name] for name in self.keys), *grid)


def load_module(_schedule, *, _ordinal, **_options):
    key = binding_key(inspect.currentframe().f_back, _ordinal)
    try:
        record = records()[key]
    except KeyError:
        module, factory, _arguments = json.loads(key.rsplit(":", 1)[0])
        raise NotImplementedError(
            f"No exported {module}.{factory} kernel for this configuration"
        ) from None
    options = {name: value for name, value in _options.items() if name.isupper()}
    if (
        options != record["specializations"]
        or _options.get("use_pdl", False) != record["use_pdl"]
    ):
        raise ValueError("Exported specialization or launch policy mismatch")
    return Module(record)
