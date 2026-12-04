"""
Copyright (c) 2026 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

Registry and loader glue of the Cake DeepSeek-V3.2 static sparse MLA decode on
Rubin (SM107): 128 heads, E4M3 or BF16 query and paged latent cache, BF16
output.

Every record of ``MODULES`` is one mechanically exported program: a CUDA
device translation unit plus a tvm-ffi binding (and, for a decode program, an
occupancy query unit), compiled for ``sm_107a``.  A record carries the host
plan only: the program's ``library`` stem (its ``build.json`` entry is
``<library>_<arch>``), the architectures it is delivered for, the ``stage``
it fills, its ``variant`` and the ``build`` keywords it was rendered from,
which pick the record for a call (:func:`record_for`):

- ``split`` (stage ``decode``): one 2-CTA cluster per work item.  With
  ``dsm_splits`` 1 an item is a whole token or one split of a token whose
  partials the merge reduces; with ``dsm_splits`` S > 1 a cluster of S pairs
  takes the S splits of one token and merges them in the cluster.
- ``persistent`` (stage ``decode``): one 2-CTA cluster per work item, turned
  into a persistent loop by cluster launch control.
- ``merge`` (stage ``merge``): one 64-thread CTA per (split token, head),
  reducing the split partials into the output.

The grid rule ``items`` gives ``cta`` CTAs per work item; ``tokens_heads``
one CTA per (split token, head).  The workspace rule ``split_parts`` names
what a split plan keeps in the caller's workspace: the split tokens' BF16
partial outputs and their base-2 LSEs.  Every record takes the per-call
``enable_pdl`` switch (``launch.use_pdl == "runtime"``).

The derived leaves of a record (``kernel_symbol``, ``launch.block``,
``launch.cluster``, ``launch.cooperative``, ``launch.dynamic_smem_bytes``,
``launch.use_pdl``, ``arg_plan``, ``logical``) are rewritten by the exporter
from the rendered binding; every other field is the host plan.  Every value
is a literal: FlashInfer's manifest checker and the exporter read this file
with ``ast.literal_eval``.  What to compile -- sources, digests, flags -- is
recorded once in ``build.json`` next to this file, which :mod:`.cake_build`
reads.

The program name ``cake_rubin_dsv32_sparse_mla_decode_<20 hex>`` is the first
twenty hex digits of the SHA-256 of the source kernel and the compact JSON of
its build keywords (sorted, every default spelled); a changed keyword is a
new program.
"""

from __future__ import annotations

import functools
from typing import Any

import tvm_ffi

from . import cake_build

# The verified build: Rubin R200 / VR NVL72 (``sm_107a``), compiled with its
# exact ``-gencode`` flag set (``build.json`` ``arch_flags``).
ARCHES = ("sm_107a",)
ARCH_BY_CAPABILITY: dict[tuple[int, int], str] = {
    (10, 7): "sm_107a",
}

# The stages of a call: the decode, then the merge of a split plan.
STAGES = ("decode", "merge")

# The derived leaves of every record (``kernel_symbol``, ``launch.block``,
# ``launch.cluster``, ``launch.cooperative``, ``launch.dynamic_smem_bytes``,
# ``launch.use_pdl``, ``arg_plan`` and ``logical``) are rewritten by the
# exporter from the rendered program; every other field is host plan.
MODULES: dict[str, dict[str, Any]] = {
    "cake_rubin_dsv32_sparse_mla_decode_cd8f3c094ebe5b25c1b7": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            [
                "buffer",
                "tmap_q",
            ],
            [
                "buffer",
                "tmap_kv",
            ],
            [
                "buffer",
                "O",
            ],
            [
                "buffer",
                "partial_O",
            ],
            [
                "buffer",
                "partial_lse",
            ],
            [
                "buffer",
                "indices",
            ],
            [
                "buffer",
                "seq_lens_kv",
            ],
            [
                "parameter",
                "scale_log2",
            ],
            [
                "parameter",
                "topk",
            ],
            [
                "parameter",
                "index_stride",
            ],
            [
                "parameter",
                "seq_q",
            ],
            [
                "parameter",
                "num_splits",
            ],
            [
                "parameter",
                "num_whole",
            ],
            [
                "launch",
                "enable_pdl",
            ],
            [
                "grid",
                "grid_x",
            ],
            [
                "grid",
                "grid_y",
            ],
            [
                "grid",
                "grid_z",
            ],
        ],
        "build": {
            "dsm_splits": 1,
            "dtype": "e4m3",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "cta": 2,
            "kind": "items",
        },
        "kernel": "cake_rubin_dsv32_sparse_mla_decode_cd8f3c094ebe5b25c1b7",
        "kernel_symbol": "kernel_cake_rubin_dsv32_sparse_mla_decode_cd8f3c094ebe5b25c1b7",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (2, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 212992,
            "use_pdl": "runtime",
        },
        "library": "cake_rubin_dsv32_sparse_mla_decode_cd8f3c094ebe5b25c1b7",
        "logical": {
            "O": "O",
            "index_stride": "index_stride",
            "indices": "indices",
            "num_splits": "num_splits",
            "num_whole": "num_whole",
            "partial_O": "partial_O",
            "partial_lse": "partial_lse",
            "scale_log2": "scale_log2",
            "seq_lens_kv": "seq_lens_kv",
            "seq_q": "seq_q",
            "tmap_kv": "tmap_kv",
            "tmap_q": "tmap_q",
            "topk": "topk",
        },
        "occupancy_entry": "max_active_clusters",
        "stage": "decode",
        "variant": "split",
        "workspace_rule": {
            "kind": "split_parts",
        },
    },
    "cake_rubin_dsv32_sparse_mla_decode_8d4177bac6e7a73d84b5": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            [
                "buffer",
                "tmap_q",
            ],
            [
                "buffer",
                "tmap_kv",
            ],
            [
                "buffer",
                "O",
            ],
            [
                "buffer",
                "partial_O",
            ],
            [
                "buffer",
                "partial_lse",
            ],
            [
                "buffer",
                "indices",
            ],
            [
                "buffer",
                "seq_lens_kv",
            ],
            [
                "parameter",
                "scale_log2",
            ],
            [
                "parameter",
                "topk",
            ],
            [
                "parameter",
                "index_stride",
            ],
            [
                "parameter",
                "seq_q",
            ],
            [
                "parameter",
                "num_splits",
            ],
            [
                "parameter",
                "num_whole",
            ],
            [
                "launch",
                "enable_pdl",
            ],
            [
                "grid",
                "grid_x",
            ],
            [
                "grid",
                "grid_y",
            ],
            [
                "grid",
                "grid_z",
            ],
        ],
        "build": {
            "dsm_splits": 8,
            "dtype": "e4m3",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "cta": 2,
            "kind": "items",
        },
        "kernel": "cake_rubin_dsv32_sparse_mla_decode_8d4177bac6e7a73d84b5",
        "kernel_symbol": "kernel_cake_rubin_dsv32_sparse_mla_decode_8d4177bac6e7a73d84b5",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (16, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 212992,
            "use_pdl": "runtime",
        },
        "library": "cake_rubin_dsv32_sparse_mla_decode_8d4177bac6e7a73d84b5",
        "logical": {
            "O": "O",
            "index_stride": "index_stride",
            "indices": "indices",
            "num_splits": "num_splits",
            "num_whole": "num_whole",
            "partial_O": "partial_O",
            "partial_lse": "partial_lse",
            "scale_log2": "scale_log2",
            "seq_lens_kv": "seq_lens_kv",
            "seq_q": "seq_q",
            "tmap_kv": "tmap_kv",
            "tmap_q": "tmap_q",
            "topk": "topk",
        },
        "occupancy_entry": "max_active_clusters",
        "stage": "decode",
        "variant": "split",
        "workspace_rule": {
            "kind": "split_parts",
        },
    },
    "cake_rubin_dsv32_sparse_mla_decode_23e321cd31c61495bbef": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            [
                "buffer",
                "tmap_q",
            ],
            [
                "buffer",
                "tmap_kv",
            ],
            [
                "buffer",
                "O",
            ],
            [
                "buffer",
                "partial_O",
            ],
            [
                "buffer",
                "partial_lse",
            ],
            [
                "buffer",
                "indices",
            ],
            [
                "buffer",
                "seq_lens_kv",
            ],
            [
                "parameter",
                "scale_log2",
            ],
            [
                "parameter",
                "topk",
            ],
            [
                "parameter",
                "index_stride",
            ],
            [
                "parameter",
                "seq_q",
            ],
            [
                "parameter",
                "num_splits",
            ],
            [
                "parameter",
                "num_whole",
            ],
            [
                "launch",
                "enable_pdl",
            ],
            [
                "grid",
                "grid_x",
            ],
            [
                "grid",
                "grid_y",
            ],
            [
                "grid",
                "grid_z",
            ],
        ],
        "build": {
            "dsm_splits": 2,
            "dtype": "e4m3",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "cta": 2,
            "kind": "items",
        },
        "kernel": "cake_rubin_dsv32_sparse_mla_decode_23e321cd31c61495bbef",
        "kernel_symbol": "kernel_cake_rubin_dsv32_sparse_mla_decode_23e321cd31c61495bbef",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (4, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 212992,
            "use_pdl": "runtime",
        },
        "library": "cake_rubin_dsv32_sparse_mla_decode_23e321cd31c61495bbef",
        "logical": {
            "O": "O",
            "index_stride": "index_stride",
            "indices": "indices",
            "num_splits": "num_splits",
            "num_whole": "num_whole",
            "partial_O": "partial_O",
            "partial_lse": "partial_lse",
            "scale_log2": "scale_log2",
            "seq_lens_kv": "seq_lens_kv",
            "seq_q": "seq_q",
            "tmap_kv": "tmap_kv",
            "tmap_q": "tmap_q",
            "topk": "topk",
        },
        "occupancy_entry": "max_active_clusters",
        "stage": "decode",
        "variant": "split",
        "workspace_rule": {
            "kind": "split_parts",
        },
    },
    "cake_rubin_dsv32_sparse_mla_decode_36b6532b68db0d2020e9": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            [
                "buffer",
                "tmap_q",
            ],
            [
                "buffer",
                "tmap_kv",
            ],
            [
                "buffer",
                "O",
            ],
            [
                "buffer",
                "partial_O",
            ],
            [
                "buffer",
                "partial_lse",
            ],
            [
                "buffer",
                "indices",
            ],
            [
                "buffer",
                "seq_lens_kv",
            ],
            [
                "parameter",
                "scale_log2",
            ],
            [
                "parameter",
                "topk",
            ],
            [
                "parameter",
                "index_stride",
            ],
            [
                "parameter",
                "seq_q",
            ],
            [
                "parameter",
                "num_splits",
            ],
            [
                "parameter",
                "num_whole",
            ],
            [
                "launch",
                "enable_pdl",
            ],
            [
                "grid",
                "grid_x",
            ],
            [
                "grid",
                "grid_y",
            ],
            [
                "grid",
                "grid_z",
            ],
        ],
        "build": {
            "dsm_splits": 8,
            "dtype": "bf16",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "cta": 2,
            "kind": "items",
        },
        "kernel": "cake_rubin_dsv32_sparse_mla_decode_36b6532b68db0d2020e9",
        "kernel_symbol": "kernel_cake_rubin_dsv32_sparse_mla_decode_36b6532b68db0d2020e9",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (16, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 327680,
            "use_pdl": "runtime",
        },
        "library": "cake_rubin_dsv32_sparse_mla_decode_36b6532b68db0d2020e9",
        "logical": {
            "O": "O",
            "index_stride": "index_stride",
            "indices": "indices",
            "num_splits": "num_splits",
            "num_whole": "num_whole",
            "partial_O": "partial_O",
            "partial_lse": "partial_lse",
            "scale_log2": "scale_log2",
            "seq_lens_kv": "seq_lens_kv",
            "seq_q": "seq_q",
            "tmap_kv": "tmap_kv",
            "tmap_q": "tmap_q",
            "topk": "topk",
        },
        "occupancy_entry": "max_active_clusters",
        "stage": "decode",
        "variant": "split",
        "workspace_rule": {
            "kind": "split_parts",
        },
    },
    "cake_rubin_dsv32_sparse_mla_decode_2a67b80339006154fdbc": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            [
                "buffer",
                "tmap_q",
            ],
            [
                "buffer",
                "tmap_kv",
            ],
            [
                "buffer",
                "tmap_o",
            ],
            [
                "buffer",
                "tmap_po",
            ],
            [
                "buffer",
                "O",
            ],
            [
                "buffer",
                "partial_O",
            ],
            [
                "buffer",
                "partial_lse",
            ],
            [
                "buffer",
                "indices",
            ],
            [
                "buffer",
                "seq_lens_kv",
            ],
            [
                "parameter",
                "scale_log2",
            ],
            [
                "parameter",
                "topk",
            ],
            [
                "parameter",
                "index_stride",
            ],
            [
                "parameter",
                "seq_q",
            ],
            [
                "parameter",
                "num_splits",
            ],
            [
                "parameter",
                "num_whole",
            ],
            [
                "launch",
                "enable_pdl",
            ],
            [
                "grid",
                "grid_x",
            ],
            [
                "grid",
                "grid_y",
            ],
            [
                "grid",
                "grid_z",
            ],
        ],
        "build": {
            "dtype": "e4m3",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "cta": 2,
            "kind": "items",
        },
        "kernel": "cake_rubin_dsv32_sparse_mla_decode_2a67b80339006154fdbc",
        "kernel_symbol": "kernel_cake_rubin_dsv32_sparse_mla_decode_2a67b80339006154fdbc",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (2, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 230400,
            "use_pdl": "runtime",
        },
        "library": "cake_rubin_dsv32_sparse_mla_decode_2a67b80339006154fdbc",
        "logical": {
            "O": "O",
            "index_stride": "index_stride",
            "indices": "indices",
            "num_splits": "num_splits",
            "num_whole": "num_whole",
            "partial_O": "partial_O",
            "partial_lse": "partial_lse",
            "scale_log2": "scale_log2",
            "seq_lens_kv": "seq_lens_kv",
            "seq_q": "seq_q",
            "tmap_kv": "tmap_kv",
            "tmap_o": "tmap_o",
            "tmap_po": "tmap_po",
            "tmap_q": "tmap_q",
            "topk": "topk",
        },
        "occupancy_entry": "max_active_clusters",
        "stage": "decode",
        "variant": "persistent",
        "workspace_rule": {
            "kind": "split_parts",
        },
    },
    "cake_rubin_dsv32_sparse_mla_decode_964879aa80a35ca9787d": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            [
                "buffer",
                "tmap_q",
            ],
            [
                "buffer",
                "tmap_kv",
            ],
            [
                "buffer",
                "tmap_o",
            ],
            [
                "buffer",
                "tmap_po",
            ],
            [
                "buffer",
                "O",
            ],
            [
                "buffer",
                "partial_O",
            ],
            [
                "buffer",
                "partial_lse",
            ],
            [
                "buffer",
                "indices",
            ],
            [
                "buffer",
                "seq_lens_kv",
            ],
            [
                "parameter",
                "scale_log2",
            ],
            [
                "parameter",
                "topk",
            ],
            [
                "parameter",
                "index_stride",
            ],
            [
                "parameter",
                "seq_q",
            ],
            [
                "parameter",
                "num_splits",
            ],
            [
                "parameter",
                "num_whole",
            ],
            [
                "launch",
                "enable_pdl",
            ],
            [
                "grid",
                "grid_x",
            ],
            [
                "grid",
                "grid_y",
            ],
            [
                "grid",
                "grid_z",
            ],
        ],
        "build": {
            "dtype": "bf16",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "cta": 2,
            "kind": "items",
        },
        "kernel": "cake_rubin_dsv32_sparse_mla_decode_964879aa80a35ca9787d",
        "kernel_symbol": "kernel_cake_rubin_dsv32_sparse_mla_decode_964879aa80a35ca9787d",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (2, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 327808,
            "use_pdl": "runtime",
        },
        "library": "cake_rubin_dsv32_sparse_mla_decode_964879aa80a35ca9787d",
        "logical": {
            "O": "O",
            "index_stride": "index_stride",
            "indices": "indices",
            "num_splits": "num_splits",
            "num_whole": "num_whole",
            "partial_O": "partial_O",
            "partial_lse": "partial_lse",
            "scale_log2": "scale_log2",
            "seq_lens_kv": "seq_lens_kv",
            "seq_q": "seq_q",
            "tmap_kv": "tmap_kv",
            "tmap_o": "tmap_o",
            "tmap_po": "tmap_po",
            "tmap_q": "tmap_q",
            "topk": "topk",
        },
        "occupancy_entry": "max_active_clusters",
        "stage": "decode",
        "variant": "persistent",
        "workspace_rule": {
            "kind": "split_parts",
        },
    },
    "cake_rubin_dsv32_sparse_mla_decode_287705c955a540550504": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            [
                "buffer",
                "partial_O",
            ],
            [
                "buffer",
                "partial_lse",
            ],
            [
                "buffer",
                "O",
            ],
            [
                "parameter",
                "num_heads",
            ],
            [
                "parameter",
                "num_splits",
            ],
            [
                "launch",
                "enable_pdl",
            ],
            [
                "grid",
                "grid_x",
            ],
            [
                "grid",
                "grid_y",
            ],
            [
                "grid",
                "grid_z",
            ],
        ],
        "build": {
            "num_splits": None,
            "rope_quant": False,
        },
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tokens_heads",
        },
        "kernel": "cake_rubin_dsv32_sparse_mla_decode_287705c955a540550504",
        "kernel_symbol": "kernel_cake_rubin_dsv32_sparse_mla_decode_287705c955a540550504",
        "launch": {
            "block": (64, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "use_pdl": "runtime",
        },
        "library": "cake_rubin_dsv32_sparse_mla_decode_287705c955a540550504",
        "logical": {
            "O": "O",
            "num_heads": "num_heads",
            "num_splits": "num_splits",
            "partial_O": "partial_O",
            "partial_lse": "partial_lse",
        },
        "stage": "merge",
        "variant": "merge",
        "workspace_rule": {
            "kind": "split_parts",
        },
    },
}


def arch_for_capability(capability: tuple[int, ...]) -> str | None:
    """The exported architecture of one device capability, if any."""
    values = tuple(int(value) for value in capability)
    if len(values) != 2:
        return None
    return ARCH_BY_CAPABILITY.get((values[0], values[1]))


@functools.cache
def device_arch(device_index: int) -> str:
    """Exported architecture of one CUDA device (``RuntimeError`` when the device
    is not an exported target; the capability is immutable per process)."""
    import torch

    capability = tuple(torch.cuda.get_device_capability(device_index))
    arch = arch_for_capability(capability)
    if arch is None:
        raise RuntimeError(
            f"device {device_index} (capability {capability}) is not an exported "
            "Cake Rubin DSv3.2 sparse MLA decode target; the exported architectures "
            f"are {ARCHES}"
        )
    return arch


@functools.cache
def sm_count(device_index: int) -> int:
    """Streaming multiprocessor count of one CUDA device (immutable per process)."""
    import torch

    return int(torch.cuda.get_device_properties(device_index).multi_processor_count)


def record_for(variant: str, arch: str, **build: Any) -> str | None:
    """The name of the one record of ``variant`` delivered for ``arch`` whose
    ``build`` keywords include ``build``, or ``None`` when no record is
    (``RuntimeError`` when more than one is)."""
    names = [
        name
        for name, record in MODULES.items()
        if record["variant"] == variant
        and arch in record["arches"]
        and all(record["build"].get(key) == value for key, value in build.items())
    ]
    if len(names) > 1:
        raise RuntimeError(
            f"Cake Rubin DSv3.2 sparse MLA decode delivers {len(names)} {variant} "
            f"programs for {arch} with {build}"
        )
    return names[0] if names else None


def library_name(name: str, arch: str) -> str:
    """``build.json`` library of record ``name`` built for ``arch``: ``<library>_<arch>``."""
    record = MODULES[name]
    if arch not in record["arches"]:
        raise RuntimeError(
            f"Cake Rubin DSv3.2 sparse MLA decode record {name} is not delivered for "
            f"{arch}; its architectures: {record['arches']}"
        )
    return f"{record['library']}_{arch}"


@functools.cache
def load(name: str, arch: str) -> Any:
    """The loaded tvm-ffi module of record ``name`` built for ``arch``: the
    prebuilt ``aot/`` library when a builder compiled it, else FlashInfer's JIT
    build of the same sources and flags."""
    return cake_build.load_library(library_name(name, arch))


def specs_for_arch(arch: str) -> list[Any]:
    """JIT specifications of every ``arch`` library without a prebuilt file that
    the local toolkit builds (for ahead-of-time warm-up through FlashInfer's
    ``build_jit_specs``)."""
    from flashinfer.jit.cpp_ext import get_cuda_version

    version = get_cuda_version()
    cuda = (int(version.major), int(version.minor))
    specs = []
    for library, entry in cake_build.libraries_by_name().items():
        if entry["arch"] != arch or cake_build.prebuilt_path(library).is_file():
            continue
        if cuda < tuple(int(part) for part in entry["min_cuda"].split(".")[:2]):
            continue
        specs.append(cake_build.jit_spec(library))
    return specs


@functools.cache
def max_active_clusters(name: str, device_index: int) -> int:
    """Clusters of decode record ``name`` the device holds at once: its
    occupancy entry (``cudaOccupancyMaxActiveClusters`` at the record's launch
    configuration; immutable per process and device)."""
    record = MODULES[name]
    launch = record["launch"]
    module = load(name, device_arch(device_index))
    block = [int(v) for v in launch["block"]]
    cluster = [int(v) for v in launch["cluster"]]
    return int(
        getattr(module, record["occupancy_entry"])(
            int(device_index),
            *block,
            *cluster,
            int(launch["dynamic_smem_bytes"]),
            bool(launch["cooperative"]),
        )
    )


def launch_grid(
    record: dict[str, Any], *, items: int = 0, tokens: int = 0, heads: int = 0
) -> tuple[int, int, int]:
    """Launch grid of one record: under ``items`` ``cta`` CTAs per work item,
    under ``tokens_heads`` one CTA per (split token, head)."""
    rule = record["grid_rule"]
    if rule["kind"] == "items":
        if items <= 0:
            raise ValueError(f"the items grid needs a positive item count, got {items}")
        return (int(rule["cta"]) * int(items), 1, 1)
    if rule["kind"] == "tokens_heads":
        if tokens <= 0 or heads <= 0:
            raise ValueError(
                f"the tokens_heads grid needs positive tokens and heads, got {tokens}, {heads}"
            )
        return (int(tokens), int(heads), 1)
    raise ValueError(
        f"unknown Cake Rubin DSv3.2 sparse MLA decode grid rule: {rule['kind']!r}"
    )


def launch_args(
    record: dict[str, Any],
    values: dict[str, Any],
    grid: tuple[int, int, int],
    *,
    enable_pdl: bool,
) -> tuple[Any, ...]:
    """The positional arguments of the record's ``run`` entry: ``values`` by the
    logical name of each kernel parameter of ``arg_plan``, the ``enable_pdl``
    switch and the grid axes."""
    logical = record["logical"]
    args: list[Any] = []
    for kind, key in record["arg_plan"]:
        if kind == "grid":
            args.append(int(grid["xyz".index(key[-1])]))
            continue
        if kind == "launch":
            args.append(int(bool(enable_pdl)))
            continue
        if key not in logical:
            raise ValueError(f"kernel parameter {key!r} has no logical name")
        try:
            args.append(values[logical[key]])
        except KeyError:
            raise ValueError(
                f"the launch needs logical argument {logical[key]!r}"
            ) from None
    return tuple(args)


def run_module(
    name: str,
    args: tuple[Any, ...],
    *,
    device_index: int,
) -> None:
    """Launch record ``name`` with its positional ``run`` arguments
    (:func:`launch_args`) on the current torch stream of device
    ``device_index`` (not the current device's)."""
    import torch

    record = MODULES[name]
    module = load(name, device_arch(device_index))
    stream = torch.cuda.current_stream(device_index).cuda_stream
    with tvm_ffi.use_raw_stream(tvm_ffi.device(f"cuda:{device_index}"), stream):
        getattr(module, record["ffi_entry"])(*args)


__all__ = [
    "ARCHES",
    "ARCH_BY_CAPABILITY",
    "MODULES",
    "STAGES",
    "arch_for_capability",
    "device_arch",
    "launch_args",
    "launch_grid",
    "library_name",
    "load",
    "max_active_clusters",
    "record_for",
    "run_module",
    "sm_count",
    "specs_for_arch",
]
