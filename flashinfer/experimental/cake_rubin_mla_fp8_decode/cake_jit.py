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

Registry and loader glue of the Cake FP8 MLA paged decode on Rubin (SM107):
E4M3 query and paged latent cache, FP16 softmax, E4M3 or BF16 output.

Every record of ``MODULES`` is one mechanically exported program: a CUDA
device translation unit plus a tvm-ffi binding, compiled for ``sm_107a``.  A
record carries the host plan only: the program's ``library`` stem (its
``build.json`` entry is ``<library>_<arch>``), the architectures it is
delivered for, the ``stage`` it fills (``decode``: one launch per call; an
item split over clusters is merged inside the kernel), its ``variant`` and
the ``build`` keywords it was rendered from, which pick the record for a
call (:func:`record_for`):

- ``grouped``: any power-of-two head count up to 128 and any number of query
  tokens per request (causal among them), 128 / heads tokens folded into one
  128-row work item; ``out`` (``e4m3`` or ``bf16``), ``page`` (32 or 64 keys)
  and ``latent`` (512 or 256 latent dims, each key with 64 rope dims);
- ``page128``: 128 heads, one query token, 128-key pages, a 512-dim latent
  and E4M3 output.

Both are persistent 2-CTA clusters over a host plan of segments (runs of one
item's 128-key tiles; :mod:`.cake_backend`), so the grid rule
``plan_clusters`` gives two CTAs per cluster the plan uses, at most the
clusters the device holds at once: the launch is cooperative.  The workspace
rule ``plan_parts`` names what the plan keeps in the caller's workspace: the
merge flags of split items (left zero by the kernel) and their parts' output
and LSE.

The derived leaves of a record (``kernel_symbol``, ``launch.block``,
``launch.cluster``, ``launch.cooperative``, ``launch.dynamic_smem_bytes``,
``launch.use_pdl``, ``arg_plan``, ``logical``) are rewritten by the exporter
from the rendered binding; every other field is the host plan.  Every value
is a literal: FlashInfer's manifest checker and the exporter read this file
with ``ast.literal_eval``.  What to compile -- sources, digests, flags -- is
recorded once in ``build.json`` next to this file, which :mod:`.cake_build`
reads.

The program name ``cake_rubin_mla_fp8_decode_<20 hex>`` is the first twenty
hex digits of the SHA-256 of the source kernel and the compact JSON of its
build keywords (sorted, every default spelled); a changed keyword is a new
program.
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

# The one stage of a call: the decode (split items merge in the kernel).
STAGES = ("decode",)
# CTAs per cluster of every program.
CLUSTER = 2

# The derived leaves of every record (``kernel_symbol``, ``launch.block``,
# ``launch.cluster``, ``launch.cooperative``, ``launch.dynamic_smem_bytes``,
# ``launch.use_pdl``, ``arg_plan`` and ``logical``) are rewritten by the
# exporter from the rendered program; every other field is host plan.
MODULES: dict[str, dict[str, Any]] = {
    "cake_rubin_mla_fp8_decode_a0fa9d47ae6eb57ef5c0": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            [
                "buffer",
                "tmap_q_latent",
            ],
            [
                "buffer",
                "tmap_q_rope",
            ],
            [
                "buffer",
                "tmap_c_latent",
            ],
            [
                "buffer",
                "tmap_c_rope",
            ],
            [
                "buffer",
                "page_table",
            ],
            [
                "buffer",
                "cache_seqs",
            ],
            [
                "buffer",
                "o_out",
            ],
            [
                "buffer",
                "lse_out",
            ],
            [
                "buffer",
                "part_o",
            ],
            [
                "buffer",
                "part_lse",
            ],
            [
                "buffer",
                "part_flag",
            ],
            [
                "buffer",
                "plan_index",
            ],
            [
                "buffer",
                "plan",
            ],
            [
                "parameter",
                "batch",
            ],
            [
                "parameter",
                "seq_q",
            ],
            [
                "parameter",
                "heads_log2",
            ],
            [
                "parameter",
                "page_count",
            ],
            [
                "parameter",
                "softmax_scale_log2",
            ],
            [
                "parameter",
                "skip_corr_threshold",
            ],
            [
                "parameter",
                "output_scale",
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
            "latent": 512,
            "out": "e4m3",
            "page": 64,
        },
        "ffi_entry": "run",
        "grid_rule": {
            "cluster": 2,
            "kind": "plan_clusters",
        },
        "kernel": "cake_rubin_mla_fp8_decode_a0fa9d47ae6eb57ef5c0",
        "kernel_symbol": "kernel_cake_rubin_mla_fp8_decode_a0fa9d47ae6eb57ef5c0",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (2, 1, 1),
            "cooperative": True,
            "dynamic_smem_bytes": 330752,
            "use_pdl": False,
        },
        "library": "cake_rubin_mla_fp8_decode_a0fa9d47ae6eb57ef5c0",
        "logical": {
            "batch": "batch",
            "cache_seqs": "seq_lens",
            "heads_log2": "heads_log2",
            "lse_out": "lse",
            "o_out": "out",
            "output_scale": "output_scale",
            "page_count": "page_count",
            "page_table": "page_table",
            "part_flag": "part_flag",
            "part_lse": "part_lse",
            "part_o": "part_o",
            "plan": "plan",
            "plan_index": "plan_index",
            "seq_q": "seq_q",
            "skip_corr_threshold": "skip_corr_threshold",
            "softmax_scale_log2": "softmax_scale_log2",
            "tmap_c_latent": "c_latent",
            "tmap_c_rope": "c_rope",
            "tmap_q_latent": "q_latent",
            "tmap_q_rope": "q_rope",
        },
        "stage": "decode",
        "variant": "grouped",
        "workspace_rule": {
            "kind": "plan_parts",
        },
    },
    "cake_rubin_mla_fp8_decode_4d8cb6182facaf35ba89": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            [
                "buffer",
                "tmap_q_latent",
            ],
            [
                "buffer",
                "tmap_q_rope",
            ],
            [
                "buffer",
                "tmap_c_latent",
            ],
            [
                "buffer",
                "tmap_c_rope",
            ],
            [
                "buffer",
                "page_table",
            ],
            [
                "buffer",
                "cache_seqs",
            ],
            [
                "buffer",
                "o_out",
            ],
            [
                "buffer",
                "lse_out",
            ],
            [
                "buffer",
                "part_o",
            ],
            [
                "buffer",
                "part_lse",
            ],
            [
                "buffer",
                "part_flag",
            ],
            [
                "buffer",
                "plan_index",
            ],
            [
                "buffer",
                "plan",
            ],
            [
                "parameter",
                "batch",
            ],
            [
                "parameter",
                "seq_q",
            ],
            [
                "parameter",
                "heads_log2",
            ],
            [
                "parameter",
                "page_count",
            ],
            [
                "parameter",
                "softmax_scale_log2",
            ],
            [
                "parameter",
                "skip_corr_threshold",
            ],
            [
                "parameter",
                "output_scale",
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
            "latent": 512,
            "out": "bf16",
            "page": 64,
        },
        "ffi_entry": "run",
        "grid_rule": {
            "cluster": 2,
            "kind": "plan_clusters",
        },
        "kernel": "cake_rubin_mla_fp8_decode_4d8cb6182facaf35ba89",
        "kernel_symbol": "kernel_cake_rubin_mla_fp8_decode_4d8cb6182facaf35ba89",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (2, 1, 1),
            "cooperative": True,
            "dynamic_smem_bytes": 330752,
            "use_pdl": False,
        },
        "library": "cake_rubin_mla_fp8_decode_4d8cb6182facaf35ba89",
        "logical": {
            "batch": "batch",
            "cache_seqs": "seq_lens",
            "heads_log2": "heads_log2",
            "lse_out": "lse",
            "o_out": "out",
            "output_scale": "output_scale",
            "page_count": "page_count",
            "page_table": "page_table",
            "part_flag": "part_flag",
            "part_lse": "part_lse",
            "part_o": "part_o",
            "plan": "plan",
            "plan_index": "plan_index",
            "seq_q": "seq_q",
            "skip_corr_threshold": "skip_corr_threshold",
            "softmax_scale_log2": "softmax_scale_log2",
            "tmap_c_latent": "c_latent",
            "tmap_c_rope": "c_rope",
            "tmap_q_latent": "q_latent",
            "tmap_q_rope": "q_rope",
        },
        "stage": "decode",
        "variant": "grouped",
        "workspace_rule": {
            "kind": "plan_parts",
        },
    },
    "cake_rubin_mla_fp8_decode_9c2b50dea3453dcb4e72": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            [
                "buffer",
                "tmap_q_latent",
            ],
            [
                "buffer",
                "tmap_q_rope",
            ],
            [
                "buffer",
                "tmap_c_latent",
            ],
            [
                "buffer",
                "tmap_c_rope",
            ],
            [
                "buffer",
                "page_table",
            ],
            [
                "buffer",
                "cache_seqs",
            ],
            [
                "buffer",
                "o_out",
            ],
            [
                "buffer",
                "lse_out",
            ],
            [
                "buffer",
                "part_o",
            ],
            [
                "buffer",
                "part_lse",
            ],
            [
                "buffer",
                "part_flag",
            ],
            [
                "buffer",
                "plan_index",
            ],
            [
                "buffer",
                "plan",
            ],
            [
                "parameter",
                "batch",
            ],
            [
                "parameter",
                "seq_q",
            ],
            [
                "parameter",
                "heads_log2",
            ],
            [
                "parameter",
                "page_count",
            ],
            [
                "parameter",
                "softmax_scale_log2",
            ],
            [
                "parameter",
                "skip_corr_threshold",
            ],
            [
                "parameter",
                "output_scale",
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
            "deal": True,
            "latent": 512,
            "out": "bf16",
            "page": 64,
        },
        "ffi_entry": "run",
        "grid_rule": {
            "cluster": 2,
            "kind": "plan_clusters",
        },
        "kernel": "cake_rubin_mla_fp8_decode_9c2b50dea3453dcb4e72",
        "kernel_symbol": "kernel_cake_rubin_mla_fp8_decode_9c2b50dea3453dcb4e72",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (2, 1, 1),
            "cooperative": True,
            "dynamic_smem_bytes": 330752,
            "use_pdl": False,
        },
        "library": "cake_rubin_mla_fp8_decode_9c2b50dea3453dcb4e72",
        "logical": {
            "batch": "batch",
            "cache_seqs": "seq_lens",
            "heads_log2": "heads_log2",
            "lse_out": "lse",
            "o_out": "out",
            "output_scale": "output_scale",
            "page_count": "page_count",
            "page_table": "page_table",
            "part_flag": "part_flag",
            "part_lse": "part_lse",
            "part_o": "part_o",
            "plan": "plan",
            "plan_index": "plan_index",
            "seq_q": "seq_q",
            "skip_corr_threshold": "skip_corr_threshold",
            "softmax_scale_log2": "softmax_scale_log2",
            "tmap_c_latent": "c_latent",
            "tmap_c_rope": "c_rope",
            "tmap_q_latent": "q_latent",
            "tmap_q_rope": "q_rope",
        },
        "stage": "decode",
        "variant": "grouped",
        "workspace_rule": {
            "kind": "plan_parts",
        },
    },
    "cake_rubin_mla_fp8_decode_a1051694be413671ff26": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            [
                "buffer",
                "tmap_q_latent",
            ],
            [
                "buffer",
                "tmap_q_rope",
            ],
            [
                "buffer",
                "tmap_c_latent",
            ],
            [
                "buffer",
                "tmap_c_rope",
            ],
            [
                "buffer",
                "page_table",
            ],
            [
                "buffer",
                "cache_seqs",
            ],
            [
                "buffer",
                "o_out",
            ],
            [
                "buffer",
                "lse_out",
            ],
            [
                "buffer",
                "part_o",
            ],
            [
                "buffer",
                "part_lse",
            ],
            [
                "buffer",
                "part_flag",
            ],
            [
                "buffer",
                "plan_index",
            ],
            [
                "buffer",
                "plan",
            ],
            [
                "parameter",
                "batch",
            ],
            [
                "parameter",
                "seq_q",
            ],
            [
                "parameter",
                "heads_log2",
            ],
            [
                "parameter",
                "page_count",
            ],
            [
                "parameter",
                "softmax_scale_log2",
            ],
            [
                "parameter",
                "skip_corr_threshold",
            ],
            [
                "parameter",
                "output_scale",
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
            "latent": 512,
            "out": "e4m3",
            "page": 32,
        },
        "ffi_entry": "run",
        "grid_rule": {
            "cluster": 2,
            "kind": "plan_clusters",
        },
        "kernel": "cake_rubin_mla_fp8_decode_a1051694be413671ff26",
        "kernel_symbol": "kernel_cake_rubin_mla_fp8_decode_a1051694be413671ff26",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (2, 1, 1),
            "cooperative": True,
            "dynamic_smem_bytes": 330752,
            "use_pdl": False,
        },
        "library": "cake_rubin_mla_fp8_decode_a1051694be413671ff26",
        "logical": {
            "batch": "batch",
            "cache_seqs": "seq_lens",
            "heads_log2": "heads_log2",
            "lse_out": "lse",
            "o_out": "out",
            "output_scale": "output_scale",
            "page_count": "page_count",
            "page_table": "page_table",
            "part_flag": "part_flag",
            "part_lse": "part_lse",
            "part_o": "part_o",
            "plan": "plan",
            "plan_index": "plan_index",
            "seq_q": "seq_q",
            "skip_corr_threshold": "skip_corr_threshold",
            "softmax_scale_log2": "softmax_scale_log2",
            "tmap_c_latent": "c_latent",
            "tmap_c_rope": "c_rope",
            "tmap_q_latent": "q_latent",
            "tmap_q_rope": "q_rope",
        },
        "stage": "decode",
        "variant": "grouped",
        "workspace_rule": {
            "kind": "plan_parts",
        },
    },
    "cake_rubin_mla_fp8_decode_a2be451c1a2932c62d60": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            [
                "buffer",
                "tmap_q_latent",
            ],
            [
                "buffer",
                "tmap_q_rope",
            ],
            [
                "buffer",
                "tmap_c_latent",
            ],
            [
                "buffer",
                "tmap_c_rope",
            ],
            [
                "buffer",
                "page_table",
            ],
            [
                "buffer",
                "cache_seqs",
            ],
            [
                "buffer",
                "o_out",
            ],
            [
                "buffer",
                "lse_out",
            ],
            [
                "buffer",
                "part_o",
            ],
            [
                "buffer",
                "part_lse",
            ],
            [
                "buffer",
                "part_flag",
            ],
            [
                "buffer",
                "plan_index",
            ],
            [
                "buffer",
                "plan",
            ],
            [
                "parameter",
                "batch",
            ],
            [
                "parameter",
                "seq_q",
            ],
            [
                "parameter",
                "heads_log2",
            ],
            [
                "parameter",
                "page_count",
            ],
            [
                "parameter",
                "softmax_scale_log2",
            ],
            [
                "parameter",
                "skip_corr_threshold",
            ],
            [
                "parameter",
                "output_scale",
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
            "latent": 512,
            "out": "bf16",
            "page": 32,
        },
        "ffi_entry": "run",
        "grid_rule": {
            "cluster": 2,
            "kind": "plan_clusters",
        },
        "kernel": "cake_rubin_mla_fp8_decode_a2be451c1a2932c62d60",
        "kernel_symbol": "kernel_cake_rubin_mla_fp8_decode_a2be451c1a2932c62d60",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (2, 1, 1),
            "cooperative": True,
            "dynamic_smem_bytes": 330752,
            "use_pdl": False,
        },
        "library": "cake_rubin_mla_fp8_decode_a2be451c1a2932c62d60",
        "logical": {
            "batch": "batch",
            "cache_seqs": "seq_lens",
            "heads_log2": "heads_log2",
            "lse_out": "lse",
            "o_out": "out",
            "output_scale": "output_scale",
            "page_count": "page_count",
            "page_table": "page_table",
            "part_flag": "part_flag",
            "part_lse": "part_lse",
            "part_o": "part_o",
            "plan": "plan",
            "plan_index": "plan_index",
            "seq_q": "seq_q",
            "skip_corr_threshold": "skip_corr_threshold",
            "softmax_scale_log2": "softmax_scale_log2",
            "tmap_c_latent": "c_latent",
            "tmap_c_rope": "c_rope",
            "tmap_q_latent": "q_latent",
            "tmap_q_rope": "q_rope",
        },
        "stage": "decode",
        "variant": "grouped",
        "workspace_rule": {
            "kind": "plan_parts",
        },
    },
    "cake_rubin_mla_fp8_decode_ca75c9bbb5a42f96a52d": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            [
                "buffer",
                "tmap_q_latent",
            ],
            [
                "buffer",
                "tmap_q_rope",
            ],
            [
                "buffer",
                "tmap_c_latent",
            ],
            [
                "buffer",
                "tmap_c_rope",
            ],
            [
                "buffer",
                "page_table",
            ],
            [
                "buffer",
                "cache_seqs",
            ],
            [
                "buffer",
                "o_out",
            ],
            [
                "buffer",
                "lse_out",
            ],
            [
                "buffer",
                "part_o",
            ],
            [
                "buffer",
                "part_lse",
            ],
            [
                "buffer",
                "part_flag",
            ],
            [
                "buffer",
                "plan_index",
            ],
            [
                "buffer",
                "plan",
            ],
            [
                "parameter",
                "batch",
            ],
            [
                "parameter",
                "seq_q",
            ],
            [
                "parameter",
                "heads_log2",
            ],
            [
                "parameter",
                "page_count",
            ],
            [
                "parameter",
                "softmax_scale_log2",
            ],
            [
                "parameter",
                "skip_corr_threshold",
            ],
            [
                "parameter",
                "output_scale",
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
            "deal": True,
            "latent": 512,
            "out": "bf16",
            "page": 32,
        },
        "ffi_entry": "run",
        "grid_rule": {
            "cluster": 2,
            "kind": "plan_clusters",
        },
        "kernel": "cake_rubin_mla_fp8_decode_ca75c9bbb5a42f96a52d",
        "kernel_symbol": "kernel_cake_rubin_mla_fp8_decode_ca75c9bbb5a42f96a52d",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (2, 1, 1),
            "cooperative": True,
            "dynamic_smem_bytes": 330752,
            "use_pdl": False,
        },
        "library": "cake_rubin_mla_fp8_decode_ca75c9bbb5a42f96a52d",
        "logical": {
            "batch": "batch",
            "cache_seqs": "seq_lens",
            "heads_log2": "heads_log2",
            "lse_out": "lse",
            "o_out": "out",
            "output_scale": "output_scale",
            "page_count": "page_count",
            "page_table": "page_table",
            "part_flag": "part_flag",
            "part_lse": "part_lse",
            "part_o": "part_o",
            "plan": "plan",
            "plan_index": "plan_index",
            "seq_q": "seq_q",
            "skip_corr_threshold": "skip_corr_threshold",
            "softmax_scale_log2": "softmax_scale_log2",
            "tmap_c_latent": "c_latent",
            "tmap_c_rope": "c_rope",
            "tmap_q_latent": "q_latent",
            "tmap_q_rope": "q_rope",
        },
        "stage": "decode",
        "variant": "grouped",
        "workspace_rule": {
            "kind": "plan_parts",
        },
    },
    "cake_rubin_mla_fp8_decode_dfd6147589d0a518eb37": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            [
                "buffer",
                "tmap_q_latent",
            ],
            [
                "buffer",
                "tmap_q_rope",
            ],
            [
                "buffer",
                "tmap_c_latent",
            ],
            [
                "buffer",
                "tmap_c_rope",
            ],
            [
                "buffer",
                "page_table",
            ],
            [
                "buffer",
                "cache_seqs",
            ],
            [
                "buffer",
                "o_out",
            ],
            [
                "buffer",
                "lse_out",
            ],
            [
                "buffer",
                "part_o",
            ],
            [
                "buffer",
                "part_lse",
            ],
            [
                "buffer",
                "part_flag",
            ],
            [
                "buffer",
                "plan_index",
            ],
            [
                "buffer",
                "plan",
            ],
            [
                "parameter",
                "batch",
            ],
            [
                "parameter",
                "seq_q",
            ],
            [
                "parameter",
                "heads_log2",
            ],
            [
                "parameter",
                "page_count",
            ],
            [
                "parameter",
                "softmax_scale_log2",
            ],
            [
                "parameter",
                "skip_corr_threshold",
            ],
            [
                "parameter",
                "output_scale",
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
            "latent": 256,
            "out": "bf16",
            "page": 64,
        },
        "ffi_entry": "run",
        "grid_rule": {
            "cluster": 2,
            "kind": "plan_clusters",
        },
        "kernel": "cake_rubin_mla_fp8_decode_dfd6147589d0a518eb37",
        "kernel_symbol": "kernel_cake_rubin_mla_fp8_decode_dfd6147589d0a518eb37",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (2, 1, 1),
            "cooperative": True,
            "dynamic_smem_bytes": 326656,
            "use_pdl": False,
        },
        "library": "cake_rubin_mla_fp8_decode_dfd6147589d0a518eb37",
        "logical": {
            "batch": "batch",
            "cache_seqs": "seq_lens",
            "heads_log2": "heads_log2",
            "lse_out": "lse",
            "o_out": "out",
            "output_scale": "output_scale",
            "page_count": "page_count",
            "page_table": "page_table",
            "part_flag": "part_flag",
            "part_lse": "part_lse",
            "part_o": "part_o",
            "plan": "plan",
            "plan_index": "plan_index",
            "seq_q": "seq_q",
            "skip_corr_threshold": "skip_corr_threshold",
            "softmax_scale_log2": "softmax_scale_log2",
            "tmap_c_latent": "c_latent",
            "tmap_c_rope": "c_rope",
            "tmap_q_latent": "q_latent",
            "tmap_q_rope": "q_rope",
        },
        "stage": "decode",
        "variant": "grouped",
        "workspace_rule": {
            "kind": "plan_parts",
        },
    },
    "cake_rubin_mla_fp8_decode_bf31a61cdb2e6ad06485": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            [
                "buffer",
                "tmap_q_latent",
            ],
            [
                "buffer",
                "tmap_q_rope",
            ],
            [
                "buffer",
                "tmap_c_latent",
            ],
            [
                "buffer",
                "tmap_c_rope",
            ],
            [
                "buffer",
                "tmap_c_latent_t",
            ],
            [
                "buffer",
                "page_table",
            ],
            [
                "buffer",
                "cache_seqs",
            ],
            [
                "buffer",
                "o_out",
            ],
            [
                "buffer",
                "lse_out",
            ],
            [
                "buffer",
                "p_dump",
            ],
            [
                "buffer",
                "stats_dump",
            ],
            [
                "buffer",
                "part_o",
            ],
            [
                "buffer",
                "part_lse",
            ],
            [
                "buffer",
                "part_flag",
            ],
            [
                "buffer",
                "plan_index",
            ],
            [
                "buffer",
                "plan",
            ],
            [
                "parameter",
                "batch",
            ],
            [
                "parameter",
                "seq_q",
            ],
            [
                "parameter",
                "page_count",
            ],
            [
                "parameter",
                "softmax_scale_log2",
            ],
            [
                "parameter",
                "skip_corr_threshold",
            ],
            [
                "parameter",
                "output_scale",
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
            "dumps": False,
        },
        "ffi_entry": "run",
        "grid_rule": {
            "cluster": 2,
            "kind": "plan_clusters",
        },
        "kernel": "cake_rubin_mla_fp8_decode_bf31a61cdb2e6ad06485",
        "kernel_symbol": "kernel_cake_rubin_mla_fp8_decode_bf31a61cdb2e6ad06485",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (2, 1, 1),
            "cooperative": True,
            "dynamic_smem_bytes": 330752,
            "use_pdl": False,
        },
        "library": "cake_rubin_mla_fp8_decode_bf31a61cdb2e6ad06485",
        "logical": {
            "batch": "batch",
            "cache_seqs": "seq_lens",
            "lse_out": "lse",
            "o_out": "out",
            "output_scale": "output_scale",
            "p_dump": "p_dump",
            "page_count": "page_count",
            "page_table": "page_table",
            "part_flag": "part_flag",
            "part_lse": "part_lse",
            "part_o": "part_o",
            "plan": "plan",
            "plan_index": "plan_index",
            "seq_q": "seq_q",
            "skip_corr_threshold": "skip_corr_threshold",
            "softmax_scale_log2": "softmax_scale_log2",
            "stats_dump": "stats_dump",
            "tmap_c_latent": "c_latent",
            "tmap_c_latent_t": "c_latent",
            "tmap_c_rope": "c_rope",
            "tmap_q_latent": "q_latent",
            "tmap_q_rope": "q_rope",
        },
        "stage": "decode",
        "variant": "page128",
        "workspace_rule": {
            "kind": "plan_parts",
        },
    },
}


def arch_for_capability(capability: tuple[int, int]) -> str | None:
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
            f"Cake Rubin FP8 MLA decode target; the exported architectures are {ARCHES}"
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
            f"Cake Rubin FP8 MLA decode delivers {len(names)} {variant} programs "
            f"for {arch} with {build}"
        )
    return names[0] if names else None


def library_name(name: str, arch: str) -> str:
    """``build.json`` library of record ``name`` built for ``arch``: ``<library>_<arch>``."""
    record = MODULES[name]
    if arch not in record["arches"]:
        raise RuntimeError(
            f"Cake Rubin FP8 MLA decode record {name} is not delivered for {arch}; "
            f"its architectures: {record['arches']}"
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


def launch_grid(record: dict[str, Any], *, clusters: int) -> tuple[int, int, int]:
    """Launch grid of one record: under ``plan_clusters`` ``cluster`` CTAs for
    each of the ``clusters`` clusters the host plan uses."""
    rule = record["grid_rule"]
    clusters = int(clusters)
    if clusters <= 0:
        raise ValueError(
            f"the grid rule needs a positive cluster count, got {clusters}"
        )
    if rule["kind"] == "plan_clusters":
        return (int(rule["cluster"]) * clusters, 1, 1)
    raise ValueError(f"unknown Cake Rubin FP8 MLA decode grid rule: {rule['kind']!r}")


def launch_args(
    record: dict[str, Any], values: dict[str, Any], grid: tuple[int, int, int]
) -> tuple[Any, ...]:
    """The positional arguments of the record's ``run`` entry: ``values`` by the
    logical name of each kernel parameter of ``arg_plan`` and the grid axes."""
    logical = record["logical"]
    args: list[Any] = []
    for kind, key in record["arg_plan"]:
        if kind == "grid":
            args.append(int(grid["xyz".index(key[-1])]))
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
    values: dict[str, Any],
    *,
    grid: tuple[int, int, int],
    device_index: int,
) -> None:
    """Launch record ``name`` with logical argument ``values`` on ``grid`` (the
    record's :func:`launch_grid`) on the current torch stream of device
    ``device_index`` (not the current device's)."""
    import torch

    record = MODULES[name]
    module = load(name, device_arch(device_index))
    stream = torch.cuda.current_stream(device_index).cuda_stream
    with tvm_ffi.use_raw_stream(tvm_ffi.device(f"cuda:{device_index}"), stream):
        getattr(module, record["ffi_entry"])(*launch_args(record, values, grid))


__all__ = [
    "ARCHES",
    "ARCH_BY_CAPABILITY",
    "CLUSTER",
    "MODULES",
    "STAGES",
    "arch_for_capability",
    "device_arch",
    "launch_args",
    "launch_grid",
    "library_name",
    "load",
    "record_for",
    "run_module",
    "sm_count",
    "specs_for_arch",
]
