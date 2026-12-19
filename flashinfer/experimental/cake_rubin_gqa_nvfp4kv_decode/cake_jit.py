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

Registry and loader glue of the Cake paged GQA decode on Rubin (SM107) of an
E4M3 query over an NVFP4 K / V cache (E2M1 codes, an E4M3 scale per 16
values), E4M3 or BF16 output.

Every record of ``MODULES`` is one mechanically exported program: a CUDA
device translation unit plus a tvm-ffi binding, compiled for ``sm_107a``.  A
record carries the host plan only: the program's ``library`` stem (its
``build.json`` entry is ``<library>_<arch>``), the architectures it is
delivered for, the ``stage`` it fills (``decode``: one launch per call; the
last split of a request's KV head merges its splits inside the kernel), its
``variant`` and the ``build`` keywords it was rendered from, which pick the
record for a call (:func:`record_for`):

- ``swapab``: one query token per request, head dim 128, up to ``n_q`` (8 or
  16) query heads per KV head; ``out`` (``e4m3`` or ``bf16``) and
  ``page_size`` (16, 32 or 64 tokens).

The grid rule ``persistent_items`` gives ``min(work items, SMs)`` CTAs, each
walking the work items ``blockIdx.x, + gridDim.x, ...``; a work item is one
split of one KV head of one request.  No CTA waits for another, so the grid
launches plainly.  The workspace rule ``split_parts`` names what the plan
keeps in the caller's buffers: the splits' partial outputs and their
``(max, sum)`` pairs in the workspace, one split counter per (request, KV
head) in the counter buffer, left zero by the kernel.

The derived leaves of a record (``kernel_symbol``, ``launch.block``,
``launch.cluster``, ``launch.cooperative``, ``launch.dynamic_smem_bytes``,
``launch.use_pdl``, ``arg_plan``, ``logical``) are rewritten by the exporter
from the rendered binding; every other field is the host plan.  Every value
is a literal: FlashInfer's manifest checker and the exporter read this file
with ``ast.literal_eval``.  What to compile -- sources, digests, flags -- is
recorded once in ``build.json`` next to this file, which :mod:`.cake_build`
reads.

The program name ``cake_rubin_gqa_nvfp4kv_decode_<20 hex>`` is the first
twenty hex digits of the SHA-256 of the source kernel and the compact JSON of
its build keywords (sorted, every default spelled); a changed keyword is a new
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

# The derived leaves of every record (``kernel_symbol``, ``launch.block``,
# ``launch.cluster``, ``launch.cooperative``, ``launch.dynamic_smem_bytes``,
# ``launch.use_pdl``, ``arg_plan`` and ``logical``) are rewritten by the
# exporter from the rendered program; every other field is host plan.
MODULES: dict[str, dict[str, Any]] = {
    "cake_rubin_gqa_nvfp4kv_decode_dbb97f679ceac3e0cd45": {
        "arches": ["sm_107a"],
        "arg_plan": [["buffer", "Q"], ["buffer", "Kc"], ["buffer", "Vc"], ["buffer", "Ksf"], ["buffer", "Vsf"], ["buffer", "O"], ["buffer", "O16"], ["buffer", "page_table"], ["parameter", "max_pages"], ["buffer", "seq_lens"], ["parameter", "bmm1_scale"], ["parameter", "bmm2_scale"], ["parameter", "num_heads_q"], ["parameter", "num_heads_kv"], ["parameter", "group"], ["parameter", "num_splits"], ["parameter", "blocks_per_split"], ["parameter", "num_work"], ["buffer", "part_o"], ["buffer", "part_ml"], ["buffer", "split_count"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "build": {
            "k_stages": 4,
            "n_q": 8,
            "out": "e4m3",
            "page_size": 16,
            "raw_stages": 4,
            "v_stages": 3,
        },
        "ffi_entry": "run",
        "grid_rule": {"kind": "persistent_items"},
        "kernel": "cake_rubin_gqa_nvfp4kv_decode_dbb97f679ceac3e0cd45",
        "kernel_symbol": "kernel_cake_rubin_gqa_nvfp4kv_decode_dbb97f679ceac3e0cd45",
        "launch": {
            "block": (640, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 205824,
            "use_pdl": False,
        },
        "library": "cake_rubin_gqa_nvfp4kv_decode_dbb97f679ceac3e0cd45",
        "logical": {
            "Kc": "k_codes",
            "Ksf": "k_scales",
            "O": "out_e4m3",
            "O16": "out_bf16",
            "Q": "q",
            "Vc": "v_codes",
            "Vsf": "v_scales",
            "blocks_per_split": "blocks_per_split",
            "bmm1_scale": "bmm1_scale",
            "bmm2_scale": "bmm2_scale",
            "group": "group",
            "max_pages": "max_pages",
            "num_heads_kv": "num_heads_kv",
            "num_heads_q": "num_heads_q",
            "num_splits": "num_splits",
            "num_work": "num_work",
            "page_table": "page_table",
            "part_ml": "part_ml",
            "part_o": "part_o",
            "seq_lens": "seq_lens",
            "split_count": "split_count",
        },
        "stage": "decode",
        "variant": "swapab",
        "workspace_rule": {"kind": "split_parts"},
    },
    "cake_rubin_gqa_nvfp4kv_decode_12581a7f457ecb86342c": {
        "arches": ["sm_107a"],
        "arg_plan": [["buffer", "Q"], ["buffer", "Kc"], ["buffer", "Vc"], ["buffer", "Ksf"], ["buffer", "Vsf"], ["buffer", "O"], ["buffer", "O16"], ["buffer", "page_table"], ["parameter", "max_pages"], ["buffer", "seq_lens"], ["parameter", "bmm1_scale"], ["parameter", "bmm2_scale"], ["parameter", "num_heads_q"], ["parameter", "num_heads_kv"], ["parameter", "group"], ["parameter", "num_splits"], ["parameter", "blocks_per_split"], ["parameter", "num_work"], ["buffer", "part_o"], ["buffer", "part_ml"], ["buffer", "split_count"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "build": {
            "k_stages": 4,
            "n_q": 8,
            "out": "e4m3",
            "page_size": 32,
            "raw_stages": 4,
            "v_stages": 3,
        },
        "ffi_entry": "run",
        "grid_rule": {"kind": "persistent_items"},
        "kernel": "cake_rubin_gqa_nvfp4kv_decode_12581a7f457ecb86342c",
        "kernel_symbol": "kernel_cake_rubin_gqa_nvfp4kv_decode_12581a7f457ecb86342c",
        "launch": {
            "block": (640, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 205824,
            "use_pdl": False,
        },
        "library": "cake_rubin_gqa_nvfp4kv_decode_12581a7f457ecb86342c",
        "logical": {
            "Kc": "k_codes",
            "Ksf": "k_scales",
            "O": "out_e4m3",
            "O16": "out_bf16",
            "Q": "q",
            "Vc": "v_codes",
            "Vsf": "v_scales",
            "blocks_per_split": "blocks_per_split",
            "bmm1_scale": "bmm1_scale",
            "bmm2_scale": "bmm2_scale",
            "group": "group",
            "max_pages": "max_pages",
            "num_heads_kv": "num_heads_kv",
            "num_heads_q": "num_heads_q",
            "num_splits": "num_splits",
            "num_work": "num_work",
            "page_table": "page_table",
            "part_ml": "part_ml",
            "part_o": "part_o",
            "seq_lens": "seq_lens",
            "split_count": "split_count",
        },
        "stage": "decode",
        "variant": "swapab",
        "workspace_rule": {"kind": "split_parts"},
    },
    "cake_rubin_gqa_nvfp4kv_decode_b3d319e82ba5fe8f69b6": {
        "arches": ["sm_107a"],
        "arg_plan": [["buffer", "Q"], ["buffer", "Kc"], ["buffer", "Vc"], ["buffer", "Ksf"], ["buffer", "Vsf"], ["buffer", "O"], ["buffer", "O16"], ["buffer", "page_table"], ["parameter", "max_pages"], ["buffer", "seq_lens"], ["parameter", "bmm1_scale"], ["parameter", "bmm2_scale"], ["parameter", "num_heads_q"], ["parameter", "num_heads_kv"], ["parameter", "group"], ["parameter", "num_splits"], ["parameter", "blocks_per_split"], ["parameter", "num_work"], ["buffer", "part_o"], ["buffer", "part_ml"], ["buffer", "split_count"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "build": {
            "k_stages": 4,
            "n_q": 8,
            "out": "e4m3",
            "page_size": 64,
            "raw_stages": 4,
            "v_stages": 3,
        },
        "ffi_entry": "run",
        "grid_rule": {"kind": "persistent_items"},
        "kernel": "cake_rubin_gqa_nvfp4kv_decode_b3d319e82ba5fe8f69b6",
        "kernel_symbol": "kernel_cake_rubin_gqa_nvfp4kv_decode_b3d319e82ba5fe8f69b6",
        "launch": {
            "block": (640, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 205824,
            "use_pdl": False,
        },
        "library": "cake_rubin_gqa_nvfp4kv_decode_b3d319e82ba5fe8f69b6",
        "logical": {
            "Kc": "k_codes",
            "Ksf": "k_scales",
            "O": "out_e4m3",
            "O16": "out_bf16",
            "Q": "q",
            "Vc": "v_codes",
            "Vsf": "v_scales",
            "blocks_per_split": "blocks_per_split",
            "bmm1_scale": "bmm1_scale",
            "bmm2_scale": "bmm2_scale",
            "group": "group",
            "max_pages": "max_pages",
            "num_heads_kv": "num_heads_kv",
            "num_heads_q": "num_heads_q",
            "num_splits": "num_splits",
            "num_work": "num_work",
            "page_table": "page_table",
            "part_ml": "part_ml",
            "part_o": "part_o",
            "seq_lens": "seq_lens",
            "split_count": "split_count",
        },
        "stage": "decode",
        "variant": "swapab",
        "workspace_rule": {"kind": "split_parts"},
    },
    "cake_rubin_gqa_nvfp4kv_decode_baa1fb92dc290b34b8ad": {
        "arches": ["sm_107a"],
        "arg_plan": [["buffer", "Q"], ["buffer", "Kc"], ["buffer", "Vc"], ["buffer", "Ksf"], ["buffer", "Vsf"], ["buffer", "O"], ["buffer", "O16"], ["buffer", "page_table"], ["parameter", "max_pages"], ["buffer", "seq_lens"], ["parameter", "bmm1_scale"], ["parameter", "bmm2_scale"], ["parameter", "num_heads_q"], ["parameter", "num_heads_kv"], ["parameter", "group"], ["parameter", "num_splits"], ["parameter", "blocks_per_split"], ["parameter", "num_work"], ["buffer", "part_o"], ["buffer", "part_ml"], ["buffer", "split_count"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "build": {
            "k_stages": 4,
            "n_q": 16,
            "out": "e4m3",
            "page_size": 16,
            "raw_stages": 4,
            "v_stages": 3,
        },
        "ffi_entry": "run",
        "grid_rule": {"kind": "persistent_items"},
        "kernel": "cake_rubin_gqa_nvfp4kv_decode_baa1fb92dc290b34b8ad",
        "kernel_symbol": "kernel_cake_rubin_gqa_nvfp4kv_decode_baa1fb92dc290b34b8ad",
        "launch": {
            "block": (640, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 205824,
            "use_pdl": False,
        },
        "library": "cake_rubin_gqa_nvfp4kv_decode_baa1fb92dc290b34b8ad",
        "logical": {
            "Kc": "k_codes",
            "Ksf": "k_scales",
            "O": "out_e4m3",
            "O16": "out_bf16",
            "Q": "q",
            "Vc": "v_codes",
            "Vsf": "v_scales",
            "blocks_per_split": "blocks_per_split",
            "bmm1_scale": "bmm1_scale",
            "bmm2_scale": "bmm2_scale",
            "group": "group",
            "max_pages": "max_pages",
            "num_heads_kv": "num_heads_kv",
            "num_heads_q": "num_heads_q",
            "num_splits": "num_splits",
            "num_work": "num_work",
            "page_table": "page_table",
            "part_ml": "part_ml",
            "part_o": "part_o",
            "seq_lens": "seq_lens",
            "split_count": "split_count",
        },
        "stage": "decode",
        "variant": "swapab",
        "workspace_rule": {"kind": "split_parts"},
    },
    "cake_rubin_gqa_nvfp4kv_decode_d04108c8e361555bd2de": {
        "arches": ["sm_107a"],
        "arg_plan": [["buffer", "Q"], ["buffer", "Kc"], ["buffer", "Vc"], ["buffer", "Ksf"], ["buffer", "Vsf"], ["buffer", "O"], ["buffer", "O16"], ["buffer", "page_table"], ["parameter", "max_pages"], ["buffer", "seq_lens"], ["parameter", "bmm1_scale"], ["parameter", "bmm2_scale"], ["parameter", "num_heads_q"], ["parameter", "num_heads_kv"], ["parameter", "group"], ["parameter", "num_splits"], ["parameter", "blocks_per_split"], ["parameter", "num_work"], ["buffer", "part_o"], ["buffer", "part_ml"], ["buffer", "split_count"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "build": {
            "k_stages": 4,
            "n_q": 16,
            "out": "e4m3",
            "page_size": 32,
            "raw_stages": 4,
            "v_stages": 3,
        },
        "ffi_entry": "run",
        "grid_rule": {"kind": "persistent_items"},
        "kernel": "cake_rubin_gqa_nvfp4kv_decode_d04108c8e361555bd2de",
        "kernel_symbol": "kernel_cake_rubin_gqa_nvfp4kv_decode_d04108c8e361555bd2de",
        "launch": {
            "block": (640, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 205824,
            "use_pdl": False,
        },
        "library": "cake_rubin_gqa_nvfp4kv_decode_d04108c8e361555bd2de",
        "logical": {
            "Kc": "k_codes",
            "Ksf": "k_scales",
            "O": "out_e4m3",
            "O16": "out_bf16",
            "Q": "q",
            "Vc": "v_codes",
            "Vsf": "v_scales",
            "blocks_per_split": "blocks_per_split",
            "bmm1_scale": "bmm1_scale",
            "bmm2_scale": "bmm2_scale",
            "group": "group",
            "max_pages": "max_pages",
            "num_heads_kv": "num_heads_kv",
            "num_heads_q": "num_heads_q",
            "num_splits": "num_splits",
            "num_work": "num_work",
            "page_table": "page_table",
            "part_ml": "part_ml",
            "part_o": "part_o",
            "seq_lens": "seq_lens",
            "split_count": "split_count",
        },
        "stage": "decode",
        "variant": "swapab",
        "workspace_rule": {"kind": "split_parts"},
    },
    "cake_rubin_gqa_nvfp4kv_decode_0c32c638b86f307c0723": {
        "arches": ["sm_107a"],
        "arg_plan": [["buffer", "Q"], ["buffer", "Kc"], ["buffer", "Vc"], ["buffer", "Ksf"], ["buffer", "Vsf"], ["buffer", "O"], ["buffer", "O16"], ["buffer", "page_table"], ["parameter", "max_pages"], ["buffer", "seq_lens"], ["parameter", "bmm1_scale"], ["parameter", "bmm2_scale"], ["parameter", "num_heads_q"], ["parameter", "num_heads_kv"], ["parameter", "group"], ["parameter", "num_splits"], ["parameter", "blocks_per_split"], ["parameter", "num_work"], ["buffer", "part_o"], ["buffer", "part_ml"], ["buffer", "split_count"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "build": {
            "k_stages": 4,
            "n_q": 16,
            "out": "e4m3",
            "page_size": 64,
            "raw_stages": 4,
            "v_stages": 3,
        },
        "ffi_entry": "run",
        "grid_rule": {"kind": "persistent_items"},
        "kernel": "cake_rubin_gqa_nvfp4kv_decode_0c32c638b86f307c0723",
        "kernel_symbol": "kernel_cake_rubin_gqa_nvfp4kv_decode_0c32c638b86f307c0723",
        "launch": {
            "block": (640, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 205824,
            "use_pdl": False,
        },
        "library": "cake_rubin_gqa_nvfp4kv_decode_0c32c638b86f307c0723",
        "logical": {
            "Kc": "k_codes",
            "Ksf": "k_scales",
            "O": "out_e4m3",
            "O16": "out_bf16",
            "Q": "q",
            "Vc": "v_codes",
            "Vsf": "v_scales",
            "blocks_per_split": "blocks_per_split",
            "bmm1_scale": "bmm1_scale",
            "bmm2_scale": "bmm2_scale",
            "group": "group",
            "max_pages": "max_pages",
            "num_heads_kv": "num_heads_kv",
            "num_heads_q": "num_heads_q",
            "num_splits": "num_splits",
            "num_work": "num_work",
            "page_table": "page_table",
            "part_ml": "part_ml",
            "part_o": "part_o",
            "seq_lens": "seq_lens",
            "split_count": "split_count",
        },
        "stage": "decode",
        "variant": "swapab",
        "workspace_rule": {"kind": "split_parts"},
    },
    "cake_rubin_gqa_nvfp4kv_decode_52423e58aeabcd1edb43": {
        "arches": ["sm_107a"],
        "arg_plan": [["buffer", "Q"], ["buffer", "Kc"], ["buffer", "Vc"], ["buffer", "Ksf"], ["buffer", "Vsf"], ["buffer", "O"], ["buffer", "O16"], ["buffer", "page_table"], ["parameter", "max_pages"], ["buffer", "seq_lens"], ["parameter", "bmm1_scale"], ["parameter", "bmm2_scale"], ["parameter", "num_heads_q"], ["parameter", "num_heads_kv"], ["parameter", "group"], ["parameter", "num_splits"], ["parameter", "blocks_per_split"], ["parameter", "num_work"], ["buffer", "part_o"], ["buffer", "part_ml"], ["buffer", "split_count"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "build": {
            "k_stages": 4,
            "n_q": 8,
            "out": "bf16",
            "page_size": 16,
            "raw_stages": 4,
            "v_stages": 3,
        },
        "ffi_entry": "run",
        "grid_rule": {"kind": "persistent_items"},
        "kernel": "cake_rubin_gqa_nvfp4kv_decode_52423e58aeabcd1edb43",
        "kernel_symbol": "kernel_cake_rubin_gqa_nvfp4kv_decode_52423e58aeabcd1edb43",
        "launch": {
            "block": (640, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 205824,
            "use_pdl": False,
        },
        "library": "cake_rubin_gqa_nvfp4kv_decode_52423e58aeabcd1edb43",
        "logical": {
            "Kc": "k_codes",
            "Ksf": "k_scales",
            "O": "out_e4m3",
            "O16": "out_bf16",
            "Q": "q",
            "Vc": "v_codes",
            "Vsf": "v_scales",
            "blocks_per_split": "blocks_per_split",
            "bmm1_scale": "bmm1_scale",
            "bmm2_scale": "bmm2_scale",
            "group": "group",
            "max_pages": "max_pages",
            "num_heads_kv": "num_heads_kv",
            "num_heads_q": "num_heads_q",
            "num_splits": "num_splits",
            "num_work": "num_work",
            "page_table": "page_table",
            "part_ml": "part_ml",
            "part_o": "part_o",
            "seq_lens": "seq_lens",
            "split_count": "split_count",
        },
        "stage": "decode",
        "variant": "swapab",
        "workspace_rule": {"kind": "split_parts"},
    },
    "cake_rubin_gqa_nvfp4kv_decode_b12a92e47b0d18c57065": {
        "arches": ["sm_107a"],
        "arg_plan": [["buffer", "Q"], ["buffer", "Kc"], ["buffer", "Vc"], ["buffer", "Ksf"], ["buffer", "Vsf"], ["buffer", "O"], ["buffer", "O16"], ["buffer", "page_table"], ["parameter", "max_pages"], ["buffer", "seq_lens"], ["parameter", "bmm1_scale"], ["parameter", "bmm2_scale"], ["parameter", "num_heads_q"], ["parameter", "num_heads_kv"], ["parameter", "group"], ["parameter", "num_splits"], ["parameter", "blocks_per_split"], ["parameter", "num_work"], ["buffer", "part_o"], ["buffer", "part_ml"], ["buffer", "split_count"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "build": {
            "k_stages": 4,
            "n_q": 8,
            "out": "bf16",
            "page_size": 32,
            "raw_stages": 4,
            "v_stages": 3,
        },
        "ffi_entry": "run",
        "grid_rule": {"kind": "persistent_items"},
        "kernel": "cake_rubin_gqa_nvfp4kv_decode_b12a92e47b0d18c57065",
        "kernel_symbol": "kernel_cake_rubin_gqa_nvfp4kv_decode_b12a92e47b0d18c57065",
        "launch": {
            "block": (640, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 205824,
            "use_pdl": False,
        },
        "library": "cake_rubin_gqa_nvfp4kv_decode_b12a92e47b0d18c57065",
        "logical": {
            "Kc": "k_codes",
            "Ksf": "k_scales",
            "O": "out_e4m3",
            "O16": "out_bf16",
            "Q": "q",
            "Vc": "v_codes",
            "Vsf": "v_scales",
            "blocks_per_split": "blocks_per_split",
            "bmm1_scale": "bmm1_scale",
            "bmm2_scale": "bmm2_scale",
            "group": "group",
            "max_pages": "max_pages",
            "num_heads_kv": "num_heads_kv",
            "num_heads_q": "num_heads_q",
            "num_splits": "num_splits",
            "num_work": "num_work",
            "page_table": "page_table",
            "part_ml": "part_ml",
            "part_o": "part_o",
            "seq_lens": "seq_lens",
            "split_count": "split_count",
        },
        "stage": "decode",
        "variant": "swapab",
        "workspace_rule": {"kind": "split_parts"},
    },
    "cake_rubin_gqa_nvfp4kv_decode_236f13a8948445ad9d29": {
        "arches": ["sm_107a"],
        "arg_plan": [["buffer", "Q"], ["buffer", "Kc"], ["buffer", "Vc"], ["buffer", "Ksf"], ["buffer", "Vsf"], ["buffer", "O"], ["buffer", "O16"], ["buffer", "page_table"], ["parameter", "max_pages"], ["buffer", "seq_lens"], ["parameter", "bmm1_scale"], ["parameter", "bmm2_scale"], ["parameter", "num_heads_q"], ["parameter", "num_heads_kv"], ["parameter", "group"], ["parameter", "num_splits"], ["parameter", "blocks_per_split"], ["parameter", "num_work"], ["buffer", "part_o"], ["buffer", "part_ml"], ["buffer", "split_count"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "build": {
            "k_stages": 4,
            "n_q": 8,
            "out": "bf16",
            "page_size": 64,
            "raw_stages": 4,
            "v_stages": 3,
        },
        "ffi_entry": "run",
        "grid_rule": {"kind": "persistent_items"},
        "kernel": "cake_rubin_gqa_nvfp4kv_decode_236f13a8948445ad9d29",
        "kernel_symbol": "kernel_cake_rubin_gqa_nvfp4kv_decode_236f13a8948445ad9d29",
        "launch": {
            "block": (640, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 205824,
            "use_pdl": False,
        },
        "library": "cake_rubin_gqa_nvfp4kv_decode_236f13a8948445ad9d29",
        "logical": {
            "Kc": "k_codes",
            "Ksf": "k_scales",
            "O": "out_e4m3",
            "O16": "out_bf16",
            "Q": "q",
            "Vc": "v_codes",
            "Vsf": "v_scales",
            "blocks_per_split": "blocks_per_split",
            "bmm1_scale": "bmm1_scale",
            "bmm2_scale": "bmm2_scale",
            "group": "group",
            "max_pages": "max_pages",
            "num_heads_kv": "num_heads_kv",
            "num_heads_q": "num_heads_q",
            "num_splits": "num_splits",
            "num_work": "num_work",
            "page_table": "page_table",
            "part_ml": "part_ml",
            "part_o": "part_o",
            "seq_lens": "seq_lens",
            "split_count": "split_count",
        },
        "stage": "decode",
        "variant": "swapab",
        "workspace_rule": {"kind": "split_parts"},
    },
    "cake_rubin_gqa_nvfp4kv_decode_c80531cbb17729632a79": {
        "arches": ["sm_107a"],
        "arg_plan": [["buffer", "Q"], ["buffer", "Kc"], ["buffer", "Vc"], ["buffer", "Ksf"], ["buffer", "Vsf"], ["buffer", "O"], ["buffer", "O16"], ["buffer", "page_table"], ["parameter", "max_pages"], ["buffer", "seq_lens"], ["parameter", "bmm1_scale"], ["parameter", "bmm2_scale"], ["parameter", "num_heads_q"], ["parameter", "num_heads_kv"], ["parameter", "group"], ["parameter", "num_splits"], ["parameter", "blocks_per_split"], ["parameter", "num_work"], ["buffer", "part_o"], ["buffer", "part_ml"], ["buffer", "split_count"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "build": {
            "k_stages": 4,
            "n_q": 16,
            "out": "bf16",
            "page_size": 16,
            "raw_stages": 4,
            "v_stages": 3,
        },
        "ffi_entry": "run",
        "grid_rule": {"kind": "persistent_items"},
        "kernel": "cake_rubin_gqa_nvfp4kv_decode_c80531cbb17729632a79",
        "kernel_symbol": "kernel_cake_rubin_gqa_nvfp4kv_decode_c80531cbb17729632a79",
        "launch": {
            "block": (640, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 205824,
            "use_pdl": False,
        },
        "library": "cake_rubin_gqa_nvfp4kv_decode_c80531cbb17729632a79",
        "logical": {
            "Kc": "k_codes",
            "Ksf": "k_scales",
            "O": "out_e4m3",
            "O16": "out_bf16",
            "Q": "q",
            "Vc": "v_codes",
            "Vsf": "v_scales",
            "blocks_per_split": "blocks_per_split",
            "bmm1_scale": "bmm1_scale",
            "bmm2_scale": "bmm2_scale",
            "group": "group",
            "max_pages": "max_pages",
            "num_heads_kv": "num_heads_kv",
            "num_heads_q": "num_heads_q",
            "num_splits": "num_splits",
            "num_work": "num_work",
            "page_table": "page_table",
            "part_ml": "part_ml",
            "part_o": "part_o",
            "seq_lens": "seq_lens",
            "split_count": "split_count",
        },
        "stage": "decode",
        "variant": "swapab",
        "workspace_rule": {"kind": "split_parts"},
    },
    "cake_rubin_gqa_nvfp4kv_decode_772839e02629b7843894": {
        "arches": ["sm_107a"],
        "arg_plan": [["buffer", "Q"], ["buffer", "Kc"], ["buffer", "Vc"], ["buffer", "Ksf"], ["buffer", "Vsf"], ["buffer", "O"], ["buffer", "O16"], ["buffer", "page_table"], ["parameter", "max_pages"], ["buffer", "seq_lens"], ["parameter", "bmm1_scale"], ["parameter", "bmm2_scale"], ["parameter", "num_heads_q"], ["parameter", "num_heads_kv"], ["parameter", "group"], ["parameter", "num_splits"], ["parameter", "blocks_per_split"], ["parameter", "num_work"], ["buffer", "part_o"], ["buffer", "part_ml"], ["buffer", "split_count"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "build": {
            "k_stages": 4,
            "n_q": 16,
            "out": "bf16",
            "page_size": 32,
            "raw_stages": 4,
            "v_stages": 3,
        },
        "ffi_entry": "run",
        "grid_rule": {"kind": "persistent_items"},
        "kernel": "cake_rubin_gqa_nvfp4kv_decode_772839e02629b7843894",
        "kernel_symbol": "kernel_cake_rubin_gqa_nvfp4kv_decode_772839e02629b7843894",
        "launch": {
            "block": (640, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 205824,
            "use_pdl": False,
        },
        "library": "cake_rubin_gqa_nvfp4kv_decode_772839e02629b7843894",
        "logical": {
            "Kc": "k_codes",
            "Ksf": "k_scales",
            "O": "out_e4m3",
            "O16": "out_bf16",
            "Q": "q",
            "Vc": "v_codes",
            "Vsf": "v_scales",
            "blocks_per_split": "blocks_per_split",
            "bmm1_scale": "bmm1_scale",
            "bmm2_scale": "bmm2_scale",
            "group": "group",
            "max_pages": "max_pages",
            "num_heads_kv": "num_heads_kv",
            "num_heads_q": "num_heads_q",
            "num_splits": "num_splits",
            "num_work": "num_work",
            "page_table": "page_table",
            "part_ml": "part_ml",
            "part_o": "part_o",
            "seq_lens": "seq_lens",
            "split_count": "split_count",
        },
        "stage": "decode",
        "variant": "swapab",
        "workspace_rule": {"kind": "split_parts"},
    },
    "cake_rubin_gqa_nvfp4kv_decode_68977c59098434505642": {
        "arches": ["sm_107a"],
        "arg_plan": [["buffer", "Q"], ["buffer", "Kc"], ["buffer", "Vc"], ["buffer", "Ksf"], ["buffer", "Vsf"], ["buffer", "O"], ["buffer", "O16"], ["buffer", "page_table"], ["parameter", "max_pages"], ["buffer", "seq_lens"], ["parameter", "bmm1_scale"], ["parameter", "bmm2_scale"], ["parameter", "num_heads_q"], ["parameter", "num_heads_kv"], ["parameter", "group"], ["parameter", "num_splits"], ["parameter", "blocks_per_split"], ["parameter", "num_work"], ["buffer", "part_o"], ["buffer", "part_ml"], ["buffer", "split_count"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "build": {
            "k_stages": 4,
            "n_q": 16,
            "out": "bf16",
            "page_size": 64,
            "raw_stages": 4,
            "v_stages": 3,
        },
        "ffi_entry": "run",
        "grid_rule": {"kind": "persistent_items"},
        "kernel": "cake_rubin_gqa_nvfp4kv_decode_68977c59098434505642",
        "kernel_symbol": "kernel_cake_rubin_gqa_nvfp4kv_decode_68977c59098434505642",
        "launch": {
            "block": (640, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 205824,
            "use_pdl": False,
        },
        "library": "cake_rubin_gqa_nvfp4kv_decode_68977c59098434505642",
        "logical": {
            "Kc": "k_codes",
            "Ksf": "k_scales",
            "O": "out_e4m3",
            "O16": "out_bf16",
            "Q": "q",
            "Vc": "v_codes",
            "Vsf": "v_scales",
            "blocks_per_split": "blocks_per_split",
            "bmm1_scale": "bmm1_scale",
            "bmm2_scale": "bmm2_scale",
            "group": "group",
            "max_pages": "max_pages",
            "num_heads_kv": "num_heads_kv",
            "num_heads_q": "num_heads_q",
            "num_splits": "num_splits",
            "num_work": "num_work",
            "page_table": "page_table",
            "part_ml": "part_ml",
            "part_o": "part_o",
            "seq_lens": "seq_lens",
            "split_count": "split_count",
        },
        "stage": "decode",
        "variant": "swapab",
        "workspace_rule": {"kind": "split_parts"},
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
            f"Cake Rubin NVFP4-KV GQA decode target; the exported architectures are {ARCHES}"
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
            f"Cake Rubin NVFP4-KV GQA decode delivers {len(names)} {variant} programs "
            f"for {arch} with {build}"
        )
    return names[0] if names else None


def library_name(name: str, arch: str) -> str:
    """``build.json`` library of record ``name`` built for ``arch``: ``<library>_<arch>``."""
    record = MODULES[name]
    if arch not in record["arches"]:
        raise RuntimeError(
            f"Cake Rubin NVFP4-KV GQA decode record {name} is not delivered for {arch}; "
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


def launch_grid(
    record: dict[str, Any], *, work_items: int, sm_count: int
) -> tuple[int, int, int]:
    """Launch grid of one record: under ``persistent_items`` one CTA per work
    item, at most one per SM (the CTAs walk the items)."""
    rule = record["grid_rule"]
    work_items = int(work_items)
    if work_items <= 0:
        raise ValueError(
            f"the grid rule needs a positive work-item count, got {work_items}"
        )
    if rule["kind"] == "persistent_items":
        return (min(work_items, int(sm_count)), 1, 1)
    raise ValueError(
        f"unknown Cake Rubin NVFP4-KV GQA decode grid rule: {rule['kind']!r}"
    )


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
