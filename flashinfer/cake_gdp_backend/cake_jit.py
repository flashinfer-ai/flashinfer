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

Host plan and loader glue of the Cake Gated DeltaProduct (GDP) kernels
(``K = 128``, ``V = 64``, ``n <= 4`` Householder updates per token, FP32
recurrence): the decode / MTP-verification programs (``role`` ``"decode"``;
SM90 / SM100 / SM103 / SM107) and the chunked varlen prefill programs (``role``
``"prefill"``; SM90 / SM100 / SM103).

Every module below is one mechanically exported production build: a CUDA
device translation unit plus a tvm-ffi binding compiled together for exactly
one architecture.  ``MODULES`` and ``ROUTES`` carry the host plan only: the
kernel's ``library`` stem, the architectures it is delivered for, the build
keywords it was rendered with, its launch record, grid rule, selection rule and
the kernel-parameter -> logical-argument map.  What to compile -- sources,
digests, nvcc flags -- is recorded once in ``build.json`` next to this file;
:mod:`.cake_build` serves the library ``<library>_<arch>`` from a prebuilt
``aot/`` file when a builder compiled it and otherwise through FlashInfer's
JIT from the same sources and flags, verifying every source digest before the
first build.

A route is the list of module records one public call may launch.  Decode:
``decode_nh<n>`` for ``n`` Householder updates per token with the q / k L2
normalization fused in the kernel.  One record is launched per call: the
static-token-count program of the call's ``T`` whose band admits the call's
``B x HV`` state heads on the device's SM count (``selected_module``), else the
runtime-token-count program of the route (``T`` up to its ``max_t_steps``).
Batch size and head count are runtime scalars, so a changed problem size never
recompiles anything.  Two kernel bodies ship: the lane-owns-rows body
(``variant`` ``l8r4`` / ``l8r4p`` / ``l8r4w5`` / ``l8r2`` / ``l4r2``, one
CTA per batch row and head, and SM90's FP16 ``l8r2h``, two)
and, for ``T = 1`` with ``B x HV <= 160``, the row-partition body
(``splitv8_tile8``, eight CTAs per state head); each record names its body
(``body``: ``lanerow`` for the lane-owns-rows body, ``splitv`` for the row
partition).  A band may differ per architecture (SM90 has neither the
one-wave ``l8r4p`` program nor the one-wave-of-5 ``l8r4w5`` program at
``T = 1``, owns the one-CTA-per-SM
rows of ``T = 4`` with ``l4r2`` and runs ``l8r2`` at ``T = 16`` up to one CTA
per SM instead of two): a selection cell then names the ``arches``
it applies to, and a
cell without ``arches`` applies on every architecture its record is delivered
for.

A decode record reads and writes a state pool of one dtype, its build's
``state_dtype``: ``"f16"`` for an FP16 pool, absent for an FP32 pool (the
default).  Every FP16 record but the row-split programs below is the twin of
the FP32 record of the same route, body, variant and token count, with the same
band less the cells of those programs, and is delivered on the architectures of
that record (SM90 has the FP16 twins of its own ``l4r2`` program at ``T = 4``
and of its own build of the row-partition program, and its own FP16 build of
the ``l8r4`` program of 6 tokens; the ``stochastic_forms``,
``scaled_rolled`` and ``owner_band`` siblings below ship on SM90 alone).  Its
stores round the FP32 state with the hardware ``cvt.rs`` instruction on SM100 /
SM103 / SM107 and with the same rounding in integer arithmetic on SM90, which
has no ``cvt.rs``.  Its kernel takes two more arguments, the int64 ``rand_seed``
tensor it reads on the device and the Philox round count ``philox_rounds``
(``0`` rounds to nearest even and reads no seed).  The dispatch functions
take the pool's dtype as ``state_dtype`` (``torch.float32`` by default) and
consider the records of that dtype only, so an FP16 pool runs the twin of the
program an FP32 pool would run, or a row-split program.

An FP16 call also has a launch class: its round count (``philox_rounds``, 0
without a seed) and whether it stores per-token snapshots
(``ssm_state_indices`` given).  A selection cell of an FP16 record may bound
the round count (``rounds_at_least`` / ``rounds_at_most``, inclusive) and name
the snapshot use (``snapshot``); an absent key admits every value.  The
``l8r4`` program of 16 tokens and the runtime program of three Householder
updates have a sibling built with ``snapshot_noise``, and on SM90 so does the
``l8r4`` program of 6 tokens.  The sibling
draws a launch's random bits once into shared memory instead of at each store,
which pays only when the launch stores snapshots; it keeps its program's body,
variant and band and stores the same bits.  Its cells admit the stochastic
calls with snapshots of the measured cell, and its plain program's cells admit
every other call of the band, so every call still selects exactly one program
and an FP16 pool still runs the body and variant an FP32 pool would run.
The FP16 row-partition program of SM100 / SM103 / SM107 has a sibling built
with ``draw_share`` (SM90 ships none): each
Philox draw of its store is computed once and shared by a lane shuffle, so it
stores the same bits.  Its cell admits the stochastic calls of the band
(``rounds_at_least``), and its plain program keeps the calls that round to
nearest even (``rounds_at_most``).
On SM90 the ``l8r4`` programs of 4, 6, 8 and 16 tokens, the ``l8r2`` program
of 8 tokens and the row-partition program also have a sibling built with
``stochastic_forms``, and the runtime program of four Householder updates one
built with ``scaled_rolled``.  Each rounds with faster forms of the same
integer rounding (``stochastic_forms``: the scaled form, another draw batch or
a straight-line copy of the sequence-end store, and on the row-partition
program the draw as straight-line rounds for one round count with the scaled
form, under launch bounds that keep its CTAs per SM; ``scaled_rolled``: the
scaled form, with the sequence-end store one loop over the rows), so it stores
the same bits as its plain program.  Its cells admit the stochastic calls
(``rounds_at_least`` 5) of the measured cells (the 6- and 16-token ``l8r4``
siblings and the row-partition sibling those without snapshots, the snapshot
calls of the first two running the ``snapshot_noise`` siblings, and the 8-token
``l8r4`` sibling above 9.5 x SM those with snapshots; one cell of
the 4-token ``l8r4`` sibling, measured at 5 to 9 rounds without snapshots,
stops at ``rounds_at_most`` 9), and its plain program's cells admit every
other call of the band, so every call still selects exactly one program.
On SM90 the ``l8r4`` programs of 6, 7 and 8 tokens and the ``l8r2`` program
of 5 tokens also have siblings built with ``owner_band``: the 6-token program
two, one of them also with ``lane_draws``, and each of the others one, with
``lane_draws``.  Each stores with the forms of its program's
``stochastic_forms`` sibling, where the program has none with the program's
own (the 5-token ``l8r2`` sibling with the scaled form), and has no snapshot
loop, so its launch requires ``use_ssm_state_indices`` 0.  With
``lane_draws``, every draw of a lane in the scaled form takes the high word of
the lane's first counter, and a guard sends a store to the full form where the
counters may not share it.  Each stores the same bits as its plain program.
Their cells admit the stochastic calls without snapshots (``rounds_at_least``
5, ``snapshot`` false) of the measured cells: B x HV within
(6 x SM, 19 x SM] for the 6-token sibling without ``lane_draws`` and above
19 x SM for the one with it, above 24 x SM for the 7-token sibling, above
9.5 x SM for the 8-token sibling and within (SM / 2, SM] for the 5-token
sibling.  The 6-token ``stochastic_forms`` sibling keeps (2 x SM, 4.5 x SM],
the 8-token one (2 x SM, 4.5 x SM], (5 x SM, 9.5 x SM] and the calls with
snapshots above 9.5 x SM, and each plain program the other calls of its band,
so every call still selects exactly one program.

SM90 also ships FP16-only row-split programs (``variant`` ``l8r2h``: the
``l8r2`` lane layout with each state head cut over two CTAs of 128 threads,
grid rule ``ctas_per_state`` 2), one for each static token count of 2 to 8
and 16 and one runtime program for each ``n``; no route ships their FP32
build.  Their
cells admit the small-grid calls on which they were measured faster, with
wave bounds that are multiples of 1/2 (``k x SM`` state heads run on
``2 k`` CTAs per SM).  Such a call runs the row-split program of its token
count (static or runtime) instead of the program or sibling it would run
otherwise, whose cells admit every other call of the band, so every call
still selects exactly one program.

Prefill: the ``prefill`` route holds the single-pass programs of two kernel
bodies: the V6 fork-order body (``body`` ``prefill_sm90_v6``: the plain, the
initial-state and the pool-indexed flag sets, final state stored, and their
``split_items`` twins, which the SM90 V6 WARM-UP SPLIT PLAN below feeds) and the
merged chunked prefill body (``body`` ``prefill_sm90``: the unit programs and
the ``split_items`` programs); the BODY ROUTE OF RECORD below
(``prefill_body_class``) picks the body of every sequence from its chunk
count, ``H``, ``n`` and the SM count, and a call launches once per body
present (``prefill_launch_plan``).  Within a body, one program per flag set
the public call may need (``select_rule`` ``prefill_flags``: initial state none / given /
pool-indexed, final state stored or not, ``g=None`` / ``beta=None`` (the
``unit_gates`` / ``unit_beta`` programs, from zeros; both absent is no shipped
program); ``selected_prefill_module``), each walking every (sequence, head)
tile with ``min(SM count, N x H)`` persistent CTAs (grid rule ``tiles``); the
route also holds that body's ``split_items`` programs (the gate-saturation
split: a long sequence runs as ``p`` independent items per head over the
host's item table -- formal 9, ``output_slot_indices``; ``total_tiles`` = items
-- and ``selected_prefill_module(..., split_items=True)`` names them; the
facade takes them for the merged-class sequences of a call, which the split
rules of record below always cut).  Every V6 program has a ``long_seq`` twin
(the select rule spells ``long_seq``; ``selected_prefill_module(...,
long_seq=True)``): the same program but for the division of a chunk index by
``num_householder``, exact for every int32 token count where the program's is
exact for a sequence of at most ``SM90_V6_MAX_SEQ_LEN`` tokens; the facade
runs a batch with a longer sequence on the twins.  Those are the SM90
programs.  On SM100 /
SM103 the route holds the programs of the Blackwell body (``body``
``prefill_bw_v6``): one launch serves every flag set (a ``flags`` word reads the
initial state and stores the final state) over a host item table whose order
places the work on the persistent CTAs; the BLACKWELL V6 LAUNCH PLAN below
(``prefill_v6_plan``) builds the table and picks the build, which the
``v6_launch`` select rule names (``selected_v6_module``).  The Blackwell
body's programs come in state forms, each with its block and split build: the
dense FP32 programs (one ``[N, H, 64, 128]`` record per sequence) and the pool
programs of the build keys ``use_state_indices`` / ``use_output_state_indices``
(``state_indices`` / ``output_state_indices`` slot tables over
``[pool, H, 64, 128]`` pools whose slot strides are kernel arguments; a read
slot outside the initial pool starts from zero, a write slot outside the output
pool stores nothing), for an FP32, a BF16 and an FP16 pool (``state_dtype``
``"bf16"`` / ``"f16"``: the state is read widened exactly and its final value
rounded once at the store, to nearest even or, with ``rand_seed`` and
``philox_rounds``, stochastically by the hardware ``cvt.rs``).  A 16-bit record
is the twin of the FP32 pool record of the same split; the facade runs a dense
16-bit call on the pool program with identity slots.  ``selected_v6_module``
takes the state form (``state_dtype``, ``pool``) beside the plan.
The ``prefill_rows`` route of SM100 / SM103 holds one program per state dtype
of the lane-owns-rows decode body built with ``prefill_rows`` (``role``
``"decode"``, select rule ``prefill_rows``): one CTA per planned (one-token
sequence, head) of a prefill batch, on the prefill's operands and pool rules,
with a row table naming each row's sequence and token.  The HYBRID ROWS rule
below decides per batch whether a call runs its one-token sequences on it.
Every grid is computed from host integers; no tensor is read on the host.

The program name ``cake_gdp_<20 hex>`` is the first twenty hex digits of the
SHA-256 of the compact JSON ``{"build": <build keywords, sorted>, "module":
<dotted kernel module>}`` of the kernel the program was rendered from; the
record's ``build`` spells those keywords: ``variant`` (the body's geometry:
``l8r4`` = eight lanes per state row, four rows per lane; ``l8r4p`` and
``l8r4w5`` = that geometry with the producer preload, for one wave of four
CTAs per SM and for the many-wave rows (``B x HV > 64 x SM
count``); ``l8r2``; ``l8r2h`` = ``l8r2`` with a head cut over two CTAs;
``l4r2``; ``l4r4`` for the runtime programs; ``splitv8_tile8`` = eight CTAs of
eight rows
per head), ``num_householder`` (``n``),
``t_steps`` (a fixed token count compiled in; ``None`` for a runtime token
count up to ``max_t_steps``), ``use_qk_l2norm``, on an FP16-pool record
``state_dtype``, on a sibling ``snapshot_noise``, ``draw_share``,
``stochastic_forms``, ``scaled_rolled`` or ``owner_band`` (with ``lane_draws``
on four of the five ``owner_band`` siblings), and
``arch`` on an SM90 build whose program differs from that of the other
architectures (the row-partition programs and the FP16 ``l8r4`` program of 6
tokens, not their SM90-only siblings).  Prefill: the six flags
``use_initial_state``, ``use_state_indices``, ``store_final_state``,
``unit_gates``, ``unit_beta`` and ``segment_pass`` beside the defaults of the
kernel's build signature (the I/O dtype ``bf16``, the WY solve arm, the O
store, ...; the split programs spell ``split_items`` too, the long-sequence
twins of the V6 programs ``long_seq``).
"""

from __future__ import annotations

import array
import base64
import bisect
import collections
import ctypes
import functools
import hashlib
import heapq
import itertools
import math
import operator
import os
import struct
import warnings
import zlib
from pathlib import Path
from typing import Any, NamedTuple, Sequence

import torch
import tvm_ffi

from . import cake_build

# The derived leaves of every record (``kernel_symbol``, ``launch.block``,
# ``launch.cluster``, ``launch.cooperative``, ``launch.dynamic_smem_bytes``,
# ``launch.use_pdl``, ``arg_plan`` and ``logical``) are rewritten by the
# exporter from the rendered program; every other field is host plan.
MODULES: dict[str, dict[str, Any]] = {
    "cake_gdp_068a895d0c8fa77ed2f9": {
        "arches": [
            "sm_90a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "splitv",
        "build": {
            "arch": "sm_90a",
            "max_t_steps": 8,
            "num_householder": 3,
            "t_steps": 1,
            "use_qk_l2norm": True,
            "variant": "splitv8_tile8",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 8,
            "kind": "state_heads",
            "tile_v": 8,
        },
        "kernel": "cake_gdp_068a895d0c8fa77ed2f9",
        "kernel_symbol": "kernel_cake_gdp_068a895d0c8fa77ed2f9",
        "launch": {
            "block": (
                128,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 6400,
            "use_pdl": False,
        },
        "library": "cake_gdp_068a895d0c8fa77ed2f9",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "q": "q",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": {
            "above": 0,
            "at_most": 160,
            "kind": "state_heads_between",
        },
    },
    "cake_gdp_8f8062d89b8b871f1e2f": {
        "arches": [
            "sm_90a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "buffer",
                "rand_seed",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "philox_rounds",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "splitv",
        "build": {
            "arch": "sm_90a",
            "max_t_steps": 8,
            "num_householder": 3,
            "state_dtype": "f16",
            "t_steps": 1,
            "use_qk_l2norm": True,
            "variant": "splitv8_tile8",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 8,
            "kind": "state_heads",
            "tile_v": 8,
        },
        "kernel": "cake_gdp_8f8062d89b8b871f1e2f",
        "kernel_symbol": "kernel_cake_gdp_8f8062d89b8b871f1e2f",
        "launch": {
            "block": (
                128,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 4352,
            "use_pdl": False,
        },
        "library": "cake_gdp_8f8062d89b8b871f1e2f",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "philox_rounds": "philox_rounds",
            "q": "q",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": [
            {
                "above": 0,
                "at_most": 160,
                "ctas_per_sm_at_most": 1,
                "kind": "state_heads_between",
            },
            {
                "above": 0,
                "at_most": 160,
                "ctas_per_sm_above": 1.5,
                "kind": "state_heads_between",
            },
            {
                "above": 0,
                "at_most": 160,
                "ctas_per_sm_above": 1,
                "ctas_per_sm_at_most": 1.5,
                "kind": "state_heads_between",
                "rounds_at_most": 4,
            },
            {
                "above": 0,
                "at_most": 160,
                "ctas_per_sm_above": 1,
                "ctas_per_sm_at_most": 1.5,
                "kind": "state_heads_between",
                "rounds_at_least": 5,
                "snapshot": True,
            },
        ],
    },
    "cake_gdp_9742a9241ec8182859c2": {
        "arches": [
            "sm_90a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "buffer",
                "rand_seed",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "philox_rounds",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "splitv",
        "build": {
            "max_t_steps": 8,
            "num_householder": 3,
            "state_dtype": "f16",
            "stochastic_forms": True,
            "t_steps": 1,
            "use_qk_l2norm": True,
            "variant": "splitv8_tile8",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 8,
            "kind": "state_heads",
            "tile_v": 8,
        },
        "kernel": "cake_gdp_9742a9241ec8182859c2",
        "kernel_symbol": "kernel_cake_gdp_9742a9241ec8182859c2",
        "launch": {
            "block": (
                128,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 4352,
            "use_pdl": False,
        },
        "library": "cake_gdp_9742a9241ec8182859c2",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "philox_rounds": "philox_rounds",
            "q": "q",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": {
            "above": 0,
            "at_most": 160,
            "ctas_per_sm_above": 1,
            "ctas_per_sm_at_most": 1.5,
            "kind": "state_heads_between",
            "rounds_at_least": 5,
            "snapshot": False,
        },
    },
    "cake_gdp_0c31b01fa2a76d426c5f": {
        "arches": [
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "buffer",
                "rand_seed",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "philox_rounds",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "max_t_steps": 8,
            "num_householder": 3,
            "state_dtype": "f16",
            "t_steps": 6,
            "use_qk_l2norm": True,
            "variant": "l8r4",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 1,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_0c31b01fa2a76d426c5f",
        "kernel_symbol": "kernel_cake_gdp_0c31b01fa2a76d426c5f",
        "launch": {
            "block": (
                128,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 33536,
            "use_pdl": False,
        },
        "library": "cake_gdp_0c31b01fa2a76d426c5f",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "philox_rounds": "philox_rounds",
            "q": "q",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": {
            "above": 0,
            "at_most": None,
            "ctas_per_sm_above": 2,
            "kind": "state_heads_between",
        },
    },
    "cake_gdp_0f9d4678110f025383b2": {
        "arches": [
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "buffer",
                "rand_seed",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "philox_rounds",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "max_t_steps": 8,
            "num_householder": 3,
            "state_dtype": "f16",
            "t_steps": 1,
            "use_qk_l2norm": True,
            "variant": "l8r4w5",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 1,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_0f9d4678110f025383b2",
        "kernel_symbol": "kernel_cake_gdp_0f9d4678110f025383b2",
        "launch": {
            "block": (
                128,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 2944,
            "use_pdl": False,
        },
        "library": "cake_gdp_0f9d4678110f025383b2",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "philox_rounds": "philox_rounds",
            "q": "q",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": {
            "above": 160,
            "at_most": None,
            "ctas_per_sm_above": 64,
            "kind": "state_heads_between",
        },
    },
    "cake_gdp_159ecba6294f1c73ed91": {
        "arches": [
            "sm_90a",
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "max_t_steps": 8,
            "num_householder": 3,
            "t_steps": 3,
            "use_qk_l2norm": True,
            "variant": "l8r4",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 1,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_159ecba6294f1c73ed91",
        "kernel_symbol": "kernel_cake_gdp_159ecba6294f1c73ed91",
        "launch": {
            "block": (
                128,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 8576,
            "use_pdl": False,
        },
        "library": "cake_gdp_159ecba6294f1c73ed91",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "q": "q",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": {
            "above": 0,
            "at_most": None,
            "kind": "state_heads_between",
        },
    },
    "cake_gdp_16d24c9e19fa73fe57ee": {
        "arches": [
            "sm_90a",
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "buffer",
                "rand_seed",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "philox_rounds",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "max_t_steps": 8,
            "num_householder": 3,
            "state_dtype": "f16",
            "t_steps": 16,
            "use_qk_l2norm": True,
            "variant": "l8r4",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 1,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_16d24c9e19fa73fe57ee",
        "kernel_symbol": "kernel_cake_gdp_16d24c9e19fa73fe57ee",
        "launch": {
            "block": (
                128,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 45440,
            "use_pdl": False,
        },
        "library": "cake_gdp_16d24c9e19fa73fe57ee",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "philox_rounds": "philox_rounds",
            "q": "q",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": [
            {
                "above": 0,
                "arches": ["sm_100a", "sm_103a", "sm_107a"],
                "at_most": None,
                "ctas_per_sm_above": 2,
                "kind": "state_heads_between",
                "rounds_at_most": 4,
            },
            {
                "above": 0,
                "arches": ["sm_100a", "sm_103a", "sm_107a"],
                "at_most": None,
                "ctas_per_sm_above": 2,
                "kind": "state_heads_between",
                "snapshot": False,
            },
            {
                "above": 0,
                "arches": ["sm_90a"],
                "at_most": None,
                "ctas_per_sm_above": 1.5,
                "kind": "state_heads_between",
                "rounds_at_most": 4,
            },
            {
                "above": 0,
                "arches": ["sm_90a"],
                "at_most": None,
                "ctas_per_sm_above": 1.5,
                "ctas_per_sm_at_most": 19,
                "kind": "state_heads_between",
                "rounds_at_least": 5,
                "snapshot": False,
            },
        ],
    },
    "cake_gdp_cedacb386ed486fd72f3": {
        "arches": [
            "sm_90a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "buffer",
                "rand_seed",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "philox_rounds",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "max_t_steps": 8,
            "num_householder": 3,
            "state_dtype": "f16",
            "stochastic_forms": True,
            "t_steps": 16,
            "use_qk_l2norm": True,
            "variant": "l8r4",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 1,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_cedacb386ed486fd72f3",
        "kernel_symbol": "kernel_cake_gdp_cedacb386ed486fd72f3",
        "launch": {
            "block": (
                128,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 45440,
            "use_pdl": False,
        },
        "library": "cake_gdp_cedacb386ed486fd72f3",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "philox_rounds": "philox_rounds",
            "q": "q",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": {
            "above": 0,
            "at_most": None,
            "ctas_per_sm_above": 19,
            "kind": "state_heads_between",
            "rounds_at_least": 5,
            "snapshot": False,
        },
    },
    "cake_gdp_1a3d01a5826508d64a06": {
        "arches": [
            "sm_90a",
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "max_t_steps": 8,
            "num_householder": 3,
            "t_steps": 7,
            "use_qk_l2norm": True,
            "variant": "l8r4",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 1,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_1a3d01a5826508d64a06",
        "kernel_symbol": "kernel_cake_gdp_1a3d01a5826508d64a06",
        "launch": {
            "block": (
                128,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 19968,
            "use_pdl": False,
        },
        "library": "cake_gdp_1a3d01a5826508d64a06",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "q": "q",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": {
            "above": 0,
            "at_most": None,
            "ctas_per_sm_above": 2,
            "kind": "state_heads_between",
        },
    },
    "cake_gdp_245414df8449fb1825a1": {
        "arches": [
            "sm_90a",
        ],
        "arg_plan": [
            [
                "buffer",
                "Q",
            ],
            [
                "buffer",
                "K",
            ],
            [
                "buffer",
                "V",
            ],
            [
                "buffer",
                "O",
            ],
            [
                "buffer",
                "gate",
            ],
            [
                "buffer",
                "beta",
            ],
            [
                "buffer",
                "cu_seqlens",
            ],
            [
                "buffer",
                "state_indices",
            ],
            [
                "buffer",
                "output_slot_indices",
            ],
            [
                "buffer",
                "initial_state",
            ],
            [
                "buffer",
                "output_state",
            ],
            [
                "buffer",
                "tensormap_workspace",
            ],
            [
                "parameter",
                "initial_state_stride_slot",
            ],
            [
                "parameter",
                "output_state_stride_slot",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "num_seqs",
            ],
            [
                "parameter",
                "total_tokens",
            ],
            [
                "parameter",
                "num_heads",
            ],
            [
                "parameter",
                "num_householder",
            ],
            [
                "parameter",
                "total_tiles",
            ],
            [
                "parameter",
                "metadata_i64_mask",
            ],
            [
                "buffer",
                "ainv_workspace",
            ],
            [
                "parameter",
                "ainv_chunk_stride",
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
        "body": "prefill_sm90",
        "build": {
            "debug_trace": False,
            "desc_iter": False,
            "exact_diag": True,
            "inverse": "blk32",
            "io_dtype": "bf16",
            "l_tile": None,
            "mask_fast": False,
            "o_store": "st_global",
            "segment_pass": False,
            "solve_ablate": False,
            "solve_block": 4,
            "solve_ilp": 1,
            "solve_overlap": True,
            "solve_prefetch": 0,
            "split_decay": True,
            "split_items": True,
            "split_state": None,
            "split_w": None,
            "store_final_state": True,
            "unit_beta": False,
            "unit_gates": False,
            "use_initial_state": True,
            "use_state_indices": False,
            "wait_hint": None,
        },
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
        },
        "kernel": "cake_gdp_245414df8449fb1825a1",
        "kernel_symbol": "kernel_cake_gdp_245414df8449fb1825a1",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 226432,
            "use_pdl": False,
        },
        "library": "cake_gdp_245414df8449fb1825a1",
        "logical": {
            "K": "k",
            "O": "o",
            "Q": "q",
            "V": "v",
            "ainv_chunk_stride": "ainv_chunk_stride",
            "ainv_workspace": "ainv_workspace",
            "beta": "beta",
            "cu_seqlens": "cu_seqlens",
            "gate": "gate",
            "initial_state": "initial_state",
            "initial_state_stride_slot": "initial_state_stride_slot",
            "metadata_i64_mask": "metadata_i64_mask",
            "num_heads": "num_heads",
            "num_householder": "num_householder",
            "num_seqs": "num_seqs",
            "output_slot_indices": "output_slot_indices",
            "output_state": "output_state",
            "output_state_stride_slot": "output_state_stride_slot",
            "scale": "scale",
            "state_indices": "state_indices",
            "tensormap_workspace": "tensormap_workspace",
            "total_tiles": "total_tiles",
            "total_tokens": "total_tokens",
        },
        "role": "prefill",
        "select_rule": {
            "kind": "prefill_flags",
            "segment_pass": False,
            "split_items": True,
            "store_final_state": True,
            "unit_beta": False,
            "unit_gates": False,
            "use_initial_state": True,
            "use_state_indices": False,
        },
    },
    "cake_gdp_27eb88658ee4bdc4ae35": {
        "arches": [
            "sm_90a",
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "max_t_steps": 8,
            "num_householder": 3,
            "t_steps": 4,
            "use_qk_l2norm": True,
            "variant": "l8r4",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 1,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_27eb88658ee4bdc4ae35",
        "kernel_symbol": "kernel_cake_gdp_27eb88658ee4bdc4ae35",
        "launch": {
            "block": (
                128,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 11392,
            "use_pdl": False,
        },
        "library": "cake_gdp_27eb88658ee4bdc4ae35",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "q": "q",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": [
            {
                "above": 0,
                "arches": [
                    "sm_100a",
                    "sm_103a",
                    "sm_107a",
                ],
                "at_most": None,
                "kind": "state_heads_between",
            },
            {
                "above": 0,
                "arches": [
                    "sm_90a",
                ],
                "at_most": None,
                "ctas_per_sm_above": 1,
                "kind": "state_heads_between",
            },
        ],
    },
    "cake_gdp_3220d37914678385a837": {
        "arches": [
            "sm_90a",
        ],
        "arg_plan": [
            [
                "buffer",
                "Q",
            ],
            [
                "buffer",
                "K",
            ],
            [
                "buffer",
                "V",
            ],
            [
                "buffer",
                "O",
            ],
            [
                "buffer",
                "gate",
            ],
            [
                "buffer",
                "beta",
            ],
            [
                "buffer",
                "cu_seqlens",
            ],
            [
                "buffer",
                "state_indices",
            ],
            [
                "buffer",
                "output_slot_indices",
            ],
            [
                "buffer",
                "initial_state",
            ],
            [
                "buffer",
                "output_state",
            ],
            [
                "buffer",
                "tensormap_workspace",
            ],
            [
                "parameter",
                "initial_state_stride_slot",
            ],
            [
                "parameter",
                "output_state_stride_slot",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "num_seqs",
            ],
            [
                "parameter",
                "total_tokens",
            ],
            [
                "parameter",
                "num_heads",
            ],
            [
                "parameter",
                "num_householder",
            ],
            [
                "parameter",
                "total_tiles",
            ],
            [
                "parameter",
                "metadata_i64_mask",
            ],
            [
                "buffer",
                "ainv_workspace",
            ],
            [
                "parameter",
                "ainv_chunk_stride",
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
        "body": "prefill_sm90",
        "build": {
            "debug_trace": False,
            "desc_iter": False,
            "exact_diag": True,
            "inverse": "blk32",
            "io_dtype": "bf16",
            "l_tile": None,
            "mask_fast": False,
            "o_store": "st_global",
            "segment_pass": False,
            "solve_ablate": False,
            "solve_block": 4,
            "solve_ilp": 1,
            "solve_overlap": True,
            "solve_prefetch": 0,
            "split_decay": True,
            "split_items": True,
            "split_state": None,
            "split_w": None,
            "store_final_state": True,
            "unit_beta": False,
            "unit_gates": False,
            "use_initial_state": False,
            "use_state_indices": False,
            "wait_hint": None,
        },
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
        },
        "kernel": "cake_gdp_3220d37914678385a837",
        "kernel_symbol": "kernel_cake_gdp_3220d37914678385a837",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 226432,
            "use_pdl": False,
        },
        "library": "cake_gdp_3220d37914678385a837",
        "logical": {
            "K": "k",
            "O": "o",
            "Q": "q",
            "V": "v",
            "ainv_chunk_stride": "ainv_chunk_stride",
            "ainv_workspace": "ainv_workspace",
            "beta": "beta",
            "cu_seqlens": "cu_seqlens",
            "gate": "gate",
            "initial_state": "initial_state",
            "initial_state_stride_slot": "initial_state_stride_slot",
            "metadata_i64_mask": "metadata_i64_mask",
            "num_heads": "num_heads",
            "num_householder": "num_householder",
            "num_seqs": "num_seqs",
            "output_slot_indices": "output_slot_indices",
            "output_state": "output_state",
            "output_state_stride_slot": "output_state_stride_slot",
            "scale": "scale",
            "state_indices": "state_indices",
            "tensormap_workspace": "tensormap_workspace",
            "total_tiles": "total_tiles",
            "total_tokens": "total_tokens",
        },
        "role": "prefill",
        "select_rule": {
            "kind": "prefill_flags",
            "segment_pass": False,
            "split_items": True,
            "store_final_state": True,
            "unit_beta": False,
            "unit_gates": False,
            "use_initial_state": False,
            "use_state_indices": False,
        },
    },
    "cake_gdp_32a3f37f5ef3015142a5": {
        "arches": [
            "sm_90a",
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "max_t_steps": 8,
            "num_householder": 3,
            "t_steps": 5,
            "use_qk_l2norm": True,
            "variant": "l8r2",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 1,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_32a3f37f5ef3015142a5",
        "kernel_symbol": "kernel_cake_gdp_32a3f37f5ef3015142a5",
        "launch": {
            "block": (
                256,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 14336,
            "use_pdl": False,
        },
        "library": "cake_gdp_32a3f37f5ef3015142a5",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "q": "q",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": {
            "above": 0,
            "at_most": None,
            "ctas_per_sm_at_most": 2,
            "kind": "state_heads_between",
        },
    },
    "cake_gdp_3342c82179fa758b0570": {
        "arches": [
            "sm_90a",
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "max_t_steps": 16,
            "num_householder": 2,
            "t_steps": None,
            "use_qk_l2norm": True,
            "variant": "l4r4",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 1,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_3342c82179fa758b0570",
        "kernel_symbol": "kernel_cake_gdp_3342c82179fa758b0570",
        "launch": {
            "block": (
                64,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 33152,
            "use_pdl": False,
        },
        "library": "cake_gdp_3342c82179fa758b0570",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "q": "q",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": None,
    },
    "cake_gdp_3425d6511e4eab4896cd": {
        "arches": [
            "sm_90a",
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "max_t_steps": 16,
            "num_householder": 4,
            "t_steps": None,
            "use_qk_l2norm": True,
            "variant": "l4r4",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 1,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_3425d6511e4eab4896cd",
        "kernel_symbol": "kernel_cake_gdp_3425d6511e4eab4896cd",
        "launch": {
            "block": (
                64,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 57856,
            "use_pdl": False,
        },
        "library": "cake_gdp_3425d6511e4eab4896cd",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "q": "q",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": None,
    },
    "cake_gdp_3cbdef34ce5b580c2216": {
        "arches": [
            "sm_90a",
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "max_t_steps": 8,
            "num_householder": 3,
            "t_steps": 8,
            "use_qk_l2norm": True,
            "variant": "l8r2",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 1,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_3cbdef34ce5b580c2216",
        "kernel_symbol": "kernel_cake_gdp_3cbdef34ce5b580c2216",
        "launch": {
            "block": (
                256,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 22784,
            "use_pdl": False,
        },
        "library": "cake_gdp_3cbdef34ce5b580c2216",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "q": "q",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": {
            "above": 0,
            "at_most": None,
            "ctas_per_sm_at_most": 2,
            "kind": "state_heads_between",
        },
    },
    "cake_gdp_450bb0db3b79acafa419": {
        "arches": [
            "sm_90a",
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "max_t_steps": 8,
            "num_householder": 3,
            "t_steps": 16,
            "use_qk_l2norm": True,
            "variant": "l8r2",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 1,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_450bb0db3b79acafa419",
        "kernel_symbol": "kernel_cake_gdp_450bb0db3b79acafa419",
        "launch": {
            "block": (
                256,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 45440,
            "use_pdl": False,
        },
        "library": "cake_gdp_450bb0db3b79acafa419",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "q": "q",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": [
            {
                "above": 0,
                "arches": [
                    "sm_100a",
                    "sm_103a",
                    "sm_107a",
                ],
                "at_most": None,
                "ctas_per_sm_at_most": 2,
                "kind": "state_heads_between",
            },
            {
                "above": 0,
                "arches": [
                    "sm_90a",
                ],
                "at_most": None,
                "ctas_per_sm_at_most": 1,
                "kind": "state_heads_between",
            },
        ],
    },
    "cake_gdp_46ef1a68db53b4c532e9": {
        "arches": [
            "sm_90a",
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "max_t_steps": 8,
            "num_householder": 3,
            "t_steps": 5,
            "use_qk_l2norm": True,
            "variant": "l8r4",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 1,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_46ef1a68db53b4c532e9",
        "kernel_symbol": "kernel_cake_gdp_46ef1a68db53b4c532e9",
        "launch": {
            "block": (
                128,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 14336,
            "use_pdl": False,
        },
        "library": "cake_gdp_46ef1a68db53b4c532e9",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "q": "q",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": {
            "above": 0,
            "at_most": None,
            "ctas_per_sm_above": 2,
            "kind": "state_heads_between",
        },
    },
    "cake_gdp_4d40c98af90453032200": {
        "arches": [
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "max_t_steps": 8,
            "num_householder": 3,
            "t_steps": 1,
            "use_qk_l2norm": True,
            "variant": "l8r4w5",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 1,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_4d40c98af90453032200",
        "kernel_symbol": "kernel_cake_gdp_4d40c98af90453032200",
        "launch": {
            "block": (
                128,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 2944,
            "use_pdl": False,
        },
        "library": "cake_gdp_4d40c98af90453032200",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "q": "q",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": {
            "above": 160,
            "at_most": None,
            "ctas_per_sm_above": 64,
            "kind": "state_heads_between",
        },
    },
    "cake_gdp_585a5ea4cbdd07f1b2a8": {
        "arches": [
            "sm_90a",
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "max_t_steps": 16,
            "num_householder": 3,
            "t_steps": None,
            "use_qk_l2norm": True,
            "variant": "l4r4",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 1,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_585a5ea4cbdd07f1b2a8",
        "kernel_symbol": "kernel_cake_gdp_585a5ea4cbdd07f1b2a8",
        "launch": {
            "block": (
                64,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 45440,
            "use_pdl": False,
        },
        "library": "cake_gdp_585a5ea4cbdd07f1b2a8",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "q": "q",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": None,
    },
    "cake_gdp_5970bfa6676087a3ce92": {
        "arches": [
            "sm_90a",
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "max_t_steps": 8,
            "num_householder": 3,
            "t_steps": 8,
            "use_qk_l2norm": True,
            "variant": "l8r4",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 1,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_5970bfa6676087a3ce92",
        "kernel_symbol": "kernel_cake_gdp_5970bfa6676087a3ce92",
        "launch": {
            "block": (
                128,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 22784,
            "use_pdl": False,
        },
        "library": "cake_gdp_5970bfa6676087a3ce92",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "q": "q",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": {
            "above": 0,
            "at_most": None,
            "ctas_per_sm_above": 2,
            "kind": "state_heads_between",
        },
    },
    "cake_gdp_5bc4ef21b6e7aefed05f": {
        "arches": [
            "sm_90a",
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "buffer",
                "rand_seed",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "philox_rounds",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "max_t_steps": 8,
            "num_householder": 3,
            "state_dtype": "f16",
            "t_steps": 4,
            "use_qk_l2norm": True,
            "variant": "l8r4",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 1,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_5bc4ef21b6e7aefed05f",
        "kernel_symbol": "kernel_cake_gdp_5bc4ef21b6e7aefed05f",
        "launch": {
            "block": (
                128,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 27776,
            "use_pdl": False,
        },
        "library": "cake_gdp_5bc4ef21b6e7aefed05f",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "philox_rounds": "philox_rounds",
            "q": "q",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": [
            {
                "above": 0,
                "arches": ["sm_100a", "sm_103a", "sm_107a"],
                "at_most": None,
                "kind": "state_heads_between",
            },
            {
                "above": 0,
                "arches": ["sm_90a"],
                "at_most": None,
                "ctas_per_sm_above": 2.5,
                "kind": "state_heads_between",
                "rounds_at_most": 4,
            },
            {
                "above": 0,
                "arches": ["sm_90a"],
                "at_most": None,
                "ctas_per_sm_above": 4.5,
                "ctas_per_sm_at_most": 5,
                "kind": "state_heads_between",
                "rounds_at_least": 5,
            },
            {
                "above": 0,
                "arches": ["sm_90a"],
                "at_most": None,
                "ctas_per_sm_above": 2.5,
                "ctas_per_sm_at_most": 3,
                "kind": "state_heads_between",
                "rounds_at_least": 5,
                "snapshot": False,
            },
            {
                "above": 0,
                "arches": ["sm_90a"],
                "at_most": None,
                "ctas_per_sm_above": 5,
                "ctas_per_sm_at_most": 6.0,
                "kind": "state_heads_between",
                "rounds_at_least": 5,
                "snapshot": False,
            },
            {
                "above": 0,
                "arches": ["sm_90a"],
                "at_most": None,
                "ctas_per_sm_above": 6.0,
                "ctas_per_sm_at_most": 13.5,
                "kind": "state_heads_between",
                "rounds_at_least": 10,
                "snapshot": False,
            },
        ],
    },
    "cake_gdp_1c6ad03765f1bd23c1e5": {
        "arches": [
            "sm_90a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "buffer",
                "rand_seed",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "philox_rounds",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "max_t_steps": 8,
            "num_householder": 3,
            "state_dtype": "f16",
            "stochastic_forms": True,
            "t_steps": 4,
            "use_qk_l2norm": True,
            "variant": "l8r4",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 1,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_1c6ad03765f1bd23c1e5",
        "kernel_symbol": "kernel_cake_gdp_1c6ad03765f1bd23c1e5",
        "launch": {
            "block": (
                128,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 27776,
            "use_pdl": False,
        },
        "library": "cake_gdp_1c6ad03765f1bd23c1e5",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "philox_rounds": "philox_rounds",
            "q": "q",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": [
            {
                "above": 0,
                "at_most": None,
                "ctas_per_sm_above": 3,
                "ctas_per_sm_at_most": 4.5,
                "kind": "state_heads_between",
                "rounds_at_least": 5,
                "snapshot": False,
            },
            {
                "above": 0,
                "at_most": None,
                "ctas_per_sm_above": 13.5,
                "kind": "state_heads_between",
                "rounds_at_least": 5,
                "snapshot": False,
            },
            {
                "above": 0,
                "at_most": None,
                "ctas_per_sm_above": 2.5,
                "ctas_per_sm_at_most": 4.5,
                "kind": "state_heads_between",
                "rounds_at_least": 5,
                "snapshot": True,
            },
            {
                "above": 0,
                "at_most": None,
                "ctas_per_sm_above": 5,
                "kind": "state_heads_between",
                "rounds_at_least": 5,
                "snapshot": True,
            },
            {
                "above": 0,
                "at_most": None,
                "ctas_per_sm_above": 6.0,
                "ctas_per_sm_at_most": 13.5,
                "kind": "state_heads_between",
                "rounds_at_least": 5,
                "rounds_at_most": 9,
                "snapshot": False,
            },
        ],
    },
    "cake_gdp_6bb51453cd15a43da9c2": {
        "arches": [
            "sm_90a",
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "buffer",
                "rand_seed",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "philox_rounds",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "max_t_steps": 8,
            "num_householder": 3,
            "state_dtype": "f16",
            "t_steps": 3,
            "use_qk_l2norm": True,
            "variant": "l8r4",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 1,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_6bb51453cd15a43da9c2",
        "kernel_symbol": "kernel_cake_gdp_6bb51453cd15a43da9c2",
        "launch": {
            "block": (
                128,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 24960,
            "use_pdl": False,
        },
        "library": "cake_gdp_6bb51453cd15a43da9c2",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "philox_rounds": "philox_rounds",
            "q": "q",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": [
            {
                "above": 0,
                "arches": ["sm_100a", "sm_103a", "sm_107a"],
                "at_most": None,
                "kind": "state_heads_between",
            },
            {
                "above": 0,
                "arches": ["sm_90a"],
                "at_most": None,
                "ctas_per_sm_above": 2.5,
                "kind": "state_heads_between",
            },
        ],
    },
    "cake_gdp_717ce3c684b41c37e673": {
        "arches": [
            "sm_90a",
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "buffer",
                "rand_seed",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "philox_rounds",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "max_t_steps": 16,
            "num_householder": 4,
            "state_dtype": "f16",
            "t_steps": None,
            "use_qk_l2norm": True,
            "variant": "l4r4",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 1,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_717ce3c684b41c37e673",
        "kernel_symbol": "kernel_cake_gdp_717ce3c684b41c37e673",
        "launch": {
            "block": (
                64,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 74240,
            "use_pdl": False,
        },
        "library": "cake_gdp_717ce3c684b41c37e673",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "philox_rounds": "philox_rounds",
            "q": "q",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": [
            {
                "above": 0,
                "arches": ["sm_100a", "sm_103a", "sm_107a"],
                "at_most": None,
                "kind": "state_heads_between",
            },
            {
                "above": 0,
                "arches": ["sm_90a"],
                "at_most": None,
                "ctas_per_sm_above": 1.5,
                "kind": "state_heads_between",
                "rounds_at_most": 4,
            },
        ],
    },
    "cake_gdp_28ec40a9945aa59a0b8c": {
        "arches": [
            "sm_90a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "buffer",
                "rand_seed",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "philox_rounds",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "max_t_steps": 16,
            "num_householder": 4,
            "scaled_rolled": True,
            "state_dtype": "f16",
            "t_steps": None,
            "use_qk_l2norm": True,
            "variant": "l4r4",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 1,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_28ec40a9945aa59a0b8c",
        "kernel_symbol": "kernel_cake_gdp_28ec40a9945aa59a0b8c",
        "launch": {
            "block": (
                64,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 74240,
            "use_pdl": False,
        },
        "library": "cake_gdp_28ec40a9945aa59a0b8c",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "philox_rounds": "philox_rounds",
            "q": "q",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": {
            "above": 0,
            "at_most": None,
            "ctas_per_sm_above": 1.5,
            "kind": "state_heads_between",
            "rounds_at_least": 5,
        },
    },
    "cake_gdp_72b6872c98ed9abf0bdf": {
        "arches": [
            "sm_90a",
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "buffer",
                "rand_seed",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "philox_rounds",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "max_t_steps": 8,
            "num_householder": 3,
            "state_dtype": "f16",
            "t_steps": 7,
            "use_qk_l2norm": True,
            "variant": "l8r2",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 1,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_72b6872c98ed9abf0bdf",
        "kernel_symbol": "kernel_cake_gdp_72b6872c98ed9abf0bdf",
        "launch": {
            "block": (
                256,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 36352,
            "use_pdl": False,
        },
        "library": "cake_gdp_72b6872c98ed9abf0bdf",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "philox_rounds": "philox_rounds",
            "q": "q",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": [
            {
                "above": 0,
                "arches": ["sm_100a", "sm_103a", "sm_107a"],
                "at_most": None,
                "ctas_per_sm_at_most": 2,
                "kind": "state_heads_between",
            },
            {
                "above": 0,
                "arches": ["sm_90a"],
                "at_most": None,
                "ctas_per_sm_above": 0.5,
                "ctas_per_sm_at_most": 1,
                "kind": "state_heads_between",
            },
            {
                "above": 0,
                "arches": ["sm_90a"],
                "at_most": None,
                "ctas_per_sm_above": 1.5,
                "ctas_per_sm_at_most": 2,
                "kind": "state_heads_between",
            },
        ],
    },
    "cake_gdp_78fc9caafee16e2af047": {
        "arches": [
            "sm_90a",
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "max_t_steps": 16,
            "num_householder": 1,
            "t_steps": None,
            "use_qk_l2norm": True,
            "variant": "l4r4",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 1,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_78fc9caafee16e2af047",
        "kernel_symbol": "kernel_cake_gdp_78fc9caafee16e2af047",
        "launch": {
            "block": (
                64,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 20736,
            "use_pdl": False,
        },
        "library": "cake_gdp_78fc9caafee16e2af047",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "q": "q",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": None,
    },
    "cake_gdp_7e4385817ba59915bc61": {
        "arches": [
            "sm_90a",
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "buffer",
                "rand_seed",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "philox_rounds",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "max_t_steps": 8,
            "num_householder": 3,
            "state_dtype": "f16",
            "t_steps": 8,
            "use_qk_l2norm": True,
            "variant": "l8r2",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 1,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_7e4385817ba59915bc61",
        "kernel_symbol": "kernel_cake_gdp_7e4385817ba59915bc61",
        "launch": {
            "block": (
                256,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 39168,
            "use_pdl": False,
        },
        "library": "cake_gdp_7e4385817ba59915bc61",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "philox_rounds": "philox_rounds",
            "q": "q",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": [
            {
                "above": 0,
                "arches": ["sm_100a", "sm_103a", "sm_107a"],
                "at_most": None,
                "ctas_per_sm_at_most": 2,
                "kind": "state_heads_between",
            },
            {
                "above": 0,
                "arches": ["sm_90a"],
                "at_most": None,
                "ctas_per_sm_above": 0.5,
                "ctas_per_sm_at_most": 1,
                "kind": "state_heads_between",
                "rounds_at_most": 4,
            },
            {
                "above": 0,
                "arches": ["sm_90a"],
                "at_most": None,
                "ctas_per_sm_above": 1.5,
                "ctas_per_sm_at_most": 2,
                "kind": "state_heads_between",
            },
        ],
    },
    "cake_gdp_874cd0d41f13ca97e6b4": {
        "arches": [
            "sm_90a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "buffer",
                "rand_seed",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "philox_rounds",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "max_t_steps": 8,
            "num_householder": 3,
            "state_dtype": "f16",
            "stochastic_forms": True,
            "t_steps": 8,
            "use_qk_l2norm": True,
            "variant": "l8r2",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 1,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_874cd0d41f13ca97e6b4",
        "kernel_symbol": "kernel_cake_gdp_874cd0d41f13ca97e6b4",
        "launch": {
            "block": (
                256,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 39168,
            "use_pdl": False,
        },
        "library": "cake_gdp_874cd0d41f13ca97e6b4",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "philox_rounds": "philox_rounds",
            "q": "q",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": {
            "above": 0,
            "at_most": None,
            "ctas_per_sm_above": 0.5,
            "ctas_per_sm_at_most": 1,
            "kind": "state_heads_between",
            "rounds_at_least": 5,
        },
    },
    "cake_gdp_8e26e2c2d0cb0a7fbee9": {
        "arches": [
            "sm_90a",
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "buffer",
                "rand_seed",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "philox_rounds",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "max_t_steps": 8,
            "num_householder": 3,
            "state_dtype": "f16",
            "t_steps": 16,
            "use_qk_l2norm": True,
            "variant": "l8r2",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 1,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_8e26e2c2d0cb0a7fbee9",
        "kernel_symbol": "kernel_cake_gdp_8e26e2c2d0cb0a7fbee9",
        "launch": {
            "block": (
                256,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 61824,
            "use_pdl": False,
        },
        "library": "cake_gdp_8e26e2c2d0cb0a7fbee9",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "philox_rounds": "philox_rounds",
            "q": "q",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": [
            {
                "above": 0,
                "arches": ["sm_100a", "sm_103a", "sm_107a"],
                "at_most": None,
                "ctas_per_sm_at_most": 2,
                "kind": "state_heads_between",
            },
            {
                "above": 0,
                "arches": ["sm_90a"],
                "at_most": None,
                "ctas_per_sm_above": 0.5,
                "ctas_per_sm_at_most": 1,
                "kind": "state_heads_between",
            },
        ],
    },
    "cake_gdp_8f4ad44e524af3f3cbb9": {
        "arches": [
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "buffer",
                "rand_seed",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "philox_rounds",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "max_t_steps": 8,
            "num_householder": 3,
            "state_dtype": "f16",
            "t_steps": 1,
            "use_qk_l2norm": True,
            "variant": "l8r4p",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 1,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_8f4ad44e524af3f3cbb9",
        "kernel_symbol": "kernel_cake_gdp_8f4ad44e524af3f3cbb9",
        "launch": {
            "block": (
                128,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 2944,
            "use_pdl": False,
        },
        "library": "cake_gdp_8f4ad44e524af3f3cbb9",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "philox_rounds": "philox_rounds",
            "q": "q",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": {
            "above": 160,
            "at_most": None,
            "ctas_per_sm_at_most": 4,
            "kind": "state_heads_between",
        },
    },
    "cake_gdp_9bfd49d6bbbb3d849f30": {
        "arches": [
            "sm_90a",
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "buffer",
                "rand_seed",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "philox_rounds",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "max_t_steps": 8,
            "num_householder": 3,
            "state_dtype": "f16",
            "t_steps": 6,
            "use_qk_l2norm": True,
            "variant": "l8r2",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 1,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_9bfd49d6bbbb3d849f30",
        "kernel_symbol": "kernel_cake_gdp_9bfd49d6bbbb3d849f30",
        "launch": {
            "block": (
                256,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 33536,
            "use_pdl": False,
        },
        "library": "cake_gdp_9bfd49d6bbbb3d849f30",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "philox_rounds": "philox_rounds",
            "q": "q",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": [
            {
                "above": 0,
                "arches": ["sm_100a", "sm_103a", "sm_107a"],
                "at_most": None,
                "ctas_per_sm_at_most": 2,
                "kind": "state_heads_between",
            },
            {
                "above": 0,
                "arches": ["sm_90a"],
                "at_most": None,
                "ctas_per_sm_above": 0.5,
                "ctas_per_sm_at_most": 1,
                "kind": "state_heads_between",
            },
            {
                "above": 0,
                "arches": ["sm_90a"],
                "at_most": None,
                "ctas_per_sm_above": 1.5,
                "ctas_per_sm_at_most": 2,
                "kind": "state_heads_between",
            },
        ],
    },
    "cake_gdp_a226c899893599e679a3": {
        "arches": [
            "sm_90a",
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "max_t_steps": 8,
            "num_householder": 3,
            "t_steps": 6,
            "use_qk_l2norm": True,
            "variant": "l8r4",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 1,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_a226c899893599e679a3",
        "kernel_symbol": "kernel_cake_gdp_a226c899893599e679a3",
        "launch": {
            "block": (
                128,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 17152,
            "use_pdl": False,
        },
        "library": "cake_gdp_a226c899893599e679a3",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "q": "q",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": {
            "above": 0,
            "at_most": None,
            "ctas_per_sm_above": 2,
            "kind": "state_heads_between",
        },
    },
    "cake_gdp_11085a9519b214993653": {
        "arches": [
            "sm_90a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "buffer",
                "rand_seed",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "philox_rounds",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "arch": "sm_90a",
            "max_t_steps": 8,
            "num_householder": 3,
            "state_dtype": "f16",
            "t_steps": 6,
            "use_qk_l2norm": True,
            "variant": "l8r4",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 1,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_11085a9519b214993653",
        "kernel_symbol": "kernel_cake_gdp_11085a9519b214993653",
        "launch": {
            "block": (
                128,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 17152,
            "use_pdl": False,
        },
        "library": "cake_gdp_11085a9519b214993653",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "philox_rounds": "philox_rounds",
            "q": "q",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": [
            {
                "above": 0,
                "at_most": None,
                "ctas_per_sm_above": 2,
                "kind": "state_heads_between",
                "rounds_at_most": 4,
            },
            {
                "above": 0,
                "at_most": None,
                "ctas_per_sm_above": 4.5,
                "ctas_per_sm_at_most": 6.0,
                "kind": "state_heads_between",
                "rounds_at_least": 5,
                "snapshot": False,
            },
        ],
    },
    "cake_gdp_ae622f0721e58badd635": {
        "arches": [
            "sm_90a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "buffer",
                "rand_seed",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "philox_rounds",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "max_t_steps": 8,
            "num_householder": 3,
            "state_dtype": "f16",
            "stochastic_forms": True,
            "t_steps": 6,
            "use_qk_l2norm": True,
            "variant": "l8r4",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 1,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_ae622f0721e58badd635",
        "kernel_symbol": "kernel_cake_gdp_ae622f0721e58badd635",
        "launch": {
            "block": (
                128,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 17152,
            "use_pdl": False,
        },
        "library": "cake_gdp_ae622f0721e58badd635",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "philox_rounds": "philox_rounds",
            "q": "q",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": [
            {
                "above": 0,
                "at_most": None,
                "ctas_per_sm_above": 2,
                "ctas_per_sm_at_most": 4.5,
                "kind": "state_heads_between",
                "rounds_at_least": 5,
                "snapshot": False,
            },
        ],
    },
    "cake_gdp_8aabe827188edf904960": {
        "arches": [
            "sm_90a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "buffer",
                "rand_seed",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "philox_rounds",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "max_t_steps": 8,
            "num_householder": 3,
            "snapshot_noise": True,
            "state_dtype": "f16",
            "t_steps": 6,
            "use_qk_l2norm": True,
            "variant": "l8r4",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 1,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_8aabe827188edf904960",
        "kernel_symbol": "kernel_cake_gdp_8aabe827188edf904960",
        "launch": {
            "block": (
                128,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 33536,
            "use_pdl": False,
        },
        "library": "cake_gdp_8aabe827188edf904960",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "philox_rounds": "philox_rounds",
            "q": "q",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": {
            "above": 0,
            "at_most": None,
            "ctas_per_sm_above": 2,
            "kind": "state_heads_between",
            "rounds_at_least": 5,
            "snapshot": True,
        },
    },
    "cake_gdp_3c2def0bd51218107043": {
        "arches": [
            "sm_90a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "buffer",
                "rand_seed",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "philox_rounds",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "max_t_steps": 8,
            "num_householder": 3,
            "owner_band": True,
            "state_dtype": "f16",
            "t_steps": 6,
            "use_qk_l2norm": True,
            "variant": "l8r4",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 1,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_3c2def0bd51218107043",
        "kernel_symbol": "kernel_cake_gdp_3c2def0bd51218107043",
        "launch": {
            "block": (
                128,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 17152,
            "use_pdl": False,
        },
        "library": "cake_gdp_3c2def0bd51218107043",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "philox_rounds": "philox_rounds",
            "q": "q",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": [
            {
                "above": 0,
                "at_most": None,
                "ctas_per_sm_above": 6.0,
                "ctas_per_sm_at_most": 19.0,
                "kind": "state_heads_between",
                "rounds_at_least": 5,
                "snapshot": False,
            },
        ],
    },
    "cake_gdp_0b1f1ac52e0fc7952612": {
        "arches": [
            "sm_90a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "buffer",
                "rand_seed",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "philox_rounds",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "lane_draws": True,
            "max_t_steps": 8,
            "num_householder": 3,
            "owner_band": True,
            "state_dtype": "f16",
            "t_steps": 6,
            "use_qk_l2norm": True,
            "variant": "l8r4",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 1,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_0b1f1ac52e0fc7952612",
        "kernel_symbol": "kernel_cake_gdp_0b1f1ac52e0fc7952612",
        "launch": {
            "block": (
                128,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 17152,
            "use_pdl": False,
        },
        "library": "cake_gdp_0b1f1ac52e0fc7952612",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "philox_rounds": "philox_rounds",
            "q": "q",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": [
            {
                "above": 0,
                "at_most": None,
                "ctas_per_sm_above": 19.0,
                "kind": "state_heads_between",
                "rounds_at_least": 5,
                "snapshot": False,
            },
        ],
    },
    "cake_gdp_b047f2f1a20630e6f36b": {
        "arches": [
            "sm_90a",
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "buffer",
                "rand_seed",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "philox_rounds",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "max_t_steps": 8,
            "num_householder": 3,
            "snapshot_noise": True,
            "state_dtype": "f16",
            "t_steps": 16,
            "use_qk_l2norm": True,
            "variant": "l8r4",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 1,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_b047f2f1a20630e6f36b",
        "kernel_symbol": "kernel_cake_gdp_b047f2f1a20630e6f36b",
        "launch": {
            "block": (
                128,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 61824,
            "use_pdl": False,
        },
        "library": "cake_gdp_b047f2f1a20630e6f36b",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "philox_rounds": "philox_rounds",
            "q": "q",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": [
            {
                "above": 0,
                "arches": ["sm_100a", "sm_103a", "sm_107a"],
                "at_most": None,
                "ctas_per_sm_above": 2,
                "kind": "state_heads_between",
                "rounds_at_least": 5,
                "snapshot": True,
            },
            {
                "above": 0,
                "arches": ["sm_90a"],
                "at_most": None,
                "ctas_per_sm_above": 1.5,
                "kind": "state_heads_between",
                "rounds_at_least": 5,
                "snapshot": True,
            },
        ],
    },
    "cake_gdp_b81854850bf4b769295c": {
        "arches": [
            "sm_90a",
        ],
        "arg_plan": [
            [
                "buffer",
                "Q",
            ],
            [
                "buffer",
                "K",
            ],
            [
                "buffer",
                "V",
            ],
            [
                "buffer",
                "O",
            ],
            [
                "buffer",
                "gate",
            ],
            [
                "buffer",
                "beta",
            ],
            [
                "buffer",
                "cu_seqlens",
            ],
            [
                "buffer",
                "state_indices",
            ],
            [
                "buffer",
                "output_slot_indices",
            ],
            [
                "buffer",
                "initial_state",
            ],
            [
                "buffer",
                "output_state",
            ],
            [
                "buffer",
                "tensormap_workspace",
            ],
            [
                "parameter",
                "initial_state_stride_slot",
            ],
            [
                "parameter",
                "output_state_stride_slot",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "num_seqs",
            ],
            [
                "parameter",
                "total_tokens",
            ],
            [
                "parameter",
                "num_heads",
            ],
            [
                "parameter",
                "num_householder",
            ],
            [
                "parameter",
                "total_tiles",
            ],
            [
                "parameter",
                "metadata_i64_mask",
            ],
            [
                "buffer",
                "ainv_workspace",
            ],
            [
                "parameter",
                "ainv_chunk_stride",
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
        "body": "prefill_sm90",
        "build": {
            "debug_trace": False,
            "desc_iter": False,
            "exact_diag": True,
            "inverse": "blk32",
            "io_dtype": "bf16",
            "l_tile": None,
            "mask_fast": False,
            "o_store": "st_global",
            "segment_pass": False,
            "solve_ablate": False,
            "solve_block": 4,
            "solve_ilp": 1,
            "solve_overlap": True,
            "solve_prefetch": 0,
            "split_decay": True,
            "split_items": True,
            "split_state": None,
            "split_w": None,
            "store_final_state": True,
            "unit_beta": False,
            "unit_gates": False,
            "use_initial_state": True,
            "use_state_indices": True,
            "wait_hint": None,
        },
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
        },
        "kernel": "cake_gdp_b81854850bf4b769295c",
        "kernel_symbol": "kernel_cake_gdp_b81854850bf4b769295c",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 226432,
            "use_pdl": False,
        },
        "library": "cake_gdp_b81854850bf4b769295c",
        "logical": {
            "K": "k",
            "O": "o",
            "Q": "q",
            "V": "v",
            "ainv_chunk_stride": "ainv_chunk_stride",
            "ainv_workspace": "ainv_workspace",
            "beta": "beta",
            "cu_seqlens": "cu_seqlens",
            "gate": "gate",
            "initial_state": "initial_state",
            "initial_state_stride_slot": "initial_state_stride_slot",
            "metadata_i64_mask": "metadata_i64_mask",
            "num_heads": "num_heads",
            "num_householder": "num_householder",
            "num_seqs": "num_seqs",
            "output_slot_indices": "output_slot_indices",
            "output_state": "output_state",
            "output_state_stride_slot": "output_state_stride_slot",
            "scale": "scale",
            "state_indices": "state_indices",
            "tensormap_workspace": "tensormap_workspace",
            "total_tiles": "total_tiles",
            "total_tokens": "total_tokens",
        },
        "role": "prefill",
        "select_rule": {
            "kind": "prefill_flags",
            "segment_pass": False,
            "split_items": True,
            "store_final_state": True,
            "unit_beta": False,
            "unit_gates": False,
            "use_initial_state": True,
            "use_state_indices": True,
        },
    },
    "cake_gdp_aa7f7810c60fe76c14a6": {
        "arches": [
            "sm_90a",
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "buffer",
                "rand_seed",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "philox_rounds",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "max_t_steps": 16,
            "num_householder": 2,
            "state_dtype": "f16",
            "t_steps": None,
            "use_qk_l2norm": True,
            "variant": "l4r4",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 1,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_aa7f7810c60fe76c14a6",
        "kernel_symbol": "kernel_cake_gdp_aa7f7810c60fe76c14a6",
        "launch": {
            "block": (
                64,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 49536,
            "use_pdl": False,
        },
        "library": "cake_gdp_aa7f7810c60fe76c14a6",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "philox_rounds": "philox_rounds",
            "q": "q",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": [
            {
                "above": 0,
                "arches": ["sm_100a", "sm_103a", "sm_107a"],
                "at_most": None,
                "kind": "state_heads_between",
            },
            {
                "above": 0,
                "arches": ["sm_90a"],
                "at_most": None,
                "ctas_per_sm_above": 2.5,
                "kind": "state_heads_between",
            },
        ],
    },
    "cake_gdp_baca2c2d21cf59fc2d3c": {
        "arches": [
            "sm_90a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "max_t_steps": 8,
            "num_householder": 3,
            "t_steps": 4,
            "use_qk_l2norm": True,
            "variant": "l4r2",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 1,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_baca2c2d21cf59fc2d3c",
        "kernel_symbol": "kernel_cake_gdp_baca2c2d21cf59fc2d3c",
        "launch": {
            "block": (
                128,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 11392,
            "use_pdl": False,
        },
        "library": "cake_gdp_baca2c2d21cf59fc2d3c",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "q": "q",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": {
            "above": 0,
            "at_most": None,
            "ctas_per_sm_at_most": 1,
            "kind": "state_heads_between",
        },
    },
    "cake_gdp_b245506c43aed8c3e6b4": {
        "arches": [
            "sm_90a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "buffer",
                "rand_seed",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "philox_rounds",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "max_t_steps": 8,
            "num_householder": 3,
            "state_dtype": "f16",
            "t_steps": 4,
            "use_qk_l2norm": True,
            "variant": "l4r2",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 1,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_b245506c43aed8c3e6b4",
        "kernel_symbol": "kernel_cake_gdp_b245506c43aed8c3e6b4",
        "launch": {
            "block": (
                128,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 11392,
            "use_pdl": False,
        },
        "library": "cake_gdp_b245506c43aed8c3e6b4",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "philox_rounds": "philox_rounds",
            "q": "q",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": {
            "above": 0,
            "at_most": None,
            "ctas_per_sm_above": 0.5,
            "ctas_per_sm_at_most": 1,
            "kind": "state_heads_between",
            "rounds_at_most": 4,
        },
    },
    "cake_gdp_bb55d7d5e4db0d95acce": {
        "arches": [
            "sm_90a",
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "buffer",
                "rand_seed",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "philox_rounds",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "max_t_steps": 8,
            "num_householder": 3,
            "state_dtype": "f16",
            "t_steps": 8,
            "use_qk_l2norm": True,
            "variant": "l8r4",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 1,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_bb55d7d5e4db0d95acce",
        "kernel_symbol": "kernel_cake_gdp_bb55d7d5e4db0d95acce",
        "launch": {
            "block": (
                128,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 39168,
            "use_pdl": False,
        },
        "library": "cake_gdp_bb55d7d5e4db0d95acce",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "philox_rounds": "philox_rounds",
            "q": "q",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": [
            {
                "above": 0,
                "arches": ["sm_100a", "sm_103a", "sm_107a"],
                "at_most": None,
                "ctas_per_sm_above": 2,
                "kind": "state_heads_between",
            },
            {
                "above": 0,
                "arches": ["sm_90a"],
                "at_most": None,
                "ctas_per_sm_above": 2,
                "kind": "state_heads_between",
                "rounds_at_most": 4,
            },
            {
                "above": 0,
                "arches": ["sm_90a"],
                "at_most": None,
                "ctas_per_sm_above": 4.5,
                "ctas_per_sm_at_most": 5,
                "kind": "state_heads_between",
                "rounds_at_least": 5,
            },
        ],
    },
    "cake_gdp_6460d305a7436a5eda12": {
        "arches": [
            "sm_90a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "buffer",
                "rand_seed",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "philox_rounds",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "max_t_steps": 8,
            "num_householder": 3,
            "state_dtype": "f16",
            "stochastic_forms": True,
            "t_steps": 8,
            "use_qk_l2norm": True,
            "variant": "l8r4",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 1,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_6460d305a7436a5eda12",
        "kernel_symbol": "kernel_cake_gdp_6460d305a7436a5eda12",
        "launch": {
            "block": (
                128,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 39168,
            "use_pdl": False,
        },
        "library": "cake_gdp_6460d305a7436a5eda12",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "philox_rounds": "philox_rounds",
            "q": "q",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": [
            {
                "above": 0,
                "at_most": None,
                "ctas_per_sm_above": 2,
                "ctas_per_sm_at_most": 4.5,
                "kind": "state_heads_between",
                "rounds_at_least": 5,
            },
            {
                "above": 0,
                "at_most": None,
                "ctas_per_sm_above": 5,
                "ctas_per_sm_at_most": 9.5,
                "kind": "state_heads_between",
                "rounds_at_least": 5,
            },
            {
                "above": 0,
                "at_most": None,
                "ctas_per_sm_above": 9.5,
                "kind": "state_heads_between",
                "rounds_at_least": 5,
                "snapshot": True,
            },
        ],
    },
    "cake_gdp_9a2185b028945a2e23ba": {
        "arches": [
            "sm_90a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "buffer",
                "rand_seed",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "philox_rounds",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "lane_draws": True,
            "max_t_steps": 8,
            "num_householder": 3,
            "owner_band": True,
            "state_dtype": "f16",
            "t_steps": 8,
            "use_qk_l2norm": True,
            "variant": "l8r4",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 1,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_9a2185b028945a2e23ba",
        "kernel_symbol": "kernel_cake_gdp_9a2185b028945a2e23ba",
        "launch": {
            "block": (
                128,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 22784,
            "use_pdl": False,
        },
        "library": "cake_gdp_9a2185b028945a2e23ba",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "philox_rounds": "philox_rounds",
            "q": "q",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": {
            "above": 0,
            "at_most": None,
            "ctas_per_sm_above": 9.5,
            "kind": "state_heads_between",
            "rounds_at_least": 5,
            "snapshot": False,
        },
    },
    "cake_gdp_bc76e12e0c247b44a27d": {
        "arches": [
            "sm_90a",
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "buffer",
                "rand_seed",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "philox_rounds",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "max_t_steps": 8,
            "num_householder": 3,
            "state_dtype": "f16",
            "t_steps": 7,
            "use_qk_l2norm": True,
            "variant": "l8r4",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 1,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_bc76e12e0c247b44a27d",
        "kernel_symbol": "kernel_cake_gdp_bc76e12e0c247b44a27d",
        "launch": {
            "block": (
                128,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 36352,
            "use_pdl": False,
        },
        "library": "cake_gdp_bc76e12e0c247b44a27d",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "philox_rounds": "philox_rounds",
            "q": "q",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": [
            {
                "above": 0,
                "arches": ["sm_100a", "sm_103a", "sm_107a"],
                "at_most": None,
                "ctas_per_sm_above": 2,
                "kind": "state_heads_between",
            },
            {
                "above": 0,
                "arches": ["sm_90a"],
                "at_most": None,
                "ctas_per_sm_above": 2,
                "ctas_per_sm_at_most": 24.0,
                "kind": "state_heads_between",
            },
            {
                "above": 0,
                "arches": ["sm_90a"],
                "at_most": None,
                "ctas_per_sm_above": 24.0,
                "kind": "state_heads_between",
                "rounds_at_most": 4,
            },
            {
                "above": 0,
                "arches": ["sm_90a"],
                "at_most": None,
                "ctas_per_sm_above": 24.0,
                "kind": "state_heads_between",
                "rounds_at_least": 5,
                "snapshot": True,
            },
        ],
    },
    "cake_gdp_65488f33c4ca2d8d92b6": {
        "arches": [
            "sm_90a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "buffer",
                "rand_seed",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "philox_rounds",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "lane_draws": True,
            "max_t_steps": 8,
            "num_householder": 3,
            "owner_band": True,
            "state_dtype": "f16",
            "t_steps": 7,
            "use_qk_l2norm": True,
            "variant": "l8r4",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 1,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_65488f33c4ca2d8d92b6",
        "kernel_symbol": "kernel_cake_gdp_65488f33c4ca2d8d92b6",
        "launch": {
            "block": (
                128,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 19968,
            "use_pdl": False,
        },
        "library": "cake_gdp_65488f33c4ca2d8d92b6",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "philox_rounds": "philox_rounds",
            "q": "q",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": {
            "above": 0,
            "at_most": None,
            "ctas_per_sm_above": 24.0,
            "kind": "state_heads_between",
            "rounds_at_least": 5,
            "snapshot": False,
        },
    },
    "cake_gdp_c3cf32174475946d9c35": {
        "arches": [
            "sm_90a",
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "buffer",
                "rand_seed",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "philox_rounds",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "max_t_steps": 8,
            "num_householder": 3,
            "state_dtype": "f16",
            "t_steps": 2,
            "use_qk_l2norm": True,
            "variant": "l8r4",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 1,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_c3cf32174475946d9c35",
        "kernel_symbol": "kernel_cake_gdp_c3cf32174475946d9c35",
        "launch": {
            "block": (
                128,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 22144,
            "use_pdl": False,
        },
        "library": "cake_gdp_c3cf32174475946d9c35",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "philox_rounds": "philox_rounds",
            "q": "q",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": [
            {
                "above": 0,
                "arches": ["sm_100a", "sm_103a", "sm_107a"],
                "at_most": None,
                "kind": "state_heads_between",
            },
            {
                "above": 0,
                "arches": ["sm_90a"],
                "at_most": None,
                "ctas_per_sm_above": 2,
                "kind": "state_heads_between",
            },
        ],
    },
    "cake_gdp_c51f69d9ac126bbaab36": {
        "arches": [
            "sm_90a",
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "max_t_steps": 8,
            "num_householder": 3,
            "t_steps": 16,
            "use_qk_l2norm": True,
            "variant": "l8r4",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 1,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_c51f69d9ac126bbaab36",
        "kernel_symbol": "kernel_cake_gdp_c51f69d9ac126bbaab36",
        "launch": {
            "block": (
                128,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 45440,
            "use_pdl": False,
        },
        "library": "cake_gdp_c51f69d9ac126bbaab36",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "q": "q",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": [
            {
                "above": 0,
                "arches": [
                    "sm_100a",
                    "sm_103a",
                    "sm_107a",
                ],
                "at_most": None,
                "ctas_per_sm_above": 2,
                "kind": "state_heads_between",
            },
            {
                "above": 0,
                "arches": [
                    "sm_90a",
                ],
                "at_most": None,
                "ctas_per_sm_above": 1,
                "kind": "state_heads_between",
            },
        ],
    },
    "cake_gdp_c8580552e73f2264f8eb": {
        "arches": [
            "sm_90a",
        ],
        "arg_plan": [
            [
                "buffer",
                "Q",
            ],
            [
                "buffer",
                "K",
            ],
            [
                "buffer",
                "V",
            ],
            [
                "buffer",
                "O",
            ],
            [
                "buffer",
                "gate",
            ],
            [
                "buffer",
                "beta",
            ],
            [
                "buffer",
                "cu_seqlens",
            ],
            [
                "buffer",
                "state_indices",
            ],
            [
                "buffer",
                "output_slot_indices",
            ],
            [
                "buffer",
                "initial_state",
            ],
            [
                "buffer",
                "output_state",
            ],
            [
                "buffer",
                "tensormap_workspace",
            ],
            [
                "parameter",
                "initial_state_stride_slot",
            ],
            [
                "parameter",
                "output_state_stride_slot",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "num_seqs",
            ],
            [
                "parameter",
                "total_tokens",
            ],
            [
                "parameter",
                "num_heads",
            ],
            [
                "parameter",
                "num_householder",
            ],
            [
                "parameter",
                "total_tiles",
            ],
            [
                "parameter",
                "metadata_i64_mask",
            ],
            [
                "buffer",
                "ainv_workspace",
            ],
            [
                "parameter",
                "ainv_chunk_stride",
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
        "body": "prefill_sm90",
        "build": {
            "debug_trace": False,
            "desc_iter": False,
            "exact_diag": True,
            "inverse": "blk32",
            "io_dtype": "bf16",
            "l_tile": None,
            "mask_fast": False,
            "o_store": "st_global",
            "segment_pass": False,
            "solve_ablate": False,
            "solve_block": 4,
            "solve_ilp": 1,
            "solve_overlap": True,
            "solve_prefetch": 0,
            "split_decay": True,
            "split_items": False,
            "split_state": None,
            "split_w": None,
            "store_final_state": True,
            "unit_beta": False,
            "unit_gates": True,
            "use_initial_state": False,
            "use_state_indices": False,
            "wait_hint": None,
        },
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
        },
        "kernel": "cake_gdp_c8580552e73f2264f8eb",
        "kernel_symbol": "kernel_cake_gdp_c8580552e73f2264f8eb",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 226304,
            "use_pdl": False,
        },
        "library": "cake_gdp_c8580552e73f2264f8eb",
        "logical": {
            "K": "k",
            "O": "o",
            "Q": "q",
            "V": "v",
            "ainv_chunk_stride": "ainv_chunk_stride",
            "ainv_workspace": "ainv_workspace",
            "beta": "beta",
            "cu_seqlens": "cu_seqlens",
            "gate": "gate",
            "initial_state": "initial_state",
            "initial_state_stride_slot": "initial_state_stride_slot",
            "metadata_i64_mask": "metadata_i64_mask",
            "num_heads": "num_heads",
            "num_householder": "num_householder",
            "num_seqs": "num_seqs",
            "output_slot_indices": "output_slot_indices",
            "output_state": "output_state",
            "output_state_stride_slot": "output_state_stride_slot",
            "scale": "scale",
            "state_indices": "state_indices",
            "tensormap_workspace": "tensormap_workspace",
            "total_tiles": "total_tiles",
            "total_tokens": "total_tokens",
        },
        "role": "prefill",
        "select_rule": {
            "kind": "prefill_flags",
            "segment_pass": False,
            "store_final_state": True,
            "unit_beta": False,
            "unit_gates": True,
            "use_initial_state": False,
            "use_state_indices": False,
        },
    },
    "cake_gdp_cbb122ec06d8e7bfbdab": {
        "arches": [
            "sm_90a",
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "buffer",
                "rand_seed",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "philox_rounds",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "max_t_steps": 8,
            "num_householder": 3,
            "state_dtype": "f16",
            "t_steps": 5,
            "use_qk_l2norm": True,
            "variant": "l8r4",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 1,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_cbb122ec06d8e7bfbdab",
        "kernel_symbol": "kernel_cake_gdp_cbb122ec06d8e7bfbdab",
        "launch": {
            "block": (
                128,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 30720,
            "use_pdl": False,
        },
        "library": "cake_gdp_cbb122ec06d8e7bfbdab",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "philox_rounds": "philox_rounds",
            "q": "q",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": [
            {
                "above": 0,
                "arches": ["sm_100a", "sm_103a", "sm_107a"],
                "at_most": None,
                "ctas_per_sm_above": 2,
                "kind": "state_heads_between",
            },
            {
                "above": 0,
                "arches": ["sm_90a"],
                "at_most": None,
                "ctas_per_sm_above": 2.5,
                "kind": "state_heads_between",
            },
        ],
    },
    "cake_gdp_dbd09ba202e904a29148": {
        "arches": [
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "buffer",
                "rand_seed",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "philox_rounds",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "splitv",
        "build": {
            "max_t_steps": 8,
            "num_householder": 3,
            "state_dtype": "f16",
            "t_steps": 1,
            "use_qk_l2norm": True,
            "variant": "splitv8_tile8",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 8,
            "kind": "state_heads",
            "tile_v": 8,
        },
        "kernel": "cake_gdp_dbd09ba202e904a29148",
        "kernel_symbol": "kernel_cake_gdp_dbd09ba202e904a29148",
        "launch": {
            "block": (
                128,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 2304,
            "use_pdl": False,
        },
        "library": "cake_gdp_dbd09ba202e904a29148",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "philox_rounds": "philox_rounds",
            "q": "q",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": {
            "above": 0,
            "at_most": 160,
            "kind": "state_heads_between",
            "rounds_at_most": 4,
        },
    },
    "cake_gdp_e1047159db983943d97b": {
        "arches": [
            "sm_90a",
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "buffer",
                "rand_seed",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "philox_rounds",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "max_t_steps": 8,
            "num_householder": 3,
            "state_dtype": "f16",
            "t_steps": 1,
            "use_qk_l2norm": True,
            "variant": "l8r4",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 1,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_e1047159db983943d97b",
        "kernel_symbol": "kernel_cake_gdp_e1047159db983943d97b",
        "launch": {
            "block": (
                128,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 2944,
            "use_pdl": False,
        },
        "library": "cake_gdp_e1047159db983943d97b",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "philox_rounds": "philox_rounds",
            "q": "q",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": [
            {
                "above": 160,
                "arches": ["sm_100a", "sm_103a", "sm_107a"],
                "at_most": None,
                "ctas_per_sm_above": 4,
                "ctas_per_sm_at_most": 64,
                "kind": "state_heads_between",
            },
            {
                "above": 160,
                "arches": ["sm_90a"],
                "at_most": None,
                "kind": "state_heads_between",
            },
        ],
    },
    "cake_gdp_e156ee45668b2455e46d": {
        "arches": [
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "max_t_steps": 8,
            "num_householder": 3,
            "t_steps": 1,
            "use_qk_l2norm": True,
            "variant": "l8r4p",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 1,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_e156ee45668b2455e46d",
        "kernel_symbol": "kernel_cake_gdp_e156ee45668b2455e46d",
        "launch": {
            "block": (
                128,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 2944,
            "use_pdl": False,
        },
        "library": "cake_gdp_e156ee45668b2455e46d",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "q": "q",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": {
            "above": 160,
            "at_most": None,
            "ctas_per_sm_at_most": 4,
            "kind": "state_heads_between",
        },
    },
    "cake_gdp_e3643cae4c9fe94f434c": {
        "arches": [
            "sm_90a",
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "max_t_steps": 8,
            "num_householder": 3,
            "t_steps": 2,
            "use_qk_l2norm": True,
            "variant": "l8r4",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 1,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_e3643cae4c9fe94f434c",
        "kernel_symbol": "kernel_cake_gdp_e3643cae4c9fe94f434c",
        "launch": {
            "block": (
                128,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 5760,
            "use_pdl": False,
        },
        "library": "cake_gdp_e3643cae4c9fe94f434c",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "q": "q",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": {
            "above": 0,
            "at_most": None,
            "kind": "state_heads_between",
        },
    },
    "cake_gdp_ee0cdd5d391a7f594356": {
        "arches": [
            "sm_90a",
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "buffer",
                "rand_seed",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "philox_rounds",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "max_t_steps": 8,
            "num_householder": 3,
            "state_dtype": "f16",
            "t_steps": 5,
            "use_qk_l2norm": True,
            "variant": "l8r2",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 1,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_ee0cdd5d391a7f594356",
        "kernel_symbol": "kernel_cake_gdp_ee0cdd5d391a7f594356",
        "launch": {
            "block": (
                256,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 30720,
            "use_pdl": False,
        },
        "library": "cake_gdp_ee0cdd5d391a7f594356",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "philox_rounds": "philox_rounds",
            "q": "q",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": [
            {
                "above": 0,
                "arches": ["sm_100a", "sm_103a", "sm_107a"],
                "at_most": None,
                "ctas_per_sm_at_most": 2,
                "kind": "state_heads_between",
            },
            {
                "above": 0,
                "arches": ["sm_90a"],
                "at_most": None,
                "ctas_per_sm_at_most": 0.5,
                "kind": "state_heads_between",
                "rounds_at_most": 4,
            },
            {
                "above": 0,
                "arches": ["sm_90a"],
                "at_most": None,
                "ctas_per_sm_above": 0.5,
                "ctas_per_sm_at_most": 1,
                "kind": "state_heads_between",
                "rounds_at_most": 4,
            },
            {
                "above": 0,
                "arches": ["sm_90a"],
                "at_most": None,
                "ctas_per_sm_above": 0.5,
                "ctas_per_sm_at_most": 1,
                "kind": "state_heads_between",
                "rounds_at_least": 5,
                "snapshot": True,
            },
            {
                "above": 0,
                "arches": ["sm_90a"],
                "at_most": None,
                "ctas_per_sm_above": 1.5,
                "ctas_per_sm_at_most": 2,
                "kind": "state_heads_between",
            },
        ],
    },
    "cake_gdp_04f3afb0aadb604df670": {
        "arches": [
            "sm_90a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "buffer",
                "rand_seed",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "philox_rounds",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "lane_draws": True,
            "max_t_steps": 8,
            "num_householder": 3,
            "owner_band": True,
            "state_dtype": "f16",
            "t_steps": 5,
            "use_qk_l2norm": True,
            "variant": "l8r2",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 1,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_04f3afb0aadb604df670",
        "kernel_symbol": "kernel_cake_gdp_04f3afb0aadb604df670",
        "launch": {
            "block": (
                256,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 14336,
            "use_pdl": False,
        },
        "library": "cake_gdp_04f3afb0aadb604df670",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "philox_rounds": "philox_rounds",
            "q": "q",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": {
            "above": 0,
            "at_most": None,
            "ctas_per_sm_above": 0.5,
            "ctas_per_sm_at_most": 1.0,
            "kind": "state_heads_between",
            "rounds_at_least": 5,
            "snapshot": False,
        },
    },
    "cake_gdp_efdf403e0df822bfc83f": {
        "arches": [
            "sm_90a",
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "buffer",
                "rand_seed",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "philox_rounds",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "max_t_steps": 16,
            "num_householder": 3,
            "snapshot_noise": True,
            "state_dtype": "f16",
            "t_steps": None,
            "use_qk_l2norm": True,
            "variant": "l4r4",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 1,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_efdf403e0df822bfc83f",
        "kernel_symbol": "kernel_cake_gdp_efdf403e0df822bfc83f",
        "launch": {
            "block": (
                64,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 61824,
            "use_pdl": False,
        },
        "library": "cake_gdp_efdf403e0df822bfc83f",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "philox_rounds": "philox_rounds",
            "q": "q",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": [
            {
                "above": 0,
                "arches": ["sm_100a", "sm_103a", "sm_107a"],
                "at_most": None,
                "ctas_per_sm_at_most": 3,
                "kind": "state_heads_between",
                "rounds_at_least": 10,
                "snapshot": True,
            },
            {
                "above": 0,
                "arches": ["sm_100a", "sm_103a"],
                "at_most": None,
                "ctas_per_sm_above": 4,
                "kind": "state_heads_between",
                "rounds_at_least": 10,
                "snapshot": True,
            },
            {
                "above": 0,
                "arches": ["sm_100a", "sm_103a"],
                "at_most": None,
                "ctas_per_sm_above": 3,
                "ctas_per_sm_at_most": 4,
                "kind": "state_heads_between",
                "rounds_at_least": 11,
                "snapshot": True,
            },
            {
                "above": 0,
                "arches": ["sm_107a"],
                "at_most": None,
                "ctas_per_sm_above": 4,
                "ctas_per_sm_at_most": 124,
                "kind": "state_heads_between",
                "rounds_at_least": 10,
                "snapshot": True,
            },
            {
                "above": 0,
                "arches": ["sm_107a"],
                "at_most": None,
                "ctas_per_sm_above": 3,
                "ctas_per_sm_at_most": 4,
                "kind": "state_heads_between",
                "rounds_at_least": 16,
                "snapshot": True,
            },
            {
                "above": 0,
                "arches": ["sm_107a"],
                "at_most": None,
                "ctas_per_sm_above": 124,
                "kind": "state_heads_between",
                "rounds_at_least": 11,
                "snapshot": True,
            },
            {
                "above": 0,
                "arches": ["sm_90a"],
                "at_most": None,
                "ctas_per_sm_above": 2,
                "ctas_per_sm_at_most": 3,
                "kind": "state_heads_between",
                "rounds_at_least": 5,
                "snapshot": True,
            },
        ],
    },
    "cake_gdp_f0b0248a8e7d3ad6047d": {
        "arches": [
            "sm_90a",
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "max_t_steps": 8,
            "num_householder": 3,
            "t_steps": 6,
            "use_qk_l2norm": True,
            "variant": "l8r2",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 1,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_f0b0248a8e7d3ad6047d",
        "kernel_symbol": "kernel_cake_gdp_f0b0248a8e7d3ad6047d",
        "launch": {
            "block": (
                256,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 17152,
            "use_pdl": False,
        },
        "library": "cake_gdp_f0b0248a8e7d3ad6047d",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "q": "q",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": {
            "above": 0,
            "at_most": None,
            "ctas_per_sm_at_most": 2,
            "kind": "state_heads_between",
        },
    },
    "cake_gdp_f2f0c7abbf10082a6996": {
        "arches": [
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "splitv",
        "build": {
            "max_t_steps": 8,
            "num_householder": 3,
            "t_steps": 1,
            "use_qk_l2norm": True,
            "variant": "splitv8_tile8",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 8,
            "kind": "state_heads",
            "tile_v": 8,
        },
        "kernel": "cake_gdp_f2f0c7abbf10082a6996",
        "kernel_symbol": "kernel_cake_gdp_f2f0c7abbf10082a6996",
        "launch": {
            "block": (
                128,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 2304,
            "use_pdl": False,
        },
        "library": "cake_gdp_f2f0c7abbf10082a6996",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "q": "q",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": {
            "above": 0,
            "at_most": 160,
            "kind": "state_heads_between",
        },
    },
    "cake_gdp_f39daf3dd3cf89844fc1": {
        "arches": [
            "sm_90a",
        ],
        "arg_plan": [
            [
                "buffer",
                "Q",
            ],
            [
                "buffer",
                "K",
            ],
            [
                "buffer",
                "V",
            ],
            [
                "buffer",
                "O",
            ],
            [
                "buffer",
                "gate",
            ],
            [
                "buffer",
                "beta",
            ],
            [
                "buffer",
                "cu_seqlens",
            ],
            [
                "buffer",
                "state_indices",
            ],
            [
                "buffer",
                "output_slot_indices",
            ],
            [
                "buffer",
                "initial_state",
            ],
            [
                "buffer",
                "output_state",
            ],
            [
                "buffer",
                "tensormap_workspace",
            ],
            [
                "parameter",
                "initial_state_stride_slot",
            ],
            [
                "parameter",
                "output_state_stride_slot",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "num_seqs",
            ],
            [
                "parameter",
                "total_tokens",
            ],
            [
                "parameter",
                "num_heads",
            ],
            [
                "parameter",
                "num_householder",
            ],
            [
                "parameter",
                "total_tiles",
            ],
            [
                "parameter",
                "metadata_i64_mask",
            ],
            [
                "buffer",
                "ainv_workspace",
            ],
            [
                "parameter",
                "ainv_chunk_stride",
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
        "body": "prefill_sm90",
        "build": {
            "debug_trace": False,
            "desc_iter": False,
            "exact_diag": True,
            "inverse": "blk32",
            "io_dtype": "bf16",
            "l_tile": None,
            "mask_fast": False,
            "o_store": "st_global",
            "segment_pass": False,
            "solve_ablate": False,
            "solve_block": 4,
            "solve_ilp": 1,
            "solve_overlap": True,
            "solve_prefetch": 0,
            "split_decay": True,
            "split_items": False,
            "split_state": None,
            "split_w": None,
            "store_final_state": True,
            "unit_beta": True,
            "unit_gates": False,
            "use_initial_state": False,
            "use_state_indices": False,
            "wait_hint": None,
        },
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
        },
        "kernel": "cake_gdp_f39daf3dd3cf89844fc1",
        "kernel_symbol": "kernel_cake_gdp_f39daf3dd3cf89844fc1",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 226304,
            "use_pdl": False,
        },
        "library": "cake_gdp_f39daf3dd3cf89844fc1",
        "logical": {
            "K": "k",
            "O": "o",
            "Q": "q",
            "V": "v",
            "ainv_chunk_stride": "ainv_chunk_stride",
            "ainv_workspace": "ainv_workspace",
            "beta": "beta",
            "cu_seqlens": "cu_seqlens",
            "gate": "gate",
            "initial_state": "initial_state",
            "initial_state_stride_slot": "initial_state_stride_slot",
            "metadata_i64_mask": "metadata_i64_mask",
            "num_heads": "num_heads",
            "num_householder": "num_householder",
            "num_seqs": "num_seqs",
            "output_slot_indices": "output_slot_indices",
            "output_state": "output_state",
            "output_state_stride_slot": "output_state_stride_slot",
            "scale": "scale",
            "state_indices": "state_indices",
            "tensormap_workspace": "tensormap_workspace",
            "total_tiles": "total_tiles",
            "total_tokens": "total_tokens",
        },
        "role": "prefill",
        "select_rule": {
            "kind": "prefill_flags",
            "segment_pass": False,
            "store_final_state": True,
            "unit_beta": True,
            "unit_gates": False,
            "use_initial_state": False,
            "use_state_indices": False,
        },
    },
    "cake_gdp_f3f05058d0b4a43f6589": {
        "arches": [
            "sm_90a",
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "buffer",
                "rand_seed",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "philox_rounds",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "max_t_steps": 16,
            "num_householder": 1,
            "state_dtype": "f16",
            "t_steps": None,
            "use_qk_l2norm": True,
            "variant": "l4r4",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 1,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_f3f05058d0b4a43f6589",
        "kernel_symbol": "kernel_cake_gdp_f3f05058d0b4a43f6589",
        "launch": {
            "block": (
                64,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 37120,
            "use_pdl": False,
        },
        "library": "cake_gdp_f3f05058d0b4a43f6589",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "philox_rounds": "philox_rounds",
            "q": "q",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": [
            {
                "above": 0,
                "arches": ["sm_100a", "sm_103a", "sm_107a"],
                "at_most": None,
                "kind": "state_heads_between",
            },
            {
                "above": 0,
                "arches": ["sm_90a"],
                "at_most": None,
                "ctas_per_sm_above": 2.5,
                "kind": "state_heads_between",
            },
        ],
    },
    "cake_gdp_f5d305e6f05978caca3c": {
        "arches": [
            "sm_90a",
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "buffer",
                "rand_seed",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "philox_rounds",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "max_t_steps": 16,
            "num_householder": 3,
            "state_dtype": "f16",
            "t_steps": None,
            "use_qk_l2norm": True,
            "variant": "l4r4",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 1,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_f5d305e6f05978caca3c",
        "kernel_symbol": "kernel_cake_gdp_f5d305e6f05978caca3c",
        "launch": {
            "block": (
                64,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 45440,
            "use_pdl": False,
        },
        "library": "cake_gdp_f5d305e6f05978caca3c",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "philox_rounds": "philox_rounds",
            "q": "q",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": [
            {
                "above": 0,
                "arches": ["sm_100a", "sm_103a", "sm_107a"],
                "at_most": None,
                "kind": "state_heads_between",
                "rounds_at_most": 9,
            },
            {
                "above": 0,
                "arches": ["sm_100a", "sm_103a", "sm_107a"],
                "at_most": None,
                "kind": "state_heads_between",
                "snapshot": False,
            },
            {
                "above": 0,
                "arches": ["sm_100a", "sm_103a"],
                "at_most": None,
                "ctas_per_sm_above": 3,
                "ctas_per_sm_at_most": 4,
                "kind": "state_heads_between",
                "rounds_at_most": 10,
            },
            {
                "above": 0,
                "arches": ["sm_107a"],
                "at_most": None,
                "ctas_per_sm_above": 3,
                "ctas_per_sm_at_most": 4,
                "kind": "state_heads_between",
                "rounds_at_most": 15,
            },
            {
                "above": 0,
                "arches": ["sm_107a"],
                "at_most": None,
                "ctas_per_sm_above": 124,
                "kind": "state_heads_between",
                "rounds_at_most": 10,
            },
            {
                "above": 0,
                "arches": ["sm_90a"],
                "at_most": None,
                "ctas_per_sm_above": 2,
                "ctas_per_sm_at_most": 3,
                "kind": "state_heads_between",
                "rounds_at_most": 4,
            },
            {
                "above": 0,
                "arches": ["sm_90a"],
                "at_most": None,
                "ctas_per_sm_above": 2,
                "ctas_per_sm_at_most": 3,
                "kind": "state_heads_between",
                "rounds_at_least": 5,
                "snapshot": False,
            },
            {
                "above": 0,
                "arches": ["sm_90a"],
                "at_most": None,
                "ctas_per_sm_above": 3,
                "kind": "state_heads_between",
            },
        ],
    },
    "cake_gdp_f65e08f2c35db6ffe971": {
        "arches": [
            "sm_90a",
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "max_t_steps": 8,
            "num_householder": 3,
            "t_steps": 7,
            "use_qk_l2norm": True,
            "variant": "l8r2",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 1,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_f65e08f2c35db6ffe971",
        "kernel_symbol": "kernel_cake_gdp_f65e08f2c35db6ffe971",
        "launch": {
            "block": (
                256,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 19968,
            "use_pdl": False,
        },
        "library": "cake_gdp_f65e08f2c35db6ffe971",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "q": "q",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": {
            "above": 0,
            "at_most": None,
            "ctas_per_sm_at_most": 2,
            "kind": "state_heads_between",
        },
    },
    "cake_gdp_fefa1931e0ddadb74891": {
        "arches": [
            "sm_90a",
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "max_t_steps": 8,
            "num_householder": 3,
            "t_steps": 1,
            "use_qk_l2norm": True,
            "variant": "l8r4",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 1,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_fefa1931e0ddadb74891",
        "kernel_symbol": "kernel_cake_gdp_fefa1931e0ddadb74891",
        "launch": {
            "block": (
                128,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 2944,
            "use_pdl": False,
        },
        "library": "cake_gdp_fefa1931e0ddadb74891",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "q": "q",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": [
            {
                "above": 160,
                "arches": [
                    "sm_100a",
                    "sm_103a",
                    "sm_107a",
                ],
                "at_most": None,
                "ctas_per_sm_above": 4,
                "ctas_per_sm_at_most": 64,
                "kind": "state_heads_between",
            },
            {
                "above": 160,
                "arches": [
                    "sm_90a",
                ],
                "at_most": None,
                "kind": "state_heads_between",
            },
        ],
    },
    "cake_gdp_0de8fd0ee57885709a1c": {
        "arches": [
            "sm_90a",
        ],
        "arg_plan": [
            [
                "buffer",
                "Q",
            ],
            [
                "buffer",
                "K",
            ],
            [
                "buffer",
                "V",
            ],
            [
                "buffer",
                "O",
            ],
            [
                "buffer",
                "gate",
            ],
            [
                "buffer",
                "beta",
            ],
            [
                "buffer",
                "cu_seqlens",
            ],
            [
                "buffer",
                "state_indices",
            ],
            [
                "buffer",
                "output_slot_indices",
            ],
            [
                "buffer",
                "initial_state",
            ],
            [
                "buffer",
                "output_state",
            ],
            [
                "buffer",
                "tensormap_workspace",
            ],
            [
                "parameter",
                "initial_state_stride_slot",
            ],
            [
                "parameter",
                "output_state_stride_slot",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "num_seqs",
            ],
            [
                "parameter",
                "total_tokens",
            ],
            [
                "parameter",
                "num_heads",
            ],
            [
                "parameter",
                "num_householder",
            ],
            [
                "parameter",
                "total_tiles",
            ],
            [
                "parameter",
                "metadata_i64_mask",
            ],
            [
                "buffer",
                "ainv_workspace",
            ],
            [
                "parameter",
                "ainv_chunk_stride",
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
        "body": "prefill_sm90_v6",
        "build": {
            "arm": "fork_exact_serial_wl_abo_sl4p_fk_pb_ogu",
            "issue": "A3",
            "kring": 3,
            "plan": "p32_232_208",
            "ring": "qk3_o1",
            "segment_pass": False,
            "store_final_state": True,
            "unit_beta": False,
            "unit_gates": False,
            "use_initial_state": False,
            "use_state_indices": False,
        },
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
        },
        "kernel": "cake_gdp_0de8fd0ee57885709a1c",
        "kernel_symbol": "kernel_cake_gdp_0de8fd0ee57885709a1c",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 197376,
            "use_pdl": False,
        },
        "library": "cake_gdp_0de8fd0ee57885709a1c",
        "logical": {
            "K": "k",
            "O": "o",
            "Q": "q",
            "V": "v",
            "ainv_chunk_stride": "ainv_chunk_stride",
            "ainv_workspace": "ainv_workspace",
            "beta": "beta",
            "cu_seqlens": "cu_seqlens",
            "gate": "gate",
            "initial_state": "initial_state",
            "initial_state_stride_slot": "initial_state_stride_slot",
            "metadata_i64_mask": "metadata_i64_mask",
            "num_heads": "num_heads",
            "num_householder": "num_householder",
            "num_seqs": "num_seqs",
            "output_slot_indices": "output_slot_indices",
            "output_state": "output_state",
            "output_state_stride_slot": "output_state_stride_slot",
            "scale": "scale",
            "state_indices": "state_indices",
            "tensormap_workspace": "tensormap_workspace",
            "total_tiles": "total_tiles",
            "total_tokens": "total_tokens",
        },
        "role": "prefill",
        "select_rule": {
            "kind": "prefill_flags",
            "segment_pass": False,
            "store_final_state": True,
            "unit_beta": False,
            "unit_gates": False,
            "use_initial_state": False,
            "use_state_indices": False,
        },
    },
    "cake_gdp_c81addff1e986f49ec99": {
        "arches": [
            "sm_90a",
        ],
        "arg_plan": [
            [
                "buffer",
                "Q",
            ],
            [
                "buffer",
                "K",
            ],
            [
                "buffer",
                "V",
            ],
            [
                "buffer",
                "O",
            ],
            [
                "buffer",
                "gate",
            ],
            [
                "buffer",
                "beta",
            ],
            [
                "buffer",
                "cu_seqlens",
            ],
            [
                "buffer",
                "state_indices",
            ],
            [
                "buffer",
                "output_slot_indices",
            ],
            [
                "buffer",
                "initial_state",
            ],
            [
                "buffer",
                "output_state",
            ],
            [
                "buffer",
                "tensormap_workspace",
            ],
            [
                "parameter",
                "initial_state_stride_slot",
            ],
            [
                "parameter",
                "output_state_stride_slot",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "num_seqs",
            ],
            [
                "parameter",
                "total_tokens",
            ],
            [
                "parameter",
                "num_heads",
            ],
            [
                "parameter",
                "num_householder",
            ],
            [
                "parameter",
                "total_tiles",
            ],
            [
                "parameter",
                "metadata_i64_mask",
            ],
            [
                "buffer",
                "ainv_workspace",
            ],
            [
                "parameter",
                "ainv_chunk_stride",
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
        "body": "prefill_sm90_v6",
        "build": {
            "arm": "fork_exact_serial_wl_abo_sl4p_fk_pb_ogu",
            "issue": "A3",
            "kring": 3,
            "plan": "p32_232_208",
            "ring": "qk3_o1",
            "segment_pass": False,
            "store_final_state": True,
            "unit_beta": False,
            "unit_gates": False,
            "use_initial_state": True,
            "use_state_indices": False,
        },
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
        },
        "kernel": "cake_gdp_c81addff1e986f49ec99",
        "kernel_symbol": "kernel_cake_gdp_c81addff1e986f49ec99",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 197376,
            "use_pdl": False,
        },
        "library": "cake_gdp_c81addff1e986f49ec99",
        "logical": {
            "K": "k",
            "O": "o",
            "Q": "q",
            "V": "v",
            "ainv_chunk_stride": "ainv_chunk_stride",
            "ainv_workspace": "ainv_workspace",
            "beta": "beta",
            "cu_seqlens": "cu_seqlens",
            "gate": "gate",
            "initial_state": "initial_state",
            "initial_state_stride_slot": "initial_state_stride_slot",
            "metadata_i64_mask": "metadata_i64_mask",
            "num_heads": "num_heads",
            "num_householder": "num_householder",
            "num_seqs": "num_seqs",
            "output_slot_indices": "output_slot_indices",
            "output_state": "output_state",
            "output_state_stride_slot": "output_state_stride_slot",
            "scale": "scale",
            "state_indices": "state_indices",
            "tensormap_workspace": "tensormap_workspace",
            "total_tiles": "total_tiles",
            "total_tokens": "total_tokens",
        },
        "role": "prefill",
        "select_rule": {
            "kind": "prefill_flags",
            "segment_pass": False,
            "store_final_state": True,
            "unit_beta": False,
            "unit_gates": False,
            "use_initial_state": True,
            "use_state_indices": False,
        },
    },
    "cake_gdp_55a7b3c2baf155618309": {
        "arches": [
            "sm_90a",
        ],
        "arg_plan": [
            [
                "buffer",
                "Q",
            ],
            [
                "buffer",
                "K",
            ],
            [
                "buffer",
                "V",
            ],
            [
                "buffer",
                "O",
            ],
            [
                "buffer",
                "gate",
            ],
            [
                "buffer",
                "beta",
            ],
            [
                "buffer",
                "cu_seqlens",
            ],
            [
                "buffer",
                "state_indices",
            ],
            [
                "buffer",
                "output_slot_indices",
            ],
            [
                "buffer",
                "initial_state",
            ],
            [
                "buffer",
                "output_state",
            ],
            [
                "buffer",
                "tensormap_workspace",
            ],
            [
                "parameter",
                "initial_state_stride_slot",
            ],
            [
                "parameter",
                "output_state_stride_slot",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "num_seqs",
            ],
            [
                "parameter",
                "total_tokens",
            ],
            [
                "parameter",
                "num_heads",
            ],
            [
                "parameter",
                "num_householder",
            ],
            [
                "parameter",
                "total_tiles",
            ],
            [
                "parameter",
                "metadata_i64_mask",
            ],
            [
                "buffer",
                "ainv_workspace",
            ],
            [
                "parameter",
                "ainv_chunk_stride",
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
        "body": "prefill_sm90_v6",
        "build": {
            "arm": "fork_exact_serial_wl_abo_sl4p_fk_pb_ogu",
            "issue": "A3",
            "kring": 3,
            "plan": "p32_232_208",
            "ring": "qk3_o1",
            "segment_pass": False,
            "store_final_state": True,
            "unit_beta": False,
            "unit_gates": False,
            "use_initial_state": True,
            "use_state_indices": True,
        },
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
        },
        "kernel": "cake_gdp_55a7b3c2baf155618309",
        "kernel_symbol": "kernel_cake_gdp_55a7b3c2baf155618309",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 197376,
            "use_pdl": False,
        },
        "library": "cake_gdp_55a7b3c2baf155618309",
        "logical": {
            "K": "k",
            "O": "o",
            "Q": "q",
            "V": "v",
            "ainv_chunk_stride": "ainv_chunk_stride",
            "ainv_workspace": "ainv_workspace",
            "beta": "beta",
            "cu_seqlens": "cu_seqlens",
            "gate": "gate",
            "initial_state": "initial_state",
            "initial_state_stride_slot": "initial_state_stride_slot",
            "metadata_i64_mask": "metadata_i64_mask",
            "num_heads": "num_heads",
            "num_householder": "num_householder",
            "num_seqs": "num_seqs",
            "output_slot_indices": "output_slot_indices",
            "output_state": "output_state",
            "output_state_stride_slot": "output_state_stride_slot",
            "scale": "scale",
            "state_indices": "state_indices",
            "tensormap_workspace": "tensormap_workspace",
            "total_tiles": "total_tiles",
            "total_tokens": "total_tokens",
        },
        "role": "prefill",
        "select_rule": {
            "kind": "prefill_flags",
            "segment_pass": False,
            "store_final_state": True,
            "unit_beta": False,
            "unit_gates": False,
            "use_initial_state": True,
            "use_state_indices": True,
        },
    },
    "cake_gdp_5acbda2bd1002fd68a95": {
        "arches": [
            "sm_90a",
        ],
        "arg_plan": [
            [
                "buffer",
                "Q",
            ],
            [
                "buffer",
                "K",
            ],
            [
                "buffer",
                "V",
            ],
            [
                "buffer",
                "O",
            ],
            [
                "buffer",
                "gate",
            ],
            [
                "buffer",
                "beta",
            ],
            [
                "buffer",
                "cu_seqlens",
            ],
            [
                "buffer",
                "state_indices",
            ],
            [
                "buffer",
                "output_slot_indices",
            ],
            [
                "buffer",
                "initial_state",
            ],
            [
                "buffer",
                "output_state",
            ],
            [
                "buffer",
                "tensormap_workspace",
            ],
            [
                "parameter",
                "initial_state_stride_slot",
            ],
            [
                "parameter",
                "output_state_stride_slot",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "num_seqs",
            ],
            [
                "parameter",
                "total_tokens",
            ],
            [
                "parameter",
                "num_heads",
            ],
            [
                "parameter",
                "num_householder",
            ],
            [
                "parameter",
                "total_tiles",
            ],
            [
                "parameter",
                "metadata_i64_mask",
            ],
            [
                "buffer",
                "ainv_workspace",
            ],
            [
                "parameter",
                "ainv_chunk_stride",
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
        "body": "prefill_sm90_v6",
        "build": {
            "arm": "fork_exact_serial_wl_abo_sl4p_fk_pb_ogu",
            "csr": True,
            "issue": "A3",
            "kring": 3,
            "plan": "p32_240_232",
            "plan_guard": True,
            "ring": "qk3_o1",
            "segment_pass": False,
            "split_items": True,
            "store_final_state": True,
            "unit_beta": False,
            "unit_gates": False,
            "use_initial_state": False,
            "use_state_indices": False,
        },
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
        },
        "kernel": "cake_gdp_5acbda2bd1002fd68a95",
        "kernel_symbol": "kernel_cake_gdp_5acbda2bd1002fd68a95",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 198528,
            "use_pdl": False,
        },
        "library": "cake_gdp_5acbda2bd1002fd68a95",
        "logical": {
            "K": "k",
            "O": "o",
            "Q": "q",
            "V": "v",
            "ainv_chunk_stride": "ainv_chunk_stride",
            "ainv_workspace": "ainv_workspace",
            "beta": "beta",
            "cu_seqlens": "cu_seqlens",
            "gate": "gate",
            "initial_state": "initial_state",
            "initial_state_stride_slot": "initial_state_stride_slot",
            "metadata_i64_mask": "metadata_i64_mask",
            "num_heads": "num_heads",
            "num_householder": "num_householder",
            "num_seqs": "num_seqs",
            "output_slot_indices": "output_slot_indices",
            "output_state": "output_state",
            "output_state_stride_slot": "output_state_stride_slot",
            "scale": "scale",
            "state_indices": "state_indices",
            "tensormap_workspace": "tensormap_workspace",
            "total_tiles": "total_tiles",
            "total_tokens": "total_tokens",
        },
        "role": "prefill",
        "select_rule": {
            "kind": "prefill_flags",
            "segment_pass": False,
            "split_items": True,
            "store_final_state": True,
            "unit_beta": False,
            "unit_gates": False,
            "use_initial_state": False,
            "use_state_indices": False,
        },
    },
    "cake_gdp_edfb71d95c7a9c2a133d": {
        "arches": [
            "sm_90a",
        ],
        "arg_plan": [
            [
                "buffer",
                "Q",
            ],
            [
                "buffer",
                "K",
            ],
            [
                "buffer",
                "V",
            ],
            [
                "buffer",
                "O",
            ],
            [
                "buffer",
                "gate",
            ],
            [
                "buffer",
                "beta",
            ],
            [
                "buffer",
                "cu_seqlens",
            ],
            [
                "buffer",
                "state_indices",
            ],
            [
                "buffer",
                "output_slot_indices",
            ],
            [
                "buffer",
                "initial_state",
            ],
            [
                "buffer",
                "output_state",
            ],
            [
                "buffer",
                "tensormap_workspace",
            ],
            [
                "parameter",
                "initial_state_stride_slot",
            ],
            [
                "parameter",
                "output_state_stride_slot",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "num_seqs",
            ],
            [
                "parameter",
                "total_tokens",
            ],
            [
                "parameter",
                "num_heads",
            ],
            [
                "parameter",
                "num_householder",
            ],
            [
                "parameter",
                "total_tiles",
            ],
            [
                "parameter",
                "metadata_i64_mask",
            ],
            [
                "buffer",
                "ainv_workspace",
            ],
            [
                "parameter",
                "ainv_chunk_stride",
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
        "body": "prefill_sm90_v6",
        "build": {
            "arm": "fork_exact_serial_wl_abo_sl4p_fk_pb_ogu",
            "csr": True,
            "issue": "A3",
            "kring": 3,
            "plan": "p32_240_232",
            "plan_guard": True,
            "ring": "qk3_o1",
            "segment_pass": False,
            "split_items": True,
            "store_final_state": True,
            "unit_beta": False,
            "unit_gates": False,
            "use_initial_state": True,
            "use_state_indices": False,
        },
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
        },
        "kernel": "cake_gdp_edfb71d95c7a9c2a133d",
        "kernel_symbol": "kernel_cake_gdp_edfb71d95c7a9c2a133d",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 198528,
            "use_pdl": False,
        },
        "library": "cake_gdp_edfb71d95c7a9c2a133d",
        "logical": {
            "K": "k",
            "O": "o",
            "Q": "q",
            "V": "v",
            "ainv_chunk_stride": "ainv_chunk_stride",
            "ainv_workspace": "ainv_workspace",
            "beta": "beta",
            "cu_seqlens": "cu_seqlens",
            "gate": "gate",
            "initial_state": "initial_state",
            "initial_state_stride_slot": "initial_state_stride_slot",
            "metadata_i64_mask": "metadata_i64_mask",
            "num_heads": "num_heads",
            "num_householder": "num_householder",
            "num_seqs": "num_seqs",
            "output_slot_indices": "output_slot_indices",
            "output_state": "output_state",
            "output_state_stride_slot": "output_state_stride_slot",
            "scale": "scale",
            "state_indices": "state_indices",
            "tensormap_workspace": "tensormap_workspace",
            "total_tiles": "total_tiles",
            "total_tokens": "total_tokens",
        },
        "role": "prefill",
        "select_rule": {
            "kind": "prefill_flags",
            "segment_pass": False,
            "split_items": True,
            "store_final_state": True,
            "unit_beta": False,
            "unit_gates": False,
            "use_initial_state": True,
            "use_state_indices": False,
        },
    },
    "cake_gdp_446ecf26f72f95aacf84": {
        "arches": [
            "sm_90a",
        ],
        "arg_plan": [
            [
                "buffer",
                "Q",
            ],
            [
                "buffer",
                "K",
            ],
            [
                "buffer",
                "V",
            ],
            [
                "buffer",
                "O",
            ],
            [
                "buffer",
                "gate",
            ],
            [
                "buffer",
                "beta",
            ],
            [
                "buffer",
                "cu_seqlens",
            ],
            [
                "buffer",
                "state_indices",
            ],
            [
                "buffer",
                "output_slot_indices",
            ],
            [
                "buffer",
                "initial_state",
            ],
            [
                "buffer",
                "output_state",
            ],
            [
                "buffer",
                "tensormap_workspace",
            ],
            [
                "parameter",
                "initial_state_stride_slot",
            ],
            [
                "parameter",
                "output_state_stride_slot",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "num_seqs",
            ],
            [
                "parameter",
                "total_tokens",
            ],
            [
                "parameter",
                "num_heads",
            ],
            [
                "parameter",
                "num_householder",
            ],
            [
                "parameter",
                "total_tiles",
            ],
            [
                "parameter",
                "metadata_i64_mask",
            ],
            [
                "buffer",
                "ainv_workspace",
            ],
            [
                "parameter",
                "ainv_chunk_stride",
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
        "body": "prefill_sm90_v6",
        "build": {
            "arm": "fork_exact_serial_wl_abo_sl4p_fk_pb_ogu",
            "csr": True,
            "issue": "A3",
            "kring": 3,
            "plan": "p32_240_232",
            "plan_guard": True,
            "ring": "qk3_o1",
            "segment_pass": False,
            "split_items": True,
            "store_final_state": True,
            "unit_beta": False,
            "unit_gates": False,
            "use_initial_state": True,
            "use_state_indices": True,
        },
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
        },
        "kernel": "cake_gdp_446ecf26f72f95aacf84",
        "kernel_symbol": "kernel_cake_gdp_446ecf26f72f95aacf84",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 198528,
            "use_pdl": False,
        },
        "library": "cake_gdp_446ecf26f72f95aacf84",
        "logical": {
            "K": "k",
            "O": "o",
            "Q": "q",
            "V": "v",
            "ainv_chunk_stride": "ainv_chunk_stride",
            "ainv_workspace": "ainv_workspace",
            "beta": "beta",
            "cu_seqlens": "cu_seqlens",
            "gate": "gate",
            "initial_state": "initial_state",
            "initial_state_stride_slot": "initial_state_stride_slot",
            "metadata_i64_mask": "metadata_i64_mask",
            "num_heads": "num_heads",
            "num_householder": "num_householder",
            "num_seqs": "num_seqs",
            "output_slot_indices": "output_slot_indices",
            "output_state": "output_state",
            "output_state_stride_slot": "output_state_stride_slot",
            "scale": "scale",
            "state_indices": "state_indices",
            "tensormap_workspace": "tensormap_workspace",
            "total_tiles": "total_tiles",
            "total_tokens": "total_tokens",
        },
        "role": "prefill",
        "select_rule": {
            "kind": "prefill_flags",
            "segment_pass": False,
            "split_items": True,
            "store_final_state": True,
            "unit_beta": False,
            "unit_gates": False,
            "use_initial_state": True,
            "use_state_indices": True,
        },
    },
    "cake_gdp_6108f3bb9a5231a2ccab": {
        "arches": [
            "sm_90a",
        ],
        "arg_plan": [
            [
                "buffer",
                "Q",
            ],
            [
                "buffer",
                "K",
            ],
            [
                "buffer",
                "V",
            ],
            [
                "buffer",
                "O",
            ],
            [
                "buffer",
                "gate",
            ],
            [
                "buffer",
                "beta",
            ],
            [
                "buffer",
                "cu_seqlens",
            ],
            [
                "buffer",
                "state_indices",
            ],
            [
                "buffer",
                "output_slot_indices",
            ],
            [
                "buffer",
                "initial_state",
            ],
            [
                "buffer",
                "output_state",
            ],
            [
                "buffer",
                "tensormap_workspace",
            ],
            [
                "parameter",
                "initial_state_stride_slot",
            ],
            [
                "parameter",
                "output_state_stride_slot",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "num_seqs",
            ],
            [
                "parameter",
                "total_tokens",
            ],
            [
                "parameter",
                "num_heads",
            ],
            [
                "parameter",
                "num_householder",
            ],
            [
                "parameter",
                "total_tiles",
            ],
            [
                "parameter",
                "metadata_i64_mask",
            ],
            [
                "buffer",
                "ainv_workspace",
            ],
            [
                "parameter",
                "ainv_chunk_stride",
            ],
            [
                "buffer",
                "output_state_indices",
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
        "body": "prefill_sm90_v6",
        "build": {
            "arm": "fork_exact_serial_wl_abo_sl4p_fk_pb_ogu",
            "issue": "A3",
            "kring": 3,
            "plan": "p32_232_208",
            "ring": "qk3_o1",
            "segment_pass": False,
            "store_final_state": True,
            "unit_beta": False,
            "unit_gates": False,
            "use_initial_state": True,
            "use_output_state_indices": True,
            "use_state_indices": True,
        },
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
        },
        "kernel": "cake_gdp_6108f3bb9a5231a2ccab",
        "kernel_symbol": "kernel_cake_gdp_6108f3bb9a5231a2ccab",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 197376,
            "use_pdl": False,
        },
        "library": "cake_gdp_6108f3bb9a5231a2ccab",
        "logical": {
            "K": "k",
            "O": "o",
            "Q": "q",
            "V": "v",
            "ainv_chunk_stride": "ainv_chunk_stride",
            "ainv_workspace": "ainv_workspace",
            "beta": "beta",
            "cu_seqlens": "cu_seqlens",
            "gate": "gate",
            "initial_state": "initial_state",
            "initial_state_stride_slot": "initial_state_stride_slot",
            "metadata_i64_mask": "metadata_i64_mask",
            "num_heads": "num_heads",
            "num_householder": "num_householder",
            "num_seqs": "num_seqs",
            "output_slot_indices": "output_slot_indices",
            "output_state": "output_state",
            "output_state_indices": "output_state_indices",
            "output_state_stride_slot": "output_state_stride_slot",
            "scale": "scale",
            "state_indices": "state_indices",
            "tensormap_workspace": "tensormap_workspace",
            "total_tiles": "total_tiles",
            "total_tokens": "total_tokens",
        },
        "role": "prefill",
        "select_rule": {
            "kind": "prefill_flags",
            "segment_pass": False,
            "store_final_state": True,
            "unit_beta": False,
            "unit_gates": False,
            "use_initial_state": True,
            "use_output_state_indices": True,
            "use_state_indices": True,
        },
    },
    "cake_gdp_31952c28b9b7f7594e32": {
        "arches": [
            "sm_90a",
        ],
        "arg_plan": [
            [
                "buffer",
                "Q",
            ],
            [
                "buffer",
                "K",
            ],
            [
                "buffer",
                "V",
            ],
            [
                "buffer",
                "O",
            ],
            [
                "buffer",
                "gate",
            ],
            [
                "buffer",
                "beta",
            ],
            [
                "buffer",
                "cu_seqlens",
            ],
            [
                "buffer",
                "state_indices",
            ],
            [
                "buffer",
                "output_slot_indices",
            ],
            [
                "buffer",
                "initial_state",
            ],
            [
                "buffer",
                "output_state",
            ],
            [
                "buffer",
                "tensormap_workspace",
            ],
            [
                "parameter",
                "initial_state_stride_slot",
            ],
            [
                "parameter",
                "output_state_stride_slot",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "num_seqs",
            ],
            [
                "parameter",
                "total_tokens",
            ],
            [
                "parameter",
                "num_heads",
            ],
            [
                "parameter",
                "num_householder",
            ],
            [
                "parameter",
                "total_tiles",
            ],
            [
                "parameter",
                "metadata_i64_mask",
            ],
            [
                "buffer",
                "ainv_workspace",
            ],
            [
                "parameter",
                "ainv_chunk_stride",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "rand_seed",
            ],
            [
                "parameter",
                "philox_rounds",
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
        "body": "prefill_sm90_v6",
        "build": {
            "arm": "fork_exact_serial_wl_abo_sl4p_fk_pb_ogu",
            "issue": "A3",
            "kring": 3,
            "plan": "p32_232_208",
            "ring": "qk3_o1",
            "segment_pass": False,
            "state_dtype": "bf16",
            "store_final_state": True,
            "unit_beta": False,
            "unit_gates": False,
            "use_initial_state": True,
            "use_output_state_indices": True,
            "use_state_indices": True,
        },
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
        },
        "kernel": "cake_gdp_31952c28b9b7f7594e32",
        "kernel_symbol": "kernel_cake_gdp_31952c28b9b7f7594e32",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 197376,
            "use_pdl": False,
        },
        "library": "cake_gdp_31952c28b9b7f7594e32",
        "logical": {
            "K": "k",
            "O": "o",
            "Q": "q",
            "V": "v",
            "ainv_chunk_stride": "ainv_chunk_stride",
            "ainv_workspace": "ainv_workspace",
            "beta": "beta",
            "cu_seqlens": "cu_seqlens",
            "gate": "gate",
            "initial_state": "initial_state",
            "initial_state_stride_slot": "initial_state_stride_slot",
            "metadata_i64_mask": "metadata_i64_mask",
            "num_heads": "num_heads",
            "num_householder": "num_householder",
            "num_seqs": "num_seqs",
            "output_slot_indices": "output_slot_indices",
            "output_state": "output_state",
            "output_state_indices": "output_state_indices",
            "output_state_stride_slot": "output_state_stride_slot",
            "philox_rounds": "philox_rounds",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "state_indices": "state_indices",
            "tensormap_workspace": "tensormap_workspace",
            "total_tiles": "total_tiles",
            "total_tokens": "total_tokens",
        },
        "role": "prefill",
        "select_rule": {
            "kind": "prefill_flags",
            "segment_pass": False,
            "store_final_state": True,
            "unit_beta": False,
            "unit_gates": False,
            "use_initial_state": True,
            "use_output_state_indices": True,
            "use_state_indices": True,
        },
    },
    "cake_gdp_90c40c9a853e217d9464": {
        "arches": [
            "sm_90a",
        ],
        "arg_plan": [
            [
                "buffer",
                "Q",
            ],
            [
                "buffer",
                "K",
            ],
            [
                "buffer",
                "V",
            ],
            [
                "buffer",
                "O",
            ],
            [
                "buffer",
                "gate",
            ],
            [
                "buffer",
                "beta",
            ],
            [
                "buffer",
                "cu_seqlens",
            ],
            [
                "buffer",
                "state_indices",
            ],
            [
                "buffer",
                "output_slot_indices",
            ],
            [
                "buffer",
                "initial_state",
            ],
            [
                "buffer",
                "output_state",
            ],
            [
                "buffer",
                "tensormap_workspace",
            ],
            [
                "parameter",
                "initial_state_stride_slot",
            ],
            [
                "parameter",
                "output_state_stride_slot",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "num_seqs",
            ],
            [
                "parameter",
                "total_tokens",
            ],
            [
                "parameter",
                "num_heads",
            ],
            [
                "parameter",
                "num_householder",
            ],
            [
                "parameter",
                "total_tiles",
            ],
            [
                "parameter",
                "metadata_i64_mask",
            ],
            [
                "buffer",
                "ainv_workspace",
            ],
            [
                "parameter",
                "ainv_chunk_stride",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "rand_seed",
            ],
            [
                "parameter",
                "philox_rounds",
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
        "body": "prefill_sm90_v6",
        "build": {
            "arm": "fork_exact_serial_wl_abo_sl4p_fk_pb_ogu",
            "issue": "A3",
            "kring": 3,
            "plan": "p32_232_208",
            "ring": "qk3_o1",
            "segment_pass": False,
            "state_dtype": "f16",
            "store_final_state": True,
            "unit_beta": False,
            "unit_gates": False,
            "use_initial_state": True,
            "use_output_state_indices": True,
            "use_state_indices": True,
        },
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
        },
        "kernel": "cake_gdp_90c40c9a853e217d9464",
        "kernel_symbol": "kernel_cake_gdp_90c40c9a853e217d9464",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 197376,
            "use_pdl": False,
        },
        "library": "cake_gdp_90c40c9a853e217d9464",
        "logical": {
            "K": "k",
            "O": "o",
            "Q": "q",
            "V": "v",
            "ainv_chunk_stride": "ainv_chunk_stride",
            "ainv_workspace": "ainv_workspace",
            "beta": "beta",
            "cu_seqlens": "cu_seqlens",
            "gate": "gate",
            "initial_state": "initial_state",
            "initial_state_stride_slot": "initial_state_stride_slot",
            "metadata_i64_mask": "metadata_i64_mask",
            "num_heads": "num_heads",
            "num_householder": "num_householder",
            "num_seqs": "num_seqs",
            "output_slot_indices": "output_slot_indices",
            "output_state": "output_state",
            "output_state_indices": "output_state_indices",
            "output_state_stride_slot": "output_state_stride_slot",
            "philox_rounds": "philox_rounds",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "state_indices": "state_indices",
            "tensormap_workspace": "tensormap_workspace",
            "total_tiles": "total_tiles",
            "total_tokens": "total_tokens",
        },
        "role": "prefill",
        "select_rule": {
            "kind": "prefill_flags",
            "segment_pass": False,
            "store_final_state": True,
            "unit_beta": False,
            "unit_gates": False,
            "use_initial_state": True,
            "use_output_state_indices": True,
            "use_state_indices": True,
        },
    },
    "cake_gdp_d8969198c1f1eb037c80": {
        "arches": [
            "sm_90a",
        ],
        "arg_plan": [
            [
                "buffer",
                "Q",
            ],
            [
                "buffer",
                "K",
            ],
            [
                "buffer",
                "V",
            ],
            [
                "buffer",
                "O",
            ],
            [
                "buffer",
                "gate",
            ],
            [
                "buffer",
                "beta",
            ],
            [
                "buffer",
                "cu_seqlens",
            ],
            [
                "buffer",
                "state_indices",
            ],
            [
                "buffer",
                "output_slot_indices",
            ],
            [
                "buffer",
                "initial_state",
            ],
            [
                "buffer",
                "output_state",
            ],
            [
                "buffer",
                "tensormap_workspace",
            ],
            [
                "parameter",
                "initial_state_stride_slot",
            ],
            [
                "parameter",
                "output_state_stride_slot",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "num_seqs",
            ],
            [
                "parameter",
                "total_tokens",
            ],
            [
                "parameter",
                "num_heads",
            ],
            [
                "parameter",
                "num_householder",
            ],
            [
                "parameter",
                "total_tiles",
            ],
            [
                "parameter",
                "metadata_i64_mask",
            ],
            [
                "buffer",
                "ainv_workspace",
            ],
            [
                "parameter",
                "ainv_chunk_stride",
            ],
            [
                "buffer",
                "output_state_indices",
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
        "body": "prefill_sm90_v6",
        "build": {
            "arm": "fork_exact_serial_wl_abo_sl4p_fk_pb_ogu",
            "csr": True,
            "issue": "A3",
            "kring": 3,
            "plan": "p32_240_232",
            "plan_guard": True,
            "ring": "qk3_o1",
            "segment_pass": False,
            "split_items": True,
            "store_final_state": True,
            "unit_beta": False,
            "unit_gates": False,
            "use_initial_state": True,
            "use_output_state_indices": True,
            "use_state_indices": True,
        },
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
        },
        "kernel": "cake_gdp_d8969198c1f1eb037c80",
        "kernel_symbol": "kernel_cake_gdp_d8969198c1f1eb037c80",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 198528,
            "use_pdl": False,
        },
        "library": "cake_gdp_d8969198c1f1eb037c80",
        "logical": {
            "K": "k",
            "O": "o",
            "Q": "q",
            "V": "v",
            "ainv_chunk_stride": "ainv_chunk_stride",
            "ainv_workspace": "ainv_workspace",
            "beta": "beta",
            "cu_seqlens": "cu_seqlens",
            "gate": "gate",
            "initial_state": "initial_state",
            "initial_state_stride_slot": "initial_state_stride_slot",
            "metadata_i64_mask": "metadata_i64_mask",
            "num_heads": "num_heads",
            "num_householder": "num_householder",
            "num_seqs": "num_seqs",
            "output_slot_indices": "output_slot_indices",
            "output_state": "output_state",
            "output_state_indices": "output_state_indices",
            "output_state_stride_slot": "output_state_stride_slot",
            "scale": "scale",
            "state_indices": "state_indices",
            "tensormap_workspace": "tensormap_workspace",
            "total_tiles": "total_tiles",
            "total_tokens": "total_tokens",
        },
        "role": "prefill",
        "select_rule": {
            "kind": "prefill_flags",
            "segment_pass": False,
            "split_items": True,
            "store_final_state": True,
            "unit_beta": False,
            "unit_gates": False,
            "use_initial_state": True,
            "use_output_state_indices": True,
            "use_state_indices": True,
        },
    },
    "cake_gdp_334cfa42025043287dfa": {
        "arches": [
            "sm_90a",
        ],
        "arg_plan": [
            [
                "buffer",
                "Q",
            ],
            [
                "buffer",
                "K",
            ],
            [
                "buffer",
                "V",
            ],
            [
                "buffer",
                "O",
            ],
            [
                "buffer",
                "gate",
            ],
            [
                "buffer",
                "beta",
            ],
            [
                "buffer",
                "cu_seqlens",
            ],
            [
                "buffer",
                "state_indices",
            ],
            [
                "buffer",
                "output_slot_indices",
            ],
            [
                "buffer",
                "initial_state",
            ],
            [
                "buffer",
                "output_state",
            ],
            [
                "buffer",
                "tensormap_workspace",
            ],
            [
                "parameter",
                "initial_state_stride_slot",
            ],
            [
                "parameter",
                "output_state_stride_slot",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "num_seqs",
            ],
            [
                "parameter",
                "total_tokens",
            ],
            [
                "parameter",
                "num_heads",
            ],
            [
                "parameter",
                "num_householder",
            ],
            [
                "parameter",
                "total_tiles",
            ],
            [
                "parameter",
                "metadata_i64_mask",
            ],
            [
                "buffer",
                "ainv_workspace",
            ],
            [
                "parameter",
                "ainv_chunk_stride",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "rand_seed",
            ],
            [
                "parameter",
                "philox_rounds",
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
        "body": "prefill_sm90_v6",
        "build": {
            "arm": "fork_exact_serial_wl_abo_sl4p_fk_pb_ogu",
            "csr": True,
            "issue": "A3",
            "kring": 3,
            "plan": "p32_240_232",
            "plan_guard": True,
            "ring": "qk3_o1",
            "segment_pass": False,
            "split_items": True,
            "state_dtype": "bf16",
            "store_final_state": True,
            "unit_beta": False,
            "unit_gates": False,
            "use_initial_state": True,
            "use_output_state_indices": True,
            "use_state_indices": True,
        },
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
        },
        "kernel": "cake_gdp_334cfa42025043287dfa",
        "kernel_symbol": "kernel_cake_gdp_334cfa42025043287dfa",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 198528,
            "use_pdl": False,
        },
        "library": "cake_gdp_334cfa42025043287dfa",
        "logical": {
            "K": "k",
            "O": "o",
            "Q": "q",
            "V": "v",
            "ainv_chunk_stride": "ainv_chunk_stride",
            "ainv_workspace": "ainv_workspace",
            "beta": "beta",
            "cu_seqlens": "cu_seqlens",
            "gate": "gate",
            "initial_state": "initial_state",
            "initial_state_stride_slot": "initial_state_stride_slot",
            "metadata_i64_mask": "metadata_i64_mask",
            "num_heads": "num_heads",
            "num_householder": "num_householder",
            "num_seqs": "num_seqs",
            "output_slot_indices": "output_slot_indices",
            "output_state": "output_state",
            "output_state_indices": "output_state_indices",
            "output_state_stride_slot": "output_state_stride_slot",
            "philox_rounds": "philox_rounds",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "state_indices": "state_indices",
            "tensormap_workspace": "tensormap_workspace",
            "total_tiles": "total_tiles",
            "total_tokens": "total_tokens",
        },
        "role": "prefill",
        "select_rule": {
            "kind": "prefill_flags",
            "segment_pass": False,
            "split_items": True,
            "store_final_state": True,
            "unit_beta": False,
            "unit_gates": False,
            "use_initial_state": True,
            "use_output_state_indices": True,
            "use_state_indices": True,
        },
    },
    "cake_gdp_1e2a7c403e001992a9ab": {
        "arches": [
            "sm_90a",
        ],
        "arg_plan": [
            [
                "buffer",
                "Q",
            ],
            [
                "buffer",
                "K",
            ],
            [
                "buffer",
                "V",
            ],
            [
                "buffer",
                "O",
            ],
            [
                "buffer",
                "gate",
            ],
            [
                "buffer",
                "beta",
            ],
            [
                "buffer",
                "cu_seqlens",
            ],
            [
                "buffer",
                "state_indices",
            ],
            [
                "buffer",
                "output_slot_indices",
            ],
            [
                "buffer",
                "initial_state",
            ],
            [
                "buffer",
                "output_state",
            ],
            [
                "buffer",
                "tensormap_workspace",
            ],
            [
                "parameter",
                "initial_state_stride_slot",
            ],
            [
                "parameter",
                "output_state_stride_slot",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "num_seqs",
            ],
            [
                "parameter",
                "total_tokens",
            ],
            [
                "parameter",
                "num_heads",
            ],
            [
                "parameter",
                "num_householder",
            ],
            [
                "parameter",
                "total_tiles",
            ],
            [
                "parameter",
                "metadata_i64_mask",
            ],
            [
                "buffer",
                "ainv_workspace",
            ],
            [
                "parameter",
                "ainv_chunk_stride",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "rand_seed",
            ],
            [
                "parameter",
                "philox_rounds",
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
        "body": "prefill_sm90_v6",
        "build": {
            "arm": "fork_exact_serial_wl_abo_sl4p_fk_pb_ogu",
            "csr": True,
            "issue": "A3",
            "kring": 3,
            "plan": "p32_240_232",
            "plan_guard": True,
            "ring": "qk3_o1",
            "segment_pass": False,
            "split_items": True,
            "state_dtype": "f16",
            "store_final_state": True,
            "unit_beta": False,
            "unit_gates": False,
            "use_initial_state": True,
            "use_output_state_indices": True,
            "use_state_indices": True,
        },
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
        },
        "kernel": "cake_gdp_1e2a7c403e001992a9ab",
        "kernel_symbol": "kernel_cake_gdp_1e2a7c403e001992a9ab",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 198528,
            "use_pdl": False,
        },
        "library": "cake_gdp_1e2a7c403e001992a9ab",
        "logical": {
            "K": "k",
            "O": "o",
            "Q": "q",
            "V": "v",
            "ainv_chunk_stride": "ainv_chunk_stride",
            "ainv_workspace": "ainv_workspace",
            "beta": "beta",
            "cu_seqlens": "cu_seqlens",
            "gate": "gate",
            "initial_state": "initial_state",
            "initial_state_stride_slot": "initial_state_stride_slot",
            "metadata_i64_mask": "metadata_i64_mask",
            "num_heads": "num_heads",
            "num_householder": "num_householder",
            "num_seqs": "num_seqs",
            "output_slot_indices": "output_slot_indices",
            "output_state": "output_state",
            "output_state_indices": "output_state_indices",
            "output_state_stride_slot": "output_state_stride_slot",
            "philox_rounds": "philox_rounds",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "state_indices": "state_indices",
            "tensormap_workspace": "tensormap_workspace",
            "total_tiles": "total_tiles",
            "total_tokens": "total_tokens",
        },
        "role": "prefill",
        "select_rule": {
            "kind": "prefill_flags",
            "segment_pass": False,
            "split_items": True,
            "store_final_state": True,
            "unit_beta": False,
            "unit_gates": False,
            "use_initial_state": True,
            "use_output_state_indices": True,
            "use_state_indices": True,
        },
    },
    "cake_gdp_211b8da4524ef7521831": {
        "arches": [
            "sm_90a",
        ],
        "arg_plan": [
            [
                "buffer",
                "Q",
            ],
            [
                "buffer",
                "K",
            ],
            [
                "buffer",
                "V",
            ],
            [
                "buffer",
                "O",
            ],
            [
                "buffer",
                "gate",
            ],
            [
                "buffer",
                "beta",
            ],
            [
                "buffer",
                "cu_seqlens",
            ],
            [
                "buffer",
                "state_indices",
            ],
            [
                "buffer",
                "output_slot_indices",
            ],
            [
                "buffer",
                "initial_state",
            ],
            [
                "buffer",
                "output_state",
            ],
            [
                "buffer",
                "tensormap_workspace",
            ],
            [
                "parameter",
                "initial_state_stride_slot",
            ],
            [
                "parameter",
                "output_state_stride_slot",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "num_seqs",
            ],
            [
                "parameter",
                "total_tokens",
            ],
            [
                "parameter",
                "num_heads",
            ],
            [
                "parameter",
                "num_householder",
            ],
            [
                "parameter",
                "total_tiles",
            ],
            [
                "parameter",
                "metadata_i64_mask",
            ],
            [
                "buffer",
                "ainv_workspace",
            ],
            [
                "parameter",
                "ainv_chunk_stride",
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
        "body": "prefill_sm90_v6",
        "build": {
            "arm": "fork_exact_serial_wl_abo_sl4p_fk_pb_ogu",
            "issue": "A3",
            "kring": 3,
            "long_seq": True,
            "plan": "p32_232_208",
            "ring": "qk3_o1",
            "segment_pass": False,
            "store_final_state": True,
            "unit_beta": False,
            "unit_gates": False,
            "use_initial_state": False,
            "use_state_indices": False,
        },
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
        },
        "kernel": "cake_gdp_211b8da4524ef7521831",
        "kernel_symbol": "kernel_cake_gdp_211b8da4524ef7521831",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 197376,
            "use_pdl": False,
        },
        "library": "cake_gdp_211b8da4524ef7521831",
        "logical": {
            "K": "k",
            "O": "o",
            "Q": "q",
            "V": "v",
            "ainv_chunk_stride": "ainv_chunk_stride",
            "ainv_workspace": "ainv_workspace",
            "beta": "beta",
            "cu_seqlens": "cu_seqlens",
            "gate": "gate",
            "initial_state": "initial_state",
            "initial_state_stride_slot": "initial_state_stride_slot",
            "metadata_i64_mask": "metadata_i64_mask",
            "num_heads": "num_heads",
            "num_householder": "num_householder",
            "num_seqs": "num_seqs",
            "output_slot_indices": "output_slot_indices",
            "output_state": "output_state",
            "output_state_stride_slot": "output_state_stride_slot",
            "scale": "scale",
            "state_indices": "state_indices",
            "tensormap_workspace": "tensormap_workspace",
            "total_tiles": "total_tiles",
            "total_tokens": "total_tokens",
        },
        "role": "prefill",
        "select_rule": {
            "kind": "prefill_flags",
            "long_seq": True,
            "segment_pass": False,
            "store_final_state": True,
            "unit_beta": False,
            "unit_gates": False,
            "use_initial_state": False,
            "use_state_indices": False,
        },
    },
    "cake_gdp_ed0fe549c29bfea0e630": {
        "arches": [
            "sm_90a",
        ],
        "arg_plan": [
            [
                "buffer",
                "Q",
            ],
            [
                "buffer",
                "K",
            ],
            [
                "buffer",
                "V",
            ],
            [
                "buffer",
                "O",
            ],
            [
                "buffer",
                "gate",
            ],
            [
                "buffer",
                "beta",
            ],
            [
                "buffer",
                "cu_seqlens",
            ],
            [
                "buffer",
                "state_indices",
            ],
            [
                "buffer",
                "output_slot_indices",
            ],
            [
                "buffer",
                "initial_state",
            ],
            [
                "buffer",
                "output_state",
            ],
            [
                "buffer",
                "tensormap_workspace",
            ],
            [
                "parameter",
                "initial_state_stride_slot",
            ],
            [
                "parameter",
                "output_state_stride_slot",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "num_seqs",
            ],
            [
                "parameter",
                "total_tokens",
            ],
            [
                "parameter",
                "num_heads",
            ],
            [
                "parameter",
                "num_householder",
            ],
            [
                "parameter",
                "total_tiles",
            ],
            [
                "parameter",
                "metadata_i64_mask",
            ],
            [
                "buffer",
                "ainv_workspace",
            ],
            [
                "parameter",
                "ainv_chunk_stride",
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
        "body": "prefill_sm90_v6",
        "build": {
            "arm": "fork_exact_serial_wl_abo_sl4p_fk_pb_ogu",
            "issue": "A3",
            "kring": 3,
            "long_seq": True,
            "plan": "p32_232_208",
            "ring": "qk3_o1",
            "segment_pass": False,
            "store_final_state": True,
            "unit_beta": False,
            "unit_gates": False,
            "use_initial_state": True,
            "use_state_indices": False,
        },
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
        },
        "kernel": "cake_gdp_ed0fe549c29bfea0e630",
        "kernel_symbol": "kernel_cake_gdp_ed0fe549c29bfea0e630",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 197376,
            "use_pdl": False,
        },
        "library": "cake_gdp_ed0fe549c29bfea0e630",
        "logical": {
            "K": "k",
            "O": "o",
            "Q": "q",
            "V": "v",
            "ainv_chunk_stride": "ainv_chunk_stride",
            "ainv_workspace": "ainv_workspace",
            "beta": "beta",
            "cu_seqlens": "cu_seqlens",
            "gate": "gate",
            "initial_state": "initial_state",
            "initial_state_stride_slot": "initial_state_stride_slot",
            "metadata_i64_mask": "metadata_i64_mask",
            "num_heads": "num_heads",
            "num_householder": "num_householder",
            "num_seqs": "num_seqs",
            "output_slot_indices": "output_slot_indices",
            "output_state": "output_state",
            "output_state_stride_slot": "output_state_stride_slot",
            "scale": "scale",
            "state_indices": "state_indices",
            "tensormap_workspace": "tensormap_workspace",
            "total_tiles": "total_tiles",
            "total_tokens": "total_tokens",
        },
        "role": "prefill",
        "select_rule": {
            "kind": "prefill_flags",
            "long_seq": True,
            "segment_pass": False,
            "store_final_state": True,
            "unit_beta": False,
            "unit_gates": False,
            "use_initial_state": True,
            "use_state_indices": False,
        },
    },
    "cake_gdp_71f8debab3ae18406d42": {
        "arches": [
            "sm_90a",
        ],
        "arg_plan": [
            [
                "buffer",
                "Q",
            ],
            [
                "buffer",
                "K",
            ],
            [
                "buffer",
                "V",
            ],
            [
                "buffer",
                "O",
            ],
            [
                "buffer",
                "gate",
            ],
            [
                "buffer",
                "beta",
            ],
            [
                "buffer",
                "cu_seqlens",
            ],
            [
                "buffer",
                "state_indices",
            ],
            [
                "buffer",
                "output_slot_indices",
            ],
            [
                "buffer",
                "initial_state",
            ],
            [
                "buffer",
                "output_state",
            ],
            [
                "buffer",
                "tensormap_workspace",
            ],
            [
                "parameter",
                "initial_state_stride_slot",
            ],
            [
                "parameter",
                "output_state_stride_slot",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "num_seqs",
            ],
            [
                "parameter",
                "total_tokens",
            ],
            [
                "parameter",
                "num_heads",
            ],
            [
                "parameter",
                "num_householder",
            ],
            [
                "parameter",
                "total_tiles",
            ],
            [
                "parameter",
                "metadata_i64_mask",
            ],
            [
                "buffer",
                "ainv_workspace",
            ],
            [
                "parameter",
                "ainv_chunk_stride",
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
        "body": "prefill_sm90_v6",
        "build": {
            "arm": "fork_exact_serial_wl_abo_sl4p_fk_pb_ogu",
            "issue": "A3",
            "kring": 3,
            "long_seq": True,
            "plan": "p32_232_208",
            "ring": "qk3_o1",
            "segment_pass": False,
            "store_final_state": True,
            "unit_beta": False,
            "unit_gates": False,
            "use_initial_state": True,
            "use_state_indices": True,
        },
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
        },
        "kernel": "cake_gdp_71f8debab3ae18406d42",
        "kernel_symbol": "kernel_cake_gdp_71f8debab3ae18406d42",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 197376,
            "use_pdl": False,
        },
        "library": "cake_gdp_71f8debab3ae18406d42",
        "logical": {
            "K": "k",
            "O": "o",
            "Q": "q",
            "V": "v",
            "ainv_chunk_stride": "ainv_chunk_stride",
            "ainv_workspace": "ainv_workspace",
            "beta": "beta",
            "cu_seqlens": "cu_seqlens",
            "gate": "gate",
            "initial_state": "initial_state",
            "initial_state_stride_slot": "initial_state_stride_slot",
            "metadata_i64_mask": "metadata_i64_mask",
            "num_heads": "num_heads",
            "num_householder": "num_householder",
            "num_seqs": "num_seqs",
            "output_slot_indices": "output_slot_indices",
            "output_state": "output_state",
            "output_state_stride_slot": "output_state_stride_slot",
            "scale": "scale",
            "state_indices": "state_indices",
            "tensormap_workspace": "tensormap_workspace",
            "total_tiles": "total_tiles",
            "total_tokens": "total_tokens",
        },
        "role": "prefill",
        "select_rule": {
            "kind": "prefill_flags",
            "long_seq": True,
            "segment_pass": False,
            "store_final_state": True,
            "unit_beta": False,
            "unit_gates": False,
            "use_initial_state": True,
            "use_state_indices": True,
        },
    },
    "cake_gdp_37c6028c95caba45b1b7": {
        "arches": [
            "sm_90a",
        ],
        "arg_plan": [
            [
                "buffer",
                "Q",
            ],
            [
                "buffer",
                "K",
            ],
            [
                "buffer",
                "V",
            ],
            [
                "buffer",
                "O",
            ],
            [
                "buffer",
                "gate",
            ],
            [
                "buffer",
                "beta",
            ],
            [
                "buffer",
                "cu_seqlens",
            ],
            [
                "buffer",
                "state_indices",
            ],
            [
                "buffer",
                "output_slot_indices",
            ],
            [
                "buffer",
                "initial_state",
            ],
            [
                "buffer",
                "output_state",
            ],
            [
                "buffer",
                "tensormap_workspace",
            ],
            [
                "parameter",
                "initial_state_stride_slot",
            ],
            [
                "parameter",
                "output_state_stride_slot",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "num_seqs",
            ],
            [
                "parameter",
                "total_tokens",
            ],
            [
                "parameter",
                "num_heads",
            ],
            [
                "parameter",
                "num_householder",
            ],
            [
                "parameter",
                "total_tiles",
            ],
            [
                "parameter",
                "metadata_i64_mask",
            ],
            [
                "buffer",
                "ainv_workspace",
            ],
            [
                "parameter",
                "ainv_chunk_stride",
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
        "body": "prefill_sm90_v6",
        "build": {
            "arm": "fork_exact_serial_wl_abo_sl4p_fk_pb_ogu",
            "csr": True,
            "issue": "A3",
            "kring": 3,
            "long_seq": True,
            "plan": "p32_240_232",
            "plan_guard": True,
            "ring": "qk3_o1",
            "segment_pass": False,
            "split_items": True,
            "store_final_state": True,
            "unit_beta": False,
            "unit_gates": False,
            "use_initial_state": False,
            "use_state_indices": False,
        },
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
        },
        "kernel": "cake_gdp_37c6028c95caba45b1b7",
        "kernel_symbol": "kernel_cake_gdp_37c6028c95caba45b1b7",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 198528,
            "use_pdl": False,
        },
        "library": "cake_gdp_37c6028c95caba45b1b7",
        "logical": {
            "K": "k",
            "O": "o",
            "Q": "q",
            "V": "v",
            "ainv_chunk_stride": "ainv_chunk_stride",
            "ainv_workspace": "ainv_workspace",
            "beta": "beta",
            "cu_seqlens": "cu_seqlens",
            "gate": "gate",
            "initial_state": "initial_state",
            "initial_state_stride_slot": "initial_state_stride_slot",
            "metadata_i64_mask": "metadata_i64_mask",
            "num_heads": "num_heads",
            "num_householder": "num_householder",
            "num_seqs": "num_seqs",
            "output_slot_indices": "output_slot_indices",
            "output_state": "output_state",
            "output_state_stride_slot": "output_state_stride_slot",
            "scale": "scale",
            "state_indices": "state_indices",
            "tensormap_workspace": "tensormap_workspace",
            "total_tiles": "total_tiles",
            "total_tokens": "total_tokens",
        },
        "role": "prefill",
        "select_rule": {
            "kind": "prefill_flags",
            "long_seq": True,
            "segment_pass": False,
            "split_items": True,
            "store_final_state": True,
            "unit_beta": False,
            "unit_gates": False,
            "use_initial_state": False,
            "use_state_indices": False,
        },
    },
    "cake_gdp_049e6951574f25e23970": {
        "arches": [
            "sm_90a",
        ],
        "arg_plan": [
            [
                "buffer",
                "Q",
            ],
            [
                "buffer",
                "K",
            ],
            [
                "buffer",
                "V",
            ],
            [
                "buffer",
                "O",
            ],
            [
                "buffer",
                "gate",
            ],
            [
                "buffer",
                "beta",
            ],
            [
                "buffer",
                "cu_seqlens",
            ],
            [
                "buffer",
                "state_indices",
            ],
            [
                "buffer",
                "output_slot_indices",
            ],
            [
                "buffer",
                "initial_state",
            ],
            [
                "buffer",
                "output_state",
            ],
            [
                "buffer",
                "tensormap_workspace",
            ],
            [
                "parameter",
                "initial_state_stride_slot",
            ],
            [
                "parameter",
                "output_state_stride_slot",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "num_seqs",
            ],
            [
                "parameter",
                "total_tokens",
            ],
            [
                "parameter",
                "num_heads",
            ],
            [
                "parameter",
                "num_householder",
            ],
            [
                "parameter",
                "total_tiles",
            ],
            [
                "parameter",
                "metadata_i64_mask",
            ],
            [
                "buffer",
                "ainv_workspace",
            ],
            [
                "parameter",
                "ainv_chunk_stride",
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
        "body": "prefill_sm90_v6",
        "build": {
            "arm": "fork_exact_serial_wl_abo_sl4p_fk_pb_ogu",
            "csr": True,
            "issue": "A3",
            "kring": 3,
            "long_seq": True,
            "plan": "p32_240_232",
            "plan_guard": True,
            "ring": "qk3_o1",
            "segment_pass": False,
            "split_items": True,
            "store_final_state": True,
            "unit_beta": False,
            "unit_gates": False,
            "use_initial_state": True,
            "use_state_indices": False,
        },
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
        },
        "kernel": "cake_gdp_049e6951574f25e23970",
        "kernel_symbol": "kernel_cake_gdp_049e6951574f25e23970",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 198528,
            "use_pdl": False,
        },
        "library": "cake_gdp_049e6951574f25e23970",
        "logical": {
            "K": "k",
            "O": "o",
            "Q": "q",
            "V": "v",
            "ainv_chunk_stride": "ainv_chunk_stride",
            "ainv_workspace": "ainv_workspace",
            "beta": "beta",
            "cu_seqlens": "cu_seqlens",
            "gate": "gate",
            "initial_state": "initial_state",
            "initial_state_stride_slot": "initial_state_stride_slot",
            "metadata_i64_mask": "metadata_i64_mask",
            "num_heads": "num_heads",
            "num_householder": "num_householder",
            "num_seqs": "num_seqs",
            "output_slot_indices": "output_slot_indices",
            "output_state": "output_state",
            "output_state_stride_slot": "output_state_stride_slot",
            "scale": "scale",
            "state_indices": "state_indices",
            "tensormap_workspace": "tensormap_workspace",
            "total_tiles": "total_tiles",
            "total_tokens": "total_tokens",
        },
        "role": "prefill",
        "select_rule": {
            "kind": "prefill_flags",
            "long_seq": True,
            "segment_pass": False,
            "split_items": True,
            "store_final_state": True,
            "unit_beta": False,
            "unit_gates": False,
            "use_initial_state": True,
            "use_state_indices": False,
        },
    },
    "cake_gdp_7958bd9bd60ebbb84526": {
        "arches": [
            "sm_90a",
        ],
        "arg_plan": [
            [
                "buffer",
                "Q",
            ],
            [
                "buffer",
                "K",
            ],
            [
                "buffer",
                "V",
            ],
            [
                "buffer",
                "O",
            ],
            [
                "buffer",
                "gate",
            ],
            [
                "buffer",
                "beta",
            ],
            [
                "buffer",
                "cu_seqlens",
            ],
            [
                "buffer",
                "state_indices",
            ],
            [
                "buffer",
                "output_slot_indices",
            ],
            [
                "buffer",
                "initial_state",
            ],
            [
                "buffer",
                "output_state",
            ],
            [
                "buffer",
                "tensormap_workspace",
            ],
            [
                "parameter",
                "initial_state_stride_slot",
            ],
            [
                "parameter",
                "output_state_stride_slot",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "num_seqs",
            ],
            [
                "parameter",
                "total_tokens",
            ],
            [
                "parameter",
                "num_heads",
            ],
            [
                "parameter",
                "num_householder",
            ],
            [
                "parameter",
                "total_tiles",
            ],
            [
                "parameter",
                "metadata_i64_mask",
            ],
            [
                "buffer",
                "ainv_workspace",
            ],
            [
                "parameter",
                "ainv_chunk_stride",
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
        "body": "prefill_sm90_v6",
        "build": {
            "arm": "fork_exact_serial_wl_abo_sl4p_fk_pb_ogu",
            "csr": True,
            "issue": "A3",
            "kring": 3,
            "long_seq": True,
            "plan": "p32_240_232",
            "plan_guard": True,
            "ring": "qk3_o1",
            "segment_pass": False,
            "split_items": True,
            "store_final_state": True,
            "unit_beta": False,
            "unit_gates": False,
            "use_initial_state": True,
            "use_state_indices": True,
        },
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
        },
        "kernel": "cake_gdp_7958bd9bd60ebbb84526",
        "kernel_symbol": "kernel_cake_gdp_7958bd9bd60ebbb84526",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 198528,
            "use_pdl": False,
        },
        "library": "cake_gdp_7958bd9bd60ebbb84526",
        "logical": {
            "K": "k",
            "O": "o",
            "Q": "q",
            "V": "v",
            "ainv_chunk_stride": "ainv_chunk_stride",
            "ainv_workspace": "ainv_workspace",
            "beta": "beta",
            "cu_seqlens": "cu_seqlens",
            "gate": "gate",
            "initial_state": "initial_state",
            "initial_state_stride_slot": "initial_state_stride_slot",
            "metadata_i64_mask": "metadata_i64_mask",
            "num_heads": "num_heads",
            "num_householder": "num_householder",
            "num_seqs": "num_seqs",
            "output_slot_indices": "output_slot_indices",
            "output_state": "output_state",
            "output_state_stride_slot": "output_state_stride_slot",
            "scale": "scale",
            "state_indices": "state_indices",
            "tensormap_workspace": "tensormap_workspace",
            "total_tiles": "total_tiles",
            "total_tokens": "total_tokens",
        },
        "role": "prefill",
        "select_rule": {
            "kind": "prefill_flags",
            "long_seq": True,
            "segment_pass": False,
            "split_items": True,
            "store_final_state": True,
            "unit_beta": False,
            "unit_gates": False,
            "use_initial_state": True,
            "use_state_indices": True,
        },
    },
    "cake_gdp_476a8a776a1aee990a17": {
        "arches": [
            "sm_90a",
        ],
        "arg_plan": [
            [
                "buffer",
                "Q",
            ],
            [
                "buffer",
                "K",
            ],
            [
                "buffer",
                "V",
            ],
            [
                "buffer",
                "O",
            ],
            [
                "buffer",
                "gate",
            ],
            [
                "buffer",
                "beta",
            ],
            [
                "buffer",
                "cu_seqlens",
            ],
            [
                "buffer",
                "state_indices",
            ],
            [
                "buffer",
                "output_slot_indices",
            ],
            [
                "buffer",
                "initial_state",
            ],
            [
                "buffer",
                "output_state",
            ],
            [
                "buffer",
                "tensormap_workspace",
            ],
            [
                "parameter",
                "initial_state_stride_slot",
            ],
            [
                "parameter",
                "output_state_stride_slot",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "num_seqs",
            ],
            [
                "parameter",
                "total_tokens",
            ],
            [
                "parameter",
                "num_heads",
            ],
            [
                "parameter",
                "num_householder",
            ],
            [
                "parameter",
                "total_tiles",
            ],
            [
                "parameter",
                "metadata_i64_mask",
            ],
            [
                "buffer",
                "ainv_workspace",
            ],
            [
                "parameter",
                "ainv_chunk_stride",
            ],
            [
                "buffer",
                "output_state_indices",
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
        "body": "prefill_sm90_v6",
        "build": {
            "arm": "fork_exact_serial_wl_abo_sl4p_fk_pb_ogu",
            "issue": "A3",
            "kring": 3,
            "long_seq": True,
            "plan": "p32_232_208",
            "ring": "qk3_o1",
            "segment_pass": False,
            "store_final_state": True,
            "unit_beta": False,
            "unit_gates": False,
            "use_initial_state": True,
            "use_output_state_indices": True,
            "use_state_indices": True,
        },
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
        },
        "kernel": "cake_gdp_476a8a776a1aee990a17",
        "kernel_symbol": "kernel_cake_gdp_476a8a776a1aee990a17",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 197376,
            "use_pdl": False,
        },
        "library": "cake_gdp_476a8a776a1aee990a17",
        "logical": {
            "K": "k",
            "O": "o",
            "Q": "q",
            "V": "v",
            "ainv_chunk_stride": "ainv_chunk_stride",
            "ainv_workspace": "ainv_workspace",
            "beta": "beta",
            "cu_seqlens": "cu_seqlens",
            "gate": "gate",
            "initial_state": "initial_state",
            "initial_state_stride_slot": "initial_state_stride_slot",
            "metadata_i64_mask": "metadata_i64_mask",
            "num_heads": "num_heads",
            "num_householder": "num_householder",
            "num_seqs": "num_seqs",
            "output_slot_indices": "output_slot_indices",
            "output_state": "output_state",
            "output_state_indices": "output_state_indices",
            "output_state_stride_slot": "output_state_stride_slot",
            "scale": "scale",
            "state_indices": "state_indices",
            "tensormap_workspace": "tensormap_workspace",
            "total_tiles": "total_tiles",
            "total_tokens": "total_tokens",
        },
        "role": "prefill",
        "select_rule": {
            "kind": "prefill_flags",
            "long_seq": True,
            "segment_pass": False,
            "store_final_state": True,
            "unit_beta": False,
            "unit_gates": False,
            "use_initial_state": True,
            "use_output_state_indices": True,
            "use_state_indices": True,
        },
    },
    "cake_gdp_62174fddd803bf9242d3": {
        "arches": [
            "sm_90a",
        ],
        "arg_plan": [
            [
                "buffer",
                "Q",
            ],
            [
                "buffer",
                "K",
            ],
            [
                "buffer",
                "V",
            ],
            [
                "buffer",
                "O",
            ],
            [
                "buffer",
                "gate",
            ],
            [
                "buffer",
                "beta",
            ],
            [
                "buffer",
                "cu_seqlens",
            ],
            [
                "buffer",
                "state_indices",
            ],
            [
                "buffer",
                "output_slot_indices",
            ],
            [
                "buffer",
                "initial_state",
            ],
            [
                "buffer",
                "output_state",
            ],
            [
                "buffer",
                "tensormap_workspace",
            ],
            [
                "parameter",
                "initial_state_stride_slot",
            ],
            [
                "parameter",
                "output_state_stride_slot",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "num_seqs",
            ],
            [
                "parameter",
                "total_tokens",
            ],
            [
                "parameter",
                "num_heads",
            ],
            [
                "parameter",
                "num_householder",
            ],
            [
                "parameter",
                "total_tiles",
            ],
            [
                "parameter",
                "metadata_i64_mask",
            ],
            [
                "buffer",
                "ainv_workspace",
            ],
            [
                "parameter",
                "ainv_chunk_stride",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "rand_seed",
            ],
            [
                "parameter",
                "philox_rounds",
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
        "body": "prefill_sm90_v6",
        "build": {
            "arm": "fork_exact_serial_wl_abo_sl4p_fk_pb_ogu",
            "issue": "A3",
            "kring": 3,
            "long_seq": True,
            "plan": "p32_232_208",
            "ring": "qk3_o1",
            "segment_pass": False,
            "state_dtype": "bf16",
            "store_final_state": True,
            "unit_beta": False,
            "unit_gates": False,
            "use_initial_state": True,
            "use_output_state_indices": True,
            "use_state_indices": True,
        },
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
        },
        "kernel": "cake_gdp_62174fddd803bf9242d3",
        "kernel_symbol": "kernel_cake_gdp_62174fddd803bf9242d3",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 197376,
            "use_pdl": False,
        },
        "library": "cake_gdp_62174fddd803bf9242d3",
        "logical": {
            "K": "k",
            "O": "o",
            "Q": "q",
            "V": "v",
            "ainv_chunk_stride": "ainv_chunk_stride",
            "ainv_workspace": "ainv_workspace",
            "beta": "beta",
            "cu_seqlens": "cu_seqlens",
            "gate": "gate",
            "initial_state": "initial_state",
            "initial_state_stride_slot": "initial_state_stride_slot",
            "metadata_i64_mask": "metadata_i64_mask",
            "num_heads": "num_heads",
            "num_householder": "num_householder",
            "num_seqs": "num_seqs",
            "output_slot_indices": "output_slot_indices",
            "output_state": "output_state",
            "output_state_indices": "output_state_indices",
            "output_state_stride_slot": "output_state_stride_slot",
            "philox_rounds": "philox_rounds",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "state_indices": "state_indices",
            "tensormap_workspace": "tensormap_workspace",
            "total_tiles": "total_tiles",
            "total_tokens": "total_tokens",
        },
        "role": "prefill",
        "select_rule": {
            "kind": "prefill_flags",
            "long_seq": True,
            "segment_pass": False,
            "store_final_state": True,
            "unit_beta": False,
            "unit_gates": False,
            "use_initial_state": True,
            "use_output_state_indices": True,
            "use_state_indices": True,
        },
    },
    "cake_gdp_560933fb0b3a7443d5f7": {
        "arches": [
            "sm_90a",
        ],
        "arg_plan": [
            [
                "buffer",
                "Q",
            ],
            [
                "buffer",
                "K",
            ],
            [
                "buffer",
                "V",
            ],
            [
                "buffer",
                "O",
            ],
            [
                "buffer",
                "gate",
            ],
            [
                "buffer",
                "beta",
            ],
            [
                "buffer",
                "cu_seqlens",
            ],
            [
                "buffer",
                "state_indices",
            ],
            [
                "buffer",
                "output_slot_indices",
            ],
            [
                "buffer",
                "initial_state",
            ],
            [
                "buffer",
                "output_state",
            ],
            [
                "buffer",
                "tensormap_workspace",
            ],
            [
                "parameter",
                "initial_state_stride_slot",
            ],
            [
                "parameter",
                "output_state_stride_slot",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "num_seqs",
            ],
            [
                "parameter",
                "total_tokens",
            ],
            [
                "parameter",
                "num_heads",
            ],
            [
                "parameter",
                "num_householder",
            ],
            [
                "parameter",
                "total_tiles",
            ],
            [
                "parameter",
                "metadata_i64_mask",
            ],
            [
                "buffer",
                "ainv_workspace",
            ],
            [
                "parameter",
                "ainv_chunk_stride",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "rand_seed",
            ],
            [
                "parameter",
                "philox_rounds",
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
        "body": "prefill_sm90_v6",
        "build": {
            "arm": "fork_exact_serial_wl_abo_sl4p_fk_pb_ogu",
            "issue": "A3",
            "kring": 3,
            "long_seq": True,
            "plan": "p32_232_208",
            "ring": "qk3_o1",
            "segment_pass": False,
            "state_dtype": "f16",
            "store_final_state": True,
            "unit_beta": False,
            "unit_gates": False,
            "use_initial_state": True,
            "use_output_state_indices": True,
            "use_state_indices": True,
        },
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
        },
        "kernel": "cake_gdp_560933fb0b3a7443d5f7",
        "kernel_symbol": "kernel_cake_gdp_560933fb0b3a7443d5f7",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 197376,
            "use_pdl": False,
        },
        "library": "cake_gdp_560933fb0b3a7443d5f7",
        "logical": {
            "K": "k",
            "O": "o",
            "Q": "q",
            "V": "v",
            "ainv_chunk_stride": "ainv_chunk_stride",
            "ainv_workspace": "ainv_workspace",
            "beta": "beta",
            "cu_seqlens": "cu_seqlens",
            "gate": "gate",
            "initial_state": "initial_state",
            "initial_state_stride_slot": "initial_state_stride_slot",
            "metadata_i64_mask": "metadata_i64_mask",
            "num_heads": "num_heads",
            "num_householder": "num_householder",
            "num_seqs": "num_seqs",
            "output_slot_indices": "output_slot_indices",
            "output_state": "output_state",
            "output_state_indices": "output_state_indices",
            "output_state_stride_slot": "output_state_stride_slot",
            "philox_rounds": "philox_rounds",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "state_indices": "state_indices",
            "tensormap_workspace": "tensormap_workspace",
            "total_tiles": "total_tiles",
            "total_tokens": "total_tokens",
        },
        "role": "prefill",
        "select_rule": {
            "kind": "prefill_flags",
            "long_seq": True,
            "segment_pass": False,
            "store_final_state": True,
            "unit_beta": False,
            "unit_gates": False,
            "use_initial_state": True,
            "use_output_state_indices": True,
            "use_state_indices": True,
        },
    },
    "cake_gdp_96833a5d77fc47949c3f": {
        "arches": [
            "sm_90a",
        ],
        "arg_plan": [
            [
                "buffer",
                "Q",
            ],
            [
                "buffer",
                "K",
            ],
            [
                "buffer",
                "V",
            ],
            [
                "buffer",
                "O",
            ],
            [
                "buffer",
                "gate",
            ],
            [
                "buffer",
                "beta",
            ],
            [
                "buffer",
                "cu_seqlens",
            ],
            [
                "buffer",
                "state_indices",
            ],
            [
                "buffer",
                "output_slot_indices",
            ],
            [
                "buffer",
                "initial_state",
            ],
            [
                "buffer",
                "output_state",
            ],
            [
                "buffer",
                "tensormap_workspace",
            ],
            [
                "parameter",
                "initial_state_stride_slot",
            ],
            [
                "parameter",
                "output_state_stride_slot",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "num_seqs",
            ],
            [
                "parameter",
                "total_tokens",
            ],
            [
                "parameter",
                "num_heads",
            ],
            [
                "parameter",
                "num_householder",
            ],
            [
                "parameter",
                "total_tiles",
            ],
            [
                "parameter",
                "metadata_i64_mask",
            ],
            [
                "buffer",
                "ainv_workspace",
            ],
            [
                "parameter",
                "ainv_chunk_stride",
            ],
            [
                "buffer",
                "output_state_indices",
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
        "body": "prefill_sm90_v6",
        "build": {
            "arm": "fork_exact_serial_wl_abo_sl4p_fk_pb_ogu",
            "csr": True,
            "issue": "A3",
            "kring": 3,
            "long_seq": True,
            "plan": "p32_240_232",
            "plan_guard": True,
            "ring": "qk3_o1",
            "segment_pass": False,
            "split_items": True,
            "store_final_state": True,
            "unit_beta": False,
            "unit_gates": False,
            "use_initial_state": True,
            "use_output_state_indices": True,
            "use_state_indices": True,
        },
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
        },
        "kernel": "cake_gdp_96833a5d77fc47949c3f",
        "kernel_symbol": "kernel_cake_gdp_96833a5d77fc47949c3f",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 198528,
            "use_pdl": False,
        },
        "library": "cake_gdp_96833a5d77fc47949c3f",
        "logical": {
            "K": "k",
            "O": "o",
            "Q": "q",
            "V": "v",
            "ainv_chunk_stride": "ainv_chunk_stride",
            "ainv_workspace": "ainv_workspace",
            "beta": "beta",
            "cu_seqlens": "cu_seqlens",
            "gate": "gate",
            "initial_state": "initial_state",
            "initial_state_stride_slot": "initial_state_stride_slot",
            "metadata_i64_mask": "metadata_i64_mask",
            "num_heads": "num_heads",
            "num_householder": "num_householder",
            "num_seqs": "num_seqs",
            "output_slot_indices": "output_slot_indices",
            "output_state": "output_state",
            "output_state_indices": "output_state_indices",
            "output_state_stride_slot": "output_state_stride_slot",
            "scale": "scale",
            "state_indices": "state_indices",
            "tensormap_workspace": "tensormap_workspace",
            "total_tiles": "total_tiles",
            "total_tokens": "total_tokens",
        },
        "role": "prefill",
        "select_rule": {
            "kind": "prefill_flags",
            "long_seq": True,
            "segment_pass": False,
            "split_items": True,
            "store_final_state": True,
            "unit_beta": False,
            "unit_gates": False,
            "use_initial_state": True,
            "use_output_state_indices": True,
            "use_state_indices": True,
        },
    },
    "cake_gdp_81b7da5769816dc00860": {
        "arches": [
            "sm_90a",
        ],
        "arg_plan": [
            [
                "buffer",
                "Q",
            ],
            [
                "buffer",
                "K",
            ],
            [
                "buffer",
                "V",
            ],
            [
                "buffer",
                "O",
            ],
            [
                "buffer",
                "gate",
            ],
            [
                "buffer",
                "beta",
            ],
            [
                "buffer",
                "cu_seqlens",
            ],
            [
                "buffer",
                "state_indices",
            ],
            [
                "buffer",
                "output_slot_indices",
            ],
            [
                "buffer",
                "initial_state",
            ],
            [
                "buffer",
                "output_state",
            ],
            [
                "buffer",
                "tensormap_workspace",
            ],
            [
                "parameter",
                "initial_state_stride_slot",
            ],
            [
                "parameter",
                "output_state_stride_slot",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "num_seqs",
            ],
            [
                "parameter",
                "total_tokens",
            ],
            [
                "parameter",
                "num_heads",
            ],
            [
                "parameter",
                "num_householder",
            ],
            [
                "parameter",
                "total_tiles",
            ],
            [
                "parameter",
                "metadata_i64_mask",
            ],
            [
                "buffer",
                "ainv_workspace",
            ],
            [
                "parameter",
                "ainv_chunk_stride",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "rand_seed",
            ],
            [
                "parameter",
                "philox_rounds",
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
        "body": "prefill_sm90_v6",
        "build": {
            "arm": "fork_exact_serial_wl_abo_sl4p_fk_pb_ogu",
            "csr": True,
            "issue": "A3",
            "kring": 3,
            "long_seq": True,
            "plan": "p32_240_232",
            "plan_guard": True,
            "ring": "qk3_o1",
            "segment_pass": False,
            "split_items": True,
            "state_dtype": "bf16",
            "store_final_state": True,
            "unit_beta": False,
            "unit_gates": False,
            "use_initial_state": True,
            "use_output_state_indices": True,
            "use_state_indices": True,
        },
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
        },
        "kernel": "cake_gdp_81b7da5769816dc00860",
        "kernel_symbol": "kernel_cake_gdp_81b7da5769816dc00860",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 198528,
            "use_pdl": False,
        },
        "library": "cake_gdp_81b7da5769816dc00860",
        "logical": {
            "K": "k",
            "O": "o",
            "Q": "q",
            "V": "v",
            "ainv_chunk_stride": "ainv_chunk_stride",
            "ainv_workspace": "ainv_workspace",
            "beta": "beta",
            "cu_seqlens": "cu_seqlens",
            "gate": "gate",
            "initial_state": "initial_state",
            "initial_state_stride_slot": "initial_state_stride_slot",
            "metadata_i64_mask": "metadata_i64_mask",
            "num_heads": "num_heads",
            "num_householder": "num_householder",
            "num_seqs": "num_seqs",
            "output_slot_indices": "output_slot_indices",
            "output_state": "output_state",
            "output_state_indices": "output_state_indices",
            "output_state_stride_slot": "output_state_stride_slot",
            "philox_rounds": "philox_rounds",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "state_indices": "state_indices",
            "tensormap_workspace": "tensormap_workspace",
            "total_tiles": "total_tiles",
            "total_tokens": "total_tokens",
        },
        "role": "prefill",
        "select_rule": {
            "kind": "prefill_flags",
            "long_seq": True,
            "segment_pass": False,
            "split_items": True,
            "store_final_state": True,
            "unit_beta": False,
            "unit_gates": False,
            "use_initial_state": True,
            "use_output_state_indices": True,
            "use_state_indices": True,
        },
    },
    "cake_gdp_d0e6f84f8cc635c32632": {
        "arches": [
            "sm_90a",
        ],
        "arg_plan": [
            [
                "buffer",
                "Q",
            ],
            [
                "buffer",
                "K",
            ],
            [
                "buffer",
                "V",
            ],
            [
                "buffer",
                "O",
            ],
            [
                "buffer",
                "gate",
            ],
            [
                "buffer",
                "beta",
            ],
            [
                "buffer",
                "cu_seqlens",
            ],
            [
                "buffer",
                "state_indices",
            ],
            [
                "buffer",
                "output_slot_indices",
            ],
            [
                "buffer",
                "initial_state",
            ],
            [
                "buffer",
                "output_state",
            ],
            [
                "buffer",
                "tensormap_workspace",
            ],
            [
                "parameter",
                "initial_state_stride_slot",
            ],
            [
                "parameter",
                "output_state_stride_slot",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "num_seqs",
            ],
            [
                "parameter",
                "total_tokens",
            ],
            [
                "parameter",
                "num_heads",
            ],
            [
                "parameter",
                "num_householder",
            ],
            [
                "parameter",
                "total_tiles",
            ],
            [
                "parameter",
                "metadata_i64_mask",
            ],
            [
                "buffer",
                "ainv_workspace",
            ],
            [
                "parameter",
                "ainv_chunk_stride",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "rand_seed",
            ],
            [
                "parameter",
                "philox_rounds",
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
        "body": "prefill_sm90_v6",
        "build": {
            "arm": "fork_exact_serial_wl_abo_sl4p_fk_pb_ogu",
            "csr": True,
            "issue": "A3",
            "kring": 3,
            "long_seq": True,
            "plan": "p32_240_232",
            "plan_guard": True,
            "ring": "qk3_o1",
            "segment_pass": False,
            "split_items": True,
            "state_dtype": "f16",
            "store_final_state": True,
            "unit_beta": False,
            "unit_gates": False,
            "use_initial_state": True,
            "use_output_state_indices": True,
            "use_state_indices": True,
        },
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
        },
        "kernel": "cake_gdp_d0e6f84f8cc635c32632",
        "kernel_symbol": "kernel_cake_gdp_d0e6f84f8cc635c32632",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 198528,
            "use_pdl": False,
        },
        "library": "cake_gdp_d0e6f84f8cc635c32632",
        "logical": {
            "K": "k",
            "O": "o",
            "Q": "q",
            "V": "v",
            "ainv_chunk_stride": "ainv_chunk_stride",
            "ainv_workspace": "ainv_workspace",
            "beta": "beta",
            "cu_seqlens": "cu_seqlens",
            "gate": "gate",
            "initial_state": "initial_state",
            "initial_state_stride_slot": "initial_state_stride_slot",
            "metadata_i64_mask": "metadata_i64_mask",
            "num_heads": "num_heads",
            "num_householder": "num_householder",
            "num_seqs": "num_seqs",
            "output_slot_indices": "output_slot_indices",
            "output_state": "output_state",
            "output_state_indices": "output_state_indices",
            "output_state_stride_slot": "output_state_stride_slot",
            "philox_rounds": "philox_rounds",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "state_indices": "state_indices",
            "tensormap_workspace": "tensormap_workspace",
            "total_tiles": "total_tiles",
            "total_tokens": "total_tokens",
        },
        "role": "prefill",
        "select_rule": {
            "kind": "prefill_flags",
            "long_seq": True,
            "segment_pass": False,
            "split_items": True,
            "store_final_state": True,
            "unit_beta": False,
            "unit_gates": False,
            "use_initial_state": True,
            "use_output_state_indices": True,
            "use_state_indices": True,
        },
    },
    "cake_gdp_ff55032bc5fdf2697d77": {
        "arches": [
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "buffer",
                "rand_seed",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "philox_rounds",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "splitv",
        "build": {
            "draw_share": True,
            "max_t_steps": 8,
            "num_householder": 3,
            "state_dtype": "f16",
            "t_steps": 1,
            "use_qk_l2norm": True,
            "variant": "splitv8_tile8",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 8,
            "kind": "state_heads",
            "tile_v": 8,
        },
        "kernel": "cake_gdp_ff55032bc5fdf2697d77",
        "kernel_symbol": "kernel_cake_gdp_ff55032bc5fdf2697d77",
        "launch": {
            "block": (
                128,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 2304,
            "use_pdl": False,
        },
        "library": "cake_gdp_ff55032bc5fdf2697d77",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "philox_rounds": "philox_rounds",
            "q": "q",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": {
            "above": 0,
            "at_most": 160,
            "kind": "state_heads_between",
            "rounds_at_least": 5,
        },
    },
    "cake_gdp_4c574be45e595fe98665": {
        "arches": [
            "sm_90a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "buffer",
                "rand_seed",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "philox_rounds",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "max_t_steps": 8,
            "num_householder": 3,
            "state_dtype": "f16",
            "t_steps": 2,
            "use_qk_l2norm": True,
            "variant": "l8r2h",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 2,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_4c574be45e595fe98665",
        "kernel_symbol": "kernel_cake_gdp_4c574be45e595fe98665",
        "launch": {
            "block": (
                128,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 13952,
            "use_pdl": False,
        },
        "library": "cake_gdp_4c574be45e595fe98665",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "philox_rounds": "philox_rounds",
            "q": "q",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": {
            "above": 0,
            "at_most": None,
            "ctas_per_sm_at_most": 2,
            "kind": "state_heads_between",
        },
    },
    "cake_gdp_db30017cc306551537d8": {
        "arches": [
            "sm_90a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "buffer",
                "rand_seed",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "philox_rounds",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "max_t_steps": 8,
            "num_householder": 3,
            "state_dtype": "f16",
            "t_steps": 3,
            "use_qk_l2norm": True,
            "variant": "l8r2h",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 2,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_db30017cc306551537d8",
        "kernel_symbol": "kernel_cake_gdp_db30017cc306551537d8",
        "launch": {
            "block": (
                128,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 16768,
            "use_pdl": False,
        },
        "library": "cake_gdp_db30017cc306551537d8",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "philox_rounds": "philox_rounds",
            "q": "q",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": {
            "above": 0,
            "at_most": None,
            "ctas_per_sm_at_most": 2.5,
            "kind": "state_heads_between",
        },
    },
    "cake_gdp_03fc4d822d2896c11df9": {
        "arches": [
            "sm_90a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "buffer",
                "rand_seed",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "philox_rounds",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "max_t_steps": 8,
            "num_householder": 3,
            "state_dtype": "f16",
            "t_steps": 4,
            "use_qk_l2norm": True,
            "variant": "l8r2h",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 2,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_03fc4d822d2896c11df9",
        "kernel_symbol": "kernel_cake_gdp_03fc4d822d2896c11df9",
        "launch": {
            "block": (
                128,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 19584,
            "use_pdl": False,
        },
        "library": "cake_gdp_03fc4d822d2896c11df9",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "philox_rounds": "philox_rounds",
            "q": "q",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": [
            {
                "above": 0,
                "at_most": None,
                "ctas_per_sm_at_most": 0.5,
                "kind": "state_heads_between",
            },
            {
                "above": 0,
                "at_most": None,
                "ctas_per_sm_above": 0.5,
                "ctas_per_sm_at_most": 1,
                "kind": "state_heads_between",
                "rounds_at_least": 5,
            },
            {
                "above": 0,
                "at_most": None,
                "ctas_per_sm_above": 1,
                "ctas_per_sm_at_most": 2.5,
                "kind": "state_heads_between",
            },
        ],
    },
    "cake_gdp_2bbb0a6eea719d10ec5c": {
        "arches": [
            "sm_90a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "buffer",
                "rand_seed",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "philox_rounds",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "max_t_steps": 8,
            "num_householder": 3,
            "state_dtype": "f16",
            "t_steps": 5,
            "use_qk_l2norm": True,
            "variant": "l8r2h",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 2,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_2bbb0a6eea719d10ec5c",
        "kernel_symbol": "kernel_cake_gdp_2bbb0a6eea719d10ec5c",
        "launch": {
            "block": (
                128,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 22528,
            "use_pdl": False,
        },
        "library": "cake_gdp_2bbb0a6eea719d10ec5c",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "philox_rounds": "philox_rounds",
            "q": "q",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": [
            {
                "above": 0,
                "at_most": None,
                "ctas_per_sm_at_most": 0.5,
                "kind": "state_heads_between",
                "rounds_at_least": 5,
            },
            {
                "above": 0,
                "at_most": None,
                "ctas_per_sm_above": 1,
                "ctas_per_sm_at_most": 1.5,
                "kind": "state_heads_between",
            },
            {
                "above": 0,
                "at_most": None,
                "ctas_per_sm_above": 2,
                "ctas_per_sm_at_most": 2.5,
                "kind": "state_heads_between",
            },
        ],
    },
    "cake_gdp_c26823b0a9a42e400ad0": {
        "arches": [
            "sm_90a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "buffer",
                "rand_seed",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "philox_rounds",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "max_t_steps": 8,
            "num_householder": 3,
            "state_dtype": "f16",
            "t_steps": 6,
            "use_qk_l2norm": True,
            "variant": "l8r2h",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 2,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_c26823b0a9a42e400ad0",
        "kernel_symbol": "kernel_cake_gdp_c26823b0a9a42e400ad0",
        "launch": {
            "block": (
                128,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 25344,
            "use_pdl": False,
        },
        "library": "cake_gdp_c26823b0a9a42e400ad0",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "philox_rounds": "philox_rounds",
            "q": "q",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": [
            {
                "above": 0,
                "at_most": None,
                "ctas_per_sm_at_most": 0.5,
                "kind": "state_heads_between",
            },
            {
                "above": 0,
                "at_most": None,
                "ctas_per_sm_above": 1,
                "ctas_per_sm_at_most": 1.5,
                "kind": "state_heads_between",
            },
        ],
    },
    "cake_gdp_e506863593932b5cf7d2": {
        "arches": [
            "sm_90a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "buffer",
                "rand_seed",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "philox_rounds",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "max_t_steps": 8,
            "num_householder": 3,
            "state_dtype": "f16",
            "t_steps": 7,
            "use_qk_l2norm": True,
            "variant": "l8r2h",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 2,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_e506863593932b5cf7d2",
        "kernel_symbol": "kernel_cake_gdp_e506863593932b5cf7d2",
        "launch": {
            "block": (
                128,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 28160,
            "use_pdl": False,
        },
        "library": "cake_gdp_e506863593932b5cf7d2",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "philox_rounds": "philox_rounds",
            "q": "q",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": [
            {
                "above": 0,
                "at_most": None,
                "ctas_per_sm_at_most": 0.5,
                "kind": "state_heads_between",
            },
            {
                "above": 0,
                "at_most": None,
                "ctas_per_sm_above": 1,
                "ctas_per_sm_at_most": 1.5,
                "kind": "state_heads_between",
            },
        ],
    },
    "cake_gdp_a5f2411d386e80d6c500": {
        "arches": [
            "sm_90a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "buffer",
                "rand_seed",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "philox_rounds",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "max_t_steps": 8,
            "num_householder": 3,
            "state_dtype": "f16",
            "t_steps": 8,
            "use_qk_l2norm": True,
            "variant": "l8r2h",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 2,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_a5f2411d386e80d6c500",
        "kernel_symbol": "kernel_cake_gdp_a5f2411d386e80d6c500",
        "launch": {
            "block": (
                128,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 30976,
            "use_pdl": False,
        },
        "library": "cake_gdp_a5f2411d386e80d6c500",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "philox_rounds": "philox_rounds",
            "q": "q",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": [
            {
                "above": 0,
                "at_most": None,
                "ctas_per_sm_at_most": 0.5,
                "kind": "state_heads_between",
            },
            {
                "above": 0,
                "at_most": None,
                "ctas_per_sm_above": 1,
                "ctas_per_sm_at_most": 1.5,
                "kind": "state_heads_between",
            },
        ],
    },
    "cake_gdp_0e9af5fb535caec5f960": {
        "arches": [
            "sm_90a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "buffer",
                "rand_seed",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "philox_rounds",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "max_t_steps": 8,
            "num_householder": 3,
            "state_dtype": "f16",
            "t_steps": 16,
            "use_qk_l2norm": True,
            "variant": "l8r2h",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 2,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_0e9af5fb535caec5f960",
        "kernel_symbol": "kernel_cake_gdp_0e9af5fb535caec5f960",
        "launch": {
            "block": (
                128,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 53632,
            "use_pdl": False,
        },
        "library": "cake_gdp_0e9af5fb535caec5f960",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "philox_rounds": "philox_rounds",
            "q": "q",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": [
            {
                "above": 0,
                "at_most": None,
                "ctas_per_sm_at_most": 0.5,
                "kind": "state_heads_between",
            },
            {
                "above": 0,
                "at_most": None,
                "ctas_per_sm_above": 1,
                "ctas_per_sm_at_most": 1.5,
                "kind": "state_heads_between",
            },
        ],
    },
    "cake_gdp_527260b8ec384f213efd": {
        "arches": [
            "sm_90a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "buffer",
                "rand_seed",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "philox_rounds",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "max_t_steps": 16,
            "num_householder": 1,
            "state_dtype": "f16",
            "t_steps": None,
            "use_qk_l2norm": True,
            "variant": "l8r2h",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 2,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_527260b8ec384f213efd",
        "kernel_symbol": "kernel_cake_gdp_527260b8ec384f213efd",
        "launch": {
            "block": (
                128,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 28928,
            "use_pdl": False,
        },
        "library": "cake_gdp_527260b8ec384f213efd",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "philox_rounds": "philox_rounds",
            "q": "q",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": {
            "above": 0,
            "at_most": None,
            "ctas_per_sm_at_most": 2.5,
            "kind": "state_heads_between",
        },
    },
    "cake_gdp_09db3ffab8d0378caa18": {
        "arches": [
            "sm_90a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "buffer",
                "rand_seed",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "philox_rounds",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "max_t_steps": 16,
            "num_householder": 2,
            "state_dtype": "f16",
            "t_steps": None,
            "use_qk_l2norm": True,
            "variant": "l8r2h",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 2,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_09db3ffab8d0378caa18",
        "kernel_symbol": "kernel_cake_gdp_09db3ffab8d0378caa18",
        "launch": {
            "block": (
                128,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 41344,
            "use_pdl": False,
        },
        "library": "cake_gdp_09db3ffab8d0378caa18",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "philox_rounds": "philox_rounds",
            "q": "q",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": {
            "above": 0,
            "at_most": None,
            "ctas_per_sm_at_most": 2.5,
            "kind": "state_heads_between",
        },
    },
    "cake_gdp_ce8bf154da25575debfc": {
        "arches": [
            "sm_90a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "buffer",
                "rand_seed",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "philox_rounds",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "max_t_steps": 16,
            "num_householder": 3,
            "state_dtype": "f16",
            "t_steps": None,
            "use_qk_l2norm": True,
            "variant": "l8r2h",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 2,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_ce8bf154da25575debfc",
        "kernel_symbol": "kernel_cake_gdp_ce8bf154da25575debfc",
        "launch": {
            "block": (
                128,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 53632,
            "use_pdl": False,
        },
        "library": "cake_gdp_ce8bf154da25575debfc",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "philox_rounds": "philox_rounds",
            "q": "q",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": {
            "above": 0,
            "at_most": None,
            "ctas_per_sm_at_most": 2,
            "kind": "state_heads_between",
        },
    },
    "cake_gdp_1654ec2bd9e2b4374ad9": {
        "arches": [
            "sm_90a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "state",
            ],
            [
                "buffer",
                "A_log",
            ],
            [
                "buffer",
                "a",
            ],
            [
                "buffer",
                "dt_bias",
            ],
            [
                "buffer",
                "b",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "initial_state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "ssm_state_indices",
            ],
            [
                "buffer",
                "rand_seed",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "num_tokens",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "disable_state_update",
            ],
            [
                "parameter",
                "use_ssm_state_indices",
            ],
            [
                "parameter",
                "philox_rounds",
            ],
            [
                "parameter",
                "lower_bound",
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
        "body": "lanerow",
        "build": {
            "max_t_steps": 16,
            "num_householder": 4,
            "state_dtype": "f16",
            "t_steps": None,
            "use_qk_l2norm": True,
            "variant": "l8r2h",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 2,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_1654ec2bd9e2b4374ad9",
        "kernel_symbol": "kernel_cake_gdp_1654ec2bd9e2b4374ad9",
        "launch": {
            "block": (
                128,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 66048,
            "use_pdl": False,
        },
        "library": "cake_gdp_1654ec2bd9e2b4374ad9",
        "logical": {
            "A_log": "A_log",
            "a": "a",
            "b": "b",
            "disable_state_update": "disable_state_update",
            "dt_bias": "dt_bias",
            "heads": "heads",
            "initial_state_indices": "initial_state_indices",
            "k": "k",
            "lower_bound": "lower_bound",
            "num_tokens": "num_tokens",
            "out": "out",
            "output_state_indices": "output_state_indices",
            "philox_rounds": "philox_rounds",
            "q": "q",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "ssm_state_indices": "ssm_state_indices",
            "state": "state",
            "use_ssm_state_indices": "use_ssm_state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": {
            "above": 0,
            "at_most": None,
            "ctas_per_sm_at_most": 1.5,
            "kind": "state_heads_between",
        },
    },
    "cake_gdp_c78137b48d0016494dfd": {
        "arches": [
            "sm_100a",
        ],
        "arg_plan": [
            ["buffer", "Q"],
            ["buffer", "K"],
            ["buffer", "V"],
            ["buffer", "O"],
            ["buffer", "Omap"],
            ["buffer", "tmap_ws"],
            ["buffer", "gate"],
            ["buffer", "beta"],
            ["buffer", "cu_seqlens"],
            ["buffer", "items"],
            ["buffer", "initial_state"],
            ["buffer", "output_state"],
            ["parameter", "state_stride_slot"],
            ["parameter", "scale"],
            ["parameter", "num_items"],
            ["parameter", "total_tokens"],
            ["parameter", "num_heads"],
            ["parameter", "num_householder"],
            ["parameter", "flags"],
            ["buffer", "split_ws"],
            ["parameter", "num_seqs"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "body": "prefill_bw_v6",
        "build": {
            "align": "r2+ctr+tmaw+r3+r3w+qs+c6a+c7+c3+bfold+ord+iss+sa+nomask+yh+yp+vyh+vyp+bdiag+tailc+sepk+sepa+ubeta",
            "arm": "full",
            "cg0": "lock",
            "cp": False,
            "csr": False,
            "diet": "issuer_compact+roll_ah",
            "dispatch": False,
            "du_split_issue": False,
            "fused": "m128",
            "gate_tab": True,
            "householders": 3,
            "inverse": "c",
            "iss_order": "m3m4",
            "ostore": "tma",
            "plan_guard": True,
            "regs": None,
            "scan": "iii",
            "split_du": False,
            "split_items": False,
            "split_thr": -48.0,
            "split_warmup": 8,
            "stamps": "none",
            "vsplit": False,
            "with_beta": True,
            "xh": False,
        },
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
        },
        "kernel": "cake_gdp_c78137b48d0016494dfd",
        "kernel_symbol": "kernel_cake_gdp_c78137b48d0016494dfd",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 225408,
            "use_pdl": False,
        },
        "library": "cake_gdp_c78137b48d0016494dfd",
        "logical": {
            "K": "k",
            "O": "o",
            "Omap": "o",
            "Q": "q",
            "V": "v",
            "beta": "beta",
            "cu_seqlens": "cu_seqlens",
            "flags": "flags",
            "gate": "gate",
            "initial_state": "initial_state",
            "items": "items",
            "num_heads": "num_heads",
            "num_householder": "num_householder",
            "num_items": "num_items",
            "num_seqs": "num_seqs",
            "output_state": "output_state",
            "scale": "scale",
            "split_ws": "split_workspace",
            "state_stride_slot": "state_stride_slot",
            "tmap_ws": "tensormap_workspace",
            "total_tokens": "total_tokens",
        },
        "role": "prefill",
        "select_rule": {
            "kind": "v6_launch",
            "split_items": False,
        },
    },
    "cake_gdp_fea6177f82937d647f00": {
        "arches": [
            "sm_100a",
        ],
        "arg_plan": [
            ["buffer", "Q"],
            ["buffer", "K"],
            ["buffer", "V"],
            ["buffer", "O"],
            ["buffer", "Omap"],
            ["buffer", "tmap_ws"],
            ["buffer", "gate"],
            ["buffer", "beta"],
            ["buffer", "cu_seqlens"],
            ["buffer", "items"],
            ["buffer", "initial_state"],
            ["buffer", "output_state"],
            ["parameter", "state_stride_slot"],
            ["parameter", "scale"],
            ["parameter", "num_items"],
            ["parameter", "total_tokens"],
            ["parameter", "num_heads"],
            ["parameter", "num_householder"],
            ["parameter", "flags"],
            ["buffer", "split_ws"],
            ["parameter", "num_seqs"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "body": "prefill_bw_v6",
        "build": {
            "align": "r2+ctr+tmaw+r3+r3w+qs+c6a+c7+c3+bfold+ord+iss+sa+nomask+yh+yp+vyh+vyp+bdiag+tailc+sepk+sepa+ubeta",
            "arm": "full",
            "cg0": "lock",
            "cp": False,
            "csr": False,
            "diet": "issuer_compact+roll_ah",
            "dispatch": False,
            "du_split_issue": False,
            "fused": "m128",
            "gate_tab": True,
            "householders": 3,
            "inverse": "c",
            "iss_order": "m3m4",
            "ostore": "tma",
            "pdl_wait": True,
            "plan_guard": True,
            "regs": None,
            "scan": "iii",
            "split_du": False,
            "split_items": False,
            "split_thr": -48.0,
            "split_warmup": 8,
            "stamps": "none",
            "vsplit": False,
            "with_beta": True,
            "xh": False,
        },
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
        },
        "kernel": "cake_gdp_fea6177f82937d647f00",
        "kernel_symbol": "kernel_cake_gdp_fea6177f82937d647f00",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 225408,
            "use_pdl": True,
        },
        "library": "cake_gdp_fea6177f82937d647f00",
        "logical": {
            "K": "k",
            "O": "o",
            "Omap": "o",
            "Q": "q",
            "V": "v",
            "beta": "beta",
            "cu_seqlens": "cu_seqlens",
            "flags": "flags",
            "gate": "gate",
            "initial_state": "initial_state",
            "items": "items",
            "num_heads": "num_heads",
            "num_householder": "num_householder",
            "num_items": "num_items",
            "num_seqs": "num_seqs",
            "output_state": "output_state",
            "scale": "scale",
            "split_ws": "split_workspace",
            "state_stride_slot": "state_stride_slot",
            "tmap_ws": "tensormap_workspace",
            "total_tokens": "total_tokens",
        },
        "role": "prefill",
        "select_rule": {
            "kind": "v6_launch",
            "split_items": False,
        },
    },
    "cake_gdp_e5df0141eb85dc564dca": {
        "arches": [
            "sm_100a",
        ],
        "arg_plan": [
            ["buffer", "Q"],
            ["buffer", "K"],
            ["buffer", "V"],
            ["buffer", "O"],
            ["buffer", "Omap"],
            ["buffer", "tmap_ws"],
            ["buffer", "gate"],
            ["buffer", "beta"],
            ["buffer", "cu_seqlens"],
            ["buffer", "items"],
            ["buffer", "initial_state"],
            ["buffer", "output_state"],
            ["parameter", "state_stride_slot"],
            ["parameter", "scale"],
            ["parameter", "num_items"],
            ["parameter", "total_tokens"],
            ["parameter", "num_heads"],
            ["parameter", "num_householder"],
            ["parameter", "flags"],
            ["buffer", "split_ws"],
            ["parameter", "num_seqs"],
            ["buffer", "tws"],
            ["buffer", "cws"],
            ["parameter", "tcap"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "body": "prefill_bw_v6",
        "build": {
            "align": "r2+ctr+tmaw+r3+r3w+qs+c6a+c7+c3+bfold+ord+iss+sa+nomask+yh+yp+vyh+vyp+bdiag+tailc+sepk+sepa+ubeta",
            "arm": "full",
            "cg0": "lock",
            "cp": False,
            "csr": False,
            "diet": "issuer_compact+roll_ah",
            "dispatch": False,
            "du_split_issue": False,
            "fused": "m128",
            "gate_tab": True,
            "householders": 3,
            "inverse": "c",
            "iss_order": "m3m4",
            "ostore": "tma",
            "plan_guard": True,
            "regs": [232, 232, 40],
            "scan": "iii",
            "split_du": False,
            "split_items": False,
            "split_thr": -48.0,
            "split_warmup": 8,
            "stamps": "none",
            "vsplit": False,
            "with_beta": True,
            "xh": False,
            "zi": "exact",
            "zx_cv": 3,
            "zx_ns": 2,
            "zx_route": True,
            "zx_z0": True,
            "zx_z0s": True,
        },
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
        },
        "kernel": "cake_gdp_e5df0141eb85dc564dca",
        "kernel_symbol": "kernel_cake_gdp_e5df0141eb85dc564dca",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 232448,
            "use_pdl": False,
        },
        "library": "cake_gdp_e5df0141eb85dc564dca",
        "logical": {
            "K": "k",
            "O": "o",
            "Omap": "o",
            "Q": "q",
            "V": "v",
            "beta": "beta",
            "cu_seqlens": "cu_seqlens",
            "cws": "zx_workspace",
            "flags": "flags",
            "gate": "gate",
            "initial_state": "initial_state",
            "items": "items",
            "num_heads": "num_heads",
            "num_householder": "num_householder",
            "num_items": "num_items",
            "num_seqs": "num_seqs",
            "output_state": "output_state",
            "scale": "scale",
            "split_ws": "split_workspace",
            "state_stride_slot": "state_stride_slot",
            "tcap": "zx_tile_capacity",
            "tmap_ws": "tensormap_workspace",
            "total_tokens": "total_tokens",
            "tws": "zx_tile_workspace",
        },
        "role": "prefill",
        "select_rule": {
            "kind": "v6_launch",
            "split_items": False,
        },
    },
    "cake_gdp_234cff0b2f8cb26ccd3a": {
        "arches": [
            "sm_100a",
        ],
        "arg_plan": [
            ["buffer", "Q"],
            ["buffer", "K"],
            ["buffer", "V"],
            ["buffer", "O"],
            ["buffer", "Omap"],
            ["buffer", "tmap_ws"],
            ["buffer", "gate"],
            ["buffer", "beta"],
            ["buffer", "cu_seqlens"],
            ["buffer", "items"],
            ["buffer", "initial_state"],
            ["buffer", "output_state"],
            ["parameter", "state_stride_slot"],
            ["parameter", "scale"],
            ["parameter", "num_items"],
            ["parameter", "total_tokens"],
            ["parameter", "num_heads"],
            ["parameter", "num_householder"],
            ["parameter", "flags"],
            ["buffer", "split_ws"],
            ["parameter", "num_seqs"],
            ["buffer", "tws"],
            ["buffer", "cws"],
            ["parameter", "tcap"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "body": "prefill_bw_v6",
        "build": {
            "align": "r2+ctr+tmaw+r3+r3w+qs+c6a+c7+c3+bfold+ord+iss+sa+nomask+yh+yp+vyh+vyp+bdiag+tailc+sepk+sepa+ubeta",
            "arm": "full",
            "cg0": "lock",
            "cp": False,
            "csr": False,
            "diet": "issuer_compact+roll_ah",
            "dispatch": False,
            "du_split_issue": False,
            "fused": "m128",
            "gate_tab": True,
            "householders": 3,
            "inverse": "c",
            "iss_order": "m3m4",
            "ostore": "tma",
            "plan_guard": True,
            "regs": [232, 232, 40],
            "scan": "iii",
            "split_du": False,
            "split_items": False,
            "split_thr": -48.0,
            "split_warmup": 8,
            "stamps": "none",
            "vsplit": False,
            "with_beta": True,
            "xh": False,
            "zi": "exact",
            "zx_cv": 3,
            "zx_mi": True,
            "zx_ns": 2,
            "zx_route": True,
            "zx_z0": True,
            "zx_z0s": True,
        },
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
        },
        "kernel": "cake_gdp_234cff0b2f8cb26ccd3a",
        "kernel_symbol": "kernel_cake_gdp_234cff0b2f8cb26ccd3a",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 232448,
            "use_pdl": False,
        },
        "library": "cake_gdp_234cff0b2f8cb26ccd3a",
        "logical": {
            "K": "k",
            "O": "o",
            "Omap": "o",
            "Q": "q",
            "V": "v",
            "beta": "beta",
            "cu_seqlens": "cu_seqlens",
            "cws": "zx_workspace",
            "flags": "flags",
            "gate": "gate",
            "initial_state": "initial_state",
            "items": "items",
            "num_heads": "num_heads",
            "num_householder": "num_householder",
            "num_items": "num_items",
            "num_seqs": "num_seqs",
            "output_state": "output_state",
            "scale": "scale",
            "split_ws": "split_workspace",
            "state_stride_slot": "state_stride_slot",
            "tcap": "zx_tile_capacity",
            "tmap_ws": "tensormap_workspace",
            "total_tokens": "total_tokens",
            "tws": "zx_tile_workspace",
        },
        "role": "prefill",
        "select_rule": {
            "kind": "v6_launch",
            "split_items": False,
        },
    },
    "cake_gdp_b7fd2bdb74c24273e2d1": {
        "arches": [
            "sm_100a",
        ],
        "arg_plan": [
            ["buffer", "Q"],
            ["buffer", "K"],
            ["buffer", "V"],
            ["buffer", "O"],
            ["buffer", "Omap"],
            ["buffer", "tmap_ws"],
            ["buffer", "gate"],
            ["buffer", "beta"],
            ["buffer", "cu_seqlens"],
            ["buffer", "items"],
            ["buffer", "initial_state"],
            ["buffer", "output_state"],
            ["parameter", "state_stride_slot"],
            ["parameter", "scale"],
            ["parameter", "num_items"],
            ["parameter", "total_tokens"],
            ["parameter", "num_heads"],
            ["parameter", "num_householder"],
            ["parameter", "flags"],
            ["buffer", "split_ws"],
            ["parameter", "num_seqs"],
            ["buffer", "tws"],
            ["buffer", "cws"],
            ["parameter", "tcap"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "body": "prefill_bw_v6",
        "build": {
            "align": "r2+ctr+tmaw+r3+r3w+qs+c6a+c7+c3+bfold+ord+iss+sa+nomask+yh+yp+vyh+vyp+bdiag+tailc+sepk+sepa+ubeta",
            "arm": "full",
            "cg0": "lock",
            "cp": False,
            "csr": False,
            "diet": "issuer_compact+roll_ah",
            "dispatch": False,
            "du_split_issue": False,
            "fused": "m128",
            "gate_tab": True,
            "householders": 3,
            "inverse": "c",
            "iss_order": "m3m4",
            "ostore": "tma",
            "plan_guard": True,
            "regs": [232, 232, 40],
            "scan": "iii",
            "split_du": False,
            "split_items": False,
            "split_thr": -48.0,
            "split_warmup": 8,
            "stamps": "none",
            "vsplit": False,
            "with_beta": True,
            "xh": False,
            "zi": "exact",
            "zx_cv": 3,
            "zx_ns": 4,
            "zx_route": True,
            "zx_z0": True,
            "zx_z0s": True,
        },
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
        },
        "kernel": "cake_gdp_b7fd2bdb74c24273e2d1",
        "kernel_symbol": "kernel_cake_gdp_b7fd2bdb74c24273e2d1",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 232448,
            "use_pdl": False,
        },
        "library": "cake_gdp_b7fd2bdb74c24273e2d1",
        "logical": {
            "K": "k",
            "O": "o",
            "Omap": "o",
            "Q": "q",
            "V": "v",
            "beta": "beta",
            "cu_seqlens": "cu_seqlens",
            "cws": "zx_workspace",
            "flags": "flags",
            "gate": "gate",
            "initial_state": "initial_state",
            "items": "items",
            "num_heads": "num_heads",
            "num_householder": "num_householder",
            "num_items": "num_items",
            "num_seqs": "num_seqs",
            "output_state": "output_state",
            "scale": "scale",
            "split_ws": "split_workspace",
            "state_stride_slot": "state_stride_slot",
            "tcap": "zx_tile_capacity",
            "tmap_ws": "tensormap_workspace",
            "total_tokens": "total_tokens",
            "tws": "zx_tile_workspace",
        },
        "role": "prefill",
        "select_rule": {
            "kind": "v6_launch",
            "split_items": False,
        },
    },
    "cake_gdp_94a25162f6a0185a9748": {
        "arches": [
            "sm_100a",
        ],
        "arg_plan": [
            ["buffer", "Q"],
            ["buffer", "K"],
            ["buffer", "V"],
            ["buffer", "O"],
            ["buffer", "Omap"],
            ["buffer", "tmap_ws"],
            ["buffer", "gate"],
            ["buffer", "beta"],
            ["buffer", "cu_seqlens"],
            ["buffer", "items"],
            ["buffer", "initial_state"],
            ["buffer", "output_state"],
            ["parameter", "state_stride_slot"],
            ["parameter", "scale"],
            ["parameter", "num_items"],
            ["parameter", "total_tokens"],
            ["parameter", "num_heads"],
            ["parameter", "num_householder"],
            ["parameter", "flags"],
            ["buffer", "split_ws"],
            ["parameter", "num_seqs"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "body": "prefill_bw_v6",
        "build": {
            "align": "r2+ctr+tmaw+r3+r3w+qs+c6a+c7+c3+bfold+ord+iss+sa+nomask+yh+yp+vyh+vyp+bdiag+sepk+sepa+ubeta",
            "arm": "full",
            "cg0": "lock",
            "cp": False,
            "csr": True,
            "diet": "issuer_compact+roll_ah",
            "dispatch": False,
            "du_split_issue": False,
            "fused": "m128",
            "gate_tab": True,
            "householders": 3,
            "inverse": "c",
            "iss_order": "m3m4",
            "ostore": "tma",
            "plan_guard": True,
            "regs": None,
            "scan": "iii",
            "split_du": False,
            "split_items": True,
            "split_thr": -14.43,
            "split_warmup": 256,
            "stamps": "none",
            "vsplit": False,
            "with_beta": True,
            "xh": False,
        },
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
        },
        "kernel": "cake_gdp_94a25162f6a0185a9748",
        "kernel_symbol": "kernel_cake_gdp_94a25162f6a0185a9748",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 225408,
            "use_pdl": False,
        },
        "library": "cake_gdp_94a25162f6a0185a9748",
        "logical": {
            "K": "k",
            "O": "o",
            "Omap": "o",
            "Q": "q",
            "V": "v",
            "beta": "beta",
            "cu_seqlens": "cu_seqlens",
            "flags": "flags",
            "gate": "gate",
            "initial_state": "initial_state",
            "items": "items",
            "num_heads": "num_heads",
            "num_householder": "num_householder",
            "num_items": "num_items",
            "num_seqs": "num_seqs",
            "output_state": "output_state",
            "scale": "scale",
            "split_ws": "split_workspace",
            "state_stride_slot": "state_stride_slot",
            "tmap_ws": "tensormap_workspace",
            "total_tokens": "total_tokens",
        },
        "role": "prefill",
        "select_rule": {
            "kind": "v6_launch",
            "split_items": True,
        },
    },
    "cake_gdp_87b1bea659d4ad7966bc": {
        "arches": [
            "sm_100a",
        ],
        "arg_plan": [
            ["buffer", "Q"],
            ["buffer", "K"],
            ["buffer", "V"],
            ["buffer", "O"],
            ["buffer", "Omap"],
            ["buffer", "tmap_ws"],
            ["buffer", "gate"],
            ["buffer", "beta"],
            ["buffer", "cu_seqlens"],
            ["buffer", "items"],
            ["buffer", "initial_state"],
            ["buffer", "output_state"],
            ["parameter", "state_stride_slot"],
            ["parameter", "scale"],
            ["parameter", "num_items"],
            ["parameter", "total_tokens"],
            ["parameter", "num_heads"],
            ["parameter", "num_householder"],
            ["parameter", "flags"],
            ["buffer", "split_ws"],
            ["parameter", "num_seqs"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "body": "prefill_bw_v6",
        "build": {
            "align": "r2+ctr+tmaw+r3+r3w+qs+c6a+c7+c3+bfold+ord+iss+sa+nomask+yh+yp+vyh+vyp+bdiag+sepk+sepa+ubeta",
            "arm": "full",
            "cg0": "lock",
            "cp": False,
            "csr": True,
            "diet": "issuer_compact+roll_ah",
            "dispatch": False,
            "du_split_issue": False,
            "fused": "m128",
            "gate_tab": True,
            "householders": 3,
            "inverse": "c",
            "iss_order": "m3m4",
            "ostore": "tma",
            "pdl_wait": True,
            "plan_guard": True,
            "regs": None,
            "scan": "iii",
            "split_du": False,
            "split_items": True,
            "split_thr": -14.43,
            "split_warmup": 256,
            "stamps": "none",
            "vsplit": False,
            "with_beta": True,
            "xh": False,
        },
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
        },
        "kernel": "cake_gdp_87b1bea659d4ad7966bc",
        "kernel_symbol": "kernel_cake_gdp_87b1bea659d4ad7966bc",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 225408,
            "use_pdl": True,
        },
        "library": "cake_gdp_87b1bea659d4ad7966bc",
        "logical": {
            "K": "k",
            "O": "o",
            "Omap": "o",
            "Q": "q",
            "V": "v",
            "beta": "beta",
            "cu_seqlens": "cu_seqlens",
            "flags": "flags",
            "gate": "gate",
            "initial_state": "initial_state",
            "items": "items",
            "num_heads": "num_heads",
            "num_householder": "num_householder",
            "num_items": "num_items",
            "num_seqs": "num_seqs",
            "output_state": "output_state",
            "scale": "scale",
            "split_ws": "split_workspace",
            "state_stride_slot": "state_stride_slot",
            "tmap_ws": "tensormap_workspace",
            "total_tokens": "total_tokens",
        },
        "role": "prefill",
        "select_rule": {
            "kind": "v6_launch",
            "split_items": True,
        },
    },
    "cake_gdp_0b7627d1b3b2bad48c4c": {
        "arches": [
            "sm_100a",
        ],
        "arg_plan": [
            ["buffer", "Q"],
            ["buffer", "K"],
            ["buffer", "V"],
            ["buffer", "O"],
            ["buffer", "Omap"],
            ["buffer", "tmap_ws"],
            ["buffer", "gate"],
            ["buffer", "beta"],
            ["buffer", "cu_seqlens"],
            ["buffer", "items"],
            ["buffer", "initial_state"],
            ["buffer", "output_state"],
            ["parameter", "state_stride_slot"],
            ["parameter", "scale"],
            ["parameter", "num_items"],
            ["parameter", "total_tokens"],
            ["parameter", "num_heads"],
            ["parameter", "num_householder"],
            ["parameter", "flags"],
            ["buffer", "split_ws"],
            ["parameter", "num_seqs"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "body": "prefill_bw_v6",
        "build": {
            "alt": "warm",
            "align": "r2+ctr+tmaw+r3+r3w+qs+c6a+c7+c3+bfold+ord+iss+sa+nomask+yh+yp+vyh+vyp+bdiag+sepk+sepa+ubeta",
            "arm": "full",
            "cg0": "lock",
            "cp": False,
            "csr": True,
            "diet": "issuer_compact+roll_ah",
            "dispatch": False,
            "du_split_issue": False,
            "fused": "m128",
            "gate_tab": True,
            "householders": 3,
            "inverse": "c",
            "iss_order": "m3m4",
            "ostore": "tma",
            "plan_guard": True,
            "regs": None,
            "scan": "iii",
            "split_du": False,
            "split_items": True,
            "split_thr": -14.43,
            "split_warmup": 256,
            "stamps": "none",
            "vsplit": False,
            "with_beta": True,
            "xh": False,
        },
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
        },
        "kernel": "cake_gdp_0b7627d1b3b2bad48c4c",
        "kernel_symbol": "kernel_cake_gdp_0b7627d1b3b2bad48c4c",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 225408,
            "use_pdl": False,
        },
        "library": "cake_gdp_0b7627d1b3b2bad48c4c",
        "logical": {
            "K": "k",
            "O": "o",
            "Omap": "o",
            "Q": "q",
            "V": "v",
            "beta": "beta",
            "cu_seqlens": "cu_seqlens",
            "flags": "flags",
            "gate": "gate",
            "initial_state": "initial_state",
            "items": "items",
            "num_heads": "num_heads",
            "num_householder": "num_householder",
            "num_items": "num_items",
            "num_seqs": "num_seqs",
            "output_state": "output_state",
            "scale": "scale",
            "split_ws": "split_workspace",
            "state_stride_slot": "state_stride_slot",
            "tmap_ws": "tensormap_workspace",
            "total_tokens": "total_tokens",
        },
        "role": "prefill",
        "select_rule": {
            "alt": "warm",
            "kind": "v6_launch",
            "split_items": True,
        },
    },
    "cake_gdp_a8e76c613dc497836f81": {
        "arches": [
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "Q"],
            ["buffer", "K"],
            ["buffer", "V"],
            ["buffer", "O"],
            ["buffer", "Omap"],
            ["buffer", "tmap_ws"],
            ["buffer", "gate"],
            ["buffer", "beta"],
            ["buffer", "cu_seqlens"],
            ["buffer", "items"],
            ["buffer", "initial_state"],
            ["buffer", "output_state"],
            ["parameter", "state_stride_slot"],
            ["parameter", "scale"],
            ["parameter", "num_items"],
            ["parameter", "total_tokens"],
            ["parameter", "num_heads"],
            ["parameter", "num_householder"],
            ["parameter", "flags"],
            ["buffer", "split_ws"],
            ["parameter", "num_seqs"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "body": "prefill_bw_v6",
        "build": {
            "align": "r2+ctr+tmaw+r3+r3w+qs+c6a+c7+c3+bfold+ord+iss+sa+nomask+yh+yp+bdiag+tailc+sepk+sepa+ubeta",
            "arm": "full",
            "cg0": "lock",
            "cp": False,
            "csr": False,
            "diet": "issuer_compact+roll_ah",
            "dispatch": False,
            "du_split_issue": False,
            "fused": "m128",
            "gate_tab": True,
            "householders": 3,
            "inverse": "c",
            "iss_order": "m3m4",
            "ostore": "tma",
            "plan_guard": True,
            "regs": None,
            "scan": "iii",
            "split_du": False,
            "split_items": False,
            "split_thr": -48.0,
            "split_warmup": 8,
            "stamps": "none",
            "vsplit": False,
            "with_beta": True,
            "xh": False,
        },
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
        },
        "kernel": "cake_gdp_a8e76c613dc497836f81",
        "kernel_symbol": "kernel_cake_gdp_a8e76c613dc497836f81",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 225408,
            "use_pdl": False,
        },
        "library": "cake_gdp_a8e76c613dc497836f81",
        "logical": {
            "K": "k",
            "O": "o",
            "Omap": "o",
            "Q": "q",
            "V": "v",
            "beta": "beta",
            "cu_seqlens": "cu_seqlens",
            "flags": "flags",
            "gate": "gate",
            "initial_state": "initial_state",
            "items": "items",
            "num_heads": "num_heads",
            "num_householder": "num_householder",
            "num_items": "num_items",
            "num_seqs": "num_seqs",
            "output_state": "output_state",
            "scale": "scale",
            "split_ws": "split_workspace",
            "state_stride_slot": "state_stride_slot",
            "tmap_ws": "tensormap_workspace",
            "total_tokens": "total_tokens",
        },
        "role": "prefill",
        "select_rule": {
            "kind": "v6_launch",
            "split_items": False,
        },
    },
    "cake_gdp_fb9786d340ef0ac460b2": {
        "arches": [
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "Q"],
            ["buffer", "K"],
            ["buffer", "V"],
            ["buffer", "O"],
            ["buffer", "Omap"],
            ["buffer", "tmap_ws"],
            ["buffer", "gate"],
            ["buffer", "beta"],
            ["buffer", "cu_seqlens"],
            ["buffer", "items"],
            ["buffer", "initial_state"],
            ["buffer", "output_state"],
            ["parameter", "state_stride_slot"],
            ["parameter", "scale"],
            ["parameter", "num_items"],
            ["parameter", "total_tokens"],
            ["parameter", "num_heads"],
            ["parameter", "num_householder"],
            ["parameter", "flags"],
            ["buffer", "split_ws"],
            ["parameter", "num_seqs"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "body": "prefill_bw_v6",
        "build": {
            "align": "r2+ctr+tmaw+r3+r3w+qs+c6a+c7+c3+bfold+ord+iss+sa+nomask+yh+yp+bdiag+tailc+sepk+sepa+ubeta",
            "arm": "full",
            "cg0": "lock",
            "cp": False,
            "csr": False,
            "diet": "issuer_compact+roll_ah",
            "dispatch": False,
            "du_split_issue": False,
            "fused": "m128",
            "gate_tab": True,
            "householders": 3,
            "inverse": "c",
            "iss_order": "m3m4",
            "ostore": "tma",
            "pdl_wait": True,
            "plan_guard": True,
            "regs": None,
            "scan": "iii",
            "split_du": False,
            "split_items": False,
            "split_thr": -48.0,
            "split_warmup": 8,
            "stamps": "none",
            "vsplit": False,
            "with_beta": True,
            "xh": False,
        },
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
        },
        "kernel": "cake_gdp_fb9786d340ef0ac460b2",
        "kernel_symbol": "kernel_cake_gdp_fb9786d340ef0ac460b2",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 225408,
            "use_pdl": True,
        },
        "library": "cake_gdp_fb9786d340ef0ac460b2",
        "logical": {
            "K": "k",
            "O": "o",
            "Omap": "o",
            "Q": "q",
            "V": "v",
            "beta": "beta",
            "cu_seqlens": "cu_seqlens",
            "flags": "flags",
            "gate": "gate",
            "initial_state": "initial_state",
            "items": "items",
            "num_heads": "num_heads",
            "num_householder": "num_householder",
            "num_items": "num_items",
            "num_seqs": "num_seqs",
            "output_state": "output_state",
            "scale": "scale",
            "split_ws": "split_workspace",
            "state_stride_slot": "state_stride_slot",
            "tmap_ws": "tensormap_workspace",
            "total_tokens": "total_tokens",
        },
        "role": "prefill",
        "select_rule": {
            "kind": "v6_launch",
            "split_items": False,
        },
    },
    "cake_gdp_fd8357a2aa7fe77c8bbd": {
        "arches": [
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "Q"],
            ["buffer", "K"],
            ["buffer", "V"],
            ["buffer", "O"],
            ["buffer", "Omap"],
            ["buffer", "tmap_ws"],
            ["buffer", "gate"],
            ["buffer", "beta"],
            ["buffer", "cu_seqlens"],
            ["buffer", "items"],
            ["buffer", "initial_state"],
            ["buffer", "output_state"],
            ["parameter", "state_stride_slot"],
            ["parameter", "scale"],
            ["parameter", "num_items"],
            ["parameter", "total_tokens"],
            ["parameter", "num_heads"],
            ["parameter", "num_householder"],
            ["parameter", "flags"],
            ["buffer", "split_ws"],
            ["parameter", "num_seqs"],
            ["buffer", "tws"],
            ["buffer", "cws"],
            ["parameter", "tcap"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "body": "prefill_bw_v6",
        "build": {
            "align": "r2+ctr+tmaw+r3+r3w+qs+c6a+c7+c3+bfold+ord+iss+sa+nomask+yh+yp+bdiag+tailc+sepk+sepa+ubeta",
            "arm": "full",
            "cg0": "lock",
            "cp": False,
            "csr": False,
            "diet": "issuer_compact+roll_ah",
            "dispatch": False,
            "du_split_issue": False,
            "fused": "m128",
            "gate_tab": True,
            "householders": 3,
            "inverse": "c",
            "iss_order": "m3m4",
            "ostore": "tma",
            "plan_guard": True,
            "regs": [232, 232, 40],
            "scan": "iii",
            "split_du": False,
            "split_items": False,
            "split_thr": -48.0,
            "split_warmup": 8,
            "stamps": "none",
            "vsplit": False,
            "with_beta": True,
            "xh": False,
            "zi": "exact",
            "zx_cv": 3,
            "zx_ns": 2,
            "zx_route": True,
            "zx_z0": True,
            "zx_z0s": True,
        },
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
        },
        "kernel": "cake_gdp_fd8357a2aa7fe77c8bbd",
        "kernel_symbol": "kernel_cake_gdp_fd8357a2aa7fe77c8bbd",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 232448,
            "use_pdl": False,
        },
        "library": "cake_gdp_fd8357a2aa7fe77c8bbd",
        "logical": {
            "K": "k",
            "O": "o",
            "Omap": "o",
            "Q": "q",
            "V": "v",
            "beta": "beta",
            "cu_seqlens": "cu_seqlens",
            "cws": "zx_workspace",
            "flags": "flags",
            "gate": "gate",
            "initial_state": "initial_state",
            "items": "items",
            "num_heads": "num_heads",
            "num_householder": "num_householder",
            "num_items": "num_items",
            "num_seqs": "num_seqs",
            "output_state": "output_state",
            "scale": "scale",
            "split_ws": "split_workspace",
            "state_stride_slot": "state_stride_slot",
            "tcap": "zx_tile_capacity",
            "tmap_ws": "tensormap_workspace",
            "total_tokens": "total_tokens",
            "tws": "zx_tile_workspace",
        },
        "role": "prefill",
        "select_rule": {
            "kind": "v6_launch",
            "split_items": False,
        },
    },
    "cake_gdp_4656e9a9e523bfefb66a": {
        "arches": [
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "Q"],
            ["buffer", "K"],
            ["buffer", "V"],
            ["buffer", "O"],
            ["buffer", "Omap"],
            ["buffer", "tmap_ws"],
            ["buffer", "gate"],
            ["buffer", "beta"],
            ["buffer", "cu_seqlens"],
            ["buffer", "items"],
            ["buffer", "initial_state"],
            ["buffer", "output_state"],
            ["parameter", "state_stride_slot"],
            ["parameter", "scale"],
            ["parameter", "num_items"],
            ["parameter", "total_tokens"],
            ["parameter", "num_heads"],
            ["parameter", "num_householder"],
            ["parameter", "flags"],
            ["buffer", "split_ws"],
            ["parameter", "num_seqs"],
            ["buffer", "tws"],
            ["buffer", "cws"],
            ["parameter", "tcap"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "body": "prefill_bw_v6",
        "build": {
            "align": "r2+ctr+tmaw+r3+r3w+qs+c6a+c7+c3+bfold+ord+iss+sa+nomask+yh+yp+bdiag+tailc+sepk+sepa+ubeta",
            "arm": "full",
            "cg0": "lock",
            "cp": False,
            "csr": False,
            "diet": "issuer_compact+roll_ah",
            "dispatch": False,
            "du_split_issue": False,
            "fused": "m128",
            "gate_tab": True,
            "householders": 3,
            "inverse": "c",
            "iss_order": "m3m4",
            "ostore": "tma",
            "plan_guard": True,
            "regs": [232, 232, 40],
            "scan": "iii",
            "split_du": False,
            "split_items": False,
            "split_thr": -48.0,
            "split_warmup": 8,
            "stamps": "none",
            "vsplit": False,
            "with_beta": True,
            "xh": False,
            "zi": "exact",
            "zx_cv": 3,
            "zx_ns": 4,
            "zx_route": True,
            "zx_z0": True,
            "zx_z0s": True,
        },
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
        },
        "kernel": "cake_gdp_4656e9a9e523bfefb66a",
        "kernel_symbol": "kernel_cake_gdp_4656e9a9e523bfefb66a",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 232448,
            "use_pdl": False,
        },
        "library": "cake_gdp_4656e9a9e523bfefb66a",
        "logical": {
            "K": "k",
            "O": "o",
            "Omap": "o",
            "Q": "q",
            "V": "v",
            "beta": "beta",
            "cu_seqlens": "cu_seqlens",
            "cws": "zx_workspace",
            "flags": "flags",
            "gate": "gate",
            "initial_state": "initial_state",
            "items": "items",
            "num_heads": "num_heads",
            "num_householder": "num_householder",
            "num_items": "num_items",
            "num_seqs": "num_seqs",
            "output_state": "output_state",
            "scale": "scale",
            "split_ws": "split_workspace",
            "state_stride_slot": "state_stride_slot",
            "tcap": "zx_tile_capacity",
            "tmap_ws": "tensormap_workspace",
            "total_tokens": "total_tokens",
            "tws": "zx_tile_workspace",
        },
        "role": "prefill",
        "select_rule": {
            "kind": "v6_launch",
            "split_items": False,
        },
    },
    "cake_gdp_a818a34283442eaa4021": {
        "arches": [
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "Q"],
            ["buffer", "K"],
            ["buffer", "V"],
            ["buffer", "O"],
            ["buffer", "Omap"],
            ["buffer", "tmap_ws"],
            ["buffer", "gate"],
            ["buffer", "beta"],
            ["buffer", "cu_seqlens"],
            ["buffer", "items"],
            ["buffer", "initial_state"],
            ["buffer", "output_state"],
            ["parameter", "state_stride_slot"],
            ["parameter", "scale"],
            ["parameter", "num_items"],
            ["parameter", "total_tokens"],
            ["parameter", "num_heads"],
            ["parameter", "num_householder"],
            ["parameter", "flags"],
            ["buffer", "split_ws"],
            ["parameter", "num_seqs"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "body": "prefill_bw_v6",
        "build": {
            "align": "r2+ctr+tmaw+r3+r3w+qs+c6a+c7+c3+bfold+ord+iss+sa+nomask+yh+yp+bdiag+sepk+sepa+ubeta",
            "arm": "full",
            "cg0": "lock",
            "cp": False,
            "csr": True,
            "diet": "issuer_compact+roll_ah",
            "dispatch": False,
            "du_split_issue": False,
            "fused": "m128",
            "gate_tab": True,
            "householders": 3,
            "inverse": "c",
            "iss_order": "m3m4",
            "ostore": "tma",
            "plan_guard": True,
            "regs": None,
            "scan": "iii",
            "split_du": False,
            "split_items": True,
            "split_thr": -14.43,
            "split_warmup": 256,
            "stamps": "none",
            "vsplit": False,
            "with_beta": True,
            "xh": False,
        },
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
        },
        "kernel": "cake_gdp_a818a34283442eaa4021",
        "kernel_symbol": "kernel_cake_gdp_a818a34283442eaa4021",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 225408,
            "use_pdl": False,
        },
        "library": "cake_gdp_a818a34283442eaa4021",
        "logical": {
            "K": "k",
            "O": "o",
            "Omap": "o",
            "Q": "q",
            "V": "v",
            "beta": "beta",
            "cu_seqlens": "cu_seqlens",
            "flags": "flags",
            "gate": "gate",
            "initial_state": "initial_state",
            "items": "items",
            "num_heads": "num_heads",
            "num_householder": "num_householder",
            "num_items": "num_items",
            "num_seqs": "num_seqs",
            "output_state": "output_state",
            "scale": "scale",
            "split_ws": "split_workspace",
            "state_stride_slot": "state_stride_slot",
            "tmap_ws": "tensormap_workspace",
            "total_tokens": "total_tokens",
        },
        "role": "prefill",
        "select_rule": {
            "kind": "v6_launch",
            "split_items": True,
        },
    },
    "cake_gdp_09bb00edd78db7943b84": {
        "arches": [
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "Q"],
            ["buffer", "K"],
            ["buffer", "V"],
            ["buffer", "O"],
            ["buffer", "Omap"],
            ["buffer", "tmap_ws"],
            ["buffer", "gate"],
            ["buffer", "beta"],
            ["buffer", "cu_seqlens"],
            ["buffer", "items"],
            ["buffer", "initial_state"],
            ["buffer", "output_state"],
            ["parameter", "state_stride_slot"],
            ["parameter", "scale"],
            ["parameter", "num_items"],
            ["parameter", "total_tokens"],
            ["parameter", "num_heads"],
            ["parameter", "num_householder"],
            ["parameter", "flags"],
            ["buffer", "split_ws"],
            ["parameter", "num_seqs"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "body": "prefill_bw_v6",
        "build": {
            "align": "r2+ctr+tmaw+r3+r3w+qs+c6a+c7+c3+bfold+ord+iss+sa+nomask+yh+yp+bdiag+sepk+sepa+ubeta",
            "arm": "full",
            "cg0": "lock",
            "cp": False,
            "csr": True,
            "diet": "issuer_compact+roll_ah",
            "dispatch": False,
            "du_split_issue": False,
            "fused": "m128",
            "gate_tab": True,
            "householders": 3,
            "inverse": "c",
            "iss_order": "m3m4",
            "ostore": "tma",
            "pdl_wait": True,
            "plan_guard": True,
            "regs": None,
            "scan": "iii",
            "split_du": False,
            "split_items": True,
            "split_thr": -14.43,
            "split_warmup": 256,
            "stamps": "none",
            "vsplit": False,
            "with_beta": True,
            "xh": False,
        },
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
        },
        "kernel": "cake_gdp_09bb00edd78db7943b84",
        "kernel_symbol": "kernel_cake_gdp_09bb00edd78db7943b84",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 225408,
            "use_pdl": True,
        },
        "library": "cake_gdp_09bb00edd78db7943b84",
        "logical": {
            "K": "k",
            "O": "o",
            "Omap": "o",
            "Q": "q",
            "V": "v",
            "beta": "beta",
            "cu_seqlens": "cu_seqlens",
            "flags": "flags",
            "gate": "gate",
            "initial_state": "initial_state",
            "items": "items",
            "num_heads": "num_heads",
            "num_householder": "num_householder",
            "num_items": "num_items",
            "num_seqs": "num_seqs",
            "output_state": "output_state",
            "scale": "scale",
            "split_ws": "split_workspace",
            "state_stride_slot": "state_stride_slot",
            "tmap_ws": "tensormap_workspace",
            "total_tokens": "total_tokens",
        },
        "role": "prefill",
        "select_rule": {
            "kind": "v6_launch",
            "split_items": True,
        },
    },
    "cake_gdp_d69340d191df1f103985": {
        "arches": [
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "Q"],
            ["buffer", "K"],
            ["buffer", "V"],
            ["buffer", "O"],
            ["buffer", "Omap"],
            ["buffer", "tmap_ws"],
            ["buffer", "gate"],
            ["buffer", "beta"],
            ["buffer", "cu_seqlens"],
            ["buffer", "items"],
            ["buffer", "initial_state"],
            ["buffer", "output_state"],
            ["parameter", "state_stride_slot"],
            ["parameter", "scale"],
            ["parameter", "num_items"],
            ["parameter", "total_tokens"],
            ["parameter", "num_heads"],
            ["parameter", "num_householder"],
            ["parameter", "flags"],
            ["buffer", "split_ws"],
            ["parameter", "num_seqs"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "body": "prefill_bw_v6",
        "build": {
            "alt": "warm",
            "align": "r2+ctr+tmaw+r3+r3w+qs+c6a+c7+c3+bfold+ord+iss+sa+nomask+yh+yp+bdiag+sepk+sepa+ubeta",
            "arm": "full",
            "cg0": "lock",
            "cp": False,
            "csr": True,
            "diet": "issuer_compact+roll_ah",
            "dispatch": False,
            "du_split_issue": False,
            "fused": "m128",
            "gate_tab": True,
            "householders": 3,
            "inverse": "c",
            "iss_order": "m3m4",
            "ostore": "tma",
            "plan_guard": True,
            "regs": None,
            "scan": "iii",
            "split_du": False,
            "split_items": True,
            "split_thr": -14.43,
            "split_warmup": 256,
            "stamps": "none",
            "vsplit": False,
            "with_beta": True,
            "xh": False,
        },
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
        },
        "kernel": "cake_gdp_d69340d191df1f103985",
        "kernel_symbol": "kernel_cake_gdp_d69340d191df1f103985",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 225408,
            "use_pdl": False,
        },
        "library": "cake_gdp_d69340d191df1f103985",
        "logical": {
            "K": "k",
            "O": "o",
            "Omap": "o",
            "Q": "q",
            "V": "v",
            "beta": "beta",
            "cu_seqlens": "cu_seqlens",
            "flags": "flags",
            "gate": "gate",
            "initial_state": "initial_state",
            "items": "items",
            "num_heads": "num_heads",
            "num_householder": "num_householder",
            "num_items": "num_items",
            "num_seqs": "num_seqs",
            "output_state": "output_state",
            "scale": "scale",
            "split_ws": "split_workspace",
            "state_stride_slot": "state_stride_slot",
            "tmap_ws": "tensormap_workspace",
            "total_tokens": "total_tokens",
        },
        "role": "prefill",
        "select_rule": {
            "alt": "warm",
            "kind": "v6_launch",
            "split_items": True,
        },
    },
    "cake_gdp_e0a7267c8bcd1c548812": {
        "arches": [
            "sm_100a",
        ],
        "arg_plan": [
            ["buffer", "Q"],
            ["buffer", "K"],
            ["buffer", "V"],
            ["buffer", "O"],
            ["buffer", "Omap"],
            ["buffer", "tmap_ws"],
            ["buffer", "gate"],
            ["buffer", "beta"],
            ["buffer", "cu_seqlens"],
            ["buffer", "items"],
            ["buffer", "initial_state"],
            ["buffer", "output_state"],
            ["parameter", "state_stride_slot"],
            ["parameter", "scale"],
            ["parameter", "num_items"],
            ["parameter", "total_tokens"],
            ["parameter", "num_heads"],
            ["parameter", "num_householder"],
            ["parameter", "flags"],
            ["buffer", "split_ws"],
            ["parameter", "num_seqs"],
            ["buffer", "state_indices"],
            ["buffer", "output_state_indices"],
            ["parameter", "initial_state_stride_slot"],
            ["parameter", "output_state_stride_slot"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "body": "prefill_bw_v6",
        "build": {
            "align": "r2+ctr+tmaw+r3+r3w+qs+c6a+c7+c3+bfold+ord+iss+sa+nomask+yh+yp+vyh+vyp+bdiag+tailc+sepk+sepa+ubeta",
            "arm": "full",
            "cg0": "lock",
            "cp": False,
            "csr": False,
            "diet": "issuer_compact+roll_ah",
            "dispatch": False,
            "du_split_issue": False,
            "fused": "m128",
            "gate_tab": True,
            "householders": 3,
            "inverse": "c",
            "iss_order": "m3m4",
            "ostore": "tma",
            "plan_guard": True,
            "regs": None,
            "scan": "iii",
            "split_du": False,
            "split_items": False,
            "split_thr": -48.0,
            "split_warmup": 8,
            "stamps": "none",
            "use_output_state_indices": True,
            "use_state_indices": True,
            "vsplit": False,
            "with_beta": True,
            "xh": False,
        },
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
        },
        "kernel": "cake_gdp_e0a7267c8bcd1c548812",
        "kernel_symbol": "kernel_cake_gdp_e0a7267c8bcd1c548812",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 225408,
            "use_pdl": False,
        },
        "library": "cake_gdp_e0a7267c8bcd1c548812",
        "logical": {
            "K": "k",
            "O": "o",
            "Omap": "o",
            "Q": "q",
            "V": "v",
            "beta": "beta",
            "cu_seqlens": "cu_seqlens",
            "flags": "flags",
            "gate": "gate",
            "initial_state": "initial_state",
            "initial_state_stride_slot": "initial_state_stride_slot",
            "items": "items",
            "num_heads": "num_heads",
            "num_householder": "num_householder",
            "num_items": "num_items",
            "num_seqs": "num_seqs",
            "output_state": "output_state",
            "output_state_indices": "output_state_indices",
            "output_state_stride_slot": "output_state_stride_slot",
            "scale": "scale",
            "split_ws": "split_workspace",
            "state_indices": "state_indices",
            "state_stride_slot": "state_stride_slot",
            "tmap_ws": "tensormap_workspace",
            "total_tokens": "total_tokens",
        },
        "role": "prefill",
        "select_rule": {
            "kind": "v6_launch",
            "split_items": False,
        },
    },
    "cake_gdp_9b665179a68a6f820205": {
        "arches": [
            "sm_100a",
        ],
        "arg_plan": [
            ["buffer", "Q"],
            ["buffer", "K"],
            ["buffer", "V"],
            ["buffer", "O"],
            ["buffer", "Omap"],
            ["buffer", "tmap_ws"],
            ["buffer", "gate"],
            ["buffer", "beta"],
            ["buffer", "cu_seqlens"],
            ["buffer", "items"],
            ["buffer", "initial_state"],
            ["buffer", "output_state"],
            ["parameter", "state_stride_slot"],
            ["parameter", "scale"],
            ["parameter", "num_items"],
            ["parameter", "total_tokens"],
            ["parameter", "num_heads"],
            ["parameter", "num_householder"],
            ["parameter", "flags"],
            ["buffer", "split_ws"],
            ["parameter", "num_seqs"],
            ["buffer", "state_indices"],
            ["buffer", "output_state_indices"],
            ["parameter", "initial_state_stride_slot"],
            ["parameter", "output_state_stride_slot"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "body": "prefill_bw_v6",
        "build": {
            "align": "r2+ctr+tmaw+r3+r3w+qs+c6a+c7+c3+bfold+ord+iss+sa+nomask+yh+yp+vyh+vyp+bdiag+sepk+sepa+ubeta",
            "arm": "full",
            "cg0": "lock",
            "cp": False,
            "csr": True,
            "diet": "issuer_compact+roll_ah",
            "dispatch": False,
            "du_split_issue": False,
            "fused": "m128",
            "gate_tab": True,
            "householders": 3,
            "inverse": "c",
            "iss_order": "m3m4",
            "ostore": "tma",
            "plan_guard": True,
            "regs": None,
            "scan": "iii",
            "split_du": False,
            "split_items": True,
            "split_thr": -14.43,
            "split_warmup": 256,
            "stamps": "none",
            "use_output_state_indices": True,
            "use_state_indices": True,
            "vsplit": False,
            "with_beta": True,
            "xh": False,
        },
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
        },
        "kernel": "cake_gdp_9b665179a68a6f820205",
        "kernel_symbol": "kernel_cake_gdp_9b665179a68a6f820205",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 225408,
            "use_pdl": False,
        },
        "library": "cake_gdp_9b665179a68a6f820205",
        "logical": {
            "K": "k",
            "O": "o",
            "Omap": "o",
            "Q": "q",
            "V": "v",
            "beta": "beta",
            "cu_seqlens": "cu_seqlens",
            "flags": "flags",
            "gate": "gate",
            "initial_state": "initial_state",
            "initial_state_stride_slot": "initial_state_stride_slot",
            "items": "items",
            "num_heads": "num_heads",
            "num_householder": "num_householder",
            "num_items": "num_items",
            "num_seqs": "num_seqs",
            "output_state": "output_state",
            "output_state_indices": "output_state_indices",
            "output_state_stride_slot": "output_state_stride_slot",
            "scale": "scale",
            "split_ws": "split_workspace",
            "state_indices": "state_indices",
            "state_stride_slot": "state_stride_slot",
            "tmap_ws": "tensormap_workspace",
            "total_tokens": "total_tokens",
        },
        "role": "prefill",
        "select_rule": {
            "kind": "v6_launch",
            "split_items": True,
        },
    },
    "cake_gdp_cbea7717b38cd025833f": {
        "arches": [
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "Q"],
            ["buffer", "K"],
            ["buffer", "V"],
            ["buffer", "O"],
            ["buffer", "Omap"],
            ["buffer", "tmap_ws"],
            ["buffer", "gate"],
            ["buffer", "beta"],
            ["buffer", "cu_seqlens"],
            ["buffer", "items"],
            ["buffer", "initial_state"],
            ["buffer", "output_state"],
            ["parameter", "state_stride_slot"],
            ["parameter", "scale"],
            ["parameter", "num_items"],
            ["parameter", "total_tokens"],
            ["parameter", "num_heads"],
            ["parameter", "num_householder"],
            ["parameter", "flags"],
            ["buffer", "split_ws"],
            ["parameter", "num_seqs"],
            ["buffer", "state_indices"],
            ["buffer", "output_state_indices"],
            ["parameter", "initial_state_stride_slot"],
            ["parameter", "output_state_stride_slot"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "body": "prefill_bw_v6",
        "build": {
            "align": "r2+ctr+tmaw+r3+r3w+qs+c6a+c7+c3+bfold+ord+iss+sa+nomask+yh+yp+bdiag+tailc+sepk+sepa+ubeta",
            "arm": "full",
            "cg0": "lock",
            "cp": False,
            "csr": False,
            "diet": "issuer_compact+roll_ah",
            "dispatch": False,
            "du_split_issue": False,
            "fused": "m128",
            "gate_tab": True,
            "householders": 3,
            "inverse": "c",
            "iss_order": "m3m4",
            "ostore": "tma",
            "plan_guard": True,
            "regs": None,
            "scan": "iii",
            "split_du": False,
            "split_items": False,
            "split_thr": -48.0,
            "split_warmup": 8,
            "stamps": "none",
            "use_output_state_indices": True,
            "use_state_indices": True,
            "vsplit": False,
            "with_beta": True,
            "xh": False,
        },
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
        },
        "kernel": "cake_gdp_cbea7717b38cd025833f",
        "kernel_symbol": "kernel_cake_gdp_cbea7717b38cd025833f",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 225408,
            "use_pdl": False,
        },
        "library": "cake_gdp_cbea7717b38cd025833f",
        "logical": {
            "K": "k",
            "O": "o",
            "Omap": "o",
            "Q": "q",
            "V": "v",
            "beta": "beta",
            "cu_seqlens": "cu_seqlens",
            "flags": "flags",
            "gate": "gate",
            "initial_state": "initial_state",
            "initial_state_stride_slot": "initial_state_stride_slot",
            "items": "items",
            "num_heads": "num_heads",
            "num_householder": "num_householder",
            "num_items": "num_items",
            "num_seqs": "num_seqs",
            "output_state": "output_state",
            "output_state_indices": "output_state_indices",
            "output_state_stride_slot": "output_state_stride_slot",
            "scale": "scale",
            "split_ws": "split_workspace",
            "state_indices": "state_indices",
            "state_stride_slot": "state_stride_slot",
            "tmap_ws": "tensormap_workspace",
            "total_tokens": "total_tokens",
        },
        "role": "prefill",
        "select_rule": {
            "kind": "v6_launch",
            "split_items": False,
        },
    },
    "cake_gdp_a6d92b02e9a84459679c": {
        "arches": [
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "Q"],
            ["buffer", "K"],
            ["buffer", "V"],
            ["buffer", "O"],
            ["buffer", "Omap"],
            ["buffer", "tmap_ws"],
            ["buffer", "gate"],
            ["buffer", "beta"],
            ["buffer", "cu_seqlens"],
            ["buffer", "items"],
            ["buffer", "initial_state"],
            ["buffer", "output_state"],
            ["parameter", "state_stride_slot"],
            ["parameter", "scale"],
            ["parameter", "num_items"],
            ["parameter", "total_tokens"],
            ["parameter", "num_heads"],
            ["parameter", "num_householder"],
            ["parameter", "flags"],
            ["buffer", "split_ws"],
            ["parameter", "num_seqs"],
            ["buffer", "state_indices"],
            ["buffer", "output_state_indices"],
            ["parameter", "initial_state_stride_slot"],
            ["parameter", "output_state_stride_slot"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "body": "prefill_bw_v6",
        "build": {
            "align": "r2+ctr+tmaw+r3+r3w+qs+c6a+c7+c3+bfold+ord+iss+sa+nomask+yh+yp+bdiag+sepk+sepa+ubeta",
            "arm": "full",
            "cg0": "lock",
            "cp": False,
            "csr": True,
            "diet": "issuer_compact+roll_ah",
            "dispatch": False,
            "du_split_issue": False,
            "fused": "m128",
            "gate_tab": True,
            "householders": 3,
            "inverse": "c",
            "iss_order": "m3m4",
            "ostore": "tma",
            "plan_guard": True,
            "regs": None,
            "scan": "iii",
            "split_du": False,
            "split_items": True,
            "split_thr": -14.43,
            "split_warmup": 256,
            "stamps": "none",
            "use_output_state_indices": True,
            "use_state_indices": True,
            "vsplit": False,
            "with_beta": True,
            "xh": False,
        },
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
        },
        "kernel": "cake_gdp_a6d92b02e9a84459679c",
        "kernel_symbol": "kernel_cake_gdp_a6d92b02e9a84459679c",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 225408,
            "use_pdl": False,
        },
        "library": "cake_gdp_a6d92b02e9a84459679c",
        "logical": {
            "K": "k",
            "O": "o",
            "Omap": "o",
            "Q": "q",
            "V": "v",
            "beta": "beta",
            "cu_seqlens": "cu_seqlens",
            "flags": "flags",
            "gate": "gate",
            "initial_state": "initial_state",
            "initial_state_stride_slot": "initial_state_stride_slot",
            "items": "items",
            "num_heads": "num_heads",
            "num_householder": "num_householder",
            "num_items": "num_items",
            "num_seqs": "num_seqs",
            "output_state": "output_state",
            "output_state_indices": "output_state_indices",
            "output_state_stride_slot": "output_state_stride_slot",
            "scale": "scale",
            "split_ws": "split_workspace",
            "state_indices": "state_indices",
            "state_stride_slot": "state_stride_slot",
            "tmap_ws": "tensormap_workspace",
            "total_tokens": "total_tokens",
        },
        "role": "prefill",
        "select_rule": {
            "kind": "v6_launch",
            "split_items": True,
        },
    },
    "cake_gdp_9313b57d5eac044fcade": {
        "arches": [
            "sm_100a",
        ],
        "arg_plan": [
            ["buffer", "Q"],
            ["buffer", "K"],
            ["buffer", "V"],
            ["buffer", "O"],
            ["buffer", "Omap"],
            ["buffer", "tmap_ws"],
            ["buffer", "gate"],
            ["buffer", "beta"],
            ["buffer", "cu_seqlens"],
            ["buffer", "items"],
            ["buffer", "initial_state"],
            ["buffer", "output_state"],
            ["parameter", "state_stride_slot"],
            ["parameter", "scale"],
            ["parameter", "num_items"],
            ["parameter", "total_tokens"],
            ["parameter", "num_heads"],
            ["parameter", "num_householder"],
            ["parameter", "flags"],
            ["buffer", "split_ws"],
            ["parameter", "num_seqs"],
            ["buffer", "state_indices"],
            ["buffer", "output_state_indices"],
            ["parameter", "initial_state_stride_slot"],
            ["parameter", "output_state_stride_slot"],
            ["buffer", "rand_seed"],
            ["parameter", "philox_rounds"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "body": "prefill_bw_v6",
        "build": {
            "align": "r2+ctr+tmaw+r3+r3w+qs+c6a+c7+c3+bfold+ord+iss+sa+nomask+yh+yp+vyh+vyp+bdiag+tailc+sepk+sepa+ubeta",
            "arm": "full",
            "cg0": "lock",
            "cp": False,
            "csr": False,
            "diet": "issuer_compact+roll_ah",
            "dispatch": False,
            "du_split_issue": False,
            "fused": "m128",
            "gate_tab": True,
            "householders": 3,
            "inverse": "c",
            "iss_order": "m3m4",
            "ostore": "tma",
            "plan_guard": True,
            "regs": None,
            "scan": "iii",
            "split_du": False,
            "split_items": False,
            "split_thr": -48.0,
            "split_warmup": 8,
            "stamps": "none",
            "state_dtype": "bf16",
            "use_output_state_indices": True,
            "use_state_indices": True,
            "vsplit": False,
            "with_beta": True,
            "xh": False,
        },
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
        },
        "kernel": "cake_gdp_9313b57d5eac044fcade",
        "kernel_symbol": "kernel_cake_gdp_9313b57d5eac044fcade",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 225408,
            "use_pdl": False,
        },
        "library": "cake_gdp_9313b57d5eac044fcade",
        "logical": {
            "K": "k",
            "O": "o",
            "Omap": "o",
            "Q": "q",
            "V": "v",
            "beta": "beta",
            "cu_seqlens": "cu_seqlens",
            "flags": "flags",
            "gate": "gate",
            "initial_state": "initial_state",
            "initial_state_stride_slot": "initial_state_stride_slot",
            "items": "items",
            "num_heads": "num_heads",
            "num_householder": "num_householder",
            "num_items": "num_items",
            "num_seqs": "num_seqs",
            "output_state": "output_state",
            "output_state_indices": "output_state_indices",
            "output_state_stride_slot": "output_state_stride_slot",
            "philox_rounds": "philox_rounds",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "split_ws": "split_workspace",
            "state_indices": "state_indices",
            "state_stride_slot": "state_stride_slot",
            "tmap_ws": "tensormap_workspace",
            "total_tokens": "total_tokens",
        },
        "role": "prefill",
        "select_rule": {
            "kind": "v6_launch",
            "split_items": False,
        },
    },
    "cake_gdp_88158dcb4de4c98685ac": {
        "arches": [
            "sm_100a",
        ],
        "arg_plan": [
            ["buffer", "Q"],
            ["buffer", "K"],
            ["buffer", "V"],
            ["buffer", "O"],
            ["buffer", "Omap"],
            ["buffer", "tmap_ws"],
            ["buffer", "gate"],
            ["buffer", "beta"],
            ["buffer", "cu_seqlens"],
            ["buffer", "items"],
            ["buffer", "initial_state"],
            ["buffer", "output_state"],
            ["parameter", "state_stride_slot"],
            ["parameter", "scale"],
            ["parameter", "num_items"],
            ["parameter", "total_tokens"],
            ["parameter", "num_heads"],
            ["parameter", "num_householder"],
            ["parameter", "flags"],
            ["buffer", "split_ws"],
            ["parameter", "num_seqs"],
            ["buffer", "state_indices"],
            ["buffer", "output_state_indices"],
            ["parameter", "initial_state_stride_slot"],
            ["parameter", "output_state_stride_slot"],
            ["buffer", "rand_seed"],
            ["parameter", "philox_rounds"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "body": "prefill_bw_v6",
        "build": {
            "align": "r2+ctr+tmaw+r3+r3w+qs+c6a+c7+c3+bfold+ord+iss+sa+nomask+yh+yp+vyh+vyp+bdiag+sepk+sepa+ubeta",
            "arm": "full",
            "cg0": "lock",
            "cp": False,
            "csr": True,
            "diet": "issuer_compact+roll_ah",
            "dispatch": False,
            "du_split_issue": False,
            "fused": "m128",
            "gate_tab": True,
            "householders": 3,
            "inverse": "c",
            "iss_order": "m3m4",
            "ostore": "tma",
            "plan_guard": True,
            "regs": None,
            "scan": "iii",
            "split_du": False,
            "split_items": True,
            "split_thr": -14.43,
            "split_warmup": 256,
            "stamps": "none",
            "state_dtype": "bf16",
            "use_output_state_indices": True,
            "use_state_indices": True,
            "vsplit": False,
            "with_beta": True,
            "xh": False,
        },
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
        },
        "kernel": "cake_gdp_88158dcb4de4c98685ac",
        "kernel_symbol": "kernel_cake_gdp_88158dcb4de4c98685ac",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 225408,
            "use_pdl": False,
        },
        "library": "cake_gdp_88158dcb4de4c98685ac",
        "logical": {
            "K": "k",
            "O": "o",
            "Omap": "o",
            "Q": "q",
            "V": "v",
            "beta": "beta",
            "cu_seqlens": "cu_seqlens",
            "flags": "flags",
            "gate": "gate",
            "initial_state": "initial_state",
            "initial_state_stride_slot": "initial_state_stride_slot",
            "items": "items",
            "num_heads": "num_heads",
            "num_householder": "num_householder",
            "num_items": "num_items",
            "num_seqs": "num_seqs",
            "output_state": "output_state",
            "output_state_indices": "output_state_indices",
            "output_state_stride_slot": "output_state_stride_slot",
            "philox_rounds": "philox_rounds",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "split_ws": "split_workspace",
            "state_indices": "state_indices",
            "state_stride_slot": "state_stride_slot",
            "tmap_ws": "tensormap_workspace",
            "total_tokens": "total_tokens",
        },
        "role": "prefill",
        "select_rule": {
            "kind": "v6_launch",
            "split_items": True,
        },
    },
    "cake_gdp_bfed78e24f9d4db261ba": {
        "arches": [
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "Q"],
            ["buffer", "K"],
            ["buffer", "V"],
            ["buffer", "O"],
            ["buffer", "Omap"],
            ["buffer", "tmap_ws"],
            ["buffer", "gate"],
            ["buffer", "beta"],
            ["buffer", "cu_seqlens"],
            ["buffer", "items"],
            ["buffer", "initial_state"],
            ["buffer", "output_state"],
            ["parameter", "state_stride_slot"],
            ["parameter", "scale"],
            ["parameter", "num_items"],
            ["parameter", "total_tokens"],
            ["parameter", "num_heads"],
            ["parameter", "num_householder"],
            ["parameter", "flags"],
            ["buffer", "split_ws"],
            ["parameter", "num_seqs"],
            ["buffer", "state_indices"],
            ["buffer", "output_state_indices"],
            ["parameter", "initial_state_stride_slot"],
            ["parameter", "output_state_stride_slot"],
            ["buffer", "rand_seed"],
            ["parameter", "philox_rounds"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "body": "prefill_bw_v6",
        "build": {
            "align": "r2+ctr+tmaw+r3+r3w+qs+c6a+c7+c3+bfold+ord+iss+sa+nomask+yh+yp+bdiag+tailc+sepk+sepa+ubeta",
            "arm": "full",
            "cg0": "lock",
            "cp": False,
            "csr": False,
            "diet": "issuer_compact+roll_ah",
            "dispatch": False,
            "du_split_issue": False,
            "fused": "m128",
            "gate_tab": True,
            "householders": 3,
            "inverse": "c",
            "iss_order": "m3m4",
            "ostore": "tma",
            "plan_guard": True,
            "regs": None,
            "scan": "iii",
            "split_du": False,
            "split_items": False,
            "split_thr": -48.0,
            "split_warmup": 8,
            "stamps": "none",
            "state_dtype": "bf16",
            "use_output_state_indices": True,
            "use_state_indices": True,
            "vsplit": False,
            "with_beta": True,
            "xh": False,
        },
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
        },
        "kernel": "cake_gdp_bfed78e24f9d4db261ba",
        "kernel_symbol": "kernel_cake_gdp_bfed78e24f9d4db261ba",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 225408,
            "use_pdl": False,
        },
        "library": "cake_gdp_bfed78e24f9d4db261ba",
        "logical": {
            "K": "k",
            "O": "o",
            "Omap": "o",
            "Q": "q",
            "V": "v",
            "beta": "beta",
            "cu_seqlens": "cu_seqlens",
            "flags": "flags",
            "gate": "gate",
            "initial_state": "initial_state",
            "initial_state_stride_slot": "initial_state_stride_slot",
            "items": "items",
            "num_heads": "num_heads",
            "num_householder": "num_householder",
            "num_items": "num_items",
            "num_seqs": "num_seqs",
            "output_state": "output_state",
            "output_state_indices": "output_state_indices",
            "output_state_stride_slot": "output_state_stride_slot",
            "philox_rounds": "philox_rounds",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "split_ws": "split_workspace",
            "state_indices": "state_indices",
            "state_stride_slot": "state_stride_slot",
            "tmap_ws": "tensormap_workspace",
            "total_tokens": "total_tokens",
        },
        "role": "prefill",
        "select_rule": {
            "kind": "v6_launch",
            "split_items": False,
        },
    },
    "cake_gdp_6693e8af41c5607179c8": {
        "arches": [
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "Q"],
            ["buffer", "K"],
            ["buffer", "V"],
            ["buffer", "O"],
            ["buffer", "Omap"],
            ["buffer", "tmap_ws"],
            ["buffer", "gate"],
            ["buffer", "beta"],
            ["buffer", "cu_seqlens"],
            ["buffer", "items"],
            ["buffer", "initial_state"],
            ["buffer", "output_state"],
            ["parameter", "state_stride_slot"],
            ["parameter", "scale"],
            ["parameter", "num_items"],
            ["parameter", "total_tokens"],
            ["parameter", "num_heads"],
            ["parameter", "num_householder"],
            ["parameter", "flags"],
            ["buffer", "split_ws"],
            ["parameter", "num_seqs"],
            ["buffer", "state_indices"],
            ["buffer", "output_state_indices"],
            ["parameter", "initial_state_stride_slot"],
            ["parameter", "output_state_stride_slot"],
            ["buffer", "rand_seed"],
            ["parameter", "philox_rounds"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "body": "prefill_bw_v6",
        "build": {
            "align": "r2+ctr+tmaw+r3+r3w+qs+c6a+c7+c3+bfold+ord+iss+sa+nomask+yh+yp+bdiag+sepk+sepa+ubeta",
            "arm": "full",
            "cg0": "lock",
            "cp": False,
            "csr": True,
            "diet": "issuer_compact+roll_ah",
            "dispatch": False,
            "du_split_issue": False,
            "fused": "m128",
            "gate_tab": True,
            "householders": 3,
            "inverse": "c",
            "iss_order": "m3m4",
            "ostore": "tma",
            "plan_guard": True,
            "regs": None,
            "scan": "iii",
            "split_du": False,
            "split_items": True,
            "split_thr": -14.43,
            "split_warmup": 256,
            "stamps": "none",
            "state_dtype": "bf16",
            "use_output_state_indices": True,
            "use_state_indices": True,
            "vsplit": False,
            "with_beta": True,
            "xh": False,
        },
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
        },
        "kernel": "cake_gdp_6693e8af41c5607179c8",
        "kernel_symbol": "kernel_cake_gdp_6693e8af41c5607179c8",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 225408,
            "use_pdl": False,
        },
        "library": "cake_gdp_6693e8af41c5607179c8",
        "logical": {
            "K": "k",
            "O": "o",
            "Omap": "o",
            "Q": "q",
            "V": "v",
            "beta": "beta",
            "cu_seqlens": "cu_seqlens",
            "flags": "flags",
            "gate": "gate",
            "initial_state": "initial_state",
            "initial_state_stride_slot": "initial_state_stride_slot",
            "items": "items",
            "num_heads": "num_heads",
            "num_householder": "num_householder",
            "num_items": "num_items",
            "num_seqs": "num_seqs",
            "output_state": "output_state",
            "output_state_indices": "output_state_indices",
            "output_state_stride_slot": "output_state_stride_slot",
            "philox_rounds": "philox_rounds",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "split_ws": "split_workspace",
            "state_indices": "state_indices",
            "state_stride_slot": "state_stride_slot",
            "tmap_ws": "tensormap_workspace",
            "total_tokens": "total_tokens",
        },
        "role": "prefill",
        "select_rule": {
            "kind": "v6_launch",
            "split_items": True,
        },
    },
    "cake_gdp_8475e181158798c9d4a5": {
        "arches": [
            "sm_100a",
        ],
        "arg_plan": [
            ["buffer", "Q"],
            ["buffer", "K"],
            ["buffer", "V"],
            ["buffer", "O"],
            ["buffer", "Omap"],
            ["buffer", "tmap_ws"],
            ["buffer", "gate"],
            ["buffer", "beta"],
            ["buffer", "cu_seqlens"],
            ["buffer", "items"],
            ["buffer", "initial_state"],
            ["buffer", "output_state"],
            ["parameter", "state_stride_slot"],
            ["parameter", "scale"],
            ["parameter", "num_items"],
            ["parameter", "total_tokens"],
            ["parameter", "num_heads"],
            ["parameter", "num_householder"],
            ["parameter", "flags"],
            ["buffer", "split_ws"],
            ["parameter", "num_seqs"],
            ["buffer", "state_indices"],
            ["buffer", "output_state_indices"],
            ["parameter", "initial_state_stride_slot"],
            ["parameter", "output_state_stride_slot"],
            ["buffer", "rand_seed"],
            ["parameter", "philox_rounds"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "body": "prefill_bw_v6",
        "build": {
            "align": "r2+ctr+tmaw+r3+r3w+qs+c6a+c7+c3+bfold+ord+iss+sa+nomask+yh+yp+vyh+vyp+bdiag+tailc+sepk+sepa+ubeta",
            "arm": "full",
            "cg0": "lock",
            "cp": False,
            "csr": False,
            "diet": "issuer_compact+roll_ah",
            "dispatch": False,
            "du_split_issue": False,
            "fused": "m128",
            "gate_tab": True,
            "householders": 3,
            "inverse": "c",
            "iss_order": "m3m4",
            "ostore": "tma",
            "plan_guard": True,
            "regs": None,
            "scan": "iii",
            "split_du": False,
            "split_items": False,
            "split_thr": -48.0,
            "split_warmup": 8,
            "stamps": "none",
            "state_dtype": "f16",
            "use_output_state_indices": True,
            "use_state_indices": True,
            "vsplit": False,
            "with_beta": True,
            "xh": False,
        },
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
        },
        "kernel": "cake_gdp_8475e181158798c9d4a5",
        "kernel_symbol": "kernel_cake_gdp_8475e181158798c9d4a5",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 225408,
            "use_pdl": False,
        },
        "library": "cake_gdp_8475e181158798c9d4a5",
        "logical": {
            "K": "k",
            "O": "o",
            "Omap": "o",
            "Q": "q",
            "V": "v",
            "beta": "beta",
            "cu_seqlens": "cu_seqlens",
            "flags": "flags",
            "gate": "gate",
            "initial_state": "initial_state",
            "initial_state_stride_slot": "initial_state_stride_slot",
            "items": "items",
            "num_heads": "num_heads",
            "num_householder": "num_householder",
            "num_items": "num_items",
            "num_seqs": "num_seqs",
            "output_state": "output_state",
            "output_state_indices": "output_state_indices",
            "output_state_stride_slot": "output_state_stride_slot",
            "philox_rounds": "philox_rounds",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "split_ws": "split_workspace",
            "state_indices": "state_indices",
            "state_stride_slot": "state_stride_slot",
            "tmap_ws": "tensormap_workspace",
            "total_tokens": "total_tokens",
        },
        "role": "prefill",
        "select_rule": {
            "kind": "v6_launch",
            "split_items": False,
        },
    },
    "cake_gdp_ba36d48fad7bab1f4e83": {
        "arches": [
            "sm_100a",
        ],
        "arg_plan": [
            ["buffer", "Q"],
            ["buffer", "K"],
            ["buffer", "V"],
            ["buffer", "O"],
            ["buffer", "Omap"],
            ["buffer", "tmap_ws"],
            ["buffer", "gate"],
            ["buffer", "beta"],
            ["buffer", "cu_seqlens"],
            ["buffer", "items"],
            ["buffer", "initial_state"],
            ["buffer", "output_state"],
            ["parameter", "state_stride_slot"],
            ["parameter", "scale"],
            ["parameter", "num_items"],
            ["parameter", "total_tokens"],
            ["parameter", "num_heads"],
            ["parameter", "num_householder"],
            ["parameter", "flags"],
            ["buffer", "split_ws"],
            ["parameter", "num_seqs"],
            ["buffer", "state_indices"],
            ["buffer", "output_state_indices"],
            ["parameter", "initial_state_stride_slot"],
            ["parameter", "output_state_stride_slot"],
            ["buffer", "rand_seed"],
            ["parameter", "philox_rounds"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "body": "prefill_bw_v6",
        "build": {
            "align": "r2+ctr+tmaw+r3+r3w+qs+c6a+c7+c3+bfold+ord+iss+sa+nomask+yh+yp+vyh+vyp+bdiag+sepk+sepa+ubeta",
            "arm": "full",
            "cg0": "lock",
            "cp": False,
            "csr": True,
            "diet": "issuer_compact+roll_ah",
            "dispatch": False,
            "du_split_issue": False,
            "fused": "m128",
            "gate_tab": True,
            "householders": 3,
            "inverse": "c",
            "iss_order": "m3m4",
            "ostore": "tma",
            "plan_guard": True,
            "regs": None,
            "scan": "iii",
            "split_du": False,
            "split_items": True,
            "split_thr": -14.43,
            "split_warmup": 256,
            "stamps": "none",
            "state_dtype": "f16",
            "use_output_state_indices": True,
            "use_state_indices": True,
            "vsplit": False,
            "with_beta": True,
            "xh": False,
        },
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
        },
        "kernel": "cake_gdp_ba36d48fad7bab1f4e83",
        "kernel_symbol": "kernel_cake_gdp_ba36d48fad7bab1f4e83",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 225408,
            "use_pdl": False,
        },
        "library": "cake_gdp_ba36d48fad7bab1f4e83",
        "logical": {
            "K": "k",
            "O": "o",
            "Omap": "o",
            "Q": "q",
            "V": "v",
            "beta": "beta",
            "cu_seqlens": "cu_seqlens",
            "flags": "flags",
            "gate": "gate",
            "initial_state": "initial_state",
            "initial_state_stride_slot": "initial_state_stride_slot",
            "items": "items",
            "num_heads": "num_heads",
            "num_householder": "num_householder",
            "num_items": "num_items",
            "num_seqs": "num_seqs",
            "output_state": "output_state",
            "output_state_indices": "output_state_indices",
            "output_state_stride_slot": "output_state_stride_slot",
            "philox_rounds": "philox_rounds",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "split_ws": "split_workspace",
            "state_indices": "state_indices",
            "state_stride_slot": "state_stride_slot",
            "tmap_ws": "tensormap_workspace",
            "total_tokens": "total_tokens",
        },
        "role": "prefill",
        "select_rule": {
            "kind": "v6_launch",
            "split_items": True,
        },
    },
    "cake_gdp_93dcd8eaa220f747ea03": {
        "arches": [
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "Q"],
            ["buffer", "K"],
            ["buffer", "V"],
            ["buffer", "O"],
            ["buffer", "Omap"],
            ["buffer", "tmap_ws"],
            ["buffer", "gate"],
            ["buffer", "beta"],
            ["buffer", "cu_seqlens"],
            ["buffer", "items"],
            ["buffer", "initial_state"],
            ["buffer", "output_state"],
            ["parameter", "state_stride_slot"],
            ["parameter", "scale"],
            ["parameter", "num_items"],
            ["parameter", "total_tokens"],
            ["parameter", "num_heads"],
            ["parameter", "num_householder"],
            ["parameter", "flags"],
            ["buffer", "split_ws"],
            ["parameter", "num_seqs"],
            ["buffer", "state_indices"],
            ["buffer", "output_state_indices"],
            ["parameter", "initial_state_stride_slot"],
            ["parameter", "output_state_stride_slot"],
            ["buffer", "rand_seed"],
            ["parameter", "philox_rounds"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "body": "prefill_bw_v6",
        "build": {
            "align": "r2+ctr+tmaw+r3+r3w+qs+c6a+c7+c3+bfold+ord+iss+sa+nomask+yh+yp+bdiag+tailc+sepk+sepa+ubeta",
            "arm": "full",
            "cg0": "lock",
            "cp": False,
            "csr": False,
            "diet": "issuer_compact+roll_ah",
            "dispatch": False,
            "du_split_issue": False,
            "fused": "m128",
            "gate_tab": True,
            "householders": 3,
            "inverse": "c",
            "iss_order": "m3m4",
            "ostore": "tma",
            "plan_guard": True,
            "regs": None,
            "scan": "iii",
            "split_du": False,
            "split_items": False,
            "split_thr": -48.0,
            "split_warmup": 8,
            "stamps": "none",
            "state_dtype": "f16",
            "use_output_state_indices": True,
            "use_state_indices": True,
            "vsplit": False,
            "with_beta": True,
            "xh": False,
        },
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
        },
        "kernel": "cake_gdp_93dcd8eaa220f747ea03",
        "kernel_symbol": "kernel_cake_gdp_93dcd8eaa220f747ea03",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 225408,
            "use_pdl": False,
        },
        "library": "cake_gdp_93dcd8eaa220f747ea03",
        "logical": {
            "K": "k",
            "O": "o",
            "Omap": "o",
            "Q": "q",
            "V": "v",
            "beta": "beta",
            "cu_seqlens": "cu_seqlens",
            "flags": "flags",
            "gate": "gate",
            "initial_state": "initial_state",
            "initial_state_stride_slot": "initial_state_stride_slot",
            "items": "items",
            "num_heads": "num_heads",
            "num_householder": "num_householder",
            "num_items": "num_items",
            "num_seqs": "num_seqs",
            "output_state": "output_state",
            "output_state_indices": "output_state_indices",
            "output_state_stride_slot": "output_state_stride_slot",
            "philox_rounds": "philox_rounds",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "split_ws": "split_workspace",
            "state_indices": "state_indices",
            "state_stride_slot": "state_stride_slot",
            "tmap_ws": "tensormap_workspace",
            "total_tokens": "total_tokens",
        },
        "role": "prefill",
        "select_rule": {
            "kind": "v6_launch",
            "split_items": False,
        },
    },
    "cake_gdp_32f15e1a1b2e2ffc9980": {
        "arches": [
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "Q"],
            ["buffer", "K"],
            ["buffer", "V"],
            ["buffer", "O"],
            ["buffer", "Omap"],
            ["buffer", "tmap_ws"],
            ["buffer", "gate"],
            ["buffer", "beta"],
            ["buffer", "cu_seqlens"],
            ["buffer", "items"],
            ["buffer", "initial_state"],
            ["buffer", "output_state"],
            ["parameter", "state_stride_slot"],
            ["parameter", "scale"],
            ["parameter", "num_items"],
            ["parameter", "total_tokens"],
            ["parameter", "num_heads"],
            ["parameter", "num_householder"],
            ["parameter", "flags"],
            ["buffer", "split_ws"],
            ["parameter", "num_seqs"],
            ["buffer", "state_indices"],
            ["buffer", "output_state_indices"],
            ["parameter", "initial_state_stride_slot"],
            ["parameter", "output_state_stride_slot"],
            ["buffer", "rand_seed"],
            ["parameter", "philox_rounds"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "body": "prefill_bw_v6",
        "build": {
            "align": "r2+ctr+tmaw+r3+r3w+qs+c6a+c7+c3+bfold+ord+iss+sa+nomask+yh+yp+bdiag+sepk+sepa+ubeta",
            "arm": "full",
            "cg0": "lock",
            "cp": False,
            "csr": True,
            "diet": "issuer_compact+roll_ah",
            "dispatch": False,
            "du_split_issue": False,
            "fused": "m128",
            "gate_tab": True,
            "householders": 3,
            "inverse": "c",
            "iss_order": "m3m4",
            "ostore": "tma",
            "plan_guard": True,
            "regs": None,
            "scan": "iii",
            "split_du": False,
            "split_items": True,
            "split_thr": -14.43,
            "split_warmup": 256,
            "stamps": "none",
            "state_dtype": "f16",
            "use_output_state_indices": True,
            "use_state_indices": True,
            "vsplit": False,
            "with_beta": True,
            "xh": False,
        },
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
        },
        "kernel": "cake_gdp_32f15e1a1b2e2ffc9980",
        "kernel_symbol": "kernel_cake_gdp_32f15e1a1b2e2ffc9980",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 225408,
            "use_pdl": False,
        },
        "library": "cake_gdp_32f15e1a1b2e2ffc9980",
        "logical": {
            "K": "k",
            "O": "o",
            "Omap": "o",
            "Q": "q",
            "V": "v",
            "beta": "beta",
            "cu_seqlens": "cu_seqlens",
            "flags": "flags",
            "gate": "gate",
            "initial_state": "initial_state",
            "initial_state_stride_slot": "initial_state_stride_slot",
            "items": "items",
            "num_heads": "num_heads",
            "num_householder": "num_householder",
            "num_items": "num_items",
            "num_seqs": "num_seqs",
            "output_state": "output_state",
            "output_state_indices": "output_state_indices",
            "output_state_stride_slot": "output_state_stride_slot",
            "philox_rounds": "philox_rounds",
            "rand_seed": "rand_seed",
            "scale": "scale",
            "split_ws": "split_workspace",
            "state_indices": "state_indices",
            "state_stride_slot": "state_stride_slot",
            "tmap_ws": "tensormap_workspace",
            "total_tokens": "total_tokens",
        },
        "role": "prefill",
        "select_rule": {
            "kind": "v6_launch",
            "split_items": True,
        },
    },
    "cake_gdp_7b036db8b65d3cd63457": {
        "arches": [
            "sm_100a",
            "sm_103a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "initial_state",
            ],
            [
                "buffer",
                "output_state",
            ],
            [
                "buffer",
                "g",
            ],
            [
                "buffer",
                "beta",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "row_seq",
            ],
            [
                "buffer",
                "row_tok",
            ],
            [
                "buffer",
                "cu_seqlens",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "flags",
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
        "body": "lanerow",
        "build": {
            "max_t_steps": 8,
            "num_householder": 3,
            "prefill_rows": True,
            "t_steps": 1,
            "use_qk_l2norm": False,
            "variant": "l8r4",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 1,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_7b036db8b65d3cd63457",
        "kernel_symbol": "kernel_cake_gdp_7b036db8b65d3cd63457",
        "launch": {
            "block": (
                128,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 2944,
            "use_pdl": False,
        },
        "library": "cake_gdp_7b036db8b65d3cd63457",
        "logical": {
            "beta": "beta",
            "cu_seqlens": "cu_seqlens",
            "flags": "flags",
            "g": "g",
            "heads": "heads",
            "initial_state": "initial_state",
            "k": "k",
            "out": "out",
            "output_state": "output_state",
            "output_state_indices": "output_state_indices",
            "q": "q",
            "row_seq": "row_seq",
            "row_tok": "row_tok",
            "scale": "scale",
            "state_indices": "state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": {
            "kind": "prefill_rows",
        },
    },
    "cake_gdp_ef1e8502389220ca8fe8": {
        "arches": [
            "sm_100a",
            "sm_103a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "initial_state",
            ],
            [
                "buffer",
                "output_state",
            ],
            [
                "buffer",
                "g",
            ],
            [
                "buffer",
                "beta",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "row_seq",
            ],
            [
                "buffer",
                "row_tok",
            ],
            [
                "buffer",
                "cu_seqlens",
            ],
            [
                "buffer",
                "rand_seed",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "flags",
            ],
            [
                "parameter",
                "philox_rounds",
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
        "body": "lanerow",
        "build": {
            "max_t_steps": 8,
            "num_householder": 3,
            "prefill_rows": True,
            "state_dtype": "bf16",
            "t_steps": 1,
            "use_qk_l2norm": False,
            "variant": "l8r4",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 1,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_ef1e8502389220ca8fe8",
        "kernel_symbol": "kernel_cake_gdp_ef1e8502389220ca8fe8",
        "launch": {
            "block": (
                128,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 2944,
            "use_pdl": False,
        },
        "library": "cake_gdp_ef1e8502389220ca8fe8",
        "logical": {
            "beta": "beta",
            "cu_seqlens": "cu_seqlens",
            "flags": "flags",
            "g": "g",
            "heads": "heads",
            "initial_state": "initial_state",
            "k": "k",
            "out": "out",
            "output_state": "output_state",
            "output_state_indices": "output_state_indices",
            "philox_rounds": "philox_rounds",
            "q": "q",
            "rand_seed": "rand_seed",
            "row_seq": "row_seq",
            "row_tok": "row_tok",
            "scale": "scale",
            "state_indices": "state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": {
            "kind": "prefill_rows",
        },
    },
    "cake_gdp_a5fd7f38b71f80349267": {
        "arches": [
            "sm_100a",
            "sm_103a",
        ],
        "arg_plan": [
            [
                "buffer",
                "q",
            ],
            [
                "buffer",
                "k",
            ],
            [
                "buffer",
                "v",
            ],
            [
                "buffer",
                "initial_state",
            ],
            [
                "buffer",
                "output_state",
            ],
            [
                "buffer",
                "g",
            ],
            [
                "buffer",
                "beta",
            ],
            [
                "buffer",
                "out",
            ],
            [
                "buffer",
                "state_indices",
            ],
            [
                "buffer",
                "output_state_indices",
            ],
            [
                "buffer",
                "row_seq",
            ],
            [
                "buffer",
                "row_tok",
            ],
            [
                "buffer",
                "cu_seqlens",
            ],
            [
                "buffer",
                "rand_seed",
            ],
            [
                "parameter",
                "heads",
            ],
            [
                "parameter",
                "scale",
            ],
            [
                "parameter",
                "flags",
            ],
            [
                "parameter",
                "philox_rounds",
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
        "body": "lanerow",
        "build": {
            "max_t_steps": 8,
            "num_householder": 3,
            "prefill_rows": True,
            "state_dtype": "f16",
            "t_steps": 1,
            "use_qk_l2norm": False,
            "variant": "l8r4",
        },
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_state": 1,
            "kind": "state_heads",
        },
        "kernel": "cake_gdp_a5fd7f38b71f80349267",
        "kernel_symbol": "kernel_cake_gdp_a5fd7f38b71f80349267",
        "launch": {
            "block": (
                128,
                1,
                1,
            ),
            "cluster": (
                1,
                1,
                1,
            ),
            "cooperative": False,
            "dynamic_smem_bytes": 2944,
            "use_pdl": False,
        },
        "library": "cake_gdp_a5fd7f38b71f80349267",
        "logical": {
            "beta": "beta",
            "cu_seqlens": "cu_seqlens",
            "flags": "flags",
            "g": "g",
            "heads": "heads",
            "initial_state": "initial_state",
            "k": "k",
            "out": "out",
            "output_state": "output_state",
            "output_state_indices": "output_state_indices",
            "philox_rounds": "philox_rounds",
            "q": "q",
            "rand_seed": "rand_seed",
            "row_seq": "row_seq",
            "row_tok": "row_tok",
            "scale": "scale",
            "state_indices": "state_indices",
            "v": "v",
        },
        "role": "decode",
        "select_rule": {
            "kind": "prefill_rows",
        },
    },
}
ROUTES: dict[str, dict[str, list[str]]] = {
    "sm_90a": {
        "decode_nh1": [
            "cake_gdp_78fc9caafee16e2af047",
            "cake_gdp_f3f05058d0b4a43f6589",
            "cake_gdp_527260b8ec384f213efd",
        ],
        "decode_nh2": [
            "cake_gdp_3342c82179fa758b0570",
            "cake_gdp_aa7f7810c60fe76c14a6",
            "cake_gdp_09db3ffab8d0378caa18",
        ],
        "decode_nh3": [
            "cake_gdp_068a895d0c8fa77ed2f9",
            "cake_gdp_fefa1931e0ddadb74891",
            "cake_gdp_e3643cae4c9fe94f434c",
            "cake_gdp_159ecba6294f1c73ed91",
            "cake_gdp_27eb88658ee4bdc4ae35",
            "cake_gdp_baca2c2d21cf59fc2d3c",
            "cake_gdp_32a3f37f5ef3015142a5",
            "cake_gdp_46ef1a68db53b4c532e9",
            "cake_gdp_f0b0248a8e7d3ad6047d",
            "cake_gdp_a226c899893599e679a3",
            "cake_gdp_f65e08f2c35db6ffe971",
            "cake_gdp_1a3d01a5826508d64a06",
            "cake_gdp_3cbdef34ce5b580c2216",
            "cake_gdp_5970bfa6676087a3ce92",
            "cake_gdp_450bb0db3b79acafa419",
            "cake_gdp_c51f69d9ac126bbaab36",
            "cake_gdp_585a5ea4cbdd07f1b2a8",
            "cake_gdp_8f8062d89b8b871f1e2f",
            "cake_gdp_6bb51453cd15a43da9c2",
            "cake_gdp_bc76e12e0c247b44a27d",
            "cake_gdp_5bc4ef21b6e7aefed05f",
            "cake_gdp_ee0cdd5d391a7f594356",
            "cake_gdp_7e4385817ba59915bc61",
            "cake_gdp_8e26e2c2d0cb0a7fbee9",
            "cake_gdp_cbb122ec06d8e7bfbdab",
            "cake_gdp_f5d305e6f05978caca3c",
            "cake_gdp_efdf403e0df822bfc83f",
            "cake_gdp_bb55d7d5e4db0d95acce",
            "cake_gdp_11085a9519b214993653",
            "cake_gdp_8aabe827188edf904960",
            "cake_gdp_b245506c43aed8c3e6b4",
            "cake_gdp_16d24c9e19fa73fe57ee",
            "cake_gdp_b047f2f1a20630e6f36b",
            "cake_gdp_c3cf32174475946d9c35",
            "cake_gdp_9bfd49d6bbbb3d849f30",
            "cake_gdp_72b6872c98ed9abf0bdf",
            "cake_gdp_e1047159db983943d97b",
            "cake_gdp_4c574be45e595fe98665",
            "cake_gdp_db30017cc306551537d8",
            "cake_gdp_03fc4d822d2896c11df9",
            "cake_gdp_2bbb0a6eea719d10ec5c",
            "cake_gdp_c26823b0a9a42e400ad0",
            "cake_gdp_e506863593932b5cf7d2",
            "cake_gdp_a5f2411d386e80d6c500",
            "cake_gdp_0e9af5fb535caec5f960",
            "cake_gdp_ce8bf154da25575debfc",
            "cake_gdp_1c6ad03765f1bd23c1e5",
            "cake_gdp_6460d305a7436a5eda12",
            "cake_gdp_ae622f0721e58badd635",
            "cake_gdp_cedacb386ed486fd72f3",
            "cake_gdp_874cd0d41f13ca97e6b4",
            "cake_gdp_9742a9241ec8182859c2",
            "cake_gdp_3c2def0bd51218107043",
            "cake_gdp_0b1f1ac52e0fc7952612",
            "cake_gdp_65488f33c4ca2d8d92b6",
            "cake_gdp_9a2185b028945a2e23ba",
            "cake_gdp_04f3afb0aadb604df670",
        ],
        "decode_nh4": [
            "cake_gdp_3425d6511e4eab4896cd",
            "cake_gdp_717ce3c684b41c37e673",
            "cake_gdp_1654ec2bd9e2b4374ad9",
            "cake_gdp_28ec40a9945aa59a0b8c",
        ],
        "prefill": [
            "cake_gdp_0de8fd0ee57885709a1c",
            "cake_gdp_c81addff1e986f49ec99",
            "cake_gdp_55a7b3c2baf155618309",
            "cake_gdp_c8580552e73f2264f8eb",
            "cake_gdp_f39daf3dd3cf89844fc1",
            "cake_gdp_3220d37914678385a837",
            "cake_gdp_245414df8449fb1825a1",
            "cake_gdp_b81854850bf4b769295c",
            "cake_gdp_5acbda2bd1002fd68a95",
            "cake_gdp_edfb71d95c7a9c2a133d",
            "cake_gdp_446ecf26f72f95aacf84",
            "cake_gdp_6108f3bb9a5231a2ccab",
            "cake_gdp_31952c28b9b7f7594e32",
            "cake_gdp_90c40c9a853e217d9464",
            "cake_gdp_d8969198c1f1eb037c80",
            "cake_gdp_334cfa42025043287dfa",
            "cake_gdp_1e2a7c403e001992a9ab",
            "cake_gdp_211b8da4524ef7521831",
            "cake_gdp_ed0fe549c29bfea0e630",
            "cake_gdp_71f8debab3ae18406d42",
            "cake_gdp_37c6028c95caba45b1b7",
            "cake_gdp_049e6951574f25e23970",
            "cake_gdp_7958bd9bd60ebbb84526",
            "cake_gdp_476a8a776a1aee990a17",
            "cake_gdp_62174fddd803bf9242d3",
            "cake_gdp_560933fb0b3a7443d5f7",
            "cake_gdp_96833a5d77fc47949c3f",
            "cake_gdp_81b7da5769816dc00860",
            "cake_gdp_d0e6f84f8cc635c32632",
        ],
    },
    "sm_100a": {
        "decode_nh1": [
            "cake_gdp_78fc9caafee16e2af047",
            "cake_gdp_f3f05058d0b4a43f6589",
        ],
        "decode_nh2": [
            "cake_gdp_3342c82179fa758b0570",
            "cake_gdp_aa7f7810c60fe76c14a6",
        ],
        "decode_nh3": [
            "cake_gdp_f2f0c7abbf10082a6996",
            "cake_gdp_e156ee45668b2455e46d",
            "cake_gdp_4d40c98af90453032200",
            "cake_gdp_fefa1931e0ddadb74891",
            "cake_gdp_e3643cae4c9fe94f434c",
            "cake_gdp_159ecba6294f1c73ed91",
            "cake_gdp_27eb88658ee4bdc4ae35",
            "cake_gdp_32a3f37f5ef3015142a5",
            "cake_gdp_46ef1a68db53b4c532e9",
            "cake_gdp_f0b0248a8e7d3ad6047d",
            "cake_gdp_a226c899893599e679a3",
            "cake_gdp_f65e08f2c35db6ffe971",
            "cake_gdp_1a3d01a5826508d64a06",
            "cake_gdp_3cbdef34ce5b580c2216",
            "cake_gdp_5970bfa6676087a3ce92",
            "cake_gdp_450bb0db3b79acafa419",
            "cake_gdp_c51f69d9ac126bbaab36",
            "cake_gdp_585a5ea4cbdd07f1b2a8",
            "cake_gdp_dbd09ba202e904a29148",
            "cake_gdp_8f4ad44e524af3f3cbb9",
            "cake_gdp_0f9d4678110f025383b2",
            "cake_gdp_e1047159db983943d97b",
            "cake_gdp_c3cf32174475946d9c35",
            "cake_gdp_6bb51453cd15a43da9c2",
            "cake_gdp_5bc4ef21b6e7aefed05f",
            "cake_gdp_ee0cdd5d391a7f594356",
            "cake_gdp_cbb122ec06d8e7bfbdab",
            "cake_gdp_9bfd49d6bbbb3d849f30",
            "cake_gdp_0c31b01fa2a76d426c5f",
            "cake_gdp_72b6872c98ed9abf0bdf",
            "cake_gdp_bc76e12e0c247b44a27d",
            "cake_gdp_7e4385817ba59915bc61",
            "cake_gdp_bb55d7d5e4db0d95acce",
            "cake_gdp_8e26e2c2d0cb0a7fbee9",
            "cake_gdp_16d24c9e19fa73fe57ee",
            "cake_gdp_f5d305e6f05978caca3c",
            "cake_gdp_b047f2f1a20630e6f36b",
            "cake_gdp_efdf403e0df822bfc83f",
            "cake_gdp_ff55032bc5fdf2697d77",
        ],
        "decode_nh4": [
            "cake_gdp_3425d6511e4eab4896cd",
            "cake_gdp_717ce3c684b41c37e673",
        ],
        "prefill": [
            "cake_gdp_c78137b48d0016494dfd",
            "cake_gdp_94a25162f6a0185a9748",
            "cake_gdp_e0a7267c8bcd1c548812",
            "cake_gdp_9b665179a68a6f820205",
            "cake_gdp_9313b57d5eac044fcade",
            "cake_gdp_88158dcb4de4c98685ac",
            "cake_gdp_8475e181158798c9d4a5",
            "cake_gdp_ba36d48fad7bab1f4e83",
            "cake_gdp_0b7627d1b3b2bad48c4c",
        ],
        "prefill_rows": [
            "cake_gdp_7b036db8b65d3cd63457",
            "cake_gdp_ef1e8502389220ca8fe8",
            "cake_gdp_a5fd7f38b71f80349267",
        ],
    },
    "sm_103a": {
        "decode_nh1": [
            "cake_gdp_78fc9caafee16e2af047",
            "cake_gdp_f3f05058d0b4a43f6589",
        ],
        "decode_nh2": [
            "cake_gdp_3342c82179fa758b0570",
            "cake_gdp_aa7f7810c60fe76c14a6",
        ],
        "decode_nh3": [
            "cake_gdp_f2f0c7abbf10082a6996",
            "cake_gdp_e156ee45668b2455e46d",
            "cake_gdp_4d40c98af90453032200",
            "cake_gdp_fefa1931e0ddadb74891",
            "cake_gdp_e3643cae4c9fe94f434c",
            "cake_gdp_159ecba6294f1c73ed91",
            "cake_gdp_27eb88658ee4bdc4ae35",
            "cake_gdp_32a3f37f5ef3015142a5",
            "cake_gdp_46ef1a68db53b4c532e9",
            "cake_gdp_f0b0248a8e7d3ad6047d",
            "cake_gdp_a226c899893599e679a3",
            "cake_gdp_f65e08f2c35db6ffe971",
            "cake_gdp_1a3d01a5826508d64a06",
            "cake_gdp_3cbdef34ce5b580c2216",
            "cake_gdp_5970bfa6676087a3ce92",
            "cake_gdp_450bb0db3b79acafa419",
            "cake_gdp_c51f69d9ac126bbaab36",
            "cake_gdp_585a5ea4cbdd07f1b2a8",
            "cake_gdp_dbd09ba202e904a29148",
            "cake_gdp_8f4ad44e524af3f3cbb9",
            "cake_gdp_0f9d4678110f025383b2",
            "cake_gdp_e1047159db983943d97b",
            "cake_gdp_c3cf32174475946d9c35",
            "cake_gdp_6bb51453cd15a43da9c2",
            "cake_gdp_5bc4ef21b6e7aefed05f",
            "cake_gdp_ee0cdd5d391a7f594356",
            "cake_gdp_cbb122ec06d8e7bfbdab",
            "cake_gdp_9bfd49d6bbbb3d849f30",
            "cake_gdp_0c31b01fa2a76d426c5f",
            "cake_gdp_72b6872c98ed9abf0bdf",
            "cake_gdp_bc76e12e0c247b44a27d",
            "cake_gdp_7e4385817ba59915bc61",
            "cake_gdp_bb55d7d5e4db0d95acce",
            "cake_gdp_8e26e2c2d0cb0a7fbee9",
            "cake_gdp_16d24c9e19fa73fe57ee",
            "cake_gdp_f5d305e6f05978caca3c",
            "cake_gdp_b047f2f1a20630e6f36b",
            "cake_gdp_efdf403e0df822bfc83f",
            "cake_gdp_ff55032bc5fdf2697d77",
        ],
        "decode_nh4": [
            "cake_gdp_3425d6511e4eab4896cd",
            "cake_gdp_717ce3c684b41c37e673",
        ],
        "prefill": [
            "cake_gdp_a8e76c613dc497836f81",
            "cake_gdp_a818a34283442eaa4021",
            "cake_gdp_cbea7717b38cd025833f",
            "cake_gdp_a6d92b02e9a84459679c",
            "cake_gdp_bfed78e24f9d4db261ba",
            "cake_gdp_6693e8af41c5607179c8",
            "cake_gdp_93dcd8eaa220f747ea03",
            "cake_gdp_32f15e1a1b2e2ffc9980",
            "cake_gdp_d69340d191df1f103985",
        ],
        "prefill_rows": [
            "cake_gdp_7b036db8b65d3cd63457",
            "cake_gdp_ef1e8502389220ca8fe8",
            "cake_gdp_a5fd7f38b71f80349267",
        ],
    },
    "sm_107a": {
        "decode_nh1": [
            "cake_gdp_78fc9caafee16e2af047",
            "cake_gdp_f3f05058d0b4a43f6589",
        ],
        "decode_nh2": [
            "cake_gdp_3342c82179fa758b0570",
            "cake_gdp_aa7f7810c60fe76c14a6",
        ],
        "decode_nh3": [
            "cake_gdp_f2f0c7abbf10082a6996",
            "cake_gdp_e156ee45668b2455e46d",
            "cake_gdp_4d40c98af90453032200",
            "cake_gdp_fefa1931e0ddadb74891",
            "cake_gdp_e3643cae4c9fe94f434c",
            "cake_gdp_159ecba6294f1c73ed91",
            "cake_gdp_27eb88658ee4bdc4ae35",
            "cake_gdp_32a3f37f5ef3015142a5",
            "cake_gdp_46ef1a68db53b4c532e9",
            "cake_gdp_f0b0248a8e7d3ad6047d",
            "cake_gdp_a226c899893599e679a3",
            "cake_gdp_f65e08f2c35db6ffe971",
            "cake_gdp_1a3d01a5826508d64a06",
            "cake_gdp_3cbdef34ce5b580c2216",
            "cake_gdp_5970bfa6676087a3ce92",
            "cake_gdp_450bb0db3b79acafa419",
            "cake_gdp_c51f69d9ac126bbaab36",
            "cake_gdp_585a5ea4cbdd07f1b2a8",
            "cake_gdp_dbd09ba202e904a29148",
            "cake_gdp_8f4ad44e524af3f3cbb9",
            "cake_gdp_0f9d4678110f025383b2",
            "cake_gdp_e1047159db983943d97b",
            "cake_gdp_c3cf32174475946d9c35",
            "cake_gdp_6bb51453cd15a43da9c2",
            "cake_gdp_5bc4ef21b6e7aefed05f",
            "cake_gdp_ee0cdd5d391a7f594356",
            "cake_gdp_cbb122ec06d8e7bfbdab",
            "cake_gdp_9bfd49d6bbbb3d849f30",
            "cake_gdp_0c31b01fa2a76d426c5f",
            "cake_gdp_72b6872c98ed9abf0bdf",
            "cake_gdp_bc76e12e0c247b44a27d",
            "cake_gdp_7e4385817ba59915bc61",
            "cake_gdp_bb55d7d5e4db0d95acce",
            "cake_gdp_8e26e2c2d0cb0a7fbee9",
            "cake_gdp_16d24c9e19fa73fe57ee",
            "cake_gdp_f5d305e6f05978caca3c",
            "cake_gdp_b047f2f1a20630e6f36b",
            "cake_gdp_efdf403e0df822bfc83f",
            "cake_gdp_ff55032bc5fdf2697d77",
        ],
        "decode_nh4": [
            "cake_gdp_3425d6511e4eab4896cd",
            "cake_gdp_717ce3c684b41c37e673",
        ],
    },
}

# One verified build per architecture: H100 / H200 (``sm_90a``), B200 / GB200
# (``sm_100a``), B300 / GB300 (``sm_103a``) and R200 / VR200 (``sm_107a``; the
# programs and bands of ``sm_100a``).  Every architecture is compiled
# with its exact ``-gencode`` flag set (``build.json`` ``arch_flags``); there is
# no family fallback.
ARCHES = ("sm_90a", "sm_100a", "sm_103a", "sm_107a")
ARCH_BY_CAPABILITY: dict[tuple[int, int], str] = {
    (9, 0): "sm_90a",
    (10, 0): "sm_100a",
    (10, 3): "sm_103a",
    (10, 7): "sm_107a",
}
HEAD_SIZE_K = 128
HEAD_SIZE_V = 64
NUM_HOUSEHOLDER = (1, 2, 3, 4)
# The FP32 state pool is read with 16-byte asynchronous copies: a 16-byte aligned
# base and strides that are multiples of four elements.  One-line switch: a
# 256-bit-store program raises these to 32 bytes / eight elements.
STATE_ALIGNMENT_BYTES = 16
STATE_STRIDE_ELEMENTS = 4
# The FP16 state pool is read and written in 8-byte pieces of four elements: an
# 8-byte aligned base and the same strides.
F16_STATE_ALIGNMENT_BYTES = 8
# The state pool dtypes of the decode records, as their build spells them
# (``build["state_dtype"]``; an FP32 record spells none).
STATE_DTYPES: dict[torch.dtype, str] = {torch.float32: "f32", torch.float16: "f16"}
# Logical argument names the public API binds; every module record maps its
# kernel parameter names onto this vocabulary (``record["logical"]``).
LOGICAL_TENSORS = (
    "q",
    "k",
    "v",
    "state",
    "A_log",
    "a",
    "dt_bias",
    "b",
    "out",
    "initial_state_indices",
    "output_state_indices",
    "ssm_state_indices",
    "rand_seed",
)
LOGICAL_SCALARS = (
    "heads",
    "num_tokens",
    "scale",
    "lower_bound",
    "disable_state_update",
    "use_ssm_state_indices",
    "philox_rounds",
)


def route_key(num_householder: int, use_qk_l2norm: bool = True) -> str:
    """Name the route of one public call: ``decode_nh<n>`` (``_raw`` without the fused q / k L2 normalization)."""

    n = int(num_householder)
    if n not in NUM_HOUSEHOLDER:
        raise ValueError(
            f"num_householder must be one of {NUM_HOUSEHOLDER}, got {num_householder!r}"
        )
    return f"decode_nh{n}" + ("" if use_qk_l2norm else "_raw")


def arch_for_capability(device_capability: Sequence[int]) -> str | None:
    """Name the exported architecture for one device capability, if any."""

    values = [int(value) for value in device_capability]
    if len(values) != 2:
        return None
    return ARCH_BY_CAPABILITY.get((values[0], values[1]))


def state_dtype_key(state_dtype: torch.dtype) -> str:
    """The records' spelling of a state pool dtype (``build["state_dtype"]``): ``"f32"`` or ``"f16"``."""

    key = STATE_DTYPES.get(state_dtype)
    if key is None:
        raise ValueError(
            f"the Cake GDP decode state pool is one of {list(STATE_DTYPES)}, got {state_dtype!r}"
        )
    return key


def _route_names(
    arch: str, num_householder: int, use_qk_l2norm: bool, state_dtype: torch.dtype
) -> tuple[str, ...]:
    """The records of one route on ``arch`` whose state pool is ``state_dtype``, filtered once per argument set
    (cached: an eager call pays no filtering).  ``num_householder`` and ``use_qk_l2norm`` are cached as ``int`` and
    ``bool``, so a NumPy or torch scalar of the same value reuses that entry."""

    return _route_names_cached(
        arch, int(num_householder), bool(use_qk_l2norm), state_dtype
    )


@functools.cache
def _route_names_cached(
    arch: str, num_householder: int, use_qk_l2norm: bool, state_dtype: torch.dtype
) -> tuple[str, ...]:
    key = state_dtype_key(state_dtype)
    names = ROUTES.get(arch, {}).get(route_key(num_householder, use_qk_l2norm), ())
    return tuple(
        name
        for name in names
        if MODULES[name]["build"].get("state_dtype", "f32") == key
    )


def supported_num_householder(
    arch: str, use_qk_l2norm: bool = True, *, state_dtype: torch.dtype = torch.float32
) -> tuple[int, ...]:
    """The ``n`` values with an exported route on ``arch`` for a ``state_dtype`` state pool."""

    return tuple(
        n for n in NUM_HOUSEHOLDER if _route_names(arch, n, use_qk_l2norm, state_dtype)
    )


def max_num_tokens(
    arch: str,
    num_householder: int,
    use_qk_l2norm: bool = True,
    *,
    state_dtype: torch.dtype = torch.float32,
) -> int:
    """The largest token count ``T`` an exported program of the route admits for a ``state_dtype`` state pool (0
    when the route has none)."""

    names = _route_names(arch, num_householder, use_qk_l2norm, state_dtype)
    bound = 0
    for name in names:
        build = MODULES[name]["build"]
        bound = max(
            bound,
            build["t_steps"] if build["t_steps"] is not None else build["max_t_steps"],
        )
    return bound


def route_applies(
    *,
    device_capability: Sequence[int],
    num_householder: int,
    num_tokens: int,
    use_qk_l2norm: bool = True,
    state_dtype: torch.dtype = torch.float32,
) -> bool:
    """Whether the verified export owns one decode call on a ``state_dtype`` state pool (``False`` for a dtype
    outside :data:`STATE_DTYPES`, as the package's ``is_cake_gdp_supported`` answers)."""

    arch = arch_for_capability(device_capability)
    if (
        arch is None
        or int(num_householder) not in NUM_HOUSEHOLDER
        or state_dtype not in tuple(STATE_DTYPES)
    ):
        return False
    return (
        1
        <= int(num_tokens)
        <= max_num_tokens(arch, num_householder, use_qk_l2norm, state_dtype=state_dtype)
    )


def route_modules(
    arch: str, num_householder: int, use_qk_l2norm: bool = True
) -> tuple[str, ...]:
    """Ordered module names of one route on ``arch`` (every program the route may launch)."""

    key = route_key(num_householder, use_qk_l2norm)
    names = ROUTES.get(arch, {}).get(key)
    if not names:
        raise ValueError(
            f"unsupported Cake GDP decode route {key!r} on {arch!r}; exported routes on this architecture: "
            f"{sorted(ROUTES.get(arch, {}))}"
        )
    return tuple(names)


def _waves_x2(waves: Any) -> int:
    """Twice a wave bound of a select cell, an int: the bounds are multiples of 1/2 (a program of two CTAs per head
    runs k x SM heads on 2 k CTAs per SM), so a half-wave edge compares exactly."""

    doubled = 2 * waves
    if isinstance(waves, bool) or doubled != int(doubled) or doubled <= 0:
        raise ValueError(
            f"a Cake GDP decode wave bound must be a positive multiple of 1/2, got {waves!r}"
        )
    return int(doubled)


def _selects(
    rule: Any,
    state_heads: int,
    sm_count: int,
    arch: str,
    *,
    philox_rounds: int = 0,
    snapshot: bool = False,
) -> bool:
    """Whether a program's rule admits ``state_heads = B x HV`` on a device of ``sm_count`` SMs of ``arch`` in the
    launch class (``philox_rounds``, ``snapshot``): ``above < state_heads <= at_most`` (``at_most`` ``None`` =
    unbounded) within the wave bounds ``state_heads <= ctas_per_sm_at_most x sm_count`` / ``state_heads >
    ctas_per_sm_above x sm_count`` and the inclusive ``state_heads >= ctas_per_sm_at_least x sm_count`` /
    ``state_heads < ctas_per_sm_below x sm_count`` when the rule carries them.  An FP16 record's cell may also bound
    the launch class: ``rounds_at_least <= philox_rounds <= rounds_at_most`` (inclusive; an absent bound is open;
    ``philox_rounds`` is 0 for a call that rounds to nearest even) and ``snapshot`` equal to the cell's when it
    names one (``True`` for a call that stores per-token snapshots).  A cell naming ``arches`` applies on those
    architectures only (a band that differs per architecture); a list of such cells is a band of several intervals
    and admits when any cell does.  ``None`` (a runtime program without cells) admits everything.  Each wave bound
    is a positive multiple of 1/2 and compares exactly."""

    if rule is None:
        return True
    if isinstance(rule, list):
        return any(
            _selects(
                cell,
                state_heads,
                sm_count,
                arch,
                philox_rounds=philox_rounds,
                snapshot=snapshot,
            )
            for cell in rule
        )
    kind = rule["kind"]
    if kind != "state_heads_between":
        raise ValueError(f"unknown Cake GDP decode selection rule: {kind!r}")
    arches = rule.get("arches")
    if arches is not None and arch not in arches:
        return False
    rounds_at_least, rounds_at_most = (
        rule.get("rounds_at_least"),
        rule.get("rounds_at_most"),
    )
    if rounds_at_least is not None and philox_rounds < int(rounds_at_least):
        return False
    if rounds_at_most is not None and philox_rounds > int(rounds_at_most):
        return False
    wanted = rule.get("snapshot")
    if wanted is not None and bool(snapshot) != bool(wanted):
        return False
    state_heads, sm_count = int(state_heads), int(sm_count)
    at_most = rule["at_most"]
    if state_heads <= int(rule["above"]) or (
        at_most is not None and state_heads > int(at_most)
    ):
        return False
    waves_at_most, waves_above, waves_at_least, waves_below = (
        rule.get("ctas_per_sm_at_most"),
        rule.get("ctas_per_sm_above"),
        rule.get("ctas_per_sm_at_least"),
        rule.get("ctas_per_sm_below"),
    )
    state_heads2 = 2 * state_heads
    if waves_at_most is not None and state_heads2 > _waves_x2(waves_at_most) * sm_count:
        return False
    if waves_above is not None and state_heads2 <= _waves_x2(waves_above) * sm_count:
        return False
    if (
        waves_at_least is not None
        and state_heads2 < _waves_x2(waves_at_least) * sm_count
    ):
        return False
    if waves_below is not None and state_heads2 >= _waves_x2(waves_below) * sm_count:
        return False
    return True


def selected_module(
    arch: str,
    num_householder: int,
    num_tokens: int,
    state_heads: int,
    *,
    sm_count: int,
    use_qk_l2norm: bool = True,
    state_dtype: torch.dtype = torch.float32,
    philox_rounds: int = 0,
    use_ssm_state_indices: bool = False,
) -> str:
    """The one module a public call launches on ``arch`` for ``num_tokens`` tokens of ``state_heads = B x HV``
    state heads on a device of ``sm_count`` SMs (``sm_count(device_index)``) over a ``state_dtype`` state pool, in
    the launch class of the call: its Philox round count ``philox_rounds`` (0 for a call that rounds to nearest
    even and for an FP32 pool) and whether it stores per-token snapshots (``use_ssm_state_indices``).  Both are
    host values, so the choice reads no tensor.

    This is the band rule of the kernel (its ``band_variant``), spelled once as the records' ``select_rule``
    leaves: a route carries static-token-count programs (``build["t_steps"]`` = the call's ``T``), each owning a
    band of state-head counts (``above < state_heads <= at_most`` within optional wave bounds, multiples of half the
    SM count; a band of several intervals is a list of such cells, and a cell may name the ``arches`` it applies to),
    and runtime-token-count programs (``build["t_steps"]`` ``None``, ``T`` up to ``build["max_t_steps"]``) for
    every other call.  Exactly one static program may admit a call; else the admitting runtime program with the
    fewest ``max_t_steps`` runs (two such programs are an error).  Only the records of the pool's dtype take part
    (``build["state_dtype"]``, ``"f32"`` when absent): an FP16 record has the band of its FP32 twin less the cells
    of the row-split programs (SM90's FP16-only ``l8r2h`` programs, which take a call of their cells instead), so
    outside those cells both pools select the same program body and variant.  The cells of an FP16 record may also bound the launch class
    (:func:`_selects`): a ``snapshot_noise`` sibling admits the stochastic calls with snapshots of its cell and its
    plain program every other call, so they split the band of one FP32 program between them; a ``draw_share``,
    ``stochastic_forms``, ``scaled_rolled`` or ``owner_band`` sibling admits the stochastic calls of its cells (an
    ``owner_band`` sibling those without snapshots), and its plain program every other call.  An FP32 record has
    no class keys, so its choice does not depend on the launch class.

    The choice is a function of these host values only, so it is cached: an eager call pays one lookup.
    """

    return _selected_module_cached(
        arch,
        int(num_householder),
        int(num_tokens),
        int(state_heads),
        int(sm_count),
        bool(use_qk_l2norm),
        state_dtype,
        int(philox_rounds),
        bool(use_ssm_state_indices),
    )


@functools.lru_cache(maxsize=4096)
def _selected_module_cached(
    arch: str,
    num_householder: int,
    num_tokens: int,
    state_heads: int,
    sm_count: int,
    use_qk_l2norm: bool,
    state_dtype: torch.dtype,
    philox_rounds: int,
    snapshot: bool,
) -> str:
    """:func:`selected_module` of normalized host values (an error is raised again on every call, not cached)."""

    if num_tokens < 1:
        raise ValueError("num_tokens must be positive")
    if sm_count < 1:
        raise ValueError("sm_count must be positive")
    route_modules(arch, num_householder, use_qk_l2norm)  # an unknown route raises here
    names = _route_names(arch, num_householder, use_qk_l2norm, state_dtype)
    if not names:
        raise ValueError(
            f"the {route_key(num_householder, use_qk_l2norm)!r} route on {arch!r} has no program for a "
            f"{state_dtype} state pool"
        )

    def admits(name: str) -> bool:
        return _selects(
            MODULES[name]["select_rule"],
            state_heads,
            sm_count,
            arch,
            philox_rounds=philox_rounds,
            snapshot=snapshot,
        )

    static = [
        name
        for name in names
        if MODULES[name]["build"]["t_steps"] == num_tokens and admits(name)
    ]
    if len(static) > 1:
        raise ValueError(
            f"{len(static)} static programs of the {route_key(num_householder, use_qk_l2norm)!r} route on {arch!r} "
            f"admit T={num_tokens}, {state_heads} state heads, philox_rounds={philox_rounds}, "
            f"use_ssm_state_indices={snapshot}: {static}"
        )
    if static:
        return static[0]
    runtime = [
        name
        for name in names
        if MODULES[name]["build"]["t_steps"] is None
        and MODULES[name]["build"]["max_t_steps"] >= num_tokens
        and admits(name)
    ]
    if not runtime:
        raise ValueError(
            f"no exported module of the {route_key(num_householder, use_qk_l2norm)!r} route on {arch!r} admits "
            f"T={num_tokens} tokens, {state_heads} state heads, philox_rounds={philox_rounds}, "
            f"use_ssm_state_indices={snapshot} (T at most "
            f"{max_num_tokens(arch, num_householder, use_qk_l2norm, state_dtype=state_dtype)})"
        )
    fewest = min(MODULES[name]["build"]["max_t_steps"] for name in runtime)
    tied = [name for name in runtime if MODULES[name]["build"]["max_t_steps"] == fewest]
    if len(tied) > 1:
        raise ValueError(
            f"{len(tied)} runtime programs of the {route_key(num_householder, use_qk_l2norm)!r} route on {arch!r} "
            f"admit T={num_tokens}, {state_heads} state heads, philox_rounds={philox_rounds}, "
            f"use_ssm_state_indices={snapshot}: {tied}"
        )
    return tied[0]


# Prefill: the single-pass route, the six flags a ``prefill_flags`` select rule
# spells and the logical argument names the prefill records map their kernel
# parameters to.
PREFILL_ROUTE = "prefill"
PREFILL_FLAGS = (
    "use_initial_state",
    "use_state_indices",
    "store_final_state",
    "unit_gates",
    "unit_beta",
    "segment_pass",
)
PREFILL_LOGICAL_TENSORS = (
    "q",
    "k",
    "v",
    "o",
    "gate",
    "beta",
    "cu_seqlens",
    "state_indices",
    "output_slot_indices",
    "initial_state",
    "output_state",
    "tensormap_workspace",
    "ainv_workspace",
    "items",
    "split_workspace",
    "output_state_indices",
    "rand_seed",
)
PREFILL_LOGICAL_SCALARS = (
    "initial_state_stride_slot",
    "output_state_stride_slot",
    "scale",
    "num_seqs",
    "total_tokens",
    "num_heads",
    "num_householder",
    "total_tiles",
    "metadata_i64_mask",
    "ainv_chunk_stride",
    "state_stride_slot",
    "num_items",
    "flags",
    "philox_rounds",
)


def prefill_route_modules(arch: str, route: str = PREFILL_ROUTE) -> tuple[str, ...]:
    """Ordered module names of one prefill route on ``arch`` (``prefill``: the single-pass programs)."""

    names = ROUTES.get(arch, {}).get(route)
    if not names:
        raise ValueError(
            f"unsupported Cake GDP prefill route {route!r} on {arch!r}; exported routes on this architecture: "
            f"{sorted(ROUTES.get(arch, {}))}"
        )
    return tuple(names)


def prefill_route_applies(
    *, device_capability: Sequence[int], num_householder: int
) -> bool:
    """Whether the verified export owns one prefill call (the single-pass route exists on the device; on the
    Blackwell body, a program built for ``num_householder``)."""

    arch = arch_for_capability(device_capability)
    if arch is None or int(num_householder) not in NUM_HOUSEHOLDER:
        return False
    if arch in V6_ARCHES:
        return int(num_householder) in v6_householders(arch)
    return bool(ROUTES.get(arch, {}).get(PREFILL_ROUTE))


def _prefill_flags(rule: Any) -> dict[str, bool]:
    """The flags a ``prefill_flags`` select rule spells: the six of ``PREFILL_FLAGS`` and any further flag of the
    record's build signature the rule names."""

    if not isinstance(rule, dict) or rule.get("kind") != "prefill_flags":
        raise ValueError(f"not a Cake GDP prefill selection rule: {rule!r}")
    missing = [flag for flag in PREFILL_FLAGS if flag not in rule]
    if missing:
        raise ValueError(
            f"the Cake GDP prefill selection rule {rule!r} lacks the flags {missing}"
        )
    return {flag: bool(value) for flag, value in rule.items() if flag != "kind"}


# The prefill route's programs by what their rules select on, per arch: (the state dtype of the build, the flags the
# rule spells on) -> the (body, name) of each such program in route order.  Built on first use from ROUTES / MODULES,
# which never change, so a call looks its program up instead of walking the route (a rule matches a call iff the flags
# it spells on are the call's flags that are on: a flag either does not spell is off).
_PREFILL_SELECT_INDEX: dict[
    str, dict[tuple[str, frozenset[str]], tuple[tuple[str, str], ...]]
] = {}


def _prefill_select_index(
    arch: str,
) -> dict[tuple[str, frozenset[str]], tuple[tuple[str, str], ...]]:
    """The ``prefill`` route's programs on ``arch`` keyed by build state dtype and the flags their rule spells on."""

    index = _PREFILL_SELECT_INDEX.get(arch)
    if index is None:
        built: dict[tuple[str, frozenset[str]], list[tuple[str, str]]] = {}
        for name in prefill_route_modules(arch, PREFILL_ROUTE):
            record = MODULES[name]
            if record["select_rule"].get("kind") != "prefill_flags":
                continue  # the Blackwell body's programs: ``selected_v6_module``
            spelled = _prefill_flags(record["select_rule"])
            key = (
                str(record["build"].get("state_dtype", "f32")),
                frozenset(flag for flag, value in spelled.items() if value),
            )
            built.setdefault(key, []).append((record["body"], name))
        index = {key: tuple(found) for key, found in built.items()}
        _PREFILL_SELECT_INDEX[arch] = index
    return index


def selected_prefill_module(
    arch: str,
    *,
    body: str | None = None,
    use_initial_state: bool,
    use_state_indices: bool,
    store_final_state: bool,
    unit_gates: bool = False,
    unit_beta: bool = False,
    state_dtype: str = "f32",
    **flags: bool,
) -> str:
    """The one single-pass program of the ``prefill`` route on ``arch`` whose flags are the call's: the initial
    state read (``use_initial_state``), the state pools addressed through slot indices (``use_state_indices``),
    the final state stored (``store_final_state``) and the gates / betas given as tensors (``unit_gates`` /
    ``unit_beta`` off) or absent (``g=None`` / ``beta=None``: the unit programs; both absent is no shipped
    program); never a segment pass.  ``flags`` names further flags of the records' build signatures: a rule not
    spelling one of them is read as off, and a program whose rule spells a flag on is selected only when it is
    asked for.  ``body`` restricts the search to the programs of one kernel body (``prefill_sm90_v6``, the V6 body,
    or ``prefill_sm90``, the merged body: ``prefill_body_class`` of the BODY ROUTE OF RECORD below picks the body of
    every sequence); None searches every body of the route.  ``state_dtype`` is the state dtype the program's build
    stores (``"f32"``, the default, for a build that spells none; the V6 pool programs with the write slot table,
    ``use_output_state_indices``, also store ``"bf16"`` and ``"f16"``).  Exactly one program must match."""

    wanted = {
        "use_initial_state": bool(use_initial_state),
        "use_state_indices": bool(use_state_indices),
        "store_final_state": bool(store_final_state),
        "unit_gates": bool(unit_gates),
        "unit_beta": bool(unit_beta),
        "segment_pass": False,
        **{flag: bool(value) for flag, value in flags.items()},
    }
    on = frozenset(flag for flag, value in wanted.items() if value)
    matches = [
        name
        for program_body, name in _prefill_select_index(arch).get((state_dtype, on), ())
        if body is None or program_body == body
    ]
    if len(matches) != 1:
        raise ValueError(
            f"{len(matches)} programs of the {PREFILL_ROUTE!r} route on {arch!r} of body {body!r} with a "
            f"{state_dtype} state spell the flags {wanted}: {matches}"
        )
    return matches[0]


# The gate-saturation split of the Hopper prefill body: the
# ``split_items`` programs run a long sequence as ``p`` independent items per
# head over the host's item table (formal 9, ``output_slot_indices``: four int32
# words per item, ``total_tiles`` = items).  The rules below are the rules of
# record the kernel is built and tested against: one text in every copy.
PREFILL_SPLIT_FLAG = "split_items"
# The long-sequence twins of the SM90 V6 programs: the further flag their select rule spells.  A V6 program divides a
# chunk index of a sequence by ``num_householder`` with a 32-bit product exact for the sequences of at most
# ``SM90_V6_MAX_SEQ_LEN`` tokens (4096 64-token blocks); its ``long_seq`` twin with the high word of a 32-bit product,
# exact for every int32 token count, and otherwise runs the same instructions.
PREFILL_LONG_FLAG = "long_seq"
SM90_V6_MAX_SEQ_LEN = 4096 * 64

# ---- SPLIT RULES OF RECORD (GDP prefill gate-saturation split, arch-keyed; one text in every copy) ----
SPLIT_CHUNK_ROWS = 64  # expanded rows per chunk; chunks come in pairs of 128 rows
SPLIT_MIN_CHUNKS = 24  # a sequence of fewer chunks is one item
SPLIT_MAX = 48  # at most 48 cuts per (sequence, head); the device's forward scan runs at most this many steps
SPLIT_WARMUP_MAX = 8  # a cut's warm-up runs at most 8 chunks from a zero seed
# The log2 gate decay at or below which a cut's warm-up saturates it, per arch: sm_90a -24 (2^-24); Blackwell (sm_100a /
# sm_103a) -48, a subset of the 2^-24 cuts (the V6 programs' BF16 state images need the deeper decay to keep
# the split on / off within 1e-6 rel-L2; -32 did not)
SPLIT_LOG2_THRESHOLD_ARCH = {"sm_90a": -24.0, "sm_100a": -48.0, "sm_103a": -48.0}
# A cut's warm-up is the fewest chunks before it whose log2 gate decay reaches the threshold, within the build's warm-up
# cap and the sequence start; a cut with none is not saturated. The cap is SPLIT_WARMUP_MAX, or an inference split
# build's: 256 chunks in a sequence longer than 256 chunks, else 128 chunks. In a sequence longer than 256 chunks an
# inference split build also takes the near-start rule: a cut at most 256 chunks into the sequence that is not
# saturated is taken all the same, its warm-up every chunk before it from the initial state (exact). A launch with the
# record-cuts flag (flags bit 3) takes neither: every sequence gets the cap 128 and the saturation rule alone. A later
# cut of a saturated item ends its window iff the near-start rule takes it or the decay total of its whole warm-up
# window reaches the threshold (gates lie in (0, 1], so the total reaches it iff a warm-up does). An inference build
# sums each token's log2 decay in integer units of 2^-16, rounded to nearest: a window's total, and so its cut's
# decision, is the same in every order. In an inference build the cut-0 item reads the initial state, and so, under the
# near-start rule, does every item whose window starts at chunk 0; the owner of the sequence's end stores the final
# state only once all of them have (a count of these readers).
# (H above, least span in chunks) per arch: sm_90a H > 24 -> 48, H > 12 -> 24, else 12; Blackwell (sm_100a / sm_103a)
# H > 12 -> 48, else 12 (its chunk step is shorter, so an item needs more chunks to pay its fill and drain)
SPLIT_SPAN_MIN_ARCH = {
    "sm_90a": ((24, 48), (12, 24), (0, 12)),
    "sm_100a": ((24, 48), (12, 48), (0, 12)),
    "sm_103a": ((24, 48), (12, 48), (0, 12)),
}
SPLIT_COST_CHUNK = 12  # the cost model, in tenths of a chunk period: per chunk of an item (span + 1 chunks) ...
SPLIT_COST_ITEM = 40  # ... and per item (seed, pipeline fill and drain, final store)
SPLIT_MODES = ("auto", "exact")
# V8-BAL: the balanced cut of a long Blackwell sequence. Its head-major chunk space (H heads of
# ``split_align``-padded chunk counts) is cut into SPLIT_BAL_SLOTS[arch] slots of equal aligned length (the arch's SM
# count, a constant: never the batch or the device); a slot crossing a head boundary is two items. A sequence takes it
# iff its slot is at least SPLIT_BAL_MIN_SLOT chunks and shorter than one head (so a slot touches at most two heads),
# a head holds at most SPLIT_MAX cuts (the device's forward scan reaches every cut), and its 2 S balanced rows are no
# more than the H p items of its uniform cut on S SMs (the balanced cut never raises the sequence's item count).
SPLIT_BAL_SLOTS = {"sm_100a": 148, "sm_103a": 152}
SPLIT_BAL_MIN_SLOT = 96


def split_sequence_bounds(
    raw_start: int, raw_end: int, total_tokens: int
) -> tuple[int, int]:
    """The device's reading of one ``cu_seqlens`` pair (``sequence_bounds`` of the segmented path, repeated so this
    block stands alone): the start clamped to ``[0, total_tokens]``, the end to ``[start, total_tokens]``."""
    start = min(max(int(raw_start), 0), total_tokens)
    end = min(max(int(raw_end), start), total_tokens)
    return start, end


def split_chunks(seqlen: int, n: int) -> int:
    """The chunks of a sequence as the device counts them: ``2 ceil(seqlen n / 128)`` (pairs of 64-row chunks)."""
    return 2 * (-(-(int(seqlen) * int(n)) // (2 * SPLIT_CHUNK_ROWS)))


def split_align(n: int) -> int:
    """The alignment of a cut in chunks: a multiple of 2 (chunk pairs) and of ``n`` (a token's ``n`` expanded rows
    stay in one item), ``lcm(2, n)`` for ``n`` in 1..4."""
    return n if n % 2 == 0 else 2 * n


def split_span_min(H: int, arch: str = "sm_90a") -> int:
    """The least span of an item under ``H`` heads on ``arch`` (SPLIT_SPAN_MIN_ARCH): a wide batch keeps its items
    long."""
    if arch not in SPLIT_SPAN_MIN_ARCH:
        raise ValueError(f"arch is one of {tuple(SPLIT_SPAN_MIN_ARCH)}, got {arch!r}")
    floors = SPLIT_SPAN_MIN_ARCH[arch]
    for h_above, span_min in floors:
        if H > h_above:  # noqa: SIM300
            return span_min
    return floors[-1][1]


def split_log2_threshold(arch: str = "sm_90a") -> float:
    """The saturation threshold of ``arch`` (SPLIT_LOG2_THRESHOLD_ARCH): the device's warm-up scan and the host model
    decide every cut against it."""
    if arch not in SPLIT_LOG2_THRESHOLD_ARCH:
        raise ValueError(
            f"arch is one of {tuple(SPLIT_LOG2_THRESHOLD_ARCH)}, got {arch!r}"
        )
    return SPLIT_LOG2_THRESHOLD_ARCH[arch]


def split_span(chunks: int, p: int, n: int) -> int:
    """The span of ``p`` items over ``chunks`` chunks: ``ceil(chunks / p)`` rounded up to the alignment."""
    align = split_align(n)
    return align * (-(-(-(-chunks // p)) // align))  # noqa: B002


def split_count(
    chunks: int,
    H: int,
    n: int,
    sm_count: int,
    split_mode: str = "auto",
    arch: str = "sm_90a",
) -> tuple[int, int]:
    """``(p, span)`` of a sequence of ``chunks`` chunks under ``H`` heads with ``n`` householder steps on ``sm_count``
    SMs of ``arch``: the item count and the cut spacing in chunks (cuts at ``j span``, ``j = 1 .. p - 1``; the last
    item is shorter when ``p span > chunks``). ``(1, 0)`` for an empty sequence; ``(1, chunks)`` for ``"exact"`` or
    below SPLIT_MIN_CHUNKS; else, over ``p = 1 .. SPLIT_MAX`` while the span is at least ``split_span_min(H, arch)``,
    the ``p`` of the least cost ``ceil(H p_eff / sm_count) ((span + 1) SPLIT_COST_CHUNK + SPLIT_COST_ITEM)`` (the
    waves of one sequence's ``H p_eff`` items of ``span + 1`` chunks each, with a per-item cost; ``p_eff = ceil(chunks
    / span)``), ties to the smaller ``p``. The rule reads the sequence's own chunk count and the shape constants
    only, never the batch: a sequence splits the same alone and in any batch."""
    if split_mode not in SPLIT_MODES:
        raise ValueError(f"split_mode is one of {SPLIT_MODES}, got {split_mode!r}")
    if chunks <= 0:
        return 1, 0
    if split_mode == "exact" or chunks < SPLIT_MIN_CHUNKS:
        return 1, chunks
    span_min = split_span_min(H, arch)
    best = None
    for p in range(1, SPLIT_MAX + 1):
        span = chunks if p == 1 else split_span(chunks, p, n)
        if p > 1 and span < span_min:
            break  # spans only shrink with p
        p_eff = -(-chunks // span)
        waves = -(-(H * p_eff) // sm_count)
        cost = waves * ((span + 1) * SPLIT_COST_CHUNK + SPLIT_COST_ITEM)
        if best is None or cost < best[0]:
            best = (cost, p_eff, span)
    return best[1], best[2]


def split_table(
    cu_seqlens,
    n: int,
    H: int,
    sm_count: int,
    split_mode: str = "auto",
    total_tokens: int | None = None,
    arch: str = "sm_90a",
) -> list[tuple[int, int, int, int]]:
    """The work items of a batch, the rows of the device's item table (formal 9 of the ``_split`` programs, four int32
    words each; ``total_tiles`` is the row count): per sequence in order, j-major (``j = 0`` of every head, then
    ``j = 1``, ...), ``(seq, head, cut = j span, span)`` for ``(p, span) = split_count(...)`` of the sequence; an empty
    sequence has one item per head (``cut 0, span 0``: the copy of its initial state). ``cu_seqlens`` is any sequence
    of ``N + 1`` integers; ``total_tokens`` defaults to its last entry."""
    raw = [int(x) for x in cu_seqlens]
    total = raw[-1] if total_tokens is None else int(total_tokens)
    items = []
    for seq in range(len(raw) - 1):
        start, end = split_sequence_bounds(raw[seq], raw[seq + 1], total)
        chunks = split_chunks(end - start, n)
        slot = split_bal_slot(chunks, H, n, split_mode, arch)
        if slot:
            items.extend(split_bal_rows(seq, chunks, H, n, slot, arch))
            continue
        p, span = split_count(chunks, H, n, sm_count, split_mode, arch)
        items.extend((seq, head, j * span, span) for j in range(p) for head in range(H))
    return items


def split_bal_slot(
    chunks: int, H: int, n: int, split_mode: str = "auto", arch: str = "sm_90a"
) -> int:
    """The V8-BAL slot of a sequence of ``chunks`` chunks under ``H`` heads on ``arch``: ``Q ceil(ceil(H C' / S) / Q)``
    with ``Q = split_align(n)``, ``C' = Q ceil(chunks / Q)`` (the head's aligned length) and ``S =
    SPLIT_BAL_SLOTS[arch]``; 0 (the uniform cut of ``split_count``) for ``"exact"``, an arch without slots, fewer than
    SPLIT_MIN_CHUNKS chunks, a slot below SPLIT_BAL_MIN_SLOT or not shorter than ``C'``, more than SPLIT_MAX cuts in
    a head (``C' > (SPLIT_MAX - 1) slot``), or more balanced rows ``2 S`` than the ``H p`` items of the uniform cut
    ``split_count(chunks, H, n, S)``."""
    if split_mode not in SPLIT_MODES:
        raise ValueError(f"split_mode is one of {SPLIT_MODES}, got {split_mode!r}")
    if (
        split_mode == "exact"
        or arch not in SPLIT_BAL_SLOTS
        or chunks < SPLIT_MIN_CHUNKS
    ):
        return 0
    align = split_align(n)
    padded = align * (-(-chunks // align))
    slot = align * (-(-(-(-(H * padded) // SPLIT_BAL_SLOTS[arch])) // align))  # noqa: B002
    if not SPLIT_BAL_MIN_SLOT <= slot < padded <= (SPLIT_MAX - 1) * slot:
        return 0
    p, _span = split_count(chunks, H, n, SPLIT_BAL_SLOTS[arch], split_mode, arch)
    return slot if 2 * SPLIT_BAL_SLOTS[arch] <= H * p else 0


def split_bal_rows(
    seq: int, chunks: int, H: int, n: int, slot: int, arch: str
) -> list[tuple[int, int, int, int]]:
    """The item rows of a V8-BAL sequence: ``2 S`` rows, ``S = SPLIT_BAL_SLOTS[arch]``. Slot ``k`` covers the
    head-major chunks ``[k slot, (k + 1) slot)`` of ``H`` heads of ``C'`` chunks; its pieces are ``(seq, head, cut,
    -slot)`` rows (a negative span marks the balanced grid: the device steps a forward scan to the next slot boundary
    of the head-major space, ``slot`` apart), its piece that starts a head (cut 0) in row ``k`` and its other piece in
    row ``S + k``, so every CTA runs its seed items before the owners that wait on them; an absent piece is a pad row
    ``(seq, head, chunks, -slot)`` (no chunk, no store)."""
    align = split_align(n)
    padded = align * (-(-chunks // align))
    slots = SPLIT_BAL_SLOTS[arch]
    first, second = [], []
    for k in range(slots):
        lo, hi = k * slot, min((k + 1) * slot, H * padded)
        pieces = []
        while lo < hi:
            head, cut = lo // padded, lo % padded
            end = min(hi, (head + 1) * padded)
            if cut < chunks:
                pieces.append((seq, head, cut, -slot))
            lo = end
        pad = (seq, min(k * slot // padded, H - 1), chunks, -slot)
        if len(pieces) == 2 and pieces[1][2] == 0:
            pieces.reverse()
        first.append(pieces[0] if pieces else pad)
        second.append(pieces[1] if len(pieces) > 1 else pad)
    return first + second


# ---- END SPLIT RULES OF RECORD ----

# ---- BODY ROUTE OF RECORD (GDP prefill sm_90a body choice per sequence; one text in every copy) ----
ROUTE_BODY_P3 = "prefill_sm90"  # the merged body: every contract flag, the split items, the unit programs
ROUTE_BODY_V6 = "prefill_sm90_v6"  # the V6 fork-order body: h0 seed, slot pool, one item per (seq, head)
ROUTE_BODIES = (ROUTE_BODY_P3, ROUTE_BODY_V6)
ROUTE_STEP_COST_TENTHS = 36  # a merged-body chunk-step costs 3.6 V6 steps: 7.926 us per merged-body step over 2.203 us per V6 step, both with an initial state, paired H100 measurements over 18 rows (2026-10-27); the fit from the zero-seed V6 step was 31
# every split item is costed with its warm-up from a zero seed
ROUTE_WARMUP_CHUNKS = SPLIT_WARMUP_MAX
ROUTE_MIN_CHUNKS_P3 = 384  # below it the split's warm-up does not pay: every 18-row case under 384 chunks is a V6 win


def route_chunk_steps(cu_seqlens, n: int, total_tokens: int | None = None) -> list[int]:
    """The chunk count of every sequence of the batch: ``split_chunks`` of its clamped length (``split_sequence_bounds``
    of ``cu_seqlens``, any sequence of ``N + 1`` integers; ``total_tokens`` defaults to its last entry)."""
    raw = [int(x) for x in cu_seqlens]
    total = raw[-1] if total_tokens is None else int(total_tokens)
    chunks = []
    for seq in range(len(raw) - 1):
        start, end = split_sequence_bounds(raw[seq], raw[seq + 1], total)
        chunks.append(split_chunks(end - start, n))
    return chunks


def prefill_body_costs(
    seq_chunks: int,
    H: int,
    n: int,
    sm_count: int,
) -> tuple[int, int]:
    """The cost of one sequence of ``seq_chunks`` chunks under each body as if it were the whole call, ``(cost_v6,
    cost_p3)`` in tenths of a V6 chunk-step: its chunk-steps over the CTAs its grid occupies (``min(sm_count, items)``),
    a V6 step costing 10 and a merged-body step ``ROUTE_STEP_COST_TENTHS``. The V6 body runs one item per head over the
    sequence's chunks; the merged body runs the ``split_count`` items per head, each over ``ceil(chunks / p)`` chunks
    and the warm-up of ``ROUTE_WARMUP_CHUNKS``. An empty sequence is ``(0, 0)``."""
    if seq_chunks <= 0 or H <= 0:
        return 0, 0
    p, _ = split_count(seq_chunks, H, n, sm_count)
    cost_v6 = 10 * -(-(H * seq_chunks) // min(sm_count, H))
    items = H * p
    item_steps = -(-seq_chunks // p) + ROUTE_WARMUP_CHUNKS
    waves_p3 = -(-(items * item_steps) // min(sm_count, items))
    cost_p3 = ROUTE_STEP_COST_TENTHS * waves_p3
    return cost_v6, cost_p3


def prefill_body_class(
    seq_chunks: int,
    H: int,
    n: int,
    sm_count: int,
    *,
    store_final_state: bool = True,
    unit_gates: bool = False,
    unit_beta: bool = False,
) -> str:
    """The body of one sequence: a function of its own chunk count, ``H``, ``n``, the SM count and the call's flags,
    never of the batch (a sequence runs the same body alone and in any batch). ``ROUTE_BODY_P3`` for a unit-gate /
    unit-beta call (no V6 unit program); ``ROUTE_BODY_V6`` for a call without a final state (no merged split program
    there, and the V6 step is the cheaper), for a sequence under ``ROUTE_MIN_CHUNKS_P3`` chunks (an empty one included:
    both bodies copy its initial state bitwise) and whenever its merged cost is not below its V6 cost; ``ROUTE_BODY_P3``
    otherwise -- ``split_count`` then cuts such a sequence (``p >= 2``), so the merged class always runs a split
    program."""
    if unit_gates or unit_beta:
        return ROUTE_BODY_P3
    if not store_final_state or seq_chunks < ROUTE_MIN_CHUNKS_P3:
        return ROUTE_BODY_V6
    cost_v6, cost_p3 = prefill_body_costs(seq_chunks, H, n, sm_count)
    return ROUTE_BODY_P3 if cost_p3 < cost_v6 else ROUTE_BODY_V6


def prefill_body_classes(
    cu_seqlens,
    n: int,
    H: int,
    sm_count: int,
    *,
    store_final_state: bool = True,
    unit_gates: bool = False,
    unit_beta: bool = False,
    total_tokens: int | None = None,
) -> list[str]:
    """The body of every sequence of a batch: ``prefill_body_class`` over ``route_chunk_steps``."""
    return [
        prefill_body_class(
            chunks,
            H,
            n,
            sm_count,
            store_final_state=store_final_state,
            unit_gates=unit_gates,
            unit_beta=unit_beta,
        )
        for chunks in route_chunk_steps(cu_seqlens, n, total_tokens)
    ]


def prefill_launch_plan(classes) -> list[tuple[str, list[int]]]:
    """The launches of a batch from its sequences' bodies: one per body present, in ``ROUTE_BODIES`` order, each with
    the ascending indices of the sequences of that class. One body -> one launch of the whole batch (every performance
    row); two -> two launches, each over its own sequences' tokens, state slots and O rows alone (no row is touched by
    both), run on the indexed program of its body with the dense state tensors as pools and ``slot = sequence``."""
    plan = []
    for body in ROUTE_BODIES:
        seqs = [seq for seq, cls in enumerate(classes) if cls == body]
        if seqs:
            plan.append((body, seqs))
    return plan


# ---- END BODY ROUTE OF RECORD ----

# ---- BATCH BODY ROUTE (GDP prefill sm_90a: one body, one launch per call) ----
# The backend runs a whole sm_90a call on ONE body in ONE launch; the per-sequence classes of the route of record only
# decide whether the merged split body is a candidate (some sequence is merged-class).  The body is then the one of the
# lesser modeled kernel time of the whole batch.  Both bodies run persistent CTAs that take their work strided (CTA
# ``b`` of a grid of ``G`` runs work ``b, b + G, ...``) and a CTA's time is the sum of its chunk-steps, so the model
# is the most loaded CTA: the V6 body over the ``N x H`` sequence-major tiles of each sequence's chunks, the merged
# body over the ``split_table`` items (each item's chunks, plus ``ROUTE_WARMUP_CHUNKS`` for a cut past 0) on
# ``min(sm_count, tiles)`` CTAs.  The step and base times are a fit of the H100 (132 SMs) kernel times
# (2026-11-24: 88 workloads x two gate sets, each body forced on the whole batch; error within 3 %).
ROUTE_BATCH_V6_STEP_NS = 2040  # one V6 chunk-step
ROUTE_BATCH_V6_BASE_NS = 15000  # the V6 launch, seed and final store
ROUTE_BATCH_P3_STEP_NS = 7570  # one merged-body chunk-step
ROUTE_BATCH_P3_BASE_NS = 27000  # the merged launch, seed and final store


def _most_loaded(loads: list[int], grid: int) -> int:
    """The largest sum of ``loads[b::grid]`` over the ``grid`` CTAs (0 for no work)."""
    if not loads:
        return 0
    return max(sum(loads[b::grid]) for b in range(grid))


def prefill_batch_costs(
    cu_seqlens,
    n: int,
    H: int,
    sm_count: int,
    total_tokens: int | None = None,
) -> tuple[int, int]:
    """The modeled kernel time of the whole batch under each body, ``(t_v6, t_p3)`` in nanoseconds: the base plus the
    chunk-steps of the most loaded CTA at the body's step time (see the BATCH BODY ROUTE comment).  The merged body
    runs the items of ``split_table`` (a sequence the rule leaves whole is one item per head)."""
    chunks = route_chunk_steps(cu_seqlens, n, total_tokens)
    tiles = [c for c in chunks for _ in range(H)]
    if not tiles:
        return 0, 0
    t_v6 = ROUTE_BATCH_V6_BASE_NS + ROUTE_BATCH_V6_STEP_NS * _most_loaded(
        tiles, min(sm_count, len(tiles))
    )
    items = [
        min(span, chunks[seq] - cut) + (ROUTE_WARMUP_CHUNKS if cut > 0 else 0)
        for seq, _head, cut, span in split_table(
            cu_seqlens, n, H, sm_count, total_tokens=total_tokens
        )
    ]
    t_p3 = ROUTE_BATCH_P3_BASE_NS + ROUTE_BATCH_P3_STEP_NS * _most_loaded(
        items, min(sm_count, len(items))
    )
    return t_v6, t_p3


def prefill_batch_body(
    cu_seqlens,
    n: int,
    H: int,
    sm_count: int,
    *,
    store_final_state: bool = True,
    unit_gates: bool = False,
    unit_beta: bool = False,
    total_tokens: int | None = None,
) -> str:
    """The one body of a whole sm_90a call: ``ROUTE_BODY_P3`` for a unit-gate / unit-beta call (its exact unit
    program), ``ROUTE_BODY_V6`` for a call without a final state and for a batch with no merged-class sequence (the
    route of record), else the body of the lesser ``prefill_batch_costs`` (ties to V6).  A merged choice runs the
    split program over ``split_table`` of the whole batch: every sequence, a short or empty one included, is in the
    same launch (a sequence the rule leaves whole is one item per head, bitwise the merged single pass)."""
    if unit_gates or unit_beta:
        return ROUTE_BODY_P3
    if not store_final_state:
        return ROUTE_BODY_V6
    classes = prefill_body_classes(
        cu_seqlens, n, H, sm_count, store_final_state=True, total_tokens=total_tokens
    )
    if ROUTE_BODY_P3 not in classes:
        return ROUTE_BODY_V6
    t_v6, t_p3 = prefill_batch_costs(cu_seqlens, n, H, sm_count, total_tokens)
    return ROUTE_BODY_P3 if t_p3 < t_v6 else ROUTE_BODY_V6


# ---- END BATCH BODY ROUTE ----


# ---- SM90 V6 WARM-UP SPLIT PLAN (GDP prefill sm_90a: the split twins of the V6 programs) ----
# The V6 body's ``split_items`` programs (the plain, initial-state and pool-indexed flag sets, with per-CTA row lists
# and the stale-plan guard) run one launch of persistent CTAs, one per SM, over a host table of rows ``(sequence,
# head, cut, span)`` in chunk units (a chunk is 64 expanded rows: ``ceil(len n / 64)`` chunks per sequence):
# * A sequence of ``chunks`` chunks is balanced when its slot ``slot = n ceil(ceil(H padded / G) / n)`` (``padded =
#   n ceil(chunks / n)``: its head-major chunk space cut into ``G`` = SM count slots, each a whole number of
#   blocks) is at least V6_SM90_MIN_SLOT chunks and shorter than a head, and a head holds at most V6_SM90_SPLIT_MAX
#   cuts.  Its rows are ``(seq, head, cut, -slot)``: slot ``k`` covers chunks ``[k slot, (k + 1) slot)`` of that
#   space, one row per head it touches; a cut fewer than V6_SM90_CUT_MIN chunks after its head start moves to the
#   head start.  The cuts read the sequence's own length and the shape, never the rest of the batch.  At most
#   V6_SM90_PLAN_ROWS // 2 sequences are balanced, the longest.
# * Every other sequence is one whole-head row per head, ``(seq, head, 0, chunks)``.
# * Placement: CTA ``k`` takes slot ``k`` of every balanced sequence, its cut-0 rows first; then each whole-head row,
#   longest first, goes to the least-loaded CTA (several one-token rows fill the slack of the balanced slots).
# * Choice: the facade runs the split program when a sequence is balanced and the plan's most loaded CTA (its rows'
#   chunks, V6_SM90_ROW_COST per row and V6_SM90_WARMUP_COST per row after a cut) is lighter than the most loaded
#   CTA of the V6 program over the ``N x H`` tiles (each tile's chunks and V6_SM90_ROW_COST, strided over
#   ``min(SM count, N x H)`` CTAs): both run the same chunk step, so a batch whose tiles already fill the SMs (many
#   sequences of one or two slots each) keeps the V6 program.
# The device scans back from every cut past 0 until the log2 gate decay of the chunks before it reaches the build's
# threshold (within a warm-up cap), runs that warm-up from a zero state and writes O from the cut on; a cut that does
# not saturate is not taken (the previous row runs through it), so the result does not depend on the cuts beyond
# rounding.  The row of a head's cut 0 seeds the state and raises a seed-done flag; the row that reaches the head's
# end stores the final state after that flag (every CTA is resident at once: one CTA per SM, at most SM count CTAs).
# The table is ``[4 R row words][grid + 1 offsets][N][N + 1 cu_seqlens]``; the guarded program compares the last two
# with the device offsets and, when they differ, runs no row and writes NaN to ``o[0, 0, :2]`` and, when it stores
# one, to the final state ``[0, 0, 0, 0]``.  The split workspace (``ainv_workspace``) holds the ``N x H`` seed-done
# flags, zero at launch; the kernel leaves them zero.
# Expanded rows per chunk of the V6 body.
V6_SM90_CHUNK_ROWS = 64
# A sequence of fewer chunks is one row per head.
V6_SM90_MIN_CHUNKS = 24
# Chunks: a shorter balanced slot pays more per-row fill than it gains.
V6_SM90_MIN_SLOT = 24
# A cut fewer chunks than this after its head start moves to the head start.
V6_SM90_CUT_MIN = 24
# At most this many cuts per head (the device's forward scan reaches every cut).
V6_SM90_SPLIT_MAX = 48
# Rows of a CTA's list the device decodes into its shared plan table.
V6_SM90_PLAN_ROWS = 64
# A row's modeled cost past its chunks, in chunk steps (decode, seed, fill, final store).
V6_SM90_ROW_COST = 3
# The modeled warm-up of a row after a cut (the device decides it).
V6_SM90_WARMUP_COST = 6


class V6Sm90Plan(NamedTuple):
    """One launch of a V6 split program on sm_90a: the rows in table order, the grid (the SM count when a sequence is
    balanced) and the ``grid + 1`` offsets of the CTAs' row lists (CTA ``b`` runs rows ``offsets[b] ..
    offsets[b + 1] - 1``).  ``split`` is whether the facade runs the split program for the batch: some sequence is
    balanced and the plan's most loaded CTA, ``load``, is lighter than the V6 program's, ``serial_load`` (both in
    chunk steps)."""

    rows: tuple[tuple[int, int, int, int], ...]
    offsets: tuple[int, ...]
    grid: int
    split: bool
    load: int
    serial_load: int


def v6_sm90_chunks(
    cu_seqlens: Sequence[int], n: int, total_tokens: int | None = None
) -> list[int]:
    """The V6 chunk count of each sequence as the device reads ``cu_seqlens``: ``ceil(len n / 64)``."""
    raw = [int(x) for x in cu_seqlens]
    total = raw[-1] if total_tokens is None else int(total_tokens)
    out = []
    for q in range(len(raw) - 1):
        start, end = split_sequence_bounds(raw[q], raw[q + 1], total)
        out.append(-(-(end - start) * int(n) // V6_SM90_CHUNK_ROWS))
    return out


def _v6_sm90_padded(chunks: int, n: int) -> int:
    return n * -(-chunks // n)


def v6_sm90_slot(chunks: int, H: int, n: int, slots: int) -> int:
    """The balanced slot of a sequence of ``chunks`` chunks on ``slots`` slots, 0 when it is not balanced."""
    if chunks < V6_SM90_MIN_CHUNKS:
        return 0
    padded = _v6_sm90_padded(chunks, n)
    per_slot = -(-(H * padded) // slots)
    slot = n * -(-per_slot // n)
    if not V6_SM90_MIN_SLOT <= slot < padded or padded > (V6_SM90_SPLIT_MAX - 1) * slot:
        return 0
    return slot


def _v6_sm90_slot_rows(
    seq: int, chunks: int, H: int, n: int, slot: int
) -> list[list[tuple[int, int, int, int]]]:
    """The rows of a balanced sequence per slot, each slot's cut-0 rows first."""
    padded = _v6_sm90_padded(chunks, n)
    total = H * padded
    pieces: list[list[list[int]]] = []
    for k in range(-(-total // slot)):
        lo, hi = k * slot, min((k + 1) * slot, total)
        here = []
        while lo < hi:
            head, cut = lo // padded, lo % padded
            if cut < chunks:
                here.append([seq, head, cut, -slot])
            lo = (head + 1) * padded if hi > (head + 1) * padded else hi
        pieces.append(here)
    for head in range(H):
        rows = [r for slot_rows in pieces for r in slot_rows if r[1] == head]
        first = min((r[2] for r in rows if r[2] > 0), default=None)
        if first is not None and first < V6_SM90_CUT_MIN:
            for slot_rows in pieces:
                slot_rows[:] = [
                    r for r in slot_rows if not (r[1] == head and r[2] == 0)
                ]
            for r in rows:
                if r[2] == first:
                    r[2] = 0
    return [
        [
            (r[0], r[1], r[2], r[3])
            for r in sorted(slot_rows, key=lambda r: 0 if r[2] == 0 else 1)
        ]
        for slot_rows in pieces
    ]


def _v6_sm90_row_cost(row: Sequence[int], chunks: int, n: int) -> int:
    """The modeled cost of a row in chunk steps: its chunks (to the next planned cut for a balanced row), plus
    V6_SM90_ROW_COST and, after a cut, V6_SM90_WARMUP_COST."""
    _seq, head, cut, span = row
    if span < 0:
        slot, padded = -span, _v6_sm90_padded(chunks, n)
        at = head * padded + cut
        end = min((at // slot + 1) * slot - head * padded, chunks)
        if cut == 0 and end < V6_SM90_CUT_MIN:
            end = min(end + slot, chunks)
    else:
        end = chunks
    return (
        max(end - cut, 0) + V6_SM90_ROW_COST + (V6_SM90_WARMUP_COST if cut > 0 else 0)
    )


def v6_sm90_serial_load(chunks: Sequence[int], H: int, sm_count: int) -> int:
    """The most loaded CTA of the V6 program over the ``N x H`` sequence-major tiles of sequences of ``chunks``
    chunks, strided over ``min(sm_count, N x H)`` persistent CTAs, in chunk steps (a tile costs its chunks and
    V6_SM90_ROW_COST)."""
    tiles = [c + V6_SM90_ROW_COST for c in chunks for _ in range(int(H))]
    if not tiles:
        return 0
    grid = min(int(sm_count), len(tiles))
    return max(sum(tiles[b::grid]) for b in range(grid))


def prefill_v6_sm90_plan(
    cu_seqlens: Sequence[int],
    *,
    num_heads: int,
    num_householder: int,
    sm_count: int,
    total_tokens: int | None = None,
) -> V6Sm90Plan:
    """The plan of a V6 split program for the host offsets ``cu_seqlens`` (``N + 1`` integers; ``total_tokens``
    defaults to the last) on a device of ``sm_count`` SMs (see the rule above)."""
    H, n, sm_count = int(num_heads), int(num_householder), int(sm_count)
    if sm_count <= 0:
        raise ValueError(f"sm_count must be positive, got {sm_count}")
    chunks = v6_sm90_chunks(cu_seqlens, n, total_tokens)
    slot_of = {q: v6_sm90_slot(c, H, n, sm_count) for q, c in enumerate(chunks)}
    balanced = sorted(
        sorted((q for q, s in slot_of.items() if s), key=lambda q: (-chunks[q], q))[
            : V6_SM90_PLAN_ROWS // 2
        ]
    )
    chosen = set(balanced)
    whole = [
        (q, h, 0, chunks[q])
        for q in range(len(chunks))
        if q not in chosen
        for h in range(H)
    ]
    slot_rows = {
        q: _v6_sm90_slot_rows(q, chunks[q], H, n, slot_of[q]) for q in balanced
    }
    total_rows = sum(len(r) for q in balanced for r in slot_rows[q]) + len(whole)
    grid = sm_count if balanced else max(1, min(sm_count, total_rows))
    lists: list[list[tuple[int, int, int, int]]] = [[] for _ in range(grid)]
    load = [0] * grid
    for q in balanced:
        for k, rows in enumerate(slot_rows[q]):
            for row in rows:
                lists[k].append(row)
                load[k] += _v6_sm90_row_cost(row, chunks[q], n)
    for b in range(grid):
        lists[b].sort(key=lambda r: 0 if r[2] == 0 else 1)  # stable: cut-0 rows first
        if len(lists[b]) > V6_SM90_PLAN_ROWS:
            raise ValueError(
                f"CTA {b} of the sm_90a split plan has {len(lists[b])} balanced rows, more than its plan table's "
                f"{V6_SM90_PLAN_ROWS}"
            )
    # each whole-head row, longest first, to the least-loaded CTA (ties to the lower index)
    heap = [(load[b], b) for b in range(grid)]
    heapq.heapify(heap)
    for row in sorted(whole, key=lambda r: -_v6_sm90_row_cost(r, chunks[r[0]], n)):
        cost = _v6_sm90_row_cost(row, chunks[row[0]], n)
        least, b = heapq.heappop(heap)
        lists[b].append(row)
        load[b] = least + cost
        heapq.heappush(heap, (load[b], b))
    offsets = (0, *itertools.accumulate(len(x) for x in lists))
    most = max(load, default=0)
    serial = v6_sm90_serial_load(chunks, H, sm_count)
    return V6Sm90Plan(
        rows=tuple(r for x in lists for r in x),
        offsets=offsets,
        grid=grid,
        split=bool(balanced) and most < serial,
        load=most,
        serial_load=serial,
    )


def v6_sm90_item_words(plan: V6Sm90Plan, cu_seqlens: Sequence[int]) -> tuple[int, ...]:
    """The int32 words of a V6 split program's item table (formal 9, ``output_slot_indices``): the rows (4 words
    each), the ``grid + 1`` row offsets, then the planned sequence count ``N`` and the ``N + 1`` host offsets
    ``cu_seqlens`` the plan was made from (the stale-plan guard)."""
    cu = [int(c) for c in cu_seqlens]
    words = [int(w) for row in plan.rows for w in row]
    words.extend(int(o) for o in plan.offsets)
    words.extend((len(cu) - 1, *cu))
    return tuple(words)


# ---- END SM90 V6 WARM-UP SPLIT PLAN ----


# ---- BLACKWELL V6 LAUNCH PLAN (sm_100a / sm_103a prefill) ----
# The Blackwell prefill body (``prefill_bw_v6``) runs persistent CTAs over a host item table of rows ``(sequence,
# head, cut, span)``.  A call launches the plan the PLAN CHOOSER below picks for its batch: the plan of record
# (``prefill_v6_record_plan``) or a candidate of the same two builds modeled faster.  The plan of record launches the
# ``split_items`` build over the chunk-unit rows of ``split_table`` (when ``launch_split`` holds: some sequence is
# cut, or the batch holds an empty sequence, whose state copy only the split build runs), else the block build over
# one block-unit row ``(seq, head, 0, ceil(len / 64))`` per non-empty sequence and head, longest first, CTA ``b`` of a
# grid of ``G`` running rows ``b, b + G, ...``.  The split build runs per-CTA row lists (``inference_csr``: CTA ``b``
# runs rows ``offsets[b] .. offsets[b + 1] - 1``, its cut-0 rows first): the long sequences' rows stay where the
# table spreads them and each short row goes to the least-loaded CTA.  The split rules of record read each sequence
# alone, so in the plan of record short sequences added to a long one never change its cuts; a chosen candidate may
# cut a sequence differently in another batch.  The grid is ``min(SM count, rows of the table)`` and never exceeds
# the SM count: one CTA fills an SM, so
# every CTA of a launch is resident at once, which the split build's seed-done wait needs (an owner waits only on a
# cut-0 row, which every CTA runs first and which waits on nothing).  Both builds read the planned sequence count and
# offsets after the rows (``v6_item_words``) and, when they differ from the device offsets, run no item and write NaN
# to ``o[0, 0, :2]`` (one 32-bit word) and final state ``[0, 0, 0, 0]``: a CUDA graph is valid only for the batch it
# captured.  The builds are inference builds: their results agree with the exact recurrence within FlashInfer's
# tolerance and may differ in the last bits with the composition of the batch.
V6_ARCHES = ("sm_100a", "sm_103a")
V6_BODY = "prefill_bw_v6"
V6_SELECT_KIND = "v6_launch"
V6_TENSORMAP_BYTES = 128  # one CUtensorMap slot per CTA (``tmap_ws``)
V6_SPLIT_WS_PLACEHOLDER = (
    16  # ``split_ws`` bytes of a build without the split, which never reads it
)
V6_FLAG_INITIAL_STATE = 1
V6_FLAG_FINAL_STATE = 2
# the split launch takes the cuts of record in every sequence (no near-start rule; see CUT RULES OF A LAUNCH)
V6_FLAG_RECORD_CUTS = 8
# a launch's split word -> (split, flags of its prefill launch, slow-gate launch): bit 0 the split program, bit 1 the
# cuts of record, bit 2 the slow-gate launch of the native chooser (V6_NATIVE_E2_TAKEN, SLOW-GATE LAYOUT)
_V6_SPLIT_WORD = tuple(
    (bool(w & 1), V6_FLAG_RECORD_CUTS if w & 2 else 0, bool(w & 4)) for w in range(8)
)
# The state forms of the Blackwell body's programs: the state dtype as the records' builds spell it (``state_dtype``;
# an FP32 record spells none) and whether the program addresses slot pools (``use_state_indices``).
PREFILL_STATE_DTYPES: dict[torch.dtype, str] = {
    torch.float32: "f32",
    torch.bfloat16: "bf16",
    torch.float16: "f16",
}


# ---- INFERENCE PLACEMENT (inference split builds: host rule, no kernel change) ----
# The V6 split build runs table row it on CTA it % grid, in table order. inference_placement re-lays a split_table
# onto the grid: each CTA b gets the long sequences' rows b, b + grid, ... of the table (the V8-BAL slot pairing and
# the uniform cut's j-major rounds stay as split_table spreads them), then each item of an unsplit sequence (one row per
# head: a short or 1-token sequence, an empty sequence's copy) goes to the CTA of least modeled load, longest first, at
# the end of the CTA's list, among the CTAs whose list is shorter than the rounds the table needs (the longest list
# of long rows plus ceil(unsplit rows / grid): every pad row costs each CTA a decode). A CTA runs its cut-0 rows of
# split sequences first (the seed-done flags: an owner waits only on a cut-0 row, which waits on nothing). The lists are laid out round-major, row r grid + b = the r-th row of
# CTA b, with pad rows (seq, 0, chunks, INFERENCE_PAD_SPAN) of a non-empty sequence where a list is shorter: the
# device echoes (chunks, 0) for a pad, runs no chunk and stores nothing. Every row of the table is kept, so the
# results are bit for bit those of the split_table launch.
INFERENCE_PAD_SPAN = -1
INFERENCE_ITEM_COST = 3  # a row's modeled cost past its chunks, in chunk steps (decode, seed, state store)
INFERENCE_WARMUP_COST = 2  # the modeled warm-up of a cut > 0 (the device decides it)


def inference_row_cost(row, chunks: int, n: int) -> int:
    """The modeled cost of split_table row ``row`` of a sequence of ``chunks`` chunks, in chunk steps."""
    _seq, head, cut, span = row
    if span < 0:
        if cut >= chunks:
            return 0
        align = split_align(n)
        padded = align * (-(-chunks // align))
        at = head * padded + cut
        end = min((at // -span + 1) * -span - head * padded, chunks)
    else:
        end = min(cut + span, chunks)
    return (
        max(end - cut, 0)
        + INFERENCE_ITEM_COST
        + (INFERENCE_WARMUP_COST if cut > 0 else 0)
    )


def inference_placement(
    rows, cu_seqlens, n: int, grid: int, total_tokens: int | None = None
):
    """The placed table of the split_table ``rows`` of ``cu_seqlens`` on ``grid`` CTAs (the rule above)."""
    raw = [int(x) for x in cu_seqlens]
    total = raw[-1] if total_tokens is None else int(total_tokens)
    chunks = [
        split_chunks(e - s, n)
        for s, e in (
            split_sequence_bounds(raw[q], raw[q + 1], total)
            for q in range(len(raw) - 1)
        )
    ]
    per: dict[tuple[int, int], int] = {}
    for seq, head, _cut, _span in rows:
        per[(seq, head)] = per.get((seq, head), 0) + 1
    split_seqs = {seq for (seq, _head), count in per.items() if count > 1}
    long_rows = [r for r in rows if r[0] in split_seqs]
    short_rows = [r for r in rows if r[0] not in split_seqs]
    lists: list[list[tuple[int, int, int, int]]] = [[] for _ in range(grid)]
    load = [0] * grid
    for at, row in enumerate(long_rows):
        lists[at % grid].append(row)
        load[at % grid] += inference_row_cost(row, chunks[row[0]], n)
    for b in range(grid):
        lists[b].sort(
            key=lambda r: 0 if r[2] == 0 else 1
        )  # stable: cut-0 rows first, the rounds kept otherwise
    cap = max((len(x) for x in lists), default=0) + -(-len(short_rows) // grid)
    for row in sorted(
        short_rows, key=lambda r: -inference_row_cost(r, chunks[r[0]], n)
    ):
        b = min(
            (c for c in range(grid) if len(lists[c]) < cap), key=lambda c: (load[c], c)
        )
        lists[b].append(row)
        load[b] += inference_row_cost(row, chunks[row[0]], n)
    rounds = max((len(x) for x in lists), default=0)
    pad_seq = next((q for q, c in enumerate(chunks) if c > 0), None)
    placed = []
    for r in range(rounds):
        for b in range(grid):
            if r < len(lists[b]):
                placed.append(lists[b][r])
            else:
                assert pad_seq is not None, "a pad needs a non-empty sequence"
                placed.append((pad_seq, 0, chunks[pad_seq], INFERENCE_PAD_SPAN))
    return placed


def lpt_rounds(loads, cost: int, k: int):
    """The one-at-a-time LPT of ``k`` rows of one ``cost`` over the CTAs of ``loads``: row ``i`` goes to the CTA of the
    least ``(load, index)`` and adds ``cost`` to its load.  Computed in bulk: with ``q = load // cost`` and ``r = load
    % cost`` a CTA takes a row in round ``q`` and in every later round, and a round's rows go to the CTAs active in it
    (``q`` at most the round) in ``(r, index)`` order -- each load of a round is below every load of the next one.
    Returns ``(head, phase, full, tail)``: rows ``0 .. len(head) - 1`` go to CTAs ``head``, then ``full`` rounds of
    every CTA in the order ``phase`` (row ``len(head) + f G + j`` to ``phase[j]``, ``G`` CTAs), then the remaining
    rows to CTAs ``tail``.  A zero ``cost`` puts every row on the least-loaded CTA."""
    G = len(loads)
    if k <= 0:
        return [], [], 0, []
    if cost <= 0:
        least = min(range(G), key=lambda b: (loads[b], b))
        return [least] * k, [], 0, []
    if k <= G:  # enough CTAs at the least load: one row each, lowest index first
        low = min(loads)
        idle = [b for b, load in enumerate(loads) if load == low]
        if len(idle) >= k:
            return idle[:k], [], 0, []
    q = [load // cost for load in loads]
    wake = sorted(range(G), key=q.__getitem__)
    keys: list[int] = []  # the (r, index) keys of the active CTAs, ascending
    order: list[int] = []  # their CTAs, in that order
    head: list[int] = []
    at, placed, rnd = 0, 0, q[wake[0]]
    while at < G:
        woke = []
        while at < G and q[wake[at]] <= rnd:
            b = wake[at]
            woke.append((loads[b] - q[b] * cost) * G + b)
            at += 1
        if woke:
            keys = sorted(keys + woke) if keys else sorted(woke)
            order = [x % G for x in keys]
        if at == G:
            break
        rounds = min(q[wake[at]] - rnd, (k - placed) // len(order))
        head.extend(order * rounds)
        placed += rounds * len(order)
        rnd += rounds
        if rnd < q[wake[at]]:  # the last rows end within this round
            head.extend(order[: k - placed])
            return head, [], 0, []
    full, rest = divmod(k - placed, G)
    return head, order, full, order[:rest]


def lpt_counts(loads, cost: int, k: int) -> list[int]:
    """The rows per CTA of :func:`lpt_rounds`, in ``O(G log G)``: ``t``, the last round the rows reach, is the largest
    with ``sum(max(0, t - q))`` (the rows of the rounds before it) at most ``k``; the rest of the rows go to the CTAs
    active in round ``t`` in ``(r, index)`` order."""
    G = len(loads)
    if k <= 0:
        return [0] * G
    counts = [0] * G
    if cost <= 0:
        counts[min(range(G), key=lambda b: (loads[b], b))] = k
        return counts
    if k <= G:  # enough CTAs at the least load: one row each, lowest index first
        low = min(loads)
        idle = [b for b, load in enumerate(loads) if load == low]
        if len(idle) >= k:
            for b in idle[:k]:
                counts[b] = 1
            return counts
    q = [load // cost for load in loads]
    ordered = sorted(q)
    total = 0
    for i in range(1, G + 1):
        total += ordered[i - 1]
        t = (k + total) // i
        if i == G or t < ordered[i]:
            break
    counts = [t - x if x < t else 0 for x in q]
    rest = k - sum(counts)
    if rest:
        for x in sorted(
            (loads[b] - q[b] * cost) * G + b for b in range(G) if q[b] <= t
        )[:rest]:
            counts[x % G] += 1
    return counts


def lpt_place(loads, cost: int, rows, lists) -> None:
    """Append ``rows`` (in order) to the CTA ``lists`` by :func:`lpt_rounds` and add their cost to ``loads``."""
    G = len(loads)
    head, phase, full, tail = lpt_rounds(loads, cost, len(rows))
    for row, b in zip(rows, head, strict=False):
        lists[b].append(row)
        loads[b] += cost
    at = len(head)
    if full:
        end = at + full * G
        for j, b in enumerate(phase):
            lists[b].extend(rows[at + j : end : G])
            loads[b] += full * cost
        at = end
    for row, b in zip(rows[at:], tail, strict=False):
        lists[b].append(row)
        loads[b] += cost


def inference_lists(long_rows, long_costs, short_groups, grid: int, flags=None):
    """The per-CTA row lists of a split launch on ``grid`` CTAs: the long sequences' rows (``long_rows`` in table
    order, modeled costs ``long_costs``) row ``at`` to CTA ``at % grid``, each CTA's cut-0 rows first (``flags``: 1
    for a row of cut > 0, by default from the rows); then each ``(cost, rows)`` group of ``short_groups`` (one row per
    (sequence, head) of the unsplit sequences, groups in placement order, rows in table order), each row on the CTA
    of least ``(modeled load, index)`` (:func:`lpt_place`)."""
    count = len(long_rows)
    if count <= grid:  # at most one long row per CTA
        lists = [[row] for row in long_rows]
        lists += [[] for _ in range(grid - count)]
        loads = list(long_costs) + [0] * (grid - count)
    else:
        full, rest = divmod(count, grid)
        bounds = range(0, full * grid, grid)
        lists = [
            list(cta)
            for cta in zip(*(long_rows[at : at + grid] for at in bounds), strict=False)
        ]
        for b in range(rest):
            lists[b].append(long_rows[full * grid + b])
        loads = _v6_rr_loads(long_costs, grid)
        if flags is None:
            flags = [1 if row[2] else 0 for row in long_rows]
        # the CTAs holding a cut-0 row after a row of cut > 0: their rows are reordered (stable: cut-0 rows first)
        seen = fix = 0
        for at in range(0, count, grid):
            part = flags[at : at + grid]
            ones = int("".join(map(str, part))[::-1], 2)
            fix |= seen & ~ones & ((1 << len(part)) - 1)
            seen |= ones
        while fix:
            b = (fix & -fix).bit_length() - 1
            fix &= fix - 1
            cta = lists[b]
            lists[b] = [row for row in cta if not row[2]] + [
                row for row in cta if row[2]
            ]
    for cost, rows in short_groups:
        lpt_place(loads, cost, rows, lists)
    return lists


def inference_csr(rows, cu_seqlens, n: int, grid: int, total_tokens: int | None = None):
    """ABI v2.2 (the ``csr`` build): the split_table ``rows`` of ``cu_seqlens`` as per-CTA lists on ``grid`` CTAs,
    returned as the CTA-major table and its ``grid + 1`` offsets (CTA b runs rows ``offsets[b] .. offsets[b + 1] - 1``,
    no pad rows). The long sequences' rows go as in :func:`inference_placement` (row ``at`` of them to CTA ``at %
    grid``, each CTA's cut-0 rows first); then each unsplit sequence's row, longest first (table order among equal
    costs), to the least-loaded CTA, lowest index first (several 1-token rows stack on an idle CTA): the CTA a rule
    of "the least-loaded CTA among those whose load plus the row's cost stays within the current maximum, else the
    least-loaded CTA of all" picks too, since the least-loaded CTA has room whenever any CTA has.  Rows of one cost
    are placed in bulk (:func:`lpt_place`): ``O(R log G)``."""
    raw = [int(x) for x in cu_seqlens]
    total = raw[-1] if total_tokens is None else int(total_tokens)
    chunks = [
        split_chunks(e - s, n)
        for s, e in (
            split_sequence_bounds(raw[q], raw[q + 1], total)
            for q in range(len(raw) - 1)
        )
    ]
    per = collections.Counter(map(operator.itemgetter(0, 1), rows))
    split_seqs = {seq for (seq, _head), count in per.items() if count > 1}
    long_rows = [r for r in rows if r[0] in split_seqs]
    long_costs = [inference_row_cost(r, chunks[r[0]], n) for r in long_rows]
    groups: dict[int, list] = {}
    memo: dict[tuple[int, int, int, int], int] = {}
    for row in rows:
        if row[0] in split_seqs:
            continue
        key = (row[0], row[2], row[3], row[1] if row[3] < 0 else 0)
        cost = memo.get(key)
        if cost is None:
            cost = memo[key] = inference_row_cost(row, chunks[row[0]], n)
        groups.setdefault(cost, []).append(row)
    lists = inference_lists(
        long_rows,
        long_costs,
        [(cost, groups[cost]) for cost in sorted(groups, reverse=True)],
        grid,
    )
    offsets = [0, *itertools.accumulate(len(x) for x in lists)]
    return [r for x in lists for r in x], offsets


# ---- END INFERENCE PLACEMENT ----


def launch_split(rows: Sequence[tuple[int, int, int, int]], arch: str) -> bool:
    """Whether the plan of ``arch`` launches the split build for its ``split_table`` rows: iff some (sequence, head)
    has more than one row (a planned cut, or a V8-BAL row) or a row has span 0 (an empty sequence's copy, a path of
    the split build only).  No Blackwell arch launches the split build for every plan."""

    if arch not in V6_ARCHES:
        raise ValueError(f"the Blackwell prefill plan covers {V6_ARCHES}, got {arch!r}")
    seen = set()
    for seq, head, _cut, span in rows:
        if span <= 0 or (seq, head) in seen:
            return True
        seen.add((seq, head))
    return False


class V6Plan(NamedTuple):
    """One launch of the Blackwell prefill body: the item ``rows`` in table order, the build (``split``: the
    ``split_items`` build, else the block build), the persistent ``grid`` (at most the SM count) and, for the split
    build, the ``grid + 1`` offsets of the CTAs' row lists (CTA ``b`` runs rows ``offsets[b] .. offsets[b + 1] - 1``)."""

    rows: tuple[tuple[int, int, int, int], ...]
    split: bool
    grid: int
    offsets: tuple[int, ...] | None = None


def prefill_v6_record_plan(
    cu_seqlens: Sequence[int],
    *,
    num_heads: int,
    num_householder: int,
    sm_count: int,
    arch: str,
    total_tokens: int | None = None,
) -> V6Plan:
    """The plan of record of the Blackwell prefill body for the host offsets ``cu_seqlens`` (``N + 1`` integers;
    ``total_tokens`` defaults to the last) on a device of ``sm_count`` SMs (see the rule above): the ``main``
    candidate of the PLAN CHOOSER."""

    if arch not in V6_ARCHES:
        raise ValueError(f"the Blackwell prefill plan covers {V6_ARCHES}, got {arch!r}")
    raw = [int(x) for x in cu_seqlens]
    total = raw[-1] if total_tokens is None else int(total_tokens)
    H, n, sm_count = int(num_heads), int(num_householder), int(sm_count)
    if sm_count <= 0:
        raise ValueError(f"sm_count must be positive, got {sm_count}")
    table = split_table(raw, n, H, sm_count, total_tokens=total, arch=arch)
    if launch_split(table, arch):
        grid = max(1, min(sm_count, len(table)))
        rows, offsets = inference_csr(table, raw, n, grid, total_tokens=total)
        # every CTA of the launch is resident at once (one CTA per SM): the seed-done wait of the split build needs it
        assert 1 <= grid <= sm_count, (grid, sm_count)
        return V6Plan(rows=tuple(rows), split=True, grid=grid, offsets=tuple(offsets))
    rows = []
    for seq in range(len(raw) - 1):
        start, end = split_sequence_bounds(raw[seq], raw[seq + 1], total)
        if blocks := -(-(end - start) // 64):
            rows.extend((seq, head, 0, blocks) for head in range(H))
    rows.sort(key=lambda row: (-row[3], row[0], row[1]))
    grid = max(1, min(sm_count, len(rows)))
    assert 1 <= grid <= sm_count, (grid, sm_count)
    return V6Plan(rows=tuple(rows), split=False, grid=grid)


# ---- PLAN CHOOSER (sm_100a / sm_103a: the launch plan of one batch) ----
# A call's plan is the least modeled time among candidate plans of the batch, the plan of record unless another is
# modeled V6_PLAN_MARGIN_PERCENT faster.  Every candidate is a launch of a shipped build that keeps its device
# contract (grid at most the SM count, every row of its table once, each CTA's cut-0 rows first):
#   main      the plan of record (``prefill_v6_record_plan``: the split rules of record, ``inference_csr``)
#   f<F>      the split build over the split rules with the least span F (V6_PLAN_FLOORS) in place of the
#             Blackwell floor 48 of a batch of more than 12 heads (``v6_split_count``; V8-BAL as of record), its
#             unsplit rows by least modeled load (calibrated costs)
#   f<F>nb    the same without V8-BAL (F of V6_PLAN_FLOORS_UNIFORM)
#   exact     the split build without a cut
#   block     the block build (no empty sequence), rows longest first, CTA b running rows b, b + G, ...
#   blockbal  the block build with the rows above the least cost on the CTAs of fewest stride positions (LPT)
# Candidates of the same cut decisions are one candidate (the first name).  The model (V6_PLAN_COSTS, per arch,
# hundredths of a microsecond, fitted to CUDA-graph replays of the shipped programs) is a launch's fixed cost plus its
# most loaded CTA: an item of k chunks costs ``k chunk + item`` and a cut one ``warmup`` more, a 1-token row
# ``decode``; a block row of b blocks ``n b block_chunk + block_item`` (``block_decode`` for 1 token).  The plan is
# a pure function of the host offsets, the head count, n, the SM count, the arch and the token count: it reads no
# device memory (a CUDA graph captures the plan of its batch), and it is cached (V6_PLAN_CACHE_SIZE plans, least
# recently used out).  A sequence's cuts may change with its batch: the inference builds agree with the exact
# recurrence within FlashInfer's tolerance for any cut.
# The model above is the time with the FI default gates, whose cuts saturate within a few chunks.  A cut saturates
# only where its gates decay (the device reads them; the host does not), so a candidate is taken only when it is
# robust: for every warm-up need W -- a cut saturates iff it lies at least W chunks into its sequence and W is at
# most the split builds' warm-up cap V6_PLAN_WARMUP_CAP; W runs over the cuts of the candidate and of the plan of
# record up to the cap, and "no cut saturates" -- its modeled time is at most V6_PLAN_ROBUST_PERCENT above the plan
# of record's (``prefill_v6_plan_scenarios``).  Under a need W a saturated cut's row runs ``max(warmup, W chunk)``
# of warm-up and its chunks up to the next saturated cut of its (sequence, head), a cut-0 row runs up to the first
# saturated cut, and an unsaturated cut's row costs ``item`` (its scan); the block build does not depend on W.  The
# model is the cuts of record (the builds' cap in a sequence of at most 256 chunks, and in a longer one under
# V6_FLAG_RECORD_CUTS): a candidate is weighed against the plan of record as both would run with the cuts of record,
# and the launch of the plan picked then takes its cut rules (CUT RULES OF A LAUNCH).
# Candidates are tried in order of modeled time (then the first in order) and the first robust one at least
# V6_PLAN_MARGIN_PERCENT faster than the plan of record is the plan.
V6_PLAN_FLOORS = (48, 36, 24, 18, 12)
V6_PLAN_FLOORS_UNIFORM = (48, 24, 12)
V6_PLAN_MARGIN_PERCENT = 3
V6_PLAN_ROBUST_PERCENT = 5
# chunks: the warm-up cap of the Blackwell split builds' cuts of record
V6_PLAN_WARMUP_CAP = 128
V6_PLAN_CACHE_SIZE = 256  # plans (and launches) kept per cache
V6_PLAN_CACHE_ROWS = 1 << 20  # plan rows kept in the ``prefill_v6_plan`` cache
V6_LAUNCH_CACHE_BYTES = (
    64 << 20
)  # item-table bytes kept in the ``prefill_v6_launch`` cache
V6_PLAN_COSTS = {
    "sm_100a": {
        "chunk": 158,
        "warmup": 846,
        "item": 423,
        "decode": 763,
        "fixed": 882,
        "block_chunk": 159,
        "block_item": 305,
        "block_decode": 482,
        "block_fixed": 756,
    },
    "sm_103a": {
        "chunk": 147,
        "warmup": 796,
        "item": 256,
        "decode": 714,
        "fixed": 874,
        "block_chunk": 146,
        "block_item": 458,
        "block_decode": 454,
        "block_fixed": 458,
    },
}
V6_PLAN_SPLIT_SPECS = (
    *((f"f{F}", F, True) for F in V6_PLAN_FLOORS),
    *((f"f{F}nb", F, False) for F in V6_PLAN_FLOORS_UNIFORM),
    ("exact", None, False),
)
V6_PLAN_CANDIDATES = (
    *(name for name, _F, _bal in V6_PLAN_SPLIT_SPECS),
    "main",
    "block",
    "blockbal",
)


@functools.lru_cache(maxsize=65536)
def v6_split_count(
    chunks: int, H: int, n: int, sm_count: int, span_min: int
) -> tuple[int, int]:
    """``split_count`` (auto) with the least span ``span_min`` in place of ``split_span_min(H, arch)``."""
    if chunks <= 0:
        return 1, 0
    if chunks < SPLIT_MIN_CHUNKS:
        return 1, chunks
    best = None
    for p in range(1, SPLIT_MAX + 1):
        span = chunks if p == 1 else split_span(chunks, p, n)
        if p > 1 and span < span_min:
            break
        p_eff = -(-chunks // span)
        waves = -(-(H * p_eff) // sm_count)
        cost = waves * ((span + 1) * SPLIT_COST_CHUNK + SPLIT_COST_ITEM)
        if best is None or cost < best[0]:
            best = (cost, p_eff, span)
    return best[1], best[2]


@functools.lru_cache(maxsize=65536)
def v6_split_bal_slot(chunks: int, H: int, n: int, arch: str, span_min: int) -> int:
    """``split_bal_slot`` (auto) whose uniform-cut comparison takes the least span ``span_min``."""
    if arch not in SPLIT_BAL_SLOTS or chunks < SPLIT_MIN_CHUNKS:
        return 0
    align = split_align(n)
    padded = align * (-(-chunks // align))
    slots = SPLIT_BAL_SLOTS[arch]
    slot = align * (-(-(-(-(H * padded) // slots)) // align))  # noqa: B002
    if not SPLIT_BAL_MIN_SLOT <= slot < padded <= (SPLIT_MAX - 1) * slot:
        return 0
    p, _span = v6_split_count(chunks, H, n, slots, span_min)
    return slot if 2 * slots <= H * p else 0


def _v6_count_scan(chunks, H, n, sm_count, span_min):
    """``(span, p_eff, cost)`` of ``split_count``'s scan over ``p = 1 ..`` while the span is at least
    ``span_min``."""
    out = []
    for p in range(1, SPLIT_MAX + 1):
        span = chunks if p == 1 else split_span(chunks, p, n)
        if p > 1 and span < span_min:
            break
        p_eff = -(-chunks // span)
        out.append(
            (
                span,
                p_eff,
                -(-(H * p_eff) // sm_count)
                * ((span + 1) * SPLIT_COST_CHUNK + SPLIT_COST_ITEM),
            )
        )
    return out


def _v6_scan_best(scan, span_min):
    """``split_count``'s pick from a scan: the least cost over the prefix of spans at least ``span_min`` (the
    first on a tie)."""
    best = None
    for at, (span, p_eff, cost) in enumerate(scan):
        if at and span < span_min:
            break
        if best is None or cost < best[2]:
            best = (span, p_eff, cost)
    return best[1], best[0]


@functools.lru_cache(maxsize=65536)
def _v6_decisions(chunks, H, n, sm_count, arch):
    """The cut of a sequence of ``chunks`` chunks under each split candidate (V6_PLAN_SPLIT_SPECS order): ``(0,
    slot)`` for V8-BAL, else ``(p, span)``.  One scan of ``split_count`` (and one over the V8-BAL slots of the arch)
    serves every floor."""
    if chunks < SPLIT_MIN_CHUNKS:
        return (((1, chunks) if chunks > 0 else (1, 0)),) * len(V6_PLAN_SPLIT_SPECS)
    record = split_span_min(H, arch)
    least = min(
        record,
        *(floor for _name, floor, _bal in V6_PLAN_SPLIT_SPECS if floor is not None),
    )
    scan = _v6_count_scan(chunks, H, n, sm_count, least)
    slot = 0
    if arch in SPLIT_BAL_SLOTS:
        align = split_align(n)
        padded = align * (-(-chunks // align))
        slots = SPLIT_BAL_SLOTS[arch]
        slot = align * (-(-(-(-(H * padded) // slots)) // align))  # noqa: B002
        if not SPLIT_BAL_MIN_SLOT <= slot < padded <= (SPLIT_MAX - 1) * slot:
            slot = 0
    bal_scan = None
    if slot:
        slots = SPLIT_BAL_SLOTS[arch]
        bal_scan = (
            scan if sm_count == slots else _v6_count_scan(chunks, H, n, slots, least)
        )
    out = []
    for _name, floor, bal in V6_PLAN_SPLIT_SPECS:
        if floor is None:
            out.append((1, chunks))
            continue
        span_min = min(floor, record)
        if (
            bal
            and slot
            and 2 * SPLIT_BAL_SLOTS[arch] <= H * _v6_scan_best(bal_scan, span_min)[0]
        ):
            out.append((0, slot))
            continue
        out.append(_v6_scan_best(scan, span_min))
    return tuple(out)


def _v6_split_row_cost(row, chunks: int, tokens: int, n: int, costs) -> int:
    """The modeled cost of a split-build row (V6_PLAN_COSTS ``costs``) of a ``tokens``-token sequence."""
    _seq, head, cut, span = row
    if span == 0:  # an empty sequence's state copy
        return costs["item"]
    if span < 0:
        if cut >= chunks:  # a pad row
            return 0
        align = split_align(n)
        padded = align * (-(-chunks // align))
        at = head * padded + cut
        end = min((at // -span + 1) * -span - head * padded, chunks)
    else:
        end = min(cut + span, chunks)
    if tokens == 1:
        return costs["decode"]
    return (
        max(end - cut, 0) * costs["chunk"]
        + costs["item"]
        + (costs["warmup"] if cut > 0 else 0)
    )


def _v6_block_row_cost(tokens: int, n: int, costs) -> int:
    if tokens == 1:
        return costs["block_decode"]
    return n * (-(-tokens // 64)) * costs["block_chunk"] + costs["block_item"]


@functools.lru_cache(maxsize=4096)
def _v6_cut_shape(chunks, decision, H, n, arch):
    """The rows of a sequence (index 0) cut by ``decision`` in table order, and per row its chunk count and kind
    (0: cut 0, 1: cut > 0, -1: a pad row)."""
    p, span = decision
    if p == 0:  # split_bal_rows of sequence 0, with each piece's chunk count
        slot = span
        align = split_align(n)
        padded = align * (-(-chunks // align))
        top = H * padded
        first, second = [], []
        for k in range(SPLIT_BAL_SLOTS[arch]):
            lo, hi = k * slot, min((k + 1) * slot, top)
            pieces = []
            while lo < hi:
                head, cut = divmod(lo, padded)
                end = min(hi, (head + 1) * padded)
                if cut < chunks:
                    pieces.append(
                        ((0, head, cut, -slot), min(end - head * padded, chunks) - cut)
                    )
                lo = end
            pad = ((0, min(k * slot // padded, H - 1), chunks, -slot), 0)
            if len(pieces) == 2 and pieces[1][0][2] == 0:
                pieces.reverse()
            first.append(pieces[0] if pieces else pad)
            second.append(pieces[1] if len(pieces) > 1 else pad)
        both = first + second
        rows = tuple(row for row, _k in both)
        ks = tuple(k for _row, k in both)
        kinds = tuple(-1 if row[2] >= chunks else 1 if row[2] else 0 for row in rows)
        return rows, ks, kinds
    rows = tuple((0, head, j * span, span) for j in range(p) for head in range(H))
    ks, kinds = [], []
    for j in range(p):
        ks += [max(min(span, chunks - j * span), 0)] * H
        kinds += [1 if j else 0] * H
    return rows, tuple(ks), tuple(kinds)


@functools.lru_cache(maxsize=4096)
def _v6_cut_costs(chunks, decision, H, n, arch, record):
    """The calibrated (or, ``record``, the record) costs of the rows of :func:`_v6_cut_shape`."""
    _rows, ks, kinds = _v6_cut_shape(chunks, decision, H, n, arch)
    if record:
        a, item, warm = 1, INFERENCE_ITEM_COST, INFERENCE_WARMUP_COST
    else:
        c = V6_PLAN_COSTS[arch]
        a, item, warm = c["chunk"], c["item"], c["warmup"]
    return tuple(
        0 if kind < 0 else k * a + item + (warm if kind else 0)
        for k, kind in zip(ks, kinds, strict=False)
    )


@functools.lru_cache(maxsize=4096)
def _v6_cut_stats(chunks, decision, H, n, arch):
    """(rows, total, largest) calibrated cost of the rows of a cut sequence (a uniform cut from its spans alone)."""
    p, span = decision
    if p == 0:
        costs = _v6_cut_costs(chunks, decision, H, n, arch, False)
        return len(costs), sum(costs), max(costs)
    c = V6_PLAN_COSTS[arch]
    each = [
        max(min(span, chunks - j * span), 0) * c["chunk"]
        + c["item"]
        + (c["warmup"] if j else 0)
        for j in range(p)
    ]
    return H * p, H * sum(each), max(each)


def _v6_runs_loads(runs, grid):
    """Per CTA of ``grid``, the cost of rows laid out round-robin from CTA 0 (row ``i`` on CTA ``i % grid``), given
    as ``(rows, cost)`` runs in row order."""
    diff, base, pos = [0] * (grid + 1), 0, 0
    for rows, cost in runs:
        rounds, rest = divmod(rows, grid)
        base += rounds * cost
        first = pos % grid
        if rest:
            last = first + rest
            diff[first] += cost
            if last <= grid:
                diff[last] -= cost
            else:
                diff[grid] -= cost
                diff[0] += cost
                diff[last - grid] -= cost
        pos += rows
    return [base + x for x in itertools.accumulate(diff[:grid])]


@functools.lru_cache(maxsize=4096)
def _v6_cut_loads(chunks, decision, H, n, arch, grid, record):
    """Per CTA of ``grid``, the calibrated (or, ``record``, the record) cost of the cut rows of one sequence placed
    from CTA 0 (row ``i`` on CTA ``i % grid``)."""
    p, span = decision
    if p:  # a uniform cut: H rows of one cost per cut
        if record:
            a, item, warm = 1, INFERENCE_ITEM_COST, INFERENCE_WARMUP_COST
        else:
            c = V6_PLAN_COSTS[arch]
            a, item, warm = c["chunk"], c["item"], c["warmup"]
        runs = [
            (H, max(min(span, chunks - j * span), 0) * a + item + (warm if j else 0))
            for j in range(p)
        ]
        return _v6_runs_loads(runs, grid)
    return _v6_rr_loads(_v6_cut_costs(chunks, decision, H, n, arch, record), grid)


def _v6_rr_loads(costs, grid):
    """Per CTA of ``grid``, the sum of ``costs[i]`` over the rows ``i`` it runs round-robin (``i % grid``)."""
    count = len(costs)
    if count <= grid:
        return list(costs) + [0] * (grid - count)
    full, rest = divmod(count, grid)
    loads = [
        sum(cta)
        for cta in zip(
            *(costs[at : at + grid] for at in range(0, full * grid, grid)), strict=False
        )
    ]
    for b in range(rest):
        loads[b] += costs[full * grid + b]
    return loads


def _rotated(values, shift):
    return values[-shift:] + values[:-shift] if shift else values


class _V6Batch:
    """The host view of one call: lengths, chunks and the sequences of each length (ascending)."""

    __slots__ = (
        "H",
        "n",
        "sm",
        "arch",
        "costs",
        "lens",
        "chunks",
        "by_len",
        "chunk_of",
        "empty",
    )

    def __init__(self, cu, H, n, sm, arch, total):
        self.H, self.n, self.sm, self.arch = H, n, sm, arch
        self.costs = V6_PLAN_COSTS[arch]
        self.lens, self.by_len = [], {}
        start = min(max(int(cu[0]), 0), total)
        for q in range(len(cu) - 1):
            raw = int(cu[q + 1])
            end = min(max(raw, start), total)
            self.lens.append(end - start)
            self.by_len.setdefault(end - start, []).append(q)
            start = min(max(raw, 0), total)
        self.chunk_of = {length: split_chunks(length, n) for length in self.by_len}
        self.chunks = [self.chunk_of[length] for length in self.lens]
        self.empty = 0 in self.by_len


class _V6Split:
    """A split-build candidate: cut decisions per chunk count, rows placed by calibrated or (``record``) record
    costs.  ``bound()`` is a lower bound of the modeled time; ``cost()`` the modeled time; ``plan()`` the launch."""

    def __init__(self, name, bt, decisions, record=False):
        self.name, self.bt, self.dec, self.record = name, bt, decisions, record
        H, costs, n, arch = bt.H, bt.costs, bt.n, bt.arch
        self.long = []  # cut sequences, ascending
        self.short = {}  # placement cost -> [(sequences, calibrated cost)]
        rows = total = top = 0
        for length, seqs in bt.by_len.items():
            chunks = bt.chunk_of[length]
            decision = decisions[chunks]
            if decision[0] != 1:
                self.long.extend(seqs)
                count, sum_, high = _v6_cut_stats(chunks, decision, H, n, arch)
                rows += count * len(seqs)
                total += sum_ * len(seqs)
                top = max(top, high)
                continue
            if length == 0:
                cc = costs["item"]
            elif length == 1:
                cc = costs["decode"]
            else:
                cc = chunks * costs["chunk"] + costs["item"]
            pc = chunks + INFERENCE_ITEM_COST if record else cc
            self.short.setdefault(pc, []).append((seqs, cc))
            rows += H * len(seqs)
            total += H * len(seqs) * cc
            top = max(top, cc)
        if len(self.long) > 1:
            self.long.sort()
        self.items = rows
        self.grid = max(1, min(bt.sm, rows))
        self._bound = costs["fixed"] + max(top, -(-total // self.grid))

    def bound(self):
        return self._bound

    def cost(self):
        bt, G, H = self.bt, self.grid, self.bt.H
        cloads = ploads = None
        at = 0
        for q in self.long:
            chunks = bt.chunks[q]
            decision = self.dec[chunks]
            shift = at % G
            vec = _rotated(
                _v6_cut_loads(chunks, decision, H, bt.n, bt.arch, G, False), shift
            )
            cloads = vec if cloads is None else list(map(operator.add, cloads, vec))
            if self.record:
                vec = _rotated(
                    _v6_cut_loads(chunks, decision, H, bt.n, bt.arch, G, True), shift
                )
                ploads = vec if ploads is None else list(map(operator.add, ploads, vec))
            at += _v6_cut_stats(chunks, decision, H, bt.n, bt.arch)[0]
        if cloads is None:
            cloads = [0] * G
            ploads = [0] * G if self.record else None
        cloads = list(cloads)
        ploads = list(ploads) if self.record else cloads
        for pc in sorted(self.short, reverse=True):
            groups = self.short[pc]
            k = H * sum(len(seqs) for seqs, _cc in groups)
            ccs = {cc for _seqs, cc in groups}
            if len(ccs) == 1:
                cc = ccs.pop()
                counts = lpt_counts(ploads, pc, k)
                if self.record:
                    ploads = [
                        load + x * pc for load, x in zip(ploads, counts, strict=False)
                    ]
                    cloads = [
                        load + x * cc for load, x in zip(cloads, counts, strict=False)
                    ]
                else:
                    cloads = ploads = [
                        load + x * cc for load, x in zip(cloads, counts, strict=False)
                    ]
                continue
            # one placement cost, several calibrated costs: follow the rows
            per_seq = sorted((q, cc) for seqs, cc in groups for q in seqs)
            head, phase, full, tail = lpt_rounds(ploads, pc, k)
            slots = head + phase * full + tail
            costs = [cc for _q, cc in per_seq for _head in range(H)]
            for b, cc in zip(slots, costs, strict=False):
                cloads[b] += cc
                ploads[b] += pc
        self.loads = cloads
        return bt.costs["fixed"] + max(cloads)

    def plan(self):
        if getattr(self, "_plan", None) is None:
            self._plan = self._build()
        return self._plan

    def _build(self):
        bt, G, H, n, arch = self.bt, self.grid, self.bt.H, self.bt.n, self.bt.arch
        long_rows, long_costs, flags = [], [], []
        for q in self.long:
            chunks = bt.chunks[q]
            decision = self.dec[chunks]
            long_rows.extend(_v6_cut_rows(q, chunks, decision, H, n, arch))
            long_costs.extend(_v6_cut_costs(chunks, decision, H, n, arch, self.record))
            flags.extend(_v6_cut_flags(chunks, decision, H, n, arch))
        short = []
        for pc in sorted(self.short, reverse=True):
            seqs = [q for group, _cc in self.short[pc] for q in group]
            if len(self.short[pc]) > 1:
                seqs.sort()
            short.append(
                (
                    pc,
                    list(
                        itertools.chain.from_iterable(
                            _v6_head_rows(q, bt.chunks[q], H) for q in seqs
                        )
                    ),
                )
            )
        lists = inference_lists(long_rows, long_costs, short, G, flags)
        offsets = (0, *itertools.accumulate(map(len, lists)))
        return V6Plan(
            rows=tuple(itertools.chain.from_iterable(lists)),
            split=True,
            grid=G,
            offsets=offsets,
        )


@functools.lru_cache(maxsize=4096)
def _v6_cut_rows(seq, chunks, decision, H, n, arch):
    """The rows of sequence ``seq`` cut by ``decision``, in table order."""
    rows = _v6_cut_shape(chunks, decision, H, n, arch)[0]
    return rows if seq == 0 else tuple((seq, h, c, sp) for _s, h, c, sp in rows)


@functools.lru_cache(maxsize=4096)
def _v6_cut_flags(chunks, decision, H, n, arch):
    """Per row of a cut sequence: 1 for a row of cut > 0 (a pad row included), else 0."""
    return tuple(
        1 if kind else 0 for kind in _v6_cut_shape(chunks, decision, H, n, arch)[2]
    )


@functools.lru_cache(maxsize=4096)
def _v6_head_rows(seq, span, H):
    """The rows ``(seq, head, 0, span)`` of an unsplit sequence, heads in order."""
    return tuple((seq, h, 0, span) for h in range(H))


class _V6Block:
    """A block-build candidate: CTA b runs table positions b, b + G, ...; ``balanced`` moves the rows above the least
    cost to the CTAs of the fewest positions (LPT over the stride layout's per-CTA capacities)."""

    def __init__(self, name, bt, balanced, layout=None):
        self.name, self.bt, self.balanced = name, bt, balanced
        H, n, costs = bt.H, bt.n, bt.costs
        if layout is None:
            order = []  # sequences in row order: blocks descending, then index
            runs = []  # [rows, cost] of equal cost, in row order
            by_blocks: dict[int, list] = {}
            for length, seqs in bt.by_len.items():
                if length > 0:
                    by_blocks.setdefault(-(-length // 64), []).extend(
                        (q, length) for q in seqs
                    )
            total = top = 0
            for blocks in sorted(by_blocks, reverse=True):
                group = by_blocks[blocks]
                if len(group) > 1:
                    group.sort()
                for q, length in group:
                    order.append(q)
                    cost = _v6_block_row_cost(length, n, costs)
                    if runs and runs[-1][1] == cost:
                        runs[-1][0] += H
                    else:
                        runs.append([H, cost])
                    total += H * cost
                    top = max(top, cost)
            layout = (order, runs, total, top)
        self.layout = layout
        self.order, self.runs, total, top = layout
        self.items = len(self.order) * H
        self.grid = max(1, min(bt.sm, self.items))
        self._bound = costs["block_fixed"] + max(top, -(-total // self.grid))
        self.ok = True
        if balanced:
            least = min((cost for _rows, cost in self.runs), default=0)
            big = sum(rows for rows, cost in self.runs if cost > least)
            # nothing to balance, or many long rows (the stride order is as good)
            self.ok = 0 < big <= 4 * self.grid

    def bound(self):
        return self._bound

    def cost(self):
        G, runs = self.grid, self.runs
        if not self.balanced:
            self.loads = _v6_runs_loads(runs, G)
            return self.bt.costs["block_fixed"] + max(self.loads)
        R = self.items
        least = min(cost for _rows, cost in runs)
        self.cap = [R // G + (1 if b < R % G else 0) for b in range(G)]
        used, loads = [0] * G, [0] * G
        heap = [(self.cap[b] * least, b) for b in range(G)]
        heapq.heapify(heap)
        self.assign = []  # the CTA of each row above the least cost, rows by cost descending (stable)
        for rows, cost in sorted(
            ((r, c) for r, c in runs if c > least), key=lambda rc: -rc[1]
        ):
            for _ in range(rows):
                _key, b = heapq.heappop(heap)
                used[b] += 1
                loads[b] += cost
                self.assign.append(b)
                if used[b] < self.cap[b]:
                    heapq.heappush(
                        heap, (loads[b] + (self.cap[b] - used[b]) * least, b)
                    )
        self.loads = [
            load + (self.cap[b] - used[b]) * least for b, load in enumerate(loads)
        ]
        self.least = least
        return self.bt.costs["block_fixed"] + max(self.loads)

    def plan(self):
        if getattr(self, "_plan", None) is None:
            self._plan = self._build()
        return self._plan

    def _build(self):
        bt, G, H = self.bt, self.grid, self.bt.H
        rows = [(q, h, 0, -(-bt.lens[q] // 64)) for q in self.order for h in range(H)]
        if not self.balanced:
            return V6Plan(rows=tuple(rows), split=False, grid=G)
        if not hasattr(self, "assign"):
            self.cost()
        n, costs = bt.n, bt.costs
        cost_of = [_v6_block_row_cost(bt.lens[r[0]], n, costs) for r in rows]
        big = sorted(
            (i for i in range(len(rows)) if cost_of[i] > self.least),
            key=lambda i: -cost_of[i],
        )
        lists = [[] for _ in range(G)]
        for i, b in zip(big, self.assign, strict=False):
            lists[b].append(rows[i])
        rest = iter(rows[i] for i in range(len(rows)) if cost_of[i] <= self.least)
        for b in range(G):
            while len(lists[b]) < self.cap[b]:
                lists[b].append(next(rest))
        rounds = max(len(x) for x in lists)
        placed = [
            lists[b][r] for r in range(rounds) for b in range(G) if r < len(lists[b])
        ]
        return V6Plan(rows=tuple(placed), split=False, grid=G)


def _v6_candidates(bt):
    """The distinct candidates of a batch in V6_PLAN_CANDIDATES order and ``alias`` (every applicable name -> the
    name of the distinct candidate of its plan)."""
    distinct = sorted(set(bt.chunk_of.values()))
    per = [_v6_decisions(c, bt.H, bt.n, bt.sm, bt.arch) for c in distinct]
    out, seen, alias = [], {}, {}
    for at, (name, _floor, _bal) in enumerate(V6_PLAN_SPLIT_SPECS):
        key = tuple(d[at] for d in per)
        if key in seen:
            alias[name] = seen[key]
            continue
        seen[key] = alias[name] = name
        out.append(_V6Split(name, bt, dict(zip(distinct, key, strict=False))))
    record = next(c for c in out if c.name == alias["f48"]).dec
    if bt.empty or any(
        record[c][0] != 1 for c in distinct
    ):  # launch_split of the table of record
        out.append(_V6Split("main", bt, record, record=True))
        alias["main"] = "main"
    else:
        alias["main"] = "block"
    if not bt.empty:  # the block build runs no empty sequence
        block = _V6Block("block", bt, False)
        out.append(block)
        alias["block"] = "block"
        balanced = _V6Block("blockbal", bt, True, block.layout)
        if balanced.ok:
            out.append(balanced)
        alias["blockbal"] = "blockbal" if balanced.ok else "block"
    return out, alias


def _v6_plan_ctas(plan):
    """Per CTA of ``plan``, the rows it runs: the split build's row lists, the block build's stride positions."""
    rows, G = plan.rows, plan.grid
    if plan.split:
        o = plan.offsets
        return [rows[o[b] : o[b + 1]] for b in range(G)]
    return [rows[b::G] for b in range(G)]


def _v6_cut_map(plan, bt):
    """``(seq, head) -> ascending cuts`` of every (sequence, head) of more than one row of a split plan (pad rows
    and state copies excluded): the cut sequences."""
    cuts: dict[tuple[int, int], list[int]] = {}
    if plan.split:
        for seq, head, cut, span in plan.rows:
            if span != 0 and cut < bt.chunks[seq]:
                cuts.setdefault((seq, head), []).append(cut)
    return {key: sorted(v) for key, v in cuts.items() if len(v) > 1}


def _v6_scenario_time(plan, bt, cut_map, W, near=False):
    """The modeled time of ``plan`` when a cut saturates iff it lies at least ``W`` chunks into its sequence and
    ``W`` is at most V6_PLAN_WARMUP_CAP (``W`` None: no cut saturates); see the PLAN CHOOSER.  ``near``: a sequence
    longer than V6_NEAR_START_CHUNKS takes the near-start rule (``W`` at most its cap): every cut is taken, its row
    warming up ``max(warmup, min(cut, W) chunk)`` (see CUT RULES OF A LAUNCH)."""
    c = bt.costs
    if not plan.split:
        loads = [
            sum(_v6_block_row_cost(bt.lens[r[0]], bt.n, c) for r in cta)
            for cta in _v6_plan_ctas(plan)
        ]
        return c["block_fixed"] + max(loads, default=0)
    live = W is not None and W <= V6_PLAN_WARMUP_CAP
    warm = max(c["warmup"], W * c["chunk"]) if live else 0
    top = 0
    for cta in _v6_plan_ctas(plan):
        load = 0
        for row in cta:
            seq, head, cut, span = row
            cuts = cut_map.get((seq, head))
            chunks = bt.chunks[seq]
            if cuts is None or span == 0 or cut >= chunks:
                load += _v6_split_row_cost(row, chunks, bt.lens[seq], bt.n, c)
                continue
            if near and chunks > V6_NEAR_START_CHUNKS:
                at = bisect.bisect_right(cuts, cut)
                end = cuts[at] if at < len(cuts) else chunks
                load += (end - cut) * c["chunk"] + c["item"]
                if cut:
                    load += max(c["warmup"], min(cut, W) * c["chunk"])
                continue
            if cut and not (live and cut >= W):
                load += c["item"]  # an unsaturated cut: its scan
                continue
            end = chunks
            if live:
                at = bisect.bisect_right(cuts, max(cut, W - 1))
                if at < len(cuts):
                    end = cuts[at]
            load += (end - cut) * c["chunk"] + c["item"] + (warm if cut else 0)
        top = max(top, load)
    return c["fixed"] + top


def _v6_scenarios(plan: V6Plan, ref: V6Plan, bt) -> list[tuple[int | None, int, int]]:
    """``(W, time of plan, time of ref)`` per warm-up need of the robustness rule (PLAN CHOOSER): every cut of
    either plan up to V6_PLAN_WARMUP_CAP, then None (no cut saturates); modeled hundredths of a microsecond."""
    maps = (_v6_cut_map(plan, bt), _v6_cut_map(ref, bt))
    needs = sorted(
        {
            cut
            for m in maps
            for cuts in m.values()
            for cut in cuts
            if 0 < cut <= V6_PLAN_WARMUP_CAP
        }
    )
    return [
        (
            W,
            _v6_scenario_time(plan, bt, maps[0], W),
            _v6_scenario_time(ref, bt, maps[1], W),
        )
        for W in (*needs, None)
    ]


def _v6_robust(cand, ref, bt) -> bool:
    return all(
        100 * mine <= (100 + V6_PLAN_ROBUST_PERCENT) * theirs
        for _W, mine, theirs in _v6_scenarios(cand.plan(), ref.plan(), bt)
    )


def _v6_choose(bt):
    """The robust candidate of least modeled time (then the first in order) among those V6_PLAN_MARGIN_PERCENT
    below the plan of record's time, else the plan of record.  Candidates whose lower bound cannot come below that
    limit are not modeled, which never changes the pick."""
    cands, alias = _v6_candidates(bt)
    ref = next(c for c in cands if c.name == alias["main"])
    limit = (100 - V6_PLAN_MARGIN_PERCENT) * ref.cost()
    fast = []
    for at, cand in enumerate(cands):
        if cand is ref or 100 * cand.bound() >= limit:
            continue
        cost = cand.cost()
        if 100 * cost < limit:
            fast.append((cost, at))
    for _cost, at in sorted(fast):
        if _v6_robust(cands[at], ref, bt):
            return cands[at]
    return ref


def _v6_batch(cu_seqlens, num_heads, num_householder, sm_count, arch, total_tokens):
    if arch not in V6_ARCHES:
        raise ValueError(f"the Blackwell prefill plan covers {V6_ARCHES}, got {arch!r}")
    sm_count = int(sm_count)
    if sm_count <= 0:
        raise ValueError(f"sm_count must be positive, got {sm_count}")
    if type(cu_seqlens) is tuple:
        cu = cu_seqlens
    elif isinstance(cu_seqlens, torch.Tensor):
        cu = tuple(cu_seqlens.tolist())
    else:
        cu = tuple(cu_seqlens)
    total = int(cu[-1]) if total_tokens is None else int(total_tokens)
    return cu, int(num_heads), int(num_householder), sm_count, arch, total


# ---- CUT RULES OF A LAUNCH (sm_100a / sm_103a split launches) ----
# The inference split programs cut a sequence longer than V6_NEAR_START_CHUNKS chunks by the near-start rule of the
# split rules (their longer cap: a cut at most that far into the sequence is taken whatever its gates, its row warming
# up from the sequence start) unless the launch's flags ask for the cuts of record (V6_FLAG_RECORD_CUTS: the cap
# V6_PLAN_WARMUP_CAP and the saturation rule alone, as in a shorter sequence).  The near-start rule keeps a slow-gate
# cut's row from running through to the next cut, but under a warm-up need past the cap of record every taken cut's row
# warms up that need: where the per-CTA lists hold two such rows, their CTA can run longer than the unsplit sequence.
# The host takes the rules of the lesser worst-case regret: for each warm-up need W of V6_NEAR_START_NEEDS it models
# the plan's time under either rules (``_v6_scenario_time``, the PLAN CHOOSER's model) and, per rules, the largest
# ratio of its time to the lesser of the two; the launch takes the cuts of record iff their largest ratio is the
# smaller (ties: the near-start rule).  A pure function of the plan and the batch (no gate read), computed once per
# launch in one pass over the plan's rows (``_v6_record_cuts``) and cached with it; a plan without such a sequence, or
# the block build, takes no flag, and the plan alone (``prefill_v6_plan``) computes none.  A HYBRID ROWS launch takes
# the rules of its prefill launch's plan (over the other sequences).
V6_NEAR_START_CHUNKS = 256  # chunks: the split builds' longer cap, past which a sequence takes the near-start rule
# 8, 16, ..., 256 chunks
V6_NEAR_START_NEEDS = tuple(V6_NEAR_START_CHUNKS >> k for k in range(5, -1, -1))


def _v6_record_cuts(plan: V6Plan, bt) -> bool:
    """Whether the launch of ``plan`` (a candidate's plan, ``_V6Split.plan``) takes the cuts of record (see CUT RULES
    OF A LAUNCH): the rule over ``_v6_scenario_time`` (``near`` and not) computed in one pass over the rows, CTA by
    CTA, with no cut map.  A row of a cut (sequence, head) of such a plan finds its next cut and its (sequence,
    head)'s first cut at or past W from its own span: a uniform cut every ``span`` chunks, a V8-BAL cut (``span =
    -slot``) where ``head x padded + cut`` is a multiple of the slot.  The native chooser's ``RecordCuts`` takes
    the same sums from the candidate's cut shapes (dealt round-robin as its plan deals them) and its plan's per-CTA
    cost of the uncut sequences' rows, without reading the plan's rows."""
    if not plan.split or max(bt.chunks, default=0) <= V6_NEAR_START_CHUNKS:
        return False
    c = bt.costs
    chunk, item, warmup = c["chunk"], c["item"], c["warmup"]
    needs = V6_NEAR_START_NEEDS
    live = [W <= V6_PLAN_WARMUP_CAP for W in needs]
    warm = [
        max(warmup, W * chunk) if ok else 0 for W, ok in zip(needs, live, strict=True)
    ]
    K = len(needs)
    lives = sum(live)  # the live needs (at most the cap) come first (W ascending)
    # a cut at least ``sat`` chunks in saturates under every live need, where both rules give its row ``run + warm``:
    # summed per CTA (``runs``, ``count``)
    sat = needs[lives - 1] if lives else 0
    near, record = [0] * K, [0] * K
    align = split_align(bt.n)
    o = plan.offsets
    for b in range(plan.grid):
        fixed = runs = count = 0
        ln, lr = [0] * K, [0] * K
        for row in plan.rows[o[b] : o[b + 1]]:
            seq, head, cut, span = row
            chunks = bt.chunks[seq]
            if span == 0 or cut >= chunks or (cut == 0 and span >= chunks):
                # an uncut sequence's row: its whole sequence (``_v6_split_row_cost``)
                if span > 0 and cut == 0:
                    fixed += c["decode"] if bt.lens[seq] == 1 else chunks * chunk + item
                else:
                    fixed += _v6_split_row_cost(row, chunks, bt.lens[seq], bt.n, c)
                continue
            # the (sequence, head)'s cuts past ``cut``: ``past``, ``past + step``, ... (below ``chunks``)
            step, past = span, cut + span
            if span < 0:
                step = -span
                base = head * align * (-(-chunks // align))
                past = ((base + cut) // step + 1) * step - base
            nxt = min(past, chunks)
            longer = chunks > V6_NEAR_START_CHUNKS
            if cut == 0:
                for k in range(K):
                    end = chunks  # the first cut at or past W
                    if live[k]:
                        while past < needs[k]:
                            past += step
                        end = min(past, chunks)
                    lr[k] += end * chunk + item
                    ln[k] += (nxt if longer else end) * chunk + item
                continue
            run = (nxt - cut) * chunk + item
            if cut >= sat:
                runs += run
                count += 1
                for k in range(lives, K):  # no cut saturates: its scan
                    lr[k] += item
                    ln[k] += (
                        run + max(warmup, min(cut, needs[k]) * chunk)
                        if longer
                        else item
                    )
                continue
            for k in range(K):
                # else unsaturated: its scan
                add = run + warm[k] if live[k] and cut >= needs[k] else item
                lr[k] += add
                ln[k] += (
                    run + max(warmup, min(cut, needs[k]) * chunk) if longer else add
                )
        for k in range(K):
            shared = fixed + (runs + count * warm[k] if k < lives else 0)
            near[k] = max(near[k], shared + ln[k])
            record[k] = max(record[k], shared + lr[k])
    # each rules' largest ratio to the lesser time, as (numerator, denominator)
    near_worst = record_worst = (1, 1)
    for k in range(K):
        n, r = near[k] + c["fixed"], record[k] + c["fixed"]
        least = min(n, r)
        if n * near_worst[1] > near_worst[0] * least:
            near_worst = (n, least)
        if r * record_worst[1] > record_worst[0] * least:
            record_worst = (r, least)
    return record_worst[0] * near_worst[1] < near_worst[0] * record_worst[1]


def prefill_v6_record_cuts(
    cu_seqlens: Sequence[int],
    *,
    num_heads: int,
    num_householder: int,
    sm_count: int,
    arch: str,
    total_tokens: int | None = None,
) -> bool:
    """Whether the launch of the PLAN CHOOSER's plan takes the cuts of record (V6_FLAG_RECORD_CUTS), computed in
    Python (uncached): the reference of the native chooser's flag."""

    batch = _v6_batch(
        cu_seqlens, num_heads, num_householder, sm_count, arch, total_tokens
    )
    return _v6_record_cuts(_v6_reference(*batch)[1], _V6Batch(*batch))


def _v6_check_grid(grid: int, sm_count: int) -> None:
    # every CTA of the launch is resident at once (one CTA per SM): the seed-done wait of the split build needs it
    if not 1 <= grid <= sm_count:
        raise RuntimeError(
            f"Blackwell prefill plan grid {grid} outside 1..{sm_count} (the SM count)"
        )


def _v6_reference(cu, H, n, sm_count, arch, total):
    """The PLAN CHOOSER's pick and its plan, in Python."""
    cand = _v6_choose(_V6Batch(cu, H, n, sm_count, arch, total))
    plan = cand.plan()
    _v6_check_grid(plan.grid, sm_count)
    return cand.name, plan


def prefill_v6_plan_reference(
    cu_seqlens: Sequence[int],
    *,
    num_heads: int,
    num_householder: int,
    sm_count: int,
    arch: str,
    total_tokens: int | None = None,
) -> V6Plan:
    """The launch plan of the PLAN CHOOSER computed in Python (uncached): the reference of the native chooser."""

    return _v6_reference(
        *_v6_batch(cu_seqlens, num_heads, num_householder, sm_count, arch, total_tokens)
    )[1]


def prefill_v6_plan(
    cu_seqlens: Sequence[int],
    *,
    num_heads: int,
    num_householder: int,
    sm_count: int,
    arch: str,
    total_tokens: int | None = None,
) -> V6Plan:
    """The launch plan of the Blackwell prefill body for the host offsets ``cu_seqlens`` (``N + 1`` integers;
    ``total_tokens`` defaults to the last) on a device of ``sm_count`` SMs: the candidate the PLAN CHOOSER picks
    (the native chooser when it builds, else the Python reference; cached, see NATIVE PLAN CHOOSER)."""

    # the key: a tensor's offsets as bytes, a sequence's as a tuple (width 0); a hit with the arguments as given
    data: bytes | tuple[int, ...]
    if isinstance(cu_seqlens, torch.Tensor):
        data, width = _v6_offset_bytes(cu_seqlens)
    else:
        data, width = (
            (cu_seqlens if type(cu_seqlens) is tuple else tuple(cu_seqlens)),
            0,
        )
    key = (data, width, num_heads, num_householder, sm_count, arch, total_tokens)
    plan = _V6_PLANS.get(key)
    if plan is not None:
        _V6_PLANS.move_to_end(key)
        return plan
    if width:
        if total_tokens is None:
            total_tokens = int.from_bytes(data[-width:], "little", signed=True)
    elif total_tokens is None:
        total_tokens = data[-1]
    key = (
        data,
        width,
        int(num_heads),
        int(num_householder),
        int(sm_count),
        arch,
        int(total_tokens),
    )
    plan = _V6_PLANS.lookup(key)
    if plan is not None:
        return plan
    _data, _width, H, n, sm, _arch, total = key
    if width == 0:
        data, width = array.array("q", data).tobytes(), 8
    if arch not in V6_ARCHES:
        raise ValueError(f"the Blackwell prefill plan covers {V6_ARCHES}, got {arch!r}")
    if sm <= 0:
        raise ValueError(f"sm_count must be positive, got {sm}")
    native = _v6_native_module()
    if native is None:
        cu = tuple(array.array("q" if width == 8 else "i", data))
        plan = _v6_reference(cu, H, n, sm, arch, total)[1]
    else:
        # the csr words, and the plan alone: no launch's cut rules
        out = native.v6_launch(
            data,
            width,
            H,
            n,
            sm,
            total,
            _v6_native_params(arch, H),
            1 | V6_NATIVE_PLAN_ONLY,
        )
        _cand, split, grid, count, _words = _V6_NATIVE_HEADER.unpack_from(out)
        words = array.array("i", out[4 * V6_NATIVE_HEAD :])
        it = iter(words[: 4 * count])
        rows = tuple(zip(it, it, it, it, strict=False))
        offsets = (
            tuple(words[4 * max(count, 1) : 4 * max(count, 1) + grid + 1])
            if split
            else None
        )
        plan = V6Plan(rows=rows, split=bool(split), grid=grid, offsets=offsets)
    _V6_PLANS.put(key, plan, max(len(plan.rows), 1))
    return plan


def prefill_v6_plan_choice(
    cu_seqlens: Sequence[int],
    *,
    num_heads: int,
    num_householder: int,
    sm_count: int,
    arch: str,
    total_tokens: int | None = None,
) -> str:
    """The name of the candidate :func:`prefill_v6_plan` launches for the batch (computed afresh)."""

    bt = _V6Batch(
        *_v6_batch(cu_seqlens, num_heads, num_householder, sm_count, arch, total_tokens)
    )
    return _v6_choose(bt).name


def prefill_v6_plan_candidates(
    cu_seqlens: Sequence[int],
    *,
    num_heads: int,
    num_householder: int,
    sm_count: int,
    arch: str,
    total_tokens: int | None = None,
) -> dict[str, tuple[str, int]]:
    """Every applicable candidate name of the batch -> (the distinct candidate of its plan, its modeled time in
    hundredths of a microsecond), every candidate modeled."""

    bt = _V6Batch(
        *_v6_batch(cu_seqlens, num_heads, num_householder, sm_count, arch, total_tokens)
    )
    cands, alias = _v6_candidates(bt)
    cost = {c.name: c.cost() for c in cands}
    return {
        name: (alias[name], cost[alias[name]])
        for name in V6_PLAN_CANDIDATES
        if name in alias
    }


def prefill_v6_plan_scenarios(
    name: str,
    cu_seqlens: Sequence[int],
    *,
    num_heads: int,
    num_householder: int,
    sm_count: int,
    arch: str,
    total_tokens: int | None = None,
) -> list[tuple[int | None, int, int]]:
    """The robustness scenarios of candidate ``name`` against the plan of record (see the PLAN CHOOSER): ``(W,
    modeled time of the candidate, modeled time of the plan of record)`` per warm-up need ``W`` (None: no cut
    saturates), hundredths of a microsecond."""

    bt = _V6Batch(
        *_v6_batch(cu_seqlens, num_heads, num_householder, sm_count, arch, total_tokens)
    )
    cands, alias = _v6_candidates(bt)
    if name not in alias:
        raise ValueError(
            f"candidate {name!r} does not apply to the batch; it takes {sorted(alias)}"
        )
    cand = next(c for c in cands if c.name == alias[name])
    ref = next(c for c in cands if c.name == alias["main"])
    return _v6_scenarios(cand.plan(), ref.plan(), bt)


def prefill_v6_candidate_plan(
    name: str,
    cu_seqlens: Sequence[int],
    *,
    num_heads: int,
    num_householder: int,
    sm_count: int,
    arch: str,
    total_tokens: int | None = None,
) -> V6Plan:
    """The launch plan of candidate ``name`` (V6_PLAN_CANDIDATES) for the batch; ValueError when it does not apply
    (a block candidate with an empty sequence)."""

    bt = _V6Batch(
        *_v6_batch(cu_seqlens, num_heads, num_householder, sm_count, arch, total_tokens)
    )
    cands, alias = _v6_candidates(bt)
    if name not in alias:
        raise ValueError(
            f"candidate {name!r} does not apply to the batch; it takes {sorted(alias)}"
        )
    return next(c for c in cands if c.name == alias[name]).plan()


# ---- END PLAN CHOOSER ----


# ---- HYBRID ROWS (sm_100a / sm_103a: one-token rows on the prefill-rows program) ----
# A call whose state form has a prefill-rows program (route PREFILL_ROWS_ROUTE: the lane-owns-rows decode body built
# with ``prefill_rows``, one CTA per planned (row, head) on the prefill's operands and pool rules) may leave its
# one-token sequences to that program: the prefill launch then runs a plan of the other sequences alone, its rows
# naming them by their index in the call, and the prefill-rows launch runs the one-token sequences before it on the
# same stream.  A one-token sequence is ``s`` with ``0 <= cu[s]`` and ``cu[s + 1] = cu[s] + 1 <= total``.
# The prefill launch of the hybrid is a candidate of the other sequences (``_v6_candidates`` of their batch).  Of
# these, in order of modeled time (then candidate order), the first is taken whose modeled time plus the prefill-rows
# launch's, ``fixed + rows x H x row_head_milli / 1000`` (V6_HYBRID_COSTS, hundredths of a microsecond, per arch), is
# V6_HYBRID_MARGIN_PERCENT below the whole batch's pick, below it by at least the hybrid's own host time when it has a
# prefill launch (``host``: the search of the other sequences' plan and the second launch an eager call adds, so an
# uncached eager call is not slower end to end), and that the gates cannot make slower than the pick: under
# every warm-up need W of the PLAN CHOOSER's robustness rule (the cuts of either plan up to V6_PLAN_WARMUP_CAP, then
# "no cut saturates"), its time under W plus the prefill-rows launch's is ``robust`` per mille below the pick's under
# W.  (A cut plan of the other sequences can beat the pick only while its cuts saturate; the scenarios drop a
# hybrid that loses to the pick once the gates decay slowly.)  Without another sequence there is no prefill launch.
# Whether a call may take the hybrid depends only on its options (the state form and n,
# ``prefill_v6_launch(hybrid=...)``), never on the batch; the decision is a pure function of the same arguments as the
# plan.  Both launches read one item table (the prefill launch's item words, then the prefill-rows launch's row
# sequences and their tokens) and check the planned offsets on the device: the prefill item words carry the whole
# batch's offsets (its plan guard), and a prefill row whose sequence is no longer one token at its token runs nothing
# and writes the same NaN marker (the row of token 0, head 0, checks every row, so no fresh row overwrites it; the
# prefill launch, last, writes it again when it runs).
PREFILL_ROWS_ROUTE = "prefill_rows"
PREFILL_ROWS_SELECT_KIND = "prefill_rows"
# Calibrated on B200 (sm_100a) and GB300 (sm_103a) from the graph-replay time of the hybrid against the whole-batch
# launch over the batches with one-token rows (fit about 4.4 us + 9.5 / 9.9 ns per row-head); every batch the rule
# takes measured at least 3% faster.  ``host``: the uncached eager host time a hybrid with a prefill launch adds over
# the whole-batch launch (B200 x86 / GB300 Grace hosts; back-to-back eager calls of fresh batches run at the host's
# pace, where a hybrid whose modeled gain was below it measured slower).  ``robust``: the scenario margin, per mille: a hybrid's modeled time under
# every warm-up need is this far below the pick's (the measured slow-gate ratio of the hybrids came within 2% of the
# modeled no-saturation scenario on sm_100a, within 3.6% on sm_103a).  ``row_heads`` and ``share``: a hybrid with a
# prefill launch is searched only for at least ``row_heads`` one-token row-heads (sequences x heads) whose prefill-rows
# launch is modeled at least ``share`` per mille of the whole batch's pick (0: no such floor); below either the eager
# host time of the search measured above what the hybrid gained (and a failed search slowed the whole-batch launch).
V6_HYBRID_COSTS = {
    "sm_100a": {
        "fixed": 400,
        "row_head_milli": 1200,
        "host": 2000,
        "robust": 10,
        "row_heads": 2048,
        "share": 125,
    },
    "sm_103a": {
        "fixed": 400,
        "row_head_milli": 990,
        "host": 5000,
        "robust": 30,
        "row_heads": 2048,
        "share": 125,
    },
}
V6_HYBRID_MARGIN_PERCENT = 3
V6_HYBRID = "hybrid"  # the candidate name of a hybrid launch without a prefill launch; else "hybrid/<candidate>"


def prefill_rows_module(arch: str, state_dtype: str = "f32") -> str | None:
    """The prefill-rows program of ``arch`` for a state of ``state_dtype`` (``"f32"``, ``"bf16"`` or ``"f16"``), or
    None when the route ships none (a call of that form never takes the hybrid)."""

    found = None
    for name in ROUTES.get(arch, {}).get(PREFILL_ROWS_ROUTE, ()):
        record = MODULES[name]
        rule = record["select_rule"]
        if not isinstance(rule, dict) or rule.get("kind") != PREFILL_ROWS_SELECT_KIND:
            raise ValueError(f"not a Cake GDP prefill-rows selection rule: {rule!r}")
        if str(record["build"].get("state_dtype", "f32")) != state_dtype:
            continue
        if found is not None:
            raise ValueError(
                f"two prefill-rows programs on {arch} for a {state_dtype!r} state"
            )
        found = name
    return found


def prefill_rows_householders(arch: str) -> set[int]:
    """The ``num_householder`` values the prefill-rows programs of ``arch`` build for."""

    return {
        int(MODULES[name]["build"]["num_householder"])
        for name in ROUTES.get(arch, {}).get(PREFILL_ROWS_ROUTE, ())
    }


def v6_one_token_rows(cu_seqlens: Sequence[int], total_tokens: int) -> tuple[int, ...]:
    """The one-token sequences of a batch (see HYBRID ROWS), ascending."""

    cu = [int(c) for c in cu_seqlens]
    total = int(total_tokens)
    return tuple(
        s
        for s in range(len(cu) - 1)
        if cu[s] >= 0 and cu[s + 1] == cu[s] + 1 and cu[s + 1] <= total
    )


def v6_hybrid_cost(arch: str, rows: int, heads: int) -> int:
    """The modeled time of the prefill-rows launch of ``rows`` one-token sequences of ``heads`` heads (hundredths of a
    microsecond)."""

    c = V6_HYBRID_COSTS[arch]
    return c["fixed"] + int(rows) * int(heads) * c["row_head_milli"] // 1000


def _v6_hybrid_robust(plan, kb, ref, bt, decode) -> bool:
    """Whether ``plan`` (of the other sequences, batch ``kb``) plus the prefill-rows launch's ``decode`` takes
    ``robust`` per mille (V6_HYBRID_COSTS) less than the whole batch's pick ``ref`` (batch ``bt``) under every warm-up
    need of the robustness rule."""
    robust = V6_HYBRID_COSTS[bt.arch]["robust"]
    maps = (_v6_cut_map(plan, kb), _v6_cut_map(ref, bt))
    needs = sorted(
        {
            cut
            for m in maps
            for cuts in m.values()
            for cut in cuts
            if 0 < cut <= V6_PLAN_WARMUP_CAP
        }
    )
    return all(
        1000 * (_v6_scenario_time(plan, kb, maps[0], W) + decode)
        <= (1000 - robust) * _v6_scenario_time(ref, bt, maps[1], W)
        for W in (*needs, None)
    )


def _v6_hybrid_pick(bt, whole, ones):
    """``(candidate, the other sequences)`` of the hybrid of the HYBRID ROWS rule (candidate None: no prefill
    launch), or None when the whole batch's pick ``whole`` runs."""
    decode = v6_hybrid_cost(bt.arch, len(ones), bt.H)
    limit = (100 - V6_HYBRID_MARGIN_PERCENT) * whole.cost()
    one = set(ones)
    keep = [s for s in range(len(bt.lens)) if s not in one]
    if not keep:
        return (None, keep) if limit // 100 >= decode else None
    c = V6_HYBRID_COSTS[bt.arch]
    share = c["share"] and 1000 * decode < c["share"] * whole.cost()
    if len(ones) * bt.H < c["row_heads"] or share:
        return None
    # the most the other sequences' launch may take: the margin, and the hybrid's host time, below the pick
    most = min(limit // 100 - decode, whole.cost() - decode - c["host"])
    if most < 0:
        return None
    sub = [0]
    for s in keep:
        sub.append(sub[-1] + bt.lens[s])
    kb = _V6Batch(tuple(sub), bt.H, bt.n, bt.sm, bt.arch, sub[-1])
    fast = []
    for at, cand in enumerate(_v6_candidates(kb)[0]):
        if cand.bound() > most:
            continue
        cost = cand.cost()
        if cost <= most:
            fast.append((cost, at, cand))
    ref = whole.plan()
    for _cost, _at, cand in sorted(fast, key=lambda x: x[:2]):
        if _v6_hybrid_robust(cand.plan(), kb, ref, bt, decode):
            return cand, keep
    return None


def _v6_hybrid_reference(cu, H, n, sm_count, arch, total):
    """``(candidate, plan or None, one-token rows)`` of the HYBRID ROWS rule, in Python: the whole batch's pick and
    plan with no rows, or the hybrid (``plan`` the other sequences' plan, None without a prefill launch)."""
    bt = _V6Batch(cu, H, n, sm_count, arch, total)
    whole = _v6_choose(bt)
    ones = v6_one_token_rows(cu, total)
    pick = _v6_hybrid_pick(bt, whole, ones) if ones else None
    if pick is not None:
        alone, keep = pick
        if alone is None:
            return V6_HYBRID, None, ones
        plan = alone.plan()
        _v6_check_grid(plan.grid, sm_count)
        rows = tuple((keep[seq], head, cut, span) for seq, head, cut, span in plan.rows)
        return f"{V6_HYBRID}/{alone.name}", plan._replace(rows=rows), ones
    plan = whole.plan()
    _v6_check_grid(plan.grid, sm_count)
    return whole.name, plan, ()


def prefill_v6_hybrid_reference(
    cu_seqlens: Sequence[int],
    *,
    num_heads: int,
    num_householder: int,
    sm_count: int,
    arch: str,
    total_tokens: int | None = None,
) -> tuple[str, V6Plan | None, tuple[int, ...]]:
    """The HYBRID ROWS choice computed in Python (uncached): ``(candidate, plan, one-token rows)``; no rows is the
    whole-batch launch of ``plan``; rows with ``plan`` None is a hybrid without a prefill launch."""

    return _v6_hybrid_reference(
        *_v6_batch(cu_seqlens, num_heads, num_householder, sm_count, arch, total_tokens)
    )


# ---- END HYBRID ROWS ----


# ---- NATIVE PLAN CHOOSER (the host time of an eager call) ----
# ``csrc/cake_gdp_v6_plan.cpp`` is the PLAN CHOOSER in native code: a line-by-line port of the Python chooser above
# (the reference, ``prefill_v6_plan_reference``) that takes every constant from this file (``_v6_native_params``)
# and returns the launch and the int32 words of its item table at once.  FlashInfer's JIT builds it on first use
# (a host library, no device code); when it cannot be built the Python chooser plans every call (one warning).
# ``prefill_v6_launch`` is what a call launches: the program of the call's state form, the build, the grid, the row
# count and the item words, cached by the call's host offsets (their bytes), H, n, the SM count, the arch, the token
# count and the state form; the cache keeps V6_PLAN_CACHE_SIZE launches and at most V6_LAUNCH_CACHE_BYTES of words
# (least recently used out), the ``prefill_v6_plan`` cache at most V6_PLAN_CACHE_ROWS rows.  ``clear_plan_caches``
# empties every planner cache (a batch the process has not planned before).  A cached call is one dictionary lookup
# of the arguments as given (equal integer values find the same entry) and of the offsets a CPU tensor holds at the
# call, read through a kept view of its memory (``_v6_offset_bytes``); a miss converts the arguments and looks again.
V6_NATIVE_SOURCE = "cake_gdp_v6_plan.cpp"
# The split word's bit 1 is V6_FLAG_RECORD_CUTS; the ``flags`` argument's bit 4 (V6_NATIVE_PLAN_ONLY) asks for the plan
# alone, without the launch's cut rules (``prefill_v6_plan``).
V6_NATIVE_PLAN_ONLY = 16
V6_NATIVE_HEAD = (
    5  # header words of the native result: candidate, split, grid, rows, item words
)
_V6_NATIVE_HEADER = struct.Struct(f"<{V6_NATIVE_HEAD}i")
# the native hybrid result: the header above, then the one-token rows (0: the whole-batch launch)
V6_NATIVE_HYBRID_HEAD = V6_NATIVE_HEAD + 1
_V6_NATIVE_HYBRID_HEADER = struct.Struct(f"<{V6_NATIVE_HYBRID_HEAD}i")
_V6_NATIVE: list = []  # [module or None] once loaded


class _V6Cache(collections.OrderedDict):
    """A least-recently-used cache of at most V6_PLAN_CACHE_SIZE entries whose summed weight stays at most
    ``budget`` (one entry always stays)."""

    def __init__(self, budget: int):
        super().__init__()
        self.budget, self.total = budget, 0
        self.weights: dict[object, int] = {}

    def lookup(self, key):
        value = self.get(key)
        if value is not None:
            self.move_to_end(key)
        return value

    def put(self, key, value, weight: int) -> None:
        self[key] = value
        self.weights[key] = weight
        self.total += weight
        while len(self) > 1 and (
            len(self) > V6_PLAN_CACHE_SIZE or self.total > self.budget
        ):
            old, _value = self.popitem(last=False)
            self.total -= self.weights.pop(old)

    def clear(self) -> None:
        super().clear()
        self.weights.clear()
        self.total = 0


_V6_PLANS = _V6Cache(V6_PLAN_CACHE_ROWS)
_V6_LAUNCHES = _V6Cache(V6_LAUNCH_CACHE_BYTES)


class V6Launch(NamedTuple):
    """One launch of the Blackwell prefill body: the program ``name``, the chooser's candidate, the build (``split``),
    the grid, the item-table row count, the int32 ``words`` of the ``items`` formal (``v6_item_words``) and the
    ``flags`` bits the prefill launch adds to the call's state bits (V6_FLAG_RECORD_CUTS: see CUT RULES OF A LAUNCH).
    A hybrid launch (HYBRID ROWS) adds the prefill-rows program ``rows_name`` and its row count ``num_rows``:
    ``words`` holds the call's one item table, the prefill launch's item words, then from word ``rows_at`` the
    ``row_seq`` table and the ``row_tok`` table of the prefill-rows launch; its grid is 0 (no item words) when it runs
    no prefill launch."""

    name: str
    candidate: str
    split: bool
    grid: int
    num_items: int
    words: bytes
    rows_name: str | None = None
    num_rows: int = 0
    rows_at: int = 0
    flags: int = 0
    zx: Any = None  # a routed call's ZX program launch (ZX ROUTE), or None


def clear_plan_caches() -> None:
    """Empty every cache of the Blackwell launch planner: the launches, the plans and the chooser's memo tables (the
    native library and the programs of each state form, ``_v6_launch_builds``, stay)."""
    _V6_PLANS.clear()
    _V6_LAUNCHES.clear()
    _ZX_TABLES.clear()
    for fn in (
        v6_split_count,
        v6_split_bal_slot,
        _v6_decisions,
        _v6_cut_shape,
        _v6_cut_costs,
        _v6_cut_stats,
        _v6_cut_loads,
        _v6_cut_rows,
        _v6_cut_flags,
        _v6_head_rows,
    ):
        fn.cache_clear()


def _v6_native_path() -> Path | None:
    """The native chooser's source: the ``csrc`` of the tree this package runs from, else of the installed
    FlashInfer."""
    here = Path(__file__).resolve().parents[2] / "csrc" / V6_NATIVE_SOURCE
    if here.is_file():
        return here
    try:
        from flashinfer.jit import env as jit_env
    except ImportError:
        return None
    path = Path(jit_env.FLASHINFER_CSRC_DIR) / V6_NATIVE_SOURCE
    return path if path.is_file() else None


def _v6_native_module():
    """The loaded native chooser, or None when it cannot be built (then the Python chooser plans every call)."""
    if _V6_NATIVE:
        return _V6_NATIVE[0]
    module = None
    try:
        path = _v6_native_path()
        if path is None:
            raise RuntimeError(f"{V6_NATIVE_SOURCE} not found")
        from flashinfer.jit.core import gen_jit_spec

        digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        module = gen_jit_spec(f"cake_gdp_v6_plan_{digest}", [path]).build_and_load()
        if hasattr(module, "zx_mi_schedule"):
            for key, records in _zx_mi_schedule_records():
                module.zx_mi_schedule(key, records)
    except Exception as exc:  # noqa: BLE001 -- any build failure keeps the (slower, equal) Python chooser
        warnings.warn(
            f"the native Cake GDP prefill planner is not available ({type(exc).__name__}: {exc}); "
            "the Python chooser plans every call",
            RuntimeWarning,
            stacklevel=2,
        )
    _V6_NATIVE.append(module)
    return module


def _zx_mi_schedule_records():
    """The (key, records) of each ZX_MI_SCHEDULES class for the native ``zx_mi_schedule``: the key the class's 12 words,
    the arch's 6 rate words, the SM count, the first block count and the block count count (int64)."""
    out = []
    for (arch, H, least, most, ones, sm), (b0, n, parts) in ZX_MI_SCHEDULES.items():
        cls = next(
            c for c in ZX_CLASSES.get(arch, ()) if c[:4] == (H, least, most, ones) and c[11] & ZX_MI
        )
        key = struct.pack("<21q", *cls, *ZX_RATES[arch], ZX_MLOAD_MILLI, ZX_PUB_MILLI, sm, b0, n)
        out.append((key, zlib.decompress(base64.b85decode("".join(parts)))))
    return out


def _v6_native_param_parts(arch: str) -> tuple[bytes, bytes]:
    """The int64 parameter words of the native chooser around ``split_span_min`` (the layout of ``Param`` in its
    source), from this file's constants."""
    c = V6_PLAN_COSTS[arch]
    head = [
        *(c[k] for k in ("chunk", "warmup", "item", "decode", "fixed")),
        *(c[k] for k in ("block_chunk", "block_item", "block_decode", "block_fixed")),
        V6_PLAN_MARGIN_PERCENT,
        V6_PLAN_ROBUST_PERCENT,
        V6_PLAN_WARMUP_CAP,
        V6_NEAR_START_CHUNKS,
        SPLIT_MIN_CHUNKS,
        SPLIT_MAX,
        SPLIT_COST_CHUNK,
        SPLIT_COST_ITEM,
        SPLIT_BAL_MIN_SLOT,
        SPLIT_BAL_SLOTS.get(arch, 0),
        INFERENCE_ITEM_COST,
        INFERENCE_WARMUP_COST,
    ]
    tail = [len(V6_PLAN_SPLIT_SPECS)]
    for _name, floor, bal in V6_PLAN_SPLIT_SPECS:
        tail += [-1 if floor is None else floor, int(bal)]
    return array.array("q", head).tobytes(), array.array("q", tail).tobytes()


_V6_NATIVE_PARAM_PARTS = {arch: _v6_native_param_parts(arch) for arch in V6_PLAN_COSTS}
_V6_INT64 = struct.Struct("<q")


def _v6_native_params(arch: str, H: int) -> bytes:
    """The int64 parameter words of the native chooser for ``H`` heads on ``arch`` (the parts are computed once,
    at import, from this file's constants)."""
    head, tail = _V6_NATIVE_PARAM_PARTS[arch]
    return head + _V6_INT64.pack(split_span_min(H, arch)) + tail


@functools.lru_cache(maxsize=64)
def _v6_launch_builds(arch: str, state_dtype: str, pool: bool):
    """``(split -> program, flags, rows)`` of a state form: flags bit 0 / 1 = the split build reads CTA row offsets /
    the planned offsets (``csr`` / ``plan_guard``), bits 2 / 3 the same for the block build; ``rows`` the
    prefill-rows program of the state dtype and the ``num_householder`` values it builds (HYBRID ROWS), or None."""
    builds = v6_route_builds(arch, state_dtype, pool)
    flags = 0
    for split, shift in ((True, 0), (False, 2)):
        if split in builds:
            build = MODULES[builds[split]]["build"]
            flags |= (
                int(bool(build.get("csr"))) | 2 * int(bool(build.get("plan_guard")))
            ) << shift
    name = prefill_rows_module(arch, state_dtype)
    rows = None if name is None else (name, frozenset(prefill_rows_householders(arch)))
    return builds, flags, rows


def _v6_words(flags: int, plan: V6Plan, cu: Sequence[int]) -> list[int]:
    """``v6_item_words`` for the build flags of ``_v6_launch_builds``."""
    shift = 0 if plan.split else 2
    words = [int(w) for row in (plan.rows or ((0, 0, 0, 0),)) for w in row]
    if flags >> shift & 1:
        if plan.offsets is None:
            raise ValueError("the csr build runs a plan with row offsets")
        words.extend(int(o) for o in plan.offsets)
    if flags >> shift & 2:
        words.extend((len(cu) - 1, *(int(c) for c in cu)))
    return words


def v6_launch_of_plan(
    arch: str,
    plan: V6Plan,
    cu_seqlens: Sequence[int],
    *,
    state_dtype: str = "f32",
    pool: bool = False,
    record_cuts: bool = False,
) -> V6Launch:
    """The launch of a given ``plan`` (a candidate's, the plan of record) for the host offsets ``cu_seqlens``, on the
    program of a state form, with the cuts of record when ``record_cuts`` (V6_FLAG_RECORD_CUTS): what
    ``prefill_v6_launch`` returns for the chooser's plan and its cut rules."""

    builds, flags, _rows = _v6_launch_builds(arch, state_dtype, bool(pool))
    if plan.split not in builds:
        raise ValueError(
            f"no Blackwell prefill program on {arch} with split_items={plan.split} for that form"
        )
    words = array.array(
        "i", _v6_words(flags, plan, [int(c) for c in cu_seqlens])
    ).tobytes()
    return V6Launch(
        builds[plan.split],
        "given",
        plan.split,
        plan.grid,
        len(plan.rows),
        words,
        flags=V6_FLAG_RECORD_CUTS if record_cuts and plan.split else 0,
    )


# ctypes views of host memory by (address, bytes): ``_v6_offset_bytes`` reads a CPU tensor's offsets through the view
# of its memory (``raw``), without a foreign-function call or a NumPy array; at most _V6_HOST_VIEWS_MAX views are kept
# (a view holds no memory, only the address).
_V6_HOST_VIEWS: dict[tuple[int, int], Any] = {}
_V6_HOST_VIEWS_MAX = 64


def _v6_host_view(at: tuple[int, int]):
    # the oldest view out (pop: another thread may have taken it)
    if len(_V6_HOST_VIEWS) >= _V6_HOST_VIEWS_MAX:
        _V6_HOST_VIEWS.pop(next(iter(_V6_HOST_VIEWS), None), None)
    view = _V6_HOST_VIEWS[at] = (ctypes.c_char * at[1]).from_address(at[0])
    return view


def _v6_offset_bytes(cu_seqlens) -> tuple[bytes, int]:
    """The host offsets as (bytes, element width): a CPU int32 / int64 tensor as is, else int64."""
    if isinstance(cu_seqlens, torch.Tensor):
        if cu_seqlens.is_cpu and cu_seqlens.is_contiguous():
            at = (cu_seqlens.data_ptr(), cu_seqlens.nbytes)
            view = _V6_HOST_VIEWS.get(at)
            if view is None:
                view = _v6_host_view(at)
            return view.raw, cu_seqlens.itemsize
        return cu_seqlens.numpy().tobytes(), cu_seqlens.itemsize
    return array.array("q", cu_seqlens).tobytes(), 8


_V6_HYBRID_WORDS = struct.Struct("<7q")


def _v6_hybrid_params(arch: str) -> bytes:
    """The int64 hybrid words of the native chooser (``fixed``, ``row_head_milli``, the margin, the scenario
    margin, ``host``, ``row_heads``, ``share``), from HYBRID ROWS."""
    c = V6_HYBRID_COSTS[arch]
    return _V6_HYBRID_WORDS.pack(
        c["fixed"],
        c["row_head_milli"],
        V6_HYBRID_MARGIN_PERCENT,
        c["robust"],
        c["host"],
        c["row_heads"],
        c["share"],
    )


# ---- SLOW-GATE LAYOUT (sm_100a / sm_103a dense FP32 split launches) ----
# The plan chooser prices a cut's warm-up at a few chunks (the default gates saturate within a few), and a launch whose
# gates decay slowly pays the warm-up of each cut in full: with about 168 chunks of warm-up per cut (gates of
# ``exp(-softplus(x / 2 - 6))``) a CTA that holds two cut rows of a long sequence runs two warm-ups.  The slow-gate
# layout of a batch cuts each long sequence (more than V6_NEAR_START_CHUNKS chunks) into rows of one CTA each (H p rows
# in all, at most the SM count): a lead row ``[0, lead)`` and rows of a common span ``S`` from ``lead`` on, where
# ``lead = min(S + E2_W_SLOW, the cap)`` (the lead row has no warm-up, so it takes the chunks the others spend warming
# up) or ``lead = S`` (one span throughout).  Each layout is priced with the full warm-up ``min(W, cut)`` of every cut
# over the needs E2_NEEDS; the launch takes the one of the least worst regret.  The launch then holds two layouts of
# each long sequence in one table on the ``alt`` program: the plan's rows of a long sequence as kind ALT_FAST, the
# slow-gate rows as kind ALT_SLOW with the lead in their head words (one per CTA, on the CTAs of least load of the
# other rows), every other row as kind ALT_ANY; the device runs the slow-gate rows of a (sequence, head) iff its gates
# decay slower than the split threshold per ``wsw`` chunks (the log2 decay of its first min(wsw, 12) chunks against the
# threshold scaled to them, one scan batch), ``wsw`` the least need past which the slow-gate layout is modeled faster
# (at least E2_WSW_MIN).  A launch takes it iff the slow-gate layout is modeled
# E2_BAND_PERCENT faster than the plan at the need E2_W_SLOW (measured, a batch modeled less than about 15 % faster
# gains nothing under slow gates and pays the mode probe under fast ones).
# The WHOLE-SEQUENCE layout: a batch of one sequence of more than one token beside 1-token ones whose heads, length and
# 1-token count fall in a class of E2_WHOLE takes, before any layout search, one slow-gate row per head over the whole
# sequence (cut 0), on the CTAs of least load of the other rows, with the switch need E2_WHOLE_WSW.  In a sequence of at
# most V6_NEAR_START_CHUNKS chunks the plan's cuts warm up over at most SPLIT_WARMUP_WITHIN chunks, so past that need no
# cut of the plan saturates and its rows run the whole sequence on their own (measured: 12-14 % slower than one row per
# head under ``exp(-softplus(x / 2 - 6))`` gates at H 80 and 4096 tokens).  The classes are the measured ones: the
# layout's mode probe costs a launch with fast gates about 1 % at H 80 and 2-2.4 % at H 24, so H 24 keeps only the batch
# of eight 1-token sequences beside 4096 tokens, whose plan alone is no faster than cuDNN under those slow gates (one
# row per head: 7 % faster there, 1.6 % slower under ``exp(-softplus(x / 2 - 2))`` gates, measured on SM103a).
# ``E2_MODE``: "auto" (the dual table where the band applies), "off" (the plan alone), "force" (the slow-gate rows
# alone on the ``alt`` program with ``wsw`` 0, so they run whatever the gates: a measurement arm).
E2_MODE = "auto"
E2_W_SLOW = 168
E2_NEEDS = (128, 168, 192, 256)
E2_SW_NEEDS = (
    16,
    24,
    32,
    40,
    48,
    56,
    64,
    80,
    96,
    112,
    128,
    144,
    160,
    168,
    192,
    224,
    256,
)
E2_BAND_PERCENT = 15
E2_WSW_MIN = 48
E2_LAYOUTS_KEPT = 4
E2_KIND_SHIFT = 28
E2_LEAD_SHIFT = 16
E2_KIND_ANY, E2_KIND_FAST, E2_KIND_SLOW = 0, 1, 2
E2_ALT = "warm"
# (heads, length of the multi-token sequence, least and most 1-token sequences) of each whole-sequence class
E2_WHOLE = ((80, 4096, 0, 32), (24, 4096, 8, 8))
E2_WHOLE_WSW = 128


def _e2_whole(bt):
    """The sequence of the whole-sequence layout of the batch ``bt`` (one sequence of more than one token beside 1-token
    ones, in a class of E2_WHOLE), or None."""
    if bt.empty or len(bt.by_len) > 2:
        return None
    multi = [(length, seqs) for length, seqs in bt.by_len.items() if length != 1]
    if len(multi) != 1 or len(multi[0][1]) != 1:
        return None
    length, (q,) = multi[0]
    ones = len(bt.by_len.get(1, ()))
    for heads, whole_len, least, most in E2_WHOLE:
        if heads == bt.H and length == whole_len and least <= ones <= most:
            return q
    return None


def _e2_row_cost(c, chunks: int, cut: int, span: int, W: int) -> int:
    """The modeled cost of a slow-gate row under the warm-up need ``W``: its chunks, its item cost and, for a cut,
    a warm-up of ``min(W, cut)`` chunks (the near-start rule below the cap, the saturated warm-up past it)."""
    cost = (min(cut + span, chunks) - cut) * c["chunk"] + c["item"]
    if cut:
        cost += max(c["warmup"], min(W, cut) * c["chunk"])
    return cost


def _e2_cuts(chunks: int, S: int, lead: int) -> list[tuple[int, int]]:
    """The (cut, span) rows of one (sequence, head) of ``chunks`` chunks: ``[0, lead)`` then span ``S`` from ``lead``."""
    if lead >= chunks:
        return [(0, chunks)]
    return [(0, lead), *((cut, S) for cut in range(lead, chunks, S))]


def _e2_layouts(bt, long):
    """The candidate layouts ``(S, lead)`` of the long sequences ``long``: their rows at most the SM count, at most
    SPLIT_MAX rows per (sequence, head), every cut aligned, the lead within the cap; of each form (one span, a lead
    row) the E2_LAYOUTS_KEPT least spans (a longer span runs fewer rows of one CTA each)."""
    align = split_align(bt.n)
    cap = V6_NEAR_START_CHUNKS // align * align

    def up(x):
        return max(align, -(-x // align) * align)

    spans = set()
    for q in long:
        chunks = bt.chunks[q]
        for p in range(1, SPLIT_MAX + 1):
            spans.add(up(-(-chunks // p)))
            spans.add(up(-(-(chunks - E2_W_SLOW) // p)))
            if p > 1:
                spans.add(up(-(-(chunks - cap) // (p - 1))))
    out = {False: [], True: []}
    for S in sorted(spans):
        for lead in sorted({S, min(cap, S + E2_W_SLOW // align * align)}):
            kind = out[lead != S]
            if len(kind) >= E2_LAYOUTS_KEPT:
                continue
            ps = [len(_e2_cuts(bt.chunks[q], S, lead)) for q in long]
            if max(ps) <= SPLIT_MAX and bt.H * sum(ps) <= bt.sm:
                kind.append((S, lead))
    return out[False] + out[True]


def _e2_alt_rows(bt, long, S, lead):
    """The slow-gate rows of the long sequences at ``(S, lead)``: per sequence cut-major (seq, head, cut, span)."""
    rows = []
    for q in long:
        rows.extend(
            (q, head, cut, span)
            for cut, span in _e2_cuts(bt.chunks[q], S, lead)
            for head in range(bt.H)
        )
    return rows


def _e2_place(load0, alt_costs):
    """The CTA of each slow-gate row (``alt_costs``, its cost at E2_W_SLOW): the costliest row on the CTA of least
    load ``load0`` of the other rows (then index), one row per CTA."""
    ctas = sorted(range(len(load0)), key=lambda b: (load0[b], b))
    order = sorted(range(len(alt_costs)), key=lambda i: (-alt_costs[i], i))
    at = [0] * len(alt_costs)
    for i, b in zip(order, ctas, strict=False):
        at[i] = b
    return at


def _e2_alt_time(bt, load0, rows, at, W) -> int:
    """The modeled time of the slow-gate layout under the need ``W``: per CTA its other rows' load ``load0`` and its
    slow-gate row."""
    c = bt.costs
    loads = list(load0)
    for (q, _head, cut, span), b in zip(rows, at, strict=True):
        loads[b] += _e2_row_cost(c, bt.chunks[q], cut, span, W)
    return c["fixed"] + max(loads)


def _e2_apply(cu, H, n, sm, arch, total, grid, count, words, kflags):
    """The slow-gate launch of a split launch of the plan (``grid``, ``count`` rows, its item ``words`` with the csr
    offsets and the plan guard, its ``kflags``): ``(grid, rows, words, kflags)`` on the ``alt`` program, or None
    outside the band (see SLOW-GATE LAYOUT; E2_MODE "force": always, the slow-gate rows alone, ``wsw`` 0)."""
    bt = _V6Batch(cu, H, n, sm, arch, total)
    whole = _e2_whole(bt)
    if whole is None:
        long = [
            q for q, chunks in enumerate(bt.chunks) if chunks > V6_NEAR_START_CHUNKS
        ]
    else:
        long = [whole]
    if not long:
        return None
    w = array.array("i", words)
    rows = [tuple(w[4 * i : 4 * i + 4]) for i in range(count)]
    offsets = list(w[4 * count : 4 * count + grid + 1])
    guard = list(w[4 * count + grid + 1 :])
    plan = V6Plan(rows=tuple(rows), split=True, grid=grid, offsets=tuple(offsets))
    c = bt.costs
    longset = set(long)
    # the load of the rows of the other sequences (kind ALT_ANY) per CTA of the plan
    load0 = [0] * sm
    for b in range(grid):
        for row in rows[offsets[b] : offsets[b + 1]]:
            if row[0] not in longset:
                load0[b] += _v6_split_row_cost(
                    row, bt.chunks[row[0]], bt.lens[row[0]], n, c
                )
    force = E2_MODE == "force"
    if whole is not None:
        # the whole-sequence layout: one row per head, no search, no band
        S = bt.chunks[whole]
        alt = _e2_alt_rows(bt, long, S, S)
        at = _e2_place(load0, [0] * len(alt))
        wsw = 0 if force else E2_WHOLE_WSW
        return _e2_emit(
            rows, offsets, guard, longset, alt, at, S, S, wsw, force, grid, kflags
        )
    layouts = _e2_layouts(bt, long)
    if not layouts:
        return None
    cands = []
    for S, lead in layouts:
        alt = _e2_alt_rows(bt, long, S, lead)
        costs = [
            _e2_row_cost(c, bt.chunks[q], cut, span, E2_W_SLOW)
            for q, _h, cut, span in alt
        ]
        at = _e2_place(load0, costs)
        cands.append(
            (S, lead, alt, at, [_e2_alt_time(bt, load0, alt, at, W) for W in E2_NEEDS])
        )
    least = [min(cand[4][k] for cand in cands) for k in range(len(E2_NEEDS))]
    best = None
    for S, lead, alt, at, times in cands:
        worst = max(t * 1000 // m for t, m in zip(times, least, strict=True))
        key = (worst, -S, -lead)
        if best is None or key < best[0]:
            best = (key, S, lead, alt, at)
    _key, S, lead, alt, at = best
    wsw = 0
    if not force:
        record = bool(kflags & V6_FLAG_RECORD_CUTS)
        cut_map = _v6_cut_map(plan, bt)

        def faster(W, percent=0):
            t_plan = _v6_scenario_time(plan, bt, cut_map, W, near=not record)
            return _e2_alt_time(bt, load0, alt, at, W) * (100 + percent) <= 100 * t_plan

        if not faster(E2_W_SLOW, E2_BAND_PERCENT):
            return None
        # the least need from which the slow-gate layout is modeled faster (the models' gap only grows with the need:
        # the plan pays each warm-up past its few chunks at the cuts of a CTA's every row, the slow-gate layout once)
        lo, hi = 0, E2_SW_NEEDS.index(E2_W_SLOW)
        while lo < hi:
            mid = (lo + hi) // 2
            if faster(E2_SW_NEEDS[mid]):
                hi = mid
            else:
                lo = mid + 1
        wsw = max(E2_SW_NEEDS[lo], E2_WSW_MIN)
    return _e2_emit(
        rows, offsets, guard, longset, alt, at, S, lead, wsw, force, grid, kflags
    )


def _e2_emit(rows, offsets, guard, longset, alt, at, S, lead, wsw, force, grid, kflags):
    """The ``alt`` program's launch of a slow-gate layout: per CTA the plan's rows (those of the layout's sequences
    ``longset`` kind ALT_FAST, or dropped under "force"), then the slow-gate rows ``alt`` on their CTAs ``at``; the csr
    offsets, the plan guard and ``wsw``."""
    G2 = max(grid, 1, max(at) + 1)
    lists = [[] for _ in range(G2)]
    for b in range(grid):
        for row in rows[offsets[b] : offsets[b + 1]]:
            if row[0] in longset:
                if force:
                    continue
                row = (row[0], row[1] | E2_KIND_FAST << E2_KIND_SHIFT, row[2], row[3])
            lists[b].append(row)
    tag = E2_KIND_SLOW << E2_KIND_SHIFT | (lead if lead != S else 0) << E2_LEAD_SHIFT
    for row, b in zip(alt, at, strict=True):
        lists[b].append((row[0], row[1] | tag, row[2], row[3]))
    out_rows = [r for x in lists for r in x]
    out_offsets = [0, *itertools.accumulate(len(x) for x in lists)]
    out = [w for r in out_rows for w in r] + out_offsets + guard + [wsw]
    return G2, len(out_rows), array.array("i", out).tobytes(), kflags


def e2_alt_program(arch: str) -> str | None:
    """The ``alt`` program of the dense FP32 split launch on ``arch`` (SLOW-GATE LAYOUT), or None."""
    for name in ROUTES.get(arch, {}).get(PREFILL_ROUTE, ()):
        build = MODULES[name]["build"]
        if (
            MODULES[name]["body"] == V6_BODY
            and build.get("alt") == E2_ALT
            and build.get("split_items")
            and v6_state_form(name) == ("f32", False)
        ):
            return name
    return None


def _e2_native_params() -> bytes:
    """The int64 slow-gate words of the native slow-gate pass (``E2Param`` in its source), from this file's constants
    as they are now."""
    return array.array(
        "q",
        (
            E2_W_SLOW,
            E2_BAND_PERCENT,
            E2_WSW_MIN,
            E2_LAYOUTS_KEPT,
            E2_KIND_SHIFT,
            E2_LEAD_SHIFT,
            E2_KIND_FAST,
            E2_KIND_SLOW,
            len(E2_NEEDS),
            *E2_NEEDS,
            len(E2_SW_NEEDS),
            *E2_SW_NEEDS,
            E2_WHOLE_WSW,
            len(E2_WHOLE),
            *(k for c in E2_WHOLE for k in c),
        ),
    ).tobytes()


# the native slow-gate words (the parts are computed once, at import, from this file's constants, as
# ``_V6_NATIVE_PARAM_PARTS``) and the native flags of each E2_MODE: V6_NATIVE_E2 runs the slow-gate pass after the pick
# of a split launch (``v6_launch`` / ``v6_hybrid_launch`` read its words after the parameter words), V6_NATIVE_E2_FORCE
# is E2_MODE "force"; the result's split word bit 2 (V6_NATIVE_E2_TAKEN) is a slow-gate launch of the ``alt`` program.
V6_NATIVE_E2 = 32
V6_NATIVE_E2_FORCE = 64
V6_NATIVE_E2_TAKEN = 4
_E2_NATIVE_PARAMS = _e2_native_params()


def _v6_native_param_parts_e2(e2_params: bytes) -> dict[str, tuple[bytes, bytes]]:
    """The parts of ``_v6_native_params`` per arch with the slow-gate words ``e2_params`` after the tail, so a call
    of the slow-gate pass joins its parameter words in one concatenation."""
    return {
        arch: (head, tail + e2_params)
        for arch, (head, tail) in _V6_NATIVE_PARAM_PARTS.items()
    }


_V6_NATIVE_PARAM_PARTS_E2 = _v6_native_param_parts_e2(_E2_NATIVE_PARAMS)
_E2_NATIVE_FLAGS = {"auto": V6_NATIVE_E2, "force": V6_NATIVE_E2 | V6_NATIVE_E2_FORCE}


# ---- END SLOW-GATE LAYOUT ----


def prefill_v6_launch(
    cu_seqlens,
    *,
    num_heads: int,
    num_householder: int,
    sm_count: int,
    arch: str,
    total_tokens: int | None = None,
    state_dtype: str = "f32",
    pool: bool = False,
    hybrid: bool = False,
) -> V6Launch:
    """The launch of a call (see NATIVE PLAN CHOOSER): ``cu_seqlens`` the host offsets as a CPU int32 / int64 tensor
    or a sequence of integers, the state form as in ``selected_v6_module``.  ``hybrid``: the call may leave its
    one-token sequences to the prefill-rows program of its state form (HYBRID ROWS) when the form has one for
    ``num_householder``; the caller's options decide it, never the batch."""

    data, width = _v6_offset_bytes(cu_seqlens)
    key = (
        data,
        width,
        num_heads,
        num_householder,
        sm_count,
        arch,
        total_tokens,
        state_dtype,
        pool,
        hybrid,
    )
    launch = _V6_LAUNCHES.get(key)  # a hit with the arguments as given
    if launch is not None:
        _V6_LAUNCHES.move_to_end(key)
        return launch
    if total_tokens is None:
        total_tokens = int.from_bytes(data[-width:], "little", signed=True)
    H, n, sm, total = (
        int(num_heads),
        int(num_householder),
        int(sm_count),
        int(total_tokens),
    )
    key = (data, width, H, n, sm, arch, total, state_dtype, bool(pool), bool(hybrid))
    launch = _V6_LAUNCHES.lookup(key)
    if launch is not None:
        return launch
    if arch not in V6_ARCHES:
        raise ValueError(f"the Blackwell prefill plan covers {V6_ARCHES}, got {arch!r}")
    if sm <= 0:
        raise ValueError(f"sm_count must be positive, got {sm}")
    builds, flags, rows = _v6_launch_builds(arch, state_dtype, bool(pool))
    native = _v6_native_module()
    # the slow-gate layout of a dense FP32 split launch (SLOW-GATE LAYOUT): a pass of the native chooser (its flags
    # and words after the parameter words), else _e2_apply below
    alt_name = _E2_ALT_PROGRAMS.get(arch) if state_dtype == "f32" and not pool else None
    e2 = 0 if alt_name is None else _E2_NATIVE_FLAGS.get(E2_MODE, 0)
    # ZX ROUTE: a batch of a class takes neither the slow-gate pass nor hybrid rows (closed form, before any search)
    zx_hit = zx_out = None
    if (
        _ZX_ON
        and state_dtype == "f32"
        and not pool
        and len(data) // width - 2 <= _ZX_MAX_ONES.get(arch, -1)
    ):
        route, joint_fn = _zx_native_route(native)
        if joint_fn is not None:
            # the class, its ZX table and the C program's launch in one native call (bit for bit _zx_match,
            # zx_launch and v6_launch without the slow-gate pass), its item table the call's one table
            head, tail = _V6_NATIVE_PARAM_PARTS[arch]
            out = joint_fn(
                data,
                width,
                H,
                n,
                sm,
                total,
                head + _V6_INT64.pack(split_span_min(H, arch)) + tail,
                flags,
                _ZX_ROUTE_WORDS[arch],
                _ZX_RATE_WORDS[arch],
                ZX_TABLE_ALIGN_WORDS,
            )
            q, k = _ZX_ROUTE_HEAD.unpack_from(out)
            if q >= 0:
                cls = _ZX_ROUTE_CLASSES[arch][k]
                if len(out) > _ZX_ROUTE_HEAD.size:
                    launch = _zx_joint_launch(
                        out, arch, cls, q, key, data, width, H, sm, builds
                    )
                    if launch is not None:
                        _V6_LAUNCHES.put(key, launch, len(launch.words))
                        return launch
                zx_hit = (q, cls)
                zx_out = out[: _ZX_ROUTE_HEAD.size]  # the C program alone (no ZX table)
        elif route is not None:
            # the class and its ZX table in one native call (bit for bit _zx_match and zx_launch)
            zx_out = route(
                data, width, H, sm, total, _ZX_ROUTE_WORDS[arch], _ZX_RATE_WORDS[arch]
            )
            q, k = _ZX_ROUTE_HEAD.unpack_from(zx_out)
            if q >= 0:
                zx_hit = (q, _ZX_ROUTE_CLASSES[arch][k])
        else:
            zx_hit = _zx_match(data, width, H, arch, total)
        if zx_hit is not None:
            e2 = 0
    if native is not None:
        # ``_v6_native_params``, with the slow-gate words after them when the pass runs
        head, tail = (_V6_NATIVE_PARAM_PARTS_E2 if e2 else _V6_NATIVE_PARAM_PARTS)[arch]
        params = head + _V6_INT64.pack(split_span_min(H, arch)) + tail
    if hybrid and rows is not None and n in rows[1] and zx_hit is None:
        # HYBRID ROWS may take the call; without one-token rows it returns the whole batch's launch
        if native is not None:
            out = native.v6_hybrid_launch(
                data,
                width,
                H,
                n,
                sm,
                total,
                params,
                flags | e2,
                _v6_hybrid_params(arch),
            )
            cand, split, grid, count, nwords, ones = (
                _V6_NATIVE_HYBRID_HEADER.unpack_from(out)
            )
            name = V6_PLAN_CANDIDATES[cand] if cand >= 0 else None
            words = out[4 * V6_NATIVE_HYBRID_HEAD :]
        else:
            name, split, grid, count, nwords, ones, words = _v6_hybrid_words(
                data, width, flags, H, n, sm, arch, total
            )
        # the split word's bit 1: the prefill launch takes the cuts of record (CUT RULES OF A LAUNCH)
        split, kflags, taken = _V6_SPLIT_WORD[split]
        if ones:
            launch = _v6_hybrid_launch(
                arch,
                sm,
                state_dtype,
                builds,
                rows[0],
                name,
                split,
                grid,
                count,
                words,
                ones,
                nwords,
                kflags,
            )
            _V6_LAUNCHES.put(key, launch, len(words))
            return launch
        candidate = name
    elif native is not None:
        out = native.v6_launch(data, width, H, n, sm, total, params, flags | e2)
        cand, split, grid, count, _words = _V6_NATIVE_HEADER.unpack_from(out)
        candidate, words = V6_PLAN_CANDIDATES[cand], out[4 * V6_NATIVE_HEAD :]
        split, kflags, taken = _V6_SPLIT_WORD[split]
    else:
        cu = array.array("q" if width == 8 else "i", data).tolist()
        candidate, plan = _v6_reference(tuple(cu), H, n, sm, arch, total)
        split, grid, count = plan.split, plan.grid, len(plan.rows)
        words = array.array("i", _v6_words(flags, plan, cu)).tobytes()
        kflags = (
            V6_FLAG_RECORD_CUTS
            if _v6_record_cuts(plan, _V6Batch(tuple(cu), H, n, sm, arch, total))
            else 0
        )
        taken = False
    if native is None and split and e2:
        cu = array.array("q" if width == 8 else "i", data).tolist()
        slow = _e2_apply(tuple(cu), H, n, sm, arch, total, grid, count, words, kflags)
        if slow is not None:
            grid, count, words, kflags = slow
            taken = True
    _v6_check_grid(grid, sm)
    if split not in builds:
        raise ValueError(
            f"no Blackwell prefill program on {arch} with split_items={split}, state_dtype={state_dtype!r} and "
            f"pool={bool(pool)}; the route ships the forms {sorted(v6_state_forms(arch))}"
        )
    program = builds[split]
    if taken:
        program = alt_name
        candidate = candidate + ("/e2f" if e2 & V6_NATIVE_E2_FORCE else "/e2")
    zx = None
    # the routed call's C program: the plan's program built with the grid dependency wait (pdl_wait)
    twin = _ZX_C_PROGRAMS.get(program) if zx_hit is not None and not taken else None
    if twin is not None:
        q, cls = zx_hit
        if zx_out is not None:
            if len(zx_out) > _ZX_ROUTE_HEAD.size:
                zx = _zx_routed(
                    _ZX_PROGRAMS[arch][_zx_key(cls)],
                    H,
                    q,
                    zx_out,
                    data,
                    width,
                    words,
                    ("zx", *key, cls),
                )
        else:
            zx = zx_launch(arch, H, sm, q, data, width, total, cls)
            if zx is not None:
                at = (
                    -(-len(zx.words) // (4 * ZX_TABLE_ALIGN_WORDS))
                    * ZX_TABLE_ALIGN_WORDS
                )
                zx = zx._replace(
                    joint=zx.words + bytes(4 * at - len(zx.words)) + bytes(words),
                    at=at,
                    ident=("zx", *key, cls),
                )
        if zx is not None:
            program = twin
            candidate = candidate + "/zx"
    # every field positional (rows_name, num_rows, rows_at, flags): the uncached call's cheapest form
    launch = V6Launch(
        program, candidate, split, grid, count, words, None, 0, 0, kflags, zx
    )
    _V6_LAUNCHES.put(key, launch, len(words))
    return launch


def _v6_hybrid_words(data, width, flags, H, n, sm, arch, total):
    """What the native ``v6_hybrid_launch`` returns, from the Python reference (``_v6_hybrid_reference``):
    ``(candidate of the prefill launch or None, split, grid, rows, item words, one-token rows, item table)``, the
    split word's bit 1 the prefill launch's cut rules (``_v6_record_cuts``)."""
    cu = array.array("q" if width == 8 else "i", data).tolist()
    candidate, plan, picked = _v6_hybrid_reference(tuple(cu), H, n, sm, arch, total)
    items = [] if plan is None else _v6_words(flags, plan, cu)
    words = array.array("i", (*items, *picked, *(cu[s] for s in picked))).tobytes()
    if plan is None:
        return None, False, 0, 0, 0, len(picked), words
    name = candidate.partition("/")[2] if picked else candidate
    # the plan's rows name the call's sequences: its cut rules over the whole batch are those over the other
    # sequences (the one-token rows have no cut)
    record = _v6_record_cuts(plan, _V6Batch(tuple(cu), H, n, sm, arch, total))
    split = int(plan.split) | (2 if record else 0)
    return name, split, plan.grid, len(plan.rows), len(items), len(picked), words


def _v6_hybrid_launch(
    arch,
    sm,
    state_dtype,
    builds,
    rows_name,
    name,
    split,
    grid,
    count,
    words,
    ones,
    nwords,
    kflags,
):
    """The HYBRID ROWS launch of a call the rule gives to the prefill-rows program ``rows_name``
    (``prefill_v6_launch(hybrid=True)``): ``name`` the candidate of its prefill launch (None without one, grid 0),
    ``words`` the call's item table: the prefill launch's ``nwords`` item words, then the tables of its ``ones``
    one-token sequences; ``kflags`` the prefill launch's cut rules (V6_FLAG_RECORD_CUTS)."""
    if grid:
        _v6_check_grid(grid, sm)
        if split not in builds:
            raise ValueError(
                f"no Blackwell prefill program on {arch} with split_items={split}, state_dtype={state_dtype!r}; the "
                f"route ships the forms {sorted(v6_state_forms(arch))}"
            )
    return V6Launch(
        builds[split] if grid else "",
        V6_HYBRID if name is None else f"{V6_HYBRID}/{name}",
        split,
        grid,
        count,
        words,
        rows_name,
        ones,
        nwords,
        kflags,
    )


# The launcher of a hybrid call (``run_hybrid``) per (prefill-rows program, prefill program or None, arch): the native
# pair of the two programs' entries and the call's arguments the pair reads.  Like the loaded libraries, kept for the
# process (a few programs).
_V6_HYBRID_PAIRS: dict[tuple[str, str | None, str], tuple[Any, tuple[str, ...]]] = {}
# the prefill-rows program's row tables (views of the item table)
V6_ROW_SEQ, V6_ROW_TOK = "row_seq", "row_tok"


def _v6_hybrid_pair(rows_name: str, prefill_name: str | None, arch: str):
    """``(pair, names)``: the native launcher of the prefill-rows program, then the prefill program (when named), and
    the logical names of the arguments it takes after ``rows_at`` and ``num_rows`` (a grid of the prefill-rows
    launch is ``@rows_grid``, of the prefill launch ``@prefill_grid``, any other grid size 1 ``@one``; the
    prefill-rows program's states are ``@rows_initial_state`` / ``@rows_output_state``)."""
    key = (rows_name, prefill_name, arch)
    found = _V6_HYBRID_PAIRS.get(key)
    if found is not None:
        return found
    native = _v6_native_module()
    if native is None:
        raise RuntimeError(
            "the hybrid launch needs the native Cake GDP prefill planner"
        )
    names: list[str] = ["items"]
    maps: list[bytes | None] = []
    for name, grid in ((rows_name, "@rows_grid"), (prefill_name, "@prefill_grid")):
        if name is None:
            maps.append(None)
            continue
        record = MODULES[name]
        rule = record["grid_rule"]
        if name == rows_name and not (
            rule["kind"] == "state_heads"
            and int(rule.get("heads_per_cta", 1)) == 1
            and rule["ctas_per_state"] == 1
        ):
            raise ValueError(
                f"the prefill-rows program {name} runs one CTA per (row, head), not {rule!r}"
            )
        codes = [
            2
        ]  # the argument holding the item table (``items``: position 2, after rows_at and num_rows)
        for kind, param in record["arg_plan"]:
            if kind == "grid":
                logical = grid if param == "grid_x" else "@one"
            else:
                logical = record["logical"][param]
                if name == rows_name and logical in (V6_ROW_SEQ, V6_ROW_TOK):
                    codes.append(-1 if logical == V6_ROW_SEQ else -2)
                    continue
                if name == rows_name and logical in ("initial_state", "output_state"):
                    logical = f"@rows_{logical}"
            if logical not in names:
                names.append(logical)
            codes.append(2 + names.index(logical))
        maps.append(array.array("i", codes).tobytes())
    fn = getattr(load(rows_name, arch), MODULES[rows_name]["ffi_entry"])
    # without a prefill program the pair runs the prefill-rows launch alone (an empty second map)
    second = (
        fn
        if prefill_name is None
        else getattr(load(prefill_name, arch), MODULES[prefill_name]["ffi_entry"])
    )
    pair = native.v6_hybrid_pair(fn, maps[0], second, maps[1] or b"")
    found = _V6_HYBRID_PAIRS[key] = (pair, tuple(names))
    return found


def run_hybrid(
    launch: V6Launch, values: dict[str, Any], *, heads: int, arch: str
) -> None:
    """The two launches of a hybrid call in one native call on the current torch stream: the prefill-rows program
    over ``launch.num_rows`` one-token rows of ``heads`` heads (its row tables the words of ``values["items"]`` from
    ``launch.rows_at``), then the prefill program ``launch.name`` when the launch has a grid.  ``values`` as for
    ``run_module`` of either program, with ``@rows_initial_state`` / ``@rows_output_state`` the prefill-rows
    program's states."""
    pair, names = _v6_hybrid_pair(
        launch.rows_name, launch.name if launch.grid else None, arch
    )
    values["@rows_grid"] = launch.num_rows * heads
    values["@prefill_grid"] = launch.grid
    values["@one"] = 1
    with tvm_ffi.use_torch_stream():
        pair(launch.rows_at, launch.num_rows, *[values[name] for name in names])


# ZX ROUTE: per (C program, ZX program, arch) the native launcher of a routed call's three launches (the probe, the C
# program, the ZX program) in one host call and the logical names of the arguments it takes after the probe's, or None
# without the native chooser or the probe.  Like the loaded libraries, kept for the process (a few programs).
_V6_ZX_LAUNCHERS: dict[tuple[str, str, str], tuple[Any, tuple[str, ...]] | None] = {}
ZX_PROBE_ARGS = 19  # the probe entry's arguments (``_zx_probe.zx_probe``), the launcher's first ones
# per program of a routed call (the C program, the ZX program): the names of the values of its own launch
_ZX_LAUNCH_OWN = tuple(
    {
        **{
            k: f"@{p}_{v}"
            for k, v in (
                ("items", "items"),
                ("tensormap_workspace", "tmap"),
                ("num_items", "num_items"),
                ("flags", "flags"),
                ("split_workspace", "split"),
            )
        },
        "@grid": f"@{p}_grid",
    }
    for p in ("c", "zx")
)


def v6_zx_launcher(c_name: str, zx_name: str, arch: str, probe: Any):
    """``(launcher, names)``: the native launcher of a routed call of the C program ``c_name`` and the ZX program
    ``zx_name`` on ``arch`` (``probe``: the probe's entry), a function of the probe's ``ZX_PROBE_ARGS`` arguments
    then the values of ``names``: the logical names of both programs' arguments, each program's own launch values
    ``@c_*`` / ``@zx_*`` (items, tmap, num_items, flags, split, grid) and ``@one`` (a grid size 1).  None without
    the native chooser or the probe (the caller launches the three itself)."""
    key = (c_name, zx_name, arch)
    found = _V6_ZX_LAUNCHERS.get(key, _V6_ZX_LAUNCHERS)
    if found is not _V6_ZX_LAUNCHERS:
        return found
    native = _v6_native_module()
    make = getattr(native, "v6_zx_launcher", None) if native is not None else None
    if make is None or probe is None:
        _V6_ZX_LAUNCHERS[key] = None
        return None
    names: list[str] = []
    maps: list[bytes] = []
    for name, own in zip((c_name, zx_name), _ZX_LAUNCH_OWN, strict=True):
        record = MODULES[name]
        if record["grid_rule"]["kind"] != "tiles":
            raise ValueError(
                f"a routed program runs persistent tiles, not {record['grid_rule']!r}"
            )
        codes = [0]  # no row table
        for kind, param in record["arg_plan"]:
            if kind == "grid":
                logical = own["@grid"] if param == "grid_x" else "@one"
            else:
                logical = record["logical"][param]
                logical = own.get(logical, logical)
            if logical not in names:
                names.append(logical)
            codes.append(ZX_PROBE_ARGS + names.index(logical))
        maps.append(array.array("i", codes).tobytes())
    launcher = make(
        probe,
        array.array("i", [0, *range(ZX_PROBE_ARGS)]).tobytes(),
        _entry(c_name, arch),
        maps[0],
        _entry(zx_name, arch),
        maps[1],
    )
    found = _V6_ZX_LAUNCHERS[key] = (launcher, tuple(names))
    return found


def run_zx_launcher(
    launcher: Any,
    names: tuple[str, ...],
    probe_args: Sequence[Any],
    values: dict[str, Any],
    *,
    device_index: int,
    stream: int,
) -> None:
    """The three launches of a routed call (``v6_zx_launcher``) on the raw CUDA stream ``stream`` of device
    ``device_index``: the probe with ``probe_args``, then the C program and the ZX program with ``values``."""
    with tvm_ffi.use_raw_stream(ffi_cuda_device(device_index), stream):
        launcher(*probe_args, *[values[name] for name in names])


# ---- END NATIVE PLAN CHOOSER ----


def v6_item_words(
    arch: str, plan: V6Plan, cu_seqlens: Sequence[int]
) -> tuple[int, ...]:
    """The int32 words of the ``items`` formal of the program ``plan`` selects on ``arch``: the rows (4 words each;
    one zero row when there is none), then the CTAs' row offsets (a ``csr`` build), then the planned sequence count
    ``N`` and the ``N + 1`` host offsets ``cu_seqlens`` the plan was made from (a ``plan_guard`` build).  The guarded
    program compares those with the device offsets and, when they differ, runs no item and writes NaN to
    ``o[0, 0, :2]`` (one 32-bit word) and, when it stores one, to final state ``[0, 0, 0, 0]``: a batch changed
    after the plan fails loudly."""

    build = MODULES[selected_v6_module(arch, plan)]["build"]
    words = [int(w) for row in (plan.rows or ((0, 0, 0, 0),)) for w in row]
    if build.get("csr"):
        if plan.offsets is None:
            raise ValueError("the csr build runs a plan with row offsets")
        words.extend(int(o) for o in plan.offsets)
    if build.get("plan_guard"):
        cu = [int(c) for c in cu_seqlens]
        words.extend((len(cu) - 1, *cu))
    return tuple(words)


def v6_state_form(name: str) -> tuple[str, bool]:
    """The state form of the Blackwell prefill program ``name``: its state dtype (``"f32"``, ``"bf16"`` or
    ``"f16"``) and whether it addresses slot pools."""

    build = MODULES[name]["build"]
    return str(build.get("state_dtype", "f32")), bool(
        build.get("use_state_indices", False)
    )


# The Blackwell prefill programs of an arch: their names in route order, their state forms and their householder
# counts.  Functions of ROUTES and MODULES, which never change, so each call reads them here instead of walking the
# route; the entry of an arch is derived again when ROUTES is another object (a test that replaces the table).
_V6_ROUTE_INFO: dict[
    str, tuple[Any, tuple[str, ...], frozenset[tuple[str, bool]], frozenset[int]]
] = {}


def _v6_route_info(
    arch: str,
) -> tuple[Any, tuple[str, ...], frozenset[tuple[str, bool]], frozenset[int]]:
    info = _V6_ROUTE_INFO.get(arch)
    if info is not None and info[0] is ROUTES:
        return info
    names = []
    for name in ROUTES.get(arch, {}).get(PREFILL_ROUTE, ()):
        record = MODULES[name]
        if record["body"] != V6_BODY:
            continue
        rule = record["select_rule"]
        if not isinstance(rule, dict) or rule.get("kind") != V6_SELECT_KIND:
            raise ValueError(
                f"not a Cake GDP Blackwell prefill selection rule: {rule!r}"
            )
        names.append(name)
    info = (
        ROUTES,
        tuple(names),
        frozenset(v6_state_form(name) for name in names),
        frozenset(int(MODULES[name]["build"]["householders"]) for name in names),
    )
    _V6_ROUTE_INFO[arch] = info
    return info


def _v6_route_names(arch: str) -> tuple[str, ...]:
    return _v6_route_info(arch)[1]


def v6_route_builds(
    arch: str, state_dtype: str = "f32", pool: bool = False
) -> dict[bool, str]:
    """``split_items -> program`` of the Blackwell prefill body on ``arch`` for one state form: the programs whose
    build stores ``state_dtype`` (``"f32"``, ``"bf16"`` or ``"f16"``) and addresses slot pools when ``pool``."""

    builds: dict[bool, str] = {}
    for name in _v6_route_names(arch):
        if v6_state_form(name) != (state_dtype, bool(pool)):
            continue
        if MODULES[name]["build"].get("alt", "none") != "none":
            continue  # the dual-layout program (SLOW-GATE LAYOUT), launched by prefill_v6_launch only
        if MODULES[name]["build"].get("zi", "none") != "none":
            continue  # a routed ZX program (ZX ROUTE), launched beside the plan's program only
        split = bool(MODULES[name]["select_rule"]["split_items"])
        if split in builds:
            raise ValueError(
                f"two Blackwell prefill programs on {arch} with split_items={split}, "
                f"state_dtype={state_dtype!r} and pool={bool(pool)}"
            )
        builds[split] = name
    return builds


def v6_state_forms(arch: str) -> frozenset[tuple[str, bool]]:
    """The state forms ``(state_dtype, pool)`` the Blackwell prefill programs of ``arch`` ship."""

    return _v6_route_info(arch)[2]


# the ``alt`` program per arch (SLOW-GATE LAYOUT): a constant of the route tables
_E2_ALT_PROGRAMS = {arch: e2_alt_program(arch) for arch in V6_ARCHES}


# ---- ZX ROUTE (sm_100a / sm_103a dense FP32 calls of one long slow-gate-prone sequence) ----
# A call of one multi-token sequence q beside 1-token ones whose heads, length and 1-token count fall in a ZX_CLASSES
# class of its arch launches three programs in one host call, each choice made on the device for this call alone:
# the probe (cake_gdp_zx_probe.cu: one CTA reads q's gates over ZX_PROBE_WINDOWS windows of ZX_PROBE_CHUNKS chunks
# spread evenly over q, for four heads w H / 4, and decides the mode: slow only when no probed (window, head) pair's
# log2 decay reaches the threshold scaled to the window, so a sequence with a fast part anywhere probed takes the C
# program), the plan's C program (the plan's pick without the slow-gate pass or hybrid rows, unchanged; its item table
# is the probe's copy, which on a slow call gives every CTA an empty item list: it runs no item and writes nothing;
# the stale-plan guard reads the copy's planned offsets as the plan's), then the ZX program (the exact [Z|I] split of
# q on the block build, zi exact: seg0 rows, ZI segment items, the tcgen05 chain and correction tail), which returns
# at once on a fast call (its mode word after the grid's tensormap slots). Both programs are exact for any gates; the
# mode only picks the faster one, from the call's own gates (no state across calls, no early stop of either program).
# The route is closed-form: no slow-gate search runs for a class batch. A call whose output state shares memory with
# its initial state is not routed (a stale plan's marker of the C program would reach the ZX program's initial state).
# The route is on unless FLASHINFER_CAKE_GDP_ZX_ROUTE is "0" when the registry loads (``set_zx_route`` switches it).
ZX_ROUTE_ENV = "FLASHINFER_CAKE_GDP_ZX_ROUTE"  # "0": no call is routed; otherwise calls of a class are
ZX_PROBE_CHUNKS = 3  # one probe window (chunks of 64 rows of n tokens)
ZX_PROBE_WINDOWS = 8  # windows per call, spread evenly from q's first token to its last
ZX_PROBE_WSW = 48  # the window the threshold is scaled from (chunks)
# the threshold: the inference split builds' (INFERENCE_SPLIT_THR log2, fixed point 65536) scaled by the window
_ZX_THR_Q = round(-14.43 * 65536)
ZX_PROBE_BOUND = _ZX_THR_Q - (
    0 - (0 - _ZX_THR_Q) * (ZX_PROBE_WSW - ZX_PROBE_CHUNKS) // ZX_PROBE_WSW
)
# the correction tile schedules of a class: round robin over the CTAs without a chain role (rr), the list schedule in
# segment order (ls: X_p ready p sigma after the chain starts) and the list schedule over the staggered layout's model
# (sg: tiles in readiness order)
ZX_SCHED_RR, ZX_SCHED_LS, ZX_SCHED_SG = 0, 1, 2
# the multi-item layout flag of a class's run word (``_zx_table_mi``): a call of one sequence (no 1-token rows) spreads
# it over every SM: K = SM - H ZI CTAs give each unit m = K // H single ZI segments, and the D = K - H m CTAs left run
# two ZI rows each (rows c and grid + c), the units' remaining blocks filled around them in unit order
ZX_MI = 256
ZX_MI_MIN_SPAN = 4  # the least blocks of a multi-item layout's ZI segment
ZX_MI_PHI = 0.45  # the model's share of a double CTA's second row before its first row is done (pass 0 of both first)
ZX_MI_BRACKET = 32.0  # the end time search's bracket (us) below the end time of the layout without double CTAs
ZX_MI_BISECT = 16  # its bisection steps (the end time within 32 / 2^16 us)
# the multi-item end time of each block count of a ZX_MI class at one SM count, (arch, heads, least / most length,
# least 1-token count, SM count) -> (first block count, end times): ``_zx_mi_end`` of the class, kept here so that a
# call reads its end time instead of searching it (a call of another SM count searches; test_cake_gdp_zx_route checks
# every entry against the search)
ZX_MI_ENDS: dict[tuple, tuple[int, tuple[float, ...]]] = {
    ('sm_100a', 10, 24577, 32768, 0, 148): (385, (
        282.0674415808575, 282.7052102172885, 283.34297885371944, 283.98074749015035,
        284.6190044078313, 285.2567730442623, 285.8945416806932, 286.53231031712414,
        287.17007895355505, 287.808335871236, 288.446104507667, 289.0838731440979,
        289.72164178052884, 290.3594104169598, 290.9976673346407, 291.6354359710717,
        292.27320460750263, 292.91097324393354, 293.5487418803645, 294.1869987980454,
        294.82476743447637, 295.46253607090733, 296.10030470733824, 296.7380733437692,
        297.37584198020016, 298.01409889788107, 298.65186753431203, 299.28963617074294,
        299.9274048071739, 300.56517344360486, 301.20343036128577, 301.84119899771673,
        302.4789676341477, 303.1167362705786, 303.75450490700956, 304.3927618246905,
        305.03053046112143, 305.6682990975524, 306.3060677339833, 306.94383637041426,
        307.5820932880952, 308.2198619245261, 308.8576305609571, 309.49539919738805,
        310.13316783381896, 310.7714247514999, 311.4091933879308, 312.0469620243618,
        312.68473066079275, 313.32249929722366, 313.9607562149046, 314.5985248513356,
        315.2362934877665, 315.87406212419745, 316.5118307606284, 317.1500876783093,
        317.7878563147403, 318.4256249511712, 319.06339358760215, 319.7011622240331,
        320.339419141714, 320.977187778145, 321.61495641457594, 322.25272505100685,
        322.8904936874378, 323.5282623238688, 324.1665192415497, 324.80428787798064,
        325.44205651441155, 326.0798251508425, 326.7175937872735, 327.3558507049544,
        327.99361934138534, 328.6313879778163, 329.2691566142472, 329.90692525067817,
        330.54518216835913, 331.1829508047901, 331.82071944122094, 332.4584880776519,
        333.0962567140828, 333.7345136317638, 334.37228226819474, 335.01005090462576,
        335.64781954105666, 336.2855881774876, 336.92384509516853, 337.5616137315995,
        338.19938236803046, 338.83715100446136, 339.4749196408923, 340.1131765585733,
        340.7509451950042, 341.38871383143515, 342.02648246786606, 342.664251104297,
        343.302508021978, 343.9402766584089, 344.57804529483985, 345.2158139312708,
        345.8535825677017, 346.4918394853827, 347.12960812181365, 347.76737675824455,
        348.4051453946755, 349.0429140311064, 349.6806826675374, 350.31893958521835,
        350.95670822164925, 351.5944768580802, 352.2322454945112, 352.8700141309421,
        353.50827104862304, 354.146039685054, 354.7838083214849, 355.4215769579159,
        356.0593455943468, 356.69760251202774, 357.3353711484587, 357.9731397848896,
        358.6109084213206, 359.24867705775154, 359.88693397543244, 360.5247026118634,
        361.1624712482943, 361.8002398847253, 362.43800852115623, 363.07626543883714,
    )),
}
# the multi-item list schedules of the ZX_MI_ENDS classes, (arch, heads, least / most length, least 1-token count, SM
# count) -> (first block count, block counts, zlib + base85 records): per block count the ZI segments' readiness order
# (flat segment numbers) and each tile group's CTA of ``_zx_table_mi``'s schedule, [u16 order length, u16 groups, order
# bytes, CTA bytes]. The native planner reads them (``zx_mi_schedule``, given once when it loads) instead of running the
# model, the sort and the schedule; ``_zx_table_mi`` computes them (test_cake_gdp_zx_route checks every block count)
ZX_MI_SCHEDULES: dict[tuple, tuple[int, int, str]] = {
    ('sm_100a', 10, 24577, 32768, 0, 148): (385, 128, (
        "c-ri}NmN})w*H4CB>GNC4<be1N%V~}=^JIz3z0?NsEQsz3AkK3iN4FEhfBTp>eXB8Kk&#SFAuyt@bbXR0}nj**kg}9_P~3`x8vS("
        "4i^cKGNsJatSZHg?|0+G`R<N55#Mom?A*H({5Yrb#lV}jlaSn3>v!X;TBlDR=KXc!UPATDnX_;5|F-FwSkpFp9$GNCbw8>0Cz~Uz"
        "aA-Su?!oiFT!a@5@1)qherW$kMDfUO>b&=l9sd^jY;-Se!KbeC-=n@8`#F8lx4!E?qQ4*iC1c62q5GdPB@_FZ%l?f${~25Q`rygi"
        "fTrGmJt~_#eEKf1x$nQ?%BPO9R=j<D{rm$0gMvfiO9od$!@?sH5|fg%vU76tO3TVC>gpRB+dDeDhK5H*r)OqubE|9X8~X=`N9NCk"
        "+~R{uFDb9fJ4Ag}ebn&DOCL0TE;1@QCN?ECEj=T@ps=X8vZ}hKwyC-0MQe9YZ(sk|_{8f;`~1S<(&pCo&hGKa>Dl=oRq0V&=CkK7"
        "+Xh}uE$=xlyhG9}Tl(jBJnr1R=Xw8uSLpRHo-MlrF>wF`6o3H3-LRzWyt=L-+X0aPggN{|N@CLsYg>Bz?ejak9(PPMfB}mMg-F_#"
        "X@CF)BmgmS0K-J#m6V*FS3w-Za|cI?1R#F?AtfuZY3YSkEv>!%ukG{Ox^Dmj7U>tDfaKvf-#-5C`yYP%=`Vl%+uL_P|MKWr+Z3Zo"
        "Cp~%k_cx#eoLnognb7WgB|6zg=GG35zWs~v5gzq=$l!{DoPmsiY~fDji<6M}+*i}<cdJ@YA137eb!OvU^~<ww67&ByyXjfeM%TPx"
        "(6)8I_9sVJa^cY2wsMA)qG9`va)#96k@;Qa3~A3s7xt7hq<=TI__K0`jPJ*neo@YlSu(M_ubkmY>Fc)#${C)PO};x+&X83;wPLu#"
        "xvS!xcXx?lB)R^kYtT8WR`jqsy5$G6%X|$VRiAWz@aA`kx6hwV$?OT6r@jG0w*4ccC%B`?oVqRtFqncaA}9a>hJ(X9p-I`LW$lmR"
        "fWZ{e8C5UF7B-Jh{Q?GuY;$z0djJPCfN`-55R8chC?Ej{IM5ruzyO7G#GU)02}#){P7Z|;MI6;Hy2oBGY;GTW`vrsy4pG+~fCexo"
        "7D9PGFm=Ih@Z_oXgTKFFM~DO;@Jw`oGqC~92DCf(?uW(;TL-~`?cw)-r~c0<sH$#y(MN!bMCkDN<z8^kz}n+CTrb2=bFGjt!*xR9"
        "EY}E0Hm(oYHInDJK48~Kv2%UEu8}&=^#Qv^+5*=H>>BBdTpzG&WGr!gz^;+G%=H1g#*?>PAFyjYeaH0yyGGUuI|h3Ny9E2gRnFl0"
        "@5Wo*oiluz&wXgTzOP*xLaJ#sps9V=z4hBE_4$=FxKp#QoxD#FdXT$P&Fle?hB67K6*u?w`vsJgL;bQdFvTnT!rHb41RTHsg?wlC"
        "5J#E<5MTg8bVhM?b9Z0AuU|kZFx*qLy`p|w+uk`b`9WnBFiaFzK<poRMq~rT#Gx>vn4_k-yO;YTu(Z6c>$MXGEKaM;Y<sn5UsxrU"
        ";}fn8xGsn^G1WGyaS(LJGdLtH;!#{ea`rQ#dQMct`m&ACdOTFSTt<Y3Q`bI<PfW^u@|4@pFTUfcKF=SHjE;@__Hjb8YW+!eK_Ncp"
        "kI%)#^5;?=9w$;axZHug01m-k0GD7dNV2gHpk`nnK+V8DfSQ4Q05t>q0BQ#I0n`la1E?9;3s5t#BcNtrUqH=Zb_bbJPzOo@O4kSF"
        "r_@>0(ZAhaNAOTq9h%3NtAfXJBi~b9d=roI&zrhOH~2O=;v4k$-hS+(xQxu=XSL61?DY@4nw(l%-rYNQTnr``)O1g5oEYx7_i|*a"
        "qTGpMA^`|EfB_0XoSu1jWz`L@F$qA79D#!osRb1^E!|@iiyJ4W&bpjnzycH_Np0Jt11vxRi3tQ8z>vN;^SJMolvP(hJiQMRfH*mV"
        "1|y<U^9rg7rFU#%e(?w}V3B?S3P=tPA7$3QY@6H#3a(EiNB~j;5OByfAq-D&Gz?GA?xUhWHSzEpt}K53MbiO}*}MaTLL#DKh_0x*"
        "S>e5&-vXcX74UG)W<dA!?Oz^c78BvCN#zmF3WD7MKEdt)pI~=@Pq0IvqF{$WMZpe%ih>;i6$Lv4DhhT8R21wGs3_PWP*Jc$prT-h"
        "Kt;h0k+nkIMq|m_KOjULmOGh#M)2Qd3=Ya5T#>usBmes5_s<`>{j0ozbzg6u26xUL80^7-QQW^9@L?2?00bPsFi{-dPbg6wzyJjx"
        "LLyR&ntET`H+N3`g4;W1_CW&}?NxEbFZ-8w143LTP*4aKpqNMi0uJd7U>x4NAD>WC8v6(wz>vO(NKP#*YHIEsrTN0n38B=r56`SA"
        "7_dmU5K8UK{;6eez<@=%1t=hqE&+&%WBu?hb0n6Q>Dt2O2?Pc%xkmoH`VbMrY!%Hdz2q?qn_DNRzKqv7V^e%`;ehw};V%S8o;S67"
        "L5O_$fCxf|$C>g7wfey8lDzi7tCGC(z-yAc?m+(V_>Ee3Ab*IT)+>?;GkQfbaaONLCfW3gWb&L|kxa4c70J|jy&{>mpjRZ*7xju{"
        "#!}|;lebUb8CNFF1MrIb<wk#f^Ly#bYX9KV30!3a?t~9x@~gYX7mxiywKtF()DN#J9MG6xz%pU@DFz5QOc)++ji9^^3_wr>$@zti"
        "UA^P>#hqhcztAwv@vQ&VuA{zl*k*zOi>%BUNdR&s2QWYZ2r#Uu-j7MmFRW~QK@_hSw|0(wm?K+2VvC=(_P<&tmiEqJDi$J~=0q@H"
        "fiq12Wg8a<Bme=&9b-*EK;YR04{&V2(T0&sSQWxGM_|0V91t3okX;J2ALE#9;MKC@g5gGHS607`kR?{eQ*`7U-k484{3bkBO*(wo"
        "O}u>^9{)5vzqlI`pIg=XYI^<j-ou2v>X(0=+4%KWDSMxmy*q6B*Q3e6zO3?<qvrpLn=%gTcvY-X=hfA#UmC0h?H^p{Z^BhiB&l(e"
        "tL~|CHFg@*K<-qx)rh*UFq2<b<N5H?t@V3s|H@k68oK3;-Qx>8ckbSQ5L^4|+&`>jaP=|@NC0Bu0EUSI5MTfT2moNxC;6D%^2)}R"
        "?vc5Lt(`Nbcvkyr^8CU-C@ia_eHJK5E}tx~00=mMA-w^L2cQ517^D|~00IE0?;n$#TTod;2t6aO=Qg%>PMM;ZDW=XZJnngV`2>X!"
        "OKJP?EUr<Ko;NWIUmaoriizYtNC1NC;VoAK93~91m|XfbuW2BTUIMYxwPlir-~99!o@MYHgPf`MC1LFWD<C8+k+}wE*A!Tiwr}P#"
        "VS#D~RNp@S;m5!J?dM;9dSk*ncii*FVzAKt3EV=BD>cB?t)}iYb)%{At!^{d@cuou8bd=bJtMQI_*qTub6&XWBUgAmIkmX7ytBJ^"
        "c1>rPKjiz7pPQZeh30guT#o}7OmQbB78HOmF#th+z7+uUA+Nr5N?~J<ZGP*J7-Ak3KWpn-JahO3h9>6Jcg(H;#Y6%SZ~y}ocR?XN"
        "0SGVvLHYm$06?#&q*XMw^o-f&H?|J%Fhr4}SUPj?{pal$7?PM%Qr|H=yAlo>z<@>i1SlpFxh4Pshlhy+7}5<9RC<&XN9Wi$gKQt("
        "e_-?ky3$3(wQYT`7MJ$U911HSFhOw*4zKJhFmOp90ZY{`>zkm`j_~mNN8ke<Un{~RIxoTl9SpqP2$x%4MRZ@?;;UPHb&IcVab36g"
        "Z)&}Q*D83Og4ZbSJg$84=7d)%u&at!DX^=GS1GWoidQMHtBO}C9wa~i%iIO8Qh25O&~E<+uTprY{@5}9Z@fz3lUCQc@bA1z;hSFH"
        "wfG-phmR)xG8(#<{#kw$H|3w%*t7hf0Z*EG-~KD`X>;GZ|1z&v{E^)vI<Km8Y~hISQcL@29<8g!KWq&xdgQV=v>|=@ZjH{XsA7+Z"
        "DQabXAHR^$oD%m4xHXIjAh<pN^dXPFT!~JjK2sB&qGzpri|3uaWA=qZ;s^*KpC~c9iGY9u{TyS$Fc`xb7~~27!9)Onj=`0+=%loQ"
        "ipnO%kXb|~H??@~=<FS(oBr_VR8{qU!3w6V9WZj;!2*=#I|@ZE2}l5Pp~k`pIK)?F&SAt@RUCx^^4<3|v&bxZMvgnRxO494>K(Ni"
        "cmkM*Mh<vZzylo2f11e={`xmuC3tt6^bLrlX8@%7Ma?o8NX9rB=s|Rn`t?Z5r1{IU@4hdueBSi3i=WI-+U)2ThsS^Cw!-*g_E_OZ"
        "0cO0ix_|Y*gmD)p^7!J1#sy`3E7$W7>)^{b%-yAS8?5nAI^bLROKmHfFMAr@7KP*x)pYUIQ}SNEM<-|qEYMxLO#}1PQbSmDD?3J|"
        "cqnS=r^^vsGIJRPBmgmS0K-H92rvKv1OPDUlYC-cWqn8YsBKd*#5^i|-qJs?u(WqhV?S#MC?JtO0SGvNA-!Ru00bDM7k~f)0I2Vu"
        "n4DKu-$V#ww)M>uKxEc3#jAy-ZCQk%`!K6+2-heHFks=ULo7gXM*<LBk7aOpg2RLnMHmId(M%lU1hS<-s9+!xJZs%PWfm_VeqNeY"
        "GPI&#z#{!(LQy35-EF*z1|7q(T`0H(adZb2CH%C>z_uFcWaCbnWjMN455E2JE%BvOt)>7crnYw!p|>JT$fB!Dhz^hc-c)O#&QSX+"
        "RGp#rSExFJD-P5dTydbz;EDrv23H)YGq~bFoxv3c>I|+pP-k$(fjWbqi=fWn=OS0u8ozVj$f;-^u^;$`l$u&aqm@-RaR}CjJk%i$"
        "ZRf%nDML7?Lai3IzFInK9v-pJANcx*B$N)hrMPdz00kiAu22X<fF1yW8vy7}&+I4V6cE9K7=E<ZPX+baIbn?1=Qj?#eQETSwi60S"
        "Od#Np-T($DoF3uqhEeGRAb>!6fC0jjQgbRQ86hpR`gv<_|EmQ>(Lorqc5(tW@9_1fn^nQ=hXDpGRd*B%P^3pdB3A?;(ih-hjC($Q"
        "0ouU?BZWDtm?J&2x|Tr5w-&e0&g+{yXe7<r*9<J7%tEdU78!eY?&~KYs(XM0qW%e8X7Tj_kc<v@JTt3K9_pCCF;Ougz3gSA<?XWz"
        "Fpb)kX?qY86{^AU3TkErP;#+&<`f<4@c17-u&&`rWk*dL6&~mJsqCozi3$(L11dY7|Ah*V3oj}=erTt{;~(BscKp~ug~z}7P}xz}"
        "NrlJ1`%>9a-$jMTfA~?^(a=qW$3Ok4>}c$v!s9;!sO)I!rNZN1fmC)h_fg^Dc4v2Fl-lB!lB)LG<rk<OjFnY&YBaa2p``ZHjg8AT"
        "MztGrb8FvvU*EW`^&|hV#GJB*u2Hm#MsHphKpyH4hc=|43}NWbuOIQv-?~TgsZ=Zz0DUh5zymh~mjSNQm+yX+JPo}q){oApY3-fd"
        "+4J_NYF2SnG&FY&jn3MDqDbyO00}_kJ~Lu~0uUw!AV}YX002DCp}L1};EW>rdGDQA-r2kG=52=wgptSlD5*dhV*ijnArQU;3FeXW"
        "x0ip{^>oTbVgdn&x)S(#Xz!4IP!wzH2S+D&*jx*l<7Mx}Bwf`DZ$Ijg2tvuq$>ZIv&F!6CBPJNIM1ut=tv~_E9!N|e;3xw}2gV^V"
        "R@b=*6prE=zR(ks3p=}KOoBNeqfot6*FY?Tip9PH7U>uLtQJT`K*DvJ0@1lc9UcKt0)Y7LARrSD-3P++P&SCMhv*7~cW69*qxWaT"
        "PwO2T2{U?+M&hjAqmg9Odo+^g^d5~AyWXRbI<NO=q%G(@8tIFAk4DCl-lLJZtoLX<d8_wm@a_!kEsD=78Ju3>Jww+2uiQX+fw~)%"
        "59p!T)vY{0xry=;WhI}!h1J8LmFu>`+ngWqW?P;@7C+;C&d+(j^-JF1J-{aprg#(eGH;>Y<IUR+$eL7HG$EHJBy2B5&wD4g&Q|vi"
        "1E)a&2onPkt|R~e^dS#*lQ^_lIy@mex1zmcbd2SrGpguUePVKX>+F2>;4m<FdL<w<3>1JcF(`xwQ9u9z08ILjH>pFM#&rS>>59sZ"
        "PAakE+Fo6-!^LJ4Ry}WS?H!n0T;4iW9DKh72FJT#Oe{blk~SBLv(}NL9|Qu9GjJRodoqW!50ZtWi$Lb$0P-lKu$W0+4!mZR-P7~c"
        "4QBE3RV@Bsk&6QqH8y5!_O?5WVj?kt5C>ll#o^_1iKC9sKr#q*$=&<bQ)SVQs9dS4X0pBkn#4HK$m1BTgolnAza}(AHfO){;Ng!y"
        "GaT5ezy>ss0nF3O;qgD+WADIjarO_KGGqV13JCiLRzTQ4umZyVffW$;53GQ&e_#cK{R1l?>>pSGVgJAi2>S<CK-fR90>b`*6%cD3"
        "qR*b<PBr{@{FatjZd=q4C`VRY_y5PY;2lIa(6DX8)zZy<!MR_6rJ)RA=t9<{s;0^<Q`_eOK{+&J+B=8GY^#SKU@#(p007W8$=Atm"
        "o<UsS!4a$-mHw>d#lY0!_Q|<lKu~sWIWu$(Puo`44HSSdF|_J?k_b!y&^O7O)FB?8B1S<38C7(L574jW_RhICQN(BGmJvpWaBL{!"
        "kb5CH<vw7XKE>T3XRnMT0FizGM<+Op7-5>@K@|0IRdvhD9s-$P+}<M+e?rO4Bb0{rj;`U6X|+{TRUn~Yxd4mw3s9s}Kq6gY0#Or@"
        "!69(SwFq@_=yC!)H3ZZ*KtM~|duQiNL^p4#3yCWusfvIUcmLrp3d+PJ*9k~!lmrHY2teQgj)}&!1mp1dU$2<a@PvlvGd!K)*$hu+"
        "wj2pF55jmdvwe{`>lMzEnVo+m*}NloGPC<{$#XuDJek@1_Y}Kt6i;S;{*Tmozi6J!{PNGV1^*bH%<TVX`eHyVPi7AOm9Z4~h$l0L"
        "|CPDSwTPR&q7jjpgk-(v#<$-0AMtr#`pGBLnA_xrT(@fWm3}dE$uMMfKuJT{=o{@W<G|ctePdsFMjDqG%cs8n^lOtsw@cH|@SNR%"
        "0SXg@{Fcw?W1Q;O%iBk$Fk#S#yh$D6(8gkGS|O?TP0lRu@UsdcNJ`;B*~F)u?W;6`j_)!BAWRIda$;*+x&QzseaOpqhdK@cs!_??"
        "qllomxtD%7XBGhw$QvkAa_NV%qER^3HjmVe(Z(>+BVdv4kl%45i3y|xS05a51r)};IE4`to5mNqxuthtoI$q8zL+GG3jju`Y;59_"
        "-+aQIR~$T;<v~<5SfpQog6p!ht-Xs$Od!%B;Ftr42RNdg94`n&6*)V*nj|tIMU}pSLO(9#e1}}Gv|Sj?#?(C+uoH@CYa2xBB85c&"
        "C>KEBQ8=sXjN=*i%CI2g!fFK;KZ5r5C0FtC5Afh^sXh*m|Iy$m@zZxh*izO{6K1rhB+hDANwR5QNuJ|54o;`=90#XUc#eb9DLlu)"
        "=@g#h;B*Slad0|?=Quc>!gCy)PT@HYPN%T1xEvvC+Ib?;dWszf4NWIhKj-IeevZ7fad_o0Ad=66+PBZmx@G$McCq)k;v$Zm$G)A4"
        "mk)<R4Pv5|SW?>9K0Laze&`#Jm6FDTqHoMjMF(V|TBeU(vnVu8l2C-8F_}UaAuhEfaxki-Mr|Z`WIhcW5R?^@qTGWB#_fxn+h^v("
        "r$CWj2MIt9UpmVxCW%E~14O<zIDm2P!Ql`5i{ClOBx~y+0my|n{gMkwb#qHk-?)9ASWeDd0ToUZkf?du+$w`SdilyBodOaD!MRuh"
        "k^Tn<^@fL6Xd<6CFRyFh1q>!RI0A_R@eK&ciX@W!!s6;C7s}4b9m660WL%$mkf@8Jf-;^wWdr&9o1cGql=<@29{Gf#a-NX|T>-`i"
        ";8cpp5{}?{+zAaMxZILbz<~{DAOje<fCVZ*fyv?VKmQ>!G;aI3u9@|#KYE+M2`y&QQc?-Ib=pA!yGB;l!3<r<LiMs&G+$*F&Lf_K"
        "hO8PEi%7`Ht*eiWPRlQ@>F#@N-`YO+4h-&^rr*LN91Tn6rB9^_QE1B7gd`LpC|?kIAx3{?wfKabJSvXO_7NGK!tyQMedDj~n_Fj0"
        "5Yjb0yS{N?JW3A~bUWMV^SvnTTtz?uiF|c{NH>E+y7<tOFJn$#X?<e{lK@0<q^1>D*0i(|$t02N5{f^e(3F7hA=er91fV!c2KM+`"
        "07W_lB+?}S;mb`R;NZH?^FCiz0x5TP2|#!#aYP5*+f1^!#cRPDg)?tlhxZb2eab+RIk3Fv?h&s6&qOEJOIDcyr`Qe-?>}I;tQ<AH"
        "lEjZGumKHZ00S4WKm{l;IXwQCdyn7nnrr+tuev78@M>$~EU&aC*?5&Td5&F%E07dBy9`$#sq^eIT!Ex5u*+}-lD^0;!xc!z61xmn"
        "AeqbTGF*W?dCM-t70A<f>@r+|WUa8va0T+d)D74FzUmft?<Lpy-0X&TP-0%ad>$Xir*C2#dJzOa?fNjAQ)Om$V|QOUOB52Tyn}*y"
        "BSSl6p}K2Qh3HjjRM3MQ)SQ(BX+bJ9CB3M!xut(>esRZ}*G);Wq^!}b$zRo^S?v0C*NPC7?*~1X+%$hT=$U;ZDm|m9vZh&OViAC^"
        "Ur>Z1;1n2zU?9*w68307vj9a3EQ!Ek5Os_#I3!%U860#SdB4@hAu^~!op&oZ@(HA=nQkinncv|BY(mLml=}7#@gATYoyxr%_UPHb"
        "UL;U(A!<z|45H4$hf68PX2Tpq)3Yn98pJD9rGzQlh>9kVLI!!!+drX5ynO?M!VM@O0f=-7akLHWsr)U0DMGh^1t=f^h&ztEUg#0U"
        "fkK6RhnHIjsH&#<MK>bLm?xNi%^nd_Zr(G7YHRPf>&5Mdgfc*!dg7S*<Y{&e2Z5EFKNt1r+sE;Vy!wjTMEeQ52Rwz{1HQuUp-<ue"
        "wmBVY#u1Oy1@n<pcjs$w`qu{m*ZKRKA82(>LK4e5ZHF=WTW4}&9zw43=17Ecs<=6)dPxHkP@wP252-t6YzNUX`6@YsenqG(g%+gb"
        "8$k&|CLK2c88{m+C44CTz?aoE4A0p153V|n7tLp1Ynr<ICgwM`j!${=;IxVG_$1UCAOXn1A>FcyMfw#eATfb}gC;fiL;3U;{WcTH"
        "%05U;AmB(TEUIbZ0%(G+2WNT(Wf{)rCz(i)m+`E13MkR3&cpE%)-gI}0#Qr0)Azj?q=cpfOtQWo3le}xhwylzTB@d{i%IMoTSp2d"
        "#6yR7aHoJo&EZzp2qfcKYrh2rB;6n}fq(-TOyM@OBMxBT0v4zM_0de@E+}JVqEG85%;@LAiL?57Fw%Zdsp#jyDR%ulICWk>4^CUq"
        "&x6w!_4DA2CH*`&b6GzRe)3j74}SViKM&4Y(a(d8X&(6B??1uLf64b_XxPE^|NPJ|v9x0*G|d0tHbEFB5oj1PAiTkoGEYB+iKS&7"
        "gEK26v=5>8>p%u7@>L)L4U@#dVN^<9)e9~^PJDwCbJP$2jE$t$Nefa?G6_KkGA0#>$oC+PE6?!;gzU3+T3#io^AviAO6Y_{b-bcu"
        "WX9&2wLE%0>F{4a1Px$JEI^Sj43Z>FEdZi8JiKB70uErPWRd*?vc<H#3dJ#@=JIrH)Unz+4&a=zt?I>(N14z2C-)q5;Tgun0u-F("
        "-!hQ^q#Yn@9(TOLVpZ^v3KbChVvd8T7|qeeyUQ8m*vB_m4)}5`DWOQG@NU}v$)!Diu%v*+grZ1Pr~r|ufD*bk7-Imr7seHf%Q6TG"
        "Oh6(cy<9?M&JH3jV1WuypOVSp@xPIuAQcFSKu7~Z5)k_gl7QG}u-3{xgSA%n8LYLk&tR>UeFkf->@!$vWuL)XEBg%ATG?l?*2+G^"
        "4#VEUu3}z$y-pTJcHPj`St0lU{@yPXAIK`N8ya4@Rf2{)4M-@3$g~Px2J!X_hEgJx27{~xDJU6IVR|706>U}6WFF=;5(uFEC>k0Z"
        "o5u?uRBi{$H%iPVAs+R%l?W(FNS-b`aD;+o<f}j>Z2c<BQ0h6jogltK;_0MbLuEFNt*z~2AHM(wFhuvUd&s@aFv>+zQcWyCkuMAq"
        "^>x?pXcUuaC=R)j=!2E0RL#-LAdB0_r%Vz85`e@#e>u7A;JdjTEVE#d3jh?v11*?HLc`Y9?|5?L4wFci0OTr;M!t@()q3eMK)?YE"
        "Pyk}Y)FA?aE3<Kl!5IJZ9u|ed-V$Y?8GCK#05;yA<DMtCPVS?p1|+%#FkJeOnzX@V<&LK}7pM=v2@MmH=Rf?|+V<052nUU_NJuzG"
        "gs8iN{*u>XKl5o`u2ClWM6aq*ruanfbxz3zCX@~DI~O16@9<~%EBw)ccOdz3S;z3|{>{(S$ugsA81152YBk^^o7KFgX7>+TM&}Rt"
        "m}WdRUf(givU*kPXxw<L_L`@A^?6O{DoD$j+Lqo?`@Gt^p-%QPNDxSdTqq#X=W1PN&<v-0ofO8?z0SkE?3o~tFAso-l(fRi#uh%2"
        "Hov7HV);z%)DrLP#1RqtQDu-d!<kwq2QZ|gO%#SRwTsdVK#=|?0v=IB5S@}%P)KG^4CA&9K*Xq%z5P>5J8J6-j;qj3Ni2gy%%Tnq"
        ";e?z4#T^Mia6Oj60Sr(80t`R^fwmStc?Xz}VKJNz{uP+GLiy??AM%oHvzb(PdHV(ihb7QdW_ZSJ+i3dAlfP&g4dbLdmy8DyspZwp"
        "UF0adcPK0&v9zAsU&G07KAtUSzp3?>%YJg*umJQ|JhY{jKj47Q^6G}>p3%AaZI`3)g8%}_CXyi&2|!F7z+j4d?!p302#SDjW+qUx"
        "nuCa>)VxAQ=o}rNo8Ke|x|bipQ5?(>!ckjnZ8IwXF>#nMK;dZ&3+OZY2_vZULX1$S{A70ZAUuMP*O&9D+0KzsKElF1;U!rCR53Z^"
        "CJx|()11I=Vv%$CK#>b$A~B{GEP~@MIDi2PK!5=VrkhvM0Opn~&cLEykBMDHl9SbwVmu{=lkjW^PQo)HI0?^+;3Vuba1!<zI0^d<"
        "oP>P_PQpF|Ct;s~ld#XgN!VxLBv(D*`8ZeMKf0}>T-9oFK?8>ddj|$3WR<mZ-h+;_QfJHcDyOq`G>*1UB_~&XFSOhtsS^j`$*Bbu"
        "4K1S+3meDWdT>^DSv%)R9H4zPZ)zQlqwQ<wk3d|$6|}=6lT-6Zys>9=g2vwwj=5w!A6ULnOUv0MWi-B+M7xRtF>wIn7#JoBK!Cx7"
        "U?Lz_Dd1<-<SNWS6Lw~Z%c$)iSl+qt;pYg<K?8kdRe^}BfWw4w2!l0I00InnL>3yaSAJBXcEAYyw1zjwj;Ma1-*r_j#bwm=F~zPb"
        "4t)H80+I-Q8xu#f+{H`*2onPka3y^85o$pg`~U;ry~IHnuQ?tB9D&S{Q&Rsy4rgg%<^c|90P|^BuA29JsTl)-Swk)-asHe7rvUo5"
        ">06%iHMPc#MdbzrqBS)3ac$WTd}%t<Zfx*9bgomtH#=1bX_Imy2cOv24^GmnUrsEa^ZBy)lA&pJOxJkA9}p%6Ab<b>CVj{|Px-sV"
        "p}ij-m6(%PS=HG!ZeQO#IEhU!s(vvrv9x^dAc)}jk~*f)p(6^y!~g^n0RW(Hk~gU<@vv|{6-a&C**$J!{iBmK0;qk_H!!idOueO7"
        "e}sju%&LqVu*fw53P=C~4q$)+5MTfT2mtU2_1)$Qd`V1K&3nFjN#&-uJ3IM6Yi=70k4ojEV!TA+uPA5q0XaG4eknD?7#eb;Gs@65"
        "N~ffjtK)Lx^BafJ88vOMw;jBZBdc_1dS8ylDGKQ)K!8EMll5qD>r3cE-lQ%k-05nOcsNIZP?t5c`t1D17ES`w5A`w__{jhCzTuF)"
        "i9xyn2p}*4Kp*m`y@E{YiBMNZ^u}rMZyiR*rV#)qi@jc4-gezR*g@c)#e@P9fPe!SOWM;2LeBUr1P}n=6Y0BilrN6S;qiaCnfLIF"
        "2X4YM9=HiR4BUhr25!O*12<uZft#?yz)jd;;3n)aa1(YIxCuK9+=LwlZsKO%^Z8tbU4Y~42CuAC-1>li`;dzEpyp;&O`4Od?`(d@"
        "SVEm@R7j0>Woq%}#$wV|(%})*6O~mRo!z6h`Hh1^WFqmDH(pV!gvqZ^o~umgGBFqfkxT%W0+A#>J=7qM><kVY7@cGJW6sxU>z`cM"
        "Wd?uhbB0(2go#0}6%bAgb&Ati)M0vjeaOp*F{#scuV?v@ITayv9Fxx30&V>hliRy{`W8}SKv;m1=loIbLVAoH7@&}d0mT3W5InFD"
        "gaIM{!wf(G0RY_U8@HQ$ZWgx{laYzN<&T<m5*U%3SJBinK5t4rL8E9BO`=6KXll=R()h?fFgzkTC9j~Oj%Jv=mUzq96QysGmqZCA"
        "ZqkPI!I5O7`3HuEN2p<6QCHv8**!)Ss|fnIei|AQ8kN3D-lPt3m6vlAOX@HBUo9-}Iee%l;H|S{0tFRS!Z1w`>zjZuF|;~!j`TF;"
        "902N7X;Jaem$RCXm+wBKqdHhUuDIpJ%l=oB3V^GU@JQYw>O|<$3>zx(MBKv30u&PoK>Pth96Yje<mjg20LC~lnBpE|JX0JC{E7=+"
        "RWWh^!$biHFt|ei0RVn2eZ89c={Stu_CY3x$Nz4sTexER{HJ@Yc_Z=u_%HYm0U>_z(>D(>@mHJGR1=ALb)92tN8D0yJX$g}gm%yj"
        "T0tYn{sG*GY9l<6+OVzdA9;uPQY(m)cuy;Wq8hn*_JNO}hbItwJ>Ao`IX=A?5|dfoI=;9^y%Ud|2N2}T4QtSc{Nb@T%R?RF(1x^0"
        "8N$#FB`eA+ucM#5u^HPOpQ;auj>#<GSh4Y`?L7wrPz|I2pkKiQRDwrF<=aDDzB|O98<J3*aSN<0-#9dql}pR(n>YYv#->j6hwxEl"
        ")-SBC<rI{u#qGUQ*V2Gre3oL7z5ohH00ItRfC3PPz=abK0N{(%cfZo|g)pg_<x9>*QTK4*pf%a#>R=Q1xhCN$frA`vGBUU6%+PSY"
        "yU<NciKT8p8wr7fzCl@>GeGUwHxG20(BN${QXrjeOd5bNbR}uv=$Lbb0#lKt<QqWp`Fu)iXvC(H4nPnH0sy=}IZ3o3E#Dc+5SGJI"
        "tQ(n-5}le^RP(&2cXDcL$3g1xBu}MrJHH6hX5UZ%2>^gT<mKB#9pWZ!>2FAPbt6y$=d9E>j#SATfzheyne;>ZlJ)1ecJ_QgkjGOd"
        "LI8pD1b_kohY7<(0SGk#M!jTVuxp5WW(q)n0SF)fz^|(BtUNwDhZ`SzAJgw*J|syeH_1o}j7TXV<&^`|B*=A|P`4wogRXOkQsi(@"
        "TVO~8{ajYocXo|UudE#$-@-wl4QZ1ygu9(bc{!Lu$;KAcyqs7%@$uthf{7{FWtH{qoDw#@Y9ast^dS#*h)co~v?GzV2x%yHpx+=Y"
        "UpKAbS<Q==;}c8ECue@@kYYk&b{@&|Kp}nVn1dr{WDCyLk-U6+sBcNgtgK(Lwq(>m8a31)l;s;A^T3TwD=2za)AC|~^|wyW9CB(g"
        "IXkbE5jqsYtbJ|Mb$VH6r4*V-Od#M00S7QZ0SFg^r-FE-C;$NlcL>fi%Tc`J|1;`4Gf_S<hk4R-d!`TXigV{JzunWJz^k(d+#O7I"
        "I!Sm|S^LP!VE}#Jn1EvXu#N+8Ws#_NIA)a%kF2cnN3Z%MK4{4>xp@>qSa@<)SveoZ;Mgtyfar{>7h?;%q4>g(g({L$rXdQ=0BAxI"
        "iV%bz<V<QwtX9#{#mC@C&)YvZIyIxXs^!Jl_`=c&RHc(4sx+yRQJQi^APGg2AoL)|CzeSro7ZGHSd35B?;o1aFtdD2DyJznzvyRz"
        "%@b#K3Q%yl>p%h!Z~y}ofB*v!KmdS0puWC&g~R9rUk;P&>Cl&%q4FVDaoUK*UX-f@2HE!C<0^VKH0qoLa1KCtR(4rM=SZM$(6nuR"
        "Uz`QqS?){+8oq6u3aLR1S`pbfWfk=_w+KurtnGQddFoH9bL;y@p^z13s6y1F2}vkI5PFbP{i1gAZ5*gnN9u&K`UaMZOi8b-ebF=i"
        "dTI0YOo`GUI|_%YNz|kXNhq2Gp{L|*E0Bwb$5AGpI+;grU}Q{6L1k^zi=O`R*NdAcOb|TH{=V<5M>L9w1R&r51}Fdl1|Wa{0DlyH"
        "_o*pgE|dEw&+rp?iAq#aUZN6Jl$WSP73C!=QAK%)N>ou^q7qe<m#9P)<s~XnMR|!zR8d}{5>=F!yf0Jb{RK;4M0R<{Rb`7D2oz^1"
        "bN%`ck4&$52L?wZW|x#VcIap!eEP;|DnTY4$h1pIw6?x$N>ia4KO!l+q>NO%M%<~sKTSox8T909Rp>+0)C+5pa1x!KUs==A(?2=C"
        "y#q-oLU0#?@+~DaM9G=dTw)PcHL3Tgzm=RNPbE5o)N5OM`uZUcb%-nNV?9_iry@-hfVe3G5I_I``uf!%7@J@G5W~x<3s3-}1`u+c"
        "Z^{4!5CGtF=o{;pPsd^ac@(Eno)OFQx_aFLH6IoI?c=2M%qLH+-lEb~l)tES73DE1T}AoKZ=bIc_<>{0P9IT+dBbz+hgSoG4%J@q"
        "B#98K!zb_o)8B_D<&@VC(I>ovO&_Uq9ZOybyiH_+avY_QkW*UDc~Gl?{F+QEOuU1PT9A@2W6Vr|4rEL!5P^o02o29>jgG+~+iD=k"
        "XEZkVjLvT!oqGGbq)bXHt~b{sOr)j>GA0#>1n8bpBJG1iv$oZ%4n8aOipJ&_J);vF4B+D*bm+=Q;A&cN00R_&00R&}0D!Oh?)2Rz"
        "seFM<U;3QrItdAZ@wp8nYsPBD^a*?bf6ssJ7Z?_wQ{O<P%l<7x64dK(j2e)D!ogugYEe_~+}0T%o`}yXuW#ToY5xFPkb)9~+$1wW"
        "g+yGrQqYiZaTpPkT2R#3)Z1s@+Bx%u5T{=Z4v(xt3QF>wAY@2m&@v_!h)7pmHCRbIDke3*poY~)?F(DSXKGVGSds#0ALK+N=kFk)"
        "fCM1m00t-k0R|v|004hxeWPo*<uKmPUnG-$`pka9PQo4nuVD{?*RY4cYuH2JHS8hq8uk!)4SNW@hCKvc!yW>!VGn`Vu!q2F;4|<T"
        "_fMZMdkZ_sWq-NsEco-z*#iz9$Ssv1Htr#O;#R&Q83*A|P&}Q}v->gm)m`I@$9@5U;jC4rL*HzOK(j`^K?gD>6)`Vl87K)TK!Drl"
        "3!YnIQP?+1TxAN^lEy+d`ddj4O~>TxQQ5y+#7D2k7mmRJ4EGcsUPcaJfC3OE1~&-dE(RLd(<?FgfaqV^EiB?wc4OlU8^@;v0uEq&"
        "m;w-Bc;Sqb!t(Rc$*0$MS6BQII6x7T4+viJ_3#P^eE3Z$i^lSlDLLiCPoF<`-SP$ICPbu`b7A7`6BrztP(tlbuj)jB)HK(N?HkcL"
        "8kZytW7B9^h|zFVZh2KxSMS8!CRz`p=Ii+AI<=4H^PKNZZ`N<UHnsiXW6maVqjqv`VO3LeSMS)w+{V_a^LI{v%{qKdb(9+cC<Flp"
        "Ab<b>U-dtgzAK=>RTBI@n7(?;S8w@xZ-4ccU&~uQQ!<P46P3)O{N&e3X8B`yi`iP-Im^wA<?<ME={mzDpS4ZhhQZTa*wbZ#1T(_^"
        "B?cgX004hFedDeBJ7l@4Zuy$2@W(s-OybVtzJ37-uA{ywSDt+Ss{i@*ugqon(wV*{D|{Ajfwf%WEFU+puhP{+h*O|$!(hyRGR8lB"
        ")&I5iO>qjJndNFzxy<x6S;1Yh!sX*h*0ydMsBjbAaig$vUsKwvrL#a4tWZ(a)MK09P$Vaw(J~Rb1Okp_IoxxZ0uTkx)0tKT5CGt-"
        "{uit7ick1$IE+sBekO;<|M@jp;g-n?+2wWZougxG>qp-H+)#-QS1`4MW=yTzCRu@G<Fg<ORTkC0;}`tr(&n>tU-k96>g7t}%VA=F"
        "`I@kB{e%T>15I!Xw@FsGsV3(b2M+QJoTs+ksY4vvkT$2F{N8kVoL<)UP%i@hGwJJ^<nwb}_AkwJ77&!1U(xU$t}oqR0x!iZIQ`|C"
        "c?;pm`GG+d?ZdVWXH#fNce%N<ovlbosM?53&Q^_}4KzV5+}>WUsj0^KpGenvZ!2w#**~Mc(_20}hZ}D>4+^fRZy&rKm+}|a+KXYQ"
        "?iaI1_lDCTKFQcLJhyL}V;WmP1Ngi|D6Z<jXP>|b^<mXh@v5t`R9}_IMf848qkKgg8tF1)J&3P0hZU$}cvI^4L0xsalp>=Ze$x=Z"
        "at@D!-<7T&g&(QS!}QOtzhX!~xjD%2?&%F!1Vu;$<Tf0v7a3=S;U>6oxkm}b;qiZcO>(g$xv0#AnUxKGYIIfRf{Ina&i5nPwtt%_"
        "mk4M<>W`*mJ}ynV&NFjg^*^NVZnxU6!qhUhc;b$$>;qtNQ#V9or{Om`-+5g5;*EN9{N4Df)@k+T_<IS}FK5)7<2@5=+Gf?8<L@Wc"
        "{$x{cj(?E+{4aCr&GB9-KeXG`o8!Gxf9#l7Z;tm#tLt1)Z;tm(ukTt^Z;toNXy{&2Z;toRZ0uQ9Z;lUm($xD_y*WPcX>;E@_2&4j"
        "mG?P~(@frLIpj2fK@CIJbeBL~GV+J<S$x!-?&2L3qCSg{;*&SOz>xa$DOrMupz9pXU-g~(JQ2~;5H$(;EqM5~(8mnbI5c_*3oi5W"
        ";^W9%VCp^tm~t9CQzDmPe_>}~Pr;k!*;DYgdG-{%ah^Q|Z=GjP!CU9qQ}EV#_7uEzo;?L`oo7$MTj$wR@YZ?u6ufmFZ=A>5=JBR^"
        "H(4+4E1H?Wh@6Vf_b0t%TP>OsVyvHX^<-AQyB4^6@pPHG7*EQnn^kr`^|U<Pqwbz|_P1GM*I6UixAu+QObuetg4Cy1GLOcO)77K*"
        "tN!)%_s_j<gTQ{kUJzqp5fmX2kl%ts6aym?atbRd>zi8JI(z!Y_+<hPkN;cMG>_k~)4*NWZ{RNMI&c^E9=Hp858Q>l2kye&19xHX"
        "fxEExz+KpT;4bVva2NI-I1GCaT!y{J>NJ;=U!48q<{Wi+PJLj|pv{u}qU)Fjl|5ki`|u?7_lI&M0e^kVlhs$Y-`r>4zMcjo3>gYr"
        "UqJg;Mv928IYs2F{-@U0_wa`zUbs|IOlLtMgVX!&xxV`$?&b2|Z$zhWH-Xcs0C&UVlXA+4PT+)1(1gqdmRiyLqHn^!wS5*cIHEmA"
        "<-zbQig(NK9E$hK@C=G~%8=hYexr8Ekl(~ltCbq^n}iv)QbT@|IIC7_$ZwKtYNdw!CV5V+)R5n#*wso6`AzD)TB#wwNn21WHRLzx"
        "i)y8Y{3c^5bNR{Jr|&G)&9xF?u1ali|JMh%HI@$xa2|}3xEuiU3ER)gt@~I72wZtjU9GD}^H=>(q5mN-xx}GOh<K{IUvGH_hQ!nC"
        "$A$I7RQt@q;X4bQunC$ee#i+XTnekf%jqL#F2NEiff6P{s;chpd2Qc15-NexOdjg>Z0tF|gQS>CmSfF`x!&KptS0M9ubFl`RNS}U"
        "H@9^b7=JSrh*&bG%!Bck?O!!)Z?3Dy@1I?N@}h5SZt*4zS6GOk2#J7Py6G>2jO-`7SYGsvy(XF+U%@dY5yjk?MNou9K(4{DM<An2"
        "LY0t@Z(vw_iK%m}IQJiZqX3GEpD8dt(e(fPPE#JP^EWp?e|?=+qw_k)7LG!5!sTV`X}PAh(KK2{!=`r8?5An<!zZt=tLrSqzv_P$"
        "{r3ha6uq1}4+u@nX<vCS+?bip^QZ4De1a!*0w-)1G)0z@SJBcrzOV^8fxE=kHnnu_9S}l%Wz!Zw;S)Te!=2{o_0zY1|3chn@@bj4"
        "&s0|Vm+n4QewW+*aI?QctJfO*AJpZ|5`R{0-a7I*^<7@`*S{6FEjkoWP!??FMogY;2x{k@rhDc#{6WwxWCqVkDyV82nLqNl=k-14"
        "6x^fY+O}7_;PVeksB51Eq7YgDg>S)W(@dx0et&)}(G<^W2#($7Go{cd$5AOX%5iR*LUWzJDg7k&V{J8xoBa}6y~$7S)w+Ba{8_d6"
        "Zu(665mC8ST@z}%Ki}TFjN%(wQaXHaIn1m{<+>;qK@k#dIqxG9AX5pJQ)WzS+9#I$s>ZI7iG|G*271dxnXQw%=T55W182@so?r=;"
        "1xlEl3*q0I;<bcKz#Ja`@9!$7=IVdBWr~E`wnpp+r7It35bdEkcda=as~@p%9+bLk&0S+#w>wRKm9DzI|D@W=T0Vn*)5xfO9SAXn"
        "EdxvH77oZNopH}1D0+B;<h?;K0w-**j0d`DK6T$Yp&~Hh;w*`r%KD~mpec*_{>`JpXDw|5Q%k2r_`ok9fe=@m=}AIp0TezD;S)Te"
        "v%m?Ppb^=f`>voB-C+cloKs%OKJ<IawE1m(D6*MabJy5!($>e^4MtraY=2g5zV&}i{Ri&>NGWgb7+YtGiETcR5STq9C_-WZ(FP<K"
        "mm_T4B3XzYn4+Ephi{9>l$`Ra=I*h%^+QJbE;{ph|HRTcg9QX;m&~jRnvm&RM!<xNmuz4?CTA2nffF_hnvm&^5-{RQBCv`o1$N@W"
        "KJ@ra{B*+1onS7C)=m;<?}l(uw0@doyZ4Y6gf`BS=RCjRgA$wPDfauJd{AP`kvjh%j6-m?FVYsg!Z`$I=O5{d-Vq#vv-@uuOFoet"
        "g0uJUnajRW9D?)ne>{2X7tJ9!zx?y*JO3CC!P)=Mtd)RR4#D9J9FD*_RL|ZGXUNqx#uaw=Uqjv5k1-j?HQ*!_XW!x*zfM~>8PlIe"
        "mj~IORok|~zVoXQ2*B0)RP$7}+cpl=Qb__hcz4T{EEW{EBm&}=gE8(p7o6g=vWIl_^=kS2BB`LVv3=M!zj1JQhu3Zrcu-EyJpAU#"
        "Q+AQRzoF{ITv}-^!4fKg5+*?sA_3ADMtF3uD4cKbAf6|S>4mlAPfNs>m{d?!+1T7ZJZ76;CqA{f6q4=m`2T(fSvl7KfAbTf#ugek"
        "-_wS>CN8y5(bzG%dPOT}1Z|)R-NJ2BNvxWDeg90lDuG3`dCdNH`e7;MgwQo=TirY~Qlu8Q3@o0g6X`3V0wXMfqDPOA935YTD3ml~"
        ">_oG02!>EF#9g8g2r6dsh@z>ZYm6}VnL{w#&D&y93yYgu2F4ecPtM7I0^^y_f+uvkpBT;~<eMMg@k>?|pD7gs#w73BWoNp3U%`Pb"
        "AthhIbqd`v;R&6<2^&w^Qt1*jzZe*Qy|}zXcn^F6<ENQV@Icqt-aW*Q#Fddsz{nX`!@g(Um56=Mye|>^o_S{?_C537MC^O!y@}ZO"
        "%zG2D@0s@|V&60GO~k%u-kXSh&%8Gg`<{7kBKAG=-bCzs=Dmqr8U4DB^y{{8^ZVd>npb<mA5+)m0&1ZpB<m`Gi%&^#R}fS_TXu!h"
        "0?33qXEx|Q_aTx&XF!v|6&qi@AH>2T7(yWs76w9y%+9N5h-(9cv9x(q)Z9-{r=8t1a~oU$1q1<1_mFTAmgf&fuws+tm<>^PjW7uk"
        "5j|ie5Jg1h5>g{GDI}PW!5Cu;i<(>d2PPJ`PEMP;M+t9}_<V&gT=)bpj_|(!;Vl6QUokt<7oSyXjN`dx3eU&4aNE$6kI{5SH~dL-"
        "wd=6wd=CA)8lZP7BCCvpQs~xxbu~$!F-q(G9D-49NM}*u6|P(@70`0`eq5U(pwg>%d}{eDAcFH0nmUK4=hhXCDZwK3a-D@VQbrOY"
        "3y|;#j?m~H5g1|7y<uFn`X#-%x}}HE7M4%W{KF&osar)|Q|I8cjR4sSJsy7Zoe5D01yIsb=Y>!3gic>Hfnzp@#{*B-8+^Z%gbn;i"
        "xT+)l8-4w#jgR|W34hRX<o*L6yw#CqQqm>JA5qPGuF*L8x|zPm%>nKxf{2`w`k^^Xtb|~sP?524%!?QL93rs@N`vtbxfA4w$^u1V"
        "0TB+tFr57sh@_m7^7^hJ+kt=x2QXq%3Y(hy#}<~3&kX${C_-WZai(0n<l4z-AAIE03@2=Yc9|@X&^o$?W~rNhR&)ZV*dD)$NlB}0"
        "YVPhIvlHNn%1%RPF(C8tMH4>3Gtf;DUck44Cv*a*J5JaH?O4!)!w4<c>`h<f+r{7OEUv#a59ix{uKaQci1~vzzfGKvJ}gRnul`Zh"
        "F1u2oUJv>$^zSC*l{b!DhM<yUZ1KcD&~|V~V1z|boFoG<p%g(85&;no3x-e#1TlmrWaX9DH4X`eP<VPprxp}9we*iIE}i-Z2H94P"
        "EP^5=1oCKL>YlsRBNv{~H5*N6L2mUEK@&3FJMlzTN@!g}f~NcD`#1d7dZKIXADdj-IpxRlwz<_KArwH}Rf_MW3()Y`U!BW0(FvTs"
        "e!^x!yBp4ER5vx!95T+~;p_SMjeg=5Kdqm*CCun2Zi%z{iCdCQKXFT*(@)$|?D~mY>b!p9mbRduxTP=ZCvF)_`iWcSvVP+B<gI?<"
        "_Vk^8=9aZ$e(J_uVtmSR-TLQaK6l$&<g1d!4V=fj!z1E;8-TD!Mu6C!$!+i8?24{gS1t~rJa_0rQI}W*MM#X9Jb^(L451JRn=_*4"
        "UKsa+FkHlv9rlb*Zf>7@2Z!WT)OQWft}=}7m*=k>#uXz4W;R5PB~${X`^H)CDI_7X0C@=z^E||pFftIj7{!$@dd6Q9-0r!ze@GHd"
        "(dx+%XIFG@DZqhOj&H<xEP%o%c$0!BbQU;a8ya!N0TSAML3<@=-~Xi0s4}IiLPgd1YllZD`4g{tWBr>~y%T2iY5c@leI7r_rcdN2"
        "&*>BSDRzA#KXqQ8$WL3)C-T!5^@;q9C4C}4b6KCrfAUtJ$bb4ypUBTz(I@iF=TKe$??Wf@Z~oV~an<3*40WKe7zg)|B7_Vf<Oivv"
        "vP;O-JhI$Ce?}#<7u5}~8SE(j+1@9I5C%b5SHHBxAPA0&n7pbNqw_o7!MSxE!#1LE!Msv50wXLI6d@51;n2q9%0)0h2*Z67LrPvz"
        "Ra5Wi-2C>Aw@+|FZdu(BvFtO9usq+p0F1B*ije3&5fI_9U<ic~B8>MS=m`}O36MUs9~qO9L1Z;e-Mz2p=C>HmH#m{#>W7ABY`Ajl"
        "-SOYV5uoGZU4#%?0EJKRbT<i|?jwN{Hjn#Z;R;UJ1nol5h%AlKs++oqZIa-2c6ql$aAI~Y=vLN1_tmLx7aj6vX#c9y@J35&UHUZ%"
        "?u0oR1OWum`87Rr+dd&B9kYiXx<raEZhf`HHXt+tBP@bqH^l>4I0Qo|1mcb-Aap+nLv(U}Q4JMIbDP`V1X9{DIJ?R$K#66RT?Hd7"
        "x?coENCZT8h;RsoP@pF~<%V~<ks=Zx?i1}w(aGtGtZ#g7adZ33TLsg145|tac=1pF5?fqLfXlnz3!x4@5kL!{;OSlxI)NiIGQkO("
        "1r21W>13BJJl_MGPjE<LNm(7y%@E!l!F#Ci+Nc8^-@j9U%;)fk<T;<pQNvyW>?6P)0(LO$Az%l?9s+hS>>*$W!yW>5Fzg{<2g4o$"
        "b};NAU<bn<0(LO$Az%l?9s+hS_AYiUy`SJ_*+w_}>yNp!zJ&Ja?)+GZD?RASJ2s}EvDdys@~+ei+?@L4C6Ne-aP%3IxwhRvtRK41"
        "zi@xI#uU^v_V(Eqc1{A~%@hrUVY|#>!4L|85C*!-ygmpa470*uU)b0=@eT-y*At`I=aWkpNhPKA*8;(UHG>F;>WYIy*I|F*5geh>"
        "S4Ch}*4P*#V$ut$xm)I$>5R|a3zXL{vCms4$tsg_N|<Yiz@7@2aOvwLSc`IzgbGl1^lLp#KNre<Tp4Zcor-96?Fkd55mF<0F^8Az"
        "oGPX;4fWG6v6-!HMy!!p+tWATa*M@O9uI`+;Wy#zR!Fl(k~LDSkzlR7N+nn;uTlxt%Bxg@wel*JV6D7LC0Hx3QVG_|t5kxu@+y^J"
        "t-MMlSSznm3D)dYSu0=N>U!-5C6*1Y+)m^wgA#Gk7HLry;nlV1{BCU!{d@jF@rk8ngF_m`T*jCqzure75W*k`LLdNIKQcNmzowh~"
        "(nt{+pGbEwbq^|!2mvvbQ#}?61@Ykh6apa(f}jZKHXJ3tl$$TJe_+qy&o4Gk%mK)-CW$to2#E#c^vv~+9|jU0!4aAup(&BU0GR#A"
        "l)U^(!s+RyIqxxmyq-M$@$YXki0ajz!`q*1P;r&3{3KQXC@xIviYf%lLUnrPsi*`>cakvaJpvXaB3dV;)I1J+Q^$4}jZi-k)iWM)"
        "gyrYYSV_dyVBr!h`L*j4DuTMlK#GO)l;S+U<|*AQ(d0{M^;SpQFX?In@CnHoT)R2M{cBJNM5rlJNC@bQr&hF#t)IxENydxUdp`al"
        "2|4wHD{Dd{Fv4O%5t7sU4-|=j2!~(@h3*M~5C%qwOwFrkXz8`DAIV)7m+}0?>&d-yAOE0)Y+@NUzzB<=2#M|!2Js>i0TB)hhEM=P"
        "o$P0bq}04}qUh?i*|&wmUAj_iTt+R!P3<{|E`;#P>W62+XTcLXGu*>({~jZFx|@Vfu2itV)yX(fY{}F^l?2yAbPGo($bS+#fnzqZ"
        "-P#we1h+(VzWfY=@dgP`4K2aLk4a~@(COe4hWp{$r+<%$6+F3!i$W(qs}7F@Hx*XmELT^U6LNKhIU!e9m=kh!g*hQtSC|uWb%i-0"
        "S67%5a&?6{Ay-$J6LNKhIU!e9m=nIQ!uqp#*6l3g2EKKLWkjS^c8+go=i2cJ3C$@ToL&pJkeJiP1mhYMX4?`3ArOG_%9hUYiH$AI"
        "5c`ZNvU2zUo3%?SOsQgK3a=QUxCVp{CJ~0n+;X}hJ4ePR);Dw<TWry@w#A(bAG&B+Tv1N*eHZ15C^4W2i3<e%QEbXV5)2E4f`Dm7"
        "Cg;)>=UaJvg6?De(je_yJO#`sdiJtyafzsWLqg*TtDOtX1H~m++SrB41@-U=Oug8c2R9{9dWZ;9hm4NM<P>JAZt3m?)RqNGF%>_1"
        "*-ub=M5Qur71pd^36%v3Odej}Jo!7Q^fePGb-g5kR}C3r;vp+cg$|DtPn;M|oYgxRl5BbhL-L&7!H{CtI~Y>u^$v!#1-*kIeNpdV"
        "$XL=l7&4dj4u&Uh^$v!o@AM9atQEb3;r%CuFW=|y`?qV{_t=R%zaU2)w=eBkk54!`{WV%G9Zo549-Z5u%N1k{^!c#!h`zpap)TU0"
        "Ez+WFnC-Ey_JfO*RJR0PA4Cv>4+CttBgk<gJby(DdF2hwy`wh8;T;s>^s&Jq4-?6IL7XeZCJgu80EW6@FvJu;?^~idLTWC7G&YYA"
        "$^6DPvH0=RH--U=r<W^*?FFXOOrkG}fLJ&L!$P6!7lIfZR_n^_K{4sY&s+PZmK@<~WC4cm>iLz81IFR!ZBCCToF|B#HR1@31x8p#"
        "g+)*>ApHYSN%4;YP!vf<@$;92vg}a(lFuwHBmC<$zp}n@K-bAn?cER>k2|j1J7tDKB~T`&Tw#)XWn7Rp1W6ImC}AQpyJ03$uUX<H"
        "dP0k3v=_v-$Z(Nry-U$`k4-o{(mcPWKYdwkeVX(U?O18mZIin`A$7L^@ro8NDTJ-HAkv31ghC*6RcA&>Drg+G>z8XhN_$q_);qbd"
        "d*%}ml0CC;JxI?i#)I@aSnCpqa0rI(3!xAQXXr>+QffhEW7n|FuIIzCX~hiEH@UEM=J28WCcAxR-+HJYDEdghdl2D}iz4Am=R%>Q"
        "PXG~>lus1RUBlxxyDnN{(ux4mzp%7?=I|zz`0Vy+#Ud!WSA@h2a%DUe!|6T}HbL_dG$G@$8I_ciUr^6zqr|qU3#uR9#wom(w%-2N"
        "#CJ-7RQ?d);Pi|I(8342dtT<Vegc;!aQgZQ+qonF3mVd5qLNbc3#wdfTiC6}OKxv}iBmBREe?+y&o4Qv<wNdexg|?4rESP-*`zeO"
        "BJ<;uwiO<qkeXHAG&r+%6p&qV6DtZMedl4V0)7{=k{5Lm7j2OiWfpdAjEqkqfQqJeLfAa=xg~_|17UEBpufC@;8Ahw#P$VoBnwE#"
        ";ONZ!+UB7TrxbbWl(WJjVR4^=Bp_J=A{>IDuYynr1Tkbw!1bf_;@Vafjzk=MP0JKW=iuo0{3@ZGI9aG?ghfz<!~&8kAi^QTL7yqK"
        "PzXd!dJ#Xh@1G#6WDdTzr2^7LRmeP-Acq`rl3jAwQ>D8IPO;z!jRht}V051div>lIlz7}xB(dp5&uV#|NG#hN4Z|=w3{%esqlbvb"
        "t~%ye<6Me%VJx9Cl%c0m5Hl1r@qiH~ed1e?geV(C&iX2vd&$MNbHOi$WjH==1h`>_TTyf>5T@h~@V*y3hsXDxU;HWND4can#R=7d"
        "lH2;rN3`V=l8~dEY5(SBl5^cj$y?Mv<Wz@9G$Q?!0tT30Q$y6_Lt#em(@%9C^}SME#7R57rgwmDLaLl16H>AZlsk^h*fqyJmk$t!"
        "U<ieq0*NEw%m`+e)EzJSC!Stu={2=<*DNfbT@XWPWI}REK?x^}w9{QOr#bl4kFW@eg+!mA)oK6W5DabBLU9=)CM}(czc%WLMJkw_"
        "AgKi<WlYjRDC1ncGK&R8Nc7MU5a;R_IAlDO3I>Lu9J^jw<*|Ht;=z5vt5&UC%Mu55D=*3^kgSq2)h8WYM8a2ReM?a8>6xBXXhLKG"
        "(szmOmu!P&H@9~R4p+vELo|0i^l9gxPy)uKF<T44y(Ty{@`6lsm7G}9&3HCD<I#O|N8vsB;YZ$9&wRk+oM5TZFoJ|mUp0O62wa!I"
        "F`L7q$n(#ZT=ltH__!pc_R+Ot)=jT!omf5#zEa+zF5<=m^Db#o7GdY9ekBXl@a&5APAcw{H2tzSw+>9u9Oyha%WYPQCHVvgYyyx1"
        "VhSlSMW=|c=&IPL@a&w5I?h0$x>AKVc>9xlMo~?3Yu|vH<v3q_8=O@VDk!=mgv1$lA{-$A5e^H6P&hoK(-j5XI^}gVXPU7YKw{Gv"
        "q_(-WpGmg(+^#&n%_^BzC_<tKgn;Oa;V&S<p)Z7BNMCq75Dd=vC5+N?p1biiU6VKqZ+Fv5bp)E{y977RbUQ-l<>SkAoFk*?EO2_5"
        "@@4-14dbN?p3q6O!Zt>Ti!MAeQPEWr-4Nrg3tq_O(}%G<2-IY}wSWAzqB}Vgx<CsZ;5xemPIVk-VtxPPo1Yb)&<Px~IXs?u^7BXi"
        "#^1+p^iKNtX}yy^VMgzyPn^{|>62`FCw=mq-btTg*E{J`=k-qdv<1DBK7CQ|q|aE=JLxl*^-lUHZ}m=ke*fkl)64un&dd_>>bq_G"
        "-T@&o1+`n}@k-y2Z)8w+rocIaO#C@z&7|yBSad~JsYWE^lJ1brzJJ8hX*3m>Sl&8!#Fub-i7UUzATR17e(WEh#6?@A%`U2iMVCF4"
        "b@Lm#hemAn_5CAt?}kLhq!m1?Rd%{Xoukc++%GiDf+8dWqAq{|L^v!MLUBibdqqKaR%Jt%;#gY;2X{jzgS51c6UjECfW((>ZlDN>"
        "?h^r77myGEv2X|meo^jt`3MF_=@ACm1vpmMz=142?PV&5kAE-(>@|_?o(Y++pCXHh6fz5#4AJ9&kRN{mn!Zv(ru#>MvGXV}4zMCH"
        "GO~6>Mgva!z0+r%HXHLu!EyQ4Z=$1aGtud8v%p;hggjMr0w-*O1~P|7wddEoEO#x0C6_b|&Tf2EjFUy#bf<NTtf)eijB4^cFf6;I"
        "p<{4tcFmyf)`ZN`4p+>!OW6308+G>PsK|<HR7L^K<|gNN&wT^K!c(%#8fflBr8~KR=<6?U%8i;5af`M{XBh&cT*4+@9{5oi{BXUu"
        "e{z0l_w1afI*BRSC1njw9fPAl(5CfDSOi6Pgpde`!}W}mIRrz0f1%JTZ3@COuI(b~QAQ>|&gdbGg{9q70Z9^)PDZiu(w3})8Bv5p"
        "Ul9S(!$3HaWdI0<^u?@D936WoifFpbYD-(sYsEqR8UT>w6q>84b#=Nf<f{f0J(1KGN{B2#dR$s~bgu}`$|^!oJs%Jb>`2TgDw@1k"
        "J@IMnnNV=l+5Sel3c{m%iSc-0%Z10a**oC_UTw4B=?f=x`l{*sRN#b7-I&DYC2STnkWI}mN$ptrHFfI~eC}4kRHRf&6G>K!%HUUC"
        "pIbyNn$Be%rDzcpJ&_Z&ZD-a1X@zH()(wu%tsN=Bba|om?s*_DylN|AO_9{!QWW)96hYAwIsM&4jl?)8ysl%A=8OlHR0)+hoL<TL"
        "y|3*HyC=@cW1ur_2G7V;rjwcD@Y$Xzbf#E1^tTp_)3bXTBNzKN8ARn<IL}h6?5)&dfb_jySlm5P^H?F#eIg+GvI|Gtv*kTg1eb+F"
        "Fg$<}8m<oB)KR}qTR^}On^I%|Sz;31Cl(Mr{)EGM0O=X^ttElWnUJBcm9R+<d3Xt1vSOpY9u>HUnhtPJ-^HdYyyotnz6r&5d?I}0"
        "Y>F={M+KJE3!WaRLYK*O-h?M~0w-*OCS(F8T!JN30`)#7hezettS-an4nFk3kI8j0NF5%<=hhF!7B=<G@A^)!D_Kz$QH!QXilPYi"
        "JHrXIo18me{-(v0R$^{xeMe+$Mqy18AEnzp@eQ!8AE;hR5K++-N&PKFQ3Ne|A{XdNse)KmZYgi4H2YX&YDQsIO;Zo_PkjS|Y^&=B"
        "#>^Z8iGYlZ#!ZQRp|=IZ!XX$Yiu+`Y>cDZw(6A24Q5dnQ8O5Buph3<!1=zN}aiCKdm_+}g2*}9jqqwPMM8OzA`c2t^$GSHJg9E$n"
        "vq7ulTf93_I2eQGPZ^v5(dq&@_YDY{W|Bi^K7|Ej7$AG@R?ng=aC$Hbn|=UpKvNG8^AsEPwTtchH%yn7!3SL#Z+w1XOY!+L->T{="
        "<WopTm6YMPN8!DkS~jnqX*vs>?l@r+G$9i(;SwyN5~%kv@%)ol(;mO!^|bhDUPnuq;Wf0xSzbR&vhms(J6`e}ubr{urPz7xj2$m^"
        "p4ZOU@zNG}?Tj5SeUaDB*zq!!c<qcGFLRmK&e-vuyydkscD$$Wc<qcGFKdO}?y5JPT203FZy!pwy3OZud_p>BHVmJ}hi~C!qGk~j"
        "EtX2iDS@l`_=VID&8(PJMf4hGru9V5knAaON-V|+ol0%<%*QV{q`qrtW^U!koW*&iUY|=)^h8d7IZ+d_up~Z#X!f+2*utWwmN6<{"
        "s6r)xI;y^iVExDtzokf2R_e<OKEVQ%Vq?IbPXAjJ4q${xWjSc1co3G9oGlnGij2adTEzctDlZJKqplbpC6s+Z5t1wno0kJBOi%f{"
        "B55{7p)LrA<lIyU22OsmKizu}MrNH|CLDr6247T79DV%@0^&;`4VvWeNL7o9#0B!onTez0{g_CA^cWN#AK{UUBfWCqK{)*5kzFc0"
        "3P)|*O%<Yf6H#N=ked4uk`M_{*)syVa8FcgLefK2i0Xw%lD<HcXhEXMB_YKUQ)P8iOOJv&22@BLL-CAsg~zp~0+cWjl576y@-=ob"
        "cpJMI{Eb}<xjU%T*uhY#v4f#fV+TW}#tw!`jU5b?8ao&&HFhynYV2jG)Y#EbshNE(zJ%8g!_5&3hEvPtv*DlquRrFbH@9CmvY*U$"
        "a^z=H5+TtM8Bq}t(GUqy5CKE`?IX7RsO0>@#-_f}`NgACzo09GL`P&SDk35pXU@ebmdL7Wpy|Z^Rfo%?qDh@Rt8a8-esP-t1`Q=x"
        "f_mQ0Ai{xet)0Axh!heFh;SIbDr2m8CT7v)A&^x8F-K1@28SUuHTR8<Gsw=7pTC(zK!n4lIG)u`PU&DA3y6h7Fz$vYW|f;jbbkm("
        "bh65d;L9=Q1PNdg3y8ihilbOS`05CV9%TBu2nR4c?uI31m1z*;w9|OpJX2pRVM|U?Y#e@JgbNHBw7}`RK(T%Iu=tt437en^nScqG"
        "U<s8#{VGgtlT#ONs2m<Y7%DYn^suWTr-xk)Sv~A(IGf3p8_s5O<%YAFT)E+FCRc7ao5__M&SrAuhO?Pmx#4UkS8h0)$(0+<W^(0*"
        "vzhP9e{lVq`&_N-|FvJotea2V%ELs$oIe#`5}D4g9Y6C6?wFocbSC%IsR*JYGNNJ;5e<<Lg~Ryll7`5%^s4Hvo(cQTnV)}f$I$ew"
        "n$2QQsuHs3h>WOML_|ZarmJ~Md{TBveZy6Dro?Nydio~pizlofLI5_?w9*wUli9x~DEb=<iGWx*6o#BsJ@n*hTpd6z<y1r_r=?d^"
        ")o=pN1bII|+B=49D<IJ~hJa+KoQeo#ABseGy@2Qr5snVwV2rz-G+I;+27y@eDI%i?qp+f?1swAW#|98J)fNyv2I3@|0zWhSTV@8)"
        "SH{vGgyC`5lZGwwCUmvrvNBUd1qv}n%O|#G#YRKx$OK0}b^@md=;Lo50dI0o@Ptm_giX+dOu&Rou!KsWJ~30F6RPhrmG(BBj;MEZ"
        "==~geH^<{QdN)V>wBF5;Fr#;KB+lyH97#64n<IHn@8(Fc>)jlw^LjT&+Co5Y*<t!(U|;!B)4v`~W-K-TSKL(Q@{_l`r{iYXIn(>s"
        "_<Q+ta<s6VhUuC8!;kQ=P|*+xQ4j%+?xWHyC%2(vdS>OlI&M?@w1{Yk1imwBJI)8}otxi2_6rCNOU%iwb1AtE2NV?%5e<>h-=h91"
        "_iC5#rur^AEx)R!o5dHlk5B#h?4Q!-eVuVHmpcZDV|`yZ1j9mMfv_-G5QIPg_8B0Z2pW4hE_GpZ``AY@BqZjP3q<YYa=XG<TNjKx"
        "W1dcTpY95QPz-#o01Wkaz~C$eO$1!MGeH5>bc8T5H@~@k#0){f%#ceE%#cyrKe_DSebP+ADT2B~ghY3TfauN;jvU4D@SC6hf-D{Q"
        "xI($O2NXUUfB4<^Z{I~kr>5m|_!#kwDIOX{Dg(p-^pgMykKhQ6zzB<=2#ErD@a^Lte*Ej-e*Wd*H*SDDZbS4_#xo*XT6VZ4s&*o&"
        "Ns6up{nfoKcZ3N`I!dryR1S~w&z<|z`?T!cA^TfkUsn0b5qsQqGADwv+E+|Ro)hJ-On(%dmD4`7f9uo>X;|8|H2bMrP1>M#v#H@>"
        "#B^Mv<r_z7Kw9^vC`Tu8Wa7pVyF>c(SG&HvMNWaNDG~t@4#BYI-2lS<IdUNo02<@+)g`DQIw`-Pv8i{|zJ7G782GsOuD34-O=M-)"
        "GY2P^2!~)ayH26or0C=5n3&5aw)y0aiNFF7p#W$u-!eLGU*BSe2aky1Mc?GouJR~fK7Bwab%df)R0KsXj6@NQ35dER1R@;bldlEi"
        ";vO(U<AEU*YfQnX$s3wlMwnxBi#hnt<!Po0{1K?BOH>_%B~$_>Oo9X=?FKOdCR~CgR08#TW^#Dcef6{(yH6vLal`H-g09i7saYp("
        "a$#fh=)!S;YQ3a=*wVbTZoHT6k^^;gZCm4)VzIVJ>u;1&Skc(rHEN?e40X@I4j<r-XO52HHB-b#xdlTg7~;M<<ANY6Ii6%q=F#yp"
        "3^3?SCrT!O%EspIQJb9*PH2?IW!AnN;9Q;nPQb}2p{u_t9D<=^K7>Lbjs?QPU`XXL5EubciJ-cfX2yiDvCRlEahWx>1Fsf$&eU6d"
        "d;)@0hj0LgWOF6Sg{cw}-5nMX;ZPWSCfnf*4Py-54@AKZP*_eF94l>`2giNW9UI5{>-e@mI|o%zuz`w)x=;y}FbR^=LqH~A!X;Qj"
        "B~ZU-CWl9>r#`)|&#vo}>pUBM{6^15<EQm}G+{>1M-ylDd^E|X=cCDUdOn(B*YnZTc|9LZThQ~-^hKVJVkXLS(yL~pU!uEl4v=yo"
        "V}W&bzK_X;ymb(QvvhJ+P6sKe<(1+wG|l3@iJYi%U=Ht*#w~4M+u%eSIf3;ZBF(8W<&_Q1T_d9l>u|W3;<iNxzc!1*_LyV!KsfRY"
        "nK^jyz!drmx<Yr141yp8IxbNFxCqj5K149Su)YO^xZ>xp7WW(~+%SRe7RFdvwP08%6vP9#tgCnw1l<W10#y+b0djK)!A1z`^kfXr"
        "bJ|`lF7K(^79?5dkeQWLx$b$!j2t)|gB%Np?hN4ohNm|$)cCSuRIB`+(Q)SBCx7?(#^u=_mo~-1BRE1MFv21zLc$>0M7|>;=Mecw"
        "A_02Q_G;>r5DAd*cqpKdYZE>GnGd$}v34`pnZu*$ca<{~RAR6;{x|uj)qUTf_>!R&yvj_SBTrK&VGGq6_G)#8y+s{i?o}tbClG3e"
        "Sg!+dHfdK&a<kF7l`V6poUAF0TiTYU%`KZ7mUd0eMp3&}EuCX?Ye%QPoIh2E<~6#sE{#jumZpzSu48Mw{oO2`n44c&)zH$}J2q$E"
        "#!OJvY>Fd$Xk}G_2!{njC<H=%y-Q`AB~j4=Kwq5z3M#7_iC}~f*0ztqP*kh36ct9+&<r>PLtVydmH)#O3PR?@1aTs@qcE7m6g7b!"
        "MhuWd1Z7oplQ6=BeQi@QJcuQR=WVYScg~fi`KrJmCyHE{LLtFb866i8bjJM{;iwf3!En%Y)QB;?AFeR+2!n6dP7ciE69wDM5hEaz"
        "M8dDDM4u!mlKn6t!OwMdy?~4ehzz>>?)JP1o1h7qfC-mi36((oUYWSm`$Ib14KvW(_*!CqL(dkqm@qVrCZ$DbP}(y$XKqazW9CGv"
        "4mx_qH@1AZ#jHzBN{bp$8r-~jT!{W6BE7mFnaGKLO&z1-bO)-!sIX;V>D)&xt+fM0IP!%<FoZ(BRkT37H!ws1__8nn>qiJcGZD<L"
        "ZylgEE39rCm|8kL=kXYvRR<1BcL>F}P%y-UXhd<DQr#FqcY+Y;F#~|8M4Ck^V;r5GBLviD8HLp?Z37ciJE!7hJasLxpn!yP!W4-G"
        "M0bX82!{4l^aBk~H3Fy~au|cdZmB1j<4AF&XB0jc5aAFEp%4gR5CkG{o1;cl0`-;2#l$mJeHLEra8p^`YKNQ3>sCA5RAx8NQSoLJ"
        "o}=Q;C_G2Sn^Aa<iZ`S192IXy;W;YajKXtNycvb(sCY99?*+k|QFt#1-i(5`qL^l?pU>gu4yYfUHO+fHPTJG4NYb1xTEY@j^D7&="
        "dTeu?=|D}EQk$Annv@o$!MU3ln~00{W$CiYhK{bDS({q5uj!rITT=-MWVYG-TPNR*IaErb%A!{obNAh65Dge?MF>=H5`h5dp4<<M"
        "VgL?(a1vzJwDi83+TOFT9dcMmP$>V5fWv|z6nBI|Aaq9vgCJN4^q66Qq*M;EV1nUU8(S=g{j|^=W?_5p+)kar_l&oSf{srZ6ckCk"
        "E4PriqS>^yF^BF7!QiY!#t;gD5C-%@OnM<P@XKiz7Wd8_OmXaSO$z5L<NzZqf?^@Df<%6R<O&eC9M*&QpN5Bbi~K^D=;l;CF03a8"
        "F2=%o+#flOEhs9hl$2KvjBhm3N61qxElPtu#&h%Y(i%7B8x$6moK;ZQ(A7OYy|Q+2e6#dg(HD7(x`>OmMOrPUBHWf3!lRN?vr6k4"
        "n#gCzr|m2I7LfO)*XlkH20_q22SOkKx+g_H&KYV;6<Byw0zu@L*3}cmAYshew=5iP!fRa+!k{Bl1VNJFdW7IIKuue3|K!5*uA0$O"
        "M<mdw$S<uRicUo_J7?b{40f&u&Jfn3Vsk|7l7M)-j`cgEJWDv4O<{CNM+k+!4AF6ggh3a%pGw$W2ZMwPNRB#mP9y-C=fD$1Vgc!M"
        "2B9&AQ0UGO2xnJVAcWxx1R)Rrr@rAJ{U_xx?jrtznRvGP<>wk@>0~4M51bHo(^MfjeIIX#2=ez0&RTJk4|H`r5H%ugM5s14dHdb<"
        "8&Mf0i0HauyojiVC*<VSshFY7eYGwhTlk#Ma`^@-2n&PToS`Fcoe^fz7kN=PWPFe|IzBuhDUY91bPrMSx_^kr0;J#EH^3<##E^w_"
        "nnXd+VQE5O0kG(cyr^5mIYEaPWa=78om1Dy$2dlW5uz1COW(l6{L=O=<}!W?1!-xV<D*Da8VRRL0E8~Z14SYr!XX!7Trh;<9=aeb"
        "JShbjLLm^sAP6Af3-U<`1i+pCrLyV^;Bga5{#!E*GnA_1$k}i%i`@;U=-J({CdclEH92-StjV#vVNH(R4Qq1jZdj9Jcf*<-yBpTz"
        "*xj%u$L@wTId(U!$+5d(P0m`!@u8p~mz_yOi{Z@BwQ`F>lS_kw>$;}bj-@4ONIyMAGt!Es5osedF*%<a384~h$hNkRhNPX+TL&VE"
        "u;^N3Sv7%W)hthiPX<x>gF}gPYh*HNNgfP$%sG>8V<wlKIg@y}3w8aiMO?J0(@2|2B(~A?qACspTRuByfOsz5X!y+WAqrT#%2YBU"
        "2!Sb*%&9N(CGtxk>LR{o6z4mJ0HV?}i>jWtv<@f+hk_{MWo;hBbG*}=olSa!FYKKMf+8f%axKhxn?b^1!4Qglp%4gR;B2KO7eqN#"
        "ZJ@BPUz4KW6ul`3LLdO{^mW<u`8nL2-v7dxuAZ%82Z?_3fqw5n!i;|JLE@}_??IAHzxN<{PQUjc#jf9bkUFp5dyuxE-+Pe0sNZ{#"
        "v83O8kh#oNoSU-@Zo|newq|j)p!nR%&at&)^8{5|kw%=+u+F3IE=xP6pY6ollFG);;jxvqBbSL~U+H2q?rltzMOed&uE^@xLN>Fg"
        "405xjQ~#h~s?T%tOaA}%&itW?YYoGQRzbj!$|_4GC?ME?sGtoHpxUx1AeLRRmrb@S34s6_Sp;n%fQa`GzUMpN_f2L=LK2h&$#2>+"
        "=Xn@s-kiytd8bV%j0=ag-9#=|tMngZY60RC-a<Q%=me*|_MX@RonL;x3CbUrpsPy?+_-D2Z)=CQ13TgUvEab_LAf|rK2U{#j!*bv"
        "!V|rZ=me)`Hx`g(x>HNCEleofxOrEWWb}&9cIN^}z}Zr$+8O+HAx=X5dZd$wPJ=8+;u1-ek;IgH2|LR`qC{9U>MTeifCDM$3`igt"
        "{~Db5AsT#5RQI`kLz8p(1}K;ng3xL3xdTEiXfz>}*5#KL@Fm}2LU&B}yQR_})6Ayu3fJU@=~<QbekU~7!m=z?i5Wi3)lSb^$r?uw"
        "T}~#!mg!kVmDTqCap&r`xImQ~)3$1^*p@b>EyJ%Dk*MOz>iS**6LZAfG;>MK)0gf&3B`sW`8IT9vMwQYL;`kbsx63yFi3B!ptT}y"
        "9e8>7YMwlO`P#j_caVHV$0Xzg_WP{qhy)~_4ku~Z@Vmjv{r-{hc@OZkbs|t~cdzCV@F(3Hdk4y^mE{*YR6A)S5%drTzwoG75hhAw"
        "6N-=r?_|=rAT%=79;87QBtZ_OKn5fbi+oNK@X)ln#hv^*X>%_2THiuTH)YnQ#2j?0xlHMS+tg@N6VJMoGBzkk8=Z5d(6;JIN#CYo"
        "%kVSJgioESB#W(e_SO+WqZ&)`+2$oGL3K>u5o4^boYr<%5{+QHnX-({-r6%NQZl!+ys^1U5I4Uh3FfLd1NRbkuE9s5(y)}HDqZv6"
        "l}R|P{Gf(cq%{C;%;C~zTW(%yc}-(;=fITUZ$Xiid3D{Z>Pb?5dlJEasctIafwKigcu$juPD5BE!g*u0Ne^+bkjJo6QUn$xK@Oxq"
        "1|$$8e18{aai<WS4io;maQzM3e<+%RI}jEJ+<7Q=!d-_O^Ki%ErVA1f?l_bzKmx)YhtfqzK)B;j=7t1>I}W#&AOYcyL-{f!Alz}N"
        "Sb+qDI}W$sLIT1ahhN`80>T{!s|OMgu2lo~z+uiQITqq{PE1>>T1Mun500ZuUF@doq~#5hVZu`-duHdiaqCDc;LH{sjbOyu+0DE6"
        "XlP+eu3Ia<2`?fU8FkFR-}Vxe=S*585eY~<{C-hB$qqOjO~SJB%I-CF4NWg>Zpo5XXk3$(i{pa14p3qel86K(9^r^aFk%r(khH0G"
        "O@QH>y`d=$yBgqqBeEw&;C*c**%djtq(K%W5x{{I$N&T`W+{^Z6v!6_jY45C6bGp=o0H2kR#F%;Dx`$uKni342g~Lbyc&-bY=Ir%"
        "a?8I5X^;g;9O0m>Kl%PHR*-23)doscnnV~5%D&4bpOFyq?~|2XF|0O1A?YJ@0@*;);f#)x4ss3C4ss0>4|0v0luou8&N^qJ`j9~F"
        "A-=LV_~|TL?|c$H5OTxU_eLAg&-3Ww$Kl-u&iSNdvlTa?Ei`pSk@Uk6VGatqTiSXZPH(Bb<Mq;hQnE>+h{S3HA`W4QqJwbB4<gd%"
        "GP2|=yL-nR&K+-QnZ2oFV0vj&fKml16W@eZM<5;Nma0XlvtI`x2JBW~+yTa@gaoQ3DV1$T9Rn{G1^+V$Sm!vxP^1o<>PE<;plg|b"
        "V=^HTod;=<1xb(tDUbmPoB_VyHn_MGI3->bR?sfo(x&oK&*`{X$>QKuCB;r&Rf7GOILG5vB_#{Is-$$0SCy2xc~!}+C0<ohzRasi"
        "Dpq(^$?dnis^r&qysE_N;Z-HtIbD%OiLxX5l`N)o8`Z$^L{3w1scm%2u$WTQ;VE?IycZ~u^<5H!5Nt#Qs*Dqy;woE9Pw$+VXG&BE"
        "WpO$PF?6w=QIrF(Gw2_fa&2sxE(7O|O-v8x=2wA4ARUJ=MA@Y)U4rngB8EU@76mMfD?#`m)aPvNUrxQE@Est)$FKN}q4g46NTpfR"
        "Tem<Wc*UKPrt=^TzvY*tKn5i6WAb4dqp7&myC_w=XW8leCI42Kbl8cBeVEvVi9MK*fY^fx35Y$Ikbu~O2?>Zjn2><jg9!<UJ(!Sy"
        "*n<fPh&`B)fY^fx35Y$IkbsbVkb01Jy0^}U&>v?it{+i9ysz5AUx9C`smNB}H-Zm-N0MwB1|f(b0TgdAr?S<H?1LH~9Vu9}=^(@)"
        "1hkO>qSW5h**`VCv3YPg)szKK-wV*V^Zib?W>$zC!VrZZDN55ppd14<kqNBl@)6p#ENi_W=a1{4`Ru<z0xEvBy{Wyke`0ESJ*dOB"
        "B0&zkyGcQ5>+>m`56OWP$lx<PQJzI_s43`r7QO>1pn-lO6wE_jzMT#iabUd))n;0&lgd7c{)BvoDxV~NjieAHU6h-bU`96s?Mre-"
        "Hw*1c@othRcay*pjw8BB{8W<|n@Iu}lc;)0Vv!9ieWJwYGy0e7fBz?P7hm1mnRmiVr+CuElP;cg@uWK&Nk{Lhk?TuvZ3(6uT+?E@"
        "!F4UB8(iCBx<U3~x<U3~x<U3~x<U3~x<U3~x<U3~x<U3~x<U3~x&?X%S3K!XDCs2HjYkpC^~bP^{?sr2Lb!bOaoo^IaG5lb@q?W~"
        "p|k0Pi3*?3+Q=P3Nt2UyQGI0=sng)Z)S`QHSM9a(1<aED=B>^R)B?@v;*CsE?JMzhkc3wi5Uj66{JMn?o=JgGLrsaQr3Bf8CNhCf"
        "A(y|#J4O5ePl(2yj^z|jx_HvXlP;cgXCvv1SFdp0iU|kTt(b6-dYEvKdYEvKdYEvKdYEvKdYEvKdYEvKdYEvKdYEvKdYEvKdYEv2"
        "u3qCwcdVo%vY~a(4|?!eY;K?9@;M2PBA3sc)5zEK3q{!_P@H^Yr#kK-^kdckO|-Ogy4ZUb3|pE^zIc=WA<Z=B3BRKWzahgRva1^V"
        "9P7zxCaWBY2BLA4hyF*o-&ZvVjbR(f%&x3zZ0Q?txOS3-D-5I?hlZh1RD;N>fI@$TC*AT%{a5}fPvkpeBsl}ots)p5E@Bg!$OQfo"
        "xyoa)XO!>n9FIF4?R1#XubI=yXZ)j{bf=<=?oM@U+rZfT`)!ea!c_()j>9@M42`0#f(x_R39!%y2iUu9?E_;I046SBeH|qL{gIeZ"
        "a>8fMS>*>yleklGr}E#27C(GSI0tDL)4g;wuZwUNr_2N~-%`W{aH#3VgU}dCzRlAhG)DOUPy`K``O^KVzO}7)z!3(Sz{DjiQ3)Dz"
        "OgL11Ts~>e7N74_M&H928L{Z}_~o#B<<nuPUNY@sy-mGH)xa5`pw3}vsH?K~PI$cj8tN)(7#c-42#p~ogK`XyH^Pd|I5P+nj$Y>S"
        "F?!bdO3mg8d#Jx1j7g^}Qfkz7e67QTk$6vCpq{$+{t4&WcAELJzNk*MEo~ZUPaU#uR8}|G2}UeJ{Rkv|H60(basJVKKCgAnZ)d{k"
        "mp7%2UDKP&rLoq{9$fChVNxpFu^hVzHEr&l*4{cL?R*!q&|BxFj>{mub-FFZhR|ErJL+(4r}`Q)vCoYvGL=TRu>YZzXoWksi26}U"
        "+GBWISzQq42jvIofjcWsWlaM!TdRs$N?<i=4(|>kXK-URF!SY}@mUJYIoV<-b56F{$()ldb~5K=i=E6l*<vSiPPW*|oRckfGUsHA"
        "oy<AeVkdJ>w%Ey>3*2KDTI`uD)oo+O@RJ+UwzMg2NgHani=eSC21%Wh%b!D{5sX-b3WuaUW{q4veB=C+;H&3eC+NcG;BH`>obum0"
        "Ur3|M>bka`5tdSat)Ob5ZB|Z&fI=pf5!5&-K8ntoGV$~8b(k<~xMPdiCp+zA{>e@|nSm$YYG(?i0>xMFS=Wc1c3DNV32mWiV4_yL"
        "^bAW?T~8l$+L_F>1#Lh-f4ojRW&Di;B3O=(&=CmmoyQMUk+PvIrHb>vC*N;dTvVM#obzkpSlz7YnB4f_Q%f<r^|6~!dw8|5`;+uz"
        "J-e>rQSX){?|EbtSJk!l2sw|mV>xy+s0p)cz66ZTE8g$W0c8?D9a;U;*%&|2Q4Cx@hU5J2$3H4f)X5WzPOhyKQ&C<0$e2gDbp7Yi"
        "?De-H_^}?_u^hW8=Rd3Mc<HTcx~jby_F}DfIn}=px!hZyMfMg|)z$ZndFaX-5|CHwLEb^qVIo4(VIo4(VIo4(VIo4(VIo4(VIo4("
        "VIo4(VIo4(VIo4(VIo4(VIpE0ViNja#}dXAFvOpZ_&^Cb{${e-+7dBD$I$jT6Ck4T10AiQbNK*{^CRIOl^UUYIJ0jxD=u3p<|1o-"
        "i@Lbho1?9dZHm-Il|0gfMN}TY53$MB!jN28g-rrZ$RhPnr|;E23M+;W#d({OW-huR)OwC|J4|rLLT6NvIbfhBl~8^r;s%wVqhgJU"
        "rNyBeUN?Gx3YB#1ijV`-xHN1;qlVO8awM0JrZ_*kd|wZeYHdf@PX9T+R90C-^Wemyd+&1qH888`UQSBOu++CWJnYAM20NBJ|NJ-B"
        "tJPMjEE(Kbjm@N3PTAdt=BE>ri|$P+$8M}9&GKs=bx$vUNi$_wY(mfJ$!0xF0aeiv%XxR>Sr~p6#>%K69`Q$TmFDd@KdO9xF&HhU"
        "tg@y7mp7Q%t<IS*SFF9OnhX?vtjBgN2W|;hZ@<fv^HJ1eJC<WNleQ(UhsEF=DXVU3ADD2hdkt=^cB`iI#mv^1lq(i%Pw(nB`>~$E"
        "j^!@?dvq4Yz?$dWYq;vUv<%lh-@A`1pPQQH>dB`aa`p4z5H6vdoWezvi*8&4{b5tCg4QO|w;MIQqwiaA`52A!&o)1!Z2%R1QoRW~"
        "WS65<*d&MuPG|YrlvbluJX`t-HwGKpo(_yU*LGl{nkWn(3Ppoqx2|T7_1KQ(*iG3>tj1<6hF<&do=5ch?YZLBy|nW6a(YI#rL@Wh"
        "c0;2M=h_FK;9<i0scNPQ{C^^8Y6&#fMzT4K;b=7ennyQQZgndSN2AeT!Nv-!q$LPfd6GQNk21f~6P`ihaeGqKT57A(>ZaDgg^fLW"
        "E9}EJh0R0mgXAmb%9c!DT?!huX<Lb0thb*)dTeKqV>eb~GZr&=m4H{<;P}GY#vYpe{P6jkYxkSGhGyKKg`de>*~5a$E@VH}!!ujx"
        "DLaqtSdQITP1$K|CdD8XPg9H4$)sX*#|pQ&%0E|m&t9A#RsO5ZBy&&r66ZpzvSJ}sX_O|TNoH_iHvx5i%ddU*YIgG=>5927L@l-w"
        "QkN*KwOP$>57ZTT!i>ef_^yM|i?wp^wu>B8)c*V@zoNGD*{d1h_eJDjUC)T>v!vSKrwK!0_Y>P0<P2^GHD!;1S)jRMY+X0g?4Bm~"
        "G`GjA47|vosXfi?X=1;v&#PmP72)}EY%ZT+aej398z(KG<3AqGvDQBso!|J7$d}4`BNjT!$DqSDEW<9W!X|h(S)JMWwU4`p-3Mto"
        "xs~<yC%vPu=ihI95VPH1!0?SeHbId640@UeD1;olv6`}**o?&tUT@#!<<~xV-2GzMz4A59oRfRA(kASl_Kv@v_kf?6?_Os?Wfzj)"
        "VZzQS=mFIKJ>vG5sE!cfW9TZT@;%ZSW2@V#qRk&#{FGt~U*cR~3zjfAu!1lsu6r`ECN=nug7E@7x8l*z%f;n`6chOw^w^H&*e&t;"
        "-v&FDV>eb~Gu}7FCH5!%6Rx#gX~%Nx#%cw%kGh6l&Mq$RAEe*|b8`2w9^0`TyX_U8OT2Xb&%Yu3*^cGdZIRtrjm@%3?%3Oe+iTa_"
        "_AbjA+;R)bYacxpa#OR*Tf$BxvpBa|Pv&FH_i4pK9zr9Rwu>wL^UhCu*AYy3Wy@LO!byf~c&$?O__H7Ft^E->umT&fKuAZarBX3a"
        "o*}F4oSNPI*Z@AG;*wY>nG`2bO8h5RmmZ+RMl59TVI8*FJFjh^^H_>WMuv(ZjSDJjA9oH<&3<6Fv4z#$gbSCFOhr-;i=Bnu)#v}R"
        "Ap5bN!OkGZZU(g~R#ShMh<R6WUzl|XwZ+YkpM~2KA?I9J^`c$6vh$?f#jAg+{8$g|WRG-g=VPP|T;G3$@Xyw8m~e)iB`&9el1NeF"
        "yZ772j_1G%Y`_A+`6c!GTr6vPHsk)d-_|}h?op+p?}7cha3y^1FLYuhHew<6QT7Py=!&nrdl!69yq4URHi?>G<Xp@vt7+<dHZ9yf"
        "iM=bPd!99+cPW|llszWxF8=YCNN@IIJ+@Q!7RwpjSdE{k0W~|iu^OBGn^z#rnmeDpn07CJ{B$VfM#jb$q}>Iz9@~9Ack$sLf4u`g"
        ")>A%N*ly)8;eYDRt`PI_WIDStT6(sjw@dpsW2u8U3ye)R;_y4^?ILO|A`+Y#KPpZ86g{)ysEsBc`=Erx<<Kn(W|Iu<Pf~*|Sb`i9"
        "lG(vx>vMY9gEfRjerauE*TD3`<{p@sR8<MpEMoBR)f2p$HTGt)8>=b%hs{__dSzOwZ0&uH9q+#+$8KrnUvu(H@6|STNWG8fm(G3$"
        "J+@=Hg2%6B6Qv!?8QfUSU?#<~g;`zSh{Lnv{S)NaP5kQ#xBm*cTeXdkgx#dj+md=>UuUtNjrG`$<>ZbNa)*fqId&6jSaic`A7#6t"
        "NXn{VnUmMwB%0y&%-ZLox${56?V0rhi{rvoxIMG+rP%pX2Hc+caCl=r^ZuyJ$(ydMnlYJ^B@5ZL<1!~p7jqs=$eb*5=RSNbbMn^G"
        "wcjRXPL?m{*`{PpR;=XLP0O6T{kEWfM&{(N?+P1ccdZ^@yP@w-;njVe>~`Uw$3HSjn@pUFJV%WNKfk79k{!b8jT=tm>H)A|iB4@f"
        "j7H&-Y}L%Z(>A_J9;{)$mVdvdqjPe46XrIoQl#ym^NFwrXmB)k52u-bxejMHq#}E<7F!vlF5!O3w%%zO9e=<29L3m6B<+9Sh<$y("
        "rcvbT<g|OA{jRVd>#?0dPP)Aka<^H|;Kpif24V?dW=hW#X4Ne{qvOuipY?LW?X8fzd%xzXv|DiR?eC(Vh*Z`y*s&bCRdf%3WjSTX"
        "u^XyEV3Qh}olCw9W)`8=&>}7b{tr$+C@%"
    )),
}
# the layout of a class without a stagger (sg 0): seg0 and ZI segment costs of one chunk (us), seg0's scaled by bal
ZX_K_T0, ZX_K_T1 = 1.408, 3.39
# per arch: the classes, each (heads, least length, most length, least / most 1-token sequences, zx_ns, bal (milli),
# sg (milli: the stagger of the segment ends; 0 the even layout), schedule, tau (milli), sigma (milli), run, plus
# ZX_MI (256) in the run word for the multi-item layout). A class is one row of the slow-gate set, its length range
# the quarter below the row's length.
_RR, _LS, _SG = ZX_SCHED_RR, ZX_SCHED_LS, ZX_SCHED_SG
_ZX_CLASSES_SM103 = (
    (10, 6145, 8192, 0, 0, 4, 1000, 2000, _RR, 0, 0, 1),
    (10, 6145, 8192, 1, 1, 4, 1000, 2000, _RR, 0, 0, 1),
    (10, 6145, 8192, 4, 4, 4, 1000, 2000, _RR, 0, 0, 1),
    (10, 12289, 16384, 0, 0, 4, 1020, 2000, _SG, 2200, 2200, 4),
    (10, 12289, 16384, 1, 1, 4, 1000, 2000, _RR, 0, 0, 1),
    (10, 12289, 16384, 4, 4, 2, 1100, 3000, _SG, 2200, 2200, 4),
    (10, 24577, 32768, 0, 0, 2, 1065, 2500, _SG, 2200, 2200, 2),
    (10, 24577, 32768, 1, 1, 2, 1100, 2000, _SG, 2200, 2200, 4),
    (20, 769, 1024, 0, 0, 4, 900, 0, _RR, 0, 0, 1),
    (20, 1537, 2048, 0, 0, 4, 1000, 2000, _RR, 0, 0, 1),
    (20, 1537, 2048, 1, 1, 4, 1000, 2000, _RR, 0, 0, 1),
    (20, 3073, 4096, 0, 0, 2, 1100, 3000, _LS, 1000, 1300, 4),
    (20, 3073, 4096, 1, 1, 2, 1000, 3000, _RR, 0, 0, 1),
    (20, 6145, 8192, 0, 0, 2, 1100, 2000, _SG, 2200, 2200, 4),
    (20, 6145, 8192, 1, 1, 2, 1100, 2000, _LS, 1000, 1300, 4),
    (20, 12289, 16384, 0, 0, 2, 1050, 4000, _SG, 2200, 2200, 4),
    (24, 769, 1024, 0, 0, 2, 1000, 3000, _RR, 0, 0, 1),
    (24, 1537, 2048, 0, 0, 2, 1000, 3000, _RR, 0, 0, 1),
    (24, 1537, 2048, 1, 1, 2, 1100, 2000, _RR, 0, 0, 1),
    (24, 3073, 4096, 0, 0, 2, 1100, 2000, _SG, 2200, 2200, 4),
    (24, 3073, 4096, 1, 1, 2, 1100, 2000, _SG, 2200, 2200, 4),
    (24, 6145, 8192, 0, 0, 4, 1000, 3000, _SG, 2200, 2200, 4),
    (24, 12289, 16384, 0, 0, 2, 1070, 3000, _SG, 2000, 2000, 4),
    (40, 1537, 2048, 0, 0, 2, 1100, 2000, _SG, 2200, 2200, 4),
    (40, 3073, 4096, 0, 0, 2, 1000, 3000, _SG, 2200, 2200, 4),
)
# the SM100a classes (B200): each row's best layout and schedule on SM100a
_ZX_CLASSES_SM100 = (
    (10, 6145, 8192, 0, 0, 4, 1150, 2500, _SG, 2200, 2200, 2),
    (10, 6145, 8192, 1, 1, 4, 1150, 2500, _SG, 2200, 2200, 2),
    (10, 6145, 8192, 4, 4, 4, 1000, 2000, _RR, 0, 0, 1),
    (10, 12289, 16384, 0, 0, 2, 1050, 3000, _SG, 2200, 2200, 2),
    (10, 12289, 16384, 1, 1, 2, 1050, 3000, _SG, 2200, 2200, 2),
    (10, 12289, 16384, 4, 4, 2, 1000, 2000, _RR, 0, 0, 1),
    (10, 24577, 32768, 0, 0, 2, 1050, 2000, _SG, 2200, 2200, 2 | ZX_MI),
    (10, 24577, 32768, 1, 1, 2, 1050, 3000, _SG, 2000, 2000, 4),
    (20, 769, 1024, 0, 0, 4, 1100, 0, _RR, 0, 0, 1),
    (20, 1537, 2048, 0, 0, 4, 1100, 2000, _RR, 0, 0, 1),
    (20, 1537, 2048, 1, 1, 4, 1100, 2000, _RR, 0, 0, 1),
    (20, 3073, 4096, 0, 0, 2, 1100, 3000, _RR, 0, 0, 1),
    (20, 3073, 4096, 1, 1, 2, 1000, 2000, _RR, 0, 0, 1),
    (20, 6145, 8192, 0, 0, 2, 1100, 2000, _SG, 2200, 2200, 4),
    (20, 6145, 8192, 1, 1, 2, 1100, 3000, _SG, 2200, 2200, 4),
    (20, 12289, 16384, 0, 0, 2, 1050, 2500, _SG, 2200, 2200, 2),
    (24, 769, 1024, 0, 0, 4, 1000, 2000, _RR, 0, 0, 1),
    (24, 1537, 2048, 0, 0, 2, 1100, 3000, _RR, 0, 0, 1),
    (24, 1537, 2048, 1, 1, 2, 1100, 3000, _RR, 0, 0, 1),
    (24, 3073, 4096, 0, 0, 2, 1000, 2000, _RR, 0, 0, 1),
    (24, 3073, 4096, 1, 1, 2, 1000, 2000, _RR, 0, 0, 1),
    (24, 6145, 8192, 0, 0, 4, 1000, 0, _SG, 2200, 2200, 4),
    (24, 12289, 16384, 0, 0, 2, 1050, 3000, _SG, 2200, 2200, 2),
    (40, 1537, 2048, 0, 0, 2, 1100, 2000, _LS, 1000, 1300, 4),
    (40, 3073, 4096, 0, 0, 2, 1000, 3000, _LS, 1000, 1300, 4),
)
ZX_CLASSES: dict[str, tuple[tuple[int, ...], ...]] = {
    "sm_103a": _ZX_CLASSES_SM103,
    "sm_100a": _ZX_CLASSES_SM100,
}
# per arch: the block costs (milli-us per 64-token block) and intercepts of a ZI segment (B1, C1) and of a seg0 row (B0,
# C0), and the chain model's M load and X publication (milli-us)
ZX_RATES = {
    "sm_103a": (9540, 15600, 4560, 5000),
    "sm_100a": (10060, 21400, 4860, 6000),
}
ZX_MLOAD_MILLI = ZX_PUB_MILLI = 1500
ZX_S0_BIT = 1 << 29
ZX_ZI_BIT = 1 << 30
ZX_T_TILE_BYTES = (
    2 * 64 * 64 * 2
)  # one chunk's T tiles (tile workspace, per item and chunk of tcap)
ZX_C_TILE_BYTES = (
    2 * 64 * 64 * 2
)  # one block's c tile (workspace, per item and block of tcap)
ZX_STATE_BYTES = 3 * 64 * 128 * 4  # one item's end states
ZX_XSLOT_BYTES = 2 * 64 * 128 * 2  # one X image slot
ZX_TMAP_SLOT_BYTES = (
    128  # a CTA's tensormap slot in tmap_ws (the mode word follows the grid's)
)
ZX_TABLE_ALIGN_WORDS = 32  # the C program's items start this many words aligned after the ZX program's in one table


def _zx_programs(arch: str) -> dict[int, str]:
    """``key -> program`` of the routed ZX programs of ``arch`` (dense FP32 block builds with zi exact, zx_route): the
    key zx_ns, plus ZX_MI for a program of the multi-item layout (zx_mi: a ZI CTA may run two ZI rows; the chain reads
    the item list), the program of a class whose run word has ZX_MI (``_zx_key``)."""
    out = {}
    # the records (the route tables list the programs a select rule reaches; a ZX program is reached by ZX ROUTE)
    for name, record in MODULES.items():
        build = record["build"]
        if (
            arch in record.get("arches", ())
            and record.get("body") == V6_BODY
            and build.get("zi") == "exact"
            and build.get("zx_route")
            and v6_state_form(name) == ("f32", False)
        ):
            out[int(build.get("zx_ns", 1)) | (ZX_MI if build.get("zx_mi") else 0)] = (
                name
            )
    return out


def _zx_key(cls) -> int:
    """The ``_ZX_PROGRAMS`` key of a class: its zx_ns, plus ZX_MI when it takes the multi-item layout."""
    return cls[5] | (cls[11] & ZX_MI)


_ZX_PROGRAMS = {arch: _zx_programs(arch) for arch in V6_ARCHES}


def _zx_c_programs() -> dict[str, str]:
    """``program -> its routed twin``: a routed call launches the probe, its C program and its ZX program, each the
    programmatic dependent of the launch before it, so its C program is the plan's program built with the grid
    dependency wait (``pdl_wait``: the same build otherwise, its record's launch programmatic)."""
    by_build: dict[tuple[str, tuple[str, ...]], dict[bool, str]] = {}
    for name, record in MODULES.items():
        if record.get("body") != V6_BODY:
            continue
        build = dict(record["build"])
        twin = bool(build.pop("pdl_wait", False))
        if twin and not record["launch"]["use_pdl"]:
            continue
        key = (repr(sorted(build.items())), tuple(record.get("arches", ())))
        by_build.setdefault(key, {})[twin] = name
    return {
        names[False]: names[True]
        for names in by_build.values()
        if False in names and True in names
    }


_ZX_C_PROGRAMS = _zx_c_programs()
_ZX_ON = os.environ.get(ZX_ROUTE_ENV, "1") != "0"
_ZX_TABLES: dict[tuple, Any] = {}


def _zx_index(classes: dict[str, tuple[tuple[int, ...], ...]]):
    """Per arch: the most 1-token sequences of any class, ``(heads, 1-token count) -> classes`` (those whose
    program ships), and those classes in table order (the native zx_route's words and tuples)."""
    most, by, shipped = {}, {}, {}
    for arch, cls in classes.items():
        progs = _ZX_PROGRAMS.get(arch, {})
        most[arch] = max((c[4] for c in cls), default=-1)
        table: dict[tuple[int, int], list] = {}
        for c in cls:
            if _zx_key(c) not in progs:
                continue
            for d in range(c[3], c[4] + 1):
                table.setdefault((c[0], d), []).append(c)
        by[arch] = {k: tuple(v) for k, v in table.items()}
        shipped[arch] = tuple(c for c in cls if _zx_key(c) in progs)
    return most, by, shipped


def _zx_route_words(
    shipped: dict[str, tuple[tuple[int, ...], ...]],
) -> dict[str, bytes]:
    return {
        arch: b"".join(struct.pack("<12q", *c) for c in cls)
        for arch, cls in shipped.items()
    }


_ZX_MAX_ONES, _ZX_BY_KEY, _ZX_ROUTE_CLASSES = _zx_index(ZX_CLASSES)
_ZX_ROUTE_WORDS = _zx_route_words(_ZX_ROUTE_CLASSES)


def set_zx_route(
    on: bool, classes: dict[str, tuple[tuple[int, ...], ...]] | None = None
) -> None:
    """Switch ZX ROUTE on or off for later launches (and replace the class table when ``classes`` is given); the
    cached launches are dropped."""
    global _ZX_ON, _ZX_MAX_ONES, _ZX_BY_KEY, _ZX_ROUTE_CLASSES, _ZX_ROUTE_WORDS
    _ZX_ON = bool(on)
    if classes is not None:
        _ZX_MAX_ONES, _ZX_BY_KEY, _ZX_ROUTE_CLASSES = _zx_index(classes)
        _ZX_ROUTE_WORDS = _zx_route_words(_ZX_ROUTE_CLASSES)
    clear_plan_caches()


class ZxLaunch(NamedTuple):
    """The ZX program's launch of a routed call: the program, its grid, row count and item words, its tile capacity
    (``tcap``), the bytes of its tile workspace and workspace, the byte offset and count of the workspace's flag words
    (zero at launch, left zero by the device), the call's long sequence ``q`` (the probe's), the call's one item
    table (the ZX program's words, then from word ``at`` the C program's: one upload for both), ``q``'s tokens
    ``q_start .. q_end`` (the host offsets: the probe's window bounds) and the joint table's cache identity (the
    call's plan key: the table is a function of it)."""

    name: str
    grid: int
    num_items: int
    words: bytes
    tcap: int
    tws_bytes: int
    cws_bytes: int
    flag_at: int
    flag_bytes: int
    q: int
    joint: bytes = b""
    at: int = 0
    q_start: int = 0
    q_end: int = 0
    ident: tuple = ()


def _zx_match(data: bytes, width: int, H: int, arch: str, total: int):
    """``(q, class)`` of a call in a ZX_CLASSES class of ``arch`` (one sequence of more than one token beside
    1-token ones), or None. The lengths are clamped as ``_V6Batch`` clamps them; an empty sequence or a second sequence
    of more than one token is no class."""
    cu = array.array("q" if width == 8 else "i", data)
    start = min(max(cu[0], 0), total)
    q, length, ones = -1, 0, 0
    for i in range(1, len(cu)):
        raw = cu[i]
        ln = min(max(raw, start), total) - start
        start = min(max(raw, 0), total)
        if ln == 1:
            ones += 1
        elif q >= 0 or ln == 0:
            return None
        else:
            q, length = i - 1, ln
    if q < 0:
        return None
    for c in _ZX_BY_KEY.get(arch, {}).get((H, ones), ()):
        if c[1] <= length <= c[2]:
            return q, c
    return None


def _zx_layout(blocks: int, P: int, cls, arch: str):
    """The seg0 span and the ZI segments ``[(cut, span)]`` (blocks) of class ``cls``: the staggered layout (segment p
    ends sg (P - 1 - p) us before the last, seg0 with the first), or with sg 0 the even layout (ZI segments of one
    span, seg0 the rest, the spans from the chunk costs); None when no layout of P segments fits."""
    if P < 2 or blocks < P:
        return None
    if cls[7] == 0:
        t0 = ZX_K_T0 * (cls[6] / 1000)
        s = 3 * blocks / (ZX_K_T1 / t0 + P - 1)
        sb = max(1, math.ceil(s / 3))
        ab = blocks - sb * (P - 1)
        while ab < 1 and sb > 1:
            sb -= 1
            ab = blocks - sb * (P - 1)
        if ab < 1:
            return None
        segs = [
            (ab + p * sb, min(sb, blocks - ab - p * sb))
            for p in range(P - 1)
            if ab + p * sb < blocks
        ]
        return ab, segs
    bal, sg = cls[6] / 1000, cls[7] / 1000
    B1, C1, B0, C0 = (v / 1000 for v in ZX_RATES[arch])
    B0 = B0 * bal
    m = P - 1
    a = m / B1 + 1.0 / B0
    acc = 0.0
    for p in range(1, m + 1):
        acc += (m - p) * sg
    b = (acc + m * C1) / B1 + ((m - 1) * sg + C0) / B0
    E = (blocks + b) / a
    n = [max(0.5, (E - (m - 1) * sg - C0) / B0)]
    for p in range(1, m + 1):
        n.append(max(0.5, (E - (m - p) * sg - C1) / B1))
    tot = 0.0
    for v in n:
        tot += v
    n = [v * blocks / tot for v in n]
    cuts, acc = [0], 0.0
    for v in n[:-1]:
        acc += v
        cuts.append(min(blocks - (len(n) - len(cuts)), max(cuts[-1] + 1, round(acc))))
    cuts.append(blocks)
    spans = [cuts[i + 1] - cuts[i] for i in range(len(n))]
    if min(spans) < 1:
        return None
    return spans[0], [(cuts[i], spans[i]) for i in range(1, len(n))]


def _zx_sg_model(ab: int, segs, cls, arch: str):
    """Model end times (us) of the staggered layout: the seg0 / ZI CTAs' ends, X_p ready, the tiles' readiness."""
    bal, sig = cls[6] / 1000, cls[10] / 1000
    ml, pub = ZX_MLOAD_MILLI / 1000, ZX_PUB_MILLI / 1000
    B1, C1, B0, C0 = (v / 1000 for v in ZX_RATES[arch])
    B0 = B0 * bal
    f = [C0 + ab * B0] + [C1 + sp * B1 for _, sp in segs]
    m = len(segs)
    a = [0.0] * (m + 2)
    a[1] = max(f[0], f[1]) + ml
    for p in range(1, m + 1):
        a[p + 1] = max(a[p], f[p + 1] if p + 1 <= m else 0.0) + sig
    r = [0.0] * (m + 1)
    for p in range(1, m + 1):
        r[p] = max(a[p], f[p + 1] if p < m else 0.0) + pub
    return f, a, r


def _zx_result(
    name: str, H: int, q: int, grid: int, n_items: int, tcap: int, P: int, words: bytes
) -> ZxLaunch:
    """The ZxLaunch of a table: its workspaces' sizes from the rows, the tile capacity and the segment count."""
    tw0 = n_items * tcap * ZX_C_TILE_BYTES + n_items * ZX_STATE_BYTES
    nflag = n_items + H * P + 1
    xs = (tw0 + 4 * nflag + 1023) // 1024 * 1024
    return ZxLaunch(
        name,
        grid,
        n_items,
        words,
        tcap,
        max(16, n_items * tcap * ZX_T_TILE_BYTES),
        xs + H * P * ZX_XSLOT_BYTES,
        tw0,
        4 * nflag,
        q,
    )


_ZX_NATIVE_HEADER = struct.Struct("<5i")
_ZX_ROUTE_HEAD = struct.Struct(
    "<2i"
)  # the native zx_route's q (-1: no class) and class index


def _zx_routed(
    name: str,
    H: int,
    q: int,
    out: bytes,
    data: bytes,
    width: int,
    words: bytes,
    ident: tuple,
) -> ZxLaunch:
    """The ZxLaunch of a routed call from the native ``zx_route`` result ``out`` (its class's table), with the call's
    one item table (the ZX program's words, then from word ``at`` the C program's ``words``: the probe's source; the
    ZX launch reads the table from its start), ``q``'s host token range and the table's cache identity ``ident`` (the
    call's plan key and class: the table is a function of them). The sizes are ``_zx_result``'s."""
    head = _ZX_ROUTE_HEAD.size
    grid, n_items, tcap, P, _n = _ZX_NATIVE_HEADER.unpack_from(out, head)
    zw = bytes(out[head + _ZX_NATIVE_HEADER.size :])
    at = -(-len(zw) // (4 * ZX_TABLE_ALIGN_WORDS)) * ZX_TABLE_ALIGN_WORDS
    tw0 = n_items * tcap * ZX_C_TILE_BYTES + n_items * ZX_STATE_BYTES
    nflag = n_items + H * P + 1
    xs = (tw0 + 4 * nflag + 1023) // 1024 * 1024
    q_start, q_end = struct.unpack_from("<2q" if width == 8 else "<2i", data, q * width)
    return ZxLaunch(
        name,
        grid,
        n_items,
        zw,
        tcap,
        max(16, n_items * tcap * ZX_T_TILE_BYTES),
        xs + H * P * ZX_XSLOT_BYTES,
        tw0,
        4 * nflag,
        q,
        zw + bytes(4 * at - len(zw)) + bytes(words),
        at,
        q_start,
        q_end,
        ident,
    )


# the native zx_route and v6_zx_launch of the loaded chooser (resolved once; None without it)
_ZX_NATIVE_ROUTE: list = []


def _zx_native_route(native):
    """``(zx_route, v6_zx_launch)`` of the native chooser ``native`` (each None where it has none)."""
    if native is None:
        return None, None
    if not _ZX_NATIVE_ROUTE or _ZX_NATIVE_ROUTE[0] is not native:
        _ZX_NATIVE_ROUTE[:] = [
            native,
            (getattr(native, "zx_route", None), getattr(native, "v6_zx_launch", None)),
        ]
    return _ZX_NATIVE_ROUTE[1]


# the item table's first byte in v6_zx_launch's result, and the size of its last words (the C program's launch header)
_ZX_JOINT_AT = _ZX_ROUTE_HEAD.size + _ZX_NATIVE_HEADER.size
_V6_NATIVE_TAIL = _V6_NATIVE_HEADER.size
# the first byte of a routed launch's joint table (``ZxLaunch.joint``, a view) in the bytes it views (its ``obj``)
ZX_JOINT_BYTE = _ZX_JOINT_AT

# the native upload of an item table (``v6_upload``: one host call for the copy and its wait), resolved once
_V6_UPLOAD: list = []


def v6_upload():
    """The native chooser's ``v6_upload(dst, src, offset, nbytes, device, stream)``, or None without it."""
    native = _v6_native_module()
    if not _V6_UPLOAD or _V6_UPLOAD[0] is not native:
        _V6_UPLOAD[:] = [
            native,
            getattr(native, "v6_upload", None) if native is not None else None,
        ]
    return _V6_UPLOAD[1]


def _zx_joint_launch(out: bytes, arch, cls, q, key, data, width, H, sm, builds):
    """The V6Launch of a routed call from the native ``v6_zx_launch`` result ``out`` (a class whose ZX table fits):
    the plan's program built with the grid dependency wait, the C program's item words and the ZX launch over the
    call's one item table (copied once out of ``out``: the ZX table's words, zeros, the C program's words from word
    ``at``; the ZxLaunch's ``words`` a view of its first words); None when the plan's program has no routed twin
    (then the caller plans the C program alone)."""
    end = len(out) - _V6_NATIVE_TAIL
    cand, split, grid, count, ncw = _V6_NATIVE_HEADER.unpack_from(out, end)
    split, kflags, _taken = _V6_SPLIT_WORD[split]
    _v6_check_grid(grid, sm)
    program = builds.get(split)
    twin = _ZX_C_PROGRAMS.get(program) if program is not None else None
    if twin is None:
        return None
    zgrid, n_items, tcap, P, nzx = _ZX_NATIVE_HEADER.unpack_from(
        out, _ZX_ROUTE_HEAD.size
    )
    # the item table: a view of the result (no copy; the ZX table's words and the C program's words views of it)
    joint = memoryview(out)[_ZX_JOINT_AT:end]
    at = (len(joint) - 4 * ncw) // 4
    words = joint[4 * at :]
    tw0 = n_items * tcap * ZX_C_TILE_BYTES + n_items * ZX_STATE_BYTES
    nflag = n_items + H * P + 1
    xs = (tw0 + 4 * nflag + 1023) // 1024 * 1024
    q_start, q_end = struct.unpack_from("<2q" if width == 8 else "<2i", data, q * width)
    zx = ZxLaunch(
        _ZX_PROGRAMS[arch][_zx_key(cls)],
        zgrid,
        n_items,
        joint[: 4 * nzx],
        tcap,
        max(16, n_items * tcap * ZX_T_TILE_BYTES),
        xs + H * P * ZX_XSLOT_BYTES,
        tw0,
        4 * nflag,
        q,
        joint,
        at,
        q_start,
        q_end,
        ("zx", *key, cls),
    )
    return V6Launch(
        twin,
        V6_PLAN_CANDIDATES[cand] + "/zx",
        split,
        grid,
        count,
        words,
        None,
        0,
        0,
        kflags,
        zx,
    )


def zx_launch(
    arch: str, H: int, sm: int, q: int, data: bytes, width: int, total: int, cls
) -> ZxLaunch | None:
    """The ZX program's launch of a routed call (``data``: the host offsets, ``width`` bytes each; cached; None when
    the class's layout does not fit): the seg0 rows and 1-token rows on the first NB CTAs (at most two rows each),
    then one ZI row per CTA; the chain splits on each unit's first ZI CTAs; the correction tiles of the class's
    schedule. The native chooser's ``zx_table`` builds the table when it is loaded (bit for bit ``_zx_table``)."""
    key = (arch, H, sm, q, data, width, total, cls)
    hit = _ZX_TABLES.get(key, _ZX_TABLES)
    if hit is not _ZX_TABLES:
        return hit
    res = None
    name = _ZX_PROGRAMS.get(arch, {}).get(_zx_key(cls))
    native = _v6_native_module()
    if name is not None and native is not None and hasattr(native, "zx_table"):
        out = native.zx_table(
            data,
            width,
            q,
            H,
            sm,
            total,
            _ZX_CLASS_WORDS.pack(*cls),
            _ZX_RATE_WORDS[arch],
        )
        if len(out):
            grid, n_items, tcap, P, nwords = _ZX_NATIVE_HEADER.unpack_from(out)
            res = _zx_result(name, H, q, grid, n_items, tcap, P, bytes(out[4 * 5 :]))
    elif name is not None:
        cu = tuple(array.array("q" if width == 8 else "i", data))
        res = _zx_table(name, arch, H, sm, q, cu, total, cls)
    if res is not None:
        q_start, q_end = struct.unpack_from(
            "<2q" if width == 8 else "<2i", data, q * width
        )
        res = res._replace(q_start=q_start, q_end=q_end)
    if len(_ZX_TABLES) >= 256:
        _ZX_TABLES.pop(next(iter(_ZX_TABLES)))
    _ZX_TABLES[key] = res
    return res


_ZX_CLASS_WORDS = struct.Struct("<12q")
def _zx_rate_words(arch: str) -> bytes:
    """The native zx words of ``arch``: the 6 rate words, then per ZX_MI_ENDS entry of the arch [heads, least length,
    most length, least 1-token count, SM count, first block count, n, the n end times' float64 bits]."""
    words = struct.pack("<6q", *ZX_RATES[arch], ZX_MLOAD_MILLI, ZX_PUB_MILLI)
    for (a, *key), (b0, ends) in ZX_MI_ENDS.items():
        if a == arch:
            words += struct.pack(f"<7q{len(ends)}d", *key, b0, len(ends), *ends)
    return words


_ZX_RATE_WORDS = {arch: _zx_rate_words(arch) for arch in ZX_RATES}


def _zx_tiles(ub, grid: int, roles, P: int, cls, sg_free=None, ready=None):
    """Each CTA's correction tile words (u << 21 | (nb - 1) << 20 | p << 12 | b: nb = 1 or 2 blocks of segment p from
    block b) of the class's schedule; ``ub`` the (p, u, blocks) of every unit's ZI segments in (p, u) order."""
    sched, tau, sigma, run = (
        cls[8],
        cls[9] / 1000,
        cls[10] / 1000,
        max(1, cls[11] % ZX_MI),
    )
    per: list[list[int]] = [[] for _ in range(grid)]
    if sched == ZX_SCHED_RR:
        ctas = [c for c in range(grid) if roles[c] < 0] or list(range(grid))
        i = 0
        for p, u, nblk in ub:
            for b in range(0, nblk, 2):
                per[ctas[(i // run) % len(ctas)]].append(
                    (u << 21) | ((min(2, nblk - b) - 1) << 20) | (p << 12) | b
                )
                i += 1
        return per
    groups = []
    for p, u, nblk in ub:
        g = []
        for b in range(0, nblk, 2):
            g.append((u << 21) | ((min(2, nblk - b) - 1) << 20) | (p << 12) | b)
            if len(g) == run:
                groups.append(
                    (p * sigma if sched == ZX_SCHED_LS else ready[p], p, u, g)
                )
                g = []
        if g:
            groups.append((p * sigma if sched == ZX_SCHED_LS else ready[p], p, u, g))
    if sched == ZX_SCHED_LS:
        free = [((P - 1) * sigma if roles[c] >= 0 else 0.0) for c in range(grid)]
    else:
        groups.sort(key=lambda x: (x[0], x[1], x[2]))
        free = list(sg_free)
    # each group to the CTA that can start it first (least max(free, ready), then the lowest index)
    for rd, _p, _u, g in groups:
        best, c = None, 0
        for k in range(grid):
            v = free[k] if free[k] > rd else rd
            if best is None or v < best:
                best, c = v, k
        free[c] = best + tau * len(g)
        per[c] += g
    return per


def _zx_mi_fill(E: float, D: int, H: int, m: int, blocks: int, cls, arch: str):
    """The multi-item layout at end time ``E`` (us): per unit its seg0 span and single segments' spans (real), and its
    pieces [cta, start, end, blocks] in the D double CTAs (each [0, E], at most two rows: a fill moves on after a
    CTA's second piece), units in order, each unit's remaining blocks after its seg0 and m staggered single segments;
    None when the pieces do not fit in D CTAs. The pieces' count per unit sets its segment count (m + pieces) and so
    its stagger: up to four passes until the counts repeat."""
    B1, C1, B0, C0 = (v / 1000 for v in ZX_RATES[arch])
    B0 = B0 * (cls[6] / 1000)
    sg = cls[7] / 1000
    npieces = [1] * H
    for _ in range(4):
        out: list[tuple[float, list[float]]] = []
        need: list[float] = []
        for h in range(H):
            mh = m + npieces[h]
            s0 = max(0.0, (E - (mh - 1) * sg - C0) / B0)
            singles = [max(0.0, (E - (mh - p) * sg - C1) / B1) for p in range(1, m + 1)]
            tot = s0
            for v in singles:
                tot += v
            need.append(blocks - tot)
            out.append((s0, singles))
        pieces: list[list[list[float]]] = [[] for _ in range(H)]
        j, t = 0, 0.0
        for h in range(H):
            rem = need[h]
            while rem > 1e-9:
                if j >= D:
                    return None
                avail = E - t - C1
                if avail <= 0:
                    j, t = j + 1, 0.0
                    continue
                take = min(rem, avail / B1)
                end = t + C1 + take * B1
                pieces[h].append([j, t, end, take])
                rem -= take
                second = t > 0
                t = end
                if second or E - t - C1 <= 1e-6:
                    j, t = j + 1, 0.0
        counts = [max(1, len(pc)) for pc in pieces]
        if counts == npieces:
            break
        npieces = counts
    return out, pieces


def _zx_mi_end(D: int, H: int, m: int, blocks: int, cls, arch: str) -> float | None:
    """The least end time (us) whose multi-item fill fits, within ZX_MI_BRACKET / 2^ZX_MI_BISECT: from hi, the end time
    of seg0 and m single segments without double CTAs plus 1 us (raised by the bracket until the fill fits), lo a
    bracket below it (lowered by the bracket while the fill fits), then ZX_MI_BISECT bisection steps; None when no
    end time up to 64 brackets above fits."""
    B1, C1, B0, C0 = (v / 1000 for v in ZX_RATES[arch])
    B0 = B0 * (cls[6] / 1000)
    sg = cls[7] / 1000
    num = blocks + (m * sg + C0) / B0
    for p in range(1, m + 1):
        num += ((m + 1 - p) * sg + C1) / B1
    hi = num / (1.0 / B0 + m / B1) + 1.0
    k = 0
    while _zx_mi_fill(hi, D, H, m, blocks, cls, arch) is None:
        hi += ZX_MI_BRACKET
        k += 1
        if k > 64:
            return None
    lo = hi - ZX_MI_BRACKET
    while lo > 1.0 and _zx_mi_fill(lo, D, H, m, blocks, cls, arch) is not None:
        hi, lo = lo, lo - ZX_MI_BRACKET
    for _ in range(ZX_MI_BISECT):
        mid = (lo + hi) / 2
        if _zx_mi_fill(mid, D, H, m, blocks, cls, arch) is None:
            lo = mid
        else:
            hi = mid
    return hi


def _zx_table_mi(
    name: str, arch: str, H: int, sm: int, q: int, cu: Sequence[int], total: int, cls
) -> ZxLaunch | None:
    """The multi-item layout (ZX_MI) of a call of one sequence: grid = SM count, CTAs 0 .. D-1 the doubles (rows c
    and grid + c), then the seg0 rows, then each unit's m single ZI rows; unit u's segments: seg0, its singles
    (staggered ends), then its pieces (first rows before second rows). The least end time E whose fill fits
    (``_zx_mi_end``), spans rounded half to even (at least ZX_MI_MIN_SPAN blocks a ZI segment; the
    rounding absorbed by the singles in turn), the correction tiles of each (unit, segment) in groups of ``run``
    tiles in readiness order (the item done times and the chain's model), each to the CTA that can start it first.
    None when the layout does not fit (the caller takes the one-row layout)."""
    ns = cls[5]
    clamp = [min(max(int(c), 0), total) for c in cu]
    s0tok = clamp[q]
    length = max(clamp[q + 1], s0tok) - s0tok
    blocks = -(-length // 64)
    K = sm - H
    m = K // H
    D = K - H * m
    if D == 0 or m < ns + 1:
        return None
    b0, ends = ZX_MI_ENDS.get((arch, *cls[:4], sm), (0, ()))
    if b0 <= blocks < b0 + len(ends):
        hi = ends[blocks - b0]
    else:
        hi = _zx_mi_end(D, H, m, blocks, cls, arch)
    if hi is None:
        return None
    fill = _zx_mi_fill(hi, D, H, m, blocks, cls, arch)
    if fill is None:
        return None
    out, pieces = fill
    used = [pc[0] for ph in pieces for pc in ph]
    if not used:
        return None
    D = 1 + max(used)
    grid = D + H + H * m
    if grid > sm:
        return None
    # integer spans per unit: seg0, the singles, the pieces (first pieces, then second pieces)
    spans_u: list[list[int]] = []
    cuts_u: list[list[int]] = []
    pcs_u: list[list[list[float]]] = []
    for h in range(H):
        s0, singles = out[h]
        pcs = sorted(pieces[h], key=lambda x: (x[1] > 0, x[0]))
        spans = (
            [max(1, round(s0))]
            + [max(ZX_MI_MIN_SPAN, round(v)) for v in singles]
            + [max(ZX_MI_MIN_SPAN, round(pc[3])) for pc in pcs]
        )
        diff = blocks - sum(spans)
        k = 1
        while diff != 0:
            i = 1 + (k % m)
            step = 1 if diff > 0 else -1
            if spans[i] + step >= ZX_MI_MIN_SPAN:
                spans[i] += step
                diff -= step
            k += 1
            if k > 64 * blocks:
                return None
        cuts = [0]
        for v in spans[:-1]:
            cuts.append(cuts[-1] + v)
        spans_u.append(spans)
        cuts_u.append(cuts)
        pcs_u.append(pcs)
    # rows and each (unit, segment)'s row
    rows: list[tuple[int, int, int, int] | None] = [None] * grid
    extra: list[tuple[int, int, int, int] | None] = [None] * D
    seg_row: dict[tuple[int, int], int] = {}
    for h in range(H):
        spans, cuts, pcs = spans_u[h], cuts_u[h], pcs_u[h]
        rows[D + h] = (q, h | ZX_S0_BIT, 0, spans[0])
        seg_row[(h, 0)] = D + h
        for p in range(1, m + 1):
            r = D + H + h * m + p - 1
            rows[r] = (q, h | ZX_ZI_BIT, cuts[p], spans[p])
            seg_row[(h, p)] = r
        for k, pc in enumerate(pcs):
            p = m + 1 + k
            j = int(pc[0])
            row = (q, h | ZX_ZI_BIT, cuts[p], spans[p])
            if pc[1] <= 0:
                if rows[j] is not None:
                    return None
                rows[j] = row
                seg_row[(h, p)] = j
            else:
                if extra[j] is not None:
                    return None
                extra[j] = row
                seg_row[(h, p)] = grid + j
    if any(r is None for r in rows):
        return None
    nd = 0
    while nd < D and extra[nd] is not None:
        nd += 1
    if any(extra[i] is not None for i in range(nd, D)):
        return None
    allrows = [r for r in rows + extra[:nd] if r is not None]  # all set (checked above)
    n_items = len(allrows)
    P = 1 + m + max(len(pc) for pc in pcs_u)
    Ps = [1 + m + len(pcs_u[h]) for h in range(H)]
    roles = [-1] * grid
    for h in range(H):
        for js in range(ns):
            roles[seg_row[(h, 1 + js)]] = (h << 8) | js
    # the model: item done times (a double CTA's first row: its own time and phi of the second's), the chain, X_p ready
    B1, C1, B0, C0 = (v / 1000 for v in ZX_RATES[arch])
    B0 = B0 * (cls[6] / 1000)
    done: dict[tuple[int, int], float] = {}
    for h in range(H):
        done[(h, 0)] = C0 + spans_u[h][0] * B0
        for p in range(1, Ps[h]):
            done[(h, p)] = C1 + spans_u[h][p] * B1
    by_row = {r: k for k, r in seg_row.items()}
    for j in range(nd):
        a, b = by_row[j], by_row[grid + j]
        da, db = done[a], done[b]
        done[a] = da + ZX_MI_PHI * db
        done[b] = da + db
    ml, pub = ZX_MLOAD_MILLI / 1000, ZX_PUB_MILLI / 1000
    sig = cls[10] / 1000
    ready: dict[tuple[int, int], float] = {}
    chain_end = []
    for h in range(H):
        a = max(done[(h, 0)], done[(h, 1)]) + ml
        for p in range(1, Ps[h]):
            nxt = done[(h, p + 1)] if p + 1 < Ps[h] else 0.0
            ready[(h, p)] = max(a, nxt) + pub
            a = max(a, nxt) + sig
        chain_end.append(a)
    free = [0.0] * grid
    for (h, p), r in seg_row.items():
        c = r % grid
        free[c] = max(free[c], done[(h, p)])
    for c in range(grid):
        if roles[c] >= 0:
            free[c] = max(free[c], chain_end[roles[c] >> 8] + 1.0)
    tau, run = cls[9] / 1000, max(1, cls[11] % ZX_MI)
    groups = []
    for h in range(H):
        for p in range(1, Ps[h]):
            nblk = spans_u[h][p]
            ntile = (nblk + 1) // 2
            for t0 in range(0, ntile, run):
                g = [
                    (h << 21) | ((min(2, nblk - 2 * t) - 1) << 20) | (p << 12) | (2 * t)
                    for t in range(t0, min(ntile, t0 + run))
                ]
                groups.append((ready[(h, p)], p, h, g))
    groups.sort(key=lambda x: (x[0], x[1], x[2]))
    per: list[list[int]] = [[] for _ in range(grid)]
    for rd, _p, _u, g in groups:
        best, c = None, 0
        for k in range(grid):
            v = free[k] if free[k] > rd else rd
            if best is None or v < best:
                best, c = v, k
        free[c] = best + tau * len(g)
        per[c] += g
    tcap = 3 * max(max(spans_u[h][1:]) for h in range(H))
    tiles, toffs = [], [0]
    for c in range(grid):
        for w in per[c]:
            u, nb, p, b = w >> 21, ((w >> 20) & 1) + 1, (w >> 12) & 255, w & 4095
            it = seg_row[(u, p)]
            tok = (cuts_u[u][p] + b) * 64
            nv = max(0, min(nb * 64, length - tok))
            tiles += [w, it * tcap + b, s0tok + tok, (nv << 8) | u]
        toffs.append(len(tiles) // 4)
    tail = [H, ns, len(tiles) // 4, P]
    for h in range(H):
        tail += [seg_row[(h, 0)], seg_row[(h, 1)], Ps[h]]
    tail += tiles + toffs + roles
    for h in range(H):
        tail += [seg_row[(h, p)] if p < Ps[h] else 0 for p in range(1, P + 1)]
    words = (
        [x for row in allrows for x in row]
        + [len(cu) - 1, *(int(c) for c in cu)]
        + tail
    )
    return _zx_result(
        name, H, q, grid, n_items, tcap, P, array.array("i", words).tobytes()
    )


def _zx_table(
    name: str, arch: str, H: int, sm: int, q: int, cu: Sequence[int], total: int, cls
) -> ZxLaunch | None:
    """``zx_launch`` in Python (the reference of the native ``zx_table``)."""
    if cls[11] & ZX_MI and len(cu) == 2:
        res = _zx_table_mi(name, arch, H, sm, q, cu, total, cls)
        if res is not None:
            return res
    ns = cls[5]
    N = len(cu) - 1
    clamp = [min(max(int(c), 0), total) for c in cu]
    s0 = clamp[q]
    length = max(clamp[q + 1], s0) - s0
    ones_seqs = [s for s in range(N) if s != q]
    d = len(ones_seqs)
    nbase = H * (1 + d)
    NB = max(H, (nbase + 1) // 2)
    P = 1 + (sm - NB) // H
    blocks = -(-length // 64)
    lay = _zx_layout(blocks, P, cls, arch)
    if lay is None:
        return None
    ab, segs = lay
    P = 1 + len(segs)
    if P < 2 or ns > P - 1:
        return None
    S = NB - H
    ones = [(s, h, 0, 1) for s in ones_seqs for h in range(H)]
    first = [(q, h | ZX_S0_BIT, 0, ab) for h in range(H)] + ones[:S]
    rest = ones[S:]
    zi = [(q, h | ZX_ZI_BIT, cut, span) for h in range(H) for (cut, span) in segs]
    rows = first + zi
    grid = len(rows)
    if grid > sm or len(rest) > NB:
        return None
    rows = rows + rest
    roles = [-1] * grid
    units = []
    for h in range(H):
        z0 = NB + h * (P - 1)
        units.append((h, z0, P))
        for js in range(ns):
            roles[z0 + js] = (h << 8) | js
    ub = [(p, u, segs[p - 1][1]) for p in range(1, P) for u in range(H)]
    if cls[8] == ZX_SCHED_SG:
        f, a, r = _zx_sg_model(ab, segs, cls, arch)
        free = [5.0] * grid
        for h in range(H):
            free[h] = f[0]
            for p in range(1, P):
                free[NB + h * (P - 1) + p - 1] = f[p]
        for c in range(grid):
            if roles[c] >= 0:
                free[c] = a[P] + 1.0
        per = _zx_tiles(ub, grid, roles, P, cls, free, r)
    else:
        per = _zx_tiles(ub, grid, roles, P, cls)
    tcap = 3 * max(sp for _, sp in segs)
    tiles, toffs = [], [0]
    for c in range(grid):
        for w in per[c]:
            u, nb, p, b = w >> 21, ((w >> 20) & 1) + 1, (w >> 12) & 255, w & 4095
            it = units[u][1] + p - 1
            tok = (segs[p - 1][0] + b) * 64
            nv = max(0, min(nb * 64, length - tok))
            tiles += [w, it * tcap + b, s0 + tok, (nv << 8) | u]
        toffs.append(len(tiles) // 4)
    tail = [
        H,
        ns,
        len(tiles) // 4,
        P,
        *(x for un in units for x in un),
        *tiles,
        *toffs,
        *roles,
        # the item list: unit u's segment p item at u P + p - 1 (consecutive rows here)
        *(
            z0 + p - 1 if p < P else 0
            for (_h, z0, _P) in units
            for p in range(1, P + 1)
        ),
    ]
    words = [x for row in rows for x in row] + [N, *(int(c) for c in cu)] + tail
    return _zx_result(
        name, H, q, grid, len(rows), tcap, P, array.array("i", words).tobytes()
    )


# ---- END ZX ROUTE ----


def v6_householders(arch: str) -> frozenset[int]:
    """The ``num_householder`` values the Blackwell prefill programs of ``arch`` build for (the body reads ``n`` as
    a build constant)."""

    return _v6_route_info(arch)[3]


def selected_v6_module(
    arch: str, plan: V6Plan, *, state_dtype: str = "f32", pool: bool = False
) -> str:
    """The program of the Blackwell prefill body on ``arch`` that ``plan`` launches for one state form: the dense
    FP32 programs by default, the slot-pool programs of ``state_dtype`` with ``pool`` (a 16-bit state is a pool
    program only)."""

    builds = v6_route_builds(arch, state_dtype, pool)
    if plan.split not in builds:
        raise ValueError(
            f"no Blackwell prefill program on {arch} with split_items={plan.split}, "
            f"state_dtype={state_dtype!r} and pool={bool(pool)}; the route ships the forms "
            f"{sorted(v6_state_forms(arch))}"
        )
    return builds[plan.split]


# ---- END BLACKWELL V6 LAUNCH PLAN ----


def prefill_split_table(
    cu_seqlens: Sequence[int],
    *,
    num_heads: int,
    num_householder: int,
    sm_count: int,
    total_tokens: int | None = None,
) -> list[tuple[int, int, int, int]] | None:
    """The item table of the ``split_items`` programs for a call whose host knows
    its sequence lengths (``cu_seqlens``: ``N + 1`` host integers), or ``None``
    when every sequence of the call is one item (``p = 1``): the exact programs
    run then, a one-item sequence under a split program being bitwise the single
    pass.  The rule reads each sequence alone, so a sequence
    splits the same in any batch."""

    table = split_table(
        cu_seqlens,
        int(num_householder),
        int(num_heads),
        int(sm_count),
        total_tokens=total_tokens,
    )
    if len(table) == (len(cu_seqlens) - 1) * int(num_heads):
        return None
    return table


@functools.cache
def sm_count(device_index: int) -> int:
    """Streaming multiprocessor count of one CUDA device (immutable per process)."""

    import torch

    return int(torch.cuda.get_device_properties(device_index).multi_processor_count)


def launch_grid(
    record: dict[str, Any],
    batch: int,
    heads: int,
    *,
    tiles: int | None = None,
    sm_count: int | None = None,
) -> tuple[int, int, int]:
    """Launch grid of one module under its recorded grid rule.  ``state_heads`` (decode): ``ceil(B x HV /
    heads_per_cta) x ctas_per_state`` CTAs (``heads_per_cta`` defaults to one: one CTA per batch row and head for the
    lane-owns-rows body, two for SM90's row-split programs, eight per state head for ``splitv8_tile8``); ``batch`` and ``heads`` must be positive.
    ``tiles`` (prefill): ``min(sm_count, tiles)`` persistent CTAs over the host's ``N x H`` tile count, both
    positive.  The public API refuses an empty call before reaching here."""

    rule = record["grid_rule"]
    kind = rule["kind"]
    if kind == "tiles":
        if tiles is None or sm_count is None:
            raise ValueError("a 'tiles' grid rule needs tiles and sm_count")
        tiles, sm_count = int(tiles), int(sm_count)
        if tiles <= 0 or sm_count <= 0:
            raise ValueError("tiles and sm_count must be positive")
        return (min(sm_count, tiles), 1, 1)
    batch, heads = int(batch), int(heads)
    if batch <= 0 or heads <= 0:
        raise ValueError("batch and heads must be positive")
    if kind != "state_heads":
        raise ValueError(f"unknown Cake GDP grid rule: {kind!r}")
    per_cta = int(rule.get("heads_per_cta", 1))
    return (-(-(batch * heads) // per_cta) * int(rule["ctas_per_state"]), 1, 1)


def device_arch(device_index: int) -> str:
    """Exported architecture of one CUDA device (``RuntimeError`` when it is not an exported target)."""

    import torch

    capability = tuple(torch.cuda.get_device_capability(device_index))
    arch = arch_for_capability(capability)
    if arch is None:
        raise RuntimeError(
            f"device {device_index} (capability {capability}) is not an exported Cake GDP target"
        )
    return arch


def library_name(name: str, arch: str) -> str:
    """``build.json`` library of module record ``name`` built for ``arch``: ``<library>_<arch>``."""

    record = MODULES[name]
    if arch not in record["arches"]:
        raise RuntimeError(
            f"Cake GDP module {name} is not delivered for {arch}; its architectures: {record['arches']}"
        )
    return f"{record['library']}_{arch}"


@functools.cache
def load(name: str, arch: str) -> Any:
    """The loaded tvm-ffi module of record ``name`` built for ``arch``.

    The prebuilt ``aot/`` library when a builder compiled it, else FlashInfer's
    JIT build of the same sources and flags (``cake_build.load_library``).
    """

    return cake_build.load_library(library_name(name, arch))


def specs_for_arch(arch: str) -> list[Any]:
    """JIT specifications of every ``arch`` library without a prebuilt file (for
    ahead-of-time warm-up through FlashInfer's ``build_jit_specs``)."""

    return cake_build.jit_specs(arch)


def run_module(
    name: str,
    values: dict[str, Any],
    *,
    batch: int,
    heads: int,
    device_index: int,
    tiles: int | None = None,
    sm_count: int | None = None,
    arch: str | None = None,
    stream: int | None = None,
) -> None:
    """Launch one exported module with logical argument ``values``.

    ``values`` maps the logical names in ``LOGICAL_TENSORS`` / ``LOGICAL_SCALARS`` (decode) or
    ``PREFILL_LOGICAL_TENSORS`` / ``PREFILL_LOGICAL_SCALARS`` (prefill) to tensors and Python scalars; the module
    record maps its kernel parameter names onto that vocabulary.  The launch grid follows the module's recorded
    grid rule (``launch_grid``: ``batch`` rows of ``heads`` state heads, or ``tiles`` persistent tiles on a device of
    ``sm_count`` SMs) and the kernel runs on the current torch stream.  ``arch``: the device's exported architecture
    when the caller has it (else ``device_arch``); ``stream``: the raw handle of the current torch stream of the
    device when the caller has it (else read from torch).
    """

    record = MODULES[name]
    grid = launch_grid(record, batch, heads, tiles=tiles, sm_count=sm_count)
    args = []
    for at, key in _arg_plan(name):
        if at >= 0:
            args.append(grid[at])
        elif key in values:
            args.append(values[key])
        else:
            raise ValueError(f"module {name} needs {key!r}")
    entry = _entry(name, arch if arch is not None else device_arch(device_index))
    if stream is None:
        with tvm_ffi.use_torch_stream():
            entry(*args)
        return
    with tvm_ffi.use_raw_stream(ffi_cuda_device(device_index), stream):
        entry(*args)


# per record: its arguments in kernel order, each (grid axis, "") or (-1, logical name); and the loaded entry of each
# (record, arch). Constants of the records and of the loaded libraries (as ``load``), not of any call.
_ARG_PLANS: dict[str, tuple[tuple[int, str], ...]] = {}
_ENTRIES: dict[tuple[str, str], Any] = {}
_GRID_AXES = {"grid_x": 0, "grid_y": 1, "grid_z": 2}


def _arg_plan(name: str) -> tuple[tuple[int, str], ...]:
    plan = _ARG_PLANS.get(name)
    if plan is None:
        record = MODULES[name]
        logical = record["logical"]
        plan = _ARG_PLANS[name] = tuple(
            (_GRID_AXES[key], "") if kind == "grid" else (-1, logical[key])
            for kind, key in record["arg_plan"]
        )
    return plan


def _entry(name: str, arch: str) -> Any:
    entry = _ENTRIES.get((name, arch))
    if entry is None:
        entry = _ENTRIES[(name, arch)] = getattr(
            load(name, arch), MODULES[name]["ffi_entry"]
        )
    return entry


# the tvm-ffi device of each CUDA device index (a per-process constant)
_FFI_CUDA_DEVICES: dict[int, Any] = {}


def ffi_cuda_device(device_index: int) -> Any:
    """The tvm-ffi device of CUDA device ``device_index`` (cached)."""
    ffi_device = _FFI_CUDA_DEVICES.get(device_index)
    if ffi_device is None:
        ffi_device = _FFI_CUDA_DEVICES[device_index] = tvm_ffi.device(
            f"cuda:{device_index}"
        )
    return ffi_device


__all__ = [
    "ARCHES",
    "ARCH_BY_CAPABILITY",
    "F16_STATE_ALIGNMENT_BYTES",
    "HEAD_SIZE_K",
    "HEAD_SIZE_V",
    "INFERENCE_PAD_SPAN",
    "LOGICAL_SCALARS",
    "LOGICAL_TENSORS",
    "MODULES",
    "NUM_HOUSEHOLDER",
    "PREFILL_FLAGS",
    "PREFILL_LOGICAL_SCALARS",
    "PREFILL_LOGICAL_TENSORS",
    "PREFILL_LONG_FLAG",
    "PREFILL_ROUTE",
    "PREFILL_SPLIT_FLAG",
    "PREFILL_STATE_DTYPES",
    "ROUTES",
    "ROUTE_BODIES",
    "ROUTE_BODY_P3",
    "ROUTE_BODY_V6",
    "SM90_V6_MAX_SEQ_LEN",
    "STATE_ALIGNMENT_BYTES",
    "STATE_DTYPES",
    "STATE_STRIDE_ELEMENTS",
    "V6Launch",
    "V6Plan",
    "V6Sm90Plan",
    "V6_ARCHES",
    "V6_BODY",
    "V6_PLAN_CANDIDATES",
    "V6_PLAN_COSTS",
    "V6_PLAN_FLOORS",
    "V6_PLAN_MARGIN_PERCENT",
    "V6_PLAN_ROBUST_PERCENT",
    "V6_PLAN_WARMUP_CAP",
    "arch_for_capability",
    "clear_plan_caches",
    "device_arch",
    "inference_csr",
    "inference_lists",
    "inference_placement",
    "inference_row_cost",
    "launch_grid",
    "launch_split",
    "library_name",
    "load",
    "lpt_counts",
    "lpt_place",
    "lpt_rounds",
    "max_num_tokens",
    "prefill_batch_body",
    "prefill_batch_costs",
    "prefill_body_class",
    "prefill_body_classes",
    "prefill_body_costs",
    "prefill_launch_plan",
    "prefill_route_applies",
    "prefill_route_modules",
    "prefill_split_table",
    "prefill_v6_candidate_plan",
    "prefill_v6_launch",
    "prefill_v6_plan",
    "prefill_v6_plan_candidates",
    "prefill_v6_plan_choice",
    "prefill_v6_plan_reference",
    "prefill_v6_plan_scenarios",
    "prefill_v6_record_cuts",
    "prefill_v6_record_plan",
    "prefill_v6_sm90_plan",
    "route_applies",
    "route_chunk_steps",
    "route_key",
    "route_modules",
    "run_module",
    "selected_module",
    "selected_prefill_module",
    "selected_v6_module",
    "sm_count",
    "specs_for_arch",
    "split_count",
    "split_table",
    "state_dtype_key",
    "supported_num_householder",
    "v6_householders",
    "v6_launch_of_plan",
    "v6_sm90_item_words",
    "v6_sm90_serial_load",
    "v6_split_bal_slot",
    "v6_split_count",
    "v6_state_form",
    "v6_state_forms",
]
