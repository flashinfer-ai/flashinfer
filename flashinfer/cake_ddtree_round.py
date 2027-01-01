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

One DDTree speculative-decoding round of Qwen3.8-27B with a DFlash2 draft
model at batch 1, both with W4A4 NVFP4 linear layers (the checkpoint's FP8
attention and GDN projections requantized to NVFP4), on SM110a, SM120a and
SM121a.  The generated programs are those of ``flashinfer.jit.cake_ddtree_round``.

A round is four launches on the current PyTorch stream:

1. the draft: the delta rows of the last round's accepted taps, the five
   draft layers over the block (the anchor and seven mask tokens), the
   selector projection and the top-16 proposals of the seven proposal rows,
   one persistent grid of one CTA per SM;
2. the tree build: the best-first tree of at most ``n_tree`` nodes (four
   children per node, depth 7) over the proposals, one CTA;
3. the tree verify: the 64 base layers over the tree rows and the greedy
   argmax of every node, one persistent grid of one CTA per SM;
4. the accept: the greedy walk over the verified tree and the commit of the
   accepted rows into the state (KV cache, GDN state, conv windows, taps,
   ``base_len``, ``accepted_count``, ``anchor_token``), ``2 * SM`` CTAs.

The barrier words of the draft and the verify are one caller-owned buffer,
zeroed between the draft and the tree build (a zero between the tree build and
the verify would end the programmatic dependent launch of the verify).  The
draft and the verify launch with programmatic dependent launch after the
binding's check that their grid fits the device's co-resident CTAs; their
kernels wait for the previous grid before they read a buffer.  The grids spin
on each other: the caller runs no other persistent or co-resident work on the
device during a round.

:func:`prepare` checks the caller's tensors (shape, dtype, device, contiguity,
a 16-byte aligned address: host-known metadata only) and binds every launch
once; :meth:`DDTreeRound.run` issues the four launches and reads no tensor.
The workspaces (:func:`workspace_spec`) are caller-owned: zero at the first
launch, they reset themselves, and one workspace serves one stream.  A
captured CUDA graph replays the tensors bound at capture; binding new buffers
needs a new capture.

Preconditions the kernels read from device memory and the host does not
check: ``1 <= accepted_count <= base_len`` (the last round's accepted rows
are the committed positions ``[base_len - accepted_count, base_len)``),
``base_len + 8 <= capacity``, tokens in ``[0, vocab)``, the first layer of
``layer_kind`` a GDN layer and every ``layer_slot`` inside its kind's stack.
Violating one is undefined behavior.  No kernel compares a position with the
capacity: the accept stores the K / V of its accepted row ``i`` (at most 8
rows) at flat position ``r * capacity + base_len + i`` of ``kv_cache`` for
each (layer, K or V, head) row ``r``, so with ``base_len + 8 > capacity`` it
overwrites committed K / V of the next head (its position
``base_len + i - capacity``) and the last head writes past the end of
``kv_cache``; the draft and the verify read the RoPE tables up to row
``base_len + 7``.  A round advances ``base_len`` on the device by its
``accepted_count`` (at most 8) and the host never reads it, so the caller
tracks the remaining capacity on the host: from a known ``base_len``, at most
``(capacity - base_len) // 8`` rounds stay inside the capacity.
"""

from __future__ import annotations

import functools
from collections.abc import Mapping
from typing import Any, Optional

import torch

__all__ = [
    "BASE_LAYERS",
    "DRAFT_LAYERS",
    "TREE_SIZES",
    "DDTreeRound",
    "allocate_workspace",
    "base_spec",
    "draft_spec",
    "grids",
    "prepare",
    "state_spec",
    "target_for",
    "workspace_spec",
]

#: The tree capacities of the verify and accept programs.
TREE_SIZES = (32, 64)
#: Children per expanded node of the tree build.
K_CHILDREN = 4
DRAFT_LAYERS = 5
BASE_LAYERS = 64
NODES = 64  # node-indexed buffer rows
MAX_ACCEPT = 16  # accepted rows of a round at most (taps, accept_idx)
PROPOSAL_ROWS = 7
CANDIDATES = 16
WINDOW = 2048  # draft KV ring slots

HIDDEN = 5120
INTERMEDIATE = 17408
HEAD_VOCAB = 248320  # rows of both lm_heads and of the codebooks
RANK = 256  # codebook width
# Base model.
ATTN_SLOTS, GDN_SLOTS = 16, 48
HEADS, KV_HEADS, HEAD_DIM, ROTARY_DIM = 24, 4, 256, 64
NK, NV, DK, DV = 16, 48, 128, 128
CONV_DIM = 2 * NK * DK + NV * DV
CONV_WIDTH = 4
STASH_CELL = 20864  # bytes of one GDN stash cell (kNorm, gamma, beta, v)
TAP_DIM = 5 * HIDDEN
# Draft model.
D_HEADS, D_KV_HEADS, D_HEAD_DIM = 32, 8, 128
KP_DIM = (
    2 * 2 * (HIDDEN // 16)
)  # kernel_projection rows: [pre | post] x 2 taps x groups of 16

_U8, _I32, _I64, _U32, _U64 = (
    torch.uint8,
    torch.int32,
    torch.int64,
    torch.uint32,
    torch.uint64,
)
_F16, _F32 = torch.float16, torch.float32

# The generated bindings' host parameters, in call order (then the grid); a
# loaded program whose arguments differ is refused.
_DRAFT_PARAMS = (
    "akp_W", "akp_SW", "q_W", "q_SW", "k_W", "k_SW", "v_W", "v_SW", "o_W", "o_SW",
    "mkp_W", "mkp_SW", "gate_W", "gate_SW", "up_W", "up_SW", "down_W", "down_SW",
    "fc_W", "sel_W", "lm_W", "lm_SW", "embedding", "hidden_norm", "norm_in", "norm_post",
    "final_norm", "q_norm", "k_norm", "attn_base", "mlp_base", "layer_gx", "layer_gw",
    "rope_draft", "tap_hidden", "accepted_count", "base_len", "anchor_token", "draft_kv",
    "xa", "sxa", "xq", "sxq", "xdl", "sxdl", "xo", "sxo", "xdn", "sxdn", "xh", "sxh",
    "hn", "a", "support_ids", "unary_values", "z16", "fc_out", "delta", "h", "a2", "c",
    "q", "kb", "vb", "kd", "vd", "o", "ao", "y_gate", "y_up", "ff", "partials",
    "counters", "o_part", "ml_part", "tk_partials", "tk_ticket", "bar", "dbg_w", "dbg_sf",
    "dbg_h", "dbg_f", "C", "vocab", "mask_token", "logit_mult", "logit_softcap",
)  # fmt: skip
_BUILD_PARAMS = (
    "support_ids", "unary_values", "selector_z", "anchor_token", "base_len",
    "pred_codebook", "succ_codebook", "n_tree", "node_token", "node_parent", "node_depth",
    "verify_pos", "node_score", "anc_mask", "valid_count", "cand_token", "cand_logp",
    "cand_state",
)  # fmt: skip
_VERIFY_PARAMS = (
    "qkv_W", "qkv_SW", "z_W", "z_SW", "a_W", "b_W", "q_W", "q_SW", "k_W", "k_SW", "v_W",
    "v_SW", "mix_W", "mix_SW", "gate_W", "gate_SW", "up_W", "up_SW", "down_W", "down_SW",
    "lm_W", "lm_SW", "embedding", "norm_in", "norm_post", "layer_kind", "layer_slot",
    "layer_gx", "layer_gw", "tap_mask", "conv_w", "a_log", "dt_bias", "gdn_norm", "q_norm",
    "k_norm", "rope_base", "node_token", "valid_count", "node_parent", "node_depth",
    "verify_pos", "anc_mask", "conv_state", "gdn_state", "kv_cache", "base_len", "bar",
    "xs", "down", "tap_tree", "y_qkv", "y_z", "y_a", "y_b", "y_q", "y_k", "y_v",
    "partials", "counters", "mx", "mix", "y_gate", "xq", "sx", "y16", "xo", "sxo", "xd",
    "sxd", "y_up", "o_part", "ml_part", "conv_x_tree", "gdn_stash", "kv_tree", "dbg_w",
    "dbg_sf", "dbg_h", "final_norm", "node_argmax", "lm_keys", "lm_ticket", "vocab", "C",
)  # fmt: skip
_ACCEPT_PARAMS = (
    "node_token", "node_parent", "node_argmax", "valid_count", "tap_tree", "kv_tree",
    "gdn_stash", "conv_x_tree", "kv_cache", "gdn_state", "conv_state", "base_len",
    "accept_idx", "out_tokens", "accepted_count", "anchor_token", "tap_hidden", "ticket", "C",
)  # fmt: skip
_GRID = ("grid_x", "grid_y", "grid_z")

# The element type each binding parameter takes where it differs from the
# caller's tensor: float16 tensors the kernels move as 32-bit words, int32 /
# int64 words the kernels read as unsigned.  The host passes a view of the
# caller's tensor; every other tensor passes as it is.
_VIEWS = {
    "draft": {
        "embedding": _U32, "hidden_norm": _U32, "norm_in": _U32, "norm_post": _U32,
        "final_norm": _U32, "q_norm": _U32, "k_norm": _U32, "attn_base": _U32,
        "mlp_base": _U32, "draft_kv": _U32, "counters": _U32, "tk_partials": _U64,
        "tk_ticket": _U32, "bar": _U32, "dbg_w": _U32,
    },
    "build": {"anc_mask": _U32},
    "verify": {
        "embedding": _U32, "norm_in": _U32, "norm_post": _U32, "tap_mask": _U32,
        "q_norm": _U32, "k_norm": _U32, "anc_mask": _U32, "kv_cache": _U32, "bar": _U32,
        "xs": _U32, "tap_tree": _U32, "counters": _U32, "mx": _U32, "kv_tree": _U32,
        "dbg_w": _U32, "final_norm": _U32, "lm_keys": _U64, "lm_ticket": _U32,
    },
    "accept": {
        "tap_tree": _U32, "kv_tree": _U32, "conv_x_tree": _U32, "kv_cache": _U32,
        "conv_state": _U32, "tap_hidden": _U32, "ticket": _U32,
    },
}  # fmt: skip
# The bindings' scalar parameters and the Python type each takes: ``int``
# for an ``int64_t`` parameter, ``float`` for a ``double`` one (the CPU tests
# check this table against the generated ``Run`` signatures).
_SCALARS: dict[str, dict[str, type]] = {
    "draft": {"C": int, "vocab": int, "mask_token": int, "logit_mult": float, "logit_softcap": float},
    "build": {"n_tree": int},
    "verify": {"vocab": int, "C": int},
    "accept": {"C": int},
}  # fmt: skip


# ---------------------------------------------------------------------------
# Programs, targets and grids
# ---------------------------------------------------------------------------


def _programs():
    from .jit import cake_ddtree_round

    return cake_ddtree_round


def target_for(device: torch.device | int) -> str:
    """The exact target of ``device``: ``sm_110a``, ``sm_120a`` or ``sm_121a``;
    any other device raises."""
    capability = _capability(_index(device))
    target = _programs().BUILD.target_for(capability)
    if target is None:
        raise RuntimeError(
            f"cake_ddtree_round: no cubin for compute capability {capability[0]}.{capability[1]}; "
            "the round ships for sm_110a, sm_120a and sm_121a"
        )
    return target


def _index(device: torch.device | int) -> int:
    if isinstance(device, int):
        return device
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError(f"cake_ddtree_round: {device} is not a CUDA device")
    return device.index if device.index is not None else torch.cuda.current_device()


@functools.cache
def _capability(index: int) -> tuple[int, int]:
    major, minor = torch.cuda.get_device_capability(index)
    return int(major), int(minor)


@functools.cache
def _sm_count(index: int) -> int:
    return int(torch.cuda.get_device_properties(index).multi_processor_count)


def grids(sm_count: int) -> dict[str, tuple[int, int, int]]:
    """The launch grid of each stage: one CTA per SM for the draft and the
    verify (their persistent grids), one CTA for the tree build and two per SM
    for the accept."""
    if sm_count < 1:
        raise ValueError(f"sm_count must be positive, got {sm_count}")
    return {
        "draft": (sm_count, 1, 1),
        "build": (1, 1, 1),
        "verify": (sm_count, 1, 1),
        "accept": (2 * sm_count, 1, 1),
    }


def _stage_programs(target: str, n_tree: int) -> dict[str, Any]:
    """The program of each stage on ``target`` for the tree capacity ``n_tree``."""
    if n_tree not in TREE_SIZES:
        raise ValueError(f"n_tree must be one of {TREE_SIZES}, got {n_tree}")
    p = _programs()
    if target == "sm_110a":
        draft = p.DRAFT_SM110
        verify = {32: p.VERIFY_N32_SM110, 64: p.VERIFY_N64_SM110}[n_tree]
    elif target in ("sm_120a", "sm_121a"):
        draft = p.DRAFT_SM12X
        verify = {32: p.VERIFY_N32_SM12X, 64: p.VERIFY_N64_SM12X}[n_tree][target]
    else:
        raise RuntimeError(
            f"cake_ddtree_round: no cubin for {target}; the round ships for sm_110a, sm_120a and sm_121a"
        )
    accept = {32: p.ACCEPT_N32, 64: p.ACCEPT_N64}[n_tree]
    programs = {"draft": draft, "build": p.BUILD, "verify": verify, "accept": accept}
    for program in programs.values():
        if target not in program.targets:
            raise RuntimeError(
                f"{program.name} ships no {target!r} build; its targets are {list(program.targets)}"
            )
    return programs


_PARAMS = {
    "draft": _DRAFT_PARAMS,
    "build": _BUILD_PARAMS,
    "verify": _VERIFY_PARAMS,
    "accept": _ACCEPT_PARAMS,
}


@functools.cache
def _entry(program, target: str):
    """The ``run`` entry of ``program`` on ``target`` (built and loaded once
    per process)."""
    return program.entry(target)


def _check_args(stage: str, program) -> None:
    if tuple(program.args) != (*_PARAMS[stage], *_GRID):
        raise RuntimeError(
            f"the generated {program.name} binding takes {list(program.args)}; "
            f"the host spells {[*_PARAMS[stage], *_GRID]}"
        )


# ---------------------------------------------------------------------------
# Specifications of the caller's tensors
# ---------------------------------------------------------------------------

Spec = dict[str, tuple[tuple[int, ...], torch.dtype]]


def _nvfp4(prefix: str, layers: int, n: int, k: int) -> Spec:
    """A stack of NVFP4 linears: packed E2M1 codes and E4M3 block scales."""
    return {
        f"{prefix}_W": ((layers, n, k // 2), _U8),
        f"{prefix}_SW": ((layers, n, k // 16), _U8),
    }


def _gx_width(stage: str) -> int:
    """Entries per row of the stage's ``layer_gx`` / ``layer_gw`` tables."""
    return {"draft": 10, "verify": 8}[stage]


def draft_spec(vocab: int, capacity: int) -> Spec:
    """Shapes and dtypes of the draft model's tensors, keyed by the binding's
    argument names.  The NVFP4 linears ``akp`` (attention kernel projection),
    ``q``, ``k``, ``v``, ``o``, ``mkp`` (MLP kernel projection), ``gate``,
    ``up``, ``down`` are stacks ``[5][N][K/2]`` with scales ``[5][N][K/16]``;
    ``layer_gx`` / ``layer_gw`` hold each linear's activation and weight tensor
    scales per layer (``fl32(g_x * g_w)`` scales its sum), row 5 the head's at
    entry 0; norms are float16 weights (no unit offset)."""
    L, H = DRAFT_LAYERS, HIDDEN
    spec: Spec = {}
    spec.update(_nvfp4("akp", L, KP_DIM, H))
    spec.update(_nvfp4("q", L, D_HEADS * D_HEAD_DIM, H))
    spec.update(_nvfp4("k", L, D_KV_HEADS * D_HEAD_DIM, H))
    spec.update(_nvfp4("v", L, D_KV_HEADS * D_HEAD_DIM, H))
    spec.update(_nvfp4("o", L, H, D_HEADS * D_HEAD_DIM))
    spec.update(_nvfp4("mkp", L, KP_DIM, H))
    spec.update(_nvfp4("gate", L, INTERMEDIATE, H))
    spec.update(_nvfp4("up", L, INTERMEDIATE, H))
    spec.update(_nvfp4("down", L, H, INTERMEDIATE))
    spec.update(
        {
            "fc_W": ((H, TAP_DIM), _F16),
            "sel_W": ((RANK, H), _F16),
            "lm_W": ((HEAD_VOCAB, H // 2), _U8),
            "lm_SW": ((HEAD_VOCAB, H // 16), _U8),
            "embedding": ((vocab, H), _F16),
            "hidden_norm": ((H,), _F16),
            "norm_in": ((L, H), _F16),
            "norm_post": ((L, H), _F16),
            "final_norm": ((H,), _F16),
            "q_norm": ((L, D_HEAD_DIM), _F16),
            "k_norm": ((L, D_HEAD_DIM), _F16),
            "attn_base": ((L, 2, 2, H), _F16),
            "mlp_base": ((L, 2, 2, H), _F16),
            "layer_gx": ((L + 1, _gx_width("draft")), _F32),
            "layer_gw": ((L + 1, _gx_width("draft")), _F32),
            "rope_draft": ((capacity, D_HEAD_DIM), _F32),
        }
    )
    return spec


def base_spec(vocab: int, capacity: int) -> Spec:
    """Shapes and dtypes of the base model's tensors, keyed by the binding's
    argument names: the mixers' weights stacked by slot (48 GDN, 16 attention
    slots), the others by layer (64); ``layer_kind`` (0 GDN, 1 attention) and
    ``layer_slot`` per layer; ``layer_gx`` / ``layer_gw`` per layer (entries 0-2
    the input projections, 3 the mixer's output projection, 4 gate, 5 up, 6
    down), row 64 the head's at entry 0; ``tap_mask`` bit ``t`` of layer ``l``
    stores layer ``l``'s output to tap slot ``t``; norms are float16 weights
    with the unit offset folded in (``w_eff = 1 + w``)."""
    L, H = BASE_LAYERS, HIDDEN
    spec: Spec = {}
    spec.update(_nvfp4("qkv", GDN_SLOTS, CONV_DIM, H))
    spec.update(_nvfp4("z", GDN_SLOTS, NV * DV, H))
    spec.update({"a_W": ((GDN_SLOTS, NV, H), _F16), "b_W": ((GDN_SLOTS, NV, H), _F16)})
    spec.update(_nvfp4("q", ATTN_SLOTS, HEADS * 2 * HEAD_DIM, H))
    spec.update(_nvfp4("k", ATTN_SLOTS, KV_HEADS * HEAD_DIM, H))
    spec.update(_nvfp4("v", ATTN_SLOTS, KV_HEADS * HEAD_DIM, H))
    spec.update(_nvfp4("mix", L, H, NV * DV))
    spec.update(_nvfp4("gate", L, INTERMEDIATE, H))
    spec.update(_nvfp4("up", L, INTERMEDIATE, H))
    spec.update(_nvfp4("down", L, H, INTERMEDIATE))
    spec.update(
        {
            "lm_W": ((HEAD_VOCAB, H // 2), _U8),
            "lm_SW": ((HEAD_VOCAB, H // 16), _U8),
            "embedding": ((vocab, H), _F16),
            "norm_in": ((L, H), _F16),
            "norm_post": ((L, H), _F16),
            "layer_kind": ((L,), _I32),
            "layer_slot": ((L,), _I32),
            "layer_gx": ((L + 1, _gx_width("verify")), _F32),
            "layer_gw": ((L + 1, _gx_width("verify")), _F32),
            "tap_mask": ((L,), _I32),
            "conv_w": ((GDN_SLOTS, CONV_DIM, CONV_WIDTH), _F16),
            "a_log": ((GDN_SLOTS, NV), _F32),
            "dt_bias": ((GDN_SLOTS, NV), _F16),
            "gdn_norm": ((GDN_SLOTS, DV), _F16),
            "q_norm": ((ATTN_SLOTS, HEAD_DIM), _F16),
            "k_norm": ((ATTN_SLOTS, HEAD_DIM), _F16),
            "rope_base": ((capacity, ROTARY_DIM), _F32),
            "final_norm": ((H,), _F16),
        }
    )
    return spec


def state_spec(capacity: int) -> Spec:
    """Shapes and dtypes of the persistent state the round reads and commits:
    the committed KV cache of ``capacity`` positions, the GDN states, the conv
    windows, the draft's KV ring, the last round's accepted taps and the
    scalars ``base_len``, ``accepted_count`` and ``anchor_token``."""
    return {
        "kv_cache": ((ATTN_SLOTS, 2, KV_HEADS, capacity, HEAD_DIM), _F16),
        "gdn_state": ((GDN_SLOTS, NV, DK, DV), _F32),
        "conv_state": ((GDN_SLOTS, CONV_DIM, CONV_WIDTH), _F16),
        "draft_kv": ((DRAFT_LAYERS, 2, D_KV_HEADS, WINDOW, D_HEAD_DIM), _F16),
        "tap_hidden": ((MAX_ACCEPT, TAP_DIM), _F16),
        "base_len": ((1,), _I32),
        "accepted_count": ((1,), _I32),
        "anchor_token": ((1,), _I32),
    }


def codebook_spec() -> Spec:
    """The tree build's predecessor and successor codebooks."""
    return {
        "pred_codebook": ((HEAD_VOCAB, RANK), _F16),
        "succ_codebook": ((HEAD_VOCAB, RANK), _F16),
    }


# ---------------------------------------------------------------------------
# Workspace
# ---------------------------------------------------------------------------

# Sizes of the persistent programs' cross-CTA scratch per target, fixed by
# each program's build (its GEMM tiling and attention split for that target):
# float32 partial sums, int32 tile counters, attention partial outputs and
# row statistics.  Every other workspace shape is target independent.  The
# CPU test tests/cpu/cake/test_cake_ddtree_round_workspace.py checks these
# sizes, the barrier words and the TMA-encoded phase buffers against the
# generated kernels and bindings.
_SCRATCH = {
    "sm_110a": dict(draft_partials=524288, draft_counters=342, draft_o_part=163840, draft_ml_part=2560,
                    verify_partials=262144, verify_counters=5760,
                    verify_o_part={32: 983040, 64: 1966080}, verify_ml_part={32: 7680, 64: 15360}),
    "sm_120a": dict(draft_partials=1835008, draft_counters=902, draft_o_part=524288, draft_ml_part=8192,
                    verify_partials=950272, verify_counters=19072,
                    verify_o_part={32: 2752512, 64: 2752512}, verify_ml_part={32: 21504, 64: 21504}),
    "sm_121a": dict(draft_partials=524288, draft_counters=342, draft_o_part=196608, draft_ml_part=3072,
                    verify_partials=262144, verify_counters=5760,
                    verify_o_part={32: 786432, 64: 786432}, verify_ml_part={32: 6144, 64: 6144}),
}  # fmt: skip
DRAFT_BAR = (
    17 * DRAFT_LAYERS + 2
)  # barrier words of the draft: 17 sites per layer, 2 at the start
VERIFY_BAR = (
    8 * BASE_LAYERS + 1
)  # barrier words of the verify: 8 sites per layer, 1 at the end
_ROWS = 64  # rows of the phase buffers (activation rows padded to the MMA tile)
_DRAFT_ROWS, _DELTA_ROWS, _BLOCK_ROWS = (
    16,
    16,
    8,
)  # proposal rows padded, delta rows, block rows
_TOPK_PART_ROWS = 8  # rows of each CTA's top-16 partials
_CODE, _SF = (
    HIDDEN // 2,
    HIDDEN // 16,
)  # bytes per row of an NVFP4 activation over the hidden size


def _draft_workspace(sm_count: int, plan: dict) -> Spec:
    R, F, D, B, H = _ROWS, _DRAFT_ROWS, _DELTA_ROWS, _BLOCK_ROWS, HIDDEN
    QN, KVN = D_HEADS * D_HEAD_DIM, D_KV_HEADS * D_HEAD_DIM
    return {
        "xa": ((R, _CODE), _U8), "sxa": ((R, _SF), _U8),
        "xq": ((3, R, _CODE), _U8), "sxq": ((3, R, _SF), _U8),
        "xdl": ((2, R, _CODE), _U8), "sxdl": ((2, R, _SF), _U8),
        "xo": ((R, QN // 2), _U8), "sxo": ((R, QN // 16), _U8),
        "xdn": ((R, INTERMEDIATE // 2), _U8), "sxdn": ((R, INTERMEDIATE // 16), _U8),
        "xh": ((F, _CODE), _U8), "sxh": ((F, _SF), _U8),
        "hn": ((F, H), _F16), "a": ((F, H), _F16),
        "support_ids": ((PROPOSAL_ROWS, CANDIDATES), _I32),
        "unary_values": ((PROPOSAL_ROWS, CANDIDATES), _F32),
        "z16": ((F, RANK), _F16),
        "fc_out": ((D, H), _F32), "delta": ((D, H), _F16),
        "h": ((B, H), _F32), "a2": ((B, H), _F16), "c": ((F, KP_DIM), _F16),
        "q": ((B, QN), _F16), "kb": ((B, KVN), _F16), "vb": ((B, KVN), _F16),
        "kd": ((D, KVN), _F16), "vd": ((D, KVN), _F16),
        "o": ((B, QN), _F16), "ao": ((B, H), _F16),
        "y_gate": ((B, INTERMEDIATE), _F16), "y_up": ((B, INTERMEDIATE), _F16), "ff": ((B, H), _F16),
        "partials": ((plan["draft_partials"],), _F32), "counters": ((plan["draft_counters"],), _I32),
        "o_part": ((plan["draft_o_part"],), _F32), "ml_part": ((plan["draft_ml_part"],), _F32),
        "tk_partials": ((sm_count, _TOPK_PART_ROWS, CANDIDATES), _I64), "tk_ticket": ((1,), _I32),
        "dbg_w": ((1,), _I32), "dbg_sf": ((1,), _U8), "dbg_h": ((1,), _F16), "dbg_f": ((1,), _F32),
    }  # fmt: skip


def _verify_workspace(n_tree: int, plan: dict) -> Spec:
    R, H = _ROWS, HIDDEN
    MIX_K = NV * DV
    return {
        "xs": ((2, R, H), _F16), "down": ((R, H), _F16), "tap_tree": ((R, TAP_DIM), _F16),
        "y_qkv": ((R, CONV_DIM), _F16), "y_z": ((R, NV * DV), _F16), "y_a": ((R, NV), _F16),
        "y_b": ((R, NV), _F16), "y_q": ((R, HEADS * 2 * HEAD_DIM), _F16),
        "y_k": ((R, KV_HEADS * HEAD_DIM), _F16), "y_v": ((R, KV_HEADS * HEAD_DIM), _F16),
        "partials": ((plan["verify_partials"],), _F32), "counters": ((plan["verify_counters"],), _I32),
        "mx": ((R, MIX_K), _F16), "mix": ((R, H), _F16), "y_gate": ((R, INTERMEDIATE), _F16),
        "xq": ((3, R, _CODE), _U8), "sx": ((3, R, _SF), _U8), "y16": ((R, H), _F16),
        "xo": ((R, MIX_K // 2), _U8), "sxo": ((R, MIX_K // 16), _U8),
        "xd": ((R, INTERMEDIATE // 2), _U8), "sxd": ((R, INTERMEDIATE // 16), _U8),
        "y_up": ((R, INTERMEDIATE), _F16),
        "o_part": ((plan["verify_o_part"][n_tree],), _F32), "ml_part": ((plan["verify_ml_part"][n_tree],), _F32),
        "conv_x_tree": ((GDN_SLOTS, R, CONV_DIM), _F16), "gdn_stash": ((GDN_SLOTS, R, STASH_CELL), _U8),
        "kv_tree": ((ATTN_SLOTS, 2, KV_HEADS, R, HEAD_DIM), _F16),
        "dbg_w": ((1,), _I32), "dbg_sf": ((1,), _U8), "dbg_h": ((1,), _F16),
        "node_argmax": ((NODES,), _I32), "lm_keys": ((NODES,), _I64), "lm_ticket": ((1,), _I32),
    }  # fmt: skip


def workspace_spec(n_tree: int, sm_count: int, target: str) -> Spec:
    """Shapes and dtypes of the round's caller-owned workspace on ``target``
    for the tree capacity ``n_tree`` and a grid of ``sm_count`` CTAs, keyed
    ``draft.*`` (the draft's phase buffers, its proposals and its ticket
    words), ``tree.*`` (the tree build's node buffers), ``verify.*`` (the
    verify's phase buffers, the tree rows' K / V, conv inputs, GDN stash and
    taps, the argmax and its ticket words), ``accept.*`` (the accepted rows,
    the emitted tokens and the accept's ticket) and ``bar`` (the barrier words
    of the draft, then of the verify).  Allocate it zeroed
    (:func:`allocate_workspace`); the ticket and counter words reset
    themselves and must be zero at the first launch only."""
    _stage_programs(target, n_tree)
    if sm_count < 1:
        raise ValueError(f"sm_count must be positive, got {sm_count}")
    plan = _SCRATCH[target]
    spec: Spec = {f"draft.{k}": v for k, v in _draft_workspace(sm_count, plan).items()}
    spec.update({f"verify.{k}": v for k, v in _verify_workspace(n_tree, plan).items()})
    spec.update(
        {
            "tree.node_token": ((NODES,), _I32),
            "tree.node_parent": ((NODES,), _I32),
            "tree.node_depth": ((NODES,), _I32),
            "tree.verify_pos": ((NODES,), _I32),
            "tree.node_score": ((NODES,), _F32),
            "tree.anc_mask": ((NODES, 2), _I32),
            "tree.valid_count": ((1,), _I32),
            "accept.accept_idx": ((MAX_ACCEPT,), _I32),
            "accept.out_tokens": ((MAX_ACCEPT + 1,), _I32),
            "accept.ticket": ((1,), _I32),
            "bar": ((DRAFT_BAR + VERIFY_BAR,), _I32),
        }
    )
    return spec


def allocate_workspace(
    n_tree: int, device: torch.device | int, *, sm_count: Optional[int] = None
) -> dict[str, torch.Tensor]:
    """A zeroed workspace (:func:`workspace_spec`) on ``device``."""
    index = _index(device)
    target = target_for(index)
    sm = _sm_count(index) if sm_count is None else sm_count
    return {
        name: torch.zeros(shape, dtype=dtype, device=torch.device("cuda", index))
        for name, (shape, dtype) in workspace_spec(n_tree, sm, target).items()
    }


# ---------------------------------------------------------------------------
# Binding
# ---------------------------------------------------------------------------


def _check(
    tensors: Mapping[str, Any], spec: Spec, what: str, device: Optional[torch.device]
) -> None:
    """Without ``device``: presence, type, shape and dtype; with it: device,
    contiguity and a 16-byte aligned address, as the kernels load the tensors
    in 16-byte vectors (``prepare`` checks every group's shapes first)."""
    missing = [name for name in spec if name not in tensors]
    if missing:
        raise ValueError(f"cake_ddtree_round: {what} lacks {missing}")
    for name, (shape, dtype) in spec.items():
        t = tensors[name]
        if device is None:
            if not isinstance(t, torch.Tensor):
                raise TypeError(f"cake_ddtree_round: {what}[{name!r}] is not a tensor")
            if tuple(t.shape) != tuple(shape) or t.dtype != dtype:
                raise ValueError(
                    f"cake_ddtree_round: {what}[{name!r}] must be {dtype} {list(shape)}, got {t.dtype} {list(t.shape)}"
                )
        elif t.device != device:
            raise ValueError(
                f"cake_ddtree_round: {what}[{name!r}] is on {t.device}, the round on {device}"
            )
        elif not t.is_contiguous():
            raise ValueError(f"cake_ddtree_round: {what}[{name!r}] must be contiguous")
        elif t.data_ptr() % 16:
            raise ValueError(
                f"cake_ddtree_round: {what}[{name!r}] must be 16-byte aligned"
            )


class _Launch:
    """One stage's launch, its positional arguments bound once."""

    __slots__ = ("args", "entry", "program", "stage")

    def __init__(
        self,
        stage: str,
        program,
        target: str,
        values: Mapping[str, Any],
        grid: tuple[int, int, int],
    ):
        _check_args(stage, program)
        self.stage, self.program = stage, program
        self.entry = _entry(program, target)
        views = _VIEWS[stage]
        scalars = _SCALARS[stage]
        args: list[Any] = []
        for name in _PARAMS[stage]:
            value = values[name]
            if name in scalars:
                args.append(scalars[name](value))
            elif value is None:
                args.append(None)
            else:
                args.append(value.view(views[name]) if name in views else value)
        self.args = (*args, *grid)

    def __call__(self) -> None:
        self.entry(*self.args)


def _prepare_stage(
    stage: str, values: Mapping[str, Any], *, n_tree: int, device: torch.device | int
):
    """One stage's launch alone (``"draft"``, ``"build"``, ``"verify"`` or
    ``"accept"``), its tensors and scalars keyed by the binding's argument
    names (the host takes the views the binding needs); calling the result
    launches the stage on the current PyTorch stream.  For the stage tests
    only: it checks no tensor shape (the bindings read the extents the
    programs were built for), so a malformed call writes out of bounds.
    Callers use :func:`prepare`, which checks a whole round's tensors.  A
    draft or verify launch needs its barrier words zero."""
    import tvm_ffi

    index = _index(device)
    target = target_for(index)
    program = _stage_programs(target, n_tree)[stage]
    launch = _Launch(stage, program, target, values, grids(_sm_count(index))[stage])
    dev = torch.device("cuda", index)

    def run() -> None:
        with torch.cuda.device(dev), tvm_ffi.use_torch_stream():
            launch()

    run.program = program  # type: ignore[attr-defined]
    return run


class DDTreeRound:
    """A prepared round (:func:`prepare`).  :meth:`run` issues the draft, the
    zero of the barrier words, the tree build, the verify and the accept on
    the current PyTorch stream.  After a round, ``state["accepted_count"]``
    rows of ``out_tokens`` are the emitted tokens, the last one the next
    anchor.  :meth:`draft`, :meth:`build`, :meth:`verify` and :meth:`accept`
    launch one stage alone (the draft and the verify zero their own barrier
    words first).  :meth:`draft` zeroes its barrier words again after its
    launch, because the draft of a later :meth:`run` needs them zero."""

    def __init__(self, device: torch.device, target: str, n_tree: int, launches: dict[str, _Launch],
                 bar: torch.Tensor, draft_bar: int, out_tokens: torch.Tensor, accept_idx: torch.Tensor):  # fmt: skip
        self.device, self.target, self.n_tree = device, target, n_tree
        self._launches = launches
        self._bar, self._draft_bar = bar, draft_bar
        self.out_tokens, self.accept_idx = out_tokens, accept_idx

    @property
    def programs(self) -> dict[str, Any]:
        return {stage: launch.program for stage, launch in self._launches.items()}

    def run(self) -> None:
        """Issue the round on the current PyTorch stream.  As with any PyTorch
        op, a bound tensor allocated on another stream must stay alive (by
        ``Tensor.record_stream`` or a synchronize) until the round's work on
        the current stream completes."""
        import tvm_ffi

        launches = self._launches
        with torch.cuda.device(self.device), tvm_ffi.use_torch_stream():
            launches["draft"]()
            self._bar.zero_()
            launches["build"]()
            launches["verify"]()
            launches["accept"]()

    __call__ = run

    def _stage(
        self, stage: str, bar: Optional[torch.Tensor] = None, *, rezero: bool = False
    ) -> None:
        import tvm_ffi

        with torch.cuda.device(self.device), tvm_ffi.use_torch_stream():
            if bar is not None:
                bar.zero_()
            self._launches[stage]()
            if rezero and bar is not None:
                bar.zero_()

    def draft(self) -> None:
        # The draft's barriers count arrivals and never reset: zero them after
        # the launch too, so the draft of a later run() waits at each barrier.
        self._stage("draft", self._bar[: self._draft_bar], rezero=True)

    def build(self) -> None:
        self._stage("build")

    def verify(self) -> None:
        self._stage("verify", self._bar[self._draft_bar :])

    def accept(self) -> None:
        self._stage("accept")


def prepare(
    draft: Mapping[str, torch.Tensor],
    base: Mapping[str, torch.Tensor],
    codebooks: Mapping[str, torch.Tensor],
    state: Mapping[str, torch.Tensor],
    workspace: Mapping[str, torch.Tensor],
    *,
    n_tree: int,
    vocab: int,
    mask_token: int,
    logit_mult: float = 1.0,
    logit_softcap: float = 0.0,
) -> DDTreeRound:
    """Check the caller's tensors and bind the round's four launches.

    ``draft`` / ``base`` (:func:`draft_spec`, :func:`base_spec`), ``codebooks``
    (:func:`codebook_spec`) and ``state`` (:func:`state_spec`; the capacity is
    ``kv_cache``'s fourth extent, a multiple of 64, also the rows of the RoPE
    tables) are keyed by the binding's argument names; ``workspace`` is
    :func:`workspace_spec`'s.  ``vocab`` is the rows of the embedding tables
    and must equal the rows of the lm_heads and the codebooks (248320): the
    draft's top-16 and the verify's argmax rank every lm_head row, so every
    row is a token id the round may emit; ``mask_token`` the draft block's
    mask id; ``logit_mult`` and ``logit_softcap`` the draft head's logit transform
    (``softcap * tanh(mult * logit / softcap)`` when ``softcap > 0``).  Every
    tensor is contiguous, on the round's device and 16-byte aligned (the
    kernels load the tensors in 16-byte vectors).  The state, the workspace
    and the outputs are updated in place by every run."""
    kv = state.get("kv_cache") if isinstance(state, Mapping) else None
    if not isinstance(kv, torch.Tensor):
        raise ValueError("cake_ddtree_round: state lacks a 'kv_cache' tensor")
    index = _index(kv.device)
    device = torch.device("cuda", index)
    target = target_for(index)
    programs = _stage_programs(target, n_tree)
    sm = _sm_count(index)
    capacity = int(kv.shape[3]) if kv.dim() == 5 else -1
    if capacity < 64 or capacity % 64:
        raise ValueError(
            f"cake_ddtree_round: the capacity (kv_cache's 4th extent) must be a positive multiple of 64, got {capacity}"
        )
    if vocab != HEAD_VOCAB:
        raise ValueError(
            f"vocab must equal {HEAD_VOCAB} (the lm_head rows; the kernels rank "
            f"every head row), got {vocab}"
        )
    if not 0 <= mask_token < vocab:
        raise ValueError(f"mask_token must be in [0, vocab), got {mask_token}")
    dspec, bspec = draft_spec(vocab, capacity), base_spec(vocab, capacity)
    cspec, wspec = codebook_spec(), workspace_spec(n_tree, sm, target)
    groups = (
        (draft, dspec, "draft"),
        (base, bspec, "base"),
        (codebooks, cspec, "codebooks"),
        (state, state_spec(capacity), "state"),
        (workspace, wspec, "workspace"),
    )
    for where in (None, device):
        for tensors, spec, what in groups:
            _check(tensors, spec, what, where)
    ws = workspace
    draft_bar = DRAFT_BAR
    bar = ws["bar"]
    g = grids(sm)

    # Only the checked tensors are bound: the other keys of a mapping that
    # holds more than its specification are ignored.
    def scope(prefix: str) -> dict[str, torch.Tensor]:
        return {
            name[len(prefix) :]: ws[name] for name in wspec if name.startswith(prefix)
        }

    dw, vw, tree = scope("draft."), scope("verify."), scope("tree.")
    draft_values = {
        **{k: draft[k] for k in dspec}, **dw, **{k: state[k] for k in ("tap_hidden", "accepted_count", "base_len", "anchor_token", "draft_kv")},
        "bar": bar[:draft_bar], "C": capacity, "vocab": vocab, "mask_token": mask_token,
        "logit_mult": logit_mult, "logit_softcap": logit_softcap,
    }  # fmt: skip
    build_values = {
        "support_ids": dw["support_ids"], "unary_values": dw["unary_values"],
        "selector_z": dw["z16"][:PROPOSAL_ROWS], "anchor_token": state["anchor_token"],
        "base_len": state["base_len"], **{k: codebooks[k] for k in cspec}, "n_tree": n_tree, **tree,
        "cand_token": None, "cand_logp": None, "cand_state": None,
    }  # fmt: skip
    verify_values = {
        **{k: base[k] for k in bspec}, **vw, **tree, **{k: state[k] for k in ("conv_state", "gdn_state", "kv_cache", "base_len")},
        "bar": bar[draft_bar:], "vocab": vocab, "C": capacity,
    }  # fmt: skip
    accept_values = {
        "node_token": tree["node_token"], "node_parent": tree["node_parent"],
        "node_argmax": vw["node_argmax"], "valid_count": tree["valid_count"],
        "tap_tree": vw["tap_tree"], "kv_tree": vw["kv_tree"], "gdn_stash": vw["gdn_stash"],
        "conv_x_tree": vw["conv_x_tree"],
        **{k: state[k] for k in ("kv_cache", "gdn_state", "conv_state", "base_len", "accepted_count", "anchor_token", "tap_hidden")},
        "accept_idx": ws["accept.accept_idx"], "out_tokens": ws["accept.out_tokens"],
        "ticket": ws["accept.ticket"], "C": capacity,
    }  # fmt: skip
    values = {
        "draft": draft_values,
        "build": build_values,
        "verify": verify_values,
        "accept": accept_values,
    }
    launches = {
        stage: _Launch(stage, programs[stage], target, values[stage], g[stage])
        for stage in programs
    }
    return DDTreeRound(
        device,
        target,
        n_tree,
        launches,
        bar,
        draft_bar,
        ws["accept.out_tokens"],
        ws["accept.accept_idx"],
    )
