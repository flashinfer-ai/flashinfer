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

The prompt prefill of the DDTree round's model (Qwen3.8-27B with W4A4 NVFP4
linear layers and its DFlash2 draft model, batch 1) on SM110a, SM120a and
SM121a.  It writes the caller's round state (:func:`flashinfer.cake_ddtree_round.state_spec`)
in place, so a :class:`flashinfer.cake_ddtree_round.DDTreeRound` on the same
buffers continues from the prompt:

- ``kv_cache[a, :, :, :P]``: every attention slot's K (after the q / k norm and
  RoPE) and V of the prompt rows (HND);
- ``gdn_state`` and ``conv_state``: every GDN slot's final state and its last
  four raw ``qkv`` rows (the oldest in column 0, zeros in front when ``P < 4``),
  from zero;
- ``base_len = P`` and ``anchor_token``, the greedy argmax of row ``P - 1``;
- with ``A0 = min(P, 16)``: ``tap_hidden[:A0]`` (the taps of rows
  ``[P - A0, P)``), ``accepted_count = A0`` and the draft ring slots ``p % 2048``
  of the positions ``p`` in ``[max(0, P - A0 - 2048), P - A0)``.

No other state byte is written.  The prompt runs in chunks of ``chunk`` rows;
each chunk reads the earlier chunks' K / V, GDN states and conv windows from
the state.  Per chunk and layer the generated programs of
``flashinfer.jit.cake_ddtree_round`` (``PREFILL_*``) run the norms with the
NVFP4 quantizer, the W4A4 linears at any row count (grouped launches on
SM120a / SM121a, CTA pairs on SM110a), the GDN gate products, the causal conv
and the gated norms; FlashInfer's chunked GDN
(:func:`flashinfer.gdn_prefill.chunk_gated_delta_rule`) and causal attention
(FA2 paged on the slot's rows, or cuDNN on ``[P0 + T]``-row K / V views) run
between them.  The draft fc, ``RMS_P``, the draft K / V linears and the ring
append write the draft's KV ring, and the NVFP4 LM head's argmax the anchor.
Every linear sums each output's K in one CTA (or CTA pair) in one order, so the
state's bytes do not depend on the grid; they do depend on ``chunk`` only
through the attention and the chunked GDN.

:func:`prepare_prefill` checks the caller's tensors (host-known metadata) and
reads the model's layer table once (``layer_kind``, ``layer_slot``,
``tap_mask``, ``layer_gx`` / ``layer_gw`` of the LM head; one synchronization);
:meth:`DDTreePrefill.run` reads no tensor.  The workspace
(:func:`prefill_workspace_spec`) is caller-owned and zero at the first run.
FlashInfer's attention wrappers and chunked GDN keep their own host-side plans
and workspaces.
"""

from __future__ import annotations

import functools
from collections.abc import Mapping
from typing import Any, Callable, Optional

import torch

from . import cake_ddtree_round as host

__all__ = [
    "ATTENTION_BACKENDS",
    "DEFAULT_CHUNK",
    "DDTreePrefill",
    "allocate_prefill_workspace",
    "default_attention_backend",
    "prefill_workspace_spec",
    "prepare_prefill",
]

H = host.HIDDEN
INTER = host.INTERMEDIATE
NK, NV, DK, DV = host.NK, host.NV, host.DK, host.DV
CONV_DIM = host.CONV_DIM
HEADS, KV_HEADS, HEAD_DIM = host.HEADS, host.KV_HEADS, host.HEAD_DIM
TAP_DIM, WINDOW, MAX_ACCEPT = host.TAP_DIM, host.WINDOW, host.MAX_ACCEPT
D_KV_HEADS, D_HEAD_DIM = host.D_KV_HEADS, host.D_HEAD_DIM
#: Rows of the taps the draft ring and ``tap_hidden`` read at most.
TAP_ROWS = WINDOW + MAX_ACCEPT
#: Rows of one draft ring write at most (the ring's slots).
DRAFT_ROWS = WINDOW
#: FA2's / cuDNN's float workspace bytes.
ATTENTION_WORKSPACE = 256 << 20
#: The chunk rows per target (the fastest of the measured 2048 / 4096 / 8192).
DEFAULT_CHUNK = {"sm_110a": 4096, "sm_120a": 4096, "sm_121a": 8192}
#: ``"fa2"``: FA2 paged over the slot's rows (``page_size`` = capacity);
#: ``"cudnn_ragged"``: cuDNN on ``[P0 + T]``-row K / V views of the slot.
ATTENTION_BACKENDS = ("fa2", "cudnn_ragged")
_F16, _F32, _I32, _U8 = torch.float16, torch.float32, torch.int32, torch.uint8
LM_ROWS = 32  # rows of the LM-head argmax build (one valid row)
LM_ITEMS = host.HEAD_VOCAB // 128  # its work items: 128 vocabulary rows each

# The grids' constants of the generated programs.
_CONV_TILE, _CONV_CTAS = 32, 5  # rows of a thread; CTAs per row tile
_QK_SLOTS, _QK_WARPS = HEADS + 2 * KV_HEADS, 8  # warp items of a row; warps of a CTA
_GATE_BLOCKS = HEADS * HEAD_DIM // 16  # NVFP4 blocks of an attention output row
_ZNORM_BLOCKS = NV * DV // 16  # NVFP4 blocks of a GDN output row
_ELEM_THREADS = 256
_RING_ITEMS, _RING_WARPS = D_KV_HEADS, 8
_E0_M, _E0_N = 256, 128  # sm_12x linear tile: rows, weight rows
_E2_M, _E2_F = 256, 64  # sm_12x gate | up tile: rows, features
_PAIR_M, _PAIR_N = 256, 256  # sm_110a CTA-pair linear tile: token rows, weight rows
_PAIR_E2_F = 128  # sm_110a CTA-pair gate | up tile features
_AB_TILE = 64  # GDN a | b tile rows

#: The sm_12x grouped linears: group -> the loader identifier's middle.
_E0 = ("QKV_Z", "QKV", "MIX", "DOWN", "DRAFT_KV")
#: The sm_110a linears by (weight rows, K).
_LINEAR_SM110 = {
    (12288, 5120): "Q",
    (1024, 5120): "KV",
    (5120, 6144): "O",
    (10240, 5120): "QKV",
    (6144, 5120): "Z",
    (5120, 17408): "DOWN",
}


def default_attention_backend(target: str) -> str:
    """cuDNN on SM110a (1.8x FA2 there at 4096-row chunks), FA2 on SM120a and
    SM121a (cuDNN is slower there)."""
    return "cudnn_ragged" if target == "sm_110a" else "fa2"


def _cdiv(a: int, b: int) -> int:
    return -(-a // b)


def prefill_workspace_spec(chunk: int) -> host.Spec:
    """The caller-owned buffers of a prefill in chunks of ``chunk`` rows: the
    residual stream (two buffers, read and written alternately) and its
    ``delta``, the f16 norm rows, the NVFP4 activations (codes and scales) of
    the 5120-, 6144- and 17408-wide linears, the linears' f16 outputs, the GDN
    kernel's contiguous inputs and gates, the attention output, the taps of the
    last ``2048 + 16`` prompt rows, the draft stage, the LM-head argmax words,
    the chunk's token ids, the attention backend's float workspace and small
    index words.  Zero at the first run."""
    T, n = chunk, DRAFT_ROWS
    return {
        "x": ((T, H), _F16), "x2": ((T, H), _F16), "delta": ((T, H), _F16), "y16": ((T, H), _F16),
        "xa": ((T, H // 2), _U8), "xa_sf": ((T, H // 16), _U8),
        "xm": ((T, NV * DV // 2), _U8), "xm_sf": ((T, NV * DV // 16), _U8),
        "xh": ((T, INTER // 2), _U8), "xh_sf": ((T, INTER // 16), _U8),
        "qkv": ((T, CONV_DIM), _F16), "z": ((T, NV * DV), _F16),
        "qg": ((T, HEADS * 2 * HEAD_DIM), _F16), "kk": ((T, KV_HEADS * HEAD_DIM), _F16),
        "vv": ((T, KV_HEADS * HEAD_DIM), _F16), "q_out": ((T, HEADS, HEAD_DIM), _F16),
        "o_attn": ((T, HEADS, HEAD_DIM), _F16),
        "gq": ((T, NK, DK), _F16), "gk": ((T, NK, DK), _F16), "gv": ((T, NV, DV), _F16),
        "alpha": ((T, NV), _F32), "beta": ((T, NV), _F32), "o_gdn": ((T, NV, DV), _F16),
        "taps": ((TAP_ROWS, TAP_DIM), _F16),
        "fc": ((n, H), _F32), "d_delta": ((n, H), _F16), "d_x": ((n, H // 2), _U8), "d_sf": ((n, H // 16), _U8),
        "d_k": ((n, D_KV_HEADS * D_HEAD_DIM), _F16), "d_v": ((n, D_KV_HEADS * D_HEAD_DIM), _F16),
        "lm_x": ((LM_ROWS, H // 2), _U8), "lm_sf": ((LM_ROWS, H // 16), _U8),
        "lm_argmax": ((64,), _I32), "lm_margin": ((64,), _F32), "lm_keys": ((64,), torch.int64),
        "lm_ticket": ((1,), _I32), "lm_pairs": ((LM_ITEMS * 64 * 2,), _F32), "lm_valid": ((1,), _I32),
        "tokens": ((T,), _I32), "zero_mask": ((1,), _I32), "cu_seqlens": ((2,), _I32),
        "seq_lens": ((2,), _I32), "kv_page": ((1,), _I32), "gdn_slots": ((host.GDN_SLOTS,), _I32),
        "attention_float": ((ATTENTION_WORKSPACE,), _U8),
    }  # fmt: skip


def allocate_prefill_workspace(
    chunk: int, device: torch.device | int
) -> dict[str, torch.Tensor]:
    """Zeroed tensors of :func:`prefill_workspace_spec` ``(chunk)`` on ``device``."""
    dev = (
        torch.device("cuda", device)
        if isinstance(device, int)
        else torch.device(device)
    )
    return {
        name: torch.zeros(shape, dtype=dtype, device=dev)
        for name, (shape, dtype) in prefill_workspace_spec(chunk).items()
    }


# ---------------------------------------------------------------------------
# Programs
# ---------------------------------------------------------------------------


def _pick(program, target: str):
    """A loader constant, or the member of a ``{target: program}`` split."""
    return program[target] if isinstance(program, Mapping) else program


@functools.cache
def _entry(program, target: str):
    return program.entry(target)


class _Program:
    """One generated program on one target, called with its arguments by name
    (the binding's order is the loader's ``args``) and its grid."""

    __slots__ = ("entry", "name", "params", "program")

    def __init__(self, program, target: str):
        if target not in program.targets:
            raise RuntimeError(
                f"{program.name} ships no {target!r} build; its targets are {list(program.targets)}"
            )
        self.program, self.name = program, program.name
        self.params = tuple(program.args)
        if self.params[-3:] != ("grid_x", "grid_y", "grid_z"):
            raise RuntimeError(
                f"the generated {program.name} binding takes {list(self.params)}: no grid"
            )
        self.params = self.params[:-3]
        self.entry = _entry(program, target)

    def __call__(self, grid: int, **values: Any) -> None:
        if set(values) != set(self.params):
            raise RuntimeError(
                f"the generated {self.name} binding takes {list(self.params)}; the host passes {sorted(values)}"
            )
        self.entry(*(values[name] for name in self.params), grid, 1, 1)


def _programs(target: str) -> dict[str, _Program]:
    """The prefill's programs on ``target``, by role."""
    from .jit import cake_ddtree_round as p

    roles = {
        "rms": p.PREFILL_RMS, "rms_embed": p.PREFILL_RMS_EMBED, "rms_y16": p.PREFILL_RMS_Y16,
        "conv": p.PREFILL_CONV, "qk_rope": p.PREFILL_QK_ROPE, "attn_gate": p.PREFILL_ATTN_GATE,
        "znorm": p.PREFILL_ZNORM, "ring": p.PREFILL_DRAFT_RING, "quant": p.PREFILL_QUANT,
        "rms_p": p.PREFILL_RMS_P, "gdn_ab": p.PREFILL_GDN_AB,
    }  # fmt: skip
    if target == "sm_110a":
        roles["lm"] = p.PREFILL_LM_SM110
        roles["fc"] = p.PREFILL_FC_SM110
        roles["e2"] = p.PREFILL_E2_SM110
        for name in _LINEAR_SM110.values():
            roles[f"linear_{name}"] = getattr(p, f"PREFILL_LINEAR_{name}_SM110")
    elif target in ("sm_120a", "sm_121a"):
        sm = target[3:6]
        roles["lm"] = p.PREFILL_LM_SM12X
        roles["fc"] = getattr(p, f"PREFILL_FC_SM{sm}")
        roles["e2"] = getattr(p, f"PREFILL_E2_SM{sm}")
        for group in _E0:
            roles[f"e0_{group}"] = getattr(p, f"PREFILL_E0_{group}_SM{sm}")
    else:
        raise RuntimeError(
            f"cake_ddtree_prefill: no programs for {target}; it ships for sm_110a, sm_120a, sm_121a"
        )
    return {
        role: _Program(_pick(program, target), target)
        for role, program in roles.items()
    }


def _u32(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.uint32)


# ---------------------------------------------------------------------------
# The prefill
# ---------------------------------------------------------------------------


class _NoTimer:
    def __call__(self, name: str):
        return self

    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


class DDTreePrefill:
    """A prepared prefill (:func:`prepare_prefill`).  :meth:`run` prefills a
    prompt on the current PyTorch stream."""

    def __init__(self, device: torch.device, target: str, chunk: int, attention_backend: str,
                 base: Mapping[str, torch.Tensor], draft: Mapping[str, torch.Tensor],
                 state: Mapping[str, torch.Tensor], workspace: Mapping[str, torch.Tensor],
                 table: dict) -> None:  # fmt: skip
        self.device, self.target, self.chunk = device, target, chunk
        self.attention_backend = attention_backend
        self.base, self.draft, self.state, self.ws = base, draft, state, workspace
        self.capacity = int(state["kv_cache"].shape[3])
        self.vocab = int(base["embedding"].shape[0])
        self.kind, self.slot, self.masks = table["kind"], table["slot"], table["masks"]
        self.lm_gx, self.lm_gw = table["lm_gx"], table["lm_gw"]
        self.L = len(self.kind)
        self.sm12 = target != "sm_110a"
        self.sms = host._sm_count(device.index)
        self.k = _programs(target)
        self.gx, self.gw = base["layer_gx"], base["layer_gw"]
        self.dgx, self.dgw = draft["layer_gx"], draft["layer_gw"]
        self._gdn_pool = state["gdn_state"].transpose(
            -1, -2
        )  # [slot][hv][v][k]: the GDN kernel's layout
        self._gdn_slot = [
            workspace["gdn_slots"][g : g + 1] for g in range(host.GDN_SLOTS)
        ]
        self.scale_gdn = float(torch.tensor(DK**-0.5, dtype=_F32))
        from .prefill import (
            BatchPrefillWithPagedKVCacheWrapper,
            BatchPrefillWithRaggedKVCacheWrapper,
        )

        if attention_backend == "cudnn_ragged":
            self.attn: Any = BatchPrefillWithRaggedKVCacheWrapper(workspace["attention_float"], kv_layout="NHD",
                                                                  backend="cudnn")  # fmt: skip
        else:
            self.attn = BatchPrefillWithPagedKVCacheWrapper(workspace["attention_float"], kv_layout="HND",
                                                            backend="fa2")  # fmt: skip
        self.timer: Callable = _NoTimer()
        # recorded after the last plan's host-to-device copy (_plan_attention)
        self._planned: Optional[torch.cuda.Event] = None

    # ---- launches ----------------------------------------------------------
    def _gx1(
        self, layer: int, e: int, draft: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        gx, gw = (self.dgx, self.dgw) if draft else (self.gx, self.gw)
        return gx[layer, e : e + 1], gw[layer, e : e + 1]

    def _rms(self, x, delta, w, g_x, x_out, packed, sf, M: int) -> None:
        self.k["rms"](M, x=_u32(x), delta=_u32(delta), w_eff=_u32(w), g_x=g_x, x_out=_u32(x_out),
                      packed=_u32(packed), sf=sf, M=M)  # fmt: skip

    def _e0(
        self,
        group: str,
        X,
        SX,
        stacks,
        outs,
        M: int,
        slot: int,
        layer: int,
        draft: bool = False,
    ) -> None:
        """sm_12x grouped linear: ``stacks`` [(W, SW)] of the group, ``outs`` their f16 outputs."""
        tiles = _cdiv(M, _E0_M) * sum(int(w.shape[1]) // _E0_N for w, _ in stacks)
        values = {"X": X, "SX": SX}
        for i, (w, sw) in enumerate(stacks):
            values[f"W{i}"], values[f"SW{i}"] = w, sw
        for i, y in enumerate(outs):
            values[f"y{i}"] = _u32(y)
        gx, gw = (self.dgx, self.dgw) if draft else (self.gx, self.gw)
        self.k[f"e0_{group}"](
            min(self.sms, tiles),
            **values,
            layer_gx=gx,
            layer_gw=gw,
            M=M,
            slot=slot,
            layer=layer,
        )

    def _linear(self, W, SW, X, SX, y, g_x, g_w, M: int) -> None:
        """sm_110a CTA-pair linear of one weight ``W`` ``[N, K/2]``."""
        n, k = int(W.shape[0]), int(W.shape[1]) * 2
        tiles = n // _PAIR_N * _cdiv(M, _PAIR_M)
        self.k[f"linear_{_LINEAR_SM110[(n, k)]}"](min(2 * tiles, self.sms // 2 * 2), W=W, SW=SW, X=X[:M], SX=SX[:M],
                                                   y=y, g_x=g_x, g_w=g_w, M=M)  # fmt: skip

    # ---- one chunk ---------------------------------------------------------
    def _attention(self, a: int, P0: int, T: int, layer: int, tm) -> None:
        b, st, ws = self.base, self.state, self.ws
        qg, kk, vv = ws["qg"][:T], ws["kk"][:T], ws["vv"][:T]
        X, SX = ws["xa"], ws["xa_sf"]
        with tm("gemm_qkv"):
            if self.sm12:
                self._e0("QKV", X, SX, [(b["q_W"], b["q_SW"]), (b["k_W"], b["k_SW"]), (b["v_W"], b["v_SW"])],
                         [ws["qg"], ws["kk"], ws["vv"]], T, a, layer)  # fmt: skip
            else:
                for e, (nm, y) in enumerate(
                    (("q", ws["qg"]), ("k", ws["kk"]), ("v", ws["vv"]))
                ):
                    self._linear(
                        b[nm + "_W"][a],
                        b[nm + "_SW"][a],
                        X,
                        SX,
                        y,
                        *self._gx1(layer, e),
                        T,
                    )
        kv = st["kv_cache"][a]
        q_out = ws["q_out"][:T]
        with tm("qk_rope_kv"):
            self.k["qk_rope"](max(1, min(_cdiv(T * _QK_SLOTS, _QK_WARPS), 8 * self.sms)), qg=_u32(qg), k_in=_u32(kk),
                              v_in=_u32(vv), q_norm=_u32(b["q_norm"][a]), k_norm=_u32(b["k_norm"][a]),
                              rope_base=b["rope_base"], kv=_u32(kv), q_out=_u32(q_out), rows=T, p0=P0, C=self.capacity,
                              qg_row_words=qg.shape[1] // 2, kv_row_words=kk.shape[1] // 2)  # fmt: skip
        o = ws["o_attn"][:T]
        with tm("attention"):
            if (
                self.attention_backend == "cudnn_ragged"
            ):  # K / V: [P0 + T, KV_HEADS, HEAD_DIM] views of the slot
                rows = P0 + T
                self.attn.run(
                    q_out,
                    kv[0, :, :rows].transpose(0, 1),
                    kv[1, :, :rows].transpose(0, 1),
                    out=o,
                )
            else:
                self.attn.run(q_out, st["kv_cache"][a : a + 1], out=o)
        with tm("attn_gate_quant"):
            self.k["attn_gate"](max(1, _cdiv(T * _GATE_BLOCKS, _ELEM_THREADS)), o=_u32(o.reshape(T, -1)), qg=_u32(qg),
                                g_x=self._gx1(layer, 3)[0], packed=_u32(ws["xm"][:T]), sf=ws["xm_sf"][:T], rows=T,
                                qg_row_words=qg.shape[1] // 2)  # fmt: skip

    def _gdn(self, gs: int, T: int, layer: int, tm, y16) -> None:
        from .gdn_prefill import chunk_gated_delta_rule

        b, st, ws = self.base, self.state, self.ws
        X, SX = ws["xa"], ws["xa_sf"]
        qkv, z = ws["qkv"][:T], ws["z"][:T]
        with tm("gemm_qkv_z"):
            if self.sm12:
                self._e0("QKV_Z", X, SX, [(b["qkv_W"], b["qkv_SW"]), (b["z_W"], b["z_SW"])], [ws["qkv"], ws["z"]], T,
                         gs, layer)  # fmt: skip
            else:
                self._linear(
                    b["qkv_W"][gs],
                    b["qkv_SW"][gs],
                    X,
                    SX,
                    ws["qkv"],
                    *self._gx1(layer, 0),
                    T,
                )
                self._linear(
                    b["z_W"][gs], b["z_SW"][gs], X, SX, ws["z"], *self._gx1(layer, 1), T
                )
        alpha, beta = ws["alpha"][:T], ws["beta"][:T]
        with tm("gdn_ab"):
            self.k["gdn_ab"](_cdiv(T, _AB_TILE), Y=y16, WA=b["a_W"][gs], WB=b["b_W"][gs], a_log=b["a_log"][gs],
                             dt_bias=b["dt_bias"][gs], alpha=alpha, beta=beta, ab=alpha.view(torch.uint32), rows=T)  # fmt: skip
        gq, gk, gv = ws["gq"][:T], ws["gk"][:T], ws["gv"][:T]
        with tm("conv"):
            self.k["conv"](_cdiv(T, _CONV_TILE) * _CONV_CTAS, qkv=_u32(qkv), conv_w=_u32(b["conv_w"][gs]),
                           conv_state=_u32(st["conv_state"][gs]), q_out=_u32(gq), k_out=_u32(gk), v_out=_u32(gv),
                           rows=T, qkv_row_words=qkv.shape[1] // 2)  # fmt: skip
        o = ws["o_gdn"][:T]
        with tm("gdn_chunk"):
            chunk_gated_delta_rule(gq, gk, gv, g=alpha, beta=beta, scale=self.scale_gdn,
                                   initial_state=self._gdn_pool, output_final_state=True, cu_seqlens=ws["cu_seqlens"],
                                   use_qk_l2norm_in_kernel=False, output=o, output_state=self._gdn_pool,
                                   use_cp=False, state_indices=self._gdn_slot[gs])  # fmt: skip
        with tm("znorm_quant"):
            self.k["znorm"](max(1, _cdiv(T * _ZNORM_BLOCKS, _ELEM_THREADS)), o=_u32(o.reshape(T, -1)), z=_u32(z),
                            norm_w=_u32(b["gdn_norm"][gs]), g_x=self._gx1(layer, 3)[0], packed=_u32(ws["xm"][:T]),
                            sf=ws["xm_sf"][:T], rows=T, z_row_words=z.shape[1] // 2)  # fmt: skip

    def _taps(self, layer: int, xcur, P0: int, T: int, tap_lo: int) -> None:
        m = self.masks[layer]
        r0 = max(P0, tap_lo)
        if not m or r0 >= P0 + T:
            return
        with self.timer("taps"):
            for t in range(5):
                if m >> t & 1:
                    self.ws["taps"][
                        r0 - tap_lo : P0 + T - tap_lo, t * H : (t + 1) * H
                    ].copy_(xcur[r0 - P0 : T])

    def _plan_attention(self, P0: int, T: int) -> None:
        ws, cpu = self.ws, dict(dtype=_I32, device="cpu")
        if self._planned is not None:
            # A plan writes the wrapper's pinned host buffer and copies it to the
            # device on the stream; the host runs a chunk ahead of the GPU, so the
            # previous plan's copy must have run before this plan rewrites the buffer.
            self._planned.synchronize()
        if self.attention_backend == "cudnn_ragged":
            ws["seq_lens"][0:1].fill_(P0 + T)
            ws["seq_lens"][1:2].fill_(T)
            # fixed maxima (the chunk and the capacity): one cuDNN graph for every prompt length
            self.attn.plan(torch.tensor([0, T], **cpu), torch.tensor([0, P0 + T], **cpu), num_qo_heads=HEADS,
                           num_kv_heads=KV_HEADS, head_dim_qk=HEAD_DIM, causal=True, sm_scale=HEAD_DIM**-0.5,
                           q_data_type=_F16, kv_data_type=_F16, seq_lens=ws["seq_lens"][0:1],
                           seq_lens_q=ws["seq_lens"][1:2], max_token_per_sequence=self.chunk,
                           max_sequence_kv=self.capacity)  # fmt: skip
        else:
            self.attn.plan(torch.tensor([0, T], **cpu), torch.tensor([0, 1], **cpu), ws["kv_page"],
                           torch.tensor([P0 + T], **cpu), num_qo_heads=HEADS, num_kv_heads=KV_HEADS,
                           head_dim_qk=HEAD_DIM, page_size=self.capacity, causal=True, pos_encoding_mode="NONE",
                           sm_scale=HEAD_DIM**-0.5, q_data_type=_F16, kv_data_type=_F16)  # fmt: skip
        self._planned = torch.cuda.Event()
        self._planned.record()

    def _chunk(self, ids, P0: int, T: int, P: int, tap_lo: int):
        b, ws, tm = self.base, self.ws, self.timer
        xa, xb = (
            ws["x"],
            ws["x2"],
        )  # the residual stream: each norm reads one buffer and writes the other
        delta = ws["delta"]
        X, SX = ws["xa"], ws["xa_sf"]
        with tm("attn_plan"):
            self._plan_attention(P0, T)
        ws["cu_seqlens"][1:2].fill_(T)
        tok = ws["tokens"][:T]
        tok.copy_(ids[P0 : P0 + T])
        cur, nxt = xa, xb
        y16 = None
        for layer in range(self.L):
            with tm("rms_quant_in"):
                if (
                    layer == 0
                ):  # the embedding gather, RMS_U, the quantizer and the f16 rows
                    self.k["rms_embed"](T, embedding=_u32(b["embedding"]), token=tok, w_eff=_u32(b["norm_in"][0]),
                                        g_x=self._gx1(0, 0)[0], x_out=_u32(nxt[:T]), y_out=_u32(ws["y16"][:T]),
                                        packed=_u32(X[:T]), sf=SX[:T], M=T, vocab=self.vocab)  # fmt: skip
                    y16 = ws["y16"][:T]
                elif (
                    self.kind[layer] != 1
                ):  # GDN: also the f16 rows (the a | b products read them); no taps
                    self.k["rms_y16"](T, x=_u32(cur[:T]), delta=_u32(delta[:T]), w_eff=_u32(b["norm_in"][layer]),
                                      g_x=self._gx1(layer, 0)[0], x_out=_u32(nxt[:T]), y_out=_u32(ws["y16"][:T]),
                                      packed=_u32(X[:T]), sf=SX[:T], tap_mask=ws["zero_mask"].view(torch.uint32),
                                      tap_tree=_u32(ws["taps"]), M=T)  # fmt: skip
                    y16 = ws["y16"][:T]
                else:
                    self._rms(cur[:T], delta[:T], b["norm_in"][layer], self._gx1(layer, 0)[0], nxt[:T], X[:T],
                              SX[:T], T)  # fmt: skip
                    y16 = None
            cur, nxt = nxt, cur
            if layer > 0:
                self._taps(layer - 1, cur, P0, T, tap_lo)
            if self.kind[layer] == 1:
                self._attention(self.slot[layer], P0, T, layer, tm)
            else:
                self._gdn(self.slot[layer], T, layer, tm, y16)
            with tm("gemm_mix"):
                if self.sm12:
                    self._e0(
                        "MIX",
                        ws["xm"],
                        ws["xm_sf"],
                        [(b["mix_W"], b["mix_SW"])],
                        [delta],
                        T,
                        layer,
                        layer,
                    )
                else:
                    self._linear(b["mix_W"][layer], b["mix_SW"][layer], ws["xm"], ws["xm_sf"], delta,
                                 *self._gx1(layer, 3), T)  # fmt: skip
            with tm("rms_quant_post"):
                self._rms(
                    cur[:T],
                    delta[:T],
                    b["norm_post"][layer],
                    self._gx1(layer, 4)[0],
                    nxt[:T],
                    X[:T],
                    SX[:T],
                    T,
                )
            cur, nxt = nxt, cur
            with tm("gemm_gate_up_swiglu"):
                if self.sm12:
                    grid = min(self.sms, _cdiv(T, _E2_M) * (INTER // _E2_F))
                else:
                    grid = min(
                        2 * _cdiv(T, _PAIR_M) * (INTER // _PAIR_E2_F), self.sms // 2 * 2
                    )
                self.k["e2"](grid, X=X, SX=SX, W_gate=b["gate_W"], SW_gate=b["gate_SW"], W_up=b["up_W"],
                             SW_up=b["up_SW"], packed=_u32(ws["xh"]), sf=ws["xh_sf"], layer_gx=self.gx,
                             layer_gw=self.gw, M=T, slot=layer, layer=layer)  # fmt: skip
            with tm("gemm_down"):
                if self.sm12:
                    self._e0(
                        "DOWN",
                        ws["xh"],
                        ws["xh_sf"],
                        [(b["down_W"], b["down_SW"])],
                        [delta],
                        T,
                        layer,
                        layer,
                    )
                else:
                    self._linear(b["down_W"][layer], b["down_SW"][layer], ws["xh"], ws["xh_sf"], delta,
                                 *self._gx1(layer, 6), T)  # fmt: skip
        # the last layer's output x + down: only its tap rows and row P - 1 are read
        last = self.L - 1
        if self.masks[last]:
            r0 = max(P0, tap_lo)
            if r0 < P0 + T:
                with tm("last_residual"):
                    torch.add(
                        cur[r0 - P0 : T], delta[r0 - P0 : T], out=nxt[r0 - P0 : T]
                    )
                self._taps(last, nxt, P0, T, tap_lo)
        return cur, delta

    # ---- the whole prefill -------------------------------------------------
    @torch.no_grad()
    def run(self, prompt_ids: torch.Tensor, timer: Optional[Callable] = None) -> dict:
        """Prefill ``prompt_ids`` (``P`` token ids, an integer tensor on the
        prefill's device; ``1 <= P <= capacity - 8``; ids in ``[0, vocab)``,
        not checked) on the current PyTorch stream.  Returns the host-side
        facts ``P``, ``A0``, ``lo`` (the first ring position written) and the
        ``chunks`` ``(P0, T)``.  ``timer`` (optional): a callable taking an op
        name and returning a context manager around that op's launches."""
        import tvm_ffi

        if prompt_ids.device != self.device or prompt_ids.dtype not in (
            torch.int32,
            torch.int64,
        ):
            raise ValueError(f"prompt_ids must be an integer tensor on {self.device}, got {prompt_ids.dtype} on "
                             f"{prompt_ids.device}")  # fmt: skip
        ids = prompt_ids.flatten()
        P = int(ids.numel())
        if not 1 <= P <= self.capacity - 8:
            raise ValueError(
                f"need 1 <= P <= capacity - 8, got P={P}, capacity={self.capacity}"
            )
        self.timer = timer if timer is not None else _NoTimer()
        try:
            with torch.cuda.device(self.device), tvm_ffi.use_torch_stream():
                return self._run(ids, P)
        finally:
            self.timer = _NoTimer()

    def _run(self, ids, P: int) -> dict:
        st, ws, b, d, tm = self.state, self.ws, self.base, self.draft, self.timer
        A0 = min(P, MAX_ACCEPT)
        lo = max(
            0, P - A0 - WINDOW
        )  # the draft ring reads the taps of [lo, P - A0), tap_hidden those of [P - A0, P)
        with tm("state_zero"):
            st["gdn_state"].zero_()
            st["conv_state"].zero_()
        chunks = []
        for P0 in range(0, P, self.chunk):
            T = min(self.chunk, P - P0)
            chunks.append((P0, T))
            xcur, delta = self._chunk(ids, P0, T, P, lo)
        r = chunks[-1][1] - 1  # row P - 1 of the last chunk
        L = self.L
        with tm("lm_head"):
            xo = ws["x2"] if xcur.data_ptr() != ws["x2"].data_ptr() else ws["x"]
            self._rms(xcur[r : r + 1], delta[r : r + 1], b["final_norm"], self._gx1(L, 0)[0], xo[:1], ws["lm_x"],
                      ws["lm_sf"], 1)  # fmt: skip
            self.k["lm"](min(LM_ITEMS, self.sms), W=b["lm_W"], SW=b["lm_SW"], X=ws["lm_x"], SX=ws["lm_sf"],
                         node_argmax=ws["lm_argmax"], node_margin=ws["lm_margin"],
                         keys=ws["lm_keys"].view(torch.uint64), ticket=ws["lm_ticket"].view(torch.uint32),
                         pairs=ws["lm_pairs"], valid_count=ws["lm_valid"], g_x=self.lm_gx, g_w=self.lm_gw)  # fmt: skip
            st["anchor_token"].copy_(ws["lm_argmax"][:1])
        st["base_len"].fill_(P)
        taps = ws["taps"]
        n = P - A0 - lo
        if n > 0:
            with tm("draft_fc"):
                if self.sm12:
                    grid = _cdiv(n, 128) * (H // 128)
                else:
                    grid = _cdiv(n, 256) * (H // 128)
                self.k["fc"](grid, X=taps[:n], W=d["fc_W"], y=ws["fc"][:n], rows=n)
            dd = ws["d_delta"][:n]
            with tm(
                "draft_norm_quant"
            ):  # RMS_P: every draft layer's input, and draft layer 0's NVFP4 codes
                self.k["rms_p"](max(1, min(n, 8 * self.sms)), x=ws["fc"][:n], w=_u32(d["hidden_norm"]),
                                g_x=self._gx1(0, 2, draft=True)[0], y_out=_u32(dd), packed=_u32(ws["d_x"][:n]),
                                sf=ws["d_sf"][:n], M=n)  # fmt: skip
            for layer in range(int(d["k_W"].shape[0])):
                if layer > 0:
                    with tm("draft_quant"):
                        nb = n * H // 16
                        self.k["quant"](max(1, _cdiv(nb, _ELEM_THREADS)), x=_u32(dd),
                                        g_x=self._gx1(layer, 2, draft=True)[0], packed=_u32(ws["d_x"][:n]),
                                        sf=ws["d_sf"][:n], n_blocks=nb)  # fmt: skip
                with tm("gemm_draft_kv"):
                    if self.sm12:
                        self._e0("DRAFT_KV", ws["d_x"], ws["d_sf"], [(d["k_W"], d["k_SW"]), (d["v_W"], d["v_SW"])],
                                 [ws["d_k"], ws["d_v"]], n, layer, layer, draft=True)  # fmt: skip
                    else:
                        self._linear(d["k_W"][layer], d["k_SW"][layer], ws["d_x"], ws["d_sf"], ws["d_k"],
                                     *self._gx1(layer, 2, draft=True), n)  # fmt: skip
                        self._linear(d["v_W"][layer], d["v_SW"][layer], ws["d_x"], ws["d_sf"], ws["d_v"],
                                     *self._gx1(layer, 3, draft=True), n)  # fmt: skip
                with tm("draft_ring_append"):
                    self.k["ring"](max(1, min(_cdiv(n * _RING_ITEMS, _RING_WARPS), 8 * self.sms)),
                                   k_in=_u32(ws["d_k"][:n]), v_in=_u32(ws["d_v"][:n]), k_norm=_u32(d["k_norm"][layer]),
                                   rope_draft=d["rope_draft"], draft_kv=_u32(st["draft_kv"][layer]), rows=n, lo=lo,
                                   C=self.capacity, kv_row_words=D_KV_HEADS * D_HEAD_DIM // 2)  # fmt: skip
        st["tap_hidden"][:A0].copy_(taps[P - A0 - lo : P - lo])
        st["accepted_count"].fill_(A0)
        return dict(P=P, A0=A0, lo=lo, chunks=chunks)

    __call__ = run


def prepare_prefill(
    base: Mapping[str, torch.Tensor],
    draft: Mapping[str, torch.Tensor],
    state: Mapping[str, torch.Tensor],
    workspace: Mapping[str, torch.Tensor],
    *,
    chunk: Optional[int] = None,
    attention_backend: Optional[str] = None,
) -> DDTreePrefill:
    """Check the caller's tensors and bind a prefill.

    ``base`` / ``draft`` / ``state`` are the round's tensors
    (:func:`flashinfer.cake_ddtree_round.base_spec`, ``draft_spec``,
    ``state_spec``), ``workspace`` :func:`prefill_workspace_spec` ``(chunk)``.
    ``chunk``: rows of one chunk (default :data:`DEFAULT_CHUNK` of the target).
    ``attention_backend``: one of :data:`ATTENTION_BACKENDS` (default
    :func:`default_attention_backend`).  The grouped linears read one
    activation, so the model's ``g_x`` of attention q / k / v (entries 0-2),
    GDN qkv / z (0-1), gate / up (4-5) and the draft's k / v (2-3) must be
    bitwise equal; a model where they are not is refused.  Reads the layer
    table once (one synchronization).  Every tensor is contiguous, on one
    device and 16-byte aligned."""
    kv = state.get("kv_cache") if isinstance(state, Mapping) else None
    if not isinstance(kv, torch.Tensor):
        raise ValueError("cake_ddtree_prefill: state lacks a 'kv_cache' tensor")
    if attention_backend is not None and attention_backend not in ATTENTION_BACKENDS:
        raise ValueError(
            f"attention_backend must be one of {ATTENTION_BACKENDS}, got {attention_backend!r}"
        )
    if chunk is not None and int(chunk) < 1:
        raise ValueError(f"chunk must be positive, got {chunk}")
    index = host._index(kv.device)
    device = torch.device("cuda", index)
    target = host.target_for(index)
    chunk = DEFAULT_CHUNK[target] if chunk is None else int(chunk)
    backend = (
        default_attention_backend(target)
        if attention_backend is None
        else attention_backend
    )
    capacity = int(kv.shape[3]) if kv.dim() == 5 else -1
    if capacity < 64 or capacity % 64:
        raise ValueError(
            f"cake_ddtree_prefill: the capacity (kv_cache's 4th extent) must be a positive multiple of 64, got {capacity}"
        )
    vocab = (
        int(base["embedding"].shape[0])
        if isinstance(base.get("embedding"), torch.Tensor)
        else -1
    )
    groups = (
        (base, host.base_spec(vocab, capacity), "base"),
        (draft, host.draft_spec(vocab, capacity), "draft"),
        (state, host.state_spec(capacity), "state"),
        (workspace, prefill_workspace_spec(chunk), "workspace"),
    )
    for where in (None, device):
        for tensors, spec, what in groups:
            host._check(tensors, spec, what, where)
    kind = base["layer_kind"].tolist()
    gx = base["layer_gx"].tolist()
    gw = base["layer_gw"].tolist()
    dgx = draft["layer_gx"].tolist()
    L = len(kind)
    bad: list[tuple[int | str, int]] = [(l, e) for l in range(L) for e in ((1, 2) if kind[l] == 1 else (1,)) + (5,)
           if gx[l][e] != gx[l][0 if e < 4 else 4]]  # fmt: skip
    bad += [("draft", l) for l in range(len(dgx) - 1) if dgx[l][3] != dgx[l][2]]
    if bad:
        raise ValueError(
            f"cake_ddtree_prefill: grouped linears with unequal g_x (layer, entry): {bad[:8]}"
        )
    table = dict(kind=kind, slot=base["layer_slot"].tolist(), masks=base["tap_mask"].tolist(),
                 lm_gx=float(gx[L][0]), lm_gw=float(gw[L][0]))  # fmt: skip
    workspace["lm_valid"].fill_(1)
    workspace["kv_page"].zero_()
    workspace["gdn_slots"].copy_(torch.arange(host.GDN_SLOTS, dtype=_I32))
    workspace["cu_seqlens"][0:1].zero_()
    workspace["zero_mask"].zero_()
    return DDTreePrefill(
        device, target, chunk, backend, base, draft, state, workspace, table
    )
