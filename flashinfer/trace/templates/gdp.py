# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""TraceTemplate for Gated DeltaProduct (GDP) prefill."""

import math
from copy import deepcopy
from typing import cast

import torch

from ..template import Const, Scalar, Tensor, TraceTemplate, Var


@torch.no_grad()
def _gdp_prefill_reference(
    q, k, v, g, beta, initial_state, cu_seqlens, scale, num_householder
):
    """Gated DeltaProduct prefill reference, state V-major as ``[N, H, V, K]``.

    Per real token, with ``n = num_householder`` and sub-token rows
    ``t*n .. t*n + n - 1`` of k/v/beta,

        S = alpha_t S
        for j in 0..n-1:
            v_new = beta_{t,j} * (v_{t,j} - S k_{t,j})
            S += v_new (x) k_{t,j}
        o_t = scale * S q_t
    """
    total_seq_len, num_q_heads, head_size = q.shape
    num_k_heads = k.shape[1]
    num_v_heads = v.shape[1]
    num_sab_heads = max(num_q_heads, num_v_heads)
    num_seqs = cu_seqlens.size(0) - 1
    n = int(num_householder)
    device = q.device

    if scale is None or scale == 0.0:
        scale = 1.0 / math.sqrt(head_size)

    q_exp = q.float().repeat_interleave(num_sab_heads // num_q_heads, dim=1)
    k_exp = k.float().repeat_interleave(num_sab_heads // num_k_heads, dim=1)
    v_exp = v.float().repeat_interleave(num_sab_heads // num_v_heads, dim=1)
    g_f32 = (
        torch.ones(total_seq_len, num_sab_heads, dtype=torch.float32, device=device)
        if g is None
        else g.float()
    )
    beta_f32 = (
        torch.ones(total_seq_len * n, num_sab_heads, dtype=torch.float32, device=device)
        if beta is None
        else beta.float()
    )

    output = torch.zeros(
        (total_seq_len, num_sab_heads, v.shape[2]), dtype=q.dtype, device=device
    )
    final_state = torch.zeros(
        (num_seqs, num_sab_heads, v.shape[2], head_size),
        dtype=torch.float32,
        device=device,
    )

    for seq_idx in range(num_seqs):
        start = int(cu_seqlens[seq_idx].item())
        end = int(cu_seqlens[seq_idx + 1].item())
        if end <= start:
            if initial_state is not None:
                final_state[seq_idx] = initial_state[seq_idx].float()
            continue
        if initial_state is not None:
            state = initial_state[seq_idx].clone().float()  # [H, V, K]
        else:
            state = torch.zeros(
                (num_sab_heads, v.shape[2], head_size),
                dtype=torch.float32,
                device=device,
            )
        for t in range(start, end):
            state = state * g_f32[t][:, None, None]
            for j in range(t * n, t * n + n):
                key = k_exp[j]
                v_new = v_exp[j] - torch.einsum("hvk,hk->hv", state, key)
                v_new = beta_f32[j][:, None] * v_new
                state = state + v_new[:, :, None] * key[:, None, :]
            projected = torch.einsum("hvk,hk->hv", state, q_exp[t])
            output[t] = (scale * projected).to(q.dtype)
        final_state[seq_idx] = state

    return output, final_state


def _gdp_prefill_init(
    *,
    total_seq_len: int,
    expanded_seq_len: int = 0,  # derived
    num_seqs: int = 4,
    len_cu_seqlens: int = 0,  # derived
    num_householder: int = 2,
    num_q_heads: int = 4,
    num_k_heads: int = 4,
    num_v_heads: int = 8,
    head_size: int = 128,
    device: str = "cuda",
    seed: int = 0,
):
    """Build inputs for ``flashinfer.gdp_prefill.chunk_gated_delta_product``."""
    del expanded_seq_len, len_cu_seqlens
    torch.manual_seed(seed)
    num_sab_heads = max(num_q_heads, num_v_heads)
    expanded = total_seq_len * num_householder

    def qkv(rows, num_heads, normalize):
        x = torch.randn(rows, num_heads, head_size, dtype=torch.float32, device=device)
        if normalize:
            x = torch.nn.functional.normalize(x, p=2.0, dim=-1)
        return x.to(torch.bfloat16).contiguous()

    base = total_seq_len // max(1, num_seqs)
    rem = total_seq_len % max(1, num_seqs)
    cum = [0]
    for i in range(num_seqs):
        cum.append(cum[-1] + base + (1 if i < rem else 0))
    return {
        "q": qkv(total_seq_len, num_q_heads, True),
        "k": qkv(expanded, num_k_heads, True),
        "v": qkv(expanded, num_v_heads, False),
        "g": torch.empty(
            total_seq_len, num_sab_heads, dtype=torch.float32, device=device
        ).uniform_(0.1, 1.0),
        "beta": torch.empty(
            expanded, num_sab_heads, dtype=torch.float32, device=device
        ).uniform_(0.1, 1.0),
        "num_householder": num_householder,
        "cu_seqlens": torch.tensor(cum, dtype=torch.int64, device=device),
    }


class _GDPTraceTemplate(TraceTemplate):
    def _build_axis_extractors(self):
        extractors = super()._build_axis_extractors()
        if "num_o_heads" in self.axes:
            # Gates and states are optional; Q/V always define the output heads.
            extractors["num_o_heads"] = lambda kwargs: max(
                int(kwargs["q"].shape[1]), int(kwargs["v"].shape[1])
            )
        return extractors


_gdp_prefill_default_trace = _GDPTraceTemplate(
    op_type="gdp",
    name_prefix="gdp_prefill",
    description=(
        "Gated DeltaProduct prefill: num_householder beta-gated Householder "
        "updates per token with one per-head scalar decay per token. k/v/beta "
        "ride the expanded sub-token timeline; q, g and the outputs live at "
        "real-token rows. The state is in k-last layout [N, H, V, K]."
    ),
    axes={
        "total_seq_len": Var(
            description="Total number of real tokens across all sequences in the batch."
        ),
        "expanded_seq_len": Var(
            description="Total sub-token rows, total_seq_len * num_householder."
        ),
        "num_seqs": Var(description="Number of sequences in the batch."),
        "num_householder": Const(
            description="Householder updates per token.", abbrev="n"
        ),
        "num_q_heads": Const(description="Number of query heads.", abbrev="qk"),
        "num_k_heads": Const(description="Number of key heads.", abbrev=""),
        "num_v_heads": Const(
            description="Number of value heads (GVA: more value heads than query heads).",
            abbrev="v",
        ),
        "head_size": Const(
            description="Dimension of each attention head (K in query/key space, V in value space).",
            abbrev="d",
        ),
        "len_cu_seqlens": Var(description="Length of cu_seqlens array (num_seqs + 1)."),
    },
    inputs={
        "q": Tensor(
            ["total_seq_len", "num_q_heads", "head_size"],
            description="Query tensor at real-token rows.",
        ),
        "k": Tensor(
            ["expanded_seq_len", "num_k_heads", "head_size"],
            description="Key tensor on the expanded sub-token timeline.",
        ),
        "v": Tensor(
            ["expanded_seq_len", "num_v_heads", "head_size"],
            description="Value tensor on the expanded sub-token timeline.",
        ),
        "g": Tensor(
            ["total_seq_len", "num_v_heads"],
            optional=True,
            description="Per-head forget gate in linear space, at real-token rows.",
        ),
        "beta": Tensor(
            ["expanded_seq_len", "num_v_heads"],
            optional=True,
            description="Per-head, per-Householder update gate, post-sigmoid.",
        ),
        "num_householder": Scalar(
            "int32",
            description="Householder updates per token.",
        ),
        "initial_state": Tensor(
            ["num_seqs", "num_v_heads", "head_size", "head_size"],
            optional=True,
            description="Incoming recurrent state in k-last layout [N, H, V, K].",
        ),
        "cu_seqlens": Tensor(
            ["len_cu_seqlens"],
            description="Cumulative real-token sequence lengths for variable-length batching.",
        ),
        "scale": Scalar(
            "float32",
            optional=True,
            description="Scale factor. Default is 1/sqrt(head_size).",
        ),
    },
    outputs={
        "output": Tensor(
            ["total_seq_len", "num_v_heads", "head_size"],
            dtype_from="q",
            description="Attention output at real-token rows. Shape follows num_v_heads in GVA mode.",
        ),
        "final_state": Tensor(
            ["num_seqs", "num_v_heads", "head_size", "head_size"],
            dtype="float32",
            description="Outgoing recurrent state in k-last layout [N, H, V, K].",
        ),
    },
    constraints=[
        "expanded_seq_len == total_seq_len * num_householder",
        "num_householder >= 1",
        "num_k_heads == num_q_heads or num_k_heads == num_v_heads",
        "num_v_heads >= num_q_heads",
        "num_v_heads % num_q_heads == 0",
        "len_cu_seqlens == num_seqs + 1",
        "total_seq_len == cu_seqlens[-1].item()",
    ],
    tags=["stage:prefill", "status:verified"],
    reference=_gdp_prefill_reference,
    init=_gdp_prefill_init,
)


@torch.no_grad()
def _gdp_prefill_pool_reference(
    q,
    k,
    v,
    g,
    beta,
    initial_state,
    cu_seqlens,
    scale,
    num_householder,
    state_indices,
    output_state=None,
    output_final_state=False,
    use_qk_l2norm_in_kernel=False,
):
    """Independent compact recurrence, gathering and scattering only pool slots."""
    dtype = q.dtype
    if use_qk_l2norm_in_kernel:
        q = torch.nn.functional.normalize(q.float(), dim=-1)
        k = torch.nn.functional.normalize(k.float(), dim=-1)
    selected = initial_state.index_select(0, state_indices.long())
    output, final = _gdp_prefill_reference(
        q, k, v, g, beta, selected, cu_seqlens, scale, num_householder
    )
    output = output.to(dtype)
    if not output_final_state:
        return output, None
    destination = output_state.clone()
    destination.index_copy_(0, state_indices.long(), final.to(destination.dtype))
    return output, destination


_gdp_prefill_pool_reference._trace_reference_dependencies = (  # type: ignore[attr-defined]
    _gdp_prefill_reference,
)


def _gdp_prefill_pool_init(
    *,
    total_seq_len: int,
    num_seqs: int = 4,
    state_pool_rows: int = 0,
    len_cu_seqlens: int = 0,
    expanded_seq_len: int = 0,
    num_householder: int = 2,
    num_q_heads: int = 4,
    num_k_heads: int = 4,
    num_v_heads: int = 8,
    head_size: int = 128,
    device: str = "cuda",
    seed: int = 0,
):
    inputs = _gdp_prefill_init(
        total_seq_len=total_seq_len,
        num_seqs=num_seqs,
        len_cu_seqlens=len_cu_seqlens,
        expanded_seq_len=expanded_seq_len,
        num_householder=num_householder,
        num_q_heads=num_q_heads,
        num_k_heads=num_k_heads,
        num_v_heads=num_v_heads,
        head_size=head_size,
        device=device,
        seed=seed,
    )
    heads = max(num_q_heads, num_v_heads)
    rows = state_pool_rows or num_seqs
    if rows < num_seqs:
        raise ValueError("state_pool_rows must be at least num_seqs")
    inputs.update(
        initial_state=torch.zeros(rows, heads, head_size, head_size, device=device),
        output_state=torch.zeros(rows, heads, head_size, head_size, device=device),
        output_final_state=True,
        state_indices=torch.arange(num_seqs, device=device, dtype=torch.int32),
    )
    return inputs


_gdp_prefill_pool_init._trace_init_dependencies = (  # type: ignore[attr-defined]
    _gdp_prefill_init,
)
_gdp_prefill_pool_trace = deepcopy(_gdp_prefill_default_trace)
_gdp_prefill_pool_trace.name_prefix = "gdp_prefill_pool"
_gdp_prefill_pool_trace.reference = _gdp_prefill_pool_reference
_gdp_prefill_pool_trace.init = _gdp_prefill_pool_init
_gdp_prefill_pool_trace.axes["state_pool_rows"] = Var(
    description="Rows in the recurrent state pool."
)
cast(Const, _gdp_prefill_pool_trace.axes["num_q_heads"]).abbrev = "q"
cast(Const, _gdp_prefill_pool_trace.axes["num_k_heads"]).abbrev = "k"
_gdp_prefill_pool_trace.axes["num_o_heads"] = Const(
    description="max(num_q_heads, num_v_heads).", abbrev=""
)
# Pool traces cover both grouped-query and grouped-value head layouts.
for _name, _spec in _gdp_prefill_pool_trace.inputs.items():
    if isinstance(_spec, Tensor) and _name not in ("q", "k", "v"):
        _spec.dim_names = [
            "num_o_heads" if d == "num_v_heads" else d for d in _spec.dim_names
        ]
cast(Tensor, _gdp_prefill_pool_trace.inputs["initial_state"]).dim_names[0] = (
    "state_pool_rows"
)
_gdp_prefill_pool_trace.inputs.update(
    state_indices=Tensor(["num_seqs"]),
    output_state=Tensor(
        ["state_pool_rows", "num_o_heads", "head_size", "head_size"], optional=True
    ),
    output_final_state=Scalar("int32", optional=True),
    use_qk_l2norm_in_kernel=Scalar("int32", optional=True),
)
cast(Tensor, _gdp_prefill_pool_trace.outputs["output"]).dim_names[1] = "num_o_heads"
_gdp_prefill_pool_trace.outputs["final_state"] = Tensor(
    ["state_pool_rows", "num_o_heads", "head_size", "head_size"],
    optional=True,
    dtype_from="output_state",
    dtype="float32",
)
_gdp_prefill_pool_trace.constraints = [
    "num_o_heads == max(num_q_heads, num_v_heads)",
    "num_o_heads % num_q_heads == 0",
    "num_o_heads % num_v_heads == 0",
    "num_k_heads in (num_q_heads, num_v_heads)",
    "len_cu_seqlens == num_seqs + 1",
    "total_seq_len == cu_seqlens[-1].item()",
    "expanded_seq_len == total_seq_len * num_householder",
    "num_householder >= 1",
]


def gdp_prefill_trace(**kwargs):
    if kwargs.get("state_indices") is not None:
        return _gdp_prefill_pool_trace
    return _gdp_prefill_default_trace


gdp_prefill_trace.templates = [  # type: ignore[attr-defined]
    _gdp_prefill_default_trace,
    _gdp_prefill_pool_trace,
]


# ── GDP conv + replay speculative decode (gdp_conv_replay_decode) ─────────────


def _gdp_conv_replay_init(
    *,
    batch_size: int,
    num_tokens: int = 0,  # derived: batch_size * seq_len
    x_width: int = 0,  # x's columns; at most conv_dim means conv_dim
    pool_size: int = 0,
    conv_lines: int = 0,
    seq_len: int = 4,
    num_heads: int = 8,
    conv_rows: int = 8,
    hist_slots: int = 12,
    hist_layout: str = "banked",
    device: str = "cuda",
    seed: int = 0,
):
    """Build inputs for ``flashinfer.gdp_conv_replay_decode.gdp_conv_replay``.

    One step of B requests with T = seq_len draft tokens each, H heads. The in_proj rows hold x (the 704*H conv
    channels, then unused columns up to x_width) then the 4*H gate logits (b, a), which start at a 16-B aligned
    column; the row pitch is rounded up to 16 B, so any x_width gives the op 16-B aligned rows. Requests use pool
    slots 0..B-1 with history lengths below the flush threshold, random positions and (banked) banks. hist_slots is
    S per bank (banked) or R (canonical). rand_seed is set, so FP16 state is stored with stochastic rounding.
    """
    del num_tokens
    torch.manual_seed(seed)
    B, T, H = batch_size, seq_len, num_heads
    pool = max(pool_size, B)
    lines = max(conv_lines, B)
    conv_dim = 704 * H
    width = max(x_width, conv_dim)
    ab_offset = -(-width // 8) * 8  # BF16 columns: 16-B aligned gate logits
    pitch = -(-(ab_offset + 4 * H) // 8) * 8  # 16-B aligned rows

    def rand(*shape, dtype, s=1.0):
        return (s * torch.randn(*shape, device=device)).to(dtype)

    proj = rand(B * T, pitch, dtype=torch.bfloat16, s=0.5)
    banked = hist_layout == "banked"
    slots = (pool, H, 2, hist_slots) if banked else (pool, H, hist_slots)
    if banked:
        ring_start = torch.randint(0, conv_rows, (B,), dtype=torch.int32, device=device)
    else:
        modulus = hist_slots * conv_rows // math.gcd(hist_slots, conv_rows)
        ring_start = torch.randint(0, modulus, (B,), dtype=torch.int32, device=device)
    gate_params = torch.stack(
        [
            torch.empty(H, device=device).uniform_(-1.0, 0.5),  # A_log
            torch.randn(H, device=device),  # dt_bias
        ]
    ).contiguous()
    inputs = {
        "x": proj[:, :width],
        "ab": proj[:, ab_offset : ab_offset + 4 * H],
        "conv_weight": rand(conv_dim, 4, dtype=torch.bfloat16, s=0.5),
        "conv_state": rand(lines, conv_rows, conv_dim, dtype=torch.bfloat16, s=0.5),
        "conv_state_indices": torch.arange(B, dtype=torch.int32, device=device),
        "gate_params": gate_params,
        "state": rand(pool, H, 64, 128, dtype=torch.float16, s=0.05),
        "k_hist": rand(*slots, 3, 128, dtype=torch.float16, s=0.1),
        "u_hist": rand(*slots, 3, 64, dtype=torch.float16, s=0.1),
        "g_hist": -torch.rand(*slots, device=device),
        "state_indices": torch.arange(B, dtype=torch.int32, device=device),
        "ring_start": ring_start,
        "hist_len": torch.randint(0, 9, (B,), dtype=torch.int32, device=device),
        "valid_len": torch.randint(1, T + 1, (B,), dtype=torch.int32, device=device),
        "rand_seed": torch.randint(0, 2**31, (1,), dtype=torch.int64, device=device),
        "scale": 128**-0.5,
        "hist_layout": hist_layout,
    }
    if banked:
        inputs["hist_bank"] = torch.randint(
            0, 2, (B,), dtype=torch.int32, device=device
        )
    return inputs


_gdp_conv_replay_init._trace_init_const_axes = (  # type: ignore[attr-defined]
    "seq_len",
    "num_heads",
    "conv_rows",
    "hist_slots",
)


def _gdp_conv_replay_canonical_init(
    *,
    batch_size: int,
    num_tokens: int = 0,  # derived: batch_size * seq_len
    x_width: int = 0,  # x's columns; at most conv_dim means conv_dim
    pool_size: int = 0,
    conv_lines: int = 0,
    seq_len: int = 4,
    num_heads: int = 8,
    conv_rows: int = 8,
    hist_slots: int = 16,
    hist_layout: str = "canonical",
    device: str = "cuda",
    seed: int = 0,
):
    """``_gdp_conv_replay_init`` with canonical history buffers (hist_slots = R)."""
    assert hist_layout == "canonical"
    return _gdp_conv_replay_init(
        batch_size=batch_size,
        num_tokens=num_tokens,
        x_width=x_width,
        pool_size=pool_size,
        conv_lines=conv_lines,
        seq_len=seq_len,
        num_heads=num_heads,
        conv_rows=conv_rows,
        hist_slots=hist_slots,
        hist_layout="canonical",
        device=device,
        seed=seed,
    )


_gdp_conv_replay_canonical_init._trace_init_const_axes = (  # type: ignore[attr-defined]
    _gdp_conv_replay_init._trace_init_const_axes  # type: ignore[attr-defined]
)
_gdp_conv_replay_canonical_init._trace_init_dependencies = (  # type: ignore[attr-defined]
    _gdp_conv_replay_init,
)


def _gdp_conv_replay_seq_len(kwargs):
    """T = x's rows per request (the op reads it from the shapes)."""
    x, indices = kwargs.get("x"), kwargs.get("state_indices")
    if not isinstance(x, torch.Tensor) or not isinstance(indices, torch.Tensor):
        return None
    batch = int(indices.shape[0])
    return int(x.shape[0]) // batch if batch else None


def _gdp_conv_replay_conv_dim(kwargs):
    """704 * H, the conv channels (H from gate_params; x may be the wider in_proj row)."""
    gate_params = kwargs.get("gate_params")
    if not isinstance(gate_params, torch.Tensor) or gate_params.dim() != 2:
        return None
    return 704 * int(gate_params.shape[1])


def _gdp_conv_replay_norm_dim(kwargs):
    """64 * H, the gated norm's width (H from gate_params)."""
    gate_params = kwargs.get("gate_params")
    if not isinstance(gate_params, torch.Tensor) or gate_params.dim() != 2:
        return None
    return 64 * int(gate_params.shape[1])


def _gdp_conv_replay_canonical(namespace):
    """gated_norm = (z, weight, eps): eps as its own scalar input (None without gated_norm)."""
    gated_norm = namespace.get("gated_norm")
    eps = (
        gated_norm[2]
        if isinstance(gated_norm, (tuple, list)) and len(gated_norm) > 2
        else None
    )
    return {**namespace, "gated_norm_eps": eps}


class _ConvReplayTraceTemplate(TraceTemplate):
    """gdp_conv_replay's schema: gated_norm's eps is the input gated_norm_eps, and the API returns output only (the
    pools are written in place)."""

    return_outputs = ("output",)

    def canonical_inputs(self, namespace):
        """The Apply namespace in the form the traced definition records."""
        return _gdp_conv_replay_canonical(namespace)

    def build_fi_trace_fn(self, fi_api: str):
        build = super().build_fi_trace_fn(fi_api)

        def fi_trace(save_dir=None, name=None, **kwargs):
            return build(save_dir=save_dir, name=name, **self.canonical_inputs(kwargs))

        return fi_trace


# State dtype name token of the definitions (as mamba.py's SSD slot schemas): an FP16 / BF16 / FP32 /
# float8_e4m3fn checkpoint runs different code (FP32: the separate path only, never rounded; float8_e4m3fn: E4M3
# K / U history and row-scale inputs), so each dtype is its own definition.
_GDP_STATE_DTYPE_KEYS = {
    torch.float16: "f16",
    torch.bfloat16: "bf16",
    torch.float32: "f32",
    torch.float8_e4m3fn: "e4m3",
}
_GDP_STATE_DTYPE_NAMES = {
    "f16": "FP16",
    "bf16": "BF16",
    "f32": "FP32",
    "e4m3": "float8_e4m3fn",
}


def _gdp_conv_replay_template(hist_layout: str, state_key: str) -> TraceTemplate:
    banked = hist_layout == "banked"
    fp8 = state_key == "e4m3"
    hist = (
        ["pool_size", "num_heads", "num_banks", "hist_slots"]
        if banked
        else ["pool_size", "num_heads", "hist_slots"]
    )
    axes: dict[str, Var | Const] = {
        "batch_size": Var(description="Requests in the step (B)."),
        "num_tokens": Var(description="in_proj rows of the step, B * T."),
        "x_width": Var(
            description="x's columns: >= conv_dim (e.g. the whole in_proj row)."
        ),
        "pool_size": Var(description="Slots of the state and history pools."),
        "conv_lines": Var(description="Lines of the conv-state pool."),
        "seq_len": Const(
            description="Draft tokens per request (T, 1..8; compiled in).",
            abbrev="t",
            extract=_gdp_conv_replay_seq_len,
        ),
        "num_heads": Const(description="GDP heads (H, even).", abbrev="h"),
        "conv_rows": Const(
            description="Conv-state rows R_c per line (>= T + 2).", abbrev="rc"
        ),
        "hist_slots": Const(
            description=(
                "History slots per bank S (>= 8 + T)"
                if banked
                else "History slots R (>= 8 + 2T)"
            ),
            abbrev="s" if banked else "r",
        ),
        "conv_dim": Const(
            description="Conv channels, 704 * H.",
            abbrev="",
            extract=_gdp_conv_replay_conv_dim,
        ),
        "gate_dim": Const(
            description="Gate logits per row, 4 * H (b [3, H] then a [H]).", abbrev=""
        ),
        "norm_dim": Const(
            description="Gated-norm width, 64 * H.",
            abbrev="",
            extract=_gdp_conv_replay_norm_dim,
        ),
        "conv_width": Const(description="Conv taps.", abbrev="", value=4),
        "num_householder": Const(
            description="Householder updates per token.", abbrev="", value=3
        ),
        "head_k_dim": Const(description="K / Q head size.", abbrev="", value=128),
        "head_v_dim": Const(description="V head size.", abbrev="", value=64),
        "num_gate_params": Const(
            description="Rows of gate_params: A_log, dt_bias.", abbrev="", value=2
        ),
        "one": Const(description="Single-element tensors.", abbrev="", value=1),
    }
    if banked:
        axes["num_banks"] = Const(description="History banks.", abbrev="", value=2)
    k_hist = hist + ["num_householder", "head_k_dim"]
    u_hist = hist + ["num_householder", "head_v_dim"]
    pools = {
        "conv_state": Tensor(
            ["conv_lines", "conv_rows", "conv_dim"],
            description="BF16 conv-state ring: the previous conv inputs of each line.",
        ),
        "state": Tensor(
            ["pool_size", "num_heads", "head_v_dim", "head_k_dim"],
            description=(
                "float8_e4m3fn checkpoint state codes [V, K]: value = state_scale[row] * code."
                if fp8
                else f"{_GDP_STATE_DTYPE_NAMES[state_key]} checkpoint states [V, K]."
            ),
        ),
        "k_hist": Tensor(
            k_hist,
            description=(
                "float8_e4m3fn K history codes on the fixed grid 1/448 (no scale)."
                if fp8
                else "FP16 K history."
            ),
        ),
        "u_hist": Tensor(
            u_hist,
            description=(
                "float8_e4m3fn U history codes: value = u_scale[row] * code."
                if fp8
                else "FP16 U history."
            ),
        ),
        "g_hist": Tensor(hist, description="FP32 log-decay history."),
    }
    if fp8:
        pools["state_scale"] = Tensor(
            ["pool_size", "num_heads", "head_v_dim"],
            description="FP32 row scales of state, one per V row of 128 keys.",
        )
        pools["u_scale"] = Tensor(
            hist + ["num_householder"],
            description="FP32 row scales of u_hist, one per U row of 64 values.",
        )
    inputs: dict[str, Tensor | Scalar] = {
        "x": Tensor(
            ["num_tokens", "x_width"],
            description=(
                "BF16 view of the in_proj output at the conv channels (V | K | Q, "
                "householder-major) in its first conv_dim columns; row r * T + t is "
                "token t of request r."
            ),
        ),
        "ab": Tensor(
            ["num_tokens", "gate_dim"],
            description="BF16 view of the same in_proj rows at the gate logits, within the row pitch.",
        ),
        "conv_weight": Tensor(
            ["conv_dim", "conv_width"], description="BF16 conv weights."
        ),
        "conv_state": pools["conv_state"],
        "conv_state_indices": Tensor(
            ["batch_size"], description="int32 conv-state line per request."
        ),
        "gate_params": Tensor(
            ["num_gate_params", "num_heads"], description="FP32 (A_log; dt_bias)."
        ),
        "state": pools["state"],
        "k_hist": pools["k_hist"],
        "u_hist": pools["u_hist"],
        "g_hist": pools["g_hist"],
        "state_indices": Tensor(
            ["batch_size"],
            description="int32 pool slot per request (<= null_block_id: padding).",
        ),
        "ring_start": Tensor(
            ["batch_size"], description="int32 ring position tracker."
        ),
        "hist_len": Tensor(["batch_size"], description="int32 history entries P."),
        "valid_len": Tensor(
            ["batch_size"], description="int32 valid draft tokens n (<= T)."
        ),
        "rand_seed": Tensor(
            ["one"],
            optional=True,
            description=(
                "int64 stochastic-rounding seed; given: the E4M3 state codes are stored with "
                "shared-value stochastic rounding, None: round to nearest."
                if fp8
                else "int64 stochastic-rounding seed; given: FP16 / BF16 state is stored with "
                "shared-value stochastic rounding, None: round to nearest."
            ),
        ),
        "scale": Scalar(
            "float32",
            description=("Q scale, |scale| <= 1 (compiled in)." if fp8 else "Q scale."),
        ),
        "flush_min": Scalar("int32", optional=True),
        "stochastic_rounding": Scalar(
            "string",
            optional=True,
            description='None (follow rand_seed), "shared_value" (needs rand_seed) or "none".',
        ),
        "zero_inactive_out": Scalar("bool", optional=True),
        "fused": Scalar("bool", optional=True),
        "silu": Scalar("string", optional=True, description='"tanh" or "ex2rcp".'),
        "enable_pdl": Scalar("bool", optional=True),
        "hist_layout": Scalar("string", optional=True, description=f"{hist_layout!r}."),
        "null_block_id": Scalar("int32", optional=True),
        "gated_norm_z": Tensor(
            ["num_tokens", "norm_dim"],
            param="gated_norm",
            tuple_idx=0,
            optional=True,
            dtype="bfloat16",
            description="gated_norm = (z, weight, eps): the gate z, BF16.",
        ),
        "gated_norm_weight": Tensor(
            ["norm_dim"],
            param="gated_norm",
            tuple_idx=1,
            optional=True,
            dtype="bfloat16",
            description="gated_norm's weight, BF16.",
        ),
        "gated_norm_eps": Scalar(
            "float32",
            optional=True,
            description="gated_norm's eps (its third element; compiled in).",
        ),
        "gated_norm_placement": Scalar("string", optional=True),
        "launch_dependents": Scalar("bool", optional=True),
        "lower_bound": Scalar(
            "float32",
            optional=True,
            description="Log-decay floor (< 0): log_alpha = max(log_alpha, lower_bound).",
        ),
    }
    if fp8:
        inputs["state_scale"] = pools["state_scale"]
        inputs["u_scale"] = pools["u_scale"]
        inputs["fp8_scale_fit"] = Scalar(
            "string",
            optional=True,
            description=(
                '"lsq" (default) or "norm": the fit of the flushed rows\' state_scale '
                "(compiled in)."
            ),
        )
    if banked:
        # in the API's order: hist_bank right after hist_layout
        ordered: dict[str, Tensor | Scalar] = {}
        for key, spec in inputs.items():
            ordered[key] = spec
            if key == "hist_layout":
                ordered["hist_bank"] = Tensor(
                    ["batch_size"], description="int32 bank word per request (0 / 1)."
                )
        inputs = ordered
    outputs: dict[str, Tensor | Scalar] = {
        "output": Tensor(
            ["batch_size", "seq_len", "num_heads", "head_v_dim"],
            dtype="bfloat16",
            description="Query readouts (or their gated RMSNorm), BF16 [B, T, H, 64].",
        ),
    }
    for name, spec in pools.items():
        outputs[f"{name}_out"] = Tensor(
            spec.dim_names,
            dtype_from=name,
            param=name,
            description=f"{name}, updated in place.",
        )
    state_text = f"{_GDP_STATE_DTYPE_NAMES[state_key]} state" + (
        " (E4M3 K / U history; state and U with FP32 row scales)" if fp8 else ""
    )
    return _ConvReplayTraceTemplate(
        op_type="gdp",
        name_prefix=f"gdp_conv_replay_{hist_layout}_{state_key}",
        description=(
            "Gated DeltaProduct speculative-decode step after in_proj: the causal conv "
            "(width 4, SiLU, fused gating from the raw logits) of each request's T draft "
            "tokens, then the replay recurrence on its checkpoint state and K / U / g "
            "history. The pools (state, history, conv state) are updated in place; "
            f"history layout {hist_layout!r}, {state_text}. "
            "Also required: 1 <= flush_min <= 9 and flush_min + seq_len - 1 <= 16. "
            "Output rows past a request's valid_len (and padding rows) are unspecified "
            "unless zero_inactive_out. A value-returning replacement must update the "
            "pools in place and return output only."
        ),
        axes=axes,
        inputs=inputs,
        outputs=outputs,
        constraints=[
            "num_tokens == batch_size * seq_len",
            "1 <= seq_len <= 8",
            "num_heads % 2 == 0",
            "conv_dim == 704 * num_heads",
            "gate_dim == 4 * num_heads",
            "x_width >= conv_dim",
            "conv_rows >= seq_len + 2",
            "conv_rows <= 12",
            "hist_slots >= 8 + seq_len" if banked else "hist_slots >= 8 + 2 * seq_len",
            "hist_slots <= 16" if banked else "hist_slots <= 24",
            "pool_size >= batch_size",
        ],
        # No reference: the kernels' tests hold the FP64 oracle (tests/gdp/conv_replay/reference.py).
        tags=["stage:mtp", "status:experimental"],
        # The init builds an FP16 state, so only the FP16 definitions carry it.
        init=(
            None
            if state_key != "f16"
            else _gdp_conv_replay_init
            if banked
            else _gdp_conv_replay_canonical_init
        ),
    )


_GDP_CONV_REPLAY_TRACES = {
    (layout, key): _gdp_conv_replay_template(layout, key)
    for layout in ("banked", "canonical")
    for key in _GDP_STATE_DTYPE_KEYS.values()
}


def gdp_conv_replay_trace(**kwargs):
    """The template of the call's history layout (default banked) and state dtype (default FP16, as the init).
    None (no definition) for a call the op rejects before any launch: an empty batch, an unknown layout or state
    dtype."""
    layout = kwargs.get("hist_layout", "banked")
    state, indices = kwargs.get("state"), kwargs.get("state_indices")
    if isinstance(indices, torch.Tensor) and indices.shape[0] == 0:
        return None
    key = (
        _GDP_STATE_DTYPE_KEYS.get(state.dtype)
        if isinstance(state, torch.Tensor)
        else "f16"
    )
    return _GDP_CONV_REPLAY_TRACES.get((layout, key))


gdp_conv_replay_trace.templates = list(  # type: ignore[attr-defined]
    _GDP_CONV_REPLAY_TRACES.values()
)


@torch.no_grad()
def _gdp_gated_rmsnorm_reference(x, z, weight, eps, out=None, enable_pdl=False):
    """Per 64-wide head: y = silu(z) x, out = y / sqrt(mean(y^2) + eps) weight (FP32, rounded to BF16). x, z and out
    may each be [rows, H, 64] or [rows, 64 * H]; the result has out's shape if out is given, else x's (as the API)."""
    rows, heads = x.shape[0], weight.shape[0] // 64
    xf = x.float().reshape(rows, heads, 64)
    zf = z.float().reshape(rows, heads, 64)
    y = torch.nn.functional.silu(zf) * xf
    inv_rms = torch.rsqrt(y.square().mean(dim=-1, keepdim=True) + float(eps))
    res = (y * inv_rms * weight.float().view(-1, 64)).to(torch.bfloat16)
    return res.reshape(out.shape if out is not None else x.shape)


def _gdp_gated_rmsnorm_init(
    *,
    num_tokens: int,
    num_heads: int = 8,
    device: str = "cuda",
    seed: int = 0,
    flat: bool = False,  # fi_init routing key: True selects the 2-D definition
):
    torch.manual_seed(seed)
    shape = (num_tokens, 64 * num_heads) if flat else (num_tokens, num_heads, 64)
    return {
        "x": torch.randn(shape, dtype=torch.bfloat16, device=device),
        "z": torch.randn(shape, dtype=torch.bfloat16, device=device),
        "weight": (1.0 + 0.1 * torch.randn(64 * num_heads, device=device)).to(
            torch.bfloat16
        ),
        "eps": 1e-5,
    }


_gdp_gated_rmsnorm_init._trace_init_const_axes = ("num_heads",)  # type: ignore[attr-defined]


def _gdp_gated_rmsnorm_flat_init(
    *,
    num_tokens: int,
    num_heads: int = 8,
    device: str = "cuda",
    seed: int = 0,
    flat: bool = True,  # fi_init routing key (this init always builds 2-D rows)
):
    """Inputs of the 2-D definition: x and z [num_tokens, 64 * num_heads] (self-contained: the exported snippet runs
    on its own)."""
    del flat
    torch.manual_seed(seed)
    shape = (num_tokens, 64 * num_heads)
    return {
        "x": torch.randn(shape, dtype=torch.bfloat16, device=device),
        "z": torch.randn(shape, dtype=torch.bfloat16, device=device),
        "weight": (1.0 + 0.1 * torch.randn(64 * num_heads, device=device)).to(
            torch.bfloat16
        ),
        "eps": 1e-5,
    }


_gdp_gated_rmsnorm_flat_init._trace_init_const_axes = ("num_heads",)  # type: ignore[attr-defined]


def _gdp_gated_rmsnorm_heads(kwargs):
    weight = kwargs.get("weight")
    return int(weight.shape[0]) // 64 if isinstance(weight, torch.Tensor) else None


def _gdp_gated_rmsnorm_rank(kwargs):
    """The rank of the API's result: out's if given, else x's (None: not a tensor call)."""
    out, x = kwargs.get("out"), kwargs.get("x")
    if isinstance(out, torch.Tensor):
        return out.dim()
    if isinstance(x, torch.Tensor):
        return x.dim()
    return 3 if not kwargs.get("flat") else 2


def _gdp_gated_rmsnorm_canonical(namespace):
    """x, z and out in the result's rank (zero-copy views: the API requires unit stride over each row's 64 * H values,
    so [rows, H, 64] <-> [rows, 64 * H] is always a view)."""
    rank = _gdp_gated_rmsnorm_rank(namespace)
    weight = namespace.get("weight")
    ns = dict(namespace)
    for name in ("x", "z", "out"):
        t = ns.get(name)
        if not isinstance(t, torch.Tensor) or t.dim() == rank:
            continue
        if rank == 2 and t.dim() == 3:
            ns[name] = t.flatten(1)
        elif rank == 3 and t.dim() == 2 and isinstance(weight, torch.Tensor):
            ns[name] = t.unflatten(1, (int(weight.shape[0]) // 64, 64))
    return ns


class _GatedRmsNormTraceTemplate(TraceTemplate):
    """gdp_gated_rmsnorm's schema in the rank of the API's result; x / z / out of another rank are recorded (and handed
    to a replacement) as views in that rank."""

    def canonical_inputs(self, namespace):
        """The Apply namespace in the form the traced definition records."""
        return _gdp_gated_rmsnorm_canonical(namespace)

    def build_fi_trace_fn(self, fi_api: str):
        build = super().build_fi_trace_fn(fi_api)

        def fi_trace(save_dir=None, name=None, **kwargs):
            return build(save_dir=save_dir, name=name, **self.canonical_inputs(kwargs))

        return fi_trace


def _gdp_gated_rmsnorm_template(flat: bool) -> TraceTemplate:
    rows: list[str] = (
        ["num_tokens", "hidden_size"]
        if flat
        else ["num_tokens", "num_heads", "head_dim"]
    )
    return _GatedRmsNormTraceTemplate(
        op_type="gated_rmsnorm",
        name_prefix="gdp_gated_rmsnorm_2d" if flat else "gdp_gated_rmsnorm",
        description=(
            "The GDP layer's gated RMSNorm per 64-wide head (gdp_conv_replay's gated_norm "
            "for rows outside the op): y = silu(z) x, out = y / sqrt(mean(y^2) + eps) weight; "
            + (
                "the result as [num_tokens, hidden_size]."
                if flat
                else "the result as [num_tokens, num_heads, 64]."
            )
            + " The API takes x, z and out each in either form and returns out's form "
            "(x's without out); this definition records x and z as views in the result's form."
        ),
        axes={
            "num_tokens": Var(description="Rows."),
            "num_heads": Const(abbrev="h", extract=_gdp_gated_rmsnorm_heads),
            "head_dim": Const(abbrev="", value=64),
            "hidden_size": Const(abbrev="", description="64 * num_heads."),
        },
        inputs={
            "x": Tensor(rows),
            "z": Tensor(rows, description="The gate."),
            "weight": Tensor(["hidden_size"]),
            "eps": Scalar("float32", description=">= 0, applied in FP32."),
            "enable_pdl": Scalar("bool", optional=True),
        },
        outputs={
            "output": Tensor(rows, dtype="bfloat16"),
        },
        constraints=["hidden_size == num_heads * head_dim"],
        tags=["status:verified", "fused"],
        reference=_gdp_gated_rmsnorm_reference,
        init=_gdp_gated_rmsnorm_flat_init if flat else _gdp_gated_rmsnorm_init,
    )


_gdp_gated_rmsnorm_3d_trace = _gdp_gated_rmsnorm_template(False)
_gdp_gated_rmsnorm_2d_trace = _gdp_gated_rmsnorm_template(True)


def gdp_gated_rmsnorm_trace(**kwargs):
    """The template of the result's form: [num_tokens, hidden_size] if out (else x) is 2-D, or ``flat=True`` in
    fi_init; [num_tokens, num_heads, 64] otherwise."""
    if _gdp_gated_rmsnorm_rank(kwargs) == 2:
        return _gdp_gated_rmsnorm_2d_trace
    return _gdp_gated_rmsnorm_3d_trace


gdp_gated_rmsnorm_trace.templates = [  # type: ignore[attr-defined]
    _gdp_gated_rmsnorm_3d_trace,
    _gdp_gated_rmsnorm_2d_trace,
]
