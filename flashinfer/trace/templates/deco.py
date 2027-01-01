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

"""TraceTemplate for DeCo attention (``flashinfer.deco_attention``)."""

import torch

from ..template import Const, Scalar, Tensor, TraceTemplate, Var


@torch.no_grad()
def _deco_attention_reference(q, k, v, valid_seq_lens=None):
    """Exact fp32 softmax(q k^T / sqrt(head_dim)) v per batch element and head; rows past valid_seq_lens are zero."""
    batch_size, seq_len, _, head_dim = q.shape
    output = torch.zeros(q.shape, dtype=torch.bfloat16, device=q.device)
    for b in range(batch_size):
        n = seq_len if valid_seq_lens is None else int(valid_seq_lens[b].item())
        if n <= 0:
            continue
        qf, kf, vf = (x[b, :n].to(torch.float32).transpose(0, 1) for x in (q, k, v))
        logits = (qf @ kf.transpose(-1, -2)) * head_dim**-0.5
        o = torch.softmax(logits, dim=-1) @ vf
        output[b, :n] = o.transpose(0, 1).to(torch.bfloat16)
    return output


def _deco_attention_check(reference_outputs, actual_outputs, *, max_rel_l2=0.4):
    """Relative L2 error of each output vs the exact fp32 reference.

    The bound covers the measured error of the NVFP4-QK / FP8-or-NVFP4-PV kernel (at most 0.30 on peaky logits) with
    margin; it is not a BF16 attention tolerance.
    """
    import torch

    refs = (
        reference_outputs
        if isinstance(reference_outputs, (list, tuple))
        else [reference_outputs]
    )
    actuals = (
        actual_outputs
        if isinstance(actual_outputs, (list, tuple))
        else [actual_outputs]
    )
    if len(refs) != len(actuals):
        return False
    for ref, actual in zip(refs, actuals, strict=True):
        if ref.shape != actual.shape:
            return False
        actual = actual.to(torch.float32)
        ref = ref.to(torch.float32)
        if not torch.isfinite(actual).all():
            return False
        ref_norm = torch.linalg.vector_norm(ref)
        err = torch.linalg.vector_norm(actual - ref)
        if ref_norm == 0:
            if err != 0:
                return False
        elif (err / ref_norm).item() > max_rel_l2:
            return False
    return True


def _deco_attention_init(
    *,
    batch_size: int,
    seq_len: int,
    num_heads: int = 16,
    workspace_bytes: int = 0,
    device: str = "cuda",
    seed: int = 0,
):
    """Build inputs for ``flashinfer.deco_attention``; the call allocates its own workspace."""
    del workspace_bytes
    torch.manual_seed(seed)
    q, k, v = (
        torch.randn(
            batch_size, seq_len, num_heads, 128, dtype=torch.bfloat16, device=device
        )
        for _ in range(3)
    )
    return {"q": q, "k": k, "v": v}


# The renderer binds these to the definition's values; otherwise replay keeps the num_heads default.
_deco_attention_init._trace_init_const_axes = ("num_heads",)  # type: ignore[attr-defined]


deco_attention_trace = TraceTemplate(
    op_type="deco_attention",
    name_prefix="deco_attention",
    description=(
        "DeCo attention: dense non-causal softmax(q k^T / sqrt(128)) v per head over BF16 [B, S, H, 128] q/k/v. "
        "Batch element b attends its first valid_seq_lens[b] tokens and its output rows past them are zero. "
        "The kernel quantizes QK to NVFP4 with low-rank error compensation and PV to FP8 or NVFP4, so it "
        "approximates the exact fp32 reference; the check bounds the relative L2 error."
    ),
    axes={
        "batch_size": Var(),
        "seq_len": Var(description="Tokens per batch element (query and key length)."),
        "num_heads": Const(abbrev="h"),
        "head_dim": Const(abbrev="d"),
        "workspace_bytes": Var(description="Caller workspace size in bytes."),
    },
    inputs={
        "q": Tensor(["batch_size", "seq_len", "num_heads", "head_dim"]),
        "k": Tensor(["batch_size", "seq_len", "num_heads", "head_dim"]),
        "v": Tensor(["batch_size", "seq_len", "num_heads", "head_dim"]),
        "out": Tensor(
            ["batch_size", "seq_len", "num_heads", "head_dim"],
            optional=True,
            description="Optional caller-owned output.",
        ),
        "workspace": Tensor(
            ["workspace_bytes"],
            optional=True,
            description="Optional uint8 workspace of at least deco_attention_workspace_size bytes.",
        ),
        "pv_format": Scalar(
            "str",
            optional=True,
            description="PV quantization: 'fp8' or 'nvfp4' where the GPU offers it; None is the GPU default.",
        ),
        "valid_seq_lens": Tensor(
            ["batch_size"],
            optional=True,
            description="int32 tokens attended per batch element; output rows past them are zero.",
        ),
        "backend": Scalar("str", optional=True, description="Always 'auto'."),
    },
    outputs={
        "out": Tensor(
            ["batch_size", "seq_len", "num_heads", "head_dim"],
            dtype_from="q",
            description="Attention output.",
        ),
    },
    constraints=["head_dim == 128"],
    tags=["stage:prefill", "status:verified", "quantization:nvfp4"],
    reference=_deco_attention_reference,
    check=_deco_attention_check,
    init=_deco_attention_init,
)
