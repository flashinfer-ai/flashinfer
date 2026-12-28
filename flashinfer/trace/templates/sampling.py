# Copyright (c) 2025 by FlashInfer team.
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

"""TraceTemplates for sampling operations."""

import torch

from ..template import Const, Scalar, Tensor, TraceTemplate, Var
from ._init_helpers import make_logits, make_probs

# ── Top-k sampling ────────────────────────────────────────────────────────────


@torch.no_grad()
def _top_k_sampling_reference(probs, top_k):
    """Top-k sampling: keep only the k highest probability tokens, renormalize, then sample."""
    batch_size, vocab_size = probs.shape
    device = probs.device
    probs = probs.to(torch.float32)
    samples = torch.empty(batch_size, dtype=torch.int64, device=device)
    for i in range(batch_size):
        row = probs[i]
        k = int(top_k[i].item())
        if 0 < k < vocab_size:
            idx_sorted = torch.argsort(row, descending=True)
            keep_idx = idx_sorted[:k]
            filtered = torch.zeros_like(row)
            filtered[keep_idx] = row[keep_idx]
            row = filtered / filtered.sum()
        samples[i] = torch.multinomial(row, 1, replacement=True).squeeze(0)
    return samples


def _top_k_sampling_init(
    *,
    batch_size: int,
    vocab_size: int = 128256,
    device: str = "cuda",
    seed: int = 0,
):
    """Build inputs for ``flashinfer.top_k_sampling_from_probs``.

    Sourced from ``tests/utils/test_sampling.py``: probs is ``softmax(randn)``
    so it sums to 1 along the vocab axis; ``top_k`` is a per-row int32
    tensor (here filled with 50, matching the example call).
    """
    torch.manual_seed(seed)
    return {
        "probs": make_probs(batch_size, vocab_size, device=device),
        "top_k": torch.full((batch_size,), 50, dtype=torch.int32, device=device),
    }


top_k_sampling_trace = TraceTemplate(
    op_type="sampling",
    name_prefix="top_k_sampling",
    description=(
        "Top-k sampling from probabilities. Keeps only the k highest probability tokens, "
        "renormalizes, then samples from the filtered distribution."
    ),
    axes={
        "batch_size": Var(description="Number of sequences to sample from"),
        "vocab_size": Const(description="Vocabulary size.", abbrev="v"),
    },
    inputs={
        "probs": Tensor(
            ["batch_size", "vocab_size"],
            description="Probability distributions (after softmax)",
        ),
        "top_k": Tensor(
            ["batch_size"],
            description="Number of top tokens to consider for sampling per sequence",
        ),
    },
    outputs={
        "samples": Tensor(
            ["batch_size"],
            dtype="int64",
            description="Sampled token indices",
        ),
    },
    tags=["status:verified"],
    reference=_top_k_sampling_reference,
    init=_top_k_sampling_init,
)

# ── Top-p sampling ────────────────────────────────────────────────────────────


@torch.no_grad()
def _top_p_sampling_reference(probs, top_p):
    """Top-p (nucleus) sampling: filter by cumulative probability threshold, then sample."""
    batch_size, vocab_size = probs.shape
    device = probs.device
    probs = probs.to(torch.float32)
    out = torch.empty(batch_size, dtype=torch.int64, device=device)
    for i in range(batch_size):
        row = probs[i]
        p = float(top_p[i].item())
        if p <= 0.0:
            out[i] = torch.argmax(row).to(torch.int64)
            continue
        if p < 1.0:
            vals, idx = torch.sort(row, descending=True)
            cdf = torch.cumsum(vals, dim=0)
            to_remove = cdf > p
            to_remove[1:] = to_remove[:-1].clone()
            to_remove[0] = False
            keep_idx = idx[~to_remove]
            filtered = torch.zeros_like(row)
            filtered[keep_idx] = row[keep_idx]
            row = filtered / filtered.sum()
        out[i] = torch.multinomial(row, 1, replacement=True).squeeze(0)
    return out


def _top_p_sampling_init(
    *,
    batch_size: int,
    vocab_size: int = 128256,
    device: str = "cuda",
    seed: int = 0,
):
    """Build inputs for ``flashinfer.top_p_sampling_from_probs``."""
    torch.manual_seed(seed)
    return {
        "probs": make_probs(batch_size, vocab_size, device=device),
        "top_p": torch.full((batch_size,), 0.9, dtype=torch.float32, device=device),
    }


top_p_sampling_trace = TraceTemplate(
    op_type="sampling",
    name_prefix="top_p_sampling",
    description=(
        "Top-p (nucleus) sampling from probabilities. Filters probabilities using "
        "cumulative probability threshold, then samples from the filtered distribution."
    ),
    axes={
        "batch_size": Var(description="Number of sequences to sample from"),
        "vocab_size": Const(description="Vocabulary size.", abbrev="v"),
    },
    inputs={
        "probs": Tensor(
            ["batch_size", "vocab_size"],
            description="Probability distributions (after softmax)",
        ),
        "top_p": Tensor(
            ["batch_size"],
            description="Cumulative probability threshold for nucleus sampling per sequence",
        ),
    },
    outputs={
        "samples": Tensor(
            ["batch_size"],
            dtype="int64",
            description="Sampled token indices",
        ),
    },
    tags=["status:verified"],
    reference=_top_p_sampling_reference,
    init=_top_p_sampling_init,
)

# ── Top-k + Top-p sampling ────────────────────────────────────────────────────


@torch.no_grad()
def _top_k_top_p_sampling_reference(probs, top_k, top_p):
    """Top-k then top-p (nucleus) sampling: apply both filters, then sample."""
    batch_size, vocab_size = probs.shape
    device = probs.device
    probs = probs.to(torch.float32)
    samples = torch.empty(batch_size, dtype=torch.int64, device=device)
    for i in range(batch_size):
        row = probs[i]
        k = int(top_k[i].item())
        p = float(top_p[i].item())
        if 0 < k < vocab_size:
            idx_sorted = torch.argsort(row, descending=True)
            keep_idx_k = idx_sorted[:k]
            filtered_k = torch.zeros_like(row)
            filtered_k[keep_idx_k] = row[keep_idx_k]
            row = filtered_k / filtered_k.sum()
        if p <= 0.0:
            samples[i] = torch.argmax(row).to(torch.int64)
            continue
        if p < 1.0:
            vals, idx = torch.sort(row, descending=True)
            cdf = torch.cumsum(vals, dim=0)
            to_remove = cdf > p
            if vocab_size > 1:
                to_remove[1:] = to_remove[:-1].clone()
                to_remove[0] = False
            keep_idx_p = idx[~to_remove]
            filtered_p = torch.zeros_like(row)
            filtered_p[keep_idx_p] = row[keep_idx_p]
            row = filtered_p / filtered_p.sum()
        samples[i] = torch.multinomial(row, 1, replacement=True).squeeze(0)
    return samples


def _top_k_top_p_sampling_init(
    *,
    batch_size: int,
    vocab_size: int = 128256,
    device: str = "cuda",
    seed: int = 0,
):
    """Build inputs for ``flashinfer.top_k_top_p_sampling_from_probs``."""
    torch.manual_seed(seed)
    return {
        "probs": make_probs(batch_size, vocab_size, device=device),
        "top_k": torch.full((batch_size,), 50, dtype=torch.int32, device=device),
        "top_p": torch.full((batch_size,), 0.9, dtype=torch.float32, device=device),
    }


top_k_top_p_sampling_trace = TraceTemplate(
    op_type="sampling",
    name_prefix="top_k_top_p_sampling",
    description=(
        "Top-k top-p (nucleus) sampling from probabilities. Filters probabilities using "
        "top-k and top-p constraints, then samples from the filtered distribution."
    ),
    axes={
        "batch_size": Var(description="Number of sequences to sample from"),
        "vocab_size": Const(description="Vocabulary size.", abbrev="v"),
    },
    inputs={
        "probs": Tensor(
            ["batch_size", "vocab_size"],
            description="Probability distributions (after softmax)",
        ),
        "top_k": Tensor(
            ["batch_size"],
            description="Number of top tokens to consider for sampling per sequence",
        ),
        "top_p": Tensor(
            ["batch_size"],
            description="Cumulative probability threshold for nucleus sampling per sequence",
        ),
    },
    outputs={
        "samples": Tensor(
            ["batch_size"],
            dtype="int64",
            description="Sampled token indices",
        ),
    },
    tags=["status:verified"],
    reference=_top_k_top_p_sampling_reference,
    init=_top_k_top_p_sampling_init,
)


# ── Free-function sampling utilities ─────────────────────────────────────────


def _scaled_fp32_logits(logits, temperature):
    """The fp32 logits scaled by the temperature as the batch-invariant class scales them (``x / T``)."""
    x = logits.to(torch.float32)
    if temperature is not None:
        if isinstance(temperature, torch.Tensor):
            t = temperature.to(torch.float32).reshape(-1, 1)
        else:
            t = float(temperature)
        x = x / t
    return x


@torch.no_grad()
def _softmax_reference(logits, temperature=None, **_unused):
    """Online safe softmax with optional temperature scaling."""
    x = logits.to(torch.float32)
    if temperature is not None:
        if isinstance(temperature, torch.Tensor):
            t = temperature.to(torch.float32).reshape(-1, 1)
        else:
            t = float(temperature)
        x = x / t
    return torch.softmax(x, dim=-1).to(logits.dtype)


def _softmax_init(
    *,
    batch_size: int,
    vocab_size: int = 32000,
    device: str = "cuda",
    seed: int = 0,
):
    """Build inputs for ``flashinfer.softmax``."""
    torch.manual_seed(seed)
    return {
        "logits": make_logits(batch_size, vocab_size, device=device),
        "temperature": 1.0,
    }


softmax_trace = TraceTemplate(
    op_type="sampling",
    name_prefix="softmax",
    description="Fused online safe softmax with optional temperature scaling.",
    axes={
        "batch_size": Var(),
        "vocab_size": Const(abbrev="v"),
    },
    inputs={
        "logits": Tensor(["batch_size", "vocab_size"]),
        "temperature": Scalar(
            "float32",
            optional=True,
            description="Per-tensor or per-row temperature.",
        ),
        "out_dtype": Scalar(
            "dtype",
            optional=True,
            description=(
                "batch_invariant=True only: None keeps the input dtype; torch.float32 returns the fp32 "
                "probabilities (the softmax_f32 template)."
            ),
        ),
    },
    outputs={
        "output": Tensor(["batch_size", "vocab_size"], dtype_from="logits"),
    },
    tags=["status:verified"],
    reference=_softmax_reference,
    init=_softmax_init,
)


@torch.no_grad()
def _softmax_f32_reference(logits, temperature=None, **_unused):
    """Softmax of the temperature-scaled row in fp32 (``softmax(batch_invariant=True, out_dtype=torch.float32)``)."""
    return torch.softmax(_scaled_fp32_logits(logits, temperature), dim=-1)


def _softmax_f32_init(
    *,
    batch_size: int,
    vocab_size: int = 32000,
    device: str = "cuda",
    seed: int = 0,
):
    """Build inputs for ``flashinfer.softmax(..., batch_invariant=True, out_dtype=torch.float32)``."""
    torch.manual_seed(seed)
    return {
        "logits": make_logits(
            batch_size, vocab_size, device=device, dtype=torch.bfloat16
        ),
        "temperature": 1.0,
        "batch_invariant": True,
        "out_dtype": torch.float32,
    }


softmax_f32_trace = TraceTemplate(
    op_type="sampling",
    name_prefix="softmax_f32",
    description=(
        "Batch-invariant softmax with optional temperature scaling returning fp32 probabilities "
        "(softmax(batch_invariant=True, out_dtype=torch.float32): the fp32 input's class for a 16-bit input)."
    ),
    axes={
        "batch_size": Var(),
        "vocab_size": Const(abbrev="v"),
    },
    inputs={
        "logits": Tensor(["batch_size", "vocab_size"]),
        "temperature": Scalar(
            "float32",
            optional=True,
            description="Per-tensor or per-row temperature.",
        ),
        "out_dtype": Scalar("dtype", description="torch.float32."),
    },
    outputs={
        "output": Tensor(["batch_size", "vocab_size"], dtype="float32"),
    },
    tags=["status:verified"],
    reference=_softmax_f32_reference,
    init=_softmax_f32_init,
)


def softmax_trace_dispatch(**kwargs):
    """``softmax`` returns the input dtype unless ``out_dtype=torch.float32`` (batch-invariant class only)."""
    if kwargs.get("out_dtype") is torch.float32:
        return softmax_f32_trace
    return softmax_trace


softmax_trace_dispatch.templates = (  # type: ignore[attr-defined]
    softmax_trace,
    softmax_f32_trace,
)


@torch.no_grad()
def _log_softmax_reference(logits, temperature=None, **_unused):
    """fp32 log-softmax of the temperature-scaled row (``flashinfer.log_softmax``: the batch-invariant class)."""
    return torch.log_softmax(_scaled_fp32_logits(logits, temperature), dim=-1)


def _log_softmax_init(
    *,
    batch_size: int,
    vocab_size: int = 32000,
    device: str = "cuda",
    seed: int = 0,
):
    """Build inputs for ``flashinfer.log_softmax``."""
    torch.manual_seed(seed)
    return {
        "logits": make_logits(batch_size, vocab_size, device=device),
        "temperature": 1.0,
    }


log_softmax_trace = TraceTemplate(
    op_type="sampling",
    name_prefix="log_softmax",
    description=(
        "Batch-invariant fp32 log-softmax row with optional temperature scaling "
        "(the class lse.row: one dataflow for every batch, position and SM count)."
    ),
    axes={
        "batch_size": Var(),
        "vocab_size": Const(abbrev="v"),
    },
    inputs={
        "logits": Tensor(["batch_size", "vocab_size"]),
        "temperature": Scalar(
            "float32",
            optional=True,
            description="Per-tensor or per-row temperature.",
        ),
    },
    outputs={
        "output": Tensor(["batch_size", "vocab_size"], dtype="float32"),
    },
    tags=["status:verified"],
    reference=_log_softmax_reference,
    init=_log_softmax_init,
)


@torch.no_grad()
def _log_probs_reference(logits, token_ids, temperature=None, **_unused):
    """fp32 log-probability of ``token_ids`` under the temperature-scaled softmax: one id per row
    (``token_ids.shape == logits.shape[:-1]``) or ``K`` ids per row (``logits.shape[:-1] + (K,)``)."""
    logp = torch.log_softmax(_scaled_fp32_logits(logits, temperature), dim=-1)
    ids = token_ids.to(torch.long)
    if ids.dim() == logits.dim() - 1:
        return logp.gather(-1, ids.unsqueeze(-1)).squeeze(-1)
    return logp.gather(-1, ids)


def _log_probs_init(
    *,
    batch_size: int,
    vocab_size: int = 32000,
    device: str = "cuda",
    seed: int = 0,
):
    """Build inputs for ``flashinfer.log_probs`` with one token id per row."""
    torch.manual_seed(seed)
    return {
        "logits": make_logits(batch_size, vocab_size, device=device),
        "token_ids": torch.randint(
            0, vocab_size, (batch_size,), dtype=torch.int64, device=device
        ),
        "temperature": 1.0,
    }


def _log_probs_k_ids_init(
    *,
    batch_size: int,
    num_ids: int = 4,
    vocab_size: int = 32000,
    device: str = "cuda",
    seed: int = 0,
):
    """Build inputs for ``flashinfer.log_probs`` with ``num_ids`` token ids per row."""
    torch.manual_seed(seed)
    return {
        "logits": make_logits(batch_size, vocab_size, device=device),
        "token_ids": torch.randint(
            0, vocab_size, (batch_size, num_ids), dtype=torch.int64, device=device
        ),
        "temperature": 1.0,
    }


_log_probs_template = TraceTemplate(
    op_type="sampling",
    name_prefix="log_probs",
    description=(
        "Batch-invariant fp32 log-probability of one token id per row under the "
        "temperature-scaled softmax (the class lse.row; the row log-softmax gathered)."
    ),
    axes={
        "batch_size": Var(),
        "vocab_size": Const(abbrev="v"),
    },
    inputs={
        "logits": Tensor(["batch_size", "vocab_size"]),
        "token_ids": Tensor(
            ["batch_size"],
            dtype="int64",
            description="One token id per row (int32 or int64); an id outside the vocabulary gives NaN.",
        ),
        "temperature": Scalar(
            "float32",
            optional=True,
            description="Per-tensor or per-row temperature.",
        ),
    },
    outputs={
        "logp": Tensor(["batch_size"], dtype="float32"),
    },
    tags=["status:verified"],
    reference=_log_probs_reference,
    init=_log_probs_init,
)


_log_probs_k_ids_template = TraceTemplate(
    op_type="sampling",
    name_prefix="log_probs_k_ids",
    description=(
        "Batch-invariant fp32 log-probabilities of K token ids per row under the "
        "temperature-scaled softmax (the class lse.row; the sampled token with its top-k or requested alternatives)."
    ),
    axes={
        "batch_size": Var(),
        "vocab_size": Const(abbrev="v"),
        "num_ids": Var(description="Token ids per row."),
    },
    inputs={
        "logits": Tensor(["batch_size", "vocab_size"]),
        "token_ids": Tensor(
            ["batch_size", "num_ids"],
            dtype="int64",
            description="K token ids per row (int32 or int64); an id outside the vocabulary gives NaN.",
        ),
        "temperature": Scalar(
            "float32",
            optional=True,
            description="Per-tensor or per-row temperature.",
        ),
    },
    outputs={
        "logp": Tensor(["batch_size", "num_ids"], dtype="float32"),
    },
    tags=["status:verified"],
    reference=_log_probs_reference,
    init=_log_probs_k_ids_init,
)


def log_probs_trace(**kwargs):
    """Select the ``log_probs`` template by the rank of ``token_ids``: one id per row or ``K`` ids per row."""
    logits = kwargs.get("logits")
    token_ids = kwargs.get("token_ids")
    if (
        isinstance(logits, torch.Tensor)
        and isinstance(token_ids, torch.Tensor)
        and token_ids.dim() == logits.dim()
    ):
        return _log_probs_k_ids_template
    return _log_probs_template


log_probs_trace.templates = (  # type: ignore[attr-defined]
    _log_probs_template,
    _log_probs_k_ids_template,
)


@torch.no_grad()
def _sampling_from_probs_reference(probs, indices=None, **_unused):
    """Categorical sampling from probabilities (deterministic: argmax)."""
    p = probs.to(torch.float32)
    if indices is not None:
        p = p[indices.to(torch.long)]
    return p.argmax(dim=-1).to(torch.int32)


_sampling_common_axes: dict[str, Var | Const] = {
    "batch_size": Var(),
    "vocab_size": Const(abbrev="v"),
    "num_indices": Var(description="Length of optional indices tensor."),
}


def _sampling_from_probs_init(
    *,
    batch_size: int,
    vocab_size: int = 32000,
    num_indices: int = 0,
    device: str = "cuda",
    seed: int = 0,
):
    """Build inputs for ``flashinfer.sampling_from_probs``."""
    del num_indices  # optional; omitted by default
    torch.manual_seed(seed)
    return {"probs": make_probs(batch_size, vocab_size, device=device)}


sampling_from_probs_trace = TraceTemplate(
    op_type="sampling",
    name_prefix="sampling_from_probs",
    description=(
        "Fused categorical sampling from [batch_size, vocab_size] probs. "
        "Reference uses argmax (matches deterministic=True)."
    ),
    axes=dict(_sampling_common_axes),
    inputs={
        "probs": Tensor(["batch_size", "vocab_size"]),
        "indices": Tensor(
            ["num_indices"],
            dtype="int32",
            optional=True,
        ),
    },
    outputs={"samples": Tensor(["batch_size"], dtype="int32")},
    tags=["status:verified"],
    reference=_sampling_from_probs_reference,
    init=_sampling_from_probs_init,
)


@torch.no_grad()
def _sampling_from_logits_reference(logits, indices=None, **_unused):
    rows = logits.to(torch.float32)
    if indices is not None:
        rows = rows[indices.long()]
    probs = torch.softmax(rows, dim=-1)
    return probs.argmax(dim=-1).to(torch.int32)


@torch.no_grad()
def _sampling_from_logits_with_logprob_reference(logits, indices=None, **_unused):
    rows = logits.to(torch.float32)
    if indices is not None:
        rows = rows[indices.long()]
    dtype = indices.dtype if indices is not None else torch.int32
    samples = rows.softmax(-1).argmax(dim=-1).to(dtype)
    logprobs = rows.log_softmax(-1).gather(1, samples.long()[:, None]).squeeze(1)
    return samples, logprobs


def _sampling_from_logits_init(
    *,
    batch_size: int,
    vocab_size: int = 32000,
    num_indices: int = 0,
    device: str = "cuda",
    seed: int = 0,
    return_logprob: bool = False,
):
    """Build inputs for ``flashinfer.sampling_from_logits``."""
    del num_indices, return_logprob
    torch.manual_seed(seed)
    return {"logits": make_logits(batch_size, vocab_size, device=device)}


def _sampling_from_logits_with_logprob_init(
    *,
    batch_size: int,
    vocab_size: int = 32000,
    num_indices: int = 0,
    index_bits: int = 0,
    device: str = "cuda",
    seed: int = 0,
    return_logprob: bool = True,
):
    """Replay the scored API even when the caller supplies only the axes."""
    torch.manual_seed(seed)
    inputs = {
        "logits": make_logits(batch_size, vocab_size, device=device),
        "return_logprob": return_logprob,
    }
    if index_bits or num_indices:
        dtype = torch.int64 if index_bits == 64 else torch.int32
        inputs["indices"] = torch.randint(
            batch_size, (num_indices,), device=device, dtype=dtype
        )
    return inputs


_sampling_from_logits_with_logprob_init._trace_init_const_axes = (  # type: ignore[attr-defined]
    "vocab_size",
    "index_bits",
)


sampling_from_logits_trace = TraceTemplate(
    op_type="sampling",
    name_prefix="sampling_from_logits",
    description=(
        "Fused sampling from logits (equivalent to softmax + sampling). "
        "Reference uses softmax + argmax."
    ),
    axes=dict(_sampling_common_axes),
    inputs={
        "logits": Tensor(["batch_size", "vocab_size"]),
        "indices": Tensor(
            ["num_indices"],
            dtype="int32",
            optional=True,
        ),
    },
    outputs={"samples": Tensor(["batch_size"], dtype="int32")},
    tags=["status:verified"],
    reference=_sampling_from_logits_reference,
    init=_sampling_from_logits_init,
)


sampling_from_logits_with_logprob_trace = TraceTemplate(
    op_type="sampling",
    name_prefix="sampling_from_logits_with_logprob",
    description="Sample from logits and return the selected tokens and their log-probabilities.",
    axes={"batch_size": Var(), "vocab_size": Const(abbrev="v")},
    inputs={"logits": Tensor(["batch_size", "vocab_size"])},
    outputs={
        "samples": Tensor(["batch_size"], dtype="int32"),
        "logprobs": Tensor(["batch_size"], dtype="float32"),
    },
    tags=["status:verified"],
    reference=_sampling_from_logits_with_logprob_reference,
    init=_sampling_from_logits_with_logprob_init,
)


_indexed_sampling_with_logprob_trace = TraceTemplate(
    op_type="sampling",
    name_prefix="sampling_from_logits_with_logprob_indexed",
    description="Return one sample and log-probability per index, including repeated rows.",
    axes={
        **_sampling_common_axes,
        "index_bits": Const(
            abbrev="i", extract=lambda kw: kw["indices"].element_size() * 8
        ),
    },
    inputs={
        "logits": Tensor(["batch_size", "vocab_size"]),
        "indices": Tensor(["num_indices"]),
    },
    outputs={
        "samples": Tensor(["num_indices"], dtype_from="indices"),
        "logprobs": Tensor(["num_indices"], dtype="float32"),
    },
    tags=["status:verified"],
    reference=_sampling_from_logits_with_logprob_reference,
    init=_sampling_from_logits_with_logprob_init,
)


def sampling_from_logits_trace_dispatch(**kwargs):
    if not kwargs.get("return_logprob"):
        return sampling_from_logits_trace
    if (
        kwargs.get("indices") is not None
        or kwargs.get("num_indices")
        or kwargs.get("index_bits")
    ):
        return _indexed_sampling_with_logprob_trace
    return sampling_from_logits_with_logprob_trace


sampling_from_logits_trace_dispatch.templates = (  # type: ignore[attr-defined]
    sampling_from_logits_trace,
    sampling_from_logits_with_logprob_trace,
    _indexed_sampling_with_logprob_trace,
)


@torch.no_grad()
def _min_p_sampling_reference(probs, min_p, indices=None, **_unused):
    """Min-p sampling: keep probs >= min_p * max_prob, renormalise, then argmax."""
    p = probs.to(torch.float32)
    if indices is not None:
        p = p[indices.to(torch.long)]
    if isinstance(min_p, torch.Tensor):
        mp = min_p.to(torch.float32).reshape(-1, 1)
    else:
        mp = float(min_p)
    threshold = p.max(dim=-1, keepdim=True).values * mp
    mask = p >= threshold
    p_masked = torch.where(mask, p, torch.zeros_like(p))
    p_masked = p_masked / (p_masked.sum(dim=-1, keepdim=True) + 1e-20)
    return p_masked.argmax(dim=-1).to(torch.int32)


def _min_p_sampling_init(
    *,
    batch_size: int,
    vocab_size: int = 32000,
    num_indices: int = 0,
    device: str = "cuda",
    seed: int = 0,
):
    """Build inputs for ``flashinfer.min_p_sampling_from_probs``."""
    del num_indices
    torch.manual_seed(seed)
    return {
        "probs": make_probs(batch_size, vocab_size, device=device),
        "min_p": 0.1,
    }


min_p_sampling_trace = TraceTemplate(
    op_type="sampling",
    name_prefix="min_p_sampling",
    description=(
        "Fused min-p sampling: keep probs >= min_p * max_prob, renormalise, "
        "categorical sample."
    ),
    axes=dict(_sampling_common_axes),
    inputs={
        "probs": Tensor(["batch_size", "vocab_size"]),
        "min_p": Scalar(
            "float32",
            description="Min-p threshold (scalar or per-row tensor).",
        ),
        "indices": Tensor(
            ["num_indices"],
            dtype="int32",
            optional=True,
        ),
    },
    outputs={"samples": Tensor(["batch_size"], dtype="int32")},
    tags=["status:verified"],
    reference=_min_p_sampling_reference,
    init=_min_p_sampling_init,
)


@torch.no_grad()
def _top_p_renorm_probs_reference(probs, top_p, **_unused):
    """Renormalise probs by top-p thresholding."""
    p = probs.to(torch.float32)
    if isinstance(top_p, torch.Tensor):
        tp = top_p.to(torch.float32).reshape(-1, 1)
    else:
        tp = float(top_p)
    sorted_p, sorted_idx = torch.sort(p, dim=-1, descending=True)
    cumsum = sorted_p.cumsum(dim=-1)
    keep_sorted = (cumsum - sorted_p) < tp
    keep = torch.zeros_like(p, dtype=torch.bool).scatter_(-1, sorted_idx, keep_sorted)
    p_masked = torch.where(keep, p, torch.zeros_like(p))
    return (p_masked / (p_masked.sum(dim=-1, keepdim=True) + 1e-20)).to(probs.dtype)


def _top_p_renorm_probs_init(
    *,
    batch_size: int,
    vocab_size: int = 32000,
    device: str = "cuda",
    seed: int = 0,
):
    """Build inputs for ``flashinfer.top_p_renorm_probs``."""
    torch.manual_seed(seed)
    return {
        "probs": make_probs(batch_size, vocab_size, device=device),
        "top_p": 0.9,
    }


top_p_renorm_probs_trace = TraceTemplate(
    op_type="sampling",
    name_prefix="top_p_renorm_probs",
    description="Renormalise probabilities by top-p thresholding.",
    axes={"batch_size": Var(), "vocab_size": Const(abbrev="v")},
    inputs={
        "probs": Tensor(["batch_size", "vocab_size"]),
        "top_p": Scalar("float32"),
    },
    outputs={
        "renormalized": Tensor(["batch_size", "vocab_size"], dtype_from="probs"),
    },
    tags=["status:verified"],
    reference=_top_p_renorm_probs_reference,
    init=_top_p_renorm_probs_init,
)


@torch.no_grad()
def _top_k_renorm_probs_reference(probs, top_k, **_unused):
    """Renormalise probs by top-k thresholding."""
    p = probs.to(torch.float32)
    if isinstance(top_k, torch.Tensor):
        k = int(top_k.max().item())
    else:
        k = int(top_k)
    _, topk_idx = torch.topk(p, k=k, dim=-1)
    mask = torch.zeros_like(p, dtype=torch.bool)
    mask.scatter_(-1, topk_idx, True)
    p_masked = torch.where(mask, p, torch.zeros_like(p))
    return (p_masked / (p_masked.sum(dim=-1, keepdim=True) + 1e-20)).to(probs.dtype)


def _top_k_renorm_probs_init(
    *,
    batch_size: int,
    vocab_size: int = 32000,
    device: str = "cuda",
    seed: int = 0,
):
    """Build inputs for ``flashinfer.top_k_renorm_probs``."""
    torch.manual_seed(seed)
    return {
        "probs": make_probs(batch_size, vocab_size, device=device),
        "top_k": 50,
    }


top_k_renorm_probs_trace = TraceTemplate(
    op_type="sampling",
    name_prefix="top_k_renorm_probs",
    description="Renormalise probabilities by top-k thresholding.",
    axes={"batch_size": Var(), "vocab_size": Const(abbrev="v")},
    inputs={
        "probs": Tensor(["batch_size", "vocab_size"]),
        "top_k": Scalar("int32"),
    },
    outputs={
        "renormalized": Tensor(["batch_size", "vocab_size"], dtype_from="probs"),
    },
    tags=["status:verified"],
    reference=_top_k_renorm_probs_reference,
    init=_top_k_renorm_probs_init,
)


@torch.no_grad()
def _top_k_mask_logits_reference(logits, top_k, **_unused):
    """Mask logits outside the top-k to -inf."""
    x = logits.to(torch.float32)
    if isinstance(top_k, torch.Tensor):
        k = int(top_k.max().item())
    else:
        k = int(top_k)
    _, topk_idx = torch.topk(x, k=k, dim=-1)
    mask = torch.full_like(x, float("-inf"))
    mask.scatter_(-1, topk_idx, 0.0)
    return (x + mask).to(logits.dtype)


def _top_k_mask_logits_init(
    *,
    batch_size: int,
    vocab_size: int = 32000,
    device: str = "cuda",
    seed: int = 0,
):
    """Build inputs for ``flashinfer.top_k_mask_logits``."""
    torch.manual_seed(seed)
    return {
        "logits": make_logits(batch_size, vocab_size, device=device),
        "top_k": 50,
    }


top_k_mask_logits_trace = TraceTemplate(
    op_type="sampling",
    name_prefix="top_k_mask_logits",
    description="Mask out-of-top-k logits to -inf.",
    axes={"batch_size": Var(), "vocab_size": Const(abbrev="v")},
    inputs={
        "logits": Tensor(["batch_size", "vocab_size"]),
        "top_k": Scalar("int32"),
    },
    outputs={
        "masked_logits": Tensor(["batch_size", "vocab_size"], dtype_from="logits"),
    },
    tags=["status:verified"],
    reference=_top_k_mask_logits_reference,
    init=_top_k_mask_logits_init,
)


@torch.no_grad()
def _top_k_top_p_sampling_from_logits_reference(
    logits, top_k, top_p, indices=None, filter_apply_order="top_k_first", **_unused
):
    """top-k + top-p sampling from logits (deterministic: argmax)."""
    x = logits.to(torch.float32)
    if filter_apply_order == "top_k_first":
        x = _top_k_mask_logits_reference(x, top_k)
        probs = torch.softmax(x, dim=-1)
        probs = _top_p_renorm_probs_reference(probs, top_p)
    else:  # "joint"
        probs = torch.softmax(x, dim=-1)
        probs = _top_k_renorm_probs_reference(probs, top_k)
        probs = _top_p_renorm_probs_reference(probs, top_p)
    if indices is not None:
        probs = probs[indices.to(torch.long)]
    return probs.argmax(dim=-1).to(torch.int32)


def _top_k_top_p_sampling_from_logits_init(
    *,
    batch_size: int,
    vocab_size: int = 32000,
    num_indices: int = 0,
    device: str = "cuda",
    seed: int = 0,
):
    """Build inputs for ``flashinfer.top_k_top_p_sampling_from_logits``."""
    del num_indices
    torch.manual_seed(seed)
    return {
        "logits": make_logits(batch_size, vocab_size, device=device),
        "top_k": 50,
        "top_p": 0.9,
    }


top_k_top_p_sampling_from_logits_trace = TraceTemplate(
    op_type="sampling",
    name_prefix="top_k_top_p_sampling_from_logits",
    description=(
        "Fused top-k + top-p sampling starting from logits. "
        "Reference: softmax + top_k_mask + top_p_renorm + argmax."
    ),
    axes=dict(_sampling_common_axes),
    inputs={
        "logits": Tensor(["batch_size", "vocab_size"]),
        "top_k": Scalar("int32"),
        "top_p": Scalar("float32"),
        "indices": Tensor(
            ["num_indices"],
            dtype="int32",
            optional=True,
        ),
    },
    outputs={"samples": Tensor(["batch_size"], dtype="int32")},
    tags=["status:verified"],
    reference=_top_k_top_p_sampling_from_logits_reference,
    init=_top_k_top_p_sampling_from_logits_init,
)


@torch.no_grad()
def _chain_speculative_sampling_reference(
    draft_probs,
    draft_token_ids,
    target_probs,
    **_unused,
):
    """Deterministic chain speculative sampling: accept draft[i] iff
    target_prob[draft[i]] >= draft_prob[draft[i]]; emit argmax of the
    first rejecting target distribution (or last step)."""
    B, S = draft_token_ids.shape
    dp = draft_probs.to(torch.float32)
    tp = target_probs.to(torch.float32)
    out = torch.full(
        (B, S + 1),
        -1,
        dtype=torch.int32,
        device=draft_token_ids.device,
    )
    for b in range(B):
        for s in range(S):
            tok = int(draft_token_ids[b, s].item())
            if tp[b, s, tok] >= dp[b, s, tok]:
                out[b, s] = tok
            else:
                out[b, s] = int(tp[b, s].argmax().item())
                break
        else:
            out[b, S] = int(tp[b, S].argmax().item())
    return out


def _chain_speculative_sampling_init(
    *,
    batch_size: int,
    num_speculative: int = 3,
    num_speculative_plus_1: int = 0,  # derived
    vocab_size: int = 32000,
    device: str = "cuda",
    seed: int = 0,
):
    """Build inputs for ``flashinfer.chain_speculative_sampling``."""
    del num_speculative_plus_1
    torch.manual_seed(seed)
    draft = torch.softmax(
        torch.randn(
            batch_size,
            num_speculative,
            vocab_size,
            dtype=torch.float32,
            device=device,
        ),
        dim=-1,
    )
    target = torch.softmax(
        torch.randn(
            batch_size,
            num_speculative + 1,
            vocab_size,
            dtype=torch.float32,
            device=device,
        ),
        dim=-1,
    )
    draft_ids = torch.randint(
        0,
        vocab_size,
        (batch_size, num_speculative),
        dtype=torch.int32,
        device=device,
    )
    return {
        "draft_probs": draft,
        "draft_token_ids": draft_ids,
        "target_probs": target,
    }


chain_speculative_sampling_trace = TraceTemplate(
    op_type="sampling",
    name_prefix="chain_speculative_sampling",
    description=(
        "Chain speculative sampling: accept/reject draft tokens against target "
        "distribution and emit the accepted prefix + one sampled final token."
    ),
    axes={
        "batch_size": Var(),
        "num_speculative": Var(description="Draft tokens per step."),
        "num_speculative_plus_1": Var(
            description="num_speculative + 1 (target/output axis)."
        ),
        "vocab_size": Const(abbrev="v"),
    },
    inputs={
        "draft_probs": Tensor(
            ["batch_size", "num_speculative", "vocab_size"],
        ),
        "draft_token_ids": Tensor(
            ["batch_size", "num_speculative"],
            dtype="int32",
        ),
        "target_probs": Tensor(
            ["batch_size", "num_speculative_plus_1", "vocab_size"],
        ),
    },
    outputs={
        "accepted_token_ids": Tensor(
            ["batch_size", "num_speculative_plus_1"], dtype="int32"
        ),
    },
    tags=["status:verified", "speculative"],
    reference=_chain_speculative_sampling_reference,
    init=_chain_speculative_sampling_init,
)


# ── Top-K + ragged index transform (sparse attention helper) ─────────────────


@torch.no_grad()
def _top_k_ragged_transform_reference(
    input: torch.Tensor,
    offsets: torch.Tensor,
    lengths: torch.Tensor,
    k: int,
    deterministic: bool = False,
    tie_break: int = 0,
    dsa_graph_safe: bool = False,
    row_starts=None,
    **_unused,
) -> torch.Tensor:
    """Reference for top_k_ragged_transform: per-row top-k selection on the
    leading ``lengths[i]`` valid entries, then add per-row ``offsets[i]`` to
    the selected indices. Used as the second stage of sparse attention to
    produce ragged page indices.
    """
    num_rows = input.shape[0]
    out = torch.zeros(num_rows, int(k), dtype=torch.int32, device=input.device)
    for i in range(num_rows):
        L = int(lengths[i].item())
        off = int(offsets[i].item())
        if L <= 0:
            continue
        row = input[i, :L].to(torch.float32)
        kk = min(int(k), L)
        _, idx = torch.topk(row, kk, sorted=True)
        out[i, :kk] = idx.to(torch.int32) + off
    return out


def _top_k_ragged_transform_init(
    *,
    num_rows: int,
    max_len: int = 64,
    k: int = 8,
    device: str = "cuda",
    seed: int = 0,
):
    """Build inputs for ``top_k_ragged_transform`` (sparse-attention helper).

    ``input`` is a [num_rows, max_len] score tensor; ``offsets`` are
    cumulative lengths so the rebased indices remain valid.
    """
    torch.manual_seed(seed)
    inp = torch.randn(num_rows, max_len, dtype=torch.float32, device=device)
    lengths = torch.full((num_rows,), max_len, dtype=torch.int32, device=device)
    offsets = torch.arange(num_rows, dtype=torch.int32, device=device) * max_len
    return {
        "input": inp,
        "offsets": offsets,
        "lengths": lengths,
        "k": int(k),
    }


top_k_ragged_transform_trace = TraceTemplate(
    op_type="sampling",
    name_prefix="top_k_ragged_transform",
    description=(
        "Fused per-row top-k selection on a ragged input plus index "
        "rebasing: for each row i, picks the top-k indices over "
        "input[i, :lengths[i]] and emits (selected_idx + offsets[i]). "
        "Used in sparse-attention page selection."
    ),
    axes={
        "num_rows": Var(),
        "max_len": Var(description="Padded row length of `input`."),
        "k": Const(abbrev="k"),
    },
    inputs={
        "input": Tensor(["num_rows", "max_len"]),
        "offsets": Tensor(["num_rows"], dtype="int32"),
        "lengths": Tensor(["num_rows"], dtype="int32"),
        "k": Scalar("int32"),
        "deterministic": Scalar("int32", optional=True),
        "tie_break": Scalar("int32", optional=True),
        "dsa_graph_safe": Scalar("int32", optional=True),
    },
    outputs={
        "indices": Tensor(["num_rows", "k"], dtype="int32"),
    },
    tags=["status:verified", "sparse"],
    reference=_top_k_ragged_transform_reference,
    init=_top_k_ragged_transform_init,
)


@torch.no_grad()
# ── DeepSeek-V3 fused expert routing (top-k) ─────────────────────────────────


@torch.no_grad()
def _fused_topk_deepseek_reference(
    scores: torch.Tensor,
    bias: torch.Tensor,
    n_group: int,
    topk_group: int,
    topk: int,
    routed_scaling_factor: float,
    topk_values: torch.Tensor,
    topk_indices: torch.Tensor,
    **_unused,
) -> None:
    """Reference for DeepSeek-V3 fused expert routing.

    1. Compute biased scores: sigmoid(scores) + bias per expert.
    2. Group experts (n_group groups), score each group as the sum of its
       top-2 biased scores.
    3. Pick top ``topk_group`` groups.
    4. Within those groups, pick top ``topk`` experts by biased score.
    5. Output normalized weights = sigmoid_score / sum(sigmoid_scores) *
       routed_scaling_factor and the selected expert indices.

    Mutates ``topk_values`` and ``topk_indices`` in place.
    """
    T, E = scores.shape
    sig = torch.sigmoid(scores.to(torch.float32))
    biased = sig + bias.to(torch.float32).unsqueeze(0)
    # Group scores: top-2 per group, then sum.
    biased_g = biased.reshape(T, int(n_group), E // int(n_group))
    top2_per_group, _ = biased_g.topk(min(2, biased_g.shape[-1]), dim=-1)
    group_score = top2_per_group.sum(dim=-1)  # [T, n_group]
    _, top_groups = group_score.topk(int(topk_group), dim=-1)
    # Build a mask for the selected groups.
    mask = torch.zeros(T, int(n_group), dtype=torch.bool, device=scores.device)
    mask.scatter_(1, top_groups, True)
    mask = mask.unsqueeze(-1).expand_as(biased_g).reshape(T, E)
    masked = torch.where(mask, biased, torch.full_like(biased, -float("inf")))
    top_vals, top_idx = masked.topk(int(topk), dim=-1)
    # Re-normalize using the (un-biased) sigmoid values at the selected idx.
    sig_at = sig.gather(1, top_idx)
    norm = sig_at / sig_at.sum(dim=-1, keepdim=True) * float(routed_scaling_factor)
    topk_values.copy_(norm.to(topk_values.dtype))
    topk_indices.copy_(top_idx.to(topk_indices.dtype))


def _fused_topk_deepseek_init(
    *,
    num_tokens: int,
    num_experts: int = 256,
    topk: int = 8,
    device: str = "cuda",
    seed: int = 0,
):
    """Build inputs for DeepSeek-V3 fused expert routing.

    Output buffers ``topk_values`` / ``topk_indices`` are pre-allocated
    (the kernel writes them in place).
    """
    torch.manual_seed(seed)
    scores = torch.randn(num_tokens, num_experts, dtype=torch.bfloat16, device=device)
    bias = torch.zeros(num_experts, dtype=torch.bfloat16, device=device)
    topk_values = torch.empty(num_tokens, topk, dtype=torch.bfloat16, device=device)
    topk_indices = torch.empty(num_tokens, topk, dtype=torch.int32, device=device)
    return {
        "scores": scores,
        "bias": bias,
        "n_group": 8,
        "topk_group": 4,
        "topk": int(topk),
        "routed_scaling_factor": 2.5,
        "topk_values": topk_values,
        "topk_indices": topk_indices,
    }


fused_topk_deepseek_trace = TraceTemplate(
    op_type="moe_routing",
    name_prefix="fused_topk_deepseek",
    description=(
        "DeepSeek-V3 fused expert routing: sigmoid+bias → group score "
        "(sum of top-2) → top-k groups → top-k experts → normalize by "
        "sum of selected sigmoid scores * routed_scaling_factor. Outputs "
        "topk_values and topk_indices in-place."
    ),
    axes={
        "num_tokens": Var(),
        "num_experts": Const(abbrev="e"),
        "topk": Const(abbrev="k"),
    },
    inputs={
        "scores": Tensor(["num_tokens", "num_experts"]),
        "bias": Tensor(["num_experts"]),
        "n_group": Scalar("int32"),
        "topk_group": Scalar("int32"),
        "topk": Scalar("int32"),
        "routed_scaling_factor": Scalar("float32"),
        "topk_values": Tensor(["num_tokens", "topk"], description="In-place output."),
        "topk_indices": Tensor(
            ["num_tokens", "topk"], dtype="int32", description="In-place output."
        ),
    },
    outputs={
        "topk_values": Tensor(["num_tokens", "topk"], dtype_from="scores"),
        "topk_indices": Tensor(["num_tokens", "topk"], dtype="int32"),
    },
    tags=["status:verified", "moe"],
    reference=_fused_topk_deepseek_reference,
    init=_fused_topk_deepseek_init,
)


# ── Top-K + page-table transform (sparse attention helper) ───────────────────


@torch.no_grad()
def _top_k_page_table_transform_reference(
    input: torch.Tensor,
    src_page_table: torch.Tensor,
    lengths: torch.Tensor,
    k: int,
    row_to_batch=None,
    deterministic: bool = False,
    tie_break: int = 0,
    dsa_graph_safe: bool = False,
    row_starts=None,
    page_table_row_starts=None,
    page_size: int = 1,
    **_unused,
) -> torch.Tensor:
    """Reference for top_k_page_table_transform: per-row top-k selection on
    the score window starting at ``row_starts[i]``, then translate the selected
    local indices through compact pages from the page-table window starting at
    ``page_table_row_starts[i]``. Used in sparse attention's second stage to
    produce per-row physical slot indices.
    """
    if page_size > 1 and row_starts is not None and page_table_row_starts is None:
        raise ValueError(
            "page_table_row_starts is required with page_size > 1 and row_starts"
        )
    num_rows = input.shape[0]
    out = torch.full((num_rows, int(k)), -1, dtype=torch.int32, device=input.device)
    for i in range(num_rows):
        L = int(lengths[i].item())
        if L <= 0:
            continue
        b = int(row_to_batch[i].item()) if row_to_batch is not None else i
        row_start = int(row_starts[i].item()) if row_starts is not None else 0
        page_table_row_start = (
            int(page_table_row_starts[i].item())
            if page_table_row_starts is not None
            else row_start
        )
        row = input[i, row_start : row_start + L].to(torch.float32)
        kk = min(int(k), L)
        if int(k) >= L:
            idx = torch.arange(kk, dtype=torch.int32, device=input.device)
        else:
            _, idx = torch.topk(row, kk, sorted=True)
            idx = idx.to(torch.int32)
        physical_pages = src_page_table[
            b, page_table_row_start + idx.to(torch.long) // page_size
        ]
        out[i, :kk] = physical_pages * page_size + idx % page_size
    return out


def _top_k_page_table_transform_init(
    *,
    num_rows: int,
    max_len: int = 64,
    batch_size: int = 4,
    max_pages_per_seq: int = 64,
    k: int = 8,
    page_size: int = 1,
    device: str = "cuda",
    seed: int = 0,
):
    """Build inputs for ``top_k_page_table_transform``."""
    torch.manual_seed(seed)
    inp = torch.randn(num_rows, max_len, dtype=torch.float32, device=device)
    src_page_table = torch.arange(
        batch_size * max_pages_per_seq, dtype=torch.int32, device=device
    ).reshape(batch_size, max_pages_per_seq)
    lengths = torch.full((num_rows,), max_len, dtype=torch.int32, device=device)
    return {
        "input": inp,
        "src_page_table": src_page_table,
        "lengths": lengths,
        "k": int(k),
        "page_size": int(page_size),
    }


class _TopKPageTableTransformTraceTemplate(TraceTemplate):
    """Keep API-default extraction local to the compact-page transform."""

    def _build_axis_extractors(self):
        extractors = super()._build_axis_extractors()

        def extract_page_size(kwargs):
            page_size = kwargs.get("page_size", 1)
            return 1 if page_size is None else int(page_size)

        extractors["page_size"] = extract_page_size
        return extractors


top_k_page_table_transform_trace = _TopKPageTableTransformTraceTemplate(
    op_type="sampling",
    name_prefix="top_k_page_table_transform",
    description=(
        "Fused per-row top-k selection plus page-table translation. For "
        "each row i: pick top-k indices from the score window starting at "
        "row_starts[i] and translate them from the page-table window starting "
        "at page_table_row_starts[i] to produce physical slot indices."
    ),
    axes={
        "num_rows": Var(),
        "max_len": Var(),
        "batch_size": Var(),
        "max_pages_per_seq": Var(),
        "k": Const(abbrev="k"),
        "page_size": Const(abbrev="ps"),
    },
    inputs={
        "input": Tensor(["num_rows", "max_len"]),
        "src_page_table": Tensor(
            ["batch_size", "max_pages_per_seq"],
            dtype="int32",
        ),
        "lengths": Tensor(["num_rows"], dtype="int32"),
        "k": Scalar("int32"),
        "row_to_batch": Tensor(["num_rows"], dtype="int32", optional=True),
        "row_starts": Tensor(["num_rows"], dtype="int32", optional=True),
        "page_table_row_starts": Tensor(["num_rows"], dtype="int32", optional=True),
        "page_size": Scalar("int32", optional=True),
    },
    outputs={
        "indices": Tensor(["num_rows", "k"], dtype="int32"),
    },
    tags=["status:verified", "sparse"],
    reference=_top_k_page_table_transform_reference,
    init=_top_k_page_table_transform_init,
)


def top_k_page_table_transform_trace_dispatch(save_dir=None, name=None, **kwargs):
    """Trace the returned indices when no raw side-output is requested."""
    if kwargs.get("out_raw_indices") is not None:
        return None
    return top_k_page_table_transform_trace


top_k_page_table_transform_trace_dispatch.templates = (  # type: ignore[attr-defined]
    top_k_page_table_transform_trace,
)


# ── Softcap sampling with row statistics (diffusion-LM sampler tail) ──────────


@torch.no_grad()
def _softcap_sampling_from_logits_reference(
    logits, temperature, seed, softcap, **_unused
):
    """FP32 evaluation of ``softcap_sampling_from_logits``, 32 rows at a time.

    ``x = tanh(logits / softcap) * softcap``; row ``r`` uses
    ``t = temperature[r // (R // temperature.numel())]`` and ``inv = 1 / max(t, 1e-10)``.
    ``argmax``, ``entropy`` and ``probs`` follow the contract. ``sample`` is a Gumbel-max draw
    from ``softmax(x * inv)`` (``argmax`` at ``t == 0``) with torch's generator, so it agrees
    with the kernel in distribution only; the kernel's Philox stream is checked bit for bit in
    ``tests/utils/test_sampling_softcap.py``.
    """
    del seed
    R = logits.shape[0]
    temps = temperature.to(torch.float32).repeat_interleave(R // temperature.numel())
    argmax = torch.empty(R, dtype=torch.int64, device=logits.device)
    sample = torch.empty_like(argmax)
    entropy = torch.empty(R, dtype=torch.float32, device=logits.device)
    probs = torch.empty(logits.shape, dtype=torch.bfloat16, device=logits.device)
    for r0 in range(0, R, 32):
        r1 = min(R, r0 + 32)
        t = temps[r0:r1, None]
        x = torch.tanh(logits[r0:r1].float() / softcap) * softcap
        argmax[r0:r1] = x.argmax(dim=-1)
        scaled = x * (1.0 / t.clamp_min(1e-10))
        logp = torch.log_softmax(scaled, dim=-1)
        p = logp.exp()
        entropy[r0:r1] = -(p * logp).sum(dim=-1)
        probs[r0:r1] = p.to(torch.bfloat16)
        u = torch.rand_like(scaled).clamp_min(1e-20)
        sample[r0:r1] = torch.where(
            t > 0, scaled - torch.log(-torch.log(u)), scaled
        ).argmax(dim=-1)
    return argmax, sample, entropy, probs


def _softcap_sampling_from_logits_init(
    *,
    batch_size: int,
    num_temperatures: int = 1,
    device: str = "cuda",
    seed: int = 0,
):
    """Build inputs for ``flashinfer.softcap_sampling_from_logits``.

    Gemma-vocabulary BF16 logits (``V = 262144``, the one vocabulary the kernels serve), one
    temperature per group of ``batch_size // num_temperatures`` rows, softcap 30, an int seed.
    """
    torch.manual_seed(seed)
    return {
        "logits": (make_logits(batch_size, 262144, device=device) * 3.0).to(
            torch.bfloat16
        ),
        "temperature": 0.4
        + 0.4 * torch.rand(num_temperatures, dtype=torch.float32, device=device),
        "seed": 1234,
        "softcap": 30.0,
    }


softcap_sampling_from_logits_trace = TraceTemplate(
    op_type="sampling",
    name_prefix="softcap_sampling_from_logits",
    description=(
        "Fused final-logit softcap x = tanh(logits / softcap) * softcap, then per row the "
        "argmax of x, a Gumbel-max sample from softmax(x / t) (Philox4x32-10 stream, see the "
        "API docs), and the entropy and BF16 probabilities of softmax(x / t)."
    ),
    axes={
        "batch_size": Var(description="Rows (requests x canvas positions)."),
        "vocab_size": Const(abbrev="v"),
        "num_temperatures": Var(
            description="Temperature groups; each covers batch_size / num_temperatures rows."
        ),
    },
    inputs={
        "logits": Tensor(["batch_size", "vocab_size"]),
        "temperature": Tensor(["num_temperatures"]),
        "seed": Scalar(
            "int64",
            description=(
                "Philox key: an int in [0, 2**32), or an int64 device tensor whose element 0 "
                "is read on the device."
            ),
        ),
        "softcap": Scalar("float32"),
    },
    outputs={
        "argmax": Tensor(["batch_size"], dtype="int64"),
        "sample": Tensor(["batch_size"], dtype="int64"),
        "entropy": Tensor(["batch_size"], dtype="float32"),
        "probs": Tensor(["batch_size", "vocab_size"], dtype="bfloat16"),
    },
    tags=["status:verified", "fused"],
    reference=_softcap_sampling_from_logits_reference,
    init=_softcap_sampling_from_logits_init,
)
