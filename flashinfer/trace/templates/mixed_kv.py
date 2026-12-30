# Copyright (c) 2026 by FlashInfer team. Licensed under Apache-2.0.
import torch

from ..template import Const, Scalar, Tensor, TraceTemplate, Var


@torch.no_grad()
def _paged_mixed_kv_reference(
    q,
    k,
    v,
    v_block_scales,
    block_table,
    seq_lens,
    qo_indptr,
    *,
    max_q_len,
    out,
    qk_scale,
    v_scale,
):
    # Only materialize the pages addressed by the current sequence.
    _, heads, page, d = k.shape
    groups = d // 16
    replication = q.shape[1] // heads
    magnitudes = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=q.device)
    result = out.clone()
    offsets = qo_indptr.tolist()
    for b, length in enumerate(seq_lens.tolist()):
        lo, hi = offsets[b : b + 2]
        if lo == hi:
            continue
        ids = block_table[b, : (length + page - 1) // page].long()
        keys = k.view(torch.uint8)[ids].view(k.dtype).float()
        data = v[ids]
        codes = torch.stack([data & 15, data >> 4], dim=-1).flatten(-2)
        values = torch.where(codes < 8, 1.0, -1.0) * magnitudes[(codes & 7).long()]
        # Invert the writer's packing: token % 4 is the innermost physical axis.
        scales = (
            v_block_scales.view(torch.uint8)[ids].view(v_block_scales.dtype).float()
        )
        scales = (
            scales.reshape(-1, heads, page // 4, 4, groups // 4, 4)
            .permute(0, 1, 2, 5, 3, 4)
            .reshape_as(scales)
        )
        values = (
            (values * scales.repeat_interleave(16, -1))
            .clamp(-448, 448)
            .to(k.dtype)
            .float()
        )
        keys, values = (
            x.transpose(1, 2)
            .reshape(-1, heads, d)[:length]
            .repeat_interleave(replication, 1)
            for x in (keys, values)
        )
        scores = torch.einsum("qhd,khd->hqk", q[lo:hi].float(), keys) * qk_scale
        pos = torch.arange(length, device=q.device)
        scores.masked_fill_(pos > pos[length - (hi - lo) :, None], -torch.inf)
        result[lo:hi] = (
            torch.einsum("hqk,khd->qhd", scores.softmax(-1), values) * v_scale
        )
    return result


paged_mixed_kv_trace = TraceTemplate(
    op_type="gqa_paged",
    name_prefix="paged_fp8_k_nvfp4_v_fmha",
    description="Suffix-causal paged attention with E4M3 K and NVFP4 V.",
    axes={
        "tokens": Var(),
        "pages": Var(),
        "batch": Var(),
        "batch_plus_one": Var(),
        "table_width": Var(),
        "num_q_heads": Const(abbrev="h"),
        "num_kv_heads": Const(abbrev="kv"),
        "head_dim": Const(abbrev="d"),
        "page_size": Const(abbrev="p"),
        "packed_dim": Var(),
        "scale_dim": Var(),
    },
    inputs={
        "q": Tensor(["tokens", "num_q_heads", "head_dim"]),
        "k": Tensor(["pages", "num_kv_heads", "page_size", "head_dim"]),
        "v": Tensor(["pages", "num_kv_heads", "page_size", "packed_dim"]),
        "v_block_scales": Tensor(
            ["pages", "num_kv_heads", "page_size", "scale_dim"],
            description="Writer-swizzled E4M3 scales; one per 16 V channels.",
        ),
        "block_table": Tensor(["batch", "table_width"]),
        "seq_lens": Tensor(["batch"]),
        "qo_indptr": Tensor(["batch_plus_one"]),
        "max_q_len": Scalar("int32"),
        "qk_scale": Scalar("float32"),
        "v_scale": Scalar("float32"),
        "out": Tensor(["tokens", "num_q_heads", "head_dim"]),
    },
    outputs={"out": Tensor(["tokens", "num_q_heads", "head_dim"], dtype_from="out")},
    constraints=[
        "batch_plus_one == batch + 1",
        "num_kv_heads > 0",
        "num_q_heads % num_kv_heads == 0",
        "page_size % 4 == 0",
        "head_dim == 2 * packed_dim",
        "head_dim == 16 * scale_dim",
    ],
    reference=_paged_mixed_kv_reference,
    tags=["attention", "causal", "nvfp4"],
)
