"""Single-pass output correction for Sol-Attn2 inference."""

import torch
import triton
import triton.language as tl


@triton.jit
def _apply_sinks(
    src,
    basis,
    denom,
    sinks,
    dst,
    tokens,
    prefix,
    padded_tokens,
    HEADS: tl.constexpr,
    ROWS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    t = row // HEADS
    h = row % HEADS
    valid = t < tokens
    pos = t + prefix
    pos = tl.where(pos >= tokens, pos - tokens, pos)
    offset = h * tokens + pos
    b = tl.load(basis + offset, valid, 0.0)
    d = tl.load(denom + offset, valid, 1.0)
    sink = tl.load(sinks + h)
    weight = tl.sigmoid(tl.log(d) + b * 0.6931471805599453 - sink)
    col = tl.arange(0, 128)
    source = (pos * HEADS + h)[:, None] * 128 + col[None, :]
    x = tl.load(src + source, valid[:, None], 0.0).to(tl.float32)
    y = tl.where(valid[:, None], x * weight[:, None], 0.0)
    tl.store(dst + row[:, None] * 128 + col[None, :], y, (t < padded_tokens)[:, None])


def apply_sinks(output, basis, denominator, sinks, prefix, padded_tokens):
    tokens, heads, _ = output.shape
    result = output.new_empty((padded_tokens, heads, 128))
    rows = 16
    with torch.cuda.device(output.device):
        _apply_sinks[(triton.cdiv(padded_tokens * heads, rows),)](
            output,
            basis,
            denominator,
            sinks,
            result,
            tokens,
            prefix,
            padded_tokens,
            heads,
            rows,
            num_warps=4,
        )
    return result
