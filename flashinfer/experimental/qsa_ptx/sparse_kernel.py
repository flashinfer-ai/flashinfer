# Copyright 2026 Co-developed by KDA (Kernel Design Agents)
"""Launch the exported bitmap/indexed attention schedules."""

from pathlib import Path

import torch

from ._runtime import executable

ROOT = Path(__file__).absolute().parent
SMALL_ROWS = 32


def run(q, k, v, selection, lo, hi, block_base, token_base, scale, indexed):
    rows, heads = q.shape[0], q.shape[1]
    output = torch.empty_like(q)
    output32 = torch.empty(q.shape, dtype=torch.float32, device=q.device)
    lse = torch.empty((heads, rows), dtype=torch.float32, device=q.device)
    if rows <= SMALL_ROWS:
        # One CTA per (row, KV head); every key fits in one 32-key MMA tile.
        function, names = executable("tiny", indexed)
        grid = (rows * k.shape[1], 1, 1)
    else:
        # One CTA per (row, KV head); two warps split the head dimension and stream
        # the row's gathered 16-key tiles.
        function, names = executable("r2", indexed)
        grid = (rows * k.shape[1], 1, 1)
    bindings = {
        "q": q,
        "k": k,
        "v": v,
        "selection": selection,
        "lo": lo,
        "hi": hi,
        "block_base": block_base,
        "token_base": token_base,
        "output": output,
        "output32": output32,
        "lse": lse,
        "rows": rows,
        "heads": heads,
        "kv_heads": k.shape[1],
        "width": selection.shape[1],
        "scale": scale,
    }
    function(*(bindings[name] for name in names), *grid)
    return output, output32, lse
