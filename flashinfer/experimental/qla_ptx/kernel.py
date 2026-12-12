# Copyright 2026 Co-developed by KDA (Kernel Design Agents)
import torch
from . import gdn16, gdn_cp16
from .gdn import run as chunked
from .gdn_cp import run as chunked_cp
from .gdn_cp import run_plain as chunked_plain
from .gdn_cp import sm_count
from ._runtime import require_geometry, require_specialization

PATHS = {
    torch.bfloat16: (chunked, chunked_cp, chunked_plain),
    torch.float16: (gdn16.run, gdn_cp16.run, gdn_cp16.run_plain),
}
CONTEXTS = {8: 14, 16: 8, 24: 6, 32: 4, 48: 3, 64: 2}
SHORT_CONTEXTS = {
    2048: {8: 8, 16: 4, 24: 3, 32: 3},
    4096: {8: 8, 16: 6, 24: 5},
    8192: {8: 10, 16: 6, 24: 5},
    16384: {8: 12},
}


def checked_run(function, *args, **kwargs):
    q, _k, v = args[:3]
    hq, hv = q.shape[2], v.shape[2]
    module = function.__module__.rsplit(".", 1)[-1]
    require_geometry(module, hq, hv)
    if module in ("gdn", "gdn16"):
        require_specialization(module, "modules", hq=hq, hv=hv, flag=0)
    if function.__name__ == "run_plain":
        # The PDL recurrence and the capture fallback both use the base module.
        base = "gdn16" if q.dtype == torch.float16 else "gdn"
        require_geometry(base, hq, hv)
        require_specialization(base, "modules", hq=hq, hv=hv, flag=2)
    return function(*args, **kwargs)


def context_budget(t, n, hv):
    for length, budgets in SHORT_CONTEXTS.items():
        if n == 1 and length // 2 < t <= length and (hv in budgets):
            return budgets[hv]
    budget = CONTEXTS.get(hv, 0)
    if hv == 8 and 2 <= n <= 4 and (t >= 32768):
        budget = 16
    if hv == 8 and n == 2 and (t <= 8192):
        budget = 12
    if budget <= n or (n > 2 and budget < 2 * n):
        return 0
    if t // n <= 2048 or (hv <= 8 and t <= 4096):
        return 0
    return budget


def run(
    q,
    k,
    v,
    g,
    beta,
    scale,
    initial_state=None,
    cu_seqlens=None,
    *,
    output=None,
    final=None,
    max_seqlen=None,
):
    return dispatch(
        q,
        k,
        v,
        g,
        beta,
        scale,
        initial_state,
        cu_seqlens,
        output=output,
        final=final,
        max_seqlen=max_seqlen,
    )


def degenerate_plan(t, jmax, lengths):
    chunks = [-(-length // 64) for length in lengths]
    lcmin = -(-(t // 64) // jmax)
    for lc in range(lcmin, lcmin + 256):
        if sum((max(1, -(-c // lc)) for c in chunks)) <= jmax:
            return all((-(-c // lc) <= 1 for c in chunks))
    return True


def dispatch(
    q,
    k,
    v,
    g,
    beta,
    scale,
    initial_state,
    cu_seqlens,
    *,
    output=None,
    final=None,
    max_seqlen=None,
):
    if v.shape[2] % q.shape[2]:
        raise ValueError("The number of value heads must be divisible by q/k heads")
    if q.dtype not in PATHS or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError("Q/K/V must all be BF16 or all FP16")
    chunked, chunked_cp, chunked_plain = PATHS[q.dtype]
    args = (q, k, v, g, beta, scale, initial_state, cu_seqlens)
    t, hv = (q.shape[1], v.shape[2])
    if cu_seqlens is not None and q.shape[-1] == 128 and (v.shape[-1] == 128):
        n = cu_seqlens.numel() - 1
        hq = q.shape[2]
        if n == 4 and t >= 32768 and (hq == hv == 16 or (hv == 24 and hq == 8)):
            return checked_run(chunked_plain, *args, output=output, final=final)
        if n == 1 and 2048 < t <= 4096 and (hv >= 64) and (hv >= 3 * hq):
            return checked_run(chunked_plain, *args, output=output, final=final)
        jmax = sm_count(q.device) // hv
        if t > 32768 and 2 * n <= jmax and (jmax >= 3):
            return checked_run(
                chunked_cp, *args, jmax=jmax, overlap=0, output=output, final=final
            )
        budget = context_budget(t, n, hv)
        if t <= 2048 and hv == 32 and (q.shape[2] < hv):
            budget = 0
        if (
            budget
            and n == 2
            and (type(max_seqlen) is int)
            and (0 < max_seqlen <= t)
            and degenerate_plan(t, budget, (max_seqlen, t - max_seqlen))
        ):
            if n * hv <= sm_count(q.device):
                return checked_run(chunked_plain, *args, output=output, final=final)
            return checked_run(chunked, *args, output=output, final=final)
        if budget:
            overlap = 0
            spin = hv * (2 * budget - 2 * n - 1)
            sms = sm_count(q.device)
            if (
                t >= 4096
                and 3 * spin <= 2 * sms
                or (t >= 16384 and n >= 4 and (spin < sms))
            ):
                overlap = 2
            elif (
                t >= 16384
                and (hv >= 16 or t >= 32768)
                or (t >= 2048 and q.shape[2] == hv)
                or (t >= 8192 and hv >= 24)
            ):
                overlap = 1
            return checked_run(
                chunked_cp,
                *args,
                jmax=budget,
                overlap=overlap,
                output=output,
                final=final,
            )
        wide = n * hv > 16 or (hv >= 16 and t // n <= 4096)
        if wide and (not (hv <= 16 and n <= 2 and (t // n >= 8192))):
            if n * hv <= 64 and hq == hv and ((t // 64 + n) * hq >= 1024):
                return checked_run(chunked_plain, *args, output=output, final=final)
            if n * hv <= 64 and hv >= 3 * hq:
                return checked_run(chunked_plain, *args, output=output, final=final)
            return checked_run(chunked, *args, output=output, final=final)
    return checked_run(chunked, *args, output=output, final=final)
