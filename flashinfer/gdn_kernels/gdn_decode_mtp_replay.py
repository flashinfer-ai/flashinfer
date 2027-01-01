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
"""

import torch
import triton
import triton.language as tl


def recommend_mtp_commit_mode(m: int, device_bw_gb_s: float | None = None) -> str:
    """Return the lower logical traffic mode, assuming free scatter slot selection.

    Scatter costs (1+m)*65536, replay costs 3*65536+(m+r)*1028.
    Even at r=m, replay moves fewer logical bytes for m >= 3. A common
    positive bandwidth cancels. This is not a latency predictor or dispatch
    policy: batch size, cache residency and launch overhead can reverse the
    ranking. Benchmark both modes on the intended workload.
    """
    if m < 1 or (device_bw_gb_s is not None and device_bw_gb_s <= 0):
        raise ValueError("m and bandwidth must be positive")
    return "log_replay" if m >= 3 else "scatter"


@triton.jit
def _advance(state, gate, key, z):
    return tl.fma(
        tl.broadcast_to(z[:, None], state.shape),
        tl.broadcast_to(key[None, :], state.shape),
        state * gate,
    )


@triton.jit
def _verify(
    S,
    Q,
    K,
    V,
    G,
    Beta,
    O,
    Log,
    M: tl.constexpr,
    HV: tl.constexpr,
    GROUP: tl.constexpr,
    BV: tl.constexpr = 8,
):
    b, h = tl.program_id(2).to(tl.int64), tl.program_id(1)
    row = tl.program_id(0) * BV + tl.arange(0, BV)
    col = tl.arange(0, 128)
    state = tl.load(S + (b * HV + h) * 16384 + row[:, None] * 128 + col[None, :])
    for i in tl.static_range(M):
        pos = (b * M + i) * HV + h
        key = tl.load(K + (pos // GROUP) * 128 + col).to(tl.float32)
        query = tl.load(Q + (pos // GROUP) * 128 + col).to(tl.float32)
        gate = tl.load(G + pos)
        pred = tl.sum((state * gate) * key[None, :], 1)
        z = (tl.load(V + pos * 128 + row).to(tl.float32) - pred) * tl.load(Beta + pos)
        state = _advance(state, gate, key, z)
        out = tl.sum(state * query[None, :], 1) * tl.full(
            (), 0.08838834764831845, tl.float32
        )
        tl.store(O + pos * 128 + row, out)
        base = Log + pos * 257
        if tl.program_id(0) == 0:
            tl.store(base, gate)
            tl.store(base + 1 + col, key)
        tl.store(base + 129 + row, z)


@triton.jit
def _replay_step(state, base, row, col):
    return _advance(
        state, tl.load(base), tl.load(base + 1 + col), tl.load(base + 129 + row)
    )


@triton.jit
def _replay(
    S,
    Log,
    Result,
    M: tl.constexpr,
    HV: tl.constexpr,
    R: tl.constexpr,
    Lengths=None,
    BV: tl.constexpr = 8,
):
    b, h = tl.program_id(2).to(tl.int64), tl.program_id(1)
    row = tl.program_id(0) * BV + tl.arange(0, BV)
    col = tl.arange(0, 128)
    offset = (b * HV + h) * 16384 + row[:, None] * 128 + col[None, :]
    state = tl.load(S + offset)
    first = Log + (b * M * HV + h) * 257
    if Lengths is None:
        for i in tl.static_range(R):
            state = _replay_step(state, first + i * HV * 257, row, col)
    else:
        length = tl.load(Lengths + b)
        for i in range(length):
            state = _replay_step(state, first + i * HV * 257, row, col)
    tl.store(Result + offset, state)


@triton.jit
def _valid_prefixes(Lengths, Valid, B, M, BLOCK: tl.constexpr):
    # Collapse two comparisons, their conjunction and the batch reduction into
    # one launch. Keep int64 lengths wide until after both comparisons.
    i = tl.arange(0, BLOCK)
    r = tl.load(Lengths + i, mask=i < B, other=0)
    tl.store(Valid, tl.min(((r >= 0) & (r <= M)).to(tl.int32), axis=0))


def _check_prefixes(lengths, m):
    b = lengths.numel()
    if b <= 1024:
        valid = lengths.new_empty((), dtype=torch.bool)
        with torch.cuda.device(lengths.device):
            _valid_prefixes[(1,)](
                lengths, valid, b, m, triton.next_power_of_2(b), num_warps=1
            )
    else:
        valid = ((lengths >= 0) & (lengths <= m)).all()
    torch._assert_async(valid, "prefix lengths must be in [0, m]")


def _check(state, m, *inputs):
    b, hv, _, _ = state.shape
    if min(b, hv, m) < 1 or not state.is_cuda:
        raise ValueError("expected positive batch, heads and length on CUDA")
    for x, shape, dtype in ((state, (b, hv, 128, 128), torch.float32), *inputs):
        if (
            x.shape != shape
            or x.device != state.device
            or x.dtype != dtype
            or not x.is_contiguous()
        ):
            raise ValueError(f"expected contiguous {dtype} {shape} on {state.device}")


# Only the explicit state update may fuse. Verification and replay must round alike.
_OPTIONS = dict(num_warps=2, enable_fp_fusion=False)


def _launch_config(b, hv, m):
    # Smaller row tiles expose more parallel work for a single sequence.
    if hv == 32 and m in (3, 8):
        return (4 if b == 1 and m == 8 else 8), 1
    return 8, 2


def gdn_mtp_verify_log(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    initial_state: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return outputs shaped like v and an FP32 [B,m,HV,257] log of (g,k,z).

    All inputs are contiguous on one CUDA device. Q/K/V share BF16 or FP32,
    output follows V and state, g and beta are FP32. Supply normalized q/k [B,m,H,128],
    v [B,m,HV,128], read-only V-major state [B,HV,128,128], multiplicative
    g and sigmoid beta [B,m,HV]. HV must be a multiple of H. Scale is 1/sqrt(128).
    """
    b, m, h, _ = q.shape
    hv = initial_state.size(1)
    if h < 1 or hv % h:
        raise ValueError("HV must be a multiple of positive H")
    gates = (b, m, hv)
    if v.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("expected BF16 or FP32 q, k, v")
    inputs = (
        (q, (b, m, h, 128), v.dtype),
        (k, q.shape, v.dtype),
        (v, (*gates, 128), v.dtype),
    )
    _check(
        initial_state,
        m,
        *inputs,
        (g, gates, torch.float32),
        (beta, gates, torch.float32),
    )
    out = torch.empty_like(v)
    log = initial_state.new_empty((*gates, 257))
    bv, warps = _launch_config(b, hv, m)
    with torch.cuda.device(v.device):
        _verify[(128 // bv, hv, b)](
            initial_state,
            q,
            k,
            v,
            g,
            beta,
            out,
            log,
            m,
            hv,
            hv // h,
            bv,
            num_warps=warps,
            enable_fp_fusion=False,
        )
    return out, log


def gdn_mtp_commit_prefix_replay(
    initial_state: torch.Tensor, log: torch.Tensor, r: int | torch.Tensor
) -> torch.Tensor:
    """Replay into fresh storage with a common length or CUDA int32/int64 [B].

    Lengths must be in [0, m]. Tensor bounds are checked asynchronously on device.
    """
    b, hv = initial_state.shape[:2]
    m = log.size(1)
    _check(initial_state, m, (log, (b, m, hv, 257), torch.float32))
    lengths = None
    if isinstance(r, torch.Tensor):
        if (
            r.shape != (b,)
            or r.dtype not in (torch.int32, torch.int64)
            or r.device != initial_state.device
        ):
            raise ValueError("expected int32/int64 [B] on the state device")
        lengths = r.contiguous()
        _check_prefixes(lengths, m)
        r = None
    elif type(r) is not int or not 0 <= r <= m:
        raise ValueError("expected an integer prefix length in [0, m]")
    return _commit_prefix_replay_impl(initial_state, log, r, lengths)


def _commit_prefix_replay_impl(initial_state, log, r, lengths):
    """Internal launch for validated inputs. Never cache validation across calls."""
    b, hv = initial_state.shape[:2]
    m = log.size(1)
    bv, warps = _launch_config(b, hv, m)
    result = torch.empty_like(initial_state)
    with torch.cuda.device(initial_state.device):
        _replay[(128 // bv, hv, b)](
            initial_state,
            log,
            result,
            m,
            hv,
            r,
            lengths,
            bv,
            num_warps=warps,
            enable_fp_fusion=False,
        )
    return result
