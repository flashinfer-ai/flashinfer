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
"""SM120 Fused-TP low-latency tensor-parallel MoE runtime.

Unifies three SM120 (`sm_120a`) tensor-parallel MoE fast paths behind a single
topology-aware API:
  1. 4-GPU LSA and 8-GPU direct BAR1 P2P (``tp_moe_lsa.cuh``, W4A4 + W4A8 + BF16)
  2. W4A8 LSA fast-path (``tp_moe_w4a8_lsa.cuh``, fused BF16->MXFP8, route-first, selfsmem)
  3. 8-GPU hierarchical 4+4 LSA + GDAKI GIN (``tp_moe_hier_8g.cuh``, with
     ``kMaxSmallP2P=16`` cross-socket BAR1 P2P fast path and ``8g_gin_direct``)

BF16/INT8 contract: only ``ReturnCodec.kLosslessBf16`` (default) and
``ReturnCodec.kLosslessInt8`` are permitted.
"""

from __future__ import annotations

import contextlib
import functools
from dataclasses import asdict, dataclass
from enum import IntEnum
from typing import Any

import torch
import torch.distributed as dist

_PAD = 1 << 16
DEFAULT_BAR1_MIN_GBPS = 15.0

VALID_MODES = (
    "4g_lsa",
    "8g_direct_bar1",
    "8g_hier_lsa_gin",
    "8g_hier_gin_only",
    "8g_gin_direct",
)


class ActDtype(IntEnum):
    kMXFP4 = 0
    kFP8 = 1


class ReturnCodec(IntEnum):
    """BF16/INT8 return codec for SM120 Fused-TP (no FP6)."""

    kLosslessBf16 = 0
    kLosslessInt8 = 1


ACT_MXFP4 = int(ActDtype.kMXFP4)
ACT_FP8 = int(ActDtype.kFP8)


def parse_act_dtype(act_dtype: str | int | ActDtype) -> ActDtype:
    if isinstance(act_dtype, ActDtype):
        return act_dtype
    if isinstance(act_dtype, int):
        if act_dtype in (0, 1):
            return ActDtype(act_dtype)
        raise ValueError(
            f"Unknown act_dtype={act_dtype!r}; expected 0 (mxfp4) or 1 (fp8)"
        )
    norm = act_dtype.lower().strip()
    if norm in ("mxfp4", "w4a4", "fp4"):
        return ActDtype.kMXFP4
    if norm in ("fp8", "mxfp8", "w4a8", "e4m3"):
        return ActDtype.kFP8
    raise ValueError(f"Unknown act_dtype={act_dtype!r}")


def parse_return_codec(return_codec: str | int | ReturnCodec) -> ReturnCodec:
    if isinstance(return_codec, ReturnCodec):
        return return_codec
    if isinstance(return_codec, int):
        if return_codec == 0:
            return ReturnCodec.kLosslessBf16
        if return_codec == 1:
            return ReturnCodec.kLosslessInt8
        raise ValueError(
            f"SM120 Fused-TP forbids lossy return_codec={return_codec!r}; "
            "only ReturnCodec.kLosslessBf16 (0) and ReturnCodec.kLosslessInt8 (1) are allowed."
        )
    norm = return_codec.lower().strip()
    if norm in ("bf16", "lossless_bf16", "klosslessbf16"):
        return ReturnCodec.kLosslessBf16
    if norm in ("int8", "lossless_int8", "klosslessint8"):
        return ReturnCodec.kLosslessInt8
    raise ValueError(
        f"SM120 Fused-TP forbids return_codec={return_codec!r} (FP6 / lossy codecs are disallowed); "
        "use 'bf16' (kLosslessBf16=0) or 'int8' (kLosslessInt8=1)."
    )


@dataclass(frozen=True)
class TopologyInfo:
    world: int
    rank: int
    lsa_mask: int
    lsa_domain_size: int
    has_gin: bool
    partner_p2p_enabled: bool
    selected_mode: str
    fast_8g_bar1: bool = False
    partner_rank: int = -1
    bar1_min_gbps: float = 0.0
    partner_p2p_bw_gbps: float = 0.0
    return_codec: str = "kLosslessBf16"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def select_tp_mode(
    *,
    world: int,
    lsa_mask: int,
    lsa_domain_size: int,
    has_gin: bool,
    fast_8g_bar1: bool,
    partner_p2p_enabled: bool = False,
    bar1_min_gbps: float = 0.0,
    mode_override: str = "auto",
) -> str:
    """Pure-Python capability-based TP mode selector (unit-testable without GPU/NCCL).

    Modes:
      - ``4g_lsa``:           <=4 GPUs with full intra-group LSA (BAR1 P2P).
      - ``8g_direct_bar1``:   8 GPUs with full 8-GPU LSA and fast BAR1 (>= 15 GB/s, e.g. Broadcom PEX);
                              requires ZERO GDAKI GIN / RDMA NICs.
      - ``8g_hier_lsa_gin``:  8 GPUs with 4+4 LSA + GDAKI GIN + fast cross-socket partner BAR1 P2P.
      - ``8g_hier_gin_only``: 8 GPUs with 4+4 LSA + GDAKI GIN where cross-socket P2P is disabled/slow.
      - ``8g_gin_direct``:    8 GPUs with direct 1-hop LSA + GDAKI GIN for heterogeneous lsa_domain_size in {1, 2, ...}.
    """
    req = mode_override.lower().strip()
    if req != "auto" and req not in VALID_MODES:
        raise ValueError(
            f"Unknown mode_override={mode_override!r}; expected 'auto' or one of {VALID_MODES}"
        )

    if world <= 4:
        if lsa_domain_size < world:
            raise RuntimeError(
                f"SM120 Fused-TP world={world} requires full intra-group LSA (lsa_domain_size=={world}), "
                f"observed lsa_domain_size={lsa_domain_size} (lsa_mask=0x{lsa_mask:x}). "
                "Verify PCIe P2P / ACS settings and NCCL symmetric memory support."
            )
        if req not in ("auto", "4g_lsa"):
            raise RuntimeError(
                f"Requested mode={req!r} is incompatible with world={world}."
            )
        return "4g_lsa"

    if req == "4g_lsa":
        raise RuntimeError(f"mode='4g_lsa' requires world <= 4; got world={world}")

    if world != 8:
        raise RuntimeError(
            f"SM120 Fused-TP supports world <= 4 or world == 8; got world={world}."
        )

    if req == "8g_direct_bar1":
        if not (lsa_domain_size == 8 and fast_8g_bar1):
            raise RuntimeError(
                f"Requested 8g_direct_bar1 requires 8-GPU full LSA with fast BAR1 (>= {DEFAULT_BAR1_MIN_GBPS:.1f} GB/s); "
                f"observed lsa_domain_size={lsa_domain_size} (lsa_mask=0x{lsa_mask:x}), "
                f"fast_8g_bar1={fast_8g_bar1}, bar1_min_gbps={bar1_min_gbps:.2f} GB/s."
            )
        return "8g_direct_bar1"

    if req == "8g_gin_direct":
        if not has_gin:
            raise RuntimeError(
                "Requested '8g_gin_direct' requires NCCL GDAKI GIN (has_gin=False). "
                "On an 8-GPU Broadcom PEX host without GIN, use mode='8g_direct_bar1' (or 'auto')."
            )
        if lsa_domain_size < 1 or lsa_domain_size > 8:
            raise RuntimeError(
                f"Requested '8g_gin_direct' observed invalid lsa_domain_size={lsa_domain_size} "
                f"(lsa_mask=0x{lsa_mask:x})."
            )
        return "8g_gin_direct"

    if req in ("8g_hier_lsa_gin", "8g_hier_gin_only"):
        if not has_gin:
            raise RuntimeError(
                f"Requested {req!r} requires NCCL GDAKI GIN (has_gin=False). "
                "On an 8-GPU Broadcom PEX host without GIN, use mode='8g_direct_bar1' (or 'auto')."
            )
        if lsa_domain_size not in (4, 8):
            raise RuntimeError(
                f"Requested {req!r} requires 4-GPU intra-socket LSA domains; "
                f"observed lsa_domain_size={lsa_domain_size} (lsa_mask=0x{lsa_mask:x}). "
                "Use mode='8g_gin_direct' (or 'auto') for heterogeneous LSA domains (e.g. 2+2+2+2 or pure-GIN)."
            )
        if req == "8g_hier_lsa_gin" and not partner_p2p_enabled:
            return "8g_hier_gin_only"
        return req

    # Auto selection strictly by probed fabric capabilities (never by GPU SKU!)
    if lsa_domain_size == 8 and fast_8g_bar1:
        return "8g_direct_bar1"

    if has_gin and lsa_domain_size in (4, 8):
        return "8g_hier_lsa_gin" if partner_p2p_enabled else "8g_hier_gin_only"

    if has_gin and 1 <= lsa_domain_size <= 8:
        return "8g_gin_direct"

    raise RuntimeError(
        "SM120 Fused-TP world=8 cannot initialize: neither 8-GPU fast BAR1 P2P nor NCCL GDAKI GIN is available. "
        f"Observed topology: lsa_mask=0x{lsa_mask:x}, lsa_domain_size={lsa_domain_size}, "
        f"fast_8g_bar1={fast_8g_bar1} (bar1_min_gbps={bar1_min_gbps:.2f} GB/s), has_gin={has_gin}. "
        "Actionable remedies: "
        "(1) On a Broadcom PEX 8G switch host, disable PCIe ACS and set NCCL_LSA_TEAM_SIZE=8 for 8g_direct_bar1; "
        "(2) On a dual-socket CX8 host, enable NCCL GDAKI GIN for 8g_hier_lsa_gin / 8g_hier_gin_only; "
        "(3) On a dual-socket non-PEX host without GDAKI GIN, deploy DP2 x 4G LSA (two 4-GPU groups)."
    )


# --------------------------------------------------------------------------- build helpers
@functools.cache
def ext_lsa(min_blocks: int = 2) -> Any:
    """Unified 4G + 8G direct BAR1 LSA TVM-FFI module (W4A4 + W4A8 + Fused-BF16)."""
    from flashinfer.jit.megamoe_sm120_fused_tp import (
        gen_megamoe_sm120_fused_tp_lsa_module,
    )

    return gen_megamoe_sm120_fused_tp_lsa_module(
        use_fast_math=True, min_blocks=min_blocks
    ).build_and_load()


@functools.cache
def ext_w4a8_lsa(min_blocks: int = 2) -> Any:
    """W4A8 LSA fast-path TVM-FFI module (fused BF16->MXFP8, route-first, selfsmem)."""
    from flashinfer.jit.megamoe_sm120_fused_tp import (
        gen_megamoe_sm120_fused_tp_w4a8_lsa_module,
    )

    return gen_megamoe_sm120_fused_tp_w4a8_lsa_module(
        use_fast_math=True, min_blocks=min_blocks
    ).build_and_load()


@functools.cache
def ext_hier_8g(min_blocks: int = 2) -> Any:
    """8G hierarchical 4+4 LSA + GDAKI GIN TVM-FFI module + NCCL topology probe."""
    from flashinfer.jit.megamoe_sm120_fused_tp import (
        gen_megamoe_sm120_fused_tp_hier_8g_module,
    )

    return gen_megamoe_sm120_fused_tp_hier_8g_module(
        use_fast_math=True, min_blocks=min_blocks
    ).build_and_load()


# --------------------------------------------------------------------------- weights & layout
def inter_s_words(i_slice: int) -> int:
    return (((i_slice + 127) // 128) + 3) & ~3


def tp_split(intermediate: int, world: int) -> list[tuple[int, int]]:
    """32-col aligned even TP split (0% imbalance on common MoE intermediate sizes at W=4 and W=8)."""
    n_blocks = intermediate // 32
    assert n_blocks * 32 == intermediate, (
        f"intermediate={intermediate} must be a multiple of 32"
    )
    base, extra = divmod(n_blocks, world)
    out, cur = [], 0
    for r in range(world):
        cnt = base + (1 if r < extra else 0)
        out.append((cur * 32, (cur + cnt) * 32))
        cur += cnt
    return out


def gate_up_interleave_index(intermediate: int) -> torch.Tensor:
    pos = torch.arange(2 * intermediate)
    group, lane = pos // 16, pos % 16
    logical = group * 8 + (lane % 8)
    return torch.where(lane < 8, logical, logical + intermediate)


def pack_scales(sf: torch.Tensor) -> torch.Tensor:
    e_dim, n_dim, ks = sf.shape
    ks_pad = (ks + 3) // 4 * 4
    if ks_pad != ks:
        sf = torch.nn.functional.pad(sf, (0, ks_pad - ks), value=127)
    return (
        sf.reshape(e_dim, n_dim // 16, 16, ks_pad // 4, 4)
        .permute(0, 1, 3, 2, 4)
        .reshape(e_dim, -1)
    )


def pad_weight_buffer(tensor: torch.Tensor) -> torch.Tensor:
    flat = tensor.contiguous().view(torch.uint8).reshape(-1)
    out = torch.zeros(flat.numel() + _PAD, dtype=torch.uint8, device=flat.device)
    out[: flat.numel()] = flat
    return out


@dataclass
class TpMoEWeights:
    """Canonical TP weight slice compatible with 4G LSA, 8G Direct BAR1, W4A8 LSA, and 8G Hier GIN."""

    w13: torch.Tensor
    w2: torch.Tensor
    w13_scale: torch.Tensor
    w2_scale: torch.Tensor
    i0: int
    i1: int
    i_real: int
    i_pad: int
    # Unpadded w2/w2_scale when i_pad > i_real (used by W4A8 native K32 tail kernel)
    w2_unpadded: torch.Tensor | None = None
    w2_scale_unpadded: torch.Tensor | None = None


def reslice_ep_to_tp(
    owner_packs, rank: int, world: int, intermediate: int
) -> TpMoEWeights:
    """Convert EP canonical owner packs into this rank's 32-col aligned TP slice [i0, i1)."""
    i0, i1 = tp_split(intermediate, world)[rank]
    i_real = i1 - i0
    i_pad = ((i_real + 63) // 64) * 64
    w13s, s13s, w2s_pad, s2s_pad = [], [], [], []
    w2s_raw, s2s_raw = [], []
    for w13, s13, w2, s2 in owner_packs:
        w13, s13 = w13.view(torch.uint8), s13.view(torch.uint8)
        w2, s2 = w2.view(torch.uint8), s2.view(torch.uint8)
        rows = torch.cat(
            [torch.arange(i0, i1), torch.arange(intermediate + i0, intermediate + i1)]
        ).to(w13.device)
        w13s.append(w13[:, rows])
        s13s.append(s13[:, rows])
        w2_sl = w2[:, :, i0 // 2 : i1 // 2]
        s2_sl = s2[:, :, i0 // 32 : i1 // 32]
        w2s_raw.append(w2_sl)
        s2s_raw.append(s2_sl)
        if i_pad > i_real:
            w2_sl_p = torch.nn.functional.pad(
                w2_sl, (0, (i_pad - i_real) // 2), value=0
            )
            s2_sl_p = torch.nn.functional.pad(
                s2_sl, (0, (i_pad - i_real) // 32), value=127
            )
        else:
            w2_sl_p, s2_sl_p = w2_sl, s2_sl
        w2s_pad.append(w2_sl_p)
        s2s_pad.append(s2_sl_p)

    w13_cat = torch.cat(w13s)
    s13_cat = torch.cat(s13s)
    w2_cat = torch.cat(w2s_pad)
    s2_cat = torch.cat(s2s_pad)
    perm = gate_up_interleave_index(i_real).to(w13_cat.device)

    w2_raw_buf = pad_weight_buffer(torch.cat(w2s_raw)) if i_pad > i_real else None
    s2_raw_buf = (
        pad_weight_buffer(pack_scales(torch.cat(s2s_raw).contiguous()))
        if i_pad > i_real
        else None
    )

    return TpMoEWeights(
        w13=pad_weight_buffer(w13_cat[:, perm]),
        w2=pad_weight_buffer(w2_cat),
        w13_scale=pad_weight_buffer(pack_scales(s13_cat[:, perm].contiguous())),
        w2_scale=pad_weight_buffer(pack_scales(s2_cat.contiguous())),
        i0=i0,
        i1=i1,
        i_real=i_real,
        i_pad=i_pad,
        w2_unpadded=w2_raw_buf,
        w2_scale_unpadded=s2_raw_buf,
    )


def _align(val: int, align: int = 256) -> int:
    return (val + align - 1) // align * align


def buffer_layout_lsa(world: int, hidden: int, capacity: int) -> list[int]:
    """Symmetric buffer offsets for tp_moe_lsa: [total, pool, tok_flag, route, route_hdr, rs, rs_flag, ctr]."""
    rx_max = ((hidden + ((hidden // 32 + 15) & ~15)) + 15) & ~15
    sizes = [
        world * capacity * rx_max,
        world * capacity * 8,
        2 * world * capacity * 64,
        2 * world * 8,
        2 * world * capacity * hidden * 2,
        world * 4,
        (16 + 512 + 8) * 4,
    ]
    offs = [0]
    cur = 0
    for sz in sizes:
        cur = _align(cur, 256)
        offs.append(cur)
        cur += sz
    offs[0] = _align(cur, 4096)
    return offs


def buffer_layout_w4a8_lsa(
    world: int,
    hidden: int,
    capacity: int,
    top_k: int,
    *,
    num_experts: int = 256,
    min_blocks: int = 2,
) -> list[int]:
    """Symmetric buffer offsets for tp_moe_w4a8_lsa (matches tp_moe_w4a8_lsa_ext.cu Off enum)."""
    if num_experts <= 0:
        raise ValueError(f"num_experts must be > 0; got {num_experts}")
    mod = ext_w4a8_lsa(min_blocks)
    rx = int(mod.pool_row_bytes(hidden))
    ctr_ints = int(mod.ctr_ints())
    ll_route_stride = int(mod.ll_route_stride(capacity, top_k))
    ll_rs_cap = min(capacity, 16)
    ll_rs_words = max(hidden // 2, (hidden // 8) * 3)
    sizes = [
        capacity * hidden,  # kX
        capacity * (hidden // 32),  # kXSf
        capacity * top_k * 8,  # kTopkIdx
        capacity * top_k * 4,  # kTopkW
        world * capacity * rx,  # kPool
        num_experts * world * capacity * 8,  # kList: [E, W, TCAP] int2 (8B)
        world * capacity * 8,  # kShFlag
        2
        * world
        * (1 + capacity * (2 * top_k + 1))
        * 4,  # kRoute: valid_cnt + 2*K ints/tok
        2 * world * ll_route_stride * 8,  # kLlRoute
        world * 4,  # kRouteFlag
        2 * world * capacity * hidden * 2,  # kRs
        world * 4,  # kRsFlag
        ctr_ints * 4,  # kCtr
        world * capacity * hidden * 2,  # kAg
        world * 4,  # kAgFlag
        16,  # kLlX (disabled in p0424)
        2 * world * ll_rs_cap * ll_rs_words * 8,  # kLlRs
    ]
    offs = [0]
    cur = 0
    for sz in sizes:
        cur = _align(cur, 256)
        offs.append(cur)
        cur += max(256, sz)
    offs[0] = _align(cur, 4096)
    # Assert every region's required extent fits before the next region's offset (zero overlap)
    for idx, req_sz in enumerate(sizes):
        start = offs[idx + 1]
        end = offs[idx + 2] if (idx + 2) < len(offs) else offs[0]
        assert end - start >= req_sz, (
            f"W4A8 symmetric region {idx} undersized: [{start}, {end}) < {req_sz}"
        )
    return offs


def buffer_layout_hier_8g(world: int, hidden: int, capacity: int) -> dict[str, int]:
    """Pure-Python symmetric & P2P buffer byte layout matching tp_moe_hier_8g_ext.cu."""
    rx_max = ((hidden + ((hidden // 32 + 15) & ~15)) + 15) & ~15
    rs_q_row = hidden * 2

    def _take(cur: int, sz: int) -> tuple[int, int]:
        return cur, _align(cur + max(256, sz), 256)

    cur = 0
    route_in, cur = _take(cur, 2 * world * (1 + capacity) * 64)
    route_hdr, cur = _take(cur, 2 * world * 8)
    pool_in, cur = _take(cur, world * capacity * rx_max)
    tok_flag, cur = _take(cur, world * capacity * 8)
    rs_half_dir = world * capacity * rs_q_row
    rs_local, cur = _take(cur, 2 * rs_half_dir)
    rs_lsa_flag, cur = _take(cur, world * 4)
    rs_direct_tx, cur = _take(cur, 2 * rs_half_dir)
    sym_total = cur

    pcur = 0
    _, pcur = _take(pcur, 2 * (1 + capacity) * 64)
    _, pcur = _take(pcur, 2 * 8)
    _, pcur = _take(pcur, 2 * 16 * rx_max)
    _, pcur = _take(pcur, 2 * 8)
    _, pcur = _take(pcur, 2 * 16 * hidden * 2)
    _, pcur = _take(pcur, 2 * 4)
    _, pcur = _take(pcur, 1 << 20)
    p2p_total = pcur

    return {
        "sym_total_bytes": sym_total,
        "p2p_total_bytes": p2p_total,
        "route_in": route_in,
        "route_hdr": route_hdr,
        "pool_in": pool_in,
        "tok_flag": tok_flag,
        "rs_local": rs_local,
        "rs_lsa_flag": rs_lsa_flag,
        "rs_direct_tx": rs_direct_tx,
    }


def _hier_8g_scratch_bytes(
    world: int, num_experts: int, top_k: int, hidden: int, i_pad: int, capacity: int
) -> int:
    """Exact device scratch cudaMalloc bytes in tp_moe_hier_8g_ext.cu session_alloc()."""
    max_rows = world * capacity * top_k + num_experts * 64
    isw = inter_s_words(i_pad)
    map_bytes = (3 + 4 * 512 + 2 * (512 + 1) + 8 + 9) * 4
    ctr_bytes = (32 + 2 * 512) * 4
    return (
        (max_rows * i_pad + _PAD)
        + (max_rows * isw + 16384) * 4
        + max_rows * 16
        + world * capacity * top_k * 4
        + world * capacity * hidden * 4
        + world * capacity * (hidden // 128) * 4
        + 2 * map_bytes
        + ctr_bytes
        + world * capacity * hidden * 2
        + 64
        + 4
    )


def nccl_comm_ptr(group: Any) -> int:
    dist.barrier(group=group)
    backend = group._get_backend(torch.device("cuda"))
    ptr = int(backend._comm_ptr())
    assert ptr > 0, "Failed to retrieve valid NCCL comm pointer from ProcessGroup"
    return ptr


def probe_topology(
    group: Any,
    *,
    min_bar1_gbps: float = DEFAULT_BAR1_MIN_GBPS,
    do_bw_probe: bool = True,
    min_blocks: int = 2,
) -> TopologyInfo:
    """Collective-safe live probe of NCCL LSA domain, GDAKI GIN, and CUDA BAR1 P2P bandwidth.

    Does NOT fail when GIN is absent (e.g. Broadcom PEX 8G hosts without RDMA NICs).
    """
    rank = dist.get_rank(group)
    world = dist.get_world_size(group)
    dev_idx = int(torch.cuda.current_device())

    all_devs: list[int] = [0] * world
    dist.all_gather_object(all_devs, dev_idx, group=group)

    cptr = nccl_comm_ptr(group)
    probe_ext = ext_hier_8g(min_blocks)
    dev_t = torch.device("cuda", dev_idx)

    # Phase 1: rank-local query + collective agreement BEFORE any collective window registration
    q = probe_ext.probe_query_props(cptr, rank, world, dev_idx, all_devs)
    has_dev_api_loc = int(q[0])
    has_gin_loc = int(q[1])
    can_access_all_loc = int(q[3])

    pre = torch.tensor(
        [has_dev_api_loc, has_gin_loc, can_access_all_loc, 1 if do_bw_probe else 0],
        dtype=torch.int64,
        device=dev_t,
    )
    dist.all_reduce(pre, op=dist.ReduceOp.MIN, group=group)
    all_dev_api = bool(pre[0].item())
    has_gin = bool(pre[1].item())
    can_access_all = bool(pre[2].item())
    eff_bw_probe = bool(pre[3].item())

    lsa_mask = 1 << rank
    lsa_domain_size = 1
    bar1_min_gbps_loc = 0.0
    all_lsa_peers_loc = 1 if world <= 1 else 0

    measure_ok_loc = 1
    if all_dev_api:
        # Phase 2a: rank-local non-throwing allocation preflight + collective MIN(alloc_ok) agreement
        alloc_res = probe_ext.probe_window_alloc(
            cptr, rank, world, dev_idx, eff_bw_probe
        )
        probe_handle = int(alloc_res[0])
        alloc_ok_t = torch.tensor([int(alloc_res[1])], dtype=torch.int64, device=dev_t)
        dist.all_reduce(alloc_ok_t, op=dist.ReduceOp.MIN, group=group)
        if int(alloc_ok_t.item()) == 0:
            probe_ext.probe_window_close(probe_handle)
            dist.barrier(group=group)
            raise RuntimeError(
                "Collective topology probe aborted: symmetric window allocation failed on >=1 rank."
            )
        try:
            # Phase 2b: collective symmetric window registration (all ranks guaranteed allocated)
            dist.barrier(group=group)
            reg = probe_ext.probe_window_register(probe_handle)
            lsa_mask = int(reg[0])
            lsa_domain_size = int(reg[1])
            # Barrier BEFORE remote writes guarantees every peer's window is registered
            dist.barrier(group=group)
            # Non-throwing measure so every rank reaches the post-measure close barrier
            m = probe_ext.probe_window_measure(probe_handle)
            measure_ok_loc = int(m[0])
            all_lsa_peers_loc = int(m[1])
            bar1_min_gbps_loc = float(m[2]) / 1000.0
        finally:
            # Barrier AFTER remote writes guarantees NO peer frees its window while writes are in-flight
            dist.barrier(group=group)
            probe_ext.probe_window_close(probe_handle)
            dist.barrier(group=group)

    # Collective MIN agreement across all ranks so every rank chooses the exact same mode
    agg = torch.tensor(
        [
            lsa_domain_size,
            all_lsa_peers_loc,
            int(bar1_min_gbps_loc * 1000.0),
            measure_ok_loc,
        ],
        dtype=torch.int64,
        device=dev_t,
    )
    dist.all_reduce(agg, op=dist.ReduceOp.MIN, group=group)
    min_lsa_size = int(agg[0].item())
    all_lsa_peers = bool(agg[1].item())
    bar1_min_gbps = float(agg[2].item()) / 1000.0
    if int(agg[3].item()) == 0:
        bar1_min_gbps = 0.0
        all_lsa_peers = False

    # P1-4: never treat unmeasured BW (do_bw_probe=False) as verified fast 8G BAR1
    fast_8g_bar1 = (
        world == 8
        and min_lsa_size == 8
        and can_access_all
        and all_lsa_peers
        and eff_bw_probe
        and bar1_min_gbps >= min_bar1_gbps
    )
    selected_mode = select_tp_mode(
        world=world,
        lsa_mask=lsa_mask,
        lsa_domain_size=min_lsa_size,
        has_gin=has_gin,
        fast_8g_bar1=fast_8g_bar1,
        partner_p2p_enabled=False,
        bar1_min_gbps=bar1_min_gbps,
        mode_override="auto",
    )
    return TopologyInfo(
        world=world,
        rank=rank,
        lsa_mask=lsa_mask,
        lsa_domain_size=min_lsa_size,
        has_gin=has_gin,
        partner_p2p_enabled=False,
        selected_mode=selected_mode,
        fast_8g_bar1=fast_8g_bar1,
        bar1_min_gbps=bar1_min_gbps,
    )


class TpMoELayer:
    """Unified SM120 Fused-TP layer covering 4G LSA, 8G Direct BAR1, and 8G Hierarchical LSA+GIN."""

    def __init__(
        self,
        group: Any,
        *,
        num_experts: int,
        top_k: int,
        hidden: int,
        intermediate: int,
        capacity: int,
        weights: TpMoEWeights | None = None,
        device: torch.device | str | None = None,
        i_real: int | None = None,
        i_pad: int | None = None,
        return_codec: ReturnCodec | str | int = ReturnCodec.kLosslessBf16,
        swiglu_limit: float = 10.0,
        mode: str = "auto",
        prefer_w4a8_fastpath: bool = True,
        min_bar1_gbps: float = DEFAULT_BAR1_MIN_GBPS,
        probe_bar1_bw: bool = True,
        pf_bytes: int = 4 << 20,
        min_blocks: int = 2,
    ) -> None:
        self.group = group
        self.rank = dist.get_rank(group)
        self.world = dist.get_world_size(group)
        self.E = int(num_experts)
        self.K = int(top_k)
        self.H = int(hidden)
        self.I_full = int(intermediate)
        self.cap = int(capacity)
        if weights is not None:
            self.I_real = int(weights.i_real) if i_real is None else int(i_real)
            self.I_pad = int(weights.i_pad) if i_pad is None else int(i_pad)
            if int(weights.i_real) != self.I_real or int(weights.i_pad) != self.I_pad:
                raise ValueError(
                    f"Provided weights slice (i_real={weights.i_real}, i_pad={weights.i_pad}) "
                    f"does not match explicit (i_real={self.I_real}, i_pad={self.I_pad})."
                )
            dev = weights.w13.device if device is None else torch.device(device)
        else:
            i0_def, i1_def = tp_split(self.I_full, self.world)[self.rank]
            def_i_real = i1_def - i0_def
            self.I_real = def_i_real if i_real is None else int(i_real)
            self.I_pad = (
                (((self.I_real + 63) // 64) * 64) if i_pad is None else int(i_pad)
            )
            if device is None:
                dev = torch.device("cuda", int(torch.cuda.current_device()))
            else:
                dev = torch.device(device)
        if dev.type == "cuda" and dev.index is None:
            dev = torch.device("cuda", int(torch.cuda.current_device()))
        if self.I_real <= 0 or self.I_real % 32 != 0:
            raise ValueError(
                f"TpMoELayer requires i_real > 0 and i_real % 32 == 0; got i_real={self.I_real}"
            )
        if self.I_pad < self.I_real or self.I_pad % 64 != 0:
            raise ValueError(
                f"TpMoELayer requires i_pad >= i_real ({self.I_real}) and i_pad % 64 == 0; got i_pad={self.I_pad}"
            )
        self.device = dev
        self.w: TpMoEWeights | None = None
        self._w4a8_weights_ok = True
        self._any_rank_padded = self.I_pad > self.I_real
        if weights is not None:
            self.w = self._validate_weights(weights)
        self._sync_w4a8_weights_ok(self.w, sync_padded=True)
        self.return_codec = parse_return_codec(return_codec)
        self.limit = float(swiglu_limit)
        self.pf = int(pf_bytes)
        self.min_blocks = int(min_blocks)
        self.prefer_w4a8_fastpath = bool(prefer_w4a8_fastpath)
        local_sms = int(
            torch.cuda.get_device_properties(self.device).multi_processor_count
        )
        if self.world > 1 and dist.is_initialized():
            sms_t = torch.tensor([local_sms], dtype=torch.int64, device=self.device)
            dist.all_reduce(sms_t, op=dist.ReduceOp.MIN, group=self.group)
            self.grid_sms = int(sms_t.item())
        else:
            self.grid_sms = local_sms
        self.stamps: torch.Tensor | None = None
        self._t_sel_buf = torch.empty(1, dtype=torch.int64, device=self.device)
        self._empty_u8 = torch.empty(0, dtype=torch.uint8, device=self.device)
        self._empty_bf16 = torch.empty(0, dtype=torch.bfloat16, device=self.device)
        self._empty_i64 = torch.empty(0, dtype=torch.int64, device=self.device)
        self._empty_f32 = torch.empty(0, dtype=torch.float32, device=self.device)
        self._closed = False
        self._closing = False

        # Backend handles
        self._hier_handle: int | None = None
        self._hier_ext: Any = None
        self._hier_sym_bytes: int = 0
        self._lsa_hdl: Any = None
        self._lsa_buf: torch.Tensor | None = None
        self._w4a8_hdl: Any = None
        self._w4a8_buf: torch.Tensor | None = None

        # Step 1: Probe topology cleanly without failing on absent GIN
        probed = probe_topology(
            group,
            min_bar1_gbps=min_bar1_gbps,
            do_bw_probe=probe_bar1_bw,
            min_blocks=min_blocks,
        )
        selected = select_tp_mode(
            world=probed.world,
            lsa_mask=probed.lsa_mask,
            lsa_domain_size=probed.lsa_domain_size,
            has_gin=probed.has_gin,
            fast_8g_bar1=probed.fast_8g_bar1,
            partner_p2p_enabled=probed.partner_p2p_enabled,
            bar1_min_gbps=probed.bar1_min_gbps,
            mode_override=mode,
        )

        # Step 2: Initialize selected backend
        if selected in ("4g_lsa", "8g_direct_bar1"):
            if self.return_codec != ReturnCodec.kLosslessBf16:
                import warnings

                warnings.warn(
                    f"TpMoELayer mode={selected!r} supports only ReturnCodec.kLosslessBf16; "
                    f"clamping requested {self.return_codec.name} -> kLosslessBf16.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                self.return_codec = ReturnCodec.kLosslessBf16
            self._init_lsa_backend()
            if self.prefer_w4a8_fastpath:
                self._init_w4a8_lsa_backend()
            self._topo = TopologyInfo(
                world=self.world,
                rank=self.rank,
                lsa_mask=probed.lsa_mask,
                lsa_domain_size=probed.lsa_domain_size,
                has_gin=probed.has_gin,
                partner_p2p_enabled=False,
                selected_mode=selected,
                fast_8g_bar1=probed.fast_8g_bar1,
                partner_rank=-1,
                bar1_min_gbps=probed.bar1_min_gbps,
                partner_p2p_bw_gbps=0.0,
                return_codec=self.return_codec.name,
            )
        else:
            self._init_hier_8g_backend(
                probed=probed,
                requested_mode=mode,
                selected_mode=selected,
                min_bar1_gbps=min_bar1_gbps if probe_bar1_bw else 0.0,
            )

    def _init_lsa_backend(self) -> None:
        from torch.distributed._symmetric_memory import (
            enable_symm_mem_for_group,
            empty,
            rendezvous,
        )

        enable_symm_mem_for_group(self.group.group_name)
        self._lsa_offsets = buffer_layout_lsa(self.world, self.H, self.cap)
        self._lsa_buf = empty(
            self._lsa_offsets[0], dtype=torch.uint8, device=self.device
        )
        self._lsa_buf.zero_()
        self._lsa_hdl = rendezvous(self._lsa_buf, group=self.group)
        self._lsa_peer_ptrs = [int(p) for p in self._lsa_hdl.buffer_ptrs]

        max_rows = self.world * self.cap * self.K + self.E * 32
        self._inter = torch.zeros(
            max_rows * self.I_pad + _PAD, dtype=torch.uint8, device=self.device
        )
        self._inter_s = torch.zeros(
            max_rows * inter_s_words(self.I_pad) + _PAD // 4,
            dtype=torch.int32,
            device=self.device,
        )
        self._tmeta = torch.zeros(max_rows * 4, dtype=torch.int32, device=self.device)
        self._exp_tok = torch.zeros(
            self.world * self.cap * self.K, dtype=torch.int32, device=self.device
        )
        self._acc = torch.zeros(
            (self.world * self.cap, self.H), dtype=torch.float32, device=self.device
        )
        self._tokcnt = torch.zeros(
            (self.world * self.cap, self.H // 128),
            dtype=torch.int32,
            device=self.device,
        )
        mbytes = int(ext_lsa(self.min_blocks).map_bytes())
        self._gmap = torch.zeros(
            (mbytes + 3) // 4, dtype=torch.int32, device=self.device
        )
        self._f1rows = min(max_rows, 512)
        self._f1acc = torch.zeros(
            4 * self._f1rows * 2 * self.I_real, dtype=torch.float32, device=self.device
        )
        self._f1cnt = torch.zeros(
            (self._f1rows // 8) * (2 * self.I_real // 64),
            dtype=torch.int32,
            device=self.device,
        )
        torch.cuda.synchronize(self.device)
        dist.barrier(group=self.group)

    def _init_w4a8_lsa_backend(self) -> None:
        from torch.distributed._symmetric_memory import (
            enable_symm_mem_for_group,
            empty,
            rendezvous,
        )

        enable_symm_mem_for_group(self.group.group_name)
        mod = ext_w4a8_lsa(self.min_blocks)
        self._w4a8_offsets = buffer_layout_w4a8_lsa(
            self.world,
            self.H,
            self.cap,
            self.K,
            num_experts=self.E,
            min_blocks=self.min_blocks,
        )
        self._w4a8_buf = empty(
            self._w4a8_offsets[0], dtype=torch.uint8, device=self.device
        )
        self._w4a8_buf.zero_()
        self._w4a8_hdl = rendezvous(self._w4a8_buf, group=self.group)
        self._w4a8_peer_ptrs = [int(p) for p in self._w4a8_hdl.buffer_ptrs]

        self._w4a8_part = torch.empty(0, dtype=torch.float32, device=self.device)
        gmap_b = int(mod.gmap_bytes())
        self._w4a8_gmap = torch.zeros(
            (gmap_b + 3) // 4, dtype=torch.int32, device=self.device
        )
        self._w4a8_rep_tok = torch.zeros(
            self.world * self.cap * self.K, dtype=torch.int32, device=self.device
        )
        self._w4a8_rep_nvalid = torch.zeros(
            self.world * self.cap, dtype=torch.int32, device=self.device
        )
        grid_keys = [(8, 1), (8, 2), (16, 1), (16, 2), (32, 1), (32, 2)]
        local_grids = [
            int(mod.grid(w_k, nb_k, self.device.index)) for w_k, nb_k in grid_keys
        ]
        if self.world > 1 and dist.is_initialized():
            grid_t = torch.tensor(local_grids, dtype=torch.int64, device=self.device)
            dist.all_reduce(grid_t, op=dist.ReduceOp.MIN, group=self.group)
            local_grids = [int(val) for val in grid_t.tolist()]
        self._w4a8_grid = dict(zip(grid_keys, local_grids, strict=True))
        torch.cuda.synchronize(self.device)
        dist.barrier(group=self.group)

    def _init_hier_8g_backend(
        self,
        *,
        probed: TopologyInfo,
        requested_mode: str,
        selected_mode: str,
        min_bar1_gbps: float,
    ) -> None:
        self._hier_ext = ext_hier_8g(self.min_blocks)
        cptr = nccl_comm_ptr(self.group)
        # P0-6: 2-phase retained allocation -> collective MIN(ok) -> register (ZERO TOCTOU!)
        ok_t = torch.empty(1, dtype=torch.int64, device=self.device)
        alloc_res = self._hier_ext.session_alloc(
            self.rank,
            self.world,
            self.device.index,
            self.E,
            self.H,
            self.I_real,
            self.I_pad,
            self.K,
            self.cap,
        )
        prov_id = int(alloc_res[0])
        alloc_ok = int(alloc_res[1])
        if self.world > 1 and dist.is_initialized():
            ok_t.fill_(alloc_ok)
            dist.all_reduce(ok_t, op=dist.ReduceOp.MIN, group=self.group)
            if int(ok_t.item()) == 0:
                self._hier_ext.destroy_session(prov_id)
                dist.barrier(group=self.group)
                raise RuntimeError(
                    "Collective TpMoELayer hier_8g creation aborted: retained sym alloc failed."
                )
        elif alloc_ok == 0:
            self._hier_ext.destroy_session(prov_id)
            raise RuntimeError("TpMoELayer hier_8g symmetric allocation failed.")
        force_direct_gin = selected_mode == "8g_gin_direct"
        dist.barrier(group=self.group)
        try:
            res = self._hier_ext.session_register(prov_id, cptr, force_direct_gin)
        except Exception:
            with contextlib.suppress(Exception):
                self._hier_ext.destroy_session(prov_id)
            raise
        dist.barrier(group=self.group)
        self._hier_handle = int(res[0])
        lsa_mask = int(res[2])
        self._hier_sym_bytes = int(res[3])
        partner_rank = int(res[4])
        lsa_domain_size = int(res[5])
        session_mode = int(res[6]) if len(res) > 6 else (1 if partner_rank < 0 else 0)

        if session_mode == 1 or partner_rank < 0:
            p2p_enabled = False
            p2p_bw_loc = 0.0
            partner_rank = -1
            selected = "8g_gin_direct"
        else:
            # Exchange IPC handle with dynamically resolved partner_rank (never blindly rank ^ 4)
            my_ipc = (
                int(self.device.index),
                bytes(self._hier_ext.get_p2p_handle(self._hier_handle)),
            )
            all_ipc: list[Any] = [None] * self.world
            dist.all_gather_object(all_ipc, my_ipc, group=self.group)
            p_dev, p_handle = all_ipc[partner_rank]

            if requested_mode.lower().strip() == "8g_hier_gin_only":
                p2p_ok_loc, p2p_bw_loc = 0, 0.0
            else:
                att = self._hier_ext.attach_partner_p2p(
                    self._hier_handle, p_dev, p_handle, float(min_bar1_gbps)
                )
                p2p_ok_loc = int(att[0])
                p2p_bw_loc = float(att[1]) / 1000.0

            # Collective MIN agreement across all 8 ranks so P2P usage is symmetric (zero deadlock risk)
            p2p_flag = torch.tensor([p2p_ok_loc], dtype=torch.int64, device=self.device)
            dist.all_reduce(p2p_flag, op=dist.ReduceOp.MIN, group=self.group)
            p2p_enabled = bool(p2p_flag.item())
            if not p2p_enabled and p2p_ok_loc:
                self._hier_ext.disable_partner_p2p(self._hier_handle)
            dist.barrier(group=self.group)

            selected = "8g_hier_lsa_gin" if p2p_enabled else "8g_hier_gin_only"
        self._topo = TopologyInfo(
            world=self.world,
            rank=self.rank,
            lsa_mask=lsa_mask,
            lsa_domain_size=lsa_domain_size,
            has_gin=True,
            partner_p2p_enabled=p2p_enabled,
            selected_mode=selected,
            fast_8g_bar1=probed.fast_8g_bar1,
            partner_rank=partner_rank,
            bar1_min_gbps=probed.bar1_min_gbps,
            partner_p2p_bw_gbps=p2p_bw_loc,
            return_codec=self.return_codec.name,
        )

    def topology_info(self) -> dict[str, Any]:
        """Return probed topology and selected execution mode as a structured dict."""
        return self._topo.to_dict()

    @property
    def bound_weights(self) -> TpMoEWeights | None:
        return self.w

    def _validate_weights(self, weights: TpMoEWeights | None) -> TpMoEWeights:
        if weights is None:
            raise ValueError(
                "TpMoELayer requires weights (pass weights=... to forward()/forward_bf16() "
                "or bind default weights via bind_weights())."
            )
        for attr in ("w13", "w2", "w13_scale", "w2_scale", "i_real", "i_pad"):
            if not hasattr(weights, attr):
                raise TypeError(
                    f"Expected TpMoEWeights with attribute {attr!r}; got {type(weights).__name__}"
                )
        w_i_real = int(weights.i_real)
        w_i_pad = int(weights.i_pad)
        if w_i_real != self.I_real or w_i_pad != self.I_pad:
            raise ValueError(
                f"TpMoEWeights slice mismatch: weights has (i_real={w_i_real}, i_pad={w_i_pad}), "
                f"but TpMoELayer workspace expects (I_real={self.I_real}, I_pad={self.I_pad})."
            )
        layer_dev = getattr(self, "device", None)
        if (
            layer_dev is not None
            and hasattr(weights.w13, "device")
            and weights.w13.device != layer_dev
        ):
            raise ValueError(
                f"TpMoEWeights device mismatch: weights.w13 is on {weights.w13.device}, "
                f"expected TpMoELayer device {layer_dev}."
            )
        return weights

    def _local_weights_support_w4a8_fastpath(self, w: TpMoEWeights | None) -> bool:
        return w is None or not (
            self.I_pad > self.I_real
            and (w.w2_unpadded is None or w.w2_scale_unpadded is None)
        )

    def _sync_w4a8_weights_ok(
        self, w: TpMoEWeights | None, *, sync_padded: bool = False
    ) -> None:
        local_ok = 1 if self._local_weights_support_w4a8_fastpath(w) else 0
        local_no_pad = 0 if self.I_pad > self.I_real else 1
        if self.world > 1 and dist.is_initialized():
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "TpMoELayer weight synchronization cannot run during CUDA graph capture."
                )
            if sync_padded:
                flags = torch.tensor(
                    [local_ok, local_no_pad], dtype=torch.int64, device=self.device
                )
                dist.all_reduce(flags, op=dist.ReduceOp.MIN, group=self.group)
                local_ok = int(flags[0].item())
                local_no_pad = int(flags[1].item())
            else:
                ok_t = torch.tensor([local_ok], dtype=torch.int64, device=self.device)
                dist.all_reduce(ok_t, op=dist.ReduceOp.MIN, group=self.group)
                local_ok = int(ok_t.item())
        self._w4a8_weights_ok = bool(local_ok)
        if sync_padded:
            self._any_rank_padded = not bool(local_no_pad)

    def bind_weights(self, weights: TpMoEWeights) -> TpMoEWeights:
        """Bind default TP weights to this pooled TpMoELayer workspace."""
        validated = self._validate_weights(weights)
        self.w = validated
        self._sync_w4a8_weights_ok(validated)
        return validated

    def _resolve_weights(self, weights: TpMoEWeights | None) -> TpMoEWeights:
        w = weights if weights is not None else getattr(self, "w", None)
        return self._validate_weights(w)

    def workspace_bytes(self) -> dict[str, int]:
        """Return exact allocated symmetric window, P2P, and scratch bytes for this TpMoELayer."""

        def _nbytes(t: Any) -> int:
            if isinstance(t, torch.Tensor):
                return int(t.numel()) * int(t.element_size())
            return 0

        lsa_sym = _nbytes(getattr(self, "_lsa_buf", None))
        lsa_scratch = sum(
            _nbytes(getattr(self, name, None))
            for name in (
                "_inter",
                "_inter_s",
                "_tmeta",
                "_exp_tok",
                "_acc",
                "_tokcnt",
                "_gmap",
                "_f1acc",
                "_f1cnt",
            )
        )
        w4a8_sym = _nbytes(getattr(self, "_w4a8_buf", None))
        w4a8_scratch = sum(
            _nbytes(getattr(self, name, None))
            for name in (
                "_w4a8_part",
                "_w4a8_gmap",
                "_w4a8_rep_tok",
                "_w4a8_rep_nvalid",
            )
        )
        hier_sym = 0
        hier_p2p = 0
        hier_scratch = 0
        if getattr(self, "_hier_handle", None) is not None:
            h_layout = buffer_layout_hier_8g(self.world, self.H, self.cap)
            recorded_sym = int(getattr(self, "_hier_sym_bytes", 0))
            hier_sym = recorded_sym if recorded_sym > 0 else h_layout["sym_total_bytes"]
            hier_p2p = h_layout["p2p_total_bytes"]
            hier_scratch = _hier_8g_scratch_bytes(
                self.world, self.E, self.K, self.H, self.I_pad, self.cap
            )

        sym_total = lsa_sym + w4a8_sym + hier_sym
        p2p_total = hier_p2p
        scratch_total = lsa_scratch + w4a8_scratch + hier_scratch
        return {
            "symmetric_bytes": sym_total,
            "p2p_bytes": p2p_total,
            "scratch_bytes": scratch_total,
            "total_bytes": sym_total + p2p_total + scratch_total,
            "lsa_sym_bytes": lsa_sym,
            "lsa_scratch_bytes": lsa_scratch,
            "w4a8_sym_bytes": w4a8_sym,
            "w4a8_scratch_bytes": w4a8_scratch,
            "hier_sym_bytes": hier_sym,
            "hier_p2p_bytes": hier_p2p,
            "hier_scratch_bytes": hier_scratch,
        }

    def _pick_lsa_schedule(
        self, t_sel: int, *, is_w4a8: bool = False
    ) -> tuple[int, int, int, int, int]:
        n_total = t_sel * self.world
        rows = n_total * self.K / self.E
        width = 8 if rows < 1.5 else (16 if rows < 16 else 32)
        req_tile_bytes = (self.H if is_w4a8 else (self.H // 2)) + (self.H // 32)
        while width < 32 and width * 256 * 4 < req_tile_bytes:
            width *= 2
        union = self.E * (1.0 - (1.0 - self.K / self.E) ** max(1, n_total))
        items_sp1 = union * (2 * self.I_real // 128)
        odd_tiles = (2 * self.I_real) % 128 != 0 or (2 * self.I_real) % 256 != 0
        sp1 = (
            2
            if (
                (2 * self.I_real) % 128 != 0
                or (odd_tiles and n_total <= 64)
                or items_sp1 < 3 * self.grid_sms
            )
            else 1
        )
        nb2_base = 2 if self.I_pad <= 1024 else 1
        nb2 = (
            1
            if (
                n_total <= 16
                and self.I_pad >= 512
                and self.I_pad % 128 == 0
                and sp1 == 1
            )
            else nb2_base
        )
        rbm = int(n_total >= 128)
        items = union * (2 * self.I_real // (128 // sp1))
        ksi = 1
        for ks in (1, 2, 4):
            if items * ks >= self.grid_sms or ks == 4:
                ksi = ks
                break
        while ksi > 1 and (self.H // (sp1 * ksi)) % 128 != 0:
            ksi //= 2
        return width, sp1, rbm, ksi, nb2

    def _pick_hier_schedule(
        self, t_sel: int, *, is_w4a8: bool = False
    ) -> tuple[int, int, int, int]:
        n_total = t_sel * self.world
        rows = n_total * self.K / self.E
        width = 8 if rows < 1.5 else (16 if rows < 16 else 32)
        req_tile_bytes = (self.H if is_w4a8 else (self.H // 2)) + (self.H // 32)
        if width == 8 and req_tile_bytes > width * 1024:
            width = 16
        if width == 16 and req_tile_bytes > width * 1024:
            width = 32
        sp1 = 2 if ((2 * self.I_real) % 128 != 0 or n_total <= 64) else 1
        nb2 = 2
        rbm = int(n_total >= 128)
        return width, nb2, sp1, rbm

    def _resolve_t_sel(self, T: int, tokens_bound: int | None) -> int:
        if tokens_bound is not None:
            return int(tokens_bound)
        if self.world > 1 and dist.is_initialized():
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "TpMoELayer requires explicit tokens_bound during CUDA graph capture "
                    "when world > 1 so all ranks agree on backend/schedule selection."
                )
            self._t_sel_buf.fill_(T)
            dist.all_reduce(self._t_sel_buf, op=dist.ReduceOp.MAX, group=self.group)
            return int(self._t_sel_buf.item())
        return T

    def _use_w4a8_fastpath(
        self, ad: ActDtype, t_sel: int, *, weights: TpMoEWeights | None = None
    ) -> bool:
        if not (
            self._w4a8_buf is not None
            and ad == ActDtype.kFP8
            and self.prefer_w4a8_fastpath
            and t_sel <= 32
        ):
            return False
        if weights is None:
            return bool(self._w4a8_weights_ok)
        if self.world > 1 and (
            getattr(self, "_any_rank_padded", False)
            or (self.I_full % (self.world * 64) != 0)
        ):
            return False
        return self._local_weights_support_w4a8_fastpath(weights)

    def _launch_w4a8_lsa(
        self,
        out: torch.Tensor,
        x_in: torch.Tensor,
        x_sf_in: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_w: torch.Tensor,
        T: int,
        t_sel: int,
        codec: ReturnCodec,
        grid: int,
        ll_rs_max_t: int = -1,
        weights: TpMoEWeights | None = None,
    ) -> torch.Tensor:
        w = self._resolve_weights(weights)
        width, sp1, rbm, ksi, nb2 = self._pick_lsa_schedule(t_sel, is_w4a8=True)
        if width == 8 and (self.H + self.H // 32) > 8192:
            width = 16
        if self.I_pad > self.I_real and (
            w.w2_unpadded is None or w.w2_scale_unpadded is None
        ):
            raise ValueError(
                f"W4A8 LSA fastpath requires unpadded w2/w2_scale when I_pad={self.I_pad} > I_real={self.I_real}."
            )
        eff_grid = int(grid) if grid > 0 else self._w4a8_grid[(width, nb2)]
        w2_buf = w.w2_unpadded if w.w2_unpadded is not None else w.w2
        s2_buf = w.w2_scale_unpadded if w.w2_scale_unpadded is not None else w.w2_scale
        ext_w4a8_lsa(self.min_blocks).forward(
            out,
            self._w4a8_buf,
            self._w4a8_peer_ptrs,
            self.rank,
            self._w4a8_offsets[:18],
            w.w13,
            w2_buf,
            w.w13_scale,
            s2_buf,
            self._inter,
            self._inter_s,
            self._tmeta,
            self._acc,
            self._w4a8_part,
            self._tokcnt,
            self._w4a8_gmap,
            self._w4a8_rep_tok,
            self._w4a8_rep_nvalid,
            [self.E, self.K, self.H, self.I_real, self.cap],
            T,
            self.limit,
            width,
            0 if self.stamps is None else self.stamps.data_ptr(),
            self.pf,
            eff_grid,
            nb2,
            sp1,
            rbm,
            0,
            ksi,
            self._f1acc,
            self._f1cnt,
            self._f1rows,
            0,
            0,
            x_in,
            x_sf_in,
            topk_ids.to(torch.int64).contiguous(),
            topk_w.float().contiguous(),
            self._empty_u8,
            self._empty_u8,
            self._empty_u8,
            self._empty_u8,
            self._empty_u8,
            self._empty_u8,
            0,
            0,
            0.0,
            int(ll_rs_max_t),
            int(codec),
        )
        return out

    def forward(
        self,
        x_act: torch.Tensor,
        x_sf: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_w: torch.Tensor,
        out: torch.Tensor | None = None,
        *,
        act_dtype: str | int | ActDtype = ActDtype.kMXFP4,
        return_codec: ReturnCodec | str | int | None = None,
        tokens_bound: int | None = None,
        grid: int = 0,
        weights: TpMoEWeights | None = None,
    ) -> torch.Tensor:
        if self._closed or self._closing:
            raise RuntimeError("TpMoELayer is closed or closing")
        w = self._resolve_weights(weights)
        T = int(topk_ids.shape[0])
        t_sel = self._resolve_t_sel(T, tokens_bound)
        ad = parse_act_dtype(act_dtype)
        codec = (
            self.return_codec
            if return_codec is None
            else parse_return_codec(return_codec)
        )
        if out is None:
            out = torch.empty((T, self.H), dtype=torch.bfloat16, device=self.device)

        if self._hier_handle is not None:
            width, nb2, sp1, rbm = self._pick_hier_schedule(
                t_sel, is_w4a8=(ad == ActDtype.kFP8)
            )
            self._hier_ext.launch_forward(
                self._hier_handle,
                out,
                x_act.view(torch.uint8).contiguous(),
                x_sf.view(torch.uint8).contiguous(),
                self._empty_bf16,
                topk_ids.to(torch.int64).contiguous(),
                topk_w.float().contiguous(),
                w.w13,
                w.w2,
                w.w13_scale,
                w.w2_scale,
                T,
                int(ad),
                int(codec),
                self.limit,
                width,
                nb2,
                sp1,
                rbm,
                self.pf,
                0 if self.stamps is None else self.stamps.data_ptr(),
                grid,
            )
            return out

        if self._use_w4a8_fastpath(ad, t_sel, weights=weights):
            if T > 0:
                if x_act.numel() == 0 or x_sf.numel() == 0:
                    raise ValueError(
                        f"Non-empty x_act and x_sf required for T={T} > 0."
                    )
                if x_act.dtype not in (torch.uint8, torch.float8_e4m3fn):
                    raise TypeError(
                        f"W4A8 TP expects uint8 or float8_e4m3fn x_act; got {x_act.dtype}"
                    )
                if x_sf.dtype not in (torch.uint8, torch.float8_e8m0fnu):
                    raise TypeError(
                        f"W4A8 TP expects uint8 or float8_e8m0fnu x_sf; got {x_sf.dtype}"
                    )
            x_u8 = x_act.view(torch.uint8).contiguous() if T > 0 else self._empty_u8
            xsf_u8 = x_sf.view(torch.uint8).contiguous() if T > 0 else self._empty_u8
            return self._launch_w4a8_lsa(
                out, x_u8, xsf_u8, topk_ids, topk_w, T, t_sel, codec, grid, weights=w
            )

        width, sp1, rbm, ksi, nb2 = self._pick_lsa_schedule(
            t_sel, is_w4a8=(ad == ActDtype.kFP8)
        )
        ext_lsa(self.min_blocks).forward(
            out,
            self._lsa_buf,
            self._lsa_peer_ptrs,
            self.rank,
            self._lsa_offsets,
            x_act.view(torch.uint8).contiguous(),
            x_sf.view(torch.uint8).contiguous(),
            self._empty_bf16,
            topk_ids.to(torch.int64).contiguous(),
            topk_w.float().contiguous(),
            w.w13,
            w.w2,
            w.w13_scale,
            w.w2_scale,
            self._inter,
            self._inter_s,
            self._tmeta,
            self._exp_tok,
            self._acc,
            self._tokcnt,
            self._gmap,
            [self.E, self.K, self.H, self.I_real, self.cap, self.I_pad],
            T,
            int(ad),
            int(codec),
            self.limit,
            width,
            0 if self.stamps is None else self.stamps.data_ptr(),
            self.pf,
            grid,
            nb2,
            sp1,
            rbm,
            0,
            ksi,
            self._f1acc,
            self._f1cnt,
            self._f1rows,
        )
        return out

    def forward_bf16(
        self,
        x_bf16: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_w: torch.Tensor,
        out: torch.Tensor | None = None,
        *,
        act_dtype: str | int | ActDtype = ActDtype.kMXFP4,
        return_codec: ReturnCodec | str | int | None = None,
        tokens_bound: int | None = None,
        grid: int = 0,
        weights: TpMoEWeights | None = None,
    ) -> torch.Tensor:
        """Single-launch fused BF16 -> MXFP4/MXFP8 input quantization + TP MoE."""
        if self._closed or self._closing:
            raise RuntimeError("TpMoELayer is closed or closing")
        w = self._resolve_weights(weights)
        T = int(x_bf16.shape[0])
        t_sel = self._resolve_t_sel(T, tokens_bound)
        ad = parse_act_dtype(act_dtype)
        codec = (
            self.return_codec
            if return_codec is None
            else parse_return_codec(return_codec)
        )
        if out is None:
            out = torch.empty((T, self.H), dtype=torch.bfloat16, device=self.device)

        if self._hier_handle is not None:
            width, nb2, sp1, rbm = self._pick_hier_schedule(
                t_sel, is_w4a8=(ad == ActDtype.kFP8)
            )
            self._hier_ext.launch_forward(
                self._hier_handle,
                out,
                self._empty_u8,
                self._empty_u8,
                x_bf16.contiguous(),
                topk_ids.to(torch.int64).contiguous(),
                topk_w.float().contiguous(),
                w.w13,
                w.w2,
                w.w13_scale,
                w.w2_scale,
                T,
                int(ad),
                int(codec),
                self.limit,
                width,
                nb2,
                sp1,
                rbm,
                self.pf,
                0 if self.stamps is None else self.stamps.data_ptr(),
                grid,
            )
            return out

        if self._use_w4a8_fastpath(ad, t_sel, weights=weights):
            x_c = x_bf16.contiguous() if T > 0 else self._empty_bf16
            return self._launch_w4a8_lsa(
                out,
                x_c,
                self._empty_u8,
                topk_ids,
                topk_w,
                T,
                t_sel,
                codec,
                grid,
                weights=w,
            )

        width, sp1, rbm, ksi, nb2 = self._pick_lsa_schedule(
            t_sel, is_w4a8=(ad == ActDtype.kFP8)
        )
        ext_lsa(self.min_blocks).forward(
            out,
            self._lsa_buf,
            self._lsa_peer_ptrs,
            self.rank,
            self._lsa_offsets,
            self._empty_u8,
            self._empty_u8,
            x_bf16.contiguous(),
            topk_ids.to(torch.int64).contiguous(),
            topk_w.float().contiguous(),
            w.w13,
            w.w2,
            w.w13_scale,
            w.w2_scale,
            self._inter,
            self._inter_s,
            self._tmeta,
            self._exp_tok,
            self._acc,
            self._tokcnt,
            self._gmap,
            [self.E, self.K, self.H, self.I_real, self.cap, self.I_pad],
            T,
            int(ad),
            int(codec),
            self.limit,
            width,
            0 if self.stamps is None else self.stamps.data_ptr(),
            self.pf,
            grid,
            nb2,
            sp1,
            rbm,
            0,
            ksi,
            self._f1acc,
            self._f1cnt,
            self._f1rows,
        )
        return out

    def status(self) -> tuple[int, int, int]:
        if self._hier_handle is not None:
            res = list(self._hier_ext.session_status(self._hier_handle))
            return int(res[0]), int(res[1]), int(res[2])
        epoch = 0
        err_code = 0
        err_count = 0
        if self._lsa_buf is not None:
            off = self._lsa_offsets[7]
            ctr = self._lsa_buf[off : off + 16 * 4].view(torch.int32)
            epoch = max(epoch, int(ctr[5].item()))
            if int(ctr[2].item()) != 0:
                err_code = int(ctr[2].item())
            err_count += int(ctr[3].item())
        if self._w4a8_buf is not None:
            off = self._w4a8_offsets[
                13
            ]  # kCtr in tp_moe_w4a8_lsa: kCtrErr=3, kCtrEpoch=5, kCtrErrCount=9
            ctr = self._w4a8_buf[off : off + 16 * 4].view(torch.int32)
            epoch = max(epoch, int(ctr[5].item()))
            if int(ctr[3].item()) != 0:
                err_code = int(ctr[3].item())
            err_count += int(ctr[9].item())
        return epoch, err_code, err_count

    def error(self) -> int:
        return self.status()[1]

    def reset(self) -> None:
        """Clear sticky LSA fault state and scratch accumulators after collective epoch check."""
        if self._closed or self._closing:
            raise RuntimeError("TpMoELayer is closed or closing")
        if torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
        lsa_ep = 0
        w4a8_ep = 0
        if self._lsa_buf is not None:
            off = self._lsa_offsets[7]
            ctr = self._lsa_buf[off : off + 16 * 4].view(torch.int32)
            lsa_ep = int(ctr[5].item())
        if self._w4a8_buf is not None:
            off = self._w4a8_offsets[13]
            ctr = self._w4a8_buf[off : off + 16 * 4].view(torch.int32)
            w4a8_ep = int(ctr[5].item())
        if self.world > 1 and dist.is_initialized():
            my_eps = (lsa_ep, w4a8_ep)
            all_eps: list[tuple[int, int] | None] = [None] * self.world
            dist.all_gather_object(all_eps, my_eps, group=self.group)
            if len({ep for ep in all_eps if ep is not None}) != 1:
                raise RuntimeError(
                    f"TpMoELayer cannot reset safely after epoch divergence across ranks "
                    f"(epochs={all_eps}); call destroy() and recreate the layer."
                )
        for attr in ("_acc", "_tokcnt", "_f1cnt", "_gmap", "_w4a8_gmap"):
            buf = getattr(self, attr, None)
            if isinstance(buf, torch.Tensor):
                buf.zero_()
        if self._lsa_buf is not None:
            off = self._lsa_offsets[7]
            ctr = self._lsa_buf[off : off + 16 * 4].view(torch.int32)
            ctr[2] = 0
            ctr[3] = 0
        if self._w4a8_buf is not None:
            off = self._w4a8_offsets[13]
            ctr = self._w4a8_buf[off : off + 16 * 4].view(torch.int32)
            ctr[3] = 0
            ctr[9] = 0
        if torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
        if self.world > 1 and dist.is_initialized():
            dist.barrier(group=self.group)

    def destroy(self) -> None:
        if self._closed:
            return
        self._closing = True
        if torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
        if self._hier_handle is not None:
            torch.cuda.synchronize(self.device)
            if dist.is_initialized():
                dist.barrier(group=self.group)
            # Phase 1: close all imported peer IPC handles & collectively check status BEFORE freeing p2p_local
            close_ok = int(self._hier_ext.disable_partner_p2p(self._hier_handle))
            if dist.is_initialized():
                ok_t = torch.tensor([close_ok], dtype=torch.int64, device=self.device)
                dist.all_reduce(ok_t, op=dist.ReduceOp.MIN, group=self.group)
                dist.barrier(group=self.group)
                if int(ok_t.item()) == 0:
                    raise RuntimeError(
                        "Two-phase IPC teardown failed: cudaIpcCloseMemHandle failed on >=1 rank."
                    )
            # Phase 2: destroy sessions & free local allocations
            self._hier_ext.destroy_session(self._hier_handle)
            self._hier_handle = None
            self._hier_sym_bytes = 0
            if dist.is_initialized():
                dist.barrier(group=self.group)
        if (
            self._lsa_hdl is not None or self._w4a8_hdl is not None
        ) and dist.is_initialized():
            dist.barrier(group=self.group)
        self._lsa_hdl = None
        self._lsa_buf = None
        self._w4a8_hdl = None
        self._w4a8_buf = None
        for attr in (
            "_inter",
            "_inter_s",
            "_tmeta",
            "_exp_tok",
            "_acc",
            "_tokcnt",
            "_gmap",
            "_f1acc",
            "_f1cnt",
            "_w4a8_part",
            "_w4a8_gmap",
            "_w4a8_rep_tok",
            "_w4a8_rep_nvalid",
        ):
            if hasattr(self, attr):
                setattr(self, attr, None)
        self._closed = True
        self._closing = False


Sm120FusedTpMoELayer = TpMoELayer
