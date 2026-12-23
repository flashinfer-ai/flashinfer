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
"""Runtime session and collective topology resolver for SM120 unified Fused-EP.

Supports W4A4 (MXFP4 x MXFP4) and software-unpacked W4A8 (MXFP4 x MXFP8 SW unpack)
across 4-GPU PCIe LSA, 8-GPU direct BAR1 P2P, 8-GPU dual-socket 4+4 LSA + GDAKI GIN,
and 8-GPU 1:1 NIC GDAKI GIN topologies.

Safety contracts:
  - ReturnCodec defaults to ``ReturnCodec.LOSSLESS_AUTO`` (strictly BF16 or INT8;
    FP6 is never enabled unless both ``allow_lossy_return=True`` and
    ``return_codec=ReturnCodec.LOSSY_FP6_E2M3`` are explicitly supplied).
  - W4A8 uses software-unpacked software FP8->FP4 unpacking (``fp8_unpack_mode=0``).
  - Peer-context-free symmetric-window BAR1 bandwidth probing with collective
    all-gather topology resolution across all EP ranks.
"""

from __future__ import annotations

import contextlib
import functools
import os
from dataclasses import dataclass
from enum import IntEnum
from typing import Any

import torch
import torch.distributed as dist


ACT_MXFP4 = 0
ACT_FP8 = 1

DEFAULT_FAST_BAR1_THRESHOLD_GBPS = 15.0


@dataclass
class EpWeights:
    """Packed per-rank physical weights for ``UnifiedFusedEpLayer`` (SM120 Fused-EP).

    Supports both un-replicated EP (``el_phys == E // world``, ``expert_remap=None``) and
    EPLB-replicated placements (``el_phys >= E // world``, ``expert_remap=int32[E]``).
    """

    w1_fp4: torch.Tensor
    w2_fp4: torch.Tensor
    w1_sfb: torch.Tensor
    w2_sfb: torch.Tensor
    scale_layout: int = 1
    expert_remap: torch.Tensor | None = None
    eplb_R: int = 0
    el_phys: int | None = None
    num_logical_experts: int | None = None
    generation: int = 0

    def __post_init__(self) -> None:
        self.scale_layout = int(self.scale_layout)
        if self.scale_layout not in (0, 1):
            raise ValueError(
                f"Unsupported scale_layout={self.scale_layout}; expected 0 or 1"
            )
        self.eplb_R = int(self.eplb_R)
        if self.eplb_R < 0:
            raise ValueError(f"eplb_R must be >= 0; got {self.eplb_R}")
        if self.expert_remap is not None:
            if not isinstance(self.expert_remap, torch.Tensor):
                raise TypeError(
                    f"expert_remap must be a torch.Tensor; got {type(self.expert_remap).__name__}"
                )
            if self.expert_remap.numel() == 0:
                raise ValueError(
                    "Empty expert_remap tensor is disallowed (pass None for identity placement)"
                )
            if (
                self.expert_remap.dtype != torch.int32
                or not self.expert_remap.is_contiguous()
            ):
                raise ValueError(
                    f"expert_remap must be contiguous int32; got dtype={self.expert_remap.dtype}, "
                    f"contiguous={self.expert_remap.is_contiguous()}"
                )
        if self.eplb_R > 0 and self.expert_remap is None:
            raise ValueError(
                f"EpWeights with eplb_R={self.eplb_R} > 0 requires a matching int32 expert_remap tensor."
            )
        if (
            self.el_phys is None
            and hasattr(self.w1_fp4, "shape")
            and len(self.w1_fp4.shape) >= 1
        ):
            self.el_phys = int(self.w1_fp4.shape[0])
        elif self.el_phys is not None:
            self.el_phys = int(self.el_phys)
        if self.num_logical_experts is not None:
            self.num_logical_experts = int(self.num_logical_experts)
        elif self.expert_remap is not None and hasattr(self.expert_remap, "numel"):
            self.num_logical_experts = int(self.expert_remap.numel())
        self.generation = int(self.generation)

    @classmethod
    def from_cake(
        cls,
        tw: Any,
        *,
        scale_layout: int = 1,
        expert_remap: torch.Tensor | None = None,
        eplb_R: int = 0,
        num_experts: int | None = None,
        hidden_size: int | None = None,
        intermediate_size: int | None = None,
    ) -> "EpWeights":
        """Wrap and normalize a FlashInfer / Cake ``TransformedCakeMegaWeights`` object.

        Normalizes Cake's 2D ``uint32`` scale vectors ``[(E+1)*words//16, 16]`` (which include an
        appended shared/filler expert segment) into clean expert-major ``[E, words]`` ``int32``
        views so both native launches and EPLB physical-slot slicing/packing are exact.
        """
        sl = int(scale_layout)
        if sl != 1:
            raise ValueError(
                "EpWeights.from_cake() only supports scale_layout=1 (Cake swizzled K-block-major layout); "
                f"got scale_layout={sl}"
            )
        w1 = tw.w1_fp4.contiguous()
        w2 = tw.w2_fp4.contiguous()
        s1_raw = tw.w1_sfb.contiguous()
        s2_raw = tw.w2_sfb.contiguous()

        E = int(
            num_experts
            if num_experts is not None
            else getattr(tw, "local_experts", w1.shape[0])
        )
        H = int(
            hidden_size
            if hidden_size is not None
            else getattr(tw, "hidden_size", int(w1.shape[-1]) * 2)
        )
        I = int(
            intermediate_size
            if intermediate_size is not None
            else getattr(tw, "intermediate_size", int(w2.shape[-1]) * 2)
        )

        def _normalize_cake_scales(
            s: torch.Tensor, words_per_expert: int, name: str
        ) -> torch.Tensor:
            if s.dtype not in (torch.uint32, torch.int32):
                if s.ndim >= 2 and int(s.shape[0]) == E:
                    return s
                raise TypeError(
                    f"Expected Cake uint32/int32 scale tensor for {name}, got {s.dtype}"
                )
            s_i32 = s.view(torch.int32)
            n_words = int(s_i32.numel())
            if n_words == (E + 1) * words_per_expert:
                return s_i32.reshape(E + 1, words_per_expert)[:E].contiguous()
            if n_words == E * words_per_expert:
                return s_i32.reshape(E, words_per_expert).contiguous()
            raise ValueError(
                f"Unexpected Cake {name} storage: numel={n_words} uint32 words; "
                f"expected E*words={E * words_per_expert} or (E+1)*words={(E + 1) * words_per_expert} "
                f"(E={E}, H={H}, I={I})"
            )

        w1s_words = (H // 128) * (2 * I)
        w2s_words = (I // 128) * H
        if (
            w1s_words > 0
            and w2s_words > 0
            and s1_raw.dtype in (torch.uint32, torch.int32)
        ):
            s1 = _normalize_cake_scales(s1_raw, w1s_words, "w1_sfb")
            s2 = _normalize_cake_scales(s2_raw, w2s_words, "w2_sfb")
        else:
            s1, s2 = s1_raw, s2_raw

        return cls(
            w1_fp4=w1,
            w2_fp4=w2,
            w1_sfb=s1,
            w2_sfb=s2,
            scale_layout=1,
            expert_remap=expert_remap,
            eplb_R=int(eplb_R),
            el_phys=E,
        )

    @classmethod
    def coerce(
        cls,
        weights: "EpWeights | tuple[Any, Any, Any, Any] | Any",
        *,
        scale_layout: int | None = None,
        expert_remap: torch.Tensor | None = None,
        eplb_R: int | None = None,
    ) -> "EpWeights":
        """Normalize an ``EpWeights`` (even across module import aliases), 4-tuple, or Cake pack."""
        if isinstance(weights, (tuple, list)) and len(weights) == 4:
            return cls(
                w1_fp4=weights[0],
                w2_fp4=weights[1],
                w1_sfb=weights[2],
                w2_sfb=weights[3],
                scale_layout=1 if scale_layout is None else int(scale_layout),
                expert_remap=expert_remap,
                eplb_R=0 if eplb_R is None else int(eplb_R),
            )
        if all(
            hasattr(weights, attr) for attr in ("w1_fp4", "w2_fp4", "w1_sfb", "w2_sfb")
        ):
            has_epw_meta = any(
                hasattr(weights, attr)
                for attr in ("scale_layout", "expert_remap", "eplb_R", "el_phys")
            )
            if isinstance(weights, cls) or has_epw_meta:
                base_sl = int(getattr(weights, "scale_layout", 1))
                base_rm = getattr(weights, "expert_remap", None)
                base_r = int(getattr(weights, "eplb_R", 0))
                base_el = getattr(weights, "el_phys", None)
                base_nle = getattr(weights, "num_logical_experts", None)
                base_gen = int(getattr(weights, "generation", 0))
                if scale_layout is not None and int(scale_layout) != base_sl:
                    raise ValueError(
                        f"Cannot override an existing EpWeights pack's scale_layout ({base_sl} vs {int(scale_layout)})."
                    )
                if expert_remap is not None and expert_remap is not base_rm:
                    raise ValueError(
                        "Cannot override an existing EpWeights pack's expert_remap independently."
                    )
                if eplb_R is not None and int(eplb_R) != base_r:
                    raise ValueError(
                        f"Cannot override an existing EpWeights pack's eplb_R ({base_r} vs {int(eplb_R)})."
                    )
                w_obj: Any = weights
                return cls(
                    w1_fp4=w_obj.w1_fp4,
                    w2_fp4=w_obj.w2_fp4,
                    w1_sfb=w_obj.w1_sfb,
                    w2_sfb=w_obj.w2_sfb,
                    scale_layout=base_sl,
                    expert_remap=base_rm,
                    eplb_R=base_r,
                    el_phys=base_el,
                    num_logical_experts=base_nle,
                    generation=base_gen,
                )
            return cls.from_cake(
                weights,
                scale_layout=1 if scale_layout is None else int(scale_layout),
                expert_remap=expert_remap,
                eplb_R=0 if eplb_R is None else int(eplb_R),
            )
        raise TypeError(
            "Expected EpWeights, 4-tuple (w1_fp4, w2_fp4, w1_sfb, w2_sfb), or object with "
            "w1_fp4/w2_fp4/w1_sfb/w2_sfb attributes; "
            f"got {type(weights).__name__}"
        )

    def as_tuple(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return (self.w1_fp4, self.w2_fp4, self.w1_sfb, self.w2_sfb)


class ReturnCodec(IntEnum):
    """Strong-typed return codec contract for SM120 MoE kernels."""

    LOSSLESS_AUTO = -1
    LOSSLESS_BF16 = 0
    LOSSLESS_INT8 = 1
    LOSSY_FP6_E2M3 = 2

    # C++-style aliases
    kLosslessAuto = -1
    kLosslessBf16 = 0
    kLosslessInt8 = 1
    kLossyFp6E2M3 = 2


def parse_return_codec(
    return_codec: ReturnCodec | str | int | None,
    *,
    allow_lossy_return: bool = False,
) -> ReturnCodec:
    if return_codec is None:
        parsed = ReturnCodec.LOSSLESS_AUTO
    elif isinstance(return_codec, ReturnCodec):
        parsed = return_codec
    elif isinstance(return_codec, int):
        try:
            parsed = ReturnCodec(return_codec)
        except ValueError as exc:
            raise ValueError(
                f"Invalid return_codec={return_codec!r}; expected one of "
                f"LOSSLESS_AUTO(-1), LOSSLESS_BF16(0), LOSSLESS_INT8(1), LOSSY_FP6_E2M3(2)"
            ) from exc
    elif isinstance(return_codec, str):
        key = return_codec.lower().strip()
        aliases = {
            "auto": ReturnCodec.LOSSLESS_AUTO,
            "lossless": ReturnCodec.LOSSLESS_AUTO,
            "lossless_auto": ReturnCodec.LOSSLESS_AUTO,
            "klosslessauto": ReturnCodec.LOSSLESS_AUTO,
            "bf16": ReturnCodec.LOSSLESS_BF16,
            "lossless_bf16": ReturnCodec.LOSSLESS_BF16,
            "klosslessbf16": ReturnCodec.LOSSLESS_BF16,
            "int8": ReturnCodec.LOSSLESS_INT8,
            "lossless_int8": ReturnCodec.LOSSLESS_INT8,
            "klosslessint8": ReturnCodec.LOSSLESS_INT8,
            "fp6": ReturnCodec.LOSSY_FP6_E2M3,
            "fp6_e2m3": ReturnCodec.LOSSY_FP6_E2M3,
            "lossy_fp6_e2m3": ReturnCodec.LOSSY_FP6_E2M3,
            "klossyfp6e2m3": ReturnCodec.LOSSY_FP6_E2M3,
        }
        if key not in aliases:
            raise ValueError(f"Unknown return_codec={return_codec!r}")
        parsed = aliases[key]
    else:
        raise TypeError(f"Unsupported return_codec type: {type(return_codec).__name__}")

    if parsed == ReturnCodec.LOSSY_FP6_E2M3 and not allow_lossy_return:
        raise ValueError(
            "ReturnCodec.LOSSY_FP6_E2M3 requires explicit allow_lossy_return=True opt-in"
        )
    return parsed


def _parse_act_dtype(act_dtype: str | int) -> int:
    if isinstance(act_dtype, int):
        if act_dtype not in (0, 1):
            raise ValueError(f"Invalid act_dtype={act_dtype!r}; expected 0 or 1")
        return act_dtype
    s = act_dtype.lower().strip()
    if s in ("mxfp4", "w4a4", "fp4"):
        return ACT_MXFP4
    if s in ("fp8", "mxfp8", "w4a8", "e4m3"):
        return ACT_FP8
    raise ValueError(f"Unknown act_dtype={act_dtype!r}")


def get_fast_bar1_threshold_gbps() -> float:
    raw = os.environ.get("FLASHINFER_SM120_FUSED_EP_FAST_BAR1_GBPS", "").strip()
    if raw:
        try:
            val = float(raw)
            if val > 0.0:
                return val
        except ValueError:
            pass
    return DEFAULT_FAST_BAR1_THRESHOLD_GBPS


@functools.cache
def load_fused_ep_ext(
    use_fast_math: bool = True,
    enable_fp8_hw_unpack: bool = False,
) -> Any:
    """Build and load the TVM-FFI SM120 Fused-EP JIT module."""
    from flashinfer.jit.megamoe_sm120_fused_ep import (
        gen_megamoe_sm120_fused_ep_module,
    )

    return gen_megamoe_sm120_fused_ep_module(
        use_fast_math=use_fast_math,
        enable_fp8_hw_unpack=enable_fp8_hw_unpack,
    ).build_and_load()


def nccl_comm_ptr(group: Any) -> int:
    dist.barrier(group=group)
    backend = group._get_backend(torch.device("cuda"))
    ptr = int(backend._comm_ptr())
    assert ptr > 0, "ProcessGroupNCCL returned null _comm_ptr()"
    return ptr


def classify_topology(
    world: int,
    rank: int,
    lsa_mask: int,
    n_gin_ctx: int,
    cross_socket_bar1_gbps: float = 0.0,
    *,
    fast_bar1_thresh_gbps: float | None = None,
) -> dict[str, Any]:
    """Classify runtime GPU interconnect topology into canonical transport tiers."""
    thresh = (
        get_fast_bar1_threshold_gbps()
        if fast_bar1_thresh_gbps is None
        else float(fast_bar1_thresh_gbps)
    )
    valid_bits = (1 << world) - 1
    self_bit = 1 << rank
    lsa_u = (int(lsa_mask) & valid_bits) | self_bit
    all_rem = valid_bits & ~self_bit
    lsa_domain_size = lsa_u.bit_count()
    n_gin = max(0, int(n_gin_ctx))
    has_gin = n_gin > 0
    bw = (
        float(cross_socket_bar1_gbps)
        if (cross_socket_bar1_gbps and cross_socket_bar1_gbps > 0.0)
        else 0.0
    )

    all_lsa = (lsa_u & all_rem) == all_rem
    fast_8g_bar1 = (world >= 8) and all_lsa and (bw >= thresh)

    if world <= 1 or world < 8 and all_lsa:
        selected = "all_lsa_bar1"
        def_gmask = 0
        def_pg = -1
    elif world >= 8 and fast_8g_bar1:
        selected = "all_lsa_bar1"
        def_gmask = 0
        def_pg = 9
    elif has_gin:
        eff_lsa = lsa_u
        if world == 8 and all_lsa and not fast_8g_bar1:
            sock_mask = 0x0F if rank < 4 else 0xF0
            eff_lsa &= sock_mask
        remote_lsa = all_rem & eff_lsa
        if remote_lsa != 0:
            selected = "hybrid_lsa_gin"
            def_gmask = all_rem & ~eff_lsa
            def_pg = -1
        else:
            selected = "all_gin"
            def_gmask = all_rem
            def_pg = -1
    else:
        selected = "unsupported"
        def_gmask = 0
        def_pg = -1

    return {
        "world": int(world),
        "rank": int(rank),
        "lsa_mask": int(lsa_u),
        "lsa_domain_size": int(lsa_domain_size),
        "has_gin": bool(has_gin),
        "n_gin_ctx": int(n_gin),
        "cross_socket_bar1_gbps": float(bw),
        "fast_8g_bar1": bool(fast_8g_bar1),
        "selected_transport": selected,
        "default_gin_mask": int(def_gmask),
        "default_p2p_gate": int(def_pg),
    }


def resolve_collective_topology(
    rank_topos: list[dict[str, Any]],
    *,
    rank: int,
    fast_bar1_thresh_gbps: float | None = None,
) -> dict[str, Any]:
    """Derive a rank-consistent collective topology decision across all EP ranks."""
    thresh = (
        get_fast_bar1_threshold_gbps()
        if fast_bar1_thresh_gbps is None
        else float(fast_bar1_thresh_gbps)
    )
    local = rank_topos[rank]
    world = int(local["world"])
    all_ranks_full_lsa = all(int(t["lsa_domain_size"]) == world for t in rank_topos)
    all_ranks_has_gin = all(bool(t["has_gin"]) for t in rank_topos)
    min_gin_ctx = (
        min(int(t["n_gin_ctx"]) for t in rank_topos) if all_ranks_has_gin else 0
    )

    bws = [max(0.0, float(t["cross_socket_bar1_gbps"])) for t in rank_topos]
    collective_bw = float(min(bws)) if (bws and all_ranks_full_lsa) else 0.0

    # If any rank does not see full LSA, do not classify as full-LSA on any rank.
    eff_local_lsa_mask = int(local["lsa_mask"])
    if not all_ranks_full_lsa and int(local["lsa_domain_size"]) == world and world >= 8:
        sock_mask = 0x0F if rank < 4 else 0xF0
        eff_local_lsa_mask &= sock_mask

    resolved = classify_topology(
        world=world,
        rank=rank,
        lsa_mask=eff_local_lsa_mask,
        n_gin_ctx=min_gin_ctx,
        cross_socket_bar1_gbps=collective_bw,
        fast_bar1_thresh_gbps=thresh,
    )
    # Preserve the true local lsa_mask / lsa_domain_size in metadata while keeping collective decision
    resolved["lsa_mask"] = int(local["lsa_mask"])
    resolved["lsa_domain_size"] = int(local["lsa_domain_size"])
    if (
        not all_ranks_full_lsa
        and resolved["selected_transport"] == "all_lsa_bar1"
        and world > 1
    ):
        if all_ranks_has_gin:
            eff_lsa = int(local["lsa_mask"])
            if world == 8 and int(local["lsa_domain_size"]) == world:
                sock_mask = 0x0F if rank < 4 else 0xF0
                eff_lsa &= sock_mask
            all_rem = ((1 << world) - 1) & ~(1 << rank)
            if (all_rem & eff_lsa) != 0:
                resolved["selected_transport"] = "hybrid_lsa_gin"
                resolved["default_gin_mask"] = all_rem & ~eff_lsa
            else:
                resolved["selected_transport"] = "all_gin"
                resolved["default_gin_mask"] = all_rem
            resolved["fast_8g_bar1"] = False
            resolved["default_p2p_gate"] = -1
        else:
            resolved["selected_transport"] = "unsupported"
            resolved["fast_8g_bar1"] = False
            resolved["default_gin_mask"] = 0
            resolved["default_p2p_gate"] = -1
    return resolved


def format_unsupported_topology_error(
    topo: dict[str, Any], fast_bar1_thresh_gbps: float
) -> str:
    world = topo["world"]
    rank = topo["rank"]
    dom = topo["lsa_domain_size"]
    lsa_mask = topo["lsa_mask"]
    has_gin = topo["has_gin"]
    n_gin_ctx = topo["n_gin_ctx"]
    bw = topo["cross_socket_bar1_gbps"]
    reason = (
        f"world ({world}) exceeds LSA P2P domain size ({dom}) and GDAKI GIN is unavailable (NCCL_GIN_TYPE_NONE)."
        if world > dom
        else f"cross-socket BAR1 P2P bandwidth ({bw:.2f} GB/s) is below the fast 8G PEX threshold ({fast_bar1_thresh_gbps:.1f} GB/s) and GDAKI GIN is unavailable."
    )
    return (
        f"Unsupported sm120_fused_ep topology on rank={rank} "
        f"(world={world}, lsa_domain_size={dom}, lsa_mask=0x{lsa_mask:x}, "
        f"has_gin={has_gin}, n_gin_ctx={n_gin_ctx}, cross_socket_bar1_gbps={bw:.2f} GB/s): "
        f"{reason} This node lacks both fast 8G PCIe BAR1 P2P and GDAKI GIN. "
        f"Actionable fix: limit EP to a single P2P domain (e.g., world<={max(1, dom)}, such as 4G single-socket) "
        f"or enable host-proxy / standard NCCL all-to-all fallback."
    )


VALID_TRANSPORTS = (
    "auto",
    "all_gin",
    "all_lsa",
    "all_lsa_bar1",
    "pxb_lsa_else_gin",
    "lsa_where_reachable",
    "socket_lsa_else_gin",
    "hybrid_lsa_gin",
)


def resolve_gin_mask(
    mode: str,
    rank: int,
    world: int,
    lsa_mask: int,
    tokens_bound: int | None = None,
    act_dtype: int = 0,
    hidden: int = 0,
    skew_mode: str = "auto",
    sm_count: int = 0,
    el: int = 0,
    *,
    fast_8g_bar1: bool | None = None,
    has_gin: bool = True,
    selected_transport: str | None = None,
) -> int:
    all_remote = ((1 << world) - 1) & ~(1 << rank)
    if mode == "auto":
        if world <= 1:
            return 0
        if selected_transport == "all_lsa_bar1":
            return 0
        if selected_transport == "all_gin":
            return all_remote
        if selected_transport == "unsupported":
            raise RuntimeError(
                "Cannot resolve transport='auto' on an unsupported topology "
                "(neither fast full-world BAR1 P2P nor GDAKI GIN available)."
            )

        all_lsa = (lsa_mask & all_remote) == all_remote
        if world < 8 and all_lsa:
            return 0  # single-socket all-LSA (e.g. 2G/4G) -> kHasGin=false
        if (
            world >= 8
            and all_lsa
            and (fast_8g_bar1 is True or (fast_8g_bar1 is None and not has_gin))
        ):
            return 0  # verified fast 8G Broadcom PEX direct BAR1 -> kHasGin=false

        if not has_gin:
            raise RuntimeError(
                f"transport='auto' requires GDAKI GIN on world={world} without fast full-world BAR1 P2P "
                f"(lsa_mask=0x{lsa_mask:x}, fast_8g_bar1={fast_8g_bar1})."
            )

        # On 8G without verified fast cross-socket BAR1, restrict auto LSA usage to intra-socket peers
        # so slow cross-SYS P2P (e.g. 0.8 GB/s 7-hop CX8aaS) is never selected automatically.
        eff_lsa_mask = lsa_mask
        if world == 8 and all_lsa and fast_8g_bar1 is False:
            sock_mask = 0x0F if rank < 4 else 0xF0
            eff_lsa_mask = lsa_mask & sock_mask
        if (eff_lsa_mask & all_remote) == 0:
            return all_remote

        if tokens_bound is not None and tokens_bound <= 4:
            return all_remote  # tiny-B dual-socket: pure GIN avoids sys-fence overhead
        pxb_peer = rank ^ 1
        pxb_mask = (
            (all_remote & ~(1 << pxb_peer))
            if (pxb_peer < world and ((eff_lsa_mask >> pxb_peer) & 1))
            else all_remote
        )
        if sm_count > 0 and sm_count <= 128 and tokens_bound is not None:
            if tokens_bound >= 1024:
                if hidden <= 4096:
                    return pxb_mask
                return all_remote
            if tokens_bound >= 512:
                if act_dtype == 1 and hidden >= 6144:
                    return all_remote
                return pxb_mask
            if tokens_bound >= 256:
                return pxb_mask
        if tokens_bound is not None:
            if tokens_bound >= 2048:
                if act_dtype == 1 or skew_mode == "skewed" or hidden >= 6144:
                    return all_remote
                return all_remote & ~eff_lsa_mask
            if tokens_bound >= 1024:
                if skew_mode == "skewed" or (act_dtype == 1 and hidden >= 6144):
                    return all_remote
                return all_remote & ~eff_lsa_mask
            if tokens_bound >= 512:
                if act_dtype == 1 and (skew_mode == "skewed" or hidden >= 6144):
                    return all_remote
                return all_remote & ~eff_lsa_mask
        return all_remote & ~eff_lsa_mask  # hybrid intra-socket LSA + cross-socket GIN

    if mode == "all_gin":
        return all_remote
    if mode in ("all_lsa", "all_lsa_bar1"):
        return 0
    if mode == "pxb_lsa_else_gin":
        pxb_peer = rank ^ 1
        if pxb_peer < world and ((lsa_mask >> pxb_peer) & 1):
            return all_remote & ~(1 << pxb_peer)
        return all_remote
    if mode == "lsa_where_reachable":
        return all_remote & ~lsa_mask
    if mode in ("socket_lsa_else_gin", "hybrid_lsa_gin"):
        if world == 8 and ((lsa_mask & all_remote) == all_remote):
            sock_mask = 0x0F if rank < 4 else 0xF0
            return all_remote & ~(lsa_mask & sock_mask)
        return all_remote & ~lsa_mask
    raise ValueError(
        f"Unknown transport={mode!r}; expected one of 'auto', 'all_gin', 'all_lsa', 'all_lsa_bar1', "
        f"'pxb_lsa_else_gin', 'lsa_where_reachable', 'socket_lsa_else_gin', 'hybrid_lsa_gin'"
    )


def resolve_p2p_gate(
    p2p_gate: int | None,
    *,
    transport_mode: str,
    gin_mask: int,
    fast_8g_bar1: bool,
    default_p2p_gate: int,
) -> int:
    """Resolve effective p2p_gate, respecting explicit overrides and auto 8G pg9 guard."""
    if p2p_gate is not None and int(p2p_gate) != -2:
        return int(p2p_gate)
    if "".strip():
        return -2
    if transport_mode == "auto" or (gin_mask == 0 and fast_8g_bar1):
        return int(default_p2p_gate)
    return -2


class UnifiedFusedEpLayer:
    """Persistent SM120 Single-Pipeline Fused-EP session (W4A4 + W4A8, generalized topology)."""

    def __init__(
        self,
        *,
        group: Any,
        num_experts: int,
        hidden: int,
        intermediate: int,
        top_k: int,
        capacity: int = 1024,
        support_w4a8: bool = True,
        transport: str = "auto",
        k_sub: int = 8,
        lag: int = 2,
        skew_cpi: int = 2,
        ret_batch: int = 32,
        comm_per_gin: int = 2,
        comm_per_lsa: int = 2,
        swiglu_limit: float = 0.0,
        routed_scale: float = 1.0,
        fold_mode: str = "auto",
        skew_mode: str = "auto",
        fused_bf16_large: bool = True,
        zero_barrier: bool | str = "auto",
        return_codec: ReturnCodec | str | int = ReturnCodec.LOSSLESS_AUTO,
        allow_lossy_return: bool = False,
        weights: EpWeights | tuple[Any, Any, Any, Any] | None = None,
        num_logical_experts: int | None = None,
        verbose_build: bool = False,
        use_fast_math: bool = True,
    ) -> None:
        if fold_mode not in ("auto", "on", "off"):
            raise ValueError(
                f"Unknown fold_mode={fold_mode!r}; expected 'auto', 'on', or 'off'"
            )
        if skew_mode not in ("auto", "balanced", "skewed"):
            raise ValueError(
                f"Unknown skew_mode={skew_mode!r}; expected 'auto', 'balanced', or 'skewed'"
            )
        if zero_barrier not in ("auto", True, False):
            raise ValueError(
                f"Unknown zero_barrier={zero_barrier!r}; expected 'auto', True, or False"
            )
        if transport not in VALID_TRANSPORTS:
            raise ValueError(
                f"Unknown transport={transport!r}; expected one of {VALID_TRANSPORTS}"
            )
        coerced_weights: EpWeights | None = (
            EpWeights.coerce(weights) if weights is not None else None
        )

        self.default_return_codec = parse_return_codec(
            return_codec, allow_lossy_return=allow_lossy_return
        )
        self.default_allow_lossy_return = bool(allow_lossy_return)

        rank = dist.get_rank(group)
        world = dist.get_world_size(group)
        assert num_experts % world == 0
        el = num_experts // world
        eff_ksub = k_sub if (el >= k_sub and el % k_sub == 0) else 1

        self.group = group
        self.rank = rank
        self.world = world
        self.E = num_experts
        self.EL = el
        self.H = hidden
        self.I = intermediate
        self.topk = top_k
        self.cap = capacity
        self.support_w4a8 = bool(support_w4a8)
        self.k_sub = eff_ksub
        self.lag = lag
        self.skew_cpi = skew_cpi
        self.ret_batch = ret_batch
        self.comm_per_gin = comm_per_gin
        self.comm_per_lsa = comm_per_lsa
        self.swiglu_limit = float(swiglu_limit)
        self.routed_scale = float(routed_scale)
        self.fold_mode = fold_mode
        self.skew_mode = skew_mode
        self.fused_bf16_large = bool(fused_bf16_large)
        self.zero_barrier = zero_barrier
        self._gin_used = False
        self.device = torch.device("cuda", torch.cuda.current_device())

        self.num_logical_experts = (
            int(num_logical_experts)
            if num_logical_experts is not None
            else (
                int(getattr(coerced_weights, "num_logical_experts", 0) or 0)
                or int(num_experts)
            )
        )
        if world > 1 and dist.is_initialized():
            my_pre_cfg = (
                self.E,
                self.num_logical_experts,
                self.H,
                self.I,
                self.topk,
                self.cap,
                self.support_w4a8,
                os.environ.get("FLASHINFER_SM120_FUSED_EP_DISABLE_GIN", ""),
                "",
                get_fast_bar1_threshold_gbps(),
            )
            all_pre_cfgs: list[tuple | None] = [None] * world
            dist.all_gather_object(all_pre_cfgs, my_pre_cfg, group=group)
            if not all(c == my_pre_cfg for c in all_pre_cfgs):
                raise RuntimeError(
                    f"Mismatched UnifiedFusedEpLayer config/env across ranks: {all_pre_cfgs}"
                )

        self.ext = load_fused_ep_ext(use_fast_math=use_fast_math)
        cptr = nccl_comm_ptr(group)
        # P0-6: 2-phase retained allocation -> collective MIN(ok) -> register (ZERO TOCTOU!)
        ok_t = torch.empty(1, dtype=torch.int64, device=self.device)
        alloc_res = self.ext.session_alloc(
            rank,
            world,
            self.device.index,
            num_experts,
            hidden,
            intermediate,
            top_k,
            capacity,
            1 if support_w4a8 else 0,
            self.num_logical_experts,
        )
        prov_handle = int(alloc_res[0])
        alloc_ok = int(alloc_res[1])
        if world > 1 and dist.is_initialized():
            ok_t.fill_(alloc_ok)
            dist.all_reduce(ok_t, op=dist.ReduceOp.MIN, group=group)
            if int(ok_t.item()) == 0:
                self.ext.destroy_session(prov_handle)
                dist.barrier(group=group)
                raise RuntimeError(
                    "Collective UnifiedFusedEpLayer creation aborted: retained symmetric/workspace "
                    f"allocation failed on >=1 rank (E={num_experts}, H={hidden}, I={intermediate}, cap={capacity})."
                )
        elif alloc_ok == 0:
            self.ext.destroy_session(prov_handle)
            raise RuntimeError(
                "UnifiedFusedEpLayer symmetric/workspace allocation failed."
            )
        dist.barrier(group=group)
        try:
            res = self.ext.session_register(prov_handle, cptr, False)
        except Exception:
            with contextlib.suppress(Exception):
                self.ext.destroy_session(prov_handle)
            raise
        dist.barrier(group=group)
        self.handle = int(res[0])
        self.sm_count = int(res[1])
        self.n_gin_ctx = int(res[2])
        self.lsa_mask = int(res[3])
        self.sym_bytes = int(res[4])
        self._closed = False

        local_topo = dict(self.ext.session_topology(self.handle))
        fast_bar1_thresh = get_fast_bar1_threshold_gbps()

        if world > 1 and dist.is_initialized():
            all_sms: list[int | None] = [None] * world
            dist.all_gather_object(all_sms, int(self.sm_count), group=group)
            self.sm_count = min(int(x) for x in all_sms if x is not None)
            my_cfg = (
                self.E,
                self.H,
                self.I,
                self.topk,
                self.cap,
                self.support_w4a8,
                self.sym_bytes,
            )
            all_cfgs: list[tuple | None] = [None] * world
            dist.all_gather_object(all_cfgs, my_cfg, group=group)
            if not all(c == my_cfg for c in all_cfgs):
                self.destroy()
                raise RuntimeError(
                    f"Mismatched UnifiedFusedEpLayer sym_bytes across ranks: {all_cfgs}"
                )

            all_topos: list[dict[str, Any] | None] = [None] * world
            dist.all_gather_object(all_topos, local_topo, group=group)
            resolved_topo = resolve_collective_topology(
                [t for t in all_topos if t is not None],
                rank=rank,
                fast_bar1_thresh_gbps=fast_bar1_thresh,
            )
            self.ext.set_resolved_topology(
                self.handle,
                float(resolved_topo["cross_socket_bar1_gbps"]),
                bool(resolved_topo["fast_8g_bar1"]),
                str(resolved_topo["selected_transport"]),
                int(resolved_topo["default_gin_mask"]),
                int(resolved_topo["default_p2p_gate"]),
            )
        else:
            resolved_topo = local_topo

        self.lsa_domain_size = int(resolved_topo["lsa_domain_size"])
        self.has_gin = bool(resolved_topo["has_gin"])
        self.n_gin_ctx = int(resolved_topo["n_gin_ctx"])
        self.cross_socket_bar1_gbps = float(resolved_topo["cross_socket_bar1_gbps"])
        self.fast_8g_bar1 = bool(resolved_topo["fast_8g_bar1"])
        self.selected_transport = str(resolved_topo["selected_transport"])
        self.default_gin_mask = int(resolved_topo["default_gin_mask"])
        self.default_p2p_gate = int(resolved_topo["default_p2p_gate"])

        if self.selected_transport == "unsupported":
            err_msg = format_unsupported_topology_error(resolved_topo, fast_bar1_thresh)
            self.destroy()
            raise RuntimeError(err_msg)

        self.transport = transport
        self.gin_mask = resolve_gin_mask(
            transport,
            rank,
            world,
            self.lsa_mask,
            fast_8g_bar1=self.fast_8g_bar1,
            has_gin=self.has_gin,
            selected_transport=self.selected_transport,
        )
        self._bound_weights: EpWeights | None = coerced_weights

    @property
    def bound_weights(self) -> EpWeights | None:
        return self._bound_weights

    def bind_weights(
        self,
        w1_fp4_or_pack: EpWeights | tuple[Any, Any, Any, Any] | torch.Tensor | Any,
        w2_fp4: torch.Tensor | None = None,
        w1_sfb: torch.Tensor | None = None,
        w2_sfb: torch.Tensor | None = None,
        *,
        scale_layout: int | None = None,
        expert_remap: torch.Tensor | None = None,
        eplb_R: int | None = None,
    ) -> EpWeights:
        """Bind default physical EP weights (and optional EPLB expert_remap) to this layer."""
        if w2_fp4 is not None or w1_sfb is not None or w2_sfb is not None:
            if w2_fp4 is None or w1_sfb is None or w2_sfb is None:
                raise ValueError(
                    "bind_weights requires all 4 tensors (w1_fp4, w2_fp4, w1_sfb, w2_sfb)."
                )
            pack = EpWeights(
                w1_fp4=w1_fp4_or_pack,
                w2_fp4=w2_fp4,
                w1_sfb=w1_sfb,
                w2_sfb=w2_sfb,
                scale_layout=1 if scale_layout is None else int(scale_layout),
                expert_remap=expert_remap,
                eplb_R=0 if eplb_R is None else int(eplb_R),
            )
        else:
            pack = EpWeights.coerce(
                w1_fp4_or_pack,
                scale_layout=scale_layout,
                expert_remap=expert_remap,
                eplb_R=eplb_R,
            )
        self._bound_weights = pack
        return pack

    def _resolve_weights_and_remap(
        self,
        w1_fp4: torch.Tensor | None,
        w2_fp4: torch.Tensor | None,
        w1_sfb: torch.Tensor | None,
        w2_sfb: torch.Tensor | None,
        scale_layout: int | None,
        expert_remap: torch.Tensor | None,
    ) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, torch.Tensor | None
    ]:
        provided = [
            w1_fp4 is not None,
            w2_fp4 is not None,
            w1_sfb is not None,
            w2_sfb is not None,
        ]
        needs_remap = (self.num_logical_experts != self.E) or (
            self._bound_weights is not None
            and self._bound_weights.expert_remap is not None
        )
        if all(provided):
            bw = self._bound_weights
            same_as_bound = (
                bw is not None
                and w1_fp4 is bw.w1_fp4
                and w2_fp4 is bw.w2_fp4
                and w1_sfb is bw.w1_sfb
                and w2_sfb is bw.w2_sfb
            )
            if scale_layout is None:
                sl = bw.scale_layout if same_as_bound else 1
            else:
                sl = int(scale_layout)
                if same_as_bound and sl != bw.scale_layout:
                    raise ValueError(
                        f"Cannot override bound physical weight tensors' scale_layout ({bw.scale_layout} vs {sl})."
                    )
            if sl not in (0, 1):
                raise ValueError(f"Unsupported scale_layout={sl}; expected 0 or 1")
            eff_remap = expert_remap
            if (
                same_as_bound
                and eff_remap is not None
                and eff_remap is not bw.expert_remap
            ):
                raise ValueError(
                    "Cannot override bound physical weight tensors with an unrelated expert_remap."
                )
            if eff_remap is None and needs_remap:
                raise ValueError(
                    "Physical EP session uses padded/EPLB placement "
                    f"(logical_E={self.num_logical_experts}, physical_E={self.E}); "
                    "explicit raw weight tensors MUST be accompanied by their matching expert_remap."
                )
            if (
                eff_remap is not None
                and int(eff_remap.numel()) != self.num_logical_experts
            ):
                raise ValueError(
                    f"Invalid expert_remap length {int(eff_remap.numel())} != logical_E={self.num_logical_experts}."
                )
            return w1_fp4, w2_fp4, w1_sfb, w2_sfb, sl, eff_remap  # type: ignore[return-value]
        if any(provided):
            raise ValueError(
                "Partial EP weights provided: pass all four (w1_fp4, w2_fp4, w1_sfb, w2_sfb) "
                "or omit all four to use weights bound via bind_weights()."
            )
        if self._bound_weights is None:
            raise ValueError(
                "UnifiedFusedEpLayer requires (w1_fp4, w2_fp4, w1_sfb, w2_sfb) either passed to "
                "forward()/forward_bf16() or pre-bound via bind_weights()."
            )
        bw = self._bound_weights
        if scale_layout is not None and int(scale_layout) != bw.scale_layout:
            raise ValueError(
                f"Cannot override bound EpWeights scale_layout ({bw.scale_layout} vs {int(scale_layout)})."
            )
        if expert_remap is not None and expert_remap is not bw.expert_remap:
            raise ValueError(
                "Cannot override bound EpWeights expert_remap independently (bind a new EpWeights placement instead)."
            )
        sl = bw.scale_layout
        remap = bw.expert_remap
        if needs_remap and remap is None:
            raise ValueError(
                f"Bound EP placement requires expert_remap (logical_E={self.num_logical_experts}, physical_E={self.E})."
            )
        if remap is not None and int(remap.numel()) != self.num_logical_experts:
            raise ValueError(
                f"Invalid expert_remap length {int(remap.numel())} != logical_E={self.num_logical_experts}."
            )
        return bw.w1_fp4, bw.w2_fp4, bw.w1_sfb, bw.w2_sfb, sl, remap

    def _resolve_collective_tokens_bound(
        self, local_T: int, tokens_bound: int | None, *, collective_agreed: bool = False
    ) -> int:
        """Ensure multi-rank native EP launches always use an agreed collective token bound (P0-4/P0-F)."""
        if collective_agreed:
            if tokens_bound is None:
                raise ValueError(
                    "collective_agreed=True requires explicit tokens_bound."
                )
            tb = int(tokens_bound)
            if local_T > tb:
                raise ValueError(
                    f"Local T={local_T} exceeds collective tokens_bound={tb}"
                )
            return tb
        if self.world > 1 and dist.is_initialized():
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "UnifiedFusedEpLayer during CUDA graph capture requires collective_agreed=True with explicit tokens_bound."
                )
            has_tb = 1 if tokens_bound is not None else 0
            tb_v = int(tokens_bound) if tokens_bound is not None else 0
            agg = torch.tensor(
                [local_T, has_tb, -has_tb, tb_v, -tb_v],
                dtype=torch.int64,
                device=self.device,
            )
            dist.all_reduce(agg, op=dist.ReduceOp.MAX, group=self.group)
            max_t = int(agg[0].item())
            if int(agg[1].item()) != -int(agg[2].item()):
                raise RuntimeError(
                    "Inconsistent tokens_bound presence across ranks (mixed explicit/None)."
                )
            if int(agg[1].item()) == 1:
                if int(agg[3].item()) != -int(agg[4].item()):
                    raise RuntimeError(
                        f"Inconsistent tokens_bound across ranks: max={int(agg[3].item())}, min={-int(agg[4].item())}"
                    )
                agreed = int(agg[3].item())
                if max_t > agreed:
                    raise RuntimeError(
                        f"Collective batch violation: max_T={max_t} > tokens_bound={agreed}"
                    )
                return agreed
            return max_t
        if tokens_bound is not None:
            tb = int(tokens_bound)
            if local_T > tb:
                raise ValueError(
                    f"Local T={local_T} exceeds collective tokens_bound={tb}"
                )
            return tb
        return int(local_T)

    def topology_info(self) -> dict[str, Any]:
        """Return structured one-time-probed topology metadata for this EP session."""
        return {
            "world": self.world,
            "rank": self.rank,
            "lsa_mask": self.lsa_mask,
            "lsa_domain_size": self.lsa_domain_size,
            "has_gin": self.has_gin,
            "n_gin_ctx": self.n_gin_ctx,
            "cross_socket_bar1_gbps": self.cross_socket_bar1_gbps,
            "fast_8g_bar1": self.fast_8g_bar1,
            "selected_transport": self.selected_transport,
            "default_gin_mask": self.default_gin_mask,
            "default_p2p_gate": self.default_p2p_gate,
        }

    def probe_peer_bar1_bw_gbps(
        self, peer: int, probe_bytes: int = 2 * 1024 * 1024
    ) -> float:
        """Measure one-shot direct BAR1 P2P write bandwidth (GB/s) to a given peer rank."""
        return float(
            self.ext.probe_peer_bar1_bw_gbps(self.handle, int(peer), int(probe_bytes))
        )

    @property
    def last_return_codec(self) -> ReturnCodec:
        info = dict(self.ext.session_topology(self.handle))
        return ReturnCodec(int(info["last_return_codec"]))

    def _effective_k_sub(self, gmask: int, k_sub: int | None) -> int:
        if k_sub is not None:
            return k_sub if (k_sub <= self.EL and self.EL % k_sub == 0) else 1
        if gmask == 0 and self.EL >= 16 and self.EL % 16 == 0:
            return 16
        return self.k_sub

    def _resolve_tile_and_comm(
        self,
        gmask: int,
        tile_mode: str,
        tokens_bound: int | None,
        act_dtype: int = 0,
        fold_mode: str = "auto",
        skew_mode: str = "auto",
        fp8_unpack_mode: int = 0,
    ) -> tuple[int, int, int]:
        """Return (tile_id, n_comm_lsa, pf0_bytes):
          tile_id=0: kLarge256 (M=256, 1 CTA/SM, LSA or GIN)
          tile_id=1: kSmall128 kMaxNH=4 (M=128, direct-reg, pure LSA)
          tile_id=2: kSmall128 kMaxNH=2 (M=128, compact small-B, pure LSA)
          tile_id=3: kMid64 kFold=true  (M=64, 3 CTA/SM, local_fold pre-reduce, pure LSA)
          tile_id=4: kMid64 kFold=false (M=64, 3 CTA/SM, zero-fold direct INT8 return, pure LSA)
          tile_id=5: kTma128 (M=128, TMA X-pool, LSA or GIN)
          tile_id=6/7: kMid128 (fold / nofold, pure LSA)
          tile_id=8: kFast160 (pure LSA)
          tile_id=9: kTma160 (M=160, TMA X-pool, LSA or GIN)
          tile_id=10: kTma256 (M=256, TMA X-pool, LSA or GIN)
        Always uses collective tokens_bound (never local T) so heterogeneous ranks stay in lockstep.
        """
        valid_tiles = (
            "auto",
            "large256",
            "mid64",
            "mid64_nofold",
            "mid128",
            "mid128_nofold",
            "small128",
            "tma128",
            "fast160",
            "tma160",
            "tma256",
        )
        if tile_mode not in valid_tiles:
            raise ValueError(
                f"Unknown tile_mode={tile_mode!r}; expected one of {valid_tiles}"
            )
        tid, nc, pf0 = self._resolve_tile_and_comm_raw(
            gmask, tile_mode, tokens_bound, act_dtype, fold_mode, skew_mode
        )
        # P1-A: Under strict W4A8 SW unpack (fp8_unpack_mode == 0), never auto-select HW-only tiles (8)!
        if act_dtype == 1 and fp8_unpack_mode == 0 and tid == 8:
            if tile_mode == "auto":
                if gmask != 0:
                    return (
                        (
                            10
                            if (tokens_bound is not None and tokens_bound >= 512)
                            else 9
                        ),
                        8,
                        0,
                    )
                if (
                    tokens_bound is not None
                    and tokens_bound >= 256
                    and (self.H % 256 == 0)
                    and (self.I % 256 == 0)
                ):
                    return 0, 3, 0
                return 9, 8, 0
            raise ValueError(
                f"tile_mode={tile_mode!r} (tile_id={tid}) uses HW 16U4 unpack on W4A8 and is disallowed "
                "under strict fp8_unpack_mode=0; use 'large256', 'mid64', 'mid64_nofold', 'tma128', 'tma160', or 'tma256'."
            )
        return tid, nc, pf0

    def _resolve_tile_and_comm_raw(
        self,
        gmask: int,
        tile_mode: str,
        tokens_bound: int | None,
        act_dtype: int = 0,
        fold_mode: str = "auto",
        skew_mode: str = "auto",
    ) -> tuple[int, int, int]:
        if fold_mode not in ("auto", "on", "off"):
            raise ValueError(
                f"Unknown fold_mode={fold_mode!r}; expected 'auto', 'on', or 'off'"
            )
        if skew_mode not in ("auto", "balanced", "skewed"):
            raise ValueError(
                f"Unknown skew_mode={skew_mode!r}; expected 'auto', 'balanced', or 'skewed'"
            )

        if gmask != 0:
            if tile_mode == "tma128":
                return 5, 8, 0
            if tile_mode == "tma160":
                return 9, 8, 0
            if tile_mode == "tma256":
                return 10, 8, 0
            all_rem = ((1 << self.world) - 1) & ~(1 << self.rank)
            is_all_gin = gmask == all_rem
            if (
                tile_mode == "auto"
                and self.sm_count <= 128
                and self.world >= 8
                and tokens_bound is not None
                and (self.H % 256 == 0)
                and (self.I % 256 == 0)
                and is_all_gin
                and (tokens_bound >= 1024 or (tokens_bound == 512 and act_dtype == 1))
            ):
                return 10, 8, 0
            if (
                tile_mode == "auto"
                and self.sm_count <= 128
                and self.world >= 8
                and tokens_bound is not None
                and (self.H % 256 == 0)
                and (self.I % 256 == 0)
                and (
                    (is_all_gin and tokens_bound == 256 and act_dtype == 1)
                    or (
                        not is_all_gin
                        and skew_mode != "skewed"
                        and self.H <= 4096
                        and self.EL <= 32
                        and (
                            tokens_bound == 128
                            or (tokens_bound == 64 and act_dtype == 1)
                        )
                    )
                )
            ):
                return 9, 8, 0
            if (
                tile_mode == "auto"
                and self.sm_count > 128
                and self.world >= 8
                and tokens_bound is not None
                and (self.H % 256 == 0)
                and (self.I % 256 == 0)
            ):
                if act_dtype == 1 and not is_all_gin and self.H < 6144:
                    if tokens_bound <= 64:
                        return 10, 8, 0  # tma256 (coalesced scale_layout=1)
                    if tokens_bound <= 224:
                        return 9, 8, 0  # tma160
                    if tokens_bound <= 512:
                        return 5, 8, 0  # tma128
                    if tokens_bound <= 1024:
                        return 9, 8, 0  # tma160
                    return 10, 8, 0  # tma256
                if (
                    64 <= tokens_bound <= 1024
                    and not (act_dtype == 1 and self.H >= 6144 and tokens_bound >= 512)
                    and not (
                        is_all_gin
                        and tokens_bound <= 64
                        and (
                            (act_dtype == 0 and self.EL >= 32)
                            or (act_dtype == 1 and self.EL >= 48)
                        )
                    )
                ):
                    return 9, 8, 0
            if (
                tile_mode == "auto"
                and self.world >= 8
                and tokens_bound is not None
                and tokens_bound <= 4096
                and (
                    (
                        self.sm_count <= 128
                        and act_dtype == 0
                        and is_all_gin
                        and tokens_bound >= 64
                        and not (
                            tokens_bound == 512
                            and self.H >= 6144
                            and skew_mode != "skewed"
                        )
                    )
                    or (
                        self.sm_count <= 128
                        and act_dtype == 0
                        and not is_all_gin
                        and 64 <= tokens_bound <= 512
                    )
                    or (
                        self.sm_count <= 128
                        and act_dtype == 1
                        and is_all_gin
                        and (tokens_bound >= 512 and self.EL <= 32)
                    )
                    or (
                        self.sm_count <= 128
                        and act_dtype == 1
                        and self.EL <= 16
                        and tokens_bound >= 64
                    )
                    or (
                        self.sm_count <= 128
                        and act_dtype == 1
                        and not is_all_gin
                        and tokens_bound <= 64
                        and self.H <= 4096
                    )
                    or (
                        self.sm_count > 128
                        and act_dtype == 0
                        and is_all_gin
                        and tokens_bound <= 128
                        and self.EL >= 32
                    )
                )
                and (self.H % 256 == 0)
                and (self.I % 256 == 0)
            ):
                return 5, 8, 0
            if (
                tile_mode == "auto"
                and self.sm_count > 128
                and self.world >= 8
                and tokens_bound is not None
                and tokens_bound > 1024
                and (self.H % 256 == 0)
                and (self.I % 256 == 0)
            ):
                return 10, 8, 0
            return 0, 8, 0

        if tile_mode == "large256":
            if act_dtype == 1 and tokens_bound is not None and tokens_bound >= 64:
                if (
                    self.sm_count > 128
                    and self.world >= 8
                    and skew_mode != "skewed"
                    and tokens_bound == 256
                    and self.I <= 1536
                    and self.EL <= 16
                ):
                    return 0, 4, 0
                return 0, 3, 0
            return 0, 8, 0
        if tile_mode == "tma128":
            return 5, 8, 0
        if tile_mode == "fast160":
            return 8, 8, 0
        if tile_mode == "tma160":
            return 9, 8, 0
        if tile_mode == "tma256":
            return 10, 8, 0

        def _mid64_tid(rows: float) -> int:
            if tile_mode == "mid64_nofold" or fold_mode == "off":
                return 4
            if fold_mode == "on":
                return 3
            if self.topk <= 6 and self.world >= 4 and rows >= 16.0:
                return 4
            return 3

        def _mid128_tid(rows: float) -> int:
            if tile_mode == "mid128_nofold" or fold_mode == "off":
                return 7
            if fold_mode == "on":
                return 6
            if self.topk <= 6 and self.world >= 4 and rows >= 16.0:
                return 7
            return 6

        if tile_mode in ("mid128", "mid128_nofold"):
            rows = (
                (tokens_bound * self.topk / self.EL)
                if tokens_bound is not None
                else 0.0
            )
            pf0 = (64 << 20) if (tokens_bound is not None and rows <= 16.0) else 0
            return _mid128_tid(rows), 8, pf0
        if tile_mode in ("mid64", "mid64_nofold"):
            rows = (
                (tokens_bound * self.topk / self.EL)
                if tokens_bound is not None
                else 0.0
            )
            pf0 = (64 << 20) if (tokens_bound is not None and rows <= 16.0) else 0
            return _mid64_tid(rows), 8, pf0
        if tile_mode == "small128":
            nc = (
                1
                if (tokens_bound is not None and tokens_bound <= 2)
                else (
                    2
                    if (tokens_bound is not None and tokens_bound <= 8)
                    else (4 if (tokens_bound is not None and tokens_bound <= 32) else 8)
                )
            )
            rows = (
                (tokens_bound * self.topk / self.EL)
                if tokens_bound is not None
                else 0.0
            )
            pf0 = (64 << 20) if (tokens_bound is not None and rows <= 16.0) else 0
            tid = (
                2
                if (tokens_bound is not None and tokens_bound <= 16 and rows <= 4.0)
                else 1
            )
            return tid, nc, pf0

        if (
            tile_mode == "auto"
            and tokens_bound is not None
            and (self.H % 256 == 0)
            and (self.I % 256 == 0)
        ):
            rows = tokens_bound * self.topk / self.EL
            if skew_mode == "skewed" and tokens_bound == 64 and rows <= 16.0:
                pf0 = (64 << 20) if rows <= 16.0 else 0
                return _mid64_tid(rows), 8, pf0
            if tokens_bound <= 64 and rows <= 16.0:
                if (
                    self.sm_count <= 128
                    and act_dtype == 1
                    and tokens_bound == 64
                    and self.EL <= 32
                    and skew_mode != "skewed"
                ):
                    return _mid64_tid(rows), 8, (64 << 20)
                if (
                    self.sm_count <= 128
                    and act_dtype == 0
                    and tokens_bound == 64
                    and self.EL <= 32
                    and skew_mode != "skewed"
                ):
                    return _mid128_tid(rows), 8, (64 << 20)
                if act_dtype == 1 and tokens_bound >= 16 and skew_mode != "skewed":
                    nc = 2
                else:
                    nc = (
                        1
                        if tokens_bound <= 2
                        else (
                            2 if tokens_bound <= 8 else (4 if tokens_bound <= 32 else 8)
                        )
                    )
                pf0 = (64 << 20) if rows <= 16.0 else 0
                tid = (
                    2
                    if (tokens_bound <= 16 and rows <= 4.0 and skew_mode != "skewed")
                    else 1
                )
                return tid, nc, pf0
            if (
                tokens_bound == 128
                and act_dtype == 1
                and rows <= 16.0
                and skew_mode != "skewed"
            ):
                return 1, 2, (64 << 20)
            if self.sm_count > 128 and skew_mode != "skewed":
                if act_dtype == 0 and (
                    (self.EL <= 16 and tokens_bound >= 128)
                    or (self.EL <= 32 and self.world >= 8 and tokens_bound == 256)
                    or (
                        self.EL <= 32
                        and self.world >= 8
                        and self.H >= 6144
                        and tokens_bound >= 512
                    )
                    or (self.EL <= 32 and self.world == 4 and tokens_bound >= 512)
                ):
                    return 9, 8, 0
                if act_dtype == 1 and (
                    self.EL <= 16 and self.world >= 8 and tokens_bound >= 256
                ):
                    return 9, 8, 0
            if (
                self.sm_count <= 128
                and self.world == 4
                and skew_mode != "skewed"
                and self.EL <= 32
                and self.H <= 4096
                and tokens_bound >= 512
            ):
                return 9, 8, 0
            if (
                self.sm_count <= 128
                and tokens_bound >= 128
                and act_dtype == 0
                and self.H >= 6144
                and 16.0 <= rows <= 36.0
                and skew_mode != "skewed"
            ):
                return _mid128_tid(rows), 8, 0
            if (
                self.sm_count <= 128
                and tokens_bound >= 128
                and act_dtype == 0
                and self.EL <= 32
                and 24.0 <= rows <= 36.0
                and skew_mode != "skewed"
            ):
                return _mid128_tid(rows), 8, 0
            if tokens_bound >= 128 and (
                rows < 32.0
                if (act_dtype == 1 and (self.sm_count <= 128 or self.H <= 4096))
                else rows <= 36.0
            ):
                if (
                    skew_mode == "skewed"
                    and tokens_bound >= 256
                    and (act_dtype == 1 or self.sm_count <= 128 or tokens_bound >= 512)
                ):
                    return 0, (3 if act_dtype == 1 else 8), 0
                pf0 = (64 << 20) if rows <= 16.0 else 0
                return _mid64_tid(rows), 8, pf0
        if act_dtype == 1 and tokens_bound is not None and tokens_bound >= 64:
            if (
                self.sm_count > 128
                and self.world >= 8
                and skew_mode != "skewed"
                and tokens_bound == 256
                and self.I <= 1536
                and self.EL <= 16
            ):
                return 0, 4, 0
            return 0, 3, 0
        return 0, 8, 0

    def _resolve_comm_per_gin(
        self,
        gmask: int,
        tokens_bound: int | None,
        comm_per_gin: int | None,
        skew_mode: str = "auto",
        tile_id: int = 0,
        act_dtype: int = 0,
    ) -> int:
        if comm_per_gin is not None:
            return int(comm_per_gin)
        if gmask == 0:
            return int(self.comm_per_gin)
        if tokens_bound is not None and tokens_bound <= 16:
            return 0
        all_rem = ((1 << self.world) - 1) & ~(1 << self.rank)
        has_lsa_peer = (all_rem & ~gmask) != 0
        if tile_id == 10 and tokens_bound is not None and tokens_bound >= 64:
            return 1 if has_lsa_peer else 2
        if skew_mode == "skewed" and tokens_bound is not None and tokens_bound >= 512:
            return 1
        if self.sm_count <= 128 and tokens_bound is not None:
            if tokens_bound <= 128 and self.world >= 8:
                return 1
            if (
                self.world >= 8
                and has_lsa_peer
                and act_dtype == 1
                and skew_mode == "skewed"
                and tokens_bound >= 256
            ):
                return 1
            if not has_lsa_peer and tile_id in (5, 9) and tokens_bound >= 64:
                return 1
            if tile_id in (5, 9) and self.H >= 6144 and tokens_bound >= 2048:
                return 1
        if has_lsa_peer and tokens_bound is not None:
            if act_dtype == 1 and self.H >= 6144 and tokens_bound >= 256:
                return 1
            if self.EL <= 16 and tokens_bound >= 2048:
                return 1
        return int(self.comm_per_gin)

    def _resolve_zero_barrier(
        self,
        gmask: int,
        tokens_bound: int | None,
        act_dtype: int,
        skew_mode: str,
        zero_barrier: bool | str | None,
        tile_id: int = 0,
    ) -> int:
        zb = self.zero_barrier if zero_barrier is None else zero_barrier
        if isinstance(zb, bool):
            return 1 if zb else 0
        if tokens_bound is None or skew_mode == "skewed":
            return 0
        if gmask == 0:
            return 1
        payload_units = int(tokens_bound) * int(self.H) * (2 if act_dtype == 1 else 1)
        return 1 if payload_units <= 2_097_152 else 0

    def set_transport(self, mode: str) -> None:
        self.transport = mode
        self.gin_mask = resolve_gin_mask(
            mode,
            self.rank,
            self.world,
            self.lsa_mask,
            fast_8g_bar1=self.fast_8g_bar1,
            has_gin=self.has_gin,
            selected_transport=self.selected_transport,
        )

    def forward(
        self,
        x_act: torch.Tensor,
        x_sf: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_w: torch.Tensor,
        w1_fp4: torch.Tensor | None = None,
        w2_fp4: torch.Tensor | None = None,
        w1_sfb: torch.Tensor | None = None,
        w2_sfb: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
        *,
        act_dtype: str | int = "mxfp4",
        scale_layout: int | None = None,
        transport: str | None = None,
        tile_mode: str = "auto",
        tokens_bound: int | None = None,
        k_sub: int | None = None,
        lag: int | None = None,
        ret_batch: int | None = None,
        comm_per_gin: int | None = None,
        comm_per_lsa: int | None = None,
        swiglu_limit: float | None = None,
        routed_scale: float | None = None,
        fold_mode: str | None = None,
        skew_mode: str | None = None,
        record_ts: bool = False,
        zero_barrier: bool | str | None = None,
        expert_remap: torch.Tensor | None = None,
        p2p_gate: int | None = None,
        return_codec: ReturnCodec | str | int | None = None,
        allow_lossy_return: bool | None = None,
        fp8_unpack_mode: int = 0,
        collective_agreed: bool = False,
    ) -> torch.Tensor:
        """Run unified Fused-EP on pre-quantized activations.

        Lossless by default (`return_codec=ReturnCodec.LOSSLESS_AUTO`, `allow_lossy_return=False`).
        """
        T = int(x_act.shape[0])
        tokens_bound = self._resolve_collective_tokens_bound(
            T, tokens_bound, collective_agreed=collective_agreed
        )
        w1_fp4, w2_fp4, w1_sfb, w2_sfb, scale_layout, expert_remap = (
            self._resolve_weights_and_remap(
                w1_fp4, w2_fp4, w1_sfb, w2_sfb, scale_layout, expert_remap
            )
        )
        ad = _parse_act_dtype(act_dtype)
        eff_allow_lossy = (
            self.default_allow_lossy_return
            if allow_lossy_return is None
            else bool(allow_lossy_return)
        )
        eff_codec = parse_return_codec(
            self.default_return_codec if return_codec is None else return_codec,
            allow_lossy_return=eff_allow_lossy,
        )
        if out is None:
            out = torch.empty((T, self.H), dtype=torch.bfloat16, device=self.device)
        elif tuple(out.shape) != (T, self.H):
            raise ValueError(
                f"out shape {tuple(out.shape)} != expected ({T}, {self.H})"
            )
        eff_tr = self.transport if transport is None else transport
        eff_fm = self.fold_mode if fold_mode is None else fold_mode
        eff_sm = self.skew_mode if skew_mode is None else skew_mode
        gmask = resolve_gin_mask(
            eff_tr,
            self.rank,
            self.world,
            self.lsa_mask,
            tokens_bound,
            ad,
            self.H,
            eff_sm,
            self.sm_count,
            self.EL,
            fast_8g_bar1=self.fast_8g_bar1,
            has_gin=self.has_gin,
            selected_transport=self.selected_transport,
        )
        eff_pg = resolve_p2p_gate(
            p2p_gate,
            transport_mode=eff_tr,
            gin_mask=gmask,
            fast_8g_bar1=self.fast_8g_bar1,
            default_p2p_gate=self.default_p2p_gate,
        )
        ks = self._effective_k_sub(gmask, k_sub)
        tid, n_comm_lsa, pf0_bytes = self._resolve_tile_and_comm(
            gmask, tile_mode, tokens_bound, ad, eff_fm, eff_sm, fp8_unpack_mode
        )
        if gmask != 0:
            self._gin_used = True
        eff_rb = int(self.ret_batch if ret_batch is None else ret_batch)
        self.ext.launch_fused_ep(
            self.handle,
            x_act.view(torch.uint8).contiguous(),
            x_sf.view(torch.uint8).contiguous(),
            topk_ids.to(torch.int64).contiguous(),
            topk_w.float().contiguous(),
            out,
            w1_fp4,
            w2_fp4,
            w1_sfb,
            w2_sfb,
            int(ad),
            int(scale_layout),
            int(gmask),
            int(ks),
            int(self.lag if lag is None else lag),
            int(self.skew_cpi),
            eff_rb,
            float(self.swiglu_limit if swiglu_limit is None else swiglu_limit),
            float(self.routed_scale if routed_scale is None else routed_scale),
            1 if record_ts else 0,
            0,
            self._resolve_comm_per_gin(
                gmask, tokens_bound, comm_per_gin, eff_sm, tid, ad
            ),
            int(self.comm_per_lsa if comm_per_lsa is None else comm_per_lsa),
            int(tid),
            int(n_comm_lsa),
            int(pf0_bytes),
            0,
            self._resolve_zero_barrier(
                gmask, tokens_bound, ad, eff_sm, zero_barrier, tid
            ),
            expert_remap,
            int(eff_pg),
            int(eff_codec),
            bool(eff_allow_lossy),
            -1 if tokens_bound is None else int(tokens_bound),
            int(fp8_unpack_mode),
        )
        return out

    def forward_bf16(
        self,
        x_bf16: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_w: torch.Tensor,
        w1_fp4: torch.Tensor | None = None,
        w2_fp4: torch.Tensor | None = None,
        w1_sfb: torch.Tensor | None = None,
        w2_sfb: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
        *,
        act_dtype: str | int = "mxfp4",
        scale_layout: int | None = None,
        transport: str | None = None,
        tile_mode: str = "auto",
        tokens_bound: int | None = None,
        k_sub: int | None = None,
        lag: int | None = None,
        ret_batch: int | None = None,
        comm_per_gin: int | None = None,
        comm_per_lsa: int | None = None,
        swiglu_limit: float | None = None,
        routed_scale: float | None = None,
        fold_mode: str | None = None,
        skew_mode: str | None = None,
        record_ts: bool = False,
        fused: bool | None = None,
        zero_barrier: bool | str | None = None,
        expert_remap: torch.Tensor | None = None,
        p2p_gate: int | None = None,
        return_codec: ReturnCodec | str | int | None = None,
        allow_lossy_return: bool | None = None,
        fp8_unpack_mode: int = 0,
        collective_agreed: bool = False,
    ) -> torch.Tensor:
        """Run end-to-end Fused-EP on BF16 activations (in-kernel or staged quantization).

        Lossless by default (`return_codec=ReturnCodec.LOSSLESS_AUTO`, `allow_lossy_return=False`).
        """
        T = int(x_bf16.shape[0])
        tokens_bound = self._resolve_collective_tokens_bound(
            T, tokens_bound, collective_agreed=collective_agreed
        )
        w1_fp4, w2_fp4, w1_sfb, w2_sfb, scale_layout, expert_remap = (
            self._resolve_weights_and_remap(
                w1_fp4, w2_fp4, w1_sfb, w2_sfb, scale_layout, expert_remap
            )
        )
        ad = _parse_act_dtype(act_dtype)
        eff_allow_lossy = (
            self.default_allow_lossy_return
            if allow_lossy_return is None
            else bool(allow_lossy_return)
        )
        eff_codec = parse_return_codec(
            self.default_return_codec if return_codec is None else return_codec,
            allow_lossy_return=eff_allow_lossy,
        )
        if out is None:
            out = torch.empty((T, self.H), dtype=torch.bfloat16, device=self.device)
        elif tuple(out.shape) != (T, self.H):
            raise ValueError(
                f"out shape {tuple(out.shape)} != expected ({T}, {self.H})"
            )
        eff_tr = self.transport if transport is None else transport
        eff_fm = self.fold_mode if fold_mode is None else fold_mode
        eff_sm = self.skew_mode if skew_mode is None else skew_mode
        gmask = resolve_gin_mask(
            eff_tr,
            self.rank,
            self.world,
            self.lsa_mask,
            tokens_bound,
            ad,
            self.H,
            eff_sm,
            self.sm_count,
            self.EL,
            fast_8g_bar1=self.fast_8g_bar1,
            has_gin=self.has_gin,
            selected_transport=self.selected_transport,
        )
        eff_pg = resolve_p2p_gate(
            p2p_gate,
            transport_mode=eff_tr,
            gin_mask=gmask,
            fast_8g_bar1=self.fast_8g_bar1,
            default_p2p_gate=self.default_p2p_gate,
        )
        ks = self._effective_k_sub(gmask, k_sub)
        tid, n_comm_lsa, pf0_bytes = self._resolve_tile_and_comm(
            gmask, tile_mode, tokens_bound, ad, eff_fm, eff_sm, fp8_unpack_mode
        )
        if gmask != 0:
            self._gin_used = True
        fused_large = self.fused_bf16_large if fused is None else bool(fused)
        use_fused = (
            gmask == 0 and tid not in (5, 8, 9, 10) and (tid != 0 or fused_large)
        )
        if not use_fused:
            self.ext.stage_bf16(
                self.handle,
                x_bf16.contiguous(),
                topk_ids.to(torch.int64).contiguous(),
                topk_w.float().contiguous(),
                int(ad),
            )
        eff_rb = int(self.ret_batch if ret_batch is None else ret_batch)
        self.ext.launch_fused_ep(
            self.handle,
            x_bf16.contiguous() if use_fused else x_bf16,
            x_bf16,
            topk_ids.to(torch.int64).contiguous(),
            topk_w.float().contiguous(),
            out,
            w1_fp4,
            w2_fp4,
            w1_sfb,
            w2_sfb,
            int(ad),
            int(scale_layout),
            int(gmask),
            int(ks),
            int(self.lag if lag is None else lag),
            int(self.skew_cpi),
            eff_rb,
            float(self.swiglu_limit if swiglu_limit is None else swiglu_limit),
            float(self.routed_scale if routed_scale is None else routed_scale),
            1 if record_ts else 0,
            0 if use_fused else 1,
            self._resolve_comm_per_gin(
                gmask, tokens_bound, comm_per_gin, eff_sm, tid, ad
            ),
            int(self.comm_per_lsa if comm_per_lsa is None else comm_per_lsa),
            int(tid),
            int(n_comm_lsa),
            int(pf0_bytes),
            1 if use_fused else 0,
            self._resolve_zero_barrier(
                gmask, tokens_bound, ad, eff_sm, zero_barrier, tid
            ),
            expert_remap,
            int(eff_pg),
            int(eff_codec),
            bool(eff_allow_lossy),
            -1 if tokens_bound is None else int(tokens_bound),
            int(fp8_unpack_mode),
        )
        return out

    def stage_bf16(
        self,
        x_bf16: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_w: torch.Tensor,
        *,
        act_dtype: str | int = "mxfp8",
    ) -> None:
        """Quantize and copy BF16 activations & routes into workspace-owned staging buffers."""
        ad = _parse_act_dtype(act_dtype)
        self.ext.stage_bf16(
            self.handle,
            x_bf16.contiguous(),
            topk_ids.to(torch.int64).contiguous(),
            topk_w.float().contiguous(),
            int(ad),
        )

    def launch_staged(
        self,
        out: torch.Tensor,
        w1_fp4: torch.Tensor | None = None,
        w2_fp4: torch.Tensor | None = None,
        w1_sfb: torch.Tensor | None = None,
        w2_sfb: torch.Tensor | None = None,
        *,
        act_dtype: str | int = "mxfp8",
        scale_layout: int | None = None,
        transport: str | None = None,
        tile_mode: str = "auto",
        tokens_bound: int | None = None,
        swiglu_limit: float | None = None,
        routed_scale: float | None = None,
        expert_remap: torch.Tensor | None = None,
        return_codec: ReturnCodec | str | int | None = None,
        allow_lossy_return: bool | None = None,
        fp8_unpack_mode: int = 0,
        collective_agreed: bool = False,
    ) -> torch.Tensor:
        """Launch Fused-EP strictly from workspace-owned buffers populated by :meth:`stage_bf16`."""
        T = int(out.shape[0])
        tokens_bound = self._resolve_collective_tokens_bound(
            T, tokens_bound, collective_agreed=collective_agreed
        )
        w1_fp4, w2_fp4, w1_sfb, w2_sfb, scale_layout, expert_remap = (
            self._resolve_weights_and_remap(
                w1_fp4, w2_fp4, w1_sfb, w2_sfb, scale_layout, expert_remap
            )
        )
        ad = _parse_act_dtype(act_dtype)
        eff_allow_lossy = (
            self.default_allow_lossy_return
            if allow_lossy_return is None
            else bool(allow_lossy_return)
        )
        eff_codec = parse_return_codec(
            self.default_return_codec if return_codec is None else return_codec,
            allow_lossy_return=eff_allow_lossy,
        )
        eff_fm = self.fold_mode
        eff_sm = self.skew_mode
        eff_tr = self.transport if transport is None else transport
        gmask = resolve_gin_mask(
            eff_tr,
            self.rank,
            self.world,
            self.lsa_mask,
            tokens_bound,
            ad,
            self.H,
            eff_sm,
            self.sm_count,
            self.EL,
            fast_8g_bar1=self.fast_8g_bar1,
            has_gin=self.has_gin,
            selected_transport=self.selected_transport,
        )
        eff_pg = resolve_p2p_gate(
            None,
            transport_mode=eff_tr,
            gin_mask=gmask,
            fast_8g_bar1=self.fast_8g_bar1,
            default_p2p_gate=self.default_p2p_gate,
        )
        ks = self._effective_k_sub(gmask, None)
        tid, n_comm_lsa, pf0_bytes = self._resolve_tile_and_comm(
            gmask, tile_mode, tokens_bound, ad, eff_fm, eff_sm, fp8_unpack_mode
        )
        if gmask != 0:
            self._gin_used = True
        dummy = out[:0]
        self.ext.launch_fused_ep(
            self.handle,
            dummy,
            dummy,
            dummy,
            dummy,
            out,
            w1_fp4,
            w2_fp4,
            w1_sfb,
            w2_sfb,
            int(ad),
            int(scale_layout),
            int(gmask),
            int(ks),
            int(self.lag),
            int(self.skew_cpi),
            int(self.ret_batch),
            float(self.swiglu_limit if swiglu_limit is None else swiglu_limit),
            float(self.routed_scale if routed_scale is None else routed_scale),
            0,
            1,
            self._resolve_comm_per_gin(gmask, tokens_bound, None, eff_sm, tid, ad),
            int(self.comm_per_lsa),
            int(tid),
            int(n_comm_lsa),
            int(pf0_bytes),
            0,
            self._resolve_zero_barrier(gmask, tokens_bound, ad, eff_sm, None, tid),
            expert_remap,
            int(eff_pg),
            int(eff_codec),
            bool(eff_allow_lossy),
            -1 if tokens_bound is None else int(tokens_bound),
            int(fp8_unpack_mode),
        )
        return out

    def status(self) -> tuple[int, int, int, list[int]]:
        res = list(self.ext.session_status(self.handle))
        return int(res[0]), int(res[1]), int(res[2]), [int(x) for x in res[3:]]

    def check(self) -> None:
        """Synchronize and raise RuntimeError if any protocol or timeout error occurred."""
        torch.cuda.synchronize(self.device)
        ep, ec, ecnt, _ = self.status()
        if ec != 0 or ecnt != 0:
            raise RuntimeError(
                f"UnifiedFusedEpLayer rank={self.rank} error: err_code={ec}, err_count={ecnt}, epoch={ep}"
            )

    def reset(self) -> None:
        """Collectively clear transient error/fold/countdown state after a fault."""
        torch.cuda.synchronize(self.device)
        ep, ec, ecnt, _ = self.status()
        fault = 1 if (ec != 0 or ecnt != 0) else 0
        gin = 1 if self._gin_used else 0
        ep_mismatch = 0
        if dist.is_initialized() and self.world > 1:
            t = torch.tensor(
                [fault, gin, ep, -ep], dtype=torch.int64, device=self.device
            )
            dist.all_reduce(t, op=dist.ReduceOp.MAX, group=self.group)
            fault, gin = int(t[0].item()), int(t[1].item())
            max_ep, min_ep = int(t[2].item()), -int(t[3].item())
            if max_ep != min_ep:
                ep_mismatch = 1
        if (fault and gin) or ep_mismatch:
            raise RuntimeError(
                f"UnifiedFusedEpLayer rank={self.rank}: cannot reset safely "
                f"(fault={fault}, gin={gin}, ep_mismatch={ep_mismatch}, "
                f"local epoch={ep}, err_code={ec}, err_count={ecnt}); destroy() and recreate the layer"
            )
        if dist.is_initialized():
            dist.barrier(group=self.group)
        self.ext.reset_session(self.handle)
        if dist.is_initialized():
            dist.barrier(group=self.group)

    def destroy(self) -> None:
        if self._closed:
            return
        try:
            if torch.cuda.is_available():
                torch.cuda.synchronize(self.device)
            if dist.is_initialized():
                dist.barrier(group=self.group)
            self.ext.destroy_session(self.handle)
            if dist.is_initialized():
                dist.barrier(group=self.group)
        finally:
            self._closed = True
