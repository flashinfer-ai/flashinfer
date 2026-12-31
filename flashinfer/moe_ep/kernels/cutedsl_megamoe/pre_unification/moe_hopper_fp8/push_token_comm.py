# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""SM90 Hopper FP8 blockwise standalone push-style token communication kernel.

Implements Plan A (separate comm kernel + PDL-dependent main kernel), ported
from the Blackwell/Rubin ``GenphaseTokenComm`` design with SM90-specific
adaptations:

  1. Single cross-rank round trip on the critical path:
     - ``world_size`` exchange CTAs send this rank's top-k route words, per-expert
       counts, and optional top-k scores as LL words (8B = 32b payload + 32b call
       tag) directly to each peer, then counting-sort that peer's incoming routes
       and exit immediately to return their SMs to the PDL-launched main kernel.
     - 1 helper CTA folds the W count rows into ``expert_sizes``, publishes
       ``sizes_ready``, computes padded ``data_expert_base`` / ``sf_expert_base``
       matching ``MoEFusedFc12SchedulerParams`` bit-for-bit, publishes
       ``source_expert_base`` and ``prefix_ready``, and joins the refine phase.
     - ``sf_pusher_cta_count`` CTAs push per-token FP32 blockwise activation scales
       as packed LL word pairs (``st.relaxed.sys.global.v2.b64``) to deduplicated
       destination ranks; SF pusher 0 also acts as the single payload publisher
       (one ``fence.acq_rel.sys`` + one ``red.relaxed.sys`` per peer).
     - ``data_pusher_cta_count`` CTAs pipeline 1D TMA loads + ``cp.async.bulk``
       S2G stores of deduplicated FP8 activation rows into peers' double-buffered
       ``dense_activation`` planes, then release a local ``pushers_done`` count.
  2. SM90 PTX adaptations:
     - Uses synchronous ``red.release.gpu.global.add.s32`` (``ptxas -arch=sm_90a``
       rejects ``red.async.release.gpu.global``).
     - Parity double-buffered (``epoch & 1``) inboxes for exchange routes, counts,
       scores, SF LL rows, and dense activation planes so consecutive calls never
       overwrite in-flight data even under empty routes or preemption.
     - Blockwise FP32 scale-factor refine compacts received LL scale words into
       the row-major ``(pool_sf_capacity, sf_uint32_per_token)`` FP32 pool
       consumed directly by ``Sm90SwapABSwigluFp8Fc12Kernel`` /
       ``Sm90SwigluFp8Fc12Kernel``.
  3. Optional Stage-2 transition flag ``compact_activation=True``:
     - After ``token_data_ready == world_size``, helper + pusher CTAs also compact
       ``dense_activation`` rows locally into ``l1_token_buffer`` so the existing
       FC1 TMA-B path can be validated end-to-end before switching TMA-B to
       row-wise ``gather_index`` loads in Stage 3.
"""

from typing import Any, Dict, List, Optional, Tuple

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils
from cutlass._mlir.dialects import llvm
from cutlass.cute.typing import AddressSpace
from cutlass.cutlass_dsl import Float32, Int32, Int64, T, Uint32, Uint8

try:
    from cutlass.cute import iket  # type: ignore
except ImportError:  # pragma: no cover -- fallback for wheels without cute.iket
    from ..comm.iket_compat import iket
from ..comm.ptx_helpers import (
    cp_async_bulk_s2g,
    red_add_relaxed_sys_s32_raw,
    red_add_release_gpu_s32,
    tma_load_1d,
)
from ..comm.token_comm import TokenSrcMetadata
from ..common.megamoe_constants import Fp8DispatchScaleAtomK
from .push_tail import HopperPushTail
from ..moe_nvfp4_swapab.megamoe_kernel import (
    _RegionSpec,
    _layout_regions,
    _round_up,
)
from ..moe_nvfp4_swapab.moe_utils import spin_wait


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


# =============================================================================
# SM90 LL word & bitcast primitives
# =============================================================================


@cute.jit
def st_relaxed_sys_b64(address: Int64, value: Int64) -> None:
    """Single-copy-atomic 8-byte store: one LL word (low 32b payload, high 32b tag)."""
    llvm.inline_asm(
        None,
        [address.ir_value(), value.ir_value()],
        "st.relaxed.sys.global.b64 [$0], $1;",
        "l,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=0,
    )


@cute.jit
def st_release_gpu_b64(address: Int64, value: Int64) -> None:
    """Release-ordered local 8-byte store of one LL word (publishes prior metadata writes)."""
    llvm.inline_asm(
        None,
        [address.ir_value(), value.ir_value()],
        "st.release.gpu.global.b64 [$0], $1;",
        "l,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=0,
    )


@cute.jit
def st_relaxed_sys_v2_b64(address: Int64, low: Int64, high: Int64) -> None:
    """Two LL words in one 16-byte store; each 8-byte half stays single-copy atomic."""
    llvm.inline_asm(
        None,
        [address.ir_value(), low.ir_value(), high.ir_value()],
        "st.relaxed.sys.global.v2.b64 [$0], {$1, $2};",
        "l,l,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=0,
    )


@cute.jit
def _int32_bits_to_float32(bits: Int32) -> Float32:
    return Float32(llvm.bitcast(T.f32(), bits.ir_value()))


@cute.jit
def _load_ll_word_sys(address: Int64) -> Int64:
    ptr = cute.make_ptr(Int64, address, AddressSpace.gmem, assumed_align=8)
    return cute.arch.load(ptr, Int64, sem="relaxed", scope="sys")


@cute.jit
def _load_ll_word_gpu(address: Int64) -> Int64:
    ptr = cute.make_ptr(Int64, address, AddressSpace.gmem, assumed_align=8)
    return cute.arch.load(ptr, Int64, sem="acquire", scope="gpu")


@cute.jit
def _poll_ll_word_gpu(address: Int64, tag: Int32) -> Int32:
    word = _load_ll_word_gpu(address)
    while Int32(word >> Int64(32)) != tag:
        word = _load_ll_word_gpu(address)
    return Int32(word & Int64(0xFFFFFFFF))


@cute.jit
def _poll_ll_words_sys(
    words: cute.Tensor, addresses: cute.Tensor, count: int, tag: Int32
) -> None:
    """Batched LL poll (sys scope): re-loads only stale entries each round."""
    stale = cutlass.Boolean(False)
    for i in cutlass.range_constexpr(count):
        stale = stale | (Int32(words[i] >> Int64(32)) != tag)
    while stale:
        for i in cutlass.range_constexpr(count):
            if Int32(words[i] >> Int64(32)) != tag:
                words[i] = _load_ll_word_sys(addresses[i])
        stale = cutlass.Boolean(False)
        for i in cutlass.range_constexpr(count):
            stale = stale | (Int32(words[i] >> Int64(32)) != tag)


@cute.jit
def _warp_inclusive_sum(value: Int32, lane_idx: Int32) -> Int32:
    """Inclusive prefix sum across a 32-lane warp."""
    acc = value
    for step in cutlass.range_constexpr(5):
        offset = 1 << step
        # Upward scans need a zero lower clamp; the generic default is 31.
        other = cute.arch.shuffle_sync_up(acc, offset=offset, mask_and_clamp=0)
        if lane_idx >= Int32(offset):
            acc = acc + other
    return acc


@cute.jit
def _copy_128b_cg(dst_addr: Int64, src_addr: Int64) -> None:
    """One 128-bit L2-cached global load (``ld.global.cg.v2.b64``) + global store."""
    llvm.inline_asm(
        None,
        [dst_addr.ir_value(), src_addr.ir_value()],
        "{\n\t.reg .b64 lo, hi;\n"
        "\tld.global.cg.v2.b64 {lo, hi}, [$1];\n"
        "\tst.global.v2.b64 [$0], {lo, hi};\n}",
        "l,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=0,
    )


@cute.jit
def _copy_128b_row_cg(
    dst_addr: Int64, src_addr: Int64, num_bytes: int, lane_idx: Int32
) -> None:
    """Warp-cooperative 128-bit L2-cached global-to-global row copy."""
    num_vec = num_bytes // 16
    if cutlass.const_expr(num_vec <= 32):
        if lane_idx < Int32(num_vec):
            byte_off = Int64(lane_idx) * Int64(16)
            _copy_128b_cg(dst_addr + byte_off, src_addr + byte_off)
    else:
        vec_idx = lane_idx
        while vec_idx < Int32(num_vec):
            byte_off = Int64(vec_idx) * Int64(16)
            _copy_128b_cg(dst_addr + byte_off, src_addr + byte_off)
            vec_idx = vec_idx + Int32(32)


@cute.jit
def _copy_128b_row(dst_addr: Int64, src_addr: Int64, num_bytes: int, lane_idx: Int32) -> None:
    """Warp-cooperative 128-bit (uint4 / v4.u32) global-to-global row copy."""
    _copy_128b_row_cg(dst_addr, src_addr, num_bytes, lane_idx)


# =============================================================================
# HopperFp8PushTokenComm
# =============================================================================


class HopperFp8PushTokenComm:
    """Standalone SM90 FP8 blockwise push-dispatch communication kernel."""

    ROUTE_WORD_INVALID = -1
    THREADS_PER_CTA = 256
    WARPS_PER_CTA = 8
    SORT_POLL_CHUNK = 8
    REFINE_BLOCK_ROWS = 32

    def __init__(
        self,
        *,
        world_size: int,
        num_experts_per_rank: int,
        num_topk: int,
        max_tokens_per_rank: int,
        hidden: int,
        token_padding_block: int,
        sf_padding_block: int,
        apply_topk_in_fc1: bool = True,
        sf_pusher_cta_count: int = 1,
        data_pusher_cta_count: int = 4,
        compact_activation: bool = False,
        pdl_first: bool = False,
        elem_bytes: int = 1,
        has_activation_sf: bool = True,
        sf_cols_override: Optional[int] = None,
        extra_local_tail_reset_specs: Optional[List[_RegionSpec]] = None,
        extra_local_data_specs: Optional[List[_RegionSpec]] = None,
        extra_shared_data_specs: Optional[List[_RegionSpec]] = None,
    ) -> None:
        if world_size < 1 or world_size > 64:
            raise ValueError(f"world_size must be in [1, 64], got {world_size}")
        if num_experts_per_rank < 1 or num_experts_per_rank > 256:
            raise ValueError(
                f"num_experts_per_rank must be in [1, 256], got {num_experts_per_rank}"
            )
        elem_bytes = int(elem_bytes)
        if elem_bytes < 1:
            raise ValueError(f"elem_bytes must be >= 1, got {elem_bytes}")
        has_activation_sf = bool(has_activation_sf)
        if has_activation_sf:
            if hidden % Fp8DispatchScaleAtomK != 0 or hidden % 16 != 0:
                raise ValueError(
                    f"hidden ({hidden}) must be divisible by {Fp8DispatchScaleAtomK} and 16"
                )
            if sf_pusher_cta_count < 1:
                raise ValueError("sf_pusher_cta_count must be >= 1 when has_activation_sf=True")
        else:
            if (hidden * elem_bytes) % 128 != 0:
                raise ValueError(
                    f"hidden * elem_bytes ({hidden * elem_bytes}) must be divisible by 128"
                )
            sf_pusher_cta_count = 0
        if data_pusher_cta_count < 1:
            raise ValueError("data_pusher_cta_count must be >= 1")
        if sf_padding_block % self.REFINE_BLOCK_ROWS != 0:
            raise ValueError(
                f"sf_padding_block ({sf_padding_block}) must be a multiple of "
                f"{self.REFINE_BLOCK_ROWS}"
            )

        self.world_size = int(world_size)
        self.num_experts_per_rank = int(num_experts_per_rank)
        self.num_total_experts = self.world_size * self.num_experts_per_rank
        self.num_topk = int(num_topk)
        self.max_tokens_per_rank = int(max_tokens_per_rank)
        self.routes_per_rank = self.max_tokens_per_rank * self.num_topk
        self.hidden = int(hidden)
        self.elem_bytes = elem_bytes
        self.hidden_bytes = self.hidden * self.elem_bytes
        self.has_activation_sf = has_activation_sf
        self.token_padding_block = int(token_padding_block)
        self.sf_padding_block = int(sf_padding_block)
        self.apply_topk_in_fc1 = bool(apply_topk_in_fc1)
        self.sf_pusher_cta_count = int(sf_pusher_cta_count)
        self.data_pusher_cta_count = int(data_pusher_cta_count)
        self.compact_activation = bool(compact_activation)
        self.pdl_first = bool(pdl_first)

        # Blockwise FP32 activation scale layout matches Sm90MegaMoEFp8Kernel
        # (and mxfp4_hybrid passes sf_cols_override=4 for one replicated scale).
        if self.has_activation_sf:
            self.logical_sf_cols = (
                int(sf_cols_override)
                if sf_cols_override is not None
                else _ceil_div(self.hidden, Fp8DispatchScaleAtomK)
            )
        else:
            self.logical_sf_cols = 0
        self.sf_uint32_per_token = _round_up(self.logical_sf_cols, 4) if self.has_activation_sf else 4
        self.sf_bytes_per_token = self.sf_uint32_per_token * 4
        self.sf_vec4_cols = self.sf_uint32_per_token // 4
        self.sf_vec4_rounds = _ceil_div(self.sf_vec4_cols, 32)
        self.sf_ll_live_pairs = _ceil_div(self.logical_sf_cols, 2) if self.has_activation_sf else 0
        self.sf_ll_row_words = self.sf_ll_live_pairs * 2
        self.sf_ll_pairs_per_lane = _ceil_div(self.sf_ll_live_pairs, 32) if self.has_activation_sf else 0
        self.sf_ll_cols_per_lane = _ceil_div(self.sf_uint32_per_token, 32)

        self.destination_mask_words = _ceil_div(self.world_size, 32)
        self.helper_cta_index = self.world_size
        self.pusher_cta_begin = self.world_size + 1
        self.pusher_cta_count = self.sf_pusher_cta_count + self.data_pusher_cta_count
        if self.compact_activation:
            self.refine_cta_count = 1 + self.pusher_cta_count
        elif self.has_activation_sf:
            self.refine_cta_count = self.world_size + 1 + self.sf_pusher_cta_count
        else:
            self.refine_cta_count = 0
        self.grid_cta_count = self.world_size + 1 + self.pusher_cta_count

        # Pool capacities matching Sm90MegaMoEFp8Kernel._pool_shapes().
        max_recv = self.world_size * self.max_tokens_per_rank
        max_per_token = min(self.num_topk, self.num_experts_per_rank)
        raw_data = (
            max_recv * max_per_token
            + self.num_experts_per_rank * (self.token_padding_block - 1)
        )
        self.pool_token_capacity = _round_up(raw_data, self.token_padding_block)
        sf_from_data = (
            self.pool_token_capacity // self.token_padding_block
        ) * self.sf_padding_block
        sf_raw = (
            self.max_tokens_per_rank * self.num_topk * self.world_size
            + self.num_experts_per_rank * (self.sf_padding_block - 1)
        )
        self.pool_sf_capacity = max(
            sf_from_data, _round_up(sf_raw, self.sf_padding_block)
        )

        # Pusher pipeline depth bounded by SMEM budget (<= 144 KB for data stage).
        if self.WARPS_PER_CTA * 2 * self.hidden_bytes <= 147456:
            self.pusher_pipeline_depth = 2
        else:
            self.pusher_pipeline_depth = 1

        # Stage topk_idx/scores in SMEM only when routes exceed one thread-round
        # (<= 256 routes reads directly from L1/L2 in 1 round, skipping mbarrier/TMA setup).
        self.exchange_stage_in_smem = (
            self.routes_per_rank > self.THREADS_PER_CTA
            and self.routes_per_rank * 12 <= 49152
            and (self.routes_per_rank * 4) % 16 == 0
        )

        # Compute SMEM layout offsets for the overlaid role union.
        self._compute_smem_layout()

        # Build workspace region tables.
        self._extra_local_tail_reset_specs = list(extra_local_tail_reset_specs or [])
        self._extra_local_data_specs = list(extra_local_data_specs or [])
        self._extra_shared_data_specs = list(extra_shared_data_specs or [])
        self._tail = HopperPushTail(world_size=self.world_size)
        self._local_region_specs = self._build_local_region_specs()
        self._shared_region_specs = self._build_shared_region_specs()
        self._local_offsets, self._local_total = _layout_regions(
            self._local_region_specs
        )
        self._shared_offsets, self._shared_total = _layout_regions(
            self._shared_region_specs
        )
        self._local_region_by_name: Dict[str, _RegionSpec] = {
            r.name: r for r in self._local_region_specs
        }
        self._shared_region_by_name: Dict[str, _RegionSpec] = {
            r.name: r for r in self._shared_region_specs
        }
        self.local_zero_i32_count = self._local_offsets["tail_epoch"] // 4
        self.shared_zero_i32_count = self._shared_offsets["tail_signal"] // 4

    # ------------------------------------------------------------------
    # SMEM overlay sizing (one shared byte buffer reused across roles)
    # ------------------------------------------------------------------

    def _compute_smem_layout(self) -> None:
        # Exchange / Sort role overlay
        off = 0
        self._smem_exchange_mbar_off = off
        off = _round_up(off + 8, 16)
        self._smem_exchange_hist_off = off
        off = _round_up(off + self.num_experts_per_rank * 4, 16)
        self._smem_sort_base_off = off
        off = _round_up(off + self.num_experts_per_rank * 4, 16)
        self._smem_exchange_idx_off = off
        if self.exchange_stage_in_smem:
            off = _round_up(off + self.routes_per_rank * 8, 16)
        self._smem_exchange_score_off = off
        if self.exchange_stage_in_smem and self.apply_topk_in_fc1:
            off = _round_up(off + self.routes_per_rank * 4, 16)
        exchange_bytes = off

        # Helper role overlay
        off = 0
        self._smem_helper_counts_off = off
        off = _round_up(off + self.world_size * self.num_experts_per_rank * 4, 16)
        self._smem_helper_totals_off = off
        off = _round_up(off + self.num_experts_per_rank * 4, 16)
        self._smem_helper_prefix_off = off
        off = _round_up(off + (self.num_experts_per_rank + 1) * 4, 16)
        self._smem_helper_warp_totals_off = off
        off = _round_up(off + self.WARPS_PER_CTA * 4, 16)
        helper_bytes = off

        # Data pusher role overlay
        off = 0
        self._smem_pusher_mbar_off = off
        off = _round_up(
            off + self.WARPS_PER_CTA * self.pusher_pipeline_depth * 8, 128
        )
        self._smem_pusher_stage_off = off
        off = _round_up(
            off
            + self.WARPS_PER_CTA
            * self.pusher_pipeline_depth
            * self.hidden_bytes,
            128,
        )
        pusher_bytes = off

        # Refine role overlay (helper + pushers enter refine after their main phase)
        off = 0
        self._smem_refine_prefix_off = off
        off = _round_up(off + (self.num_experts_per_rank + 1) * 4, 16)
        self._smem_refine_sizes_off = off
        off = _round_up(off + self.num_experts_per_rank * 4, 16)
        self._smem_refine_data_base_off = off
        off = _round_up(off + self.num_experts_per_rank * 4, 16)
        self._smem_refine_sf_base_off = off
        off = _round_up(off + self.num_experts_per_rank * 4, 16)
        self._smem_refine_blk_off = off
        off = _round_up(off + 16, 16)
        refine_bytes = off

        self._smem_total_bytes = _round_up(
            max(exchange_bytes, helper_bytes, pusher_bytes, refine_bytes), 128
        )

    # ------------------------------------------------------------------
    # Workspace region tables
    # ------------------------------------------------------------------

    def _build_local_region_specs(self) -> List[_RegionSpec]:
        E = self.num_experts_per_rank
        W = self.world_size
        P_data = self.pool_token_capacity
        P_sf = self.pool_sf_capacity

        # Tail-reset prefix: every Int32 counter before ``tail_epoch`` is zeroed
        # by the last arriving CTA of the main kernel (or standalone test tail).
        specs: List[_RegionSpec] = [
            _RegionSpec("sizes_ready", cutlass.Int32, (1,), 16),
            _RegionSpec("prefix_ready", cutlass.Int32, (1,), 16),
            _RegionSpec("metadata_ready", cutlass.Int32, (1,), 16),
            _RegionSpec("sf_pushers_done", cutlass.Int32, (1,), 16),
            _RegionSpec("pushers_done", cutlass.Int32, (1,), 16),
            _RegionSpec("refine_work_counter", cutlass.Int32, (1,), 16),
            _RegionSpec("refine_ctas_done", cutlass.Int32, (1,), 16),
            _RegionSpec("fc1_sf_ready", cutlass.Int32, (E,), 16),
            _RegionSpec("compact_act_work_counter", cutlass.Int32, (1,), 16),
            _RegionSpec("compact_act_done", cutlass.Int32, (1,), 16),
            _RegionSpec("tail_done_counter", cutlass.Int32, (1,), 16),
        ]
        specs.extend(self._extra_local_tail_reset_specs)

        # Persistent / non-reset region starts at ``tail_epoch``.
        specs += [
            _RegionSpec("tail_epoch", cutlass.Int32, (1,), 16),
            _RegionSpec("call_sync", cutlass.Int32, (2,), 16),
            _RegionSpec("expert_sizes", cutlass.Int32, (E,), 16),
            _RegionSpec("data_expert_base", cutlass.Int32, (E,), 16),
            _RegionSpec("sf_expert_base", cutlass.Int32, (E,), 16),
            _RegionSpec("refine_block_prefix", cutlass.Int32, (E + 1,), 16),
            _RegionSpec("source_expert_base", cutlass.Int32, (W, E), 16),
            _RegionSpec("gather_index", cutlass.Int32, (P_data,), 16),
            _RegionSpec("token_src_metadata", cutlass.Int64, (P_data,), 16),
            _RegionSpec("l1_topk_weights_buffer", cutlass.Float32, (P_data,), 16),
            _RegionSpec(
                "l1_sf_buffer",
                cutlass.Float32,
                (P_sf, self.sf_uint32_per_token) if self.has_activation_sf else (1, 4),
                128,
            ),
        ]
        if self.compact_activation:
            specs.append(
                _RegionSpec(
                    "l1_token_buffer",
                    cutlass.Uint8,
                    (P_data, self.hidden_bytes),
                    128,
                )
            )
        specs.extend(self._extra_local_data_specs)
        return specs

    def _build_shared_region_specs(self) -> List[_RegionSpec]:
        W = self.world_size
        E = self.num_experts_per_rank
        T_max = self.max_tokens_per_rank
        R = self.routes_per_rank

        # Tail-reset prefix: zeroed by tail before signaling completion.
        specs: List[_RegionSpec] = [
            _RegionSpec("token_data_ready", cutlass.Int32, (1,), 16),
            _RegionSpec("sf_data_ready", cutlass.Int32, (1,), 16),
        ]

        # Persistent / double-buffered non-reset region starts at ``tail_signal``.
        specs += [
            _RegionSpec("tail_signal", cutlass.Int32, (2,), 16),
            _RegionSpec("count_ll_inbox", cutlass.Int64, (2, W, E), 16),
            _RegionSpec("topk_index_inbox", cutlass.Int64, (2, W, R), 16),
            _RegionSpec("topk_score_inbox", cutlass.Int64, (2, W, R), 16),
        ]
        if self.has_activation_sf:
            specs.append(
                _RegionSpec(
                    "plain_sf",
                    cutlass.Float32,
                    (2, W, T_max, self.sf_uint32_per_token),
                    128,
                )
            )
        specs.append(
            _RegionSpec(
                "dense_activation",
                cutlass.Uint8,
                (2, W, T_max, self.hidden_bytes),
                128,
            )
        )
        specs.extend(self._extra_shared_data_specs)
        return specs

    def get_workspace_sizes(self) -> Tuple[int, int]:
        """Return ``(local_ws_bytes, shared_ws_bytes)``."""
        return self._local_total, self._shared_total

    def region_view(self, name: str, *, shared: bool = False):
        """Return ``(byte_offset, nbytes, cute_dtype, shape)`` for host inspection."""
        offsets = self._shared_offsets if shared else self._local_offsets
        by_name = (
            self._shared_region_by_name if shared else self._local_region_by_name
        )
        if name not in by_name:
            raise KeyError(
                f"unknown {'shared' if shared else 'local'} region {name!r}"
            )
        spec = by_name[name]
        return offsets[name], spec.nbytes, spec.cute_dtype, tuple(spec.shape)

    # ------------------------------------------------------------------
    # Typed view helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _make_typed_view(
        byte_workspace: cute.Pointer,
        byte_offset: int,
        cute_dtype: Any,
        shape: Tuple[int, ...],
        stride: Optional[Tuple[int, ...]],
        assumed_align: int,
    ) -> cute.Tensor:
        byte_ptr = byte_workspace + Int64(byte_offset)
        typed_iter = cute.make_ptr(
            cute_dtype,
            byte_ptr.toint(),
            AddressSpace.gmem,
            assumed_align=assumed_align,
        )
        return cute.make_tensor(typed_iter, cute.make_layout(shape, stride=stride))

    def _view_local(self, local_workspace: cute.Pointer, name: str) -> cute.Tensor:
        spec = self._local_region_by_name[name]
        return self._make_typed_view(
            local_workspace,
            self._local_offsets[name],
            spec.cute_dtype,
            spec.shape,
            spec.stride_row_major,
            spec.align,
        )

    def _view_shared(self, shared_workspace: cute.Pointer, name: str) -> cute.Tensor:
        spec = self._shared_region_by_name[name]
        return self._make_typed_view(
            shared_workspace,
            self._shared_offsets[name],
            spec.cute_dtype,
            spec.shape,
            spec.stride_row_major,
            spec.align,
        )

    @staticmethod
    def _smem_tensor(
        smem_base: cute.Pointer,
        byte_offset: int,
        dtype: Any,
        shape: Tuple[int, ...],
        stride: Optional[Tuple[int, ...]] = None,
        align: int = 16,
    ) -> cute.Tensor:
        ptr = cute.make_ptr(
            dtype,
            smem_base.toint() + Int32(byte_offset),
            AddressSpace.smem,
            assumed_align=align,
        )
        if stride is None:
            out: List[int] = [1]
            for d in reversed(list(shape)[1:]):
                out.append(out[-1] * d)
            out.reverse()
            stride = tuple(out)
        return cute.make_tensor(ptr, cute.make_layout(shape, stride=stride))

    # ------------------------------------------------------------------
    # Public JIT launch
    # ------------------------------------------------------------------

    @cute.jit
    def __call__(
        self,
        activation: cute.Tensor,          # (T, hidden) fp8 or uint8
        activation_sf: cute.Tensor,       # (T, sf_uint32_per_token) float32
        topk_idx: cute.Tensor,            # (T, num_topk) int64 or int32
        topk_weights: cute.Tensor,        # (T, num_topk) float32
        local_workspace: cute.Pointer,    # uint8 gmem base
        shared_workspace: cute.Pointer,   # uint8 gmem base
        peer_rank_ptr_mapper_host,        # SymBufferHost
        stream,
    ) -> None:
        peer_rank_ptr_mapper = peer_rank_ptr_mapper_host.make_device_obj()
        local_rank = Int32(peer_rank_ptr_mapper_host.rank_idx)

        # Reinterpret activation as (T, hidden) Uint8 for 1D TMA byte copies.
        act_u8 = cute.make_tensor(
            cute.recast_ptr(activation.iterator, dtype=Uint8),
            cute.make_layout(
                (self.max_tokens_per_rank, self.hidden_bytes),
                stride=(self.hidden_bytes, 1),
            ),
        )

        self._kernel(
            act_u8,
            activation_sf,
            topk_idx,
            topk_weights,
            local_rank,
            local_workspace,
            shared_workspace,
            peer_rank_ptr_mapper,
        ).launch(
            grid=[self.grid_cta_count, 1, 1],
            block=[self.THREADS_PER_CTA, 1, 1],
            cluster=(1, 1, 1),
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.pdl_first,
        )

    @cute.jit
    def launch_standalone_tail(
        self,
        local_workspace: cute.Pointer,
        shared_workspace: cute.Pointer,
        peer_rank_ptr_mapper_host,
        stream,
    ) -> None:
        """Standalone tail kernel for unit-testing multi-iteration comm without main kernel."""
        peer_rank_ptr_mapper = peer_rank_ptr_mapper_host.make_device_obj()
        self._standalone_tail_kernel(
            local_workspace,
            shared_workspace,
            peer_rank_ptr_mapper,
        ).launch(
            grid=[1, 1, 1],
            block=[self.THREADS_PER_CTA, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def _standalone_tail_kernel(
        self,
        local_workspace: cute.Pointer,
        shared_workspace: cute.Pointer,
        peer_rank_ptr_mapper,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        block_dim_x, _, _ = cute.arch.block_dim()
        local_zero = self._make_typed_view(
            local_workspace, 0, cutlass.Int32, (self.local_zero_i32_count,), (1,), 16
        )
        shared_zero = self._make_typed_view(
            shared_workspace, 0, cutlass.Int32, (self.shared_zero_i32_count,), (1,), 16
        )
        epoch_tensor = self._view_local(local_workspace, "tail_epoch")
        signal_tensor = self._view_shared(shared_workspace, "tail_signal")
        self._tail.reset_prefix_zero(local_zero, shared_zero, tidx, block_dim_x)
        cute.arch.sync_threads()
        if tidx == Int32(0):
            epoch = self._tail.read_epoch(epoch_tensor)
            self._tail.cross_rank_barrier(
                epoch_tensor, signal_tensor, peer_rank_ptr_mapper, epoch
            )

    # ------------------------------------------------------------------
    # Main comm kernel entry & role dispatch
    # ------------------------------------------------------------------

    @cute.kernel
    def _kernel(
        self,
        activation_u8: cute.Tensor,
        activation_sf: cute.Tensor,
        topk_idx: cute.Tensor,
        topk_weights: cute.Tensor,
        local_rank: Int32,
        local_workspace: cute.Pointer,
        shared_workspace: cute.Pointer,
        peer_rank_ptr_mapper,
    ) -> None:
        cta_idx, _, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()

        @cute.struct
        class CommSmemStorage:
            buf: cute.struct.Align[
                cute.struct.MemRange[Uint8, self._smem_total_bytes], 128
            ]

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(CommSmemStorage)
        smem_base = storage.buf.data_ptr()

        if cutlass.const_expr(self.pdl_first):
            cute.arch.griddepcontrol_wait()

        is_w0 = cute.arch.make_warp_uniform(tidx // Int32(32)) == Int32(0)

        # Wait until the previous call's main-kernel tail has reset tail-reset
        # counters and advanced ``tail_epoch`` to match ``call_sync[0]``.
        epoch_tensor = self._view_local(local_workspace, "tail_epoch")
        call_sync = self._view_local(local_workspace, "call_sync")
        if is_w0:
            iket.range_push("pcomm.wait_epoch")
        if tidx == Int32(0):
            calls_done = cute.arch.load(
                call_sync.iterator, Int32, sem="relaxed", scope="gpu"
            )
            spin_wait(
                epoch_tensor.iterator,
                lambda v: v == calls_done,
                scope="gpu",
                fail_sleep_cycles=32,
            )
        cute.arch.sync_threads()
        if is_w0:
            iket.range_pop()

        # Release the PDL-dependent main kernel immediately so it can overlap
        # weight streaming with the cross-rank transfer.
        cute.arch.griddepcontrol_launch_dependents()

        epoch = self._tail.read_epoch(epoch_tensor)
        slot = epoch & Int32(1)
        call_tag = epoch + Int32(1)
        if call_tag == Int32(0):
            call_tag = Int32(2)

        if cta_idx < Int32(self.world_size):
            # Exchange CTA b: push topk/counts/scores to peer b, sort peer b's
            # incoming routes, and exit early to yield this SM to the main kernel.
            if is_w0:
                iket.range_push("pcomm.exchange")
            self._run_exchange(
                local_workspace,
                shared_workspace,
                peer_rank_ptr_mapper,
                local_rank,
                topk_idx,
                topk_weights,
                smem_base,
                cta_idx,
                tidx,
                slot,
                call_tag,
            )
            if is_w0:
                iket.range_pop()
                iket.range_push("pcomm.sort")
            self._run_sort(
                local_workspace,
                shared_workspace,
                smem_base,
                cta_idx,
                tidx,
                slot,
                call_tag,
            )
            if is_w0:
                iket.range_pop()
            if cutlass.const_expr(self.has_activation_sf and not self.compact_activation):
                if is_w0:
                    iket.range_push("pcomm.refine")
                self._run_refine(
                    local_workspace,
                    shared_workspace,
                    smem_base,
                    tidx,
                    slot,
                    call_tag,
                )
                if is_w0:
                    iket.range_pop()
            self._leave(local_workspace, tidx)
        else:
            if cta_idx == Int32(self.helper_cta_index):
                if is_w0:
                    iket.range_push("pcomm.helper")
                self._run_helper(
                    local_workspace,
                    shared_workspace,
                    smem_base,
                    tidx,
                    slot,
                    call_tag,
                )
                if is_w0:
                    iket.range_pop()
            else:
                pusher_idx = cta_idx - Int32(self.pusher_cta_begin)
                if is_w0:
                    iket.range_push("pcomm.pusher")
                self._run_pusher(
                    local_workspace,
                    shared_workspace,
                    peer_rank_ptr_mapper,
                    local_rank,
                    topk_idx,
                    activation_u8,
                    activation_sf,
                    smem_base,
                    pusher_idx,
                    tidx,
                    slot,
                    call_tag,
                )
                if is_w0:
                    iket.range_pop()
            if cutlass.const_expr(self.has_activation_sf or self.compact_activation):
                enters_refine = cutlass.Boolean(True)
                if cutlass.const_expr(not self.compact_activation):
                    enters_refine = cta_idx < Int32(
                        self.pusher_cta_begin + self.sf_pusher_cta_count
                    )
                if enters_refine:
                    if is_w0:
                        iket.range_push("pcomm.refine")
                    self._run_refine(
                        local_workspace,
                        shared_workspace,
                        smem_base,
                        tidx,
                        slot,
                        call_tag,
                    )
                    if is_w0:
                        iket.range_pop()
            self._leave(local_workspace, tidx)

    @cute.jit
    def _leave(self, local_workspace: cute.Pointer, tidx: Int32) -> None:
        cute.arch.sync_threads()
        if tidx == Int32(0):
            call_sync = self._view_local(local_workspace, "call_sync")
            arrived = cute.arch.atomic_add(
                call_sync.iterator + Int32(1), Int32(1), sem="acq_rel", scope="gpu"
            )
            if arrived == Int32(self.grid_cta_count - 1):
                cute.arch.store(
                    call_sync.iterator + Int32(1), Int32(0), sem="relaxed", scope="gpu"
                )
                calls_done = cute.arch.load(
                    call_sync.iterator, Int32, sem="relaxed", scope="gpu"
                )
                cute.arch.fence_acq_rel_gpu()
                cute.arch.store(
                    call_sync.iterator,
                    calls_done + Int32(1),
                    sem="relaxed",
                    scope="gpu",
                )

    # ------------------------------------------------------------------
    # Exchange role: send counts + route words + optional scores to peer b
    # ------------------------------------------------------------------

    @cute.jit
    def _run_exchange(
        self,
        local_workspace: cute.Pointer,
        shared_workspace: cute.Pointer,
        peer_rank_ptr_mapper,
        local_rank: Int32,
        topk_idx: cute.Tensor,
        topk_weights: cute.Tensor,
        smem_base: cute.Pointer,
        dst_rank: Int32,
        tidx: Int32,
        slot: Int32,
        call_tag: Int32,
    ) -> None:
        histogram = self._smem_tensor(
            smem_base,
            self._smem_exchange_hist_off,
            cutlass.Int32,
            (self.num_experts_per_rank,),
            (1,),
            align=16,
        )
        for b_round in cutlass.range_constexpr(
            _ceil_div(self.num_experts_per_rank, self.THREADS_PER_CTA)
        ):
            b = Int32(b_round * self.THREADS_PER_CTA) + tidx
            if b < Int32(self.num_experts_per_rank):
                histogram[b] = Int32(0)

        idx_elem_bytes = int(topk_idx.element_type.width) // 8
        idx_plane_bytes = self.routes_per_rank * idx_elem_bytes
        score_plane_bytes = self.routes_per_rank * 4

        if cutlass.const_expr(self.exchange_stage_in_smem):
            mbar_ptr = cute.make_ptr(
                Int64,
                smem_base.toint() + Int32(self._smem_exchange_mbar_off),
                AddressSpace.smem,
                assumed_align=8,
            )
            idx_stage = self._smem_tensor(
                smem_base,
                self._smem_exchange_idx_off,
                topk_idx.element_type,
                (self.routes_per_rank,),
                (1,),
                align=16,
            )
            if tidx == Int32(0):
                cute.arch.mbarrier_init(mbar_ptr, 1)
            cute.arch.mbarrier_init_fence()
            cute.arch.sync_threads()

            staged_bytes = idx_plane_bytes + (
                score_plane_bytes if self.apply_topk_in_fc1 else 0
            )
            if tidx == Int32(0):
                cute.arch.mbarrier_arrive_and_expect_tx(mbar_ptr, Int32(staged_bytes))
                tma_load_1d(
                    idx_stage.iterator,
                    topk_idx.iterator,
                    mbar_ptr,
                    Int32(idx_plane_bytes),
                )
                if cutlass.const_expr(self.apply_topk_in_fc1):
                    score_stage = self._smem_tensor(
                        smem_base,
                        self._smem_exchange_score_off,
                        cutlass.Float32,
                        (self.routes_per_rank,),
                        (1,),
                        align=16,
                    )
                    tma_load_1d(
                        score_stage.iterator,
                        topk_weights.iterator,
                        mbar_ptr,
                        Int32(score_plane_bytes),
                    )
            cute.arch.mbarrier_wait(mbar_ptr, 0)
        else:
            cute.arch.sync_threads()

        raw_indices_gmem = cute.make_tensor(
            topk_idx.iterator, cute.make_layout((self.routes_per_rank,))
        )
        dst_expert_begin = dst_rank * Int32(self.num_experts_per_rank)
        route_rounds = _ceil_div(self.routes_per_rank, self.THREADS_PER_CTA)
        route_words = cute.make_rmem_tensor((route_rounds,), cutlass.Int32)

        for r_round in cutlass.range_constexpr(route_rounds):
            route = Int32(r_round * self.THREADS_PER_CTA) + tidx
            route_words[r_round] = Int32(self.ROUTE_WORD_INVALID)
            if route < Int32(self.routes_per_rank):
                if cutlass.const_expr(self.exchange_stage_in_smem):
                    idx_stage = self._smem_tensor(
                        smem_base,
                        self._smem_exchange_idx_off,
                        topk_idx.element_type,
                        (self.routes_per_rank,),
                        (1,),
                        align=16,
                    )
                    raw_val = Int32(idx_stage[route])
                else:
                    raw_val = Int32(raw_indices_gmem[route])
                if raw_val >= Int32(0) and raw_val < Int32(self.num_total_experts):
                    local_e = raw_val - dst_expert_begin
                    if Uint32(local_e) < Uint32(self.num_experts_per_rank):
                        off_in_src = Int32(
                            cute.arch.atomic_add(
                                histogram.iterator + local_e,
                                Int32(1),
                                sem="relaxed",
                                scope="cta",
                            )
                        )
                        route_words[r_round] = (local_e << Int32(16)) | off_in_src
        cute.arch.sync_threads()

        # Publish counts and route words as LL words into peer's parity slot.
        tag_high = Int64(call_tag) << Int64(32)
        peer_offset = peer_rank_ptr_mapper.map(Int64(0), dst_rank, Int64(0))

        count_inbox = self._view_shared(shared_workspace, "count_ll_inbox")
        idx_inbox = self._view_shared(shared_workspace, "topk_index_inbox")
        score_inbox = self._view_shared(shared_workspace, "topk_score_inbox")

        count_slab_addr = (
            count_inbox[slot, local_rank, None].iterator.toint() + peer_offset
        )
        idx_slab_addr = (
            idx_inbox[slot, local_rank, None].iterator.toint() + peer_offset
        )
        score_slab_addr = (
            score_inbox[slot, local_rank, None].iterator.toint() + peer_offset
        )

        if cutlass.const_expr(self.apply_topk_in_fc1):
            if cutlass.const_expr(self.exchange_stage_in_smem):
                score_bits = self._smem_tensor(
                    smem_base,
                    self._smem_exchange_score_off,
                    cutlass.Int32,
                    (self.routes_per_rank,),
                    (1,),
                    align=16,
                )
            else:
                score_bits = cute.make_tensor(
                    cute.recast_ptr(topk_weights.iterator, dtype=cutlass.Int32),
                    cute.make_layout((self.routes_per_rank,)),
                )

        for b_round in cutlass.range_constexpr(
            _ceil_div(self.num_experts_per_rank, self.THREADS_PER_CTA)
        ):
            b = Int32(b_round * self.THREADS_PER_CTA) + tidx
            if b < Int32(self.num_experts_per_rank):
                c_val = Int64(histogram[b]) & Int64(0xFFFFFFFF)
                st_relaxed_sys_b64(
                    count_slab_addr + Int64(b) * Int64(8), tag_high | c_val
                )

        for r_round in cutlass.range_constexpr(route_rounds):
            route = Int32(r_round * self.THREADS_PER_CTA) + tidx
            if route < Int32(self.routes_per_rank):
                r_val = Int64(route_words[r_round]) & Int64(0xFFFFFFFF)
                st_relaxed_sys_b64(
                    idx_slab_addr + Int64(route) * Int64(8), tag_high | r_val
                )
                if cutlass.const_expr(self.apply_topk_in_fc1):
                    s_val = Int64(score_bits[route]) & Int64(0xFFFFFFFF)
                    st_relaxed_sys_b64(
                        score_slab_addr + Int64(route) * Int64(8), tag_high | s_val
                    )
        cute.arch.sync_threads()

    # ------------------------------------------------------------------
    # Sort role: decode peer b's incoming routes and scatter metadata
    # ------------------------------------------------------------------

    @cute.jit
    def _run_sort(
        self,
        local_workspace: cute.Pointer,
        shared_workspace: cute.Pointer,
        smem_base: cute.Pointer,
        src_rank: Int32,
        tidx: Int32,
        slot: Int32,
        call_tag: Int32,
    ) -> None:
        base_row = self._smem_tensor(
            smem_base,
            self._smem_sort_base_off,
            cutlass.Int32,
            (self.num_experts_per_rank,),
            (1,),
            align=16,
        )

        route_rounds = _ceil_div(self.routes_per_rank, self.THREADS_PER_CTA)
        buckets = cute.make_rmem_tensor((route_rounds,), cutlass.Int32)
        offsets = cute.make_rmem_tensor((route_rounds,), cutlass.Int32)

        idx_inbox = self._view_shared(shared_workspace, "topk_index_inbox")
        idx_slab_addr = idx_inbox[slot, src_rank, None].iterator.toint()
        present_invalid = (Int64(call_tag) << Int64(32)) | (
            Int64(self.ROUTE_WORD_INVALID) & Int64(0xFFFFFFFF)
        )

        for chunk_begin in cutlass.range_constexpr(
            0, route_rounds, self.SORT_POLL_CHUNK
        ):
            chunk_rounds = min(self.SORT_POLL_CHUNK, route_rounds - chunk_begin)
            words = cute.make_rmem_tensor((chunk_rounds,), Int64)
            addrs = cute.make_rmem_tensor((chunk_rounds,), Int64)
            for j in cutlass.range_constexpr(chunk_rounds):
                route = Int32((chunk_begin + j) * self.THREADS_PER_CTA) + tidx
                addrs[j] = idx_slab_addr + Int64(route) * Int64(8)
                words[j] = present_invalid
                if route < Int32(self.routes_per_rank):
                    words[j] = _load_ll_word_sys(addrs[j])
            _poll_ll_words_sys(words, addrs, chunk_rounds, call_tag)
            for j in cutlass.range_constexpr(chunk_rounds):
                rw = Int32(words[j] & Int64(0xFFFFFFFF))
                buckets[chunk_begin + j] = Int32(self.ROUTE_WORD_INVALID)
                offsets[chunk_begin + j] = Int32(0)
                if rw != Int32(self.ROUTE_WORD_INVALID):
                    buckets[chunk_begin + j] = rw >> Int32(16)
                    offsets[chunk_begin + j] = rw & Int32(0xFFFF)

        # Wait for Helper CTA to publish ``source_expert_base``.
        prefix_ready = self._view_local(local_workspace, "prefix_ready")
        if tidx == Int32(0):
            spin_wait(
                prefix_ready.iterator,
                lambda v: v == Int32(1),
                scope="gpu",
                fail_sleep_cycles=16,
            )
        cute.arch.sync_threads()

        src_expert_base = self._view_local(local_workspace, "source_expert_base")
        for b_round in cutlass.range_constexpr(
            _ceil_div(self.num_experts_per_rank, self.THREADS_PER_CTA)
        ):
            b = Int32(b_round * self.THREADS_PER_CTA) + tidx
            if b < Int32(self.num_experts_per_rank):
                base_row[b] = src_expert_base[src_rank, b]
        cute.arch.sync_threads()

        gather_index = self._view_local(local_workspace, "gather_index")
        token_metadata = self._view_local(local_workspace, "token_src_metadata")
        routed_scores = self._view_local(local_workspace, "l1_topk_weights_buffer")

        score_inbox = self._view_shared(shared_workspace, "topk_score_inbox")
        score_slab_addr = score_inbox[slot, src_rank, None].iterator.toint()
        dense_row_begin = src_rank * Int32(self.max_tokens_per_rank)
        tag_high = Int64(call_tag) << Int64(32)
        present_zero = tag_high

        for chunk_begin in cutlass.range_constexpr(
            0, route_rounds, self.SORT_POLL_CHUNK
        ):
            chunk_rounds = min(self.SORT_POLL_CHUNK, route_rounds - chunk_begin)
            if cutlass.const_expr(self.apply_topk_in_fc1):
                s_words = cute.make_rmem_tensor((chunk_rounds,), Int64)
                s_addrs = cute.make_rmem_tensor((chunk_rounds,), Int64)
                for j in cutlass.range_constexpr(chunk_rounds):
                    route = Int32((chunk_begin + j) * self.THREADS_PER_CTA) + tidx
                    s_addrs[j] = score_slab_addr + Int64(route) * Int64(8)
                    s_words[j] = present_zero
                    if buckets[chunk_begin + j] != Int32(self.ROUTE_WORD_INVALID):
                        s_words[j] = _load_ll_word_sys(s_addrs[j])
                _poll_ll_words_sys(s_words, s_addrs, chunk_rounds, call_tag)

            for j in cutlass.range_constexpr(chunk_rounds):
                r_round = chunk_begin + j
                route = Int32(r_round * self.THREADS_PER_CTA) + tidx
                b = buckets[r_round]
                if b != Int32(self.ROUTE_WORD_INVALID):
                    src_token = route // Int32(self.num_topk)
                    src_topk = route % Int32(self.num_topk)
                    pool_row = base_row[b] + offsets[r_round]
                    dense_row = dense_row_begin + src_token
                    gather_index[pool_row] = dense_row
                    token_metadata[pool_row] = TokenSrcMetadata(
                        src_rank=src_rank, src_token=src_token, src_topk=src_topk
                    )._pack()
                    if cutlass.const_expr(self.apply_topk_in_fc1):
                        routed_scores[pool_row] = _int32_bits_to_float32(
                            Int32(s_words[j] & Int64(0xFFFFFFFF))
                        )

        cute.arch.sync_threads()
        if tidx == Int32(0):
            metadata_ready = self._view_local(local_workspace, "metadata_ready")
            red_add_release_gpu_s32(metadata_ready.iterator, Int32(1))

    # ------------------------------------------------------------------
    # Helper role: fold counts -> sizes_ready -> prefixes -> prefix_ready
    # ------------------------------------------------------------------

    @cute.jit
    def _exclusive_prefix_smem(
        self,
        values_smem: cute.Tensor,
        out_prefix_smem: cute.Tensor,
        warp_totals: cute.Tensor,
        tidx: Int32,
        lane_idx: Int32,
        warp_idx: Int32,
    ) -> None:
        """Exclusive prefix sum over ``num_experts_per_rank`` (<= 256) Int32s in SMEM.

        Writes ``num_experts_per_rank + 1`` entries to ``out_prefix_smem`` where
        the last entry is the total sum.
        """
        E = self.num_experts_per_rank
        val = Int32(0)
        if tidx < Int32(E):
            val = values_smem[tidx]
        w_inc = _warp_inclusive_sum(val, lane_idx)
        if lane_idx == Int32(31):
            warp_totals[warp_idx] = w_inc
        cute.arch.sync_threads()

        # Warp 0 scans the 8 warp totals.
        if warp_idx == Int32(0):
            wt = Int32(0)
            if lane_idx < Int32(self.WARPS_PER_CTA):
                wt = warp_totals[lane_idx]
            wt_inc = _warp_inclusive_sum(wt, lane_idx)
            if lane_idx < Int32(self.WARPS_PER_CTA):
                warp_totals[lane_idx] = wt_inc
        cute.arch.sync_threads()

        warp_base = Int32(0)
        if warp_idx > Int32(0):
            warp_base = warp_totals[warp_idx - Int32(1)]
        excl = warp_base + w_inc - val
        if tidx < Int32(E):
            out_prefix_smem[tidx] = excl
        if tidx == Int32(0):
            out_prefix_smem[E] = warp_totals[self.WARPS_PER_CTA - 1]
        cute.arch.sync_threads()

    @cute.jit
    def _run_helper(
        self,
        local_workspace: cute.Pointer,
        shared_workspace: cute.Pointer,
        smem_base: cute.Pointer,
        tidx: Int32,
        slot: Int32,
        call_tag: Int32,
    ) -> None:
        lane_idx = tidx % Int32(32)
        warp_idx = cute.arch.make_warp_uniform(tidx // Int32(32))

        count_matrix = self._smem_tensor(
            smem_base,
            self._smem_helper_counts_off,
            cutlass.Int32,
            (self.world_size, self.num_experts_per_rank),
            (self.num_experts_per_rank, 1),
            align=16,
        )
        totals = self._smem_tensor(
            smem_base,
            self._smem_helper_totals_off,
            cutlass.Int32,
            (self.num_experts_per_rank,),
            (1,),
            align=16,
        )
        prefix_smem = self._smem_tensor(
            smem_base,
            self._smem_helper_prefix_off,
            cutlass.Int32,
            (self.num_experts_per_rank + 1,),
            (1,),
            align=16,
        )
        warp_totals = self._smem_tensor(
            smem_base,
            self._smem_helper_warp_totals_off,
            cutlass.Int32,
            (self.WARPS_PER_CTA,),
            (1,),
            align=16,
        )

        count_inbox = self._view_shared(shared_workspace, "count_ll_inbox")
        count_inbox_addr = count_inbox[slot, 0, None].iterator.toint()
        E = self.num_experts_per_rank

        if tidx < Int32(E):
            c_words = cute.make_rmem_tensor((self.world_size,), Int64)
            c_addrs = cute.make_rmem_tensor((self.world_size,), Int64)
            for s in cutlass.range_constexpr(self.world_size):
                c_addrs[s] = count_inbox_addr + Int64(s * E) * Int64(8) + Int64(tidx) * Int64(8)
                c_words[s] = _load_ll_word_sys(c_addrs[s])
            _poll_ll_words_sys(c_words, c_addrs, self.world_size, call_tag)
            expert_total = Int32(0)
            for s in cutlass.range_constexpr(self.world_size):
                sc = Int32(c_words[s] & Int64(0xFFFFFFFF))
                count_matrix[Int32(s), tidx] = sc
                expert_total = expert_total + sc
            totals[tidx] = expert_total
        cute.arch.sync_threads()

        # Publish ``expert_sizes`` first so main kernel scheduler can immediately
        # begin laying out tiles and prefetching FC1 weights.
        expert_sizes = self._view_local(local_workspace, "expert_sizes")
        if tidx < Int32(E):
            expert_sizes[tidx] = totals[tidx]
        cute.arch.sync_threads()
        if tidx == Int32(0):
            sizes_ready = self._view_local(local_workspace, "sizes_ready")
            red_add_release_gpu_s32(sizes_ready.iterator, Int32(1))

        # 1) Data expert base prefix (padded to token_padding_block; 0 -> 0).
        # Save each thread's expert count in a register before reusing ``totals``.
        t_val = Int32(0)
        if tidx < Int32(E):
            t_val = totals[tidx]

        # Data row prefix
        data_padded = ((t_val + Int32(self.token_padding_block - 1)) // Int32(self.token_padding_block)) * Int32(self.token_padding_block)
        if tidx < Int32(E):
            totals[tidx] = data_padded
        cute.arch.sync_threads()
        self._exclusive_prefix_smem(totals, prefix_smem, warp_totals, tidx, lane_idx, warp_idx)
        data_expert_base = self._view_local(local_workspace, "data_expert_base")
        data_base_reg = Int32(0)
        if tidx < Int32(E):
            data_base_reg = prefix_smem[tidx]
            data_expert_base[tidx] = data_base_reg

        # SF row prefix
        sf_padded = ((t_val + Int32(self.sf_padding_block - 1)) // Int32(self.sf_padding_block)) * Int32(self.sf_padding_block)
        if tidx < Int32(E):
            totals[tidx] = sf_padded
        cute.arch.sync_threads()
        self._exclusive_prefix_smem(totals, prefix_smem, warp_totals, tidx, lane_idx, warp_idx)
        sf_expert_base = self._view_local(local_workspace, "sf_expert_base")
        if tidx < Int32(E):
            sf_expert_base[tidx] = prefix_smem[tidx]

        # Refine block prefix (ceil_div(t_val, REFINE_BLOCK_ROWS); 0 -> 0)
        refine_blocks = (t_val + Int32(self.REFINE_BLOCK_ROWS - 1)) // Int32(self.REFINE_BLOCK_ROWS)
        if tidx < Int32(E):
            totals[tidx] = refine_blocks
        cute.arch.sync_threads()
        self._exclusive_prefix_smem(totals, prefix_smem, warp_totals, tidx, lane_idx, warp_idx)
        refine_block_prefix = self._view_local(local_workspace, "refine_block_prefix")
        if tidx < Int32(E):
            refine_block_prefix[tidx] = prefix_smem[tidx]
        if tidx == Int32(0):
            refine_block_prefix[E] = prefix_smem[E]

        # Deterministic per-(source_rank, expert) base in data row space.
        src_expert_base = self._view_local(local_workspace, "source_expert_base")
        if tidx < Int32(E):
            running = data_base_reg
            for s in cutlass.range_constexpr(self.world_size):
                src_expert_base[Int32(s), tidx] = running
                running = running + count_matrix[Int32(s), tidx]

        cute.arch.sync_threads()
        if tidx == Int32(0):
            prefix_ready = self._view_local(local_workspace, "prefix_ready")
            red_add_release_gpu_s32(prefix_ready.iterator, Int32(1))

    # ------------------------------------------------------------------
    # Pusher roles: SF LL pushers + data bulk pushers + single publisher
    # ------------------------------------------------------------------

    @cute.jit
    def _classify_tokens(
        self,
        topk_idx: cute.Tensor,
        role_warp_idx: Int32,
        lane_idx: Int32,
        role_warp_count: int,
    ) -> cute.Tensor:
        """Compute deduplicated destination-rank bitmasks for every token owned by this warp."""
        token_rounds = _ceil_div(self.max_tokens_per_rank, role_warp_count)
        topk_rounds = _ceil_div(self.num_topk, 32)
        masks = cute.make_rmem_tensor(
            (token_rounds, self.destination_mask_words), Uint32
        )
        for tr in cutlass.range_constexpr(token_rounds):
            token = role_warp_idx + Int32(tr * role_warp_count)
            for w in cutlass.range_constexpr(self.destination_mask_words):
                masks[tr, w] = Uint32(0)
            if token < Int32(self.max_tokens_per_rank):
                for kr in cutlass.range_constexpr(topk_rounds):
                    k = Int32(kr * 32) + lane_idx
                    if k < Int32(self.num_topk):
                        raw_e = Int32(topk_idx[token, k])
                        if raw_e >= Int32(0) and raw_e < Int32(self.num_total_experts):
                            dst_r = raw_e // Int32(self.num_experts_per_rank)
                            for w in cutlass.range_constexpr(self.destination_mask_words):
                                in_word = (dst_r >= Int32(w * 32)) & (
                                    dst_r < Int32((w + 1) * 32)
                                )
                                if in_word:
                                    masks[tr, w] = masks[tr, w] | (
                                        Uint32(1) << Uint32(dst_r - Int32(w * 32))
                                    )
                # Warp-reduce destination bitmask so every lane holds the full mask.
                for w in cutlass.range_constexpr(self.destination_mask_words):
                    m = masks[tr, w]
                    for step in cutlass.range_constexpr(5):
                        m = m | cute.arch.shuffle_sync_bfly(m, offset=1 << step)
                    masks[tr, w] = m
        return masks

    @cute.jit
    def _push_sf_bulk(
        self,
        shared_workspace: cute.Pointer,
        peer_rank_ptr_mapper,
        local_rank: Int32,
        destination_masks: cute.Tensor,
        activation_sf: cute.Tensor,
        role_warp_idx: Int32,
        lane_idx: Int32,
        role_warp_count: int,
        slot: Int32,
    ) -> None:
        """Push FP32 blockwise scale rows as 16B vectorized bulk stores to deduplicated peers."""
        vec4_cols = self.sf_vec4_cols
        vec4_rounds = self.sf_vec4_rounds
        plain_sf = self._view_shared(shared_workspace, "plain_sf")
        vals_lo = cute.make_rmem_tensor((vec4_rounds,), Int64)
        vals_hi = cute.make_rmem_tensor((vec4_rounds,), Int64)
        token_rounds = _ceil_div(self.max_tokens_per_rank, role_warp_count)

        for tr in cutlass.range_constexpr(token_rounds):
            token = role_warp_idx + Int32(tr * role_warp_count)
            any_dst = destination_masks[tr, 0]
            for w in cutlass.range_constexpr(1, self.destination_mask_words):
                any_dst = any_dst | destination_masks[tr, w]

            if any_dst != Uint32(0):
                src_row_addr = activation_sf[token, None].iterator.toint()
                for vr in cutlass.range_constexpr(vec4_rounds):
                    v_idx = Int32(vr * 32) + lane_idx
                    vals_lo[vr] = Int64(0)
                    vals_hi[vr] = Int64(0)
                    if v_idx < Int32(vec4_cols):
                        if cutlass.const_expr(
                            self.logical_sf_cols == self.sf_uint32_per_token
                        ):
                            base_off = Int64(v_idx) * Int64(16)
                            vals_lo[vr] = cute.arch.load(
                                cute.make_ptr(
                                    Int64,
                                    src_row_addr + base_off,
                                    AddressSpace.gmem,
                                    assumed_align=16,
                                ),
                                Int64,
                            )
                            vals_hi[vr] = cute.arch.load(
                                cute.make_ptr(
                                    Int64,
                                    src_row_addr + base_off + Int64(8),
                                    AddressSpace.gmem,
                                    assumed_align=8,
                                ),
                                Int64,
                            )
                        else:
                            c0 = v_idx * Int32(4)
                            lo_acc = Int64(0)
                            hi_acc = Int64(0)
                            for k in cutlass.range_constexpr(4):
                                ck = c0 + Int32(k)
                                if ck < Int32(self.logical_sf_cols):
                                    u32_v = cute.arch.load(
                                        cute.make_ptr(
                                            Uint32,
                                            src_row_addr + Int64(ck) * Int64(4),
                                            AddressSpace.gmem,
                                            assumed_align=4,
                                        ),
                                        Uint32,
                                    )
                                    u64_v = Int64(u32_v) & Int64(0xFFFFFFFF)
                                    if cutlass.const_expr(k == 0):
                                        lo_acc = lo_acc | u64_v
                                    elif cutlass.const_expr(k == 1):
                                        lo_acc = lo_acc | (u64_v << Int64(32))
                                    elif cutlass.const_expr(k == 2):
                                        hi_acc = hi_acc | u64_v
                                    else:
                                        hi_acc = hi_acc | (u64_v << Int64(32))
                            vals_lo[vr] = lo_acc
                            vals_hi[vr] = hi_acc

                dst_row_local_addr = plain_sf[
                    slot, local_rank, token, None
                ].iterator.toint()
                for dst_rank in cutlass.range_constexpr(self.world_size):
                    mw = dst_rank // 32
                    pbit = Uint32(1 << (dst_rank % 32))
                    if (destination_masks[tr, mw] & pbit) != Uint32(0):
                        peer_row_addr = peer_rank_ptr_mapper.map(
                            dst_row_local_addr, Int32(dst_rank), Int64(0)
                        )
                        for vr in cutlass.range_constexpr(vec4_rounds):
                            v_idx = Int32(vr * 32) + lane_idx
                            if v_idx < Int32(vec4_cols):
                                st_relaxed_sys_v2_b64(
                                    peer_row_addr + Int64(v_idx) * Int64(16),
                                    vals_lo[vr],
                                    vals_hi[vr],
                                )

    @cute.jit
    def _preload_first_row(
        self,
        activation_u8: cute.Tensor,
        data_stage: cute.Tensor,
        mbarriers: cute.Pointer,
        stage_state: pipeline.PipelineState,
        role_warp_idx: Int32,
        warp_idx: Int32,
    ) -> None:
        if role_warp_idx < Int32(self.max_tokens_per_rank):
            slot_mbar = mbarriers + (
                warp_idx * Int32(self.pusher_pipeline_depth) + stage_state.index
            )
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(
                    slot_mbar, Int32(self.hidden_bytes)
                )
                tma_load_1d(
                    data_stage[warp_idx, stage_state.index, None].iterator,
                    activation_u8[role_warp_idx, None].iterator,
                    slot_mbar,
                    Int32(self.hidden_bytes),
                )

    @cute.jit
    def _push_data_plane(
        self,
        peer_rank_ptr_mapper,
        local_rank: Int32,
        destination_masks: cute.Tensor,
        stage_state: pipeline.PipelineState,
        activation_u8: cute.Tensor,
        dense_activation: cute.Tensor,
        data_stage: cute.Tensor,
        mbarriers: cute.Pointer,
        role_warp_idx: Int32,
        warp_idx: Int32,
        role_warp_count: int,
        slot: Int32,
    ) -> pipeline.PipelineState:
        depth = self.pusher_pipeline_depth
        token_rounds = _ceil_div(self.max_tokens_per_rank, role_warp_count)

        for tr in cutlass.range_constexpr(token_rounds):
            token = role_warp_idx + Int32(tr * role_warp_count)
            any_dst = destination_masks[tr, 0]
            for w in cutlass.range_constexpr(1, self.destination_mask_words):
                any_dst = any_dst | destination_masks[tr, w]

            uses_slot = any_dst != Uint32(0)
            if cutlass.const_expr(tr == 0):
                uses_slot = token < Int32(self.max_tokens_per_rank)

            if uses_slot:
                slot_mbar = mbarriers + (warp_idx * Int32(depth) + stage_state.index)
                slot_stage = data_stage[warp_idx, stage_state.index, None]

                if cutlass.const_expr(tr != 0):
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            slot_mbar, Int32(self.hidden_bytes)
                        )
                        tma_load_1d(
                            slot_stage.iterator,
                            activation_u8[token, None].iterator,
                            slot_mbar,
                            Int32(self.hidden_bytes),
                        )
                cute.arch.mbarrier_wait(slot_mbar, stage_state.phase)

                dst_row_local_addr = dense_activation[
                    slot, local_rank, token, None
                ].iterator.toint()
                for dst_rank in cutlass.range_constexpr(self.world_size):
                    mw = dst_rank // 32
                    pbit = Uint32(1 << (dst_rank % 32))
                    if (destination_masks[tr, mw] & pbit) != Uint32(0):
                        peer_addr = peer_rank_ptr_mapper.map(
                            dst_row_local_addr, Int32(dst_rank), Int64(0)
                        )
                        with cute.arch.elect_one():
                            cp_async_bulk_s2g(
                                cute.make_ptr(
                                    Uint8,
                                    peer_addr,
                                    AddressSpace.gmem,
                                    assumed_align=16,
                                ),
                                slot_stage.iterator,
                                Int32(self.hidden_bytes),
                            )
                cute.arch.cp_async_bulk_commit_group()
                stage_state.advance()
            cute.arch.sync_warp()
            cute.arch.cp_async_bulk_wait_group(depth - 1, read=True)
        return stage_state

    @cute.jit
    def _publish_shared_ready_once(
        self,
        local_workspace: cute.Pointer,
        shared_workspace: cute.Pointer,
        peer_rank_ptr_mapper,
        lane_idx: Int32,
        counter_name: str,
    ) -> None:
        """Run one system fence and increment every peer's tail-reset ready counter."""
        epoch_tensor = self._view_local(local_workspace, "tail_epoch")
        signal_tensor = self._view_shared(shared_workspace, "tail_signal")
        ready_counter = self._view_shared(shared_workspace, counter_name)

        prev_done = self._tail.previous_done_observation(epoch_tensor, signal_tensor)
        if lane_idx == Int32(0):
            cute.arch.fence_acq_rel_sys()
        cute.arch.sync_warp()

        # Ensure every peer has reset its tail-reset counter from the previous
        # call before incrementing it for this call.
        if lane_idx < Int32(self.world_size):
            self._tail.wait_previous_done(epoch_tensor, signal_tensor, prev_done)
            cnt_addr = ready_counter.iterator.toint()
            peer_cnt_addr = peer_rank_ptr_mapper.map(cnt_addr, lane_idx, Int64(0))
            red_add_relaxed_sys_s32_raw(peer_cnt_addr, Int32(1))
            if cutlass.const_expr(self.world_size > 32):
                next_rank = lane_idx + Int32(32)
                if next_rank < Int32(self.world_size):
                    peer_cnt_addr = peer_rank_ptr_mapper.map(cnt_addr, next_rank, Int64(0))
                    red_add_relaxed_sys_s32_raw(peer_cnt_addr, Int32(1))

    @cute.jit
    def _run_data_pusher(
        self,
        local_workspace: cute.Pointer,
        shared_workspace: cute.Pointer,
        peer_rank_ptr_mapper,
        local_rank: Int32,
        topk_idx: cute.Tensor,
        activation_u8: cute.Tensor,
        smem_base: cute.Pointer,
        global_warp_idx: Int32,
        warp_idx: Int32,
        lane_idx: Int32,
        tidx: Int32,
        slot: Int32,
    ) -> None:
        if warp_idx == Int32(0):
            iket.range_push("pcomm.data_push")
        mbarriers = cute.make_ptr(
            Int64,
            smem_base.toint() + Int32(self._smem_pusher_mbar_off),
            AddressSpace.smem,
            assumed_align=8,
        )
        data_stage = self._smem_tensor(
            smem_base,
            self._smem_pusher_stage_off,
            Uint8,
            (self.WARPS_PER_CTA, self.pusher_pipeline_depth, self.hidden_bytes),
            (
                self.pusher_pipeline_depth * self.hidden_bytes,
                self.hidden_bytes,
                1,
            ),
            align=128,
        )
        if tidx < Int32(self.WARPS_PER_CTA * self.pusher_pipeline_depth):
            cute.arch.mbarrier_init(mbarriers + tidx, 1)
        cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()

        role_warp_count = self.data_pusher_cta_count * self.WARPS_PER_CTA
        data_warp_idx = global_warp_idx - Int32(
            self.sf_pusher_cta_count * self.WARPS_PER_CTA
        )
        stage_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.pusher_pipeline_depth
        )
        self._preload_first_row(
            activation_u8, data_stage, mbarriers, stage_state, data_warp_idx, warp_idx
        )
        dst_masks = self._classify_tokens(
            topk_idx, data_warp_idx, lane_idx, role_warp_count
        )
        dense_activation = self._view_shared(shared_workspace, "dense_activation")
        stage_state = self._push_data_plane(
            peer_rank_ptr_mapper,
            local_rank,
            dst_masks,
            stage_state,
            activation_u8,
            dense_activation,
            data_stage,
            mbarriers,
            data_warp_idx,
            warp_idx,
            role_warp_count,
            slot,
        )
        cute.arch.cp_async_bulk_wait_group(0)
        cute.arch.sync_threads()
        if warp_idx == Int32(0):
            iket.range_pop()
            is_last_data = Int32(1)
            if cutlass.const_expr(self.data_pusher_cta_count > 1):
                arrived = Int32(0)
                if lane_idx == Int32(0):
                    pushers_done = self._view_local(local_workspace, "pushers_done")
                    arrived = cute.arch.atomic_add(
                        pushers_done.iterator, Int32(1), sem="acq_rel", scope="gpu"
                    )
                arrived = cute.arch.shuffle_sync(arrived, offset=0)
                is_last_data = Int32(1) if arrived == Int32(self.data_pusher_cta_count - 1) else Int32(0)
            if is_last_data != Int32(0):
                iket.range_push("pcomm.pub_payload")
                self._publish_shared_ready_once(
                    local_workspace,
                    shared_workspace,
                    peer_rank_ptr_mapper,
                    lane_idx,
                    "token_data_ready",
                )
                iket.range_pop()
        cute.arch.sync_threads()

    @cute.jit
    def _run_pusher(
        self,
        local_workspace: cute.Pointer,
        shared_workspace: cute.Pointer,
        peer_rank_ptr_mapper,
        local_rank: Int32,
        topk_idx: cute.Tensor,
        activation_u8: cute.Tensor,
        activation_sf: cute.Tensor,
        smem_base: cute.Pointer,
        pusher_idx: Int32,
        tidx: Int32,
        slot: Int32,
        call_tag: Int32,
    ) -> None:
        warp_idx = cute.arch.make_warp_uniform(tidx // Int32(32))
        lane_idx = tidx % Int32(32)
        global_warp_idx = pusher_idx * Int32(self.WARPS_PER_CTA) + warp_idx

        if cutlass.const_expr(self.has_activation_sf):
            if pusher_idx < Int32(self.sf_pusher_cta_count):
                role_warp_count = self.sf_pusher_cta_count * self.WARPS_PER_CTA
                if warp_idx == Int32(0):
                    iket.range_push("pcomm.sf_push")
                dst_masks = self._classify_tokens(
                    topk_idx, global_warp_idx, lane_idx, role_warp_count
                )
                self._push_sf_bulk(
                    shared_workspace,
                    peer_rank_ptr_mapper,
                    local_rank,
                    dst_masks,
                    activation_sf,
                    global_warp_idx,
                    lane_idx,
                    role_warp_count,
                    slot,
                )
                cute.arch.sync_threads()
                if warp_idx == Int32(0):
                    iket.range_pop()
                if warp_idx == Int32(0):
                    is_last_sf = Int32(1)
                    if cutlass.const_expr(self.sf_pusher_cta_count > 1):
                        arrived = Int32(0)
                        if lane_idx == Int32(0):
                            sf_done = self._view_local(local_workspace, "sf_pushers_done")
                            arrived = cute.arch.atomic_add(
                                sf_done.iterator, Int32(1), sem="acq_rel", scope="gpu"
                            )
                        arrived = cute.arch.shuffle_sync(arrived, offset=0)
                        is_last_sf = Int32(1) if arrived == Int32(self.sf_pusher_cta_count - 1) else Int32(0)
                    if is_last_sf != Int32(0):
                        iket.range_push("pcomm.pub_sf")
                        self._publish_shared_ready_once(
                            local_workspace,
                            shared_workspace,
                            peer_rank_ptr_mapper,
                            lane_idx,
                            "sf_data_ready",
                        )
                        iket.range_pop()
                cute.arch.sync_threads()
            else:
                self._run_data_pusher(
                    local_workspace, shared_workspace, peer_rank_ptr_mapper,
                    local_rank, topk_idx, activation_u8, smem_base,
                    global_warp_idx, warp_idx, lane_idx, tidx, slot,
                )
        else:
            self._run_data_pusher(
                local_workspace, shared_workspace, peer_rank_ptr_mapper,
                local_rank, topk_idx, activation_u8, smem_base,
                global_warp_idx, warp_idx, lane_idx, tidx, slot,
            )

    # ------------------------------------------------------------------
    # Refine role: compact FP32 SF LL words into per-expert l1_sf_buffer
    # (and optionally compact dense_activation -> l1_token_buffer for Stage 2)
    # ------------------------------------------------------------------

    @cute.jit
    def _resolve_block_expert(
        self,
        block_prefix_smem: cute.Tensor,
        block_idx: Int32,
    ) -> Int32:
        """Find expert ``e`` such that ``prefix[e] <= block_idx < prefix[e + 1]``."""
        lo = Int32(0)
        hi = Int32(self.num_experts_per_rank)
        while lo + Int32(1) < hi:
            mid = (lo + hi) >> Int32(1)
            if block_prefix_smem[mid] <= block_idx:
                lo = mid
            else:
                hi = mid
        return lo

    @cute.jit
    def _run_refine(
        self,
        local_workspace: cute.Pointer,
        shared_workspace: cute.Pointer,
        smem_base: cute.Pointer,
        tidx: Int32,
        slot: Int32,
        call_tag: Int32,
    ) -> None:
        warp_idx = cute.arch.make_warp_uniform(tidx // Int32(32))
        lane_idx = tidx % Int32(32)
        E = self.num_experts_per_rank

        # Wait for helper prefixes, all sort CTAs (gather_index + metadata), and
        # all peer SF pushes once per CTA (eliminates per-element ld.acquire.sys).
        prefix_ready = self._view_local(local_workspace, "prefix_ready")
        metadata_ready = self._view_local(local_workspace, "metadata_ready")
        if tidx == Int32(0):
            spin_wait(
                prefix_ready.iterator,
                lambda v: v == Int32(1),
                scope="gpu",
                fail_sleep_cycles=16,
            )
            spin_wait(
                metadata_ready.iterator,
                lambda v: v == Int32(self.world_size),
                scope="gpu",
                fail_sleep_cycles=16,
            )
            if cutlass.const_expr(self.has_activation_sf):
                sf_data_ready = self._view_shared(shared_workspace, "sf_data_ready")
                spin_wait(
                    sf_data_ready.iterator,
                    lambda v: v == Int32(self.world_size),
                    scope="sys",
                    fail_sleep_cycles=16,
                )
                cute.arch.load(
                    sf_data_ready.iterator, Int32, sem="acquire", scope="sys"
                )
        cute.arch.sync_threads()

        # Stage small per-expert tables in SMEM.
        prefix_smem = self._smem_tensor(
            smem_base, self._smem_refine_prefix_off, cutlass.Int32, (E + 1,), (1,), align=16
        )
        sizes_smem = self._smem_tensor(
            smem_base, self._smem_refine_sizes_off, cutlass.Int32, (E,), (1,), align=16
        )
        data_base_smem = self._smem_tensor(
            smem_base, self._smem_refine_data_base_off, cutlass.Int32, (E,), (1,), align=16
        )
        sf_base_smem = self._smem_tensor(
            smem_base, self._smem_refine_sf_base_off, cutlass.Int32, (E,), (1,), align=16
        )

        refine_block_prefix = self._view_local(local_workspace, "refine_block_prefix")
        expert_sizes = self._view_local(local_workspace, "expert_sizes")
        data_expert_base = self._view_local(local_workspace, "data_expert_base")
        sf_expert_base = self._view_local(local_workspace, "sf_expert_base")

        if tidx < Int32(E):
            prefix_smem[tidx] = refine_block_prefix[tidx]
            sizes_smem[tidx] = expert_sizes[tidx]
            data_base_smem[tidx] = data_expert_base[tidx]
            sf_base_smem[tidx] = sf_expert_base[tidx]
        if tidx == Int32(0):
            prefix_smem[E] = refine_block_prefix[E]
        cute.arch.sync_threads()

        total_blocks = prefix_smem[E]
        gather_index = self._view_local(local_workspace, "gather_index")
        rows_per_warp = self.REFINE_BLOCK_ROWS // self.WARPS_PER_CTA
        blk_smem = self._smem_tensor(
            smem_base, self._smem_refine_blk_off, cutlass.Int32, (1,), (1,), align=16
        )

        if cutlass.const_expr(self.has_activation_sf):
            refine_work_counter = self._view_local(local_workspace, "refine_work_counter")
            fc1_sf_ready = self._view_local(local_workspace, "fc1_sf_ready")
            plain_sf = self._view_shared(shared_workspace, "plain_sf")
            plain_sf_base = plain_sf[slot, 0, 0, None].iterator.toint()
            l1_sf_buffer = self._view_local(local_workspace, "l1_sf_buffer")
            l1_sf_base = l1_sf_buffer.iterator.toint()

            # Claim 32-row refine blocks dynamically across participating CTAs.
            keep_going = cutlass.Boolean(True)
            while keep_going:
                if tidx == Int32(0):
                    claimed = cute.arch.atomic_add(
                        refine_work_counter.iterator, Int32(1), sem="relaxed", scope="gpu"
                    )
                    blk_smem[0] = claimed
                cute.arch.sync_threads()
                block_idx = blk_smem[0]
                if block_idx >= total_blocks:
                    keep_going = cutlass.Boolean(False)
                else:
                    e = self._resolve_block_expert(prefix_smem, block_idx)
                    blk_in_e = block_idx - prefix_smem[e]
                    e_size = sizes_smem[e]
                    e_data_base = data_base_smem[e]
                    e_sf_base = sf_base_smem[e]
                    row_start = blk_in_e * Int32(self.REFINE_BLOCK_ROWS)

                    # Each of the 8 warps handles 4 rows of this 32-row block via
                    # 128-bit L2-cached vectorized global-to-global copies.
                    for r_sub in cutlass.range_constexpr(rows_per_warp):
                        local_row = row_start + warp_idx * Int32(rows_per_warp) + Int32(r_sub)
                        if local_row < e_size:
                            data_row = e_data_base + local_row
                            sf_row = e_sf_base + local_row
                            dense_row = Int32(0)
                            if lane_idx == Int32(0):
                                dense_row = gather_index[data_row]
                            dense_row = cute.arch.shuffle_sync(dense_row, offset=0)
                            src_addr = plain_sf_base + Int64(dense_row) * Int64(
                                self.sf_bytes_per_token
                            )
                            dst_addr = l1_sf_base + Int64(sf_row) * Int64(
                                self.sf_bytes_per_token
                            )
                            _copy_128b_row_cg(
                                dst_addr, src_addr, self.sf_bytes_per_token, lane_idx
                            )

                    cute.arch.sync_threads()
                    if tidx == Int32(0):
                        red_add_release_gpu_s32(fc1_sf_ready.iterator + e, Int32(1))

            # Signal that this participating CTA has finished all SF refine work.
            cute.arch.sync_threads()
            if tidx == Int32(0):
                refine_ctas_done = self._view_local(local_workspace, "refine_ctas_done")
                red_add_release_gpu_s32(refine_ctas_done.iterator, Int32(1))

        # Optional Stage-2 transition: also compact dense_activation -> l1_token_buffer.
        if cutlass.const_expr(self.compact_activation):
            token_data_ready = self._view_shared(shared_workspace, "token_data_ready")
            if tidx == Int32(0):
                spin_wait(
                    token_data_ready.iterator,
                    lambda v: v == Int32(self.world_size),
                    scope="sys",
                    fail_sleep_cycles=16,
                )
            cute.arch.sync_threads()

            compact_work = self._view_local(local_workspace, "compact_act_work_counter")
            compact_done = self._view_local(local_workspace, "compact_act_done")
            dense_act = self._view_shared(shared_workspace, "dense_activation")
            dense_act_base = dense_act[slot, 0, 0, None].iterator.toint()
            l1_tok_buf = self._view_local(local_workspace, "l1_token_buffer")
            l1_tok_base = l1_tok_buf.iterator.toint()

            keep_compact = cutlass.Boolean(True)
            while keep_compact:
                if tidx == Int32(0):
                    claimed = cute.arch.atomic_add(
                        compact_work.iterator, Int32(1), sem="relaxed", scope="gpu"
                    )
                    blk_smem[0] = claimed
                cute.arch.sync_threads()
                block_idx = blk_smem[0]
                if block_idx >= total_blocks:
                    keep_compact = cutlass.Boolean(False)
                else:
                    e = self._resolve_block_expert(prefix_smem, block_idx)
                    blk_in_e = block_idx - prefix_smem[e]
                    e_size = sizes_smem[e]
                    e_data_base = data_base_smem[e]
                    row_start = blk_in_e * Int32(self.REFINE_BLOCK_ROWS)

                    for r_sub in cutlass.range_constexpr(rows_per_warp):
                        local_row = row_start + warp_idx * Int32(rows_per_warp) + Int32(r_sub)
                        if local_row < e_size:
                            data_row = e_data_base + local_row
                            dense_row = Int32(0)
                            if lane_idx == Int32(0):
                                dense_row = gather_index[data_row]
                            dense_row = cute.arch.shuffle_sync(dense_row, offset=0)
                            src_addr = dense_act_base + Int64(dense_row) * Int64(self.hidden_bytes)
                            dst_addr = l1_tok_base + Int64(data_row) * Int64(self.hidden_bytes)
                            _copy_128b_row_cg(dst_addr, src_addr, self.hidden_bytes, lane_idx)
                    cute.arch.sync_threads()

            # Last participating CTA (helper + pushers = 1 + pusher_cta_count) marks
            # ``compact_act_done = 1`` after all blocks are compacted.
            if tidx == Int32(0):
                red_add_release_gpu_s32(compact_done.iterator, Int32(1))
