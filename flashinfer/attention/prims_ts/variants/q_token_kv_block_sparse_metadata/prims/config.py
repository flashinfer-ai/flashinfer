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

"""Compile-time configuration and eligibility checks for NVFP4 QSA prims kernels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Nvfp4PrimsConfig:
    """Compile-time parameters for one prims QSA NVFP4 specialization."""

    tile_q: int  # 64 or 128
    heads_q_per_kv: int  # 16 (16Q/1KV) or 8 (16Q/2KV)
    num_kv_heads: int  # 1 or 2
    group_size: int  # 1, 2, 4, 8, 16
    interleaved_kv: bool  # True = rows (144 B/tok), False = sep (128+16 B/tok)
    is_direct_q1: bool  # True = G1 direct resolution from indexer inputs
    pos_is_i64: bool  # True if direct_q1 query_positions is int64
    query_major_memberships: bool  # True for G=2..8 query-major uint32 planes
    membership_planes: int  # 1 for G<=8, 2 for G=16
    use_persistent: bool  # True = CLC persistent scheduler
    use_route_order: bool  # True = longest-first route_order at seq_lens[routes:]
    use_split_kv: bool  # True = split-KV writing normalized partial_o + LSE
    splits_kv: int  # configured split count (1 if not split)
    use_pdl: bool  # True = PDL wait on metadata + launch dependents if split
    flat_locator_heads: int  # 1 or num_kv_heads for rows flat gather4 locators
    sep_sw128_4d: bool = False  # False = 8x gather4 payload; True = 32x 4D SW128
    storage_page_size: int = (
        128  # any positive multiple of block=4 (16/32/64/128/1088/3744/...)
    )
    is_nhd_kv: bool = (
        False  # False = compact HND (2D gather4), True = compact NHD (3D tile TMA)
    )
    is_fixed_q1: bool = (
        False  # True = fixed-Q G=1 (q_row = route_idx, fixed-shape G=1 decode)
    )
    enable_tail_split: bool = (
        False  # True only for P>=32K multi-wave persistent Q64/Q128
    )
    enable_adaptive_wf: bool = (
        False  # True for 1-wave 152-SM minimax water-filling split-KV (M=64..512)
    )

    @property
    def subpages_per_page(self) -> int:
        return self.storage_page_size // 4

    @property
    def is_pow2_subpages(self) -> bool:
        sp = self.storage_page_size // 4
        return sp > 0 and (sp & (sp - 1)) == 0

    @property
    def subpage_shift(self) -> int:
        return (self.storage_page_size // 4).bit_length() - 1

    @property
    def subpage_mask(self) -> int:
        return (self.storage_page_size // 4) - 1

    @property
    def use_adaptive_wf(self) -> bool:
        return (
            self.enable_adaptive_wf
            and self.use_split_kv
            and (not self.use_persistent)
            and (not self.is_direct_q1)
        )

    @property
    def use_cluster_dsmem_reduce(self) -> bool:
        # Cooperative Cluster-DSMEM split-KV reduction across ALL S CTAs!
        # On GB300 (152 SMs), cluster_size=8 caps at 15 resident clusters, while
        # S<=6 fits up to 23..76 clusters in 1 wave. For G=1, S>=8 stays on 1-pass
        # L2 fused reduction (128 CTAs in 1 wave for M=16); for G>=2, selection.py
        # guarantees 1-wave cluster fit for every S in 2..8!
        if self.use_adaptive_wf:
            return False
        if not (self.use_split_kv and (not self.use_persistent)):
            return False
        if self.is_direct_q1:
            return (2 <= self.splits_kv <= 6) or (self.splits_kv in (8, 16))
        return 2 <= self.splits_kv <= 8

    @property
    def use_fused_split_reduce(self) -> bool:
        # True when this kernel reduces splits internally (Cluster-DSMEM, Adaptive WF-152,
        # or 16-warp 1-pass L2 reduction for S <= 32), skipping reduction.py.
        return (
            self.use_cluster_dsmem_reduce
            or self.use_adaptive_wf
            or (
                self.use_split_kv and (not self.use_persistent) and self.splits_kv <= 32
            )
        )

    @property
    def use_3warp_sep_loader(self) -> bool:
        # Offload 8 sep scale gather4 TMAs onto Warp 15 on ALL multi-tile launches
        # (persistent with early t=n_tiles-3 CLC inside Warp 15, grouped G>=2, split-KV G=1).
        # Keep 2-warp loader only on 1-tile non-persistent G=1.
        return (
            (not self.interleaved_kv)
            and (not self.is_nhd_kv)
            and (not self.sep_sw128_4d)
            and (not self.use_persistent)
            and (self.use_split_kv or not self.is_direct_q1)
        )

    @property
    def use_tail_split(self) -> bool:
        return (
            self.enable_tail_split
            and self.use_persistent
            and (not self.use_split_kv)
            and (not self.is_direct_q1)
            and (self.tile_q in (64, 128))
        )

    @property
    def num_q_stages(self) -> int:
        return 2 if (self.tile_q == 64 and self.use_persistent) else 1

    @property
    def num_xf_stages(self) -> int:
        return 4 if (self.tile_q == 64 and not self.use_persistent) else 3

    @property
    def num_raw_stages(self) -> int:
        return 3

    @property
    def q_tma_tokens(self) -> int:
        return min(self.group_size, self.tile_q // self.heads_q_per_kv)

    @property
    def q_stage_bytes(self) -> int:
        # 4 slabs of (tile_q x 64 BF16 = tile_q * 128 bytes)
        return self.tile_q * 256 * 2

    @property
    def q_tma_tx_bytes(self) -> int:
        # Exact bytes written by the 4 Q TMA copies
        return 4 * self.q_tma_tokens * self.heads_q_per_kv * 64 * 2

    @property
    def raw_tma_tx_bytes(self) -> int:
        # Exact TMA bytes transferred per KV128 tile: 128 tokens x 144 B = 18,432 B
        return 128 * 144

    @property
    def raw_stage_bytes(self) -> int:
        # HND: 128 tokens x 144 B = 18,432 B; NHD: 32 frags x 640 B (rows) or 16384+32x128 B (sep) = 20,480 B (128B-aligned)
        return 20480 if (self.is_nhd_kv and self.interleaved_kv) else (128 * 144)

    @property
    def xf_stage_bytes(self) -> int:
        # D128 half-stage: 2 slabs x (128 tokens x 64 BF16 x 2 B) = 32,768 B
        return 32768

    @property
    def smem_q_offset(self) -> int:
        return 0

    @property
    def smem_xf_offset(self) -> int:
        return self.smem_q_offset + self.num_q_stages * self.q_stage_bytes

    @property
    def smem_raw_offset(self) -> int:
        return self.smem_xf_offset + self.num_xf_stages * self.xf_stage_bytes

    @property
    def smem_meta_offset(self) -> int:
        return self.smem_raw_offset + self.num_raw_stages * self.raw_stage_bytes

    @property
    def total_smem_bytes(self) -> int:
        # 2 KiB for mbarriers, tmem_addr, CLC response, work ring
        return self.smem_meta_offset + 2048


# Lazy rebase margin in log2 units (2^16 = 65,536; BF16/FP32 max = 3.39e38).
_LAZY_REBASE_MARGIN_LOG2 = 16.0
_NEG_INF_SCORE = -3.4028234663852886e38  # -FLT_MAX

# TMEM column layout (512 / 512 columns):
#   O  : cols [0, 256)    (256 FP32 cols = D256)
#   S0 : cols [256, 384)  (128 FP32 cols; in-place BF16 P0 at [256, 320))
#   S1 : cols [384, 512)  (128 FP32 cols; in-place BF16 P1 at [384, 448))
_TMEM_O_COL = 0
_TMEM_S0_COL = 256
_TMEM_S1_COL = 384
_TMEM_TOTAL_COLS = 512

# Meta SMEM layout (relative to smem_meta_offset, 2048 bytes):
#   [0..287]    : mbarriers (up to 36 x Int64 = 288 B)
#   [288..303]  : tmem_addr_smem (Int32 at +288)
#   [304..319]  : clc_resp_smem (16-byte aligned, 16 B)
#   [320..383]  : work_ring[2] x 8 Int32 = 64 B
_META_MBAR_OFF = 0
_META_TMEM_OFF = 304
_META_CLC_OFF = 320
_META_WORK_OFF = 336
_META_INIT_WORK_OFF = 400
_META_EPI_FLAG_OFF = 432

# Mbarrier indices inside meta mbar array:
#   0..1   : mb_q_full[0..1]
#   2..3   : mb_q_empty[0..1]
#   4..6   : mb_raw_full[0..2]
#   7..9   : mb_raw_empty[0..2]
#   10..13 : mb_xf_full[0..3]
#   14..17 : mb_xf_empty[0..3]
#   18..19 : mb_s_full[0..1]
#   20..21 : mb_p_lo[0..1]   (full P for Q64; first 64 keys for Q128)
#   22..23 : mb_pv_done[0..1]
#   24     : mb_o_empty
#   25..26 : mb_work_full[0..1]
#   27..28 : mb_work_empty[0..1]
#   29     : mb_clc
#   30     : mb_clc_go
#   31..32 : mb_p_hi[0..1]   (second 64 keys for Q128 2x64 P streaming)
_MB_Q_FULL = 0
_MB_Q_EMPTY = 2
_MB_RAW_FULL = 4
_MB_RAW_EMPTY = 7
_MB_XF_FULL = 10
_MB_XF_EMPTY = 14
_MB_S_FULL = 18
_MB_P_FULL = 20
_MB_PV_DONE = 22
_MB_O_EMPTY = 24
_MB_WORK_FULL = 25
_MB_WORK_EMPTY = 27
_MB_CLC = 29
_MB_CLC_GO = 30
_MB_P_HI = 31
_MB_SF_FULL = 33
_NUM_MBARS = 36

_WORK_STRIDE_I32 = (
    8  # (route_idx, h_k, seq_len_kv, q_tok_off, q_len, is_valid, req, vis)
)


# ---------------------------------------------------------------------------
# Low-level PTX / Inline Helpers (Unbroken Scheduling Regions)
# ---------------------------------------------------------------------------


def supports_nvfp4_prims(
    compile_spec: Any,
    cfg: Any,
) -> bool:
    """Return whether ``compile_spec`` is served by the prims NVFP4 kernel."""
    if not (
        cfg.use_q_token_kv_block_sparse_route
        and cfg.uses_keeps_transformed_kv
        and compile_spec.q_dtype_key == "bfloat16"
        and compile_spec.k_dtype_key == "float4_e2m1fn"
        and compile_spec.v_dtype_key == "float4_e2m1fn"
        and compile_spec.out_dtype_key == "bfloat16"
        and compile_spec.head_dim == 256
        and compile_spec.page_size == 4
        and cfg.effective_storage_tokens_per_page >= 4
        and cfg.effective_storage_tokens_per_page % 4 == 0
        and cfg.tile_size_q in (64, 128)
        and cfg.tile_size_kv == 128
        and cfg.shares_sparse_pattern
        and compile_spec.kv_cache_layout in ("HND", "NHD")
        and not cfg.use_attention_sinks
        and cfg.lse_mode == "none"
        and not cfg.use_sliding_window_causal
        and not compile_spec.scale_types[0]
        and not compile_spec.scale_types[1]
        and not cfg.use_cluster_smem_reduction
    ):
        return False
    if cfg.use_split_kv and (
        not cfg.use_separate_reduction_kernel or cfg.use_persistent_scheduler
    ):
        return False
    dq1 = compile_spec.direct_q1_spec
    if dq1 is not None:
        if (
            dq1.kv_block_size != 4
            or not dq1.count_current_block_in_topk
            or (dq1.fixed_query_layout and dq1.fixed_query_len != 1)
        ):
            return False
    elif not cfg.use_variable_seqlens_q:
        return False
    if (
        compile_spec.kv_cache_layout == "HND"
        and not cfg.use_nvfp4_interleaved_kv
        and cfg.flat_nvfp4_scale_num_heads == 0
    ):
        return False
    return True


def make_nvfp4_prims_config(compile_spec: Any, cfg: Any) -> Nvfp4PrimsConfig:
    """Build the prims compile-time config from ``DecodeCompileSpec``."""
    dq1 = compile_spec.direct_q1_spec
    heads_q_per_kv = compile_spec.num_qo_heads // compile_spec.num_kv_heads
    return Nvfp4PrimsConfig(
        tile_q=int(cfg.tile_size_q),
        heads_q_per_kv=int(heads_q_per_kv),
        num_kv_heads=int(compile_spec.num_kv_heads),
        group_size=1
        if dq1 is not None
        else int(cfg.tile_size_q) // int(heads_q_per_kv),
        interleaved_kv=bool(cfg.use_nvfp4_interleaved_kv),
        is_direct_q1=dq1 is not None,
        pos_is_i64=(dq1 is not None and dq1.position_dtype_key == "int64"),
        query_major_memberships=bool(cfg.query_major_memberships),
        membership_planes=int(cfg.page_membership_planes),
        use_persistent=bool(cfg.use_persistent_scheduler),
        use_route_order=bool(cfg.uses_longest_first_route_order),
        use_split_kv=bool(cfg.use_split_kv),
        splits_kv=int(cfg.splits_kv) if cfg.use_split_kv else 1,
        use_pdl=bool(cfg.use_pdl),
        flat_locator_heads=int(cfg.flat_native_kv_num_heads)
        if cfg.use_flat_native_kv_tma
        else 1,
        sep_sw128_4d=False,
        storage_page_size=int(cfg.effective_storage_tokens_per_page),
        is_nhd_kv=(
            compile_spec.kv_cache_layout == "NHD" and int(compile_spec.num_kv_heads) > 1
        ),
        is_fixed_q1=(dq1 is not None and bool(dq1.fixed_query_layout)),
    )
