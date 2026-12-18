"""Combine-deduplicating token communication: dispatch as in token_comm, combine reduces a token's expert copies
on the destination rank and pushes one row per (src_rank, src_token)."""

import dataclasses
import math
import os
from typing import Callable, ClassVar, Literal, Optional, Tuple, Union

import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils
from cutlass.cute.typing import AddressSpace
from cutlass.cutlass_dsl import Boolean, Int32, Int64
from cutlass.utils.blockscaled_layout import tile_atom_to_shape_SF

from ...api import ImplDesc, KernelComponent, OptionalRequirement, ProblemDesc
from ...helpers.device_workspace import DeviceWorkspace
from ...helpers.dsl_helpers import mark_alignment, smem_exclusive_prefix
from ...helpers.flag_batch import make_flag_batch_tracker
from ...helpers.iket_compat import iket
from ...helpers.software_sync import NvlinkBarrier
from ...helpers.ptx_helpers import (
    cp_async_bulk_s2g,
    cp_reduce_async_bulk_add_bf16_s2g,
    cp_reduce_async_bulk_add_u32_s2g,
    nanosleep,
    red_add_relaxed_gpu_s32,
    red_add_relaxed_sys_s32,
    red_add_release_gpu_s32,
    cvt_rn_bf16x2_f32x2,
    f32x2_pack,
    fma_rn_f32x2_bf16x2,
    fma_rn_f32x2_bf16x2_unpacked,
    stg_b64,
    stg_f32,
    tma_load_1d,
)
from ...helpers.smem_workspace import SmemWorkspace
from ...helpers.utils import ceil_div, round_up, worst_case_padded_rows
from ...quant_def import CombineFormat, QuantKind
from ..token_protocol import TokenSrcMetadata
from .symmetric_buffer import SymmetricBufferDevice


from .token_comm import DEFAULT_POOL_SOURCE_INTERLEAVE, TokenCommNonDeterministic  # noqa: E402
from .token_comm import (  # noqa: E402
    poll_ll_record,
    poll_ll_record_and_score,
    store_ll_word_b32,
    store_ll_word_b64,
)



@dataclasses.dataclass(frozen=True)
class _CopyInfo:
    """Per-route order and count-minus-one, packed into two eight-bit fields."""

    dst_order_id: Int32
    dst_token_cnt: Int32

    FIELD_BITS: ClassVar[int] = 8
    FIELD_MASK: ClassVar[int] = (1 << FIELD_BITS) - 1

    def pack(self) -> Int32:
        return self.dst_order_id | ((self.dst_token_cnt - Int32(1)) << Int32(self.FIELD_BITS))

    @classmethod
    def unpack(cls, packed: Int32) -> "_CopyInfo":
        return cls(
            dst_order_id=packed & Int32(cls.FIELD_MASK),
            dst_token_cnt=((packed >> Int32(cls.FIELD_BITS)) & Int32(cls.FIELD_MASK)) + Int32(1),
        )




@dataclasses.dataclass(frozen=True)
class DedupCopyLayout:
    """Order-buffer and fold-staging layout for multi-copy groups.

    Groups with ``dst_token_cnt <= copy_slots`` store copy ``k`` in slot ``k`` of their order-buffer block
    ``[T, R, chunks_per_row, copy_slots, chunk]``. When ``copy_slots < topk``, groups with more copies fold
    sequentially through ``fold_staging_region`` (ring of whole token blocks) into an fp32 running sum held
    in the first ``fold_sum_slots`` slots of their order-buffer block.
    """

    world_size: int
    topk: int
    copy_slots: int
    chunk_bytes: int
    chunks_per_row: int
    fold_staging_blocks: int = 0
    tokens_per_block: int = 0

    fold_staging_region: ClassVar[str] = "nvlink.token_comm_dedup.fc2_fold_staging"
    fold_sum_slots: ClassVar[int] = 2

    def __post_init__(self) -> None:
        if min(self.world_size, self.topk, self.copy_slots, self.chunk_bytes, self.chunks_per_row) <= 0:
            raise ValueError("DedupCopyLayout requires positive world_size, topk, copy_slots, chunk_bytes, chunks_per_row.")
        if self.copy_slots > self.topk:
            raise ValueError(f"DedupCopyLayout: copy_slots {self.copy_slots} exceeds topk {self.topk}.")
        fewer = self.copy_slots < self.topk
        if fewer and self.copy_slots < self.fold_sum_slots:
            raise ValueError(f"DedupCopyLayout: copy_slots {self.copy_slots} must be >= {self.fold_sum_slots} when < topk.")
        if (self.fold_staging_blocks > 0) != fewer or (self.tokens_per_block > 0) != fewer:
            raise ValueError("DedupCopyLayout: fold_staging_blocks and tokens_per_block must be positive iff copy_slots < topk.")

    @property
    def row_bytes(self) -> int:
        return self.chunks_per_row * self.chunk_bytes

    @property
    def order_block_bytes(self) -> int:
        return self.copy_slots * self.row_bytes

    def group_index(self, record, index_type=Int64):
        return index_type(record.src_token) * index_type(self.world_size) + index_type(record.src_rank)

    def group_source(self, group_index: Int32) -> Tuple[Int32, Int32]:
        src_token = group_index // Int32(self.world_size)
        return src_token, group_index - src_token * Int32(self.world_size)

    def order_slot(self, chunk_row, copy):
        index_type = type(chunk_row)
        return chunk_row * index_type(self.copy_slots) + index_type(copy)

    def group_folds(self, record):
        return record.dst_token_cnt > Int32(self.copy_slots)

    def fold_staging_row(self, token_block: Int32, token_in_block: Int32) -> Int32:
        return (token_block % Int32(self.fold_staging_blocks)) * Int32(self.tokens_per_block) + token_in_block


@dataclasses.dataclass(frozen=True)
class _SortedElement:
    """Sort-buffer element: Int128 ``[flat_topk_index | copy_info | topk_score | pad]`` with scores, else Int64
    ``[flat_topk_index | copy_info]``; ``flat_topk_index = token * topk + slot``."""

    flat_topk_index: Int32
    copy_info: Int32
    topk_score: Optional[cutlass.Float32]

    @staticmethod
    def storage_type(with_score: bool):
        return cutlass.Int128 if with_score else cutlass.Int64

    def pack(self) -> Union[cutlass.Int128, Int64]:
        if cutlass.const_expr(self.topk_score is None):
            scratch = cute.make_rmem_tensor((2,), cutlass.Int32)
            scratch[0] = self.flat_topk_index
            scratch[1] = self.copy_info
            return cute.recast_tensor(scratch, cutlass.Int64)[0]
        scratch = cute.make_rmem_tensor((4,), cutlass.Int32)
        scratch[0] = self.flat_topk_index
        scratch[1] = self.copy_info
        cute.recast_tensor(scratch, cutlass.Float32)[2] = self.topk_score
        return cute.recast_tensor(scratch, cutlass.Int128)[0]

    @classmethod
    def from_packed(cls, packed: Union[cutlass.Int128, Int64]) -> "_SortedElement":
        if cutlass.const_expr(type(packed).width == 64):
            scratch = cute.make_rmem_tensor((2,), cutlass.Int32)
            cute.recast_tensor(scratch, cutlass.Int64)[0] = packed
            return cls(flat_topk_index=scratch[0], copy_info=scratch[1], topk_score=None)
        scratch = cute.make_rmem_tensor((4,), cutlass.Int32)
        cute.recast_tensor(scratch, cutlass.Int128)[0] = packed
        return cls(
            flat_topk_index=scratch[0],
            copy_info=scratch[1],
            topk_score=cute.recast_tensor(scratch, cutlass.Float32)[2],
        )


def _odd_even_merge_sort_pairs(length: int) -> Tuple[Tuple[int, int], ...]:
    """Batcher odd-even merge sort as (low, high) compare-exchange pairs; generated for the next power of two and
    pruned to pairs inside ``length`` (a pruned partner would be +inf, a no-op)."""
    width = 1 << (max(length, 1) - 1).bit_length()
    pairs = []

    def merge(lo, n, r):
        step = r * 2
        if step < n:
            merge(lo, n, step)
            merge(lo + r, n, step)
            pairs.extend((i, i + r) for i in range(lo + r, lo + n - r, step))
        else:
            pairs.append((lo, lo + r))

    def sort(lo, n):
        if n > 1:
            half = n // 2
            sort(lo, half)
            sort(lo + half, half)
            merge(lo, n, 1)

    sort(0, width)
    return tuple((i, j) for i, j in pairs if j < length)


@cute.jit
def _copy_atom(dtype, num_bits_per_copy: int):
    return cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), dtype, num_bits_per_copy=num_bits_per_copy)


class _DedupMetadataPushRouter(KernelComponent):
    """Sort and push routing metadata into each destination rank's final pool."""

    router_smem_limit_bytes: ClassVar[int] = 227 * 1024
    router_warps_per_cta: ClassVar[int] = 16
    # Supported top-k: one token's routes are sorted in registers by a per-thread network (191 compare-exchanges at 32).
    router_max_topk: ClassVar[int] = 32
    # Two Int32 registers per route (expert; within-expert index | copy info); the largest footprint without spills.
    router_max_elements_per_thread: ClassVar[int] = 24
    # SMEM reserved for the expert tables / mbarriers next to the per-route buffers.
    router_table_smem_bytes: ClassVar[int] = 24 * 1024

    sizes_by_rank_region = "nvlink.token_comm_dedup.sizes_by_rank"
    sizes_region = "nvlink.token_comm_dedup.sizes"
    sizes_ready_region = "nvlink.token_comm_dedup.sizes_ready"
    metadata_ready_region = "nvlink.token_comm_dedup.metadata_ready"
    sorted_metadata_region = "nvlink.token_comm_dedup.sorted_metadata"
    sorted_scores_region = "nvlink.token_comm_dedup.sorted_scores"
    pool_expert_base_region = "nvlink.token_comm_dedup.pool_expert_base"
    token_src_metadata_region = "nvlink.token_comm_dedup.token_src_metadata"
    fc1_topk_scores_region = "nvlink.token_comm_dedup.fc1_topk_scores"
    source_expert_base_region = "nvlink.token_comm_dedup.source_expert_base"
    push_destination_base_region = "nvlink.token_comm_dedup.push_destination_base"
    sorted_metadata_ready_region = "nvlink.token_comm_dedup.sorted_metadata_ready"
    push_table_ready_region = "nvlink.token_comm_dedup.push_table_ready"
    router_size_counter_region = "nvlink.token_comm_dedup.router_size_counter"
    router_histogram_done_region = "nvlink.token_comm_dedup.router_histogram_done"
    source_base_ready_region = "nvlink.token_comm_dedup.source_base_ready"
    valid_rank_mask_region = "nvlink.token_comm_dedup.valid_rank_mask"
    # ll_route_exchange: per pool slot the route's top-k score as an LL word (fp32 bits low, LL_VALID_BIT high).
    ll_scores_region = "nvlink.token_comm_dedup.ll_scores"

    router_data_histogram_region = "nvlink.token_comm_dedup.router_smem.data_histogram"
    router_data_prefix_region = "nvlink.token_comm_dedup.router_smem.data_prefix"
    router_data_warp_totals_region = "nvlink.token_comm_dedup.router_smem.data_warp_totals"
    router_data_sorted_region = "nvlink.token_comm_dedup.router_smem.data_sorted"
    router_data_scores_region = "nvlink.token_comm_dedup.router_smem.data_scores"
    router_data_base_region = "nvlink.token_comm_dedup.router_smem.data_base"
    router_helper_size_matrix_region = "nvlink.token_comm_dedup.router_smem.helper_size_matrix"
    router_helper_totals_region = "nvlink.token_comm_dedup.router_smem.helper_totals"
    router_helper_prefix_region = "nvlink.token_comm_dedup.router_smem.helper_prefix"
    router_push_expert_base_region = "nvlink.token_comm_dedup.router_smem.push_expert_base"
    router_push_destination_base_region = "nvlink.token_comm_dedup.router_smem.push_destination_base"
    router_push_warp_start_counts_region = "nvlink.token_comm_dedup.router_smem.push_warp_start_counts"
    router_push_size_matrix_region = "nvlink.token_comm_dedup.router_smem.push_size_matrix"
    router_push_min_count_region = "nvlink.token_comm_dedup.router_smem.push_min_count"
    router_helper_warp_totals_region = "nvlink.token_comm_dedup.router_smem.helper_warp_totals"
    router_helper_load_mbarrier_region = "nvlink.token_comm_dedup.router_smem.helper_load_mbarrier"
    router_data_load_mbarrier_region = "nvlink.token_comm_dedup.router_smem.data_load_mbarrier"
    router_push_load_mbarrier_region = "nvlink.token_comm_dedup.router_smem.push_load_mbarrier"

    @classmethod
    def problem_desc_require(cls) -> dict[str, type]:
        return {
            "world_size": int,
            "expert_count": int,
            "topk": int,
            "max_tokens_per_rank": int,
            "apply_topk_at_fc1": bool,
        }

    @classmethod
    def impl_desc_require(cls) -> dict[str, type]:
        return {
            "token_padding_block": int,
            "promised_launchable_sm_count": int,
            "router_smem_limit_bytes": OptionalRequirement(int),
            # Size rows and pool records + scores as LL words, as token_comm.py's router (default False).
            "ll_route_exchange": OptionalRequirement(bool),
            # > 0: inside an expert the source ranks take turns in blocks of this many tokens (see token_comm.py).
            "pool_source_interleave": OptionalRequirement(Optional[int]),
        }

    def __init__(self, problem_desc: ProblemDesc, impl_desc: ImplDesc) -> None:
        self._validate_desc_inputs(problem_desc, impl_desc)
        self.ll_route_exchange = bool(impl_desc.get("ll_route_exchange", False))
        if impl_desc.get("adaptive_route_experts"):
            raise NotImplementedError("The adaptive route is implemented in token_comm.py's router only.")
        raw_interleave = impl_desc.get("pool_source_interleave")
        interleave_defaulted = raw_interleave is None
        if interleave_defaulted:
            raw_interleave = DEFAULT_POOL_SOURCE_INTERLEAVE
        if isinstance(raw_interleave, bool) or not isinstance(raw_interleave, int):
            raise ValueError(f"pool_source_interleave must be a Python int, got {raw_interleave!r}.")
        self.pool_source_interleave = raw_interleave
        if self.pool_source_interleave < 0:
            raise ValueError("pool_source_interleave must not be negative.")

        self.world_size = problem_desc["world_size"]
        self.expert_count = problem_desc["expert_count"]
        self.topk = problem_desc["topk"]
        self.max_tokens_per_rank = problem_desc["max_tokens_per_rank"]
        self.apply_topk_at_fc1 = problem_desc["apply_topk_at_fc1"]
        self.carry_topk_scores = True

        self.token_padding_block = impl_desc["token_padding_block"]
        self.promised_launchable_sm_count = impl_desc["promised_launchable_sm_count"]
        self.router_smem_limit_bytes = impl_desc.get("router_smem_limit_bytes", 227 * 1024)

        self._validate_router_configuration()
        # Large topk: drop warps so ``threads * topk`` routes still fit the per-CTA sort capacity.
        while self.router_warps_per_cta > 1 and self.router_warps_per_cta * 32 * self.topk > self.router_max_routes_per_cta:
            self.router_warps_per_cta //= 2
        if 32 * self.topk > self.router_max_routes_per_cta:
            raise ValueError(
                f"router_smem_limit_bytes={self.router_smem_limit_bytes} leaves room for {self.router_max_routes_per_cta} "
                f"routes per CTA, below the 32 x topk={32 * self.topk} that one warp holding one token per thread needs."
            )
        self.expert_count_padded = round_up(self.expert_count, 4)
        self.expert_count_with_trash = self.expert_count_padded + 1
        self.router_elements_per_lane, self.router_data_cta_count = self._router_launch_configuration()
        # Historical name: this field counts routes (tokens_per_cta * topk) rather than source tokens.
        self.router_tokens_per_cta = self.router_elements_per_lane * self.router_warps_per_cta * 32
        # Same grid footprint as the non-dedup router (DATA by route capacity, PUSH by experts / warps).
        self.router_push_cta_count = min(ceil_div(self.expert_count, self.router_warps_per_cta),
                                         self.promised_launchable_sm_count)
        self.router_grid_cta_count = max(self.router_data_cta_count + 1, self.router_push_cta_count)
        if self.router_grid_cta_count > self.promised_launchable_sm_count:
            raise ValueError(
                "Router grid exceeds promised_launchable_sm_count; all metadata-push CTAs must be concurrently resident."
            )
        self.worst_case_token_count = self.worst_case_padded_tokens(self.token_padding_block)
        try:
            self._router_smem_workspace = self._build_router_smem_workspace()
        except ValueError:
            if not (interleave_defaulted and self.pool_source_interleave > 0):
                raise
            # The interleave tables (one count per rank and expert) do not fit the router's shared memory for
            # this layer. The default is then no interleave. An explicit value still raises.
            self.pool_source_interleave = 0
            self._router_smem_workspace = self._build_router_smem_workspace()

        self._device_workspace = None
        self._peer_rank_ptr_mapper = None
        self._router_local_rank = None
        self._router_thread_idx = None
        self._router_linear_cta_idx = None
        self._router_warp_idx = None
        self._router_lane_idx = None
        self._router_smem_base = None

    def _validate_router_configuration(self) -> None:
        if self.topk > self.router_max_topk:
            raise ValueError(f"Combine dedup sorts a token's routes in registers; topk must be <= {self.router_max_topk}.")
        if self.world_size > 32:
            raise ValueError("Combine dedup keeps the destination-rank mask in an Int32; world_size must be <= 32.")
        TokenSrcMetadata.validate_routing_capacity(
            world_size=self.world_size, topk=self.topk, max_tokens_per_rank=self.max_tokens_per_rank
        )
        positive_fields = (
            "world_size",
            "expert_count",
            "topk",
            "max_tokens_per_rank",
            "token_padding_block",
            "promised_launchable_sm_count",
            "router_smem_limit_bytes",
        )
        for field_name in positive_fields:
            value = getattr(self, field_name)
            if value <= 0:
                raise ValueError(f"{field_name} must be positive, got {value}.")
        if self.expert_count % self.world_size != 0:
            raise ValueError(
                f"expert_count must be divisible by world_size, got {self.expert_count} and {self.world_size}."
            )
        if self.expert_count > 16384:
            raise NotImplementedError("TokenComm supports at most 16384 global experts.")
        if self.topk > self.expert_count:
            raise ValueError(f"topk must not exceed expert_count, got {self.topk} and {self.expert_count}.")

    @property
    def experts_per_rank(self) -> int:
        return self.expert_count // self.world_size

    def worst_case_padded_tokens(self, block: int) -> int:
        return worst_case_padded_rows(
            self.world_size * self.max_tokens_per_rank, self.experts_per_rank, self.topk, block
        )

    @property
    def router_max_routes_per_cta(self) -> int:
        # Per-route SMEM: sort record (16 B with scores, 8 B without) + fp32 score slab; capped like the base router.
        record_bytes = int(_SortedElement.storage_type(self.carry_topk_scores).width) // 8
        per_route = max(record_bytes, 8) + (4 if self.carry_topk_scores else 0)
        return min(16384, (self.router_smem_limit_bytes - self.router_table_smem_bytes) // per_route)

    def _router_launch_configuration(self) -> Tuple[int, int]:
        def next_power_of_two(value: int) -> int:
            return 1 << (max(value, 1) - 1).bit_length()

        # DATA grid = routes / capacity; each thread owns whole tokens so a token's copies never straddle threads.
        routed_token_capacity = self.max_tokens_per_rank * self.topk
        threads_per_cta = self.router_warps_per_cta * 32
        minimum_cta_capacity = 2048
        cta_capacity = min(
            self.router_max_routes_per_cta, next_power_of_two(max(routed_token_capacity, minimum_cta_capacity))
        )
        # Whole tokens per thread, bounded by SMEM capacity and register footprint; at least one token.
        tokens_per_thread = max(
            1, min(cta_capacity // (threads_per_cta * self.topk), self.router_max_elements_per_thread // self.topk)
        )
        self.router_tokens_per_thread = tokens_per_thread
        if tokens_per_thread * threads_per_cta * self.topk > 1 << 16:
            raise ValueError("The within-expert index is packed into 16 bits; routes per DATA CTA must be <= 65536.")
        elements_per_lane = tokens_per_thread * self.topk
        data_cta_count = ceil_div(self.max_tokens_per_rank, tokens_per_thread * threads_per_cta)
        # Slab-read bank swizzle: lane l reads vector chunk
        # ``c XOR f(l)``, f(l) = (l // (32 / gcd(K, 32))) % (gcd(K, 32) / V), which makes every wavefront cover the
        # 32 banks once; ``_router_value_coordinate`` inverts it.
        k = self.topk
        self.router_load_vector_words = 4 if k % 4 == 0 else (2 if k % 2 == 0 else 1)
        gcd_k = math.gcd(k, 32)
        self.router_swizzle_period_lanes = 32 // gcd_k
        self.router_swizzle_groups = max(1, gcd_k // self.router_load_vector_words)
        assert (k // self.router_load_vector_words) % self.router_swizzle_groups == 0
        return elements_per_lane, data_cta_count

    @cute.jit
    def _router_slot_swizzle(self) -> Int32:
        """f(lane) of the slab-read swizzle: the XOR applied to a thread's vector-chunk index (0 when identity)."""
        if cutlass.const_expr(self.router_swizzle_groups == 1):
            return Int32(0)
        lane = self._router_thread_idx % Int32(32)
        return (lane // Int32(self.router_swizzle_period_lanes)) % Int32(self.router_swizzle_groups)

    def _build_router_smem_workspace(self) -> SmemWorkspace:
        workspace = SmemWorkspace()
        workspace.register_mbarrier(self.router_helper_load_mbarrier_region, 1)
        workspace.register_mbarrier(self.router_data_load_mbarrier_region, 1)
        if self.pool_source_interleave > 0:
            workspace.register_mbarrier(self.router_push_load_mbarrier_region, 1)
        overlay = workspace.create_overlay("nvlink.token_comm_dedup.router_smem.role")
        data_lifetime = overlay.add_lifetime("data_cta")
        data_lifetime.register_tensor(self.router_data_histogram_region, cutlass.Int32, (self.expert_count_with_trash,))
        data_lifetime.register_tensor(
            self.router_data_prefix_region, cutlass.Int32, (self.expert_count_with_trash,), byte_alignment=16
        )
        data_lifetime.register_tensor(self.router_data_warp_totals_region, cutlass.Int32, (self.router_warps_per_cta,))
        # The sort buffer doubles as the landing slab of the bulk-copied topk indices; scores get their own slab.
        sorted_element_bytes = int(_SortedElement.storage_type(self.carry_topk_scores).width) // 8
        slab_bytes = self.router_tokens_per_cta * 8
        sorted_count = max(self.router_tokens_per_cta, ceil_div(slab_bytes, sorted_element_bytes))
        data_lifetime.register_tensor(
            self.router_data_sorted_region,
            _SortedElement.storage_type(self.carry_topk_scores),
            (sorted_count,),
            byte_alignment=16,
        )
        if self.carry_topk_scores:
            data_lifetime.register_tensor(
                self.router_data_scores_region, cutlass.Float32, (self.router_tokens_per_cta,), byte_alignment=16
            )
        if self.router_data_cta_count > 1:
            data_lifetime.register_tensor(
                self.router_data_base_region, cutlass.Int32, (self.expert_count_padded,), byte_alignment=16
            )

        helper_lifetime = overlay.add_lifetime("helper_cta")
        helper_lifetime.register_tensor(
            self.router_helper_size_matrix_region,
            cutlass.Int32,
            (self.world_size, self.expert_count_padded),
            stride=(self.expert_count_padded, 1),
            byte_alignment=16,
        )
        helper_lifetime.register_tensor(
            self.router_helper_totals_region, cutlass.Int32, (self.expert_count_padded,), byte_alignment=16
        )
        helper_lifetime.register_tensor(
            self.router_helper_prefix_region, cutlass.Int32, (self.expert_count_padded,), byte_alignment=16
        )
        helper_lifetime.register_tensor(
            self.router_helper_warp_totals_region, cutlass.Int32, (self.router_warps_per_cta,), byte_alignment=16
        )
        # Dense PUSH tables: per-expert source / destination start positions plus one ballot slot per warp.
        push_lifetime = overlay.add_lifetime("push_cta")
        push_lifetime.register_tensor(
            self.router_push_expert_base_region, cutlass.Int32, (self.expert_count_padded,), byte_alignment=16
        )
        push_lifetime.register_tensor(
            self.router_push_destination_base_region, cutlass.Int32, (self.expert_count_padded,), byte_alignment=16
        )
        push_lifetime.register_tensor(
            self.router_push_warp_start_counts_region, cutlass.Int32, (self.router_warps_per_cta,), byte_alignment=16
        )
        if self.pool_source_interleave > 0:
            push_lifetime.register_tensor(
                self.router_push_size_matrix_region,
                cutlass.Int32,
                (self.world_size, self.expert_count_padded),
                stride=(self.expert_count_padded, 1),
                byte_alignment=16,
            )
            push_lifetime.register_tensor(
                self.router_push_min_count_region, cutlass.Int32, (self.expert_count_padded,), byte_alignment=16
            )
        workspace.finalize(max_bytes=self.router_smem_limit_bytes)
        return workspace

    @property
    def router_smem_workspace(self) -> SmemWorkspace:
        return self._router_smem_workspace

    def register_device_workspace(self, workspace: DeviceWorkspace) -> None:
        """Register router-private state and Router-to-Main outputs."""
        self._register_router_workspace(workspace)

    def _register_router_workspace(self, workspace: DeviceWorkspace) -> None:
        maximum_routed_tokens = self.max_tokens_per_rank * self.topk
        # LL words read zero as "not arrived": with ll_route_exchange their regions are zero at every call's start.
        ll_reset = "tail_reset" if self.ll_route_exchange else "data"
        workspace.register(
            self.sizes_by_rank_region,
            cutlass.Int32,
            (self.world_size, self.expert_count_padded),
            buffer_space="shared",
            stride=(self.expert_count_padded, 1),
            reset=ll_reset,
        )
        workspace.register(
            self.sizes_region, cutlass.Int32, (self.expert_count_padded,), buffer_space="shared", reset="tail_reset"
        )
        workspace.register(self.sizes_ready_region, cutlass.Int32, (1,), buffer_space="shared", reset="tail_reset")
        workspace.register(self.metadata_ready_region, cutlass.Int32, (1,), buffer_space="shared", reset="tail_reset")
        workspace.register(self.sorted_metadata_region, cutlass.Int64, (maximum_routed_tokens,), buffer_space="local")
        if self.carry_topk_scores:
            workspace.register(
                self.sorted_scores_region, cutlass.Float32, (maximum_routed_tokens,), buffer_space="local"
            )
        workspace.register(
            self.token_src_metadata_region,
            cutlass.Int64,
            (self.worst_case_token_count,),
            buffer_space="shared",
            byte_alignment=16,
            reset=ll_reset,
        )
        if self.carry_topk_scores:
            workspace.register(
                self.fc1_topk_scores_region, cutlass.Float32, (self.worst_case_token_count,), buffer_space="shared"
            )
            if self.ll_route_exchange:
                workspace.register(
                    self.ll_scores_region,
                    cutlass.Int64,
                    (self.worst_case_token_count,),
                    buffer_space="shared",
                    byte_alignment=16,
                    reset="tail_reset",
                )
        workspace.register(self.pool_expert_base_region, cutlass.Int32, (self.experts_per_rank,), buffer_space="local")
        # Per source token: bitmask of destination ranks holding >= 1 copy (rewritten every launch).
        workspace.register(self.valid_rank_mask_region, cutlass.Int32, (self.max_tokens_per_rank,), buffer_space="local")
        workspace.register(
            self.source_expert_base_region, cutlass.Int32, (self.expert_count_padded,), buffer_space="local"
        )
        workspace.register(
            self.push_destination_base_region, cutlass.Int32, (self.expert_count_padded,), buffer_space="local"
        )
        workspace.register(
            self.sorted_metadata_ready_region, cutlass.Int32, (1,), buffer_space="local", reset="tail_reset"
        )
        workspace.register(self.push_table_ready_region, cutlass.Int32, (1,), buffer_space="local", reset="tail_reset")
        if self.router_data_cta_count > 1:
            workspace.register(
                self.router_size_counter_region,
                cutlass.Int32,
                (self.expert_count_with_trash,),
                buffer_space="local",
                reset="tail_reset",
            )
            workspace.register(
                self.router_histogram_done_region, cutlass.Int32, (1,), buffer_space="local", reset="tail_reset"
            )
            workspace.register(
                self.source_base_ready_region, cutlass.Int32, (1,), buffer_space="local", reset="tail_reset"
            )

    def __extract_mlir_values__(self) -> list:
        return []

    def __new_from_mlir_values__(self, values: list) -> "_DedupMetadataPushRouter":
        if values:
            raise ValueError("_DedupMetadataPushRouter carries no MLIR values.")
        return self

    @cute.jit
    def launch_router(
        self,
        topk_indices: cute.Tensor,
        topk_scores: Optional[cute.Tensor],
        local_rank: Int32,
        local_workspace: cute.Pointer,
        shared_workspace: cute.Pointer,
        peer_rank_ptr_mapper_host,
        device_workspace: DeviceWorkspace,
        stream: cuda.CUstream,
        tmp_buffer: Optional[cute.Pointer] = None,  # caller-owned tmp buffer; None: the data stays in local_workspace
    ) -> None:
        """Launch counting-sort DATA, size-exchange HELPER, and metadata PUSH roles."""
        if cutlass.const_expr(self.carry_topk_scores and topk_scores is None):
            raise ValueError("Combine dedup routing requires router topk_scores.")
        peer_rank_ptr_mapper = peer_rank_ptr_mapper_host.make_device_object()
        self._router_kernel(
            topk_indices,
            topk_scores,
            local_rank,
            local_workspace,
            shared_workspace,
            peer_rank_ptr_mapper,
            device_workspace,
            tmp_buffer,
        ).launch(
            grid=[self.router_grid_cta_count, 1, 1],
            block=[self.router_warps_per_cta * 32, 1, 1],
            min_blocks_per_mp=1,
            stream=stream,
        )

    @cute.kernel
    def _router_kernel(
        self,
        topk_indices: cute.Tensor,
        topk_scores: Optional[cute.Tensor],
        local_rank: Int32,
        local_workspace: cute.Pointer,
        shared_workspace: cute.Pointer,
        peer_rank_ptr_mapper: SymmetricBufferDevice,
        device_workspace: DeviceWorkspace,
        tmp_buffer: Optional[cute.Pointer],
    ) -> None:
        thread_idx, _, _ = cute.arch.thread_idx()
        linear_cta_idx, _, _ = cute.arch.block_idx()
        cute.arch.griddepcontrol_launch_dependents()
        warp_idx = cute.arch.make_warp_uniform(thread_idx // Int32(32))
        lane_idx = thread_idx % Int32(32)

        storage_type = self._router_smem_workspace.storage_class()
        smem_allocator = cutlass.utils.SmemAllocator()
        storage = smem_allocator.allocate(storage_type)
        smem_base = storage.buffer.data_ptr()

        device_workspace.assign_device_members(local_workspace, shared_workspace, tmp_buffer)
        self._device_workspace = device_workspace
        self._peer_rank_ptr_mapper = peer_rank_ptr_mapper
        self._router_local_rank = local_rank
        self._router_thread_idx = thread_idx
        self._router_linear_cta_idx = linear_cta_idx
        self._router_warp_idx = warp_idx
        self._router_lane_idx = lane_idx
        self._router_smem_base = smem_base

        if cutlass.const_expr(self.router_data_cta_count == 1):
            self._router_single_cta(topk_indices, topk_scores, smem_base)
        else:
            self._router_multiple_ctas(topk_indices, topk_scores, smem_base)
        if linear_cta_idx < Int32(self.router_push_cta_count):
            self._router_push_metadata(smem_base)

        device_workspace.remove_device_members()
        self._device_workspace = None
        self._peer_rank_ptr_mapper = None
        self._router_local_rank = None
        self._router_thread_idx = None
        self._router_linear_cta_idx = None
        self._router_warp_idx = None
        self._router_lane_idx = None
        self._router_smem_base = None

    @cute.jit
    def _router_single_cta(
        self, topk_indices: cute.Tensor, topk_scores: Optional[cute.Tensor], smem_base: cute.Pointer
    ) -> None:
        if self._router_linear_cta_idx < Int32(self.router_data_cta_count):
            block_thread_count = self.router_warps_per_cta * 32
            trash_bucket = self.expert_count_padded
            histogram = self._router_smem_workspace.tensor(self.router_data_histogram_region, smem_base)
            prefix = self._router_smem_workspace.tensor(self.router_data_prefix_region, smem_base)
            warp_totals = self._router_smem_workspace.tensor(self.router_data_warp_totals_region, smem_base)
            sorted_elements = self._router_smem_workspace.tensor(self.router_data_sorted_region, smem_base)

            zero_round_count = ceil_div(self.expert_count_with_trash, block_thread_count)
            for zero_round in cutlass.range_constexpr(zero_round_count):
                expert = Int32(zero_round * block_thread_count) + self._router_thread_idx
                if expert < Int32(self.expert_count_with_trash):
                    histogram[expert] = Int32(0)

            iket.range_push("router.histogram")
            expert_registers, score_registers = self._load_router_inputs(topk_indices, topk_scores)
            cute.arch.sync_threads()
            within_expert_indices = self._build_histogram(expert_registers, histogram)
            iket.range_pop()

            iket.range_push("router.prefix_and_publish")
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.sync_threads()
            publish_sizes = self._broadcast_sizes_to_peers(
                cute.make_tensor(histogram.iterator, cute.make_layout((self.expert_count_padded,)))
            )
            total_valid_routes = smem_exclusive_prefix(
                cute.make_tensor(histogram.iterator, cute.make_layout((self.expert_count_padded,))),
                cute.make_tensor(prefix.iterator, cute.make_layout((self.expert_count_padded,))),
                warp_totals,
                block_thread_count,
                self._router_thread_idx,
                self._router_lane_idx,
                self._router_warp_idx,
            )
            if self._router_thread_idx == Int32(0):
                prefix[trash_bucket] = total_valid_routes
            source_expert_base = self._device_workspace.tensor(self.source_expert_base_region)
            expert_round_count = ceil_div(self.expert_count_padded, block_thread_count)
            for expert_round in cutlass.range_constexpr(expert_round_count):
                expert = Int32(expert_round * block_thread_count) + self._router_thread_idx
                if expert < Int32(self.expert_count_padded):
                    source_expert_base[expert] = prefix[expert]
            cute.arch.sync_threads()
            publish_sizes()
            iket.range_pop()

            # Copy fields are computed while the helper exchanges sizes and builds push tables.
            iket.range_push("router.sort")
            self._sort_token_routes_and_scatter(
                expert_registers, within_expert_indices, score_registers, sorted_elements, prefix, topk_indices.dtype
            )
            cute.arch.sync_threads()
            iket.range_pop()
            iket.range_push("router.write_out")
            self._dump_contiguous_router_output(sorted_elements, total_valid_routes)
            cute.arch.sync_threads()
            if self._router_thread_idx == Int32(0):
                cute.arch.atomic_add(
                    self._device_workspace.ptr(self.sorted_metadata_ready_region), Int32(1), sem="release", scope="gpu"
                )
            iket.range_pop()
        elif self._router_linear_cta_idx == Int32(self.router_data_cta_count):
            self._router_helper_single_cta(smem_base)

    @cute.jit
    def _router_multiple_ctas(
        self, topk_indices: cute.Tensor, topk_scores: Optional[cute.Tensor], smem_base: cute.Pointer
    ) -> None:
        if self._router_linear_cta_idx < Int32(self.router_data_cta_count):
            block_thread_count = self.router_warps_per_cta * 32
            trash_bucket = self.expert_count_padded
            expert_round_count = ceil_div(self.expert_count_padded, block_thread_count)
            histogram = self._router_smem_workspace.tensor(self.router_data_histogram_region, smem_base)
            prefix = self._router_smem_workspace.tensor(self.router_data_prefix_region, smem_base)
            warp_totals = self._router_smem_workspace.tensor(self.router_data_warp_totals_region, smem_base)
            sorted_elements = self._router_smem_workspace.tensor(self.router_data_sorted_region, smem_base)
            dump_base = self._router_smem_workspace.tensor(self.router_data_base_region, smem_base)

            zero_round_count = ceil_div(self.expert_count_with_trash, block_thread_count)
            for zero_round in cutlass.range_constexpr(zero_round_count):
                expert = Int32(zero_round * block_thread_count) + self._router_thread_idx
                if expert < Int32(self.expert_count_with_trash):
                    histogram[expert] = Int32(0)

            iket.range_push("router.histogram")
            expert_registers, score_registers = self._load_router_inputs(topk_indices, topk_scores)
            cute.arch.sync_threads()
            within_expert_indices = self._build_histogram(expert_registers, histogram)
            iket.range_pop()

            iket.range_push("router.reserve_and_prefix")
            size_counter = self._device_workspace.ptr(self.router_size_counter_region)
            for expert_round in cutlass.range_constexpr(expert_round_count):
                expert = Int32(expert_round * block_thread_count) + self._router_thread_idx
                if expert < Int32(self.expert_count_padded):
                    dump_base[expert] = Int32(
                        cute.arch.atomic_add(size_counter + expert, histogram[expert], sem="relaxed", scope="gpu")
                    )
            cute.arch.sync_threads()
            if self._router_thread_idx == Int32(0):
                cute.arch.atomic_add(
                    self._device_workspace.ptr(self.router_histogram_done_region), Int32(1), sem="release", scope="gpu"
                )

            total_valid_routes = smem_exclusive_prefix(
                cute.make_tensor(histogram.iterator, cute.make_layout((self.expert_count_padded,))),
                cute.make_tensor(prefix.iterator, cute.make_layout((self.expert_count_padded,))),
                warp_totals,
                block_thread_count,
                self._router_thread_idx,
                self._router_lane_idx,
                self._router_warp_idx,
            )
            if self._router_thread_idx == Int32(0):
                prefix[trash_bucket] = total_valid_routes
            cute.arch.sync_threads()
            iket.range_pop()
            # Copy fields are computed while the helper exchanges sizes and builds push tables.
            iket.range_push("router.sort")
            self._sort_token_routes_and_scatter(
                expert_registers, within_expert_indices, score_registers, sorted_elements, prefix, topk_indices.dtype
            )
            cute.arch.sync_threads()
            iket.range_pop()

            iket.range_push("router.wait_source_base")
            source_base_ready = self._device_workspace.ptr(self.source_base_ready_region)
            if self._router_thread_idx == Int32(0):
                while cute.arch.load(source_base_ready, Int32, sem="acquire", scope="gpu") != Int32(1):
                    nanosleep(150)
            cute.arch.sync_threads()
            iket.range_pop()

            iket.range_push("router.write_out")
            source_expert_base = self._device_workspace.tensor(self.source_expert_base_region)
            for expert_round in cutlass.range_constexpr(expert_round_count):
                expert = Int32(expert_round * block_thread_count) + self._router_thread_idx
                if expert < Int32(self.expert_count_padded):
                    dump_base[expert] = dump_base[expert] + source_expert_base[expert]
            cute.arch.sync_threads()
            self._dump_router_output_by_expert(histogram, prefix, dump_base, sorted_elements)
            cute.arch.sync_threads()
            if self._router_thread_idx == Int32(0):
                cute.arch.atomic_add(
                    self._device_workspace.ptr(self.sorted_metadata_ready_region), Int32(1), sem="release", scope="gpu"
                )
            iket.range_pop()
        elif self._router_linear_cta_idx == Int32(self.router_data_cta_count):
            self._router_helper_multiple_ctas(smem_base)

    @cute.jit
    def _router_helper_single_cta(self, smem_base: cute.Pointer) -> None:
        iket.range_push("router.compute_push_tables")
        self._compute_push_tables(smem_base)
        iket.range_pop()

    @cute.jit
    def _router_helper_multiple_ctas(self, smem_base: cute.Pointer) -> None:
        block_thread_count = self.router_warps_per_cta * 32
        totals = self._router_smem_workspace.tensor(self.router_helper_totals_region, smem_base)
        prefix = self._router_smem_workspace.tensor(self.router_helper_prefix_region, smem_base)
        warp_totals = self._router_smem_workspace.tensor(self.router_helper_warp_totals_region, smem_base)
        size_counter = self._device_workspace.tensor(self.router_size_counter_region)
        source_expert_base = self._device_workspace.tensor(self.source_expert_base_region)
        expert_round_count = ceil_div(self.expert_count_padded, block_thread_count)

        histogram_done = self._device_workspace.ptr(self.router_histogram_done_region)
        iket.range_push("router.wait_histogram")
        if self._router_thread_idx == Int32(0):
            while cute.arch.load(histogram_done, Int32, sem="acquire", scope="gpu") != Int32(
                self.router_data_cta_count
            ):
                nanosleep(150)
        cute.arch.sync_threads()
        iket.range_pop()

        iket.range_push("router.broadcast_sizes")
        for expert_round in cutlass.range_constexpr(expert_round_count):
            expert = Int32(expert_round * block_thread_count) + self._router_thread_idx
            if expert < Int32(self.expert_count_padded):
                totals[expert] = size_counter[expert]
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_threads()

        publish_sizes = self._broadcast_sizes_to_peers(totals)
        smem_exclusive_prefix(
            totals,
            prefix,
            warp_totals,
            block_thread_count,
            self._router_thread_idx,
            self._router_lane_idx,
            self._router_warp_idx,
        )
        for expert_round in cutlass.range_constexpr(expert_round_count):
            expert = Int32(expert_round * block_thread_count) + self._router_thread_idx
            if expert < Int32(self.expert_count_padded):
                source_expert_base[expert] = prefix[expert]
        cute.arch.sync_threads()
        if self._router_thread_idx == Int32(0):
            cute.arch.atomic_add(
                self._device_workspace.ptr(self.source_base_ready_region), Int32(1), sem="release", scope="gpu"
            )
        publish_sizes()
        iket.range_pop()

        iket.range_push("router.compute_push_tables")
        self._compute_push_tables(smem_base)
        iket.range_pop()

    @cute.jit
    def _router_push_metadata(self, smem_base: cute.Pointer) -> None:
        """Dense PUSH of the sorted records: each CTA sweeps a contiguous interval block-stride and derives a
        record's expert from its position by a forward scan over the SMEM prefix table."""
        block_thread_count = self.router_warps_per_cta * 32
        sorted_metadata_ready = self._device_workspace.ptr(self.sorted_metadata_ready_region)
        push_table_ready = self._device_workspace.ptr(self.push_table_ready_region)
        if cutlass.const_expr(self.pool_source_interleave > 0):
            # The size matrix is final once every rank's sizes arrived, before the push table; start its bulk
            # copy now so it lands under the waits below. Uses its own mbarrier so the HELPER CTA never
            # re-initializes router_helper_load_mbarrier_region without invalidation.
            matrix_mbarrier = self._router_smem_workspace.ptr(self.router_push_load_mbarrier_region, smem_base)
            if self._router_thread_idx == Int32(0):
                cute.arch.mbarrier_init(matrix_mbarrier, 1)
                cute.arch.mbarrier_init_fence()
                sizes_ready = self._device_workspace.ptr(self.sizes_ready_region)
                while cute.arch.load(sizes_ready, Int32, sem="acquire", scope="sys") != Int32(self.world_size):
                    nanosleep(150)
                cute.arch.fence_proxy("async.global")
                cute.arch.mbarrier_arrive_and_expect_tx(
                    matrix_mbarrier, Int32(self.world_size * self.expert_count_padded * 4)
                )
                tma_load_1d(
                    self._router_smem_workspace.ptr(self.router_push_size_matrix_region, smem_base),
                    self._device_workspace.ptr(self.sizes_by_rank_region),
                    matrix_mbarrier,
                    Int32(self.world_size * self.expert_count_padded * 4),
                )
        if self._router_thread_idx == Int32(0):
            while cute.arch.load(sorted_metadata_ready, Int32, sem="acquire", scope="gpu") != Int32(
                self.router_data_cta_count
            ):
                nanosleep(150)
            while cute.arch.load(push_table_ready, Int32, sem="acquire", scope="gpu") != Int32(1):
                nanosleep(150)
        cute.arch.sync_threads()

        source_expert_base = self._device_workspace.tensor(self.source_expert_base_region)
        global_destination_base = self._device_workspace.tensor(self.push_destination_base_region)
        source_sizes = self._device_workspace.tensor(self.sizes_by_rank_region)
        last_expert = Int32(self.expert_count - 1)
        # Invalid routes sit in the trash bucket after the last expert and are never pushed.
        if cutlass.const_expr(self.ll_route_exchange):
            # This rank's own row holds LL words (count + 1); the HELPER observed them before push_table_ready.
            own_last_word = self._device_workspace.ptr(self.sizes_by_rank_region).toint() + Int64(
                Int32(self._router_local_rank) * Int32(self.expert_count_padded) + last_expert
            ) * Int64(4)
            own_last_pointer = cute.make_ptr(Int32, own_last_word, AddressSpace.gmem, assumed_align=4)
            total_routes = source_expert_base[last_expert] + (
                cute.arch.load(own_last_pointer, Int32, sem="relaxed", scope="gpu") - Int32(1)
            )
        else:
            total_routes = source_expert_base[last_expert] + source_sizes[Int32(self._router_local_rank), last_expert]
        # CTA c owns records [c * routes_per_cta, (c + 1) * routes_per_cta), a multiple of the block (coalesced).
        push_threads = Int32(self.router_push_cta_count * block_thread_count)
        routes_per_cta = (total_routes + push_threads - Int32(1)) // push_threads * Int32(block_thread_count)
        cta_begin = self._router_linear_cta_idx * routes_per_cta
        cta_end = cutlass.min(cta_begin + routes_per_cta, total_routes)

        # Stage the per-expert tables in SMEM and ballot the expert of this CTA's first record.
        expert_base = self._router_smem_workspace.tensor(self.router_push_expert_base_region, smem_base)
        push_destination_base = self._router_smem_workspace.tensor(self.router_push_destination_base_region, smem_base)
        warp_start_counts = self._router_smem_workspace.tensor(self.router_push_warp_start_counts_region, smem_base)
        warp_start_count = Int32(0)
        for expert_round in cutlass.range_constexpr(ceil_div(self.expert_count_padded, block_thread_count)):
            expert = Int32(expert_round * block_thread_count) + self._router_thread_idx
            starts_before = Int32(0)
            if expert < Int32(self.expert_count_padded):
                expert_start = source_expert_base[expert]
                expert_base[expert] = expert_start
                push_destination_base[expert] = global_destination_base[expert]
                if expert <= last_expert:
                    if expert_start <= cta_begin:
                        starts_before = Int32(1)
            warp_start_count = warp_start_count + Int32(
                cute.arch.popc(cute.arch.vote_ballot_sync(starts_before != Int32(0)))
            )
        if self._router_lane_idx == Int32(0):
            warp_start_counts[self._router_warp_idx] = warp_start_count
        if cutlass.const_expr(self.pool_source_interleave > 0):
            # Every source's count per expert, for the round-robin offset of each record.
            size_matrix = self._router_smem_workspace.tensor(self.router_push_size_matrix_region, smem_base)
            cute.arch.mbarrier_wait(matrix_mbarrier, 0)
            # Smallest source count of every expert: rounds below it are full, and their offset needs no lookup.
            min_source_count = self._router_smem_workspace.tensor(self.router_push_min_count_region, smem_base)
            for min_round in cutlass.range_constexpr(ceil_div(self.expert_count_padded, block_thread_count)):
                min_expert = Int32(min_round * block_thread_count) + self._router_thread_idx
                if min_expert < Int32(self.expert_count_padded):
                    smallest = size_matrix[Int32(0), min_expert]
                    for min_rank in cutlass.range_constexpr(1, self.world_size):
                        smallest = cutlass.min(smallest, size_matrix[Int32(min_rank), min_expert])
                    if cutlass.const_expr(self.ll_route_exchange):
                        # The matrix holds LL words (count + 1), which only the HELPER's copy has decoded.
                        smallest = smallest - Int32(1)
                    min_source_count[min_expert] = smallest
        cute.arch.sync_threads()
        start_count = Int32(0)
        for warp in cutlass.range_constexpr(self.router_warps_per_cta):
            start_count = start_count + warp_start_counts[warp]
        expert = cutlass.max(start_count - Int32(1), Int32(0))

        source_metadata = self._device_workspace.ptr(self.sorted_metadata_region)
        destination_metadata_base = self._device_workspace.ptr(self.token_src_metadata_region).toint()
        if cutlass.const_expr(self.carry_topk_scores):
            source_scores = self._device_workspace.ptr(self.sorted_scores_region)
            destination_scores_base = self._device_workspace.ptr(self.fc1_topk_scores_region).toint()
        source_position = cta_begin + self._router_thread_idx
        # Per-expert state lives in registers and is refreshed only when the cursor advances.
        next_expert_start = Int32(0x7FFFFFFF)
        if expert < last_expert:
            next_expert_start = expert_base[expert + Int32(1)]
        while (expert < last_expert) and (next_expert_start <= source_position):
            expert = expert + Int32(1)
            if expert < last_expert:
                next_expert_start = expert_base[expert + Int32(1)]
            else:
                next_expert_start = Int32(0x7FFFFFFF)
        destination_shift = push_destination_base[expert] - expert_base[expert]
        peer_offset = self._peer_rank_ptr_mapper.map(Int64(0), expert // Int32(self.experts_per_rank), Int64(0))
        while source_position < cta_end:
            metadata = cute.arch.load(source_metadata + source_position, cutlass.Int64)
            if next_expert_start <= source_position:
                # Advance the cursor to the last expert whose first position is <= source_position.
                while (expert < last_expert) and (next_expert_start <= source_position):
                    expert = expert + Int32(1)
                    if expert < last_expert:
                        next_expert_start = expert_base[expert + Int32(1)]
                    else:
                        next_expert_start = Int32(0x7FFFFFFF)
                destination_shift = push_destination_base[expert] - expert_base[expert]
                peer_offset = self._peer_rank_ptr_mapper.map(Int64(0), expert // Int32(self.experts_per_rank), Int64(0))
            destination_position = source_position + destination_shift
            if cutlass.const_expr(self.pool_source_interleave > 0):
                # Round-robin of the sources in blocks, in ring order from the destination (see token_comm.py).
                block = Int32(self.pool_source_interleave)
                expert_pool_base = push_destination_base[expert]
                route_in_expert = destination_position - expert_pool_base
                round_begin = (route_in_expert // block) * block
                destination_rank = expert // Int32(self.experts_per_rank)
                local_ring_position = (
                    Int32(self._router_local_rank) - destination_rank + Int32(self.world_size)
                ) % Int32(self.world_size)
                round_offset = expert_pool_base + (route_in_expert - round_begin)
                # Every source still fills this round: whole rounds before it, whole blocks ahead in the ring.
                destination_position = round_offset + round_begin * Int32(self.world_size) + local_ring_position * block
                if round_begin + block > min_source_count[expert]:
                    destination_position = round_offset
                    for ring_position in cutlass.range_constexpr(self.world_size):
                        source_rank = (destination_rank + Int32(ring_position)) % Int32(self.world_size)
                        source_count = size_matrix[source_rank, expert]
                        if cutlass.const_expr(self.ll_route_exchange):
                            source_count = source_count - Int32(1)  # LL word (count + 1)
                        before_round = cutlass.min(source_count, round_begin)
                        ahead_of_local = Int32(Int32(ring_position) < local_ring_position)
                        destination_position = (
                            destination_position
                            + before_round
                            + ahead_of_local * (cutlass.min(source_count, round_begin + block) - before_round)
                        )
            if cutlass.const_expr(self.ll_route_exchange):
                # The score word first, then the record (LL words both; token_in polls both).
                if cutlass.const_expr(self.carry_topk_scores):
                    score_pointer = cute.make_ptr(
                        Int32, (source_scores + source_position).toint(), AddressSpace.gmem, assumed_align=4
                    )
                    score_bits = cute.arch.load(score_pointer, Int32)
                    store_ll_word_b64(
                        self._device_workspace.ptr(self.ll_scores_region).toint()
                        + peer_offset
                        + Int64(destination_position) * Int64(8),
                        (Int64(score_bits) & Int64(0xFFFFFFFF)) | Int64(TokenSrcMetadata.LL_VALID_BIT),
                    )
                record_offset = Int64(destination_position) * Int64(TokenSrcMetadata.nbytes)
                store_ll_word_b64(
                    destination_metadata_base + peer_offset + record_offset,
                    metadata | Int64(TokenSrcMetadata.LL_VALID_BIT),
                )
            else:
                stg_b64(destination_metadata_base + peer_offset + Int64(destination_position) * Int64(TokenSrcMetadata.nbytes), metadata)
                if cutlass.const_expr(self.carry_topk_scores):
                    score = cute.arch.load(source_scores + source_position, cutlass.Float32)
                    stg_f32(destination_scores_base + peer_offset + Int64(destination_position) * Int64(4), score)
            source_position = source_position + Int32(block_thread_count)

        if cutlass.const_expr(self.ll_route_exchange):
            # No system fence and no metadata_ready notify: every word this CTA wrote into a peer is an LL word
            # that the peer's token_in (or combine) polls before its tail resets it.
            return
        cute.arch.sync_threads()
        if self._router_thread_idx == Int32(0):
            cute.arch.fence_acq_rel_sys()
        # Keep notifier threads behind the leader's system fence.
        cute.arch.sync_threads()
        metadata_ready_address = self._device_workspace.ptr(self.metadata_ready_region).toint()
        rank_round_count = ceil_div(self.world_size, block_thread_count)
        for rank_round in cutlass.range_constexpr(rank_round_count):
            destination_rank = Int32(rank_round * block_thread_count) + self._router_thread_idx
            if destination_rank < Int32(self.world_size):
                red_add_relaxed_sys_s32(
                    self._peer_rank_ptr_mapper.map(metadata_ready_address, destination_rank, Int64(0)), Int32(1)
                )

    @cute.jit
    def _broadcast_sizes_to_peers(self, smem_expert_counts: cute.Tensor) -> Callable[[], None]:
        if cutlass.const_expr(self.ll_route_exchange):
            return self._broadcast_size_words(smem_expert_counts)
        block_thread_count = self.router_warps_per_cta * 32
        row_bytes = Int32(self.expert_count_padded * 4)
        matrix_address = self._device_workspace.ptr(self.sizes_by_rank_region).toint()
        total_address = self._device_workspace.ptr(self.sizes_region).toint()
        rank_round_count = ceil_div(self.world_size, self.router_warps_per_cta)
        for rank_round in cutlass.range_constexpr(rank_round_count):
            destination_rank = self._router_warp_idx + Int32(rank_round * self.router_warps_per_cta)
            if destination_rank < Int32(self.world_size):
                peer_offset = self._peer_rank_ptr_mapper.map(Int64(0), destination_rank, Int64(0))
                destination_row_address = (
                    matrix_address
                    + peer_offset
                    + Int64(Int32(self._router_local_rank) * Int32(self.expert_count_padded)) * Int64(4)
                )
                destination_row = cute.make_ptr(
                    cutlass.Int32, destination_row_address, AddressSpace.gmem, assumed_align=16
                )
                destination_total = cute.make_ptr(
                    cutlass.Int32, total_address + peer_offset, AddressSpace.gmem, assumed_align=16
                )
                with cute.arch.elect_one():
                    cp_async_bulk_s2g(destination_row, smem_expert_counts.iterator, row_bytes)
                    cp_reduce_async_bulk_add_u32_s2g(destination_total, smem_expert_counts.iterator, row_bytes)
                    cute.arch.cp_async_bulk_commit_group()

        def finalize() -> None:
            cute.arch.cp_async_bulk_wait_group(0)
            cute.arch.sync_threads()
            if self._router_thread_idx == Int32(0):
                cute.arch.fence_acq_rel_sys()
            cute.arch.sync_threads()
            ready_address = self._device_workspace.ptr(self.sizes_ready_region).toint()
            ready_round_count = ceil_div(self.world_size, block_thread_count)
            for ready_round in cutlass.range_constexpr(ready_round_count):
                destination_rank = Int32(ready_round * block_thread_count) + self._router_thread_idx
                if destination_rank < Int32(self.world_size):
                    red_add_relaxed_sys_s32(
                        self._peer_rank_ptr_mapper.map(ready_address, destination_rank, Int64(0)), Int32(1)
                    )

        return finalize

    @cute.jit
    def _broadcast_size_words(self, smem_expert_counts: cute.Tensor) -> Callable[[], None]:
        """ll_route_exchange: this rank's counts as LL words (count + 1) straight into every peer's sizes_by_rank[me]
        (self included), one word per thread and store; the peer's HELPER polls them (_poll_size_words)."""
        block_thread_count = self.router_warps_per_cta * 32
        matrix_address = self._device_workspace.ptr(self.sizes_by_rank_region).toint()
        row_offset = Int64(Int32(self._router_local_rank) * Int32(self.expert_count_padded)) * Int64(4)
        # The counts were written by other threads of this CTA (SMEM atomics or plain stores).
        cute.arch.sync_threads()
        word_count = self.world_size * self.expert_count_padded
        for word_round in cutlass.range_constexpr(ceil_div(word_count, block_thread_count)):
            word = Int32(word_round * block_thread_count) + self._router_thread_idx
            if word < Int32(word_count):
                destination_rank = word // Int32(self.expert_count_padded)
                expert = word - destination_rank * Int32(self.expert_count_padded)
                store_ll_word_b32(
                    self._peer_rank_ptr_mapper.map(
                        matrix_address + row_offset + Int64(expert) * Int64(4), destination_rank, Int64(0)
                    ),
                    smem_expert_counts[expert] + Int32(1),
                )

        def finalize() -> None:
            return None

        return finalize

    @cute.jit
    def _poll_size_words(self, size_matrix: cute.Tensor) -> None:
        """ll_route_exchange: wait for every rank's LL count row in this rank's sizes_by_rank; size_matrix = counts."""
        block_thread_count = self.router_warps_per_cta * 32
        matrix_address = self._device_workspace.ptr(self.sizes_by_rank_region).toint()
        word_count = self.world_size * self.expert_count_padded
        for word_round in cutlass.range_constexpr(ceil_div(word_count, block_thread_count)):
            word = Int32(word_round * block_thread_count) + self._router_thread_idx
            if word < Int32(word_count):
                pointer = cute.make_ptr(
                    Int32, matrix_address + Int64(word) * Int64(4), AddressSpace.gmem, assumed_align=4
                )
                value = cute.arch.load(pointer, Int32, sem="relaxed", scope="sys")
                while value == Int32(0):
                    nanosleep(20)
                    value = cute.arch.load(pointer, Int32, sem="relaxed", scope="sys")
                source_rank = word // Int32(self.expert_count_padded)
                size_matrix[source_rank, word - source_rank * Int32(self.expert_count_padded)] = value - Int32(1)
        cute.arch.sync_threads()

    @cute.jit
    def _compute_push_tables(self, smem_base: cute.Pointer) -> None:
        block_thread_count = self.router_warps_per_cta * 32
        owner_expert_begin = Int32(self._router_local_rank) * Int32(self.experts_per_rank)
        matrix_bytes = self.world_size * self.expert_count_padded * 4

        size_matrix = self._router_smem_workspace.tensor(self.router_helper_size_matrix_region, smem_base)
        padded_totals = self._router_smem_workspace.tensor(self.router_helper_totals_region, smem_base)
        prefix = self._router_smem_workspace.tensor(self.router_helper_prefix_region, smem_base)
        warp_totals = self._router_smem_workspace.tensor(self.router_helper_warp_totals_region, smem_base)
        load_mbarrier = self._router_smem_workspace.ptr(self.router_helper_load_mbarrier_region, smem_base)
        sizes = self._device_workspace.tensor(self.sizes_region)

        if cutlass.const_expr(self.ll_route_exchange):
            iket.range_push("router.wait_sizes_ready")
            self._poll_size_words(size_matrix)
            iket.range_pop()
            iket.range_push("router.load_sizes_and_prefix")
        else:
            if self._router_thread_idx == Int32(0):
                cute.arch.mbarrier_init(load_mbarrier, 1)

            sizes_ready = self._device_workspace.ptr(self.sizes_ready_region)
            iket.range_push("router.wait_sizes_ready")
            if self._router_thread_idx == Int32(0):
                while cute.arch.load(sizes_ready, Int32, sem="acquire", scope="sys") != Int32(self.world_size):
                    nanosleep(150)
                # The size rows published by the flag are read through the TMA proxy.
                cute.arch.fence_proxy("async.global")
            cute.arch.mbarrier_init_fence()
            cute.arch.sync_threads()
            iket.range_pop()

            iket.range_push("router.load_sizes_and_prefix")
            if self._router_thread_idx == Int32(0):
                cute.arch.mbarrier_arrive_and_expect_tx(load_mbarrier, Int32(matrix_bytes))
                tma_load_1d(
                    size_matrix.iterator,
                    self._device_workspace.ptr(self.sizes_by_rank_region),
                    load_mbarrier,
                    Int32(matrix_bytes),
                )

        padded_expert_rounds = ceil_div(self.expert_count_padded, block_thread_count)
        for expert_round in cutlass.range_constexpr(padded_expert_rounds):
            expert = Int32(expert_round * block_thread_count) + self._router_thread_idx
            if expert < Int32(self.expert_count_padded):
                if cutlass.const_expr(self.ll_route_exchange):
                    # The totals are this CTA's column sums: no peer reduce-adds into sizes.
                    expert_size = Int32(0)
                    for source_rank in cutlass.range_constexpr(self.world_size):
                        expert_size = expert_size + size_matrix[source_rank, expert]
                    sizes[expert] = expert_size
                else:
                    expert_size = sizes[expert]
                padded_totals[expert] = (
                    (expert_size + Int32(self.token_padding_block - 1)) // Int32(self.token_padding_block)
                ) * Int32(self.token_padding_block)
        cute.arch.sync_threads()
        smem_exclusive_prefix(
            padded_totals,
            prefix,
            warp_totals,
            block_thread_count,
            self._router_thread_idx,
            self._router_lane_idx,
            self._router_warp_idx,
        )
        pool_expert_base = self._device_workspace.tensor(self.pool_expert_base_region)
        local_expert_rounds = ceil_div(self.experts_per_rank, block_thread_count)
        for expert_round in cutlass.range_constexpr(local_expert_rounds):
            local_expert = Int32(expert_round * block_thread_count) + self._router_thread_idx
            if local_expert < Int32(self.experts_per_rank):
                pool_expert_base[local_expert] = prefix[owner_expert_begin + local_expert] - prefix[owner_expert_begin]

        if cutlass.const_expr(self.ll_route_exchange):
            # A local release with the target the peers' notifies had: sizes_ready == world_size now also
            # publishes sizes and pool_expert_base, which this CTA wrote.
            cute.arch.sync_threads()
            if self._router_thread_idx == Int32(0):
                cute.arch.atomic_add(
                    self._device_workspace.ptr(self.sizes_ready_region), Int32(self.world_size), sem="release",
                    scope="gpu",
                )
        else:
            cute.arch.mbarrier_wait(load_mbarrier, 0)
        iket.range_pop()

        iket.range_push("router.build_push_destinations")
        push_destination_base = self._device_workspace.tensor(self.push_destination_base_region)
        padded_expert_rounds = ceil_div(self.expert_count_padded, block_thread_count)
        for expert_round in cutlass.range_constexpr(padded_expert_rounds):
            global_expert = Int32(expert_round * block_thread_count) + self._router_thread_idx
            if global_expert < Int32(self.expert_count):
                destination_rank = global_expert // Int32(self.experts_per_rank)
                destination_expert_begin = destination_rank * Int32(self.experts_per_rank)
                destination_pool_base = prefix[global_expert] - prefix[destination_expert_begin]
                local_ring_position = (
                    Int32(self._router_local_rank) - destination_rank + Int32(self.world_size)
                ) % Int32(self.world_size)
                source_ring_offset = Int32(0)
                for ring_position in cutlass.range_constexpr(self.world_size):
                    source_rank = (destination_rank + Int32(ring_position)) % Int32(self.world_size)
                    if Int32(ring_position) < local_ring_position:
                        source_ring_offset = source_ring_offset + size_matrix[source_rank, global_expert]
                if cutlass.const_expr(self.pool_source_interleave > 0):
                    # The push adds the round-robin offset per record; the table keeps the expert's pool base.
                    source_ring_offset = Int32(0)
                else:
                    source_ring_offset = source_ring_offset
                push_destination_base[global_expert] = destination_pool_base + source_ring_offset
        cute.arch.sync_threads()
        if self._router_thread_idx == Int32(0):
            cute.arch.atomic_add(
                self._device_workspace.ptr(self.push_table_ready_region), Int32(1), sem="release", scope="gpu"
            )
        iket.range_pop()

    @cute.jit
    def _load_router_inputs(
        self, topk_indices: cute.Tensor, topk_scores: Optional[cute.Tensor]
    ) -> Tuple[cute.Tensor, Optional[cute.Tensor]]:
        """Bulk-copy this CTA's token slab into SMEM; thread ``tid`` then owns tokens ``tid, tid + threads, ...``
        (``topk`` contiguous routes each) in registers."""
        topk = self.topk
        threads_per_cta = self.router_warps_per_cta * 32
        tokens_per_thread = self.router_tokens_per_thread
        tokens_per_cta = tokens_per_thread * threads_per_cta
        routes_per_cta = tokens_per_cta * topk
        elements_per_thread = tokens_per_thread * topk
        experts_per_rank = self.experts_per_rank
        sentinel_expert = Int32(self.expert_count_padded)
        actual_token_count = Int32(self.max_tokens_per_rank)
        index_bytes = int(topk_indices.dtype.width) // 8
        maximum_elements = self.max_tokens_per_rank * topk

        cta_token_begin = self._router_linear_cta_idx * Int32(tokens_per_cta)
        cta_route_begin = cta_token_begin * Int32(topk)
        valid_routes = Int32(maximum_elements) - cta_route_begin
        if valid_routes > Int32(routes_per_cta):
            valid_routes = Int32(routes_per_cta)
        if valid_routes < Int32(0):
            valid_routes = Int32(0)

        # Index slab aliases the sorted buffer; the score slab is its own region (it must survive the sort).
        smem_base_address = self._router_smem_workspace.ptr(self.router_data_sorted_region, self._router_smem_base).toint()
        slab_indices = cute.make_tensor(
            cute.make_ptr(topk_indices.dtype, smem_base_address, AddressSpace.smem, assumed_align=16),
            cute.make_layout((routes_per_cta,)),
        )
        slab_scores = None
        if cutlass.const_expr(self.carry_topk_scores):
            slab_scores = self._router_smem_workspace.tensor(self.router_data_scores_region, self._router_smem_base)
        load_mbarrier = self._router_smem_workspace.ptr(self.router_data_load_mbarrier_region, self._router_smem_base)
        topk_flat = cute.make_tensor(topk_indices.iterator, cute.make_layout((maximum_elements,)))
        scores_flat = None
        if cutlass.const_expr(self.carry_topk_scores):
            scores_flat = cute.make_tensor(topk_scores.iterator, cute.make_layout((maximum_elements,)))

        if self._router_thread_idx == Int32(0):
            cute.arch.mbarrier_init(load_mbarrier, 1)
        cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()

        # Bulk part: the largest 16 B multiple of the valid bytes; tail: the < 16 B remainder, one element per thread.
        index_bytes_valid = valid_routes * Int32(index_bytes)
        index_bytes_bulk = index_bytes_valid & Int32(~15)
        score_bytes_valid = valid_routes * Int32(4)
        score_bytes_bulk = score_bytes_valid & Int32(~15)
        expected_bytes = index_bytes_bulk
        if cutlass.const_expr(self.carry_topk_scores):
            expected_bytes = expected_bytes + score_bytes_bulk
        if self._router_thread_idx == Int32(0):
            cute.arch.mbarrier_arrive_and_expect_tx(load_mbarrier, expected_bytes)
            if index_bytes_bulk > Int32(0):
                tma_load_1d(
                    slab_indices.iterator,
                    cute.make_ptr(
                        topk_indices.dtype,
                        topk_flat.iterator.toint() + Int64(cta_route_begin) * Int64(index_bytes),
                        AddressSpace.gmem,
                        assumed_align=16,
                    ),
                    load_mbarrier,
                    index_bytes_bulk,
                )
            if cutlass.const_expr(self.carry_topk_scores):
                if score_bytes_bulk > Int32(0):
                    tma_load_1d(
                        slab_scores.iterator,
                        cute.make_ptr(
                            cutlass.Float32,
                            scores_flat.iterator.toint() + Int64(cta_route_begin) * Int64(4),
                            AddressSpace.gmem,
                            assumed_align=16,
                        ),
                        load_mbarrier,
                        score_bytes_bulk,
                    )
        index_tail_begin = index_bytes_bulk // Int32(index_bytes)
        if self._router_thread_idx < valid_routes - index_tail_begin:
            route = index_tail_begin + self._router_thread_idx
            slab_indices[route] = topk_flat[cta_route_begin + route]
        if cutlass.const_expr(self.carry_topk_scores):
            score_tail_begin = score_bytes_bulk // Int32(4)
            if self._router_thread_idx < valid_routes - score_tail_begin:
                route = score_tail_begin + self._router_thread_idx
                slab_scores[route] = scores_flat[cta_route_begin + route]
        cute.arch.mbarrier_wait(load_mbarrier, 0)
        cute.arch.sync_threads()

        # Token t of this thread = routes [(t * threads + tid) * topk, +topk); only expert ids go to registers.
        expert_registers = cute.make_rmem_tensor((elements_per_thread,), cutlass.Int32)
        slab_indices_i32 = cute.make_tensor(
            cute.make_ptr(cutlass.Int32, smem_base_address, AddressSpace.smem, assumed_align=16),
            cute.make_layout((routes_per_cta * (index_bytes // 4),)),
        )
        # Register s holds physical slot ``(chunk(s) XOR swizzle) * V + s % V``; _router_value_coordinate inverts it.
        vector_words: cutlass.Constexpr[int] = self.router_load_vector_words
        swizzle = self._router_slot_swizzle()
        for token_slot in cutlass.range_constexpr(tokens_per_thread):
            local_token = Int32(token_slot * threads_per_cta) + self._router_thread_idx
            token_idx = cta_token_begin + local_token
            token_valid = token_idx < actual_token_count
            slab_route_begin = local_token * Int32(topk)
            for chunk in cutlass.range_constexpr(topk // vector_words):
                chunk_route_begin = slab_route_begin + (Int32(chunk) ^ swizzle) * Int32(vector_words)
                for word in cutlass.range_constexpr(vector_words):
                    register_idx = token_slot * topk + chunk * vector_words + word
                    expert = slab_indices_i32[(chunk_route_begin + Int32(word)) * Int32(index_bytes // 4)]
                    is_invalid = (cutlass.Uint32(expert) >= cutlass.Uint32(self.expert_count)) | (not token_valid)
                    if is_invalid:
                        expert = sentinel_expert
                    expert_registers[register_idx] = expert

        return expert_registers, slab_scores

    @cute.jit
    def _sort_token_routes_and_scatter(
        self,
        expert_registers: cute.Tensor,
        within_expert_indices: cute.Tensor,
        score_slab: Optional[cute.Tensor],
        sorted_elements: cute.Tensor,
        expert_run_starts: cute.Tensor,
        topk_index_type: type,
    ) -> None:
        """Sort each token's routes by expert in registers (invalid routes sink to the end); a rank's routes form one
        run, so ``dst_order_id`` = position in the run and ``dst_token_cnt`` = run length. Scatter from the sorted
        registers (payload = within-expert index | physical topk slot << 16)."""
        topk = self.topk
        threads_per_cta = self.router_warps_per_cta * 32
        tokens_per_thread = self.router_tokens_per_thread
        experts_per_rank = self.experts_per_rank
        expert_count = Int32(self.expert_count)
        actual_token_count = Int32(self.max_tokens_per_rank)
        cta_token_begin = self._router_linear_cta_idx * Int32(tokens_per_thread * threads_per_cta)
        valid_rank_mask = self._device_workspace.tensor(self.valid_rank_mask_region)
        pairs = _odd_even_merge_sort_pairs(topk)
        for token_slot in cutlass.range_constexpr(tokens_per_thread):
            local_token = Int32(token_slot * threads_per_cta) + self._router_thread_idx
            token_idx = cta_token_begin + local_token
            keys = cute.make_rmem_tensor((topk,), cutlass.Int32)
            payload = cute.make_rmem_tensor((topk,), cutlass.Int32)
            for slot in cutlass.range_constexpr(topk):
                register_idx = token_slot * topk + slot
                _, physical_slot = self._router_value_coordinate(register_idx, topk_index_type)
                keys[slot] = expert_registers[register_idx]
                payload[slot] = within_expert_indices[register_idx] | (physical_slot << Int32(16))
            for low, high in pairs:
                key_low = keys[low]
                key_high = keys[high]
                swap_mask = Int32(0) - Int32(key_low > key_high)
                keys[low] = cutlass.min(key_low, key_high)
                keys[high] = cutlass.max(key_low, key_high)
                payload_low = payload[low]
                payload_high = payload[high]
                payload_delta = (payload_low ^ payload_high) & swap_mask
                payload[low] = payload_low ^ payload_delta
                payload[high] = payload_high ^ payload_delta
            # Forward pass: run start (first position of this rank) and the rank bit of every valid route.
            order = cute.make_rmem_tensor((topk,), cutlass.Int32)
            run_start = Int32(0)
            run_end_expert = Int32(0)
            block_mask = Int32(0)
            for position in cutlass.range_constexpr(topk):
                expert = keys[position]
                rank = expert // Int32(experts_per_rank)
                new_run = Int32(expert >= run_end_expert)
                run_start = run_start + (Int32(position) - run_start) * new_run
                run_end_expert = run_end_expert + ((rank + Int32(1)) * Int32(experts_per_rank) - run_end_expert) * new_run
                order[position] = Int32(position) - run_start
                valid = Int32(expert < expert_count)
                block_mask = block_mask | ((Int32(1) << rank) & (Int32(0) - valid))
            if token_idx < actual_token_count:
                valid_rank_mask[token_idx] = block_mask
            # Backward pass: run length, then the record scatter in sorted order.
            run_end = Int32(topk)
            for position in cutlass.range_constexpr(topk - 1, -1, -1):
                if cutlass.const_expr(position + 1 < topk):
                    starts_next = Int32(order[position + 1] == Int32(0))
                    run_end = run_end + (Int32(position + 1) - run_end) * starts_next
                expert = keys[position]
                valid = Int32(expert < expert_count)
                order_id = order[position] * valid
                copy_count = Int32(1) + (run_end - (Int32(position) - order[position]) - Int32(1)) * valid
                within_expert_index = payload[position] & Int32(0xFFFF)
                physical_slot = payload[position] >> Int32(16)
                flat_topk_index = token_idx * Int32(topk) + physical_slot
                copy_info = _CopyInfo(dst_order_id=order_id, dst_token_cnt=copy_count).pack()
                destination = expert_run_starts[expert] + within_expert_index
                score = None
                if cutlass.const_expr(self.carry_topk_scores):
                    score = score_slab[local_token * Int32(topk) + physical_slot]
                sorted_elements[destination] = _SortedElement(flat_topk_index, copy_info, score).pack()

    @cute.jit
    def _build_histogram(self, expert_registers: cute.Tensor, histogram: cute.Tensor) -> cute.Tensor:
        register_count = cute.size(expert_registers)
        within_expert_indices = cute.make_rmem_tensor((register_count,), cutlass.Int32)
        for register_idx in cutlass.range_constexpr(register_count):
            within_expert_indices[register_idx] = Int32(
                cute.arch.atomic_add(
                    histogram.iterator + expert_registers[register_idx], Int32(1), sem="relaxed", scope="cta"
                )
            )
        cute.arch.sync_threads()
        return within_expert_indices

    @cute.jit
    def _router_value_coordinate(self, register_idx: int, topk_index_type: type) -> Tuple[Int32, Int32]:
        """(token index, topk slot) of this thread's register ``register_idx`` under the whole-token ownership."""
        threads_per_cta = self.router_warps_per_cta * 32
        tokens_per_cta = self.router_tokens_per_thread * threads_per_cta
        token_slot = register_idx // self.topk
        token_idx = (
            self._router_linear_cta_idx * Int32(tokens_per_cta)
            + Int32(token_slot * threads_per_cta)
            + self._router_thread_idx
        )
        # Undo the slab-read swizzle: register slot s came from physical slot (chunk(s) XOR f(lane)) * V + s % V.
        slot = register_idx % self.topk
        vector_words = self.router_load_vector_words
        physical_slot = (Int32(slot // vector_words) ^ self._router_slot_swizzle()) * Int32(vector_words) + Int32(
            slot % vector_words
        )
        return (token_idx, physical_slot)

    @cute.jit
    def _route_metadata(self, flat_topk_index: Int32, copy_info: Int32) -> TokenSrcMetadata:
        """Unfold a sorted element (flat route index + packed _CopyInfo) into the wire metadata record."""
        info = _CopyInfo.unpack(copy_info)
        return TokenSrcMetadata(
            src_rank=Int32(self._router_local_rank),
            src_token=flat_topk_index // Int32(self.topk),
            src_topk=flat_topk_index % Int32(self.topk),
            dst_order_id=info.dst_order_id,
            dst_token_cnt=info.dst_token_cnt,
        )

    @cute.jit
    def _dump_contiguous_router_output(self, sorted_elements: cute.Tensor, total_valid_routes: Int32) -> None:
        block_thread_count = self.router_warps_per_cta * 32
        metadata_address = self._device_workspace.ptr(self.sorted_metadata_region).toint()
        if cutlass.const_expr(self.carry_topk_scores):
            score_address = self._device_workspace.ptr(self.sorted_scores_region).toint()
        dump_round_count = (total_valid_routes + Int32(block_thread_count - 1)) // Int32(block_thread_count)
        for dump_round in cutlass.range(dump_round_count, unroll=4):
            position = Int32(dump_round * block_thread_count) + self._router_thread_idx
            predicate = Int32(position < total_valid_routes)
            element = _SortedElement.from_packed(sorted_elements[position])
            metadata = self._route_metadata(element.flat_topk_index, element.copy_info)
            stg_b64(metadata_address + Int64(position) * Int64(TokenSrcMetadata.nbytes), metadata.pack(), predicate)
            if cutlass.const_expr(self.carry_topk_scores):
                stg_f32(score_address + Int64(position) * Int64(4), element.topk_score, predicate)

    @cute.jit
    def _dump_router_output_by_expert(
        self,
        histogram: cute.Tensor,
        expert_run_starts: cute.Tensor,
        expert_dump_bases: cute.Tensor,
        sorted_elements: cute.Tensor,
    ) -> None:
        metadata_address = self._device_workspace.ptr(self.sorted_metadata_region).toint()
        if cutlass.const_expr(self.carry_topk_scores):
            score_address = self._device_workspace.ptr(self.sorted_scores_region).toint()
        expert_round_count = ceil_div(self.expert_count_padded, self.router_warps_per_cta)
        for expert_round in cutlass.range_constexpr(expert_round_count):
            expert = self._router_warp_idx + Int32(expert_round * self.router_warps_per_cta)
            if expert < Int32(self.expert_count_padded):
                run_begin = expert_run_starts[expert]
                run_length = histogram[expert]
                dump_begin = expert_dump_bases[expert]
                route_round_count = (run_length + Int32(31)) // Int32(32)
                for route_round in cutlass.range(route_round_count, unroll=1):
                    route = Int32(route_round) * Int32(32) + self._router_lane_idx
                    predicate = Int32(route < run_length)
                    element = _SortedElement.from_packed(sorted_elements[predicate * (run_begin + route)])
                    output_position = dump_begin + route
                    metadata = self._route_metadata(element.flat_topk_index, element.copy_info)
                    packed_metadata = metadata.pack()
                    stg_b64(
                        metadata_address + Int64(output_position) * Int64(TokenSrcMetadata.nbytes),
                        packed_metadata,
                        predicate,
                    )
                    if cutlass.const_expr(self.carry_topk_scores):
                        stg_f32(score_address + Int64(output_position) * Int64(4), element.topk_score, predicate)

    @cute.jit
    def local_expert_sizes(self, device_workspace: DeviceWorkspace, local_rank: Int32) -> cute.Tensor:
        """Return this rank's contiguous expert-size view."""
        sizes = device_workspace.tensor(self.sizes_region)
        expert_begin = local_rank * Int32(self.experts_per_rank)
        return cute.make_tensor(sizes.iterator + expert_begin, cute.make_layout((self.experts_per_rank,)))

    @property
    def metadata_ready_target(self) -> int:
        return self.router_push_cta_count * self.world_size

    @cute.jit
    def sizes_tensor(self, device_workspace: DeviceWorkspace) -> cute.Tensor:
        return device_workspace.tensor(self.sizes_region)

    @cute.jit
    def pool_expert_base_tensor(self, device_workspace: DeviceWorkspace) -> cute.Tensor:
        return device_workspace.tensor(self.pool_expert_base_region)

    @cute.jit
    def token_src_metadata_pointer(self, device_workspace: DeviceWorkspace) -> cute.Pointer:
        return device_workspace.ptr(self.token_src_metadata_region)

    @cute.jit
    def wait_for_sizes_ready(self, device_workspace: DeviceWorkspace, sleep_cycles: int = 1000) -> None:
        thread_idx, _, _ = cute.arch.thread_idx()
        lane_idx = thread_idx % Int32(32)
        if lane_idx == Int32(0):
            sizes_ready = device_workspace.ptr(self.sizes_ready_region)
            while cute.arch.load(sizes_ready, Int32, sem="acquire", scope="sys") != Int32(self.world_size):
                nanosleep(sleep_cycles)
        cute.arch.sync_warp()

    @cute.jit
    def wait_for_metadata_ready(self, device_workspace: DeviceWorkspace, sleep_cycles: int = 1000) -> None:
        if cutlass.const_expr(self.ll_route_exchange):
            raise ValueError("With ll_route_exchange no router notifies metadata_ready; poll the pool records instead.")
        thread_idx, _, _ = cute.arch.thread_idx()
        lane_idx = thread_idx % Int32(32)
        if lane_idx == Int32(0):
            metadata_ready = device_workspace.ptr(self.metadata_ready_region)
            while cute.arch.load(metadata_ready, Int32, sem="acquire", scope="sys") != Int32(
                self.metadata_ready_target
            ):
                nanosleep(sleep_cycles)
        cute.arch.sync_warp()

    @cute.jit
    def token_src_metadata_tensor(self, device_workspace: DeviceWorkspace) -> cute.Tensor:
        return device_workspace.tensor(self.token_src_metadata_region)

    @cute.jit
    def valid_rank_mask_tensor(self, device_workspace: DeviceWorkspace) -> cute.Tensor:
        return device_workspace.tensor(self.valid_rank_mask_region)

    @cute.jit
    def fc1_topk_scores_tensor(self, device_workspace: DeviceWorkspace) -> Optional[cute.Tensor]:
        if cutlass.const_expr(not self.carry_topk_scores):
            return None
        return device_workspace.tensor(self.fc1_topk_scores_region)


class TokenCommDedup(TokenCommNonDeterministic):
    """Token communication with combine dedup: the dispatch is the base class's, the combine is its own."""

    reduction_round_group: ClassVar[int] = 4
    # Last-copy reduce: two copies per 1-D TMA through two buffers, so per-warp SMEM is 2 x 2 x chunk.
    token_back_copies_per_fill: ClassVar[int] = 2
    token_back_fill_buffers: ClassVar[int] = 2
    # Epilogue-tail ring (in the kernel's FC2 staging SMEM): two fill buffers of one copy.
    epilogue_tail_fill_buffers: ClassVar[int] = 2
    epilogue_tail_copies_per_fill: ClassVar[int] = 1
    # Combine-warp fc2_done prefix-wait spin cadence (ns). Diagnostic override: MEGA_DEDUP_WAIT_SLEEP_NS.
    fc2_done_wait_sleep_ns: ClassVar[int] = int(os.environ.get("MEGA_DEDUP_WAIT_SLEEP_NS", "500"))
    # Backoff cap (ns) of that spin; polling every 0.5 us slows the MMA/epilogue warps (DSV4 T8192: -12 us).
    fc2_done_wait_sleep_max_ns: ClassVar[int] = int(os.environ.get("MEGA_DEDUP_WAIT_SLEEP_MAX_NS", "8000"))
    # SMEM cap per combine warp for the fill buffers (reuse mode shares the token_in overlay).
    stage_ring_budget_bytes: ClassVar[int] = 12288
    supported_token_back_modes: ClassVar[tuple] = ("standalone_warps", "reuse_dispatch_warps", "hybrid_warps")
    standalone_combine_modes: ClassVar[tuple] = ("standalone_warps", "hybrid_warps")

    fc1_ready_region = "nvlink.token_comm_dedup.fc1_ready"
    fc1_activation_region = "nvlink.token_comm_dedup.fc1_activation"
    fc1_activation_sf_region = "nvlink.token_comm_dedup.fc1_activation_sf"
    fc2_done_region = "nvlink.token_comm_dedup.fc2_done"
    fc2_order_output_region = "nvlink.token_comm_dedup.fc2_order_output"
    fc2_fold_staging_region = DedupCopyLayout.fold_staging_region
    fold_count_region = "nvlink.token_comm_dedup.fold_count"
    pre_reduced_activation_region = "nvlink.token_comm_dedup.pre_reduced_activation"
    pre_reduced_activation_sf_region = "nvlink.token_comm_dedup.pre_reduced_activation_sf"
    token_back_schedule_region = "nvlink.token_comm_dedup.token_back_schedule"

    token_in_mbarrier_region = "nvlink.token_comm_dedup.main_smem.token_in_mbarriers"
    token_back_mbarrier_region = "nvlink.token_comm_dedup.main_smem.token_back_mbarriers"
    expert_sizes_smem_region = "nvlink.token_comm_dedup.main_smem.expert_sizes"
    token_in_activation_smem_region = "nvlink.token_comm_dedup.main_smem.token_in_activation"
    token_in_sf_smem_region = "nvlink.token_comm_dedup.main_smem.token_in_sf"
    token_in_sf_group_region = "nvlink.token_comm_dedup.main_smem.token_in_sf_group"
    token_back_activation_smem_region = "nvlink.token_comm_dedup.main_smem.token_back_activation"
    # hybrid_warps: second set of rings for the dispatch warps, overlaid on their token_in stage.
    token_back_reuse_activation_smem_region = "nvlink.token_comm_dedup.main_smem.token_back_reuse_activation"
    # dedup_epilogue_tail_combine: mbarriers of the four epilogue-warp workers.
    token_back_tail_mbarrier_region = "nvlink.token_comm_dedup.main_smem.token_back_tail_mbarriers"
    epilogue_tail_worker_warps: ClassVar[int] = 4

    @classmethod
    def impl_desc_require(cls) -> dict[str, type]:
        return {
            **super().impl_desc_require(),
            # Set by the kernel: False on sm_100/sm_103, which lack fma.f32x2.bf16x2 (widen + fma.f32x2 instead).
            "dedup_mixed_precision_fma": OptionalRequirement(bool),
            # The epilogue warps join the combine after their last tile (atomic-counter schedule only).
            "dedup_epilogue_tail_combine": OptionalRequirement(bool),
            # Copies per combine fill (one 1-D TMA).
            "dedup_copies_per_fill": OptionalRequirement(int),
            # Cap (ns) of the fc2_done poll backoff.
            "dedup_poll_max_sleep_ns": OptionalRequirement(int),
            # Ask for the LL route exchange (token_comm.py); in effect unless ll_route_exchange_blockers names a reason.
            "ll_route_exchange": OptionalRequirement(bool),
            # Order-buffer copy slots per group (None or topk: full; 2..topk-1: fold overflow through ring staging).
            "dedup_copy_slots": OptionalRequirement(Optional[int]),
            # True when the host kernel's FC2 epilogue routes stores via DedupCopyLayout (Rubin mega kernel).
            "dedup_epilogue_stores_by_layout": OptionalRequirement(bool),
        }

    @staticmethod
    def resolve_copy_slots(copy_slots, topk: int) -> int:
        if copy_slots is None:
            return topk
        fewest = DedupCopyLayout.fold_sum_slots
        if type(copy_slots) is not int or not (copy_slots == topk or fewest <= copy_slots < topk):
            raise ValueError(f"dedup_copy_slots must be topk ({topk}) or an int in [{fewest}, {topk - 1}], got {copy_slots!r}.")
        return copy_slots

    @staticmethod
    def copy_buffer_rows(
        *,
        copy_slots: int,
        topk: int,
        world_size: int,
        max_tokens_per_rank: int,
        ring_token_blocks: int,
        tokens_per_block: int,
    ) -> Tuple[int, int]:
        order_rows = max_tokens_per_rank * world_size * copy_slots
        fold_staging_rows = ring_token_blocks * tokens_per_block if copy_slots < topk else 0
        return order_rows, fold_staging_rows

    @staticmethod
    def validate_copy_slots(
        *,
        copy_slots: int,
        topk: int,
        ring_token_blocks: int,
        epilogue_stores_by_layout: bool,
        token_back_mode: str,
        token_back_ready_granularity: str,
        epilogue_tail_combine: bool,
        reduce_topk_in_kernel: bool,
        stage_slots: int,
    ) -> None:
        if not copy_slots < topk:
            return
        if not epilogue_stores_by_layout:
            raise NotImplementedError("dedup_copy_slots below topk requires an FC2 epilogue that routes by DedupCopyLayout.")
        if not ring_token_blocks:
            raise ValueError("dedup_copy_slots below topk requires a ring workspace (ring_token_blocks).")
        if token_back_mode != "standalone_warps":
            raise NotImplementedError(f"dedup_copy_slots below topk requires token_back_mode='standalone_warps', got {token_back_mode!r}.")
        if token_back_ready_granularity != "token_tile":
            raise ValueError(f"dedup_copy_slots below topk requires token_back_ready_granularity='token_tile', got {token_back_ready_granularity!r}.")
        if epilogue_tail_combine:
            raise NotImplementedError("dedup_copy_slots below topk is not supported with dedup_epilogue_tail_combine.")
        if reduce_topk_in_kernel:
            raise NotImplementedError("dedup_copy_slots below topk is not supported with reduce_topk_in_kernel.")
        min_slots = 1 + DedupCopyLayout.fold_sum_slots
        if stage_slots < min_slots:
            raise ValueError(f"dedup_copy_slots below topk requires at least {min_slots} SMEM chunk slots, got {stage_slots}.")

    def __init__(self, problem_desc: ProblemDesc, impl_desc: ImplDesc) -> None:
        self.mixed_precision_fma = bool(impl_desc.get("dedup_mixed_precision_fma", True))
        self.epilogue_tail_combine = bool(impl_desc.get("dedup_epilogue_tail_combine", False))
        # Every epilogue warp is a tail worker: four per epilogue warpgroup.
        self.epilogue_tail_worker_warps = 4 * int(impl_desc.get("epilogue_warpgroups", 1))
        copies_per_fill = impl_desc.get("dedup_copies_per_fill")
        if copies_per_fill is not None:
            if not 1 <= copies_per_fill <= 4:
                raise ValueError(f"dedup_copies_per_fill must be in [1, 4], got {copies_per_fill}.")
            self.token_back_copies_per_fill = int(copies_per_fill)
        poll_max_sleep_ns = impl_desc.get("dedup_poll_max_sleep_ns")
        if poll_max_sleep_ns is not None:
            if poll_max_sleep_ns < self.fc2_done_wait_sleep_ns:
                raise ValueError(
                    f"dedup_poll_max_sleep_ns must be >= {self.fc2_done_wait_sleep_ns}, got {poll_max_sleep_ns}."
                )
            self.fc2_done_wait_sleep_max_ns = int(poll_max_sleep_ns)
        self.copy_slots = self.resolve_copy_slots(impl_desc.get("dedup_copy_slots"), int(problem_desc["topk"]))
        self.epilogue_stores_by_layout = bool(impl_desc.get("dedup_epilogue_stores_by_layout", False))
        super().__init__(problem_desc, impl_desc)

    def _make_router(self, problem_desc: ProblemDesc, impl_desc: ImplDesc) -> _DedupMetadataPushRouter:
        return _DedupMetadataPushRouter(problem_desc, impl_desc)

    def ll_route_exchange_blockers(self, problem_desc: ProblemDesc, impl_desc: ImplDesc) -> Tuple[str, ...]:
        """Why this configuration keeps the fenced route exchange when ll_route_exchange is asked for (empty: it
        does not). The epilogue-tail combine acquires metadata_ready before its first claim."""
        blockers = super().ll_route_exchange_blockers(problem_desc, impl_desc)
        return blockers + (("dedup_epilogue_tail_combine",) if self.epilogue_tail_combine else ())

    @property
    def ll_route_exchange(self) -> bool:
        """Whether the router pushes sizes and pool records as LL words (no metadata_ready)."""
        return self._router.ll_route_exchange

    def _validate_configuration(self) -> None:
        super()._validate_configuration()
        if not self.activation_is_quantized:
            raise NotImplementedError("Combine dedup requires quantized tokens.")
        if self.combine_stage_depth != 1:
            raise ValueError("Combine dedup streams its copies through its own fill buffers; comm_stage_depths[1] must be 1.")
        if self.epilogue_tail_combine and self.token_back_schedule_mode != "atomic_counter":
            raise ValueError("dedup_epilogue_tail_combine needs the atomic-counter token_back schedule (late joiners claim).")
        if self.combine_format.is_quantized or self.combine_format.act_dtype is not cutlass.BFloat16:
            raise ValueError("Combine dedup supports the BF16 combine format only.")
        if self.hidden_size % 128 != 0:
            raise ValueError("Combine dedup requires hidden_size divisible by the 128-wide FC2 epilogue tile.")
        self.validate_copy_slots(
            copy_slots=self.copy_slots,
            topk=self.topk,
            ring_token_blocks=self.ring_token_blocks,
            epilogue_stores_by_layout=self.epilogue_stores_by_layout,
            token_back_mode=self.token_back_mode,
            token_back_ready_granularity=self.token_back_ready_granularity,
            epilogue_tail_combine=self.epilogue_tail_combine,
            reduce_topk_in_kernel=self.reduce_topk_in_kernel,
            stage_slots=self.token_back_stage_slots,
        )

    @property
    def copy_layout(self) -> DedupCopyLayout:
        fewer = self.copy_slots < self.topk
        return DedupCopyLayout(
            world_size=self.world_size,
            topk=self.topk,
            copy_slots=self.copy_slots,
            chunk_bytes=self.order_chunk_bytes,
            chunks_per_row=self.order_chunks_per_row,
            fold_staging_blocks=self.ring_token_blocks if fewer else 0,
            tokens_per_block=self.tokens_per_fc1_ready_slot if fewer else 0,
        )

    @property
    def token_back_push_data(self) -> bool:
        # Dedup always pushes from the combine warps (reuse_dispatch_warps / standalone_warps).
        return True

    @property
    def output_token_bytes(self) -> int:
        return self.hidden_size * int(self.combine_format.act_dtype.width) // 8

    # The FC2 epilogue writes 128-hidden CTA tiles; a chunk must hold whole tiles so one tile never straddles two.
    order_chunk_granule_bytes: ClassVar[int] = 256

    @property
    def token_back_stage_slots(self) -> int:
        """Chunk slots of SMEM per combine warp: fill buffers x copies per fill."""
        return self.token_back_fill_buffers * self.token_back_copies_per_fill

    def _order_chunk_bytes_for(self, available_bytes_per_warp: int) -> int:
        """Bytes per hidden chunk of the order buffer / last-copy reduce: the per-warp budget divided by the
        ``token_back_stage_slots`` chunk slots, capped at the configured chunk size and the row, rounded down to the
        256 B granule; the row's last chunk may be partial (padded in the buffer)."""
        row_bytes = self.output_token_bytes
        granule = self.order_chunk_granule_bytes
        chunk = min(self.token_back_chunk_bytes, available_bytes_per_warp // self.token_back_stage_slots)
        chunk = min(chunk, ceil_div(row_bytes, granule) * granule)
        chunk = chunk // granule * granule
        if chunk < granule:
            raise ValueError(
                f"Token-back fill buffers too small: {available_bytes_per_warp} B per warp for "
                f"{self.token_back_stage_slots} chunk slots gives a {chunk} B chunk (need >= {granule} B)."
            )
        if chunk > 32 * 16 * self.reduction_round_group:
            raise ValueError(f"Token-back chunk {chunk} B exceeds one reduce round; its accumulators must fit registers.")
        return chunk

    @property
    def hybrid_token_back(self) -> bool:
        """hybrid_warps: the standalone combine warps AND the dispatch warps (after token_in) both run token_back.
        Twice the combine workers for the same chunk size; wins where the combine tail dominates (Qwen T>=8k:
        -5..-7 %), loses where mainloop interference dominates (DSV4 8k: +6 %)."""
        return self.token_back_mode == "hybrid_warps"

    @property
    def token_back_worker_groups(self) -> int:
        return 2 if self.hybrid_token_back else 1

    def _token_back_available_bytes_per_warp(self) -> int:
        if self.token_back_mode in ("standalone_warps", "hybrid_warps"):
            # hybrid: one chunk size for both groups (the order-buffer layout is shared).
            return self.stage_ring_budget_bytes
        activation_bytes = self.bytes_per_token
        sf_bytes = self.activation_sf_hidden_padded * int(self.activation_sf_dtype.width) // 8
        return max(activation_bytes + sf_bytes, self.stage_ring_budget_bytes)

    @property
    def order_chunk_bytes(self) -> int:
        """Hidden chunk of the order buffer layout [T, R, chunks_per_row, K, chunk]."""
        return self._order_chunk_bytes_for(self._token_back_available_bytes_per_warp())

    @property
    def epilogue_tail_ring_bytes(self) -> int:
        """SMEM ring of the epilogue-tail workers (the kernel's FC2 staging SMEM must hold it)."""
        return self.epilogue_tail_worker_warps * self.epilogue_tail_warp_ring_bytes

    @property
    def epilogue_tail_warp_ring_bytes(self) -> int:
        return self.epilogue_tail_fill_buffers * self.epilogue_tail_copies_per_fill * self.order_chunk_bytes

    @property
    def order_chunks_per_row(self) -> int:
        return ceil_div(self.output_token_bytes, self.order_chunk_bytes)

    @property
    def order_block_bytes(self) -> int:
        return self.copy_layout.order_block_bytes

    @cute.jit
    def launch_router(
        self,
        topk_indices: cute.Tensor,
        topk_scores: Optional[cute.Tensor],
        local_rank: Int32,
        local_workspace: cute.Pointer,
        shared_workspace: cute.Pointer,
        peer_rank_ptr_mapper_host,
        device_workspace: DeviceWorkspace,
        stream: cuda.CUstream,
        # Blackwell call shape; unsupported, must be None.
        gin_dev_comm=None,
        gin_window=None,
        shared_window_offset=None,
        router_activation=None,
        router_activation_sf=None,
        fc1_activation_per_token_scale=None,
        tmp_buffer: Optional[cute.Pointer] = None,  # caller-owned tmp buffer; None: the data stays in local_workspace
    ) -> None:
        if cutlass.const_expr(
            gin_dev_comm is not None
            or gin_window is not None
            or shared_window_offset is not None
            or router_activation is not None
            or router_activation_sf is not None
            or fc1_activation_per_token_scale is not None
        ):
            raise ValueError("TokenCommDedup's router takes no GIN resources, relay payload or per-token scales.")
        self._router.launch_router(
            topk_indices,
            topk_scores,
            local_rank,
            local_workspace,
            shared_workspace,
            peer_rank_ptr_mapper_host,
            device_workspace,
            stream,
            tmp_buffer=tmp_buffer,
        )

    @property
    def sizes_ready_target(self) -> int:
        return self._router.world_size

    @staticmethod
    def validate_ring_paths(
        *,
        dispatch_stage_depth: int,
        combine_stage_depth: int,
        token_back_schedule_mode: str,
        token_back_mode: str,
        tokens_per_block: int,
    ) -> None:
        if dispatch_stage_depth != 1 and tokens_per_block % 128 != 0:
            raise NotImplementedError(
                "The ring workspace with comm_stage_depths[0]>1 requires a token tile divisible by 128 "
                f"(got {tokens_per_block})."
            )

    @property
    def fc2_output_in_ring(self) -> bool:
        return False

    def _register_main_workspace(self, workspace: DeviceWorkspace) -> None:
        """Register the dispatch pools and FC2 counters, then the order buffer and the (T, R, H) plane."""
        workspace.register(
            self.fc1_ready_region,
            cutlass.Int32,
            (self.max_fc1_ready_slot_count,),
            buffer_space="local",
            reset="tail_reset",
        )
        workspace.register(
            self.fc1_activation_region,
            self.activation_dtype,
            (self.fc1_pool_token_count * self.hidden_size,),
            buffer_space="local",
            byte_alignment=128,
        )
        workspace.register(
            self.fc1_activation_sf_region,
            self.activation_sf_dtype,
            (self.fc1_pool_sf_token_count * self.activation_sf_hidden_padded,),
            buffer_space="local",
            byte_alignment=128,
        )
        # One completion counter per local expert, or per token tile.
        fc2_done_slots = (
            self.max_fc1_ready_slot_count if self.token_back_ready_granularity == "token_tile" else self.experts_per_rank
        )
        workspace.register(
            self.fc2_done_region, cutlass.Int32, (fc2_done_slots,), buffer_space="local", reset="tail_reset"
        )
        order_rows, fold_staging_rows = self.copy_buffer_rows(
            copy_slots=self.copy_slots,
            topk=self.topk,
            world_size=self.world_size,
            max_tokens_per_rank=self.max_tokens_per_rank,
            ring_token_blocks=self.ring_token_blocks,
            tokens_per_block=self.tokens_per_fc1_ready_slot,
        )
        row_elements = self.copy_layout.row_bytes * 8 // int(self.combine_format.act_dtype.width)
        workspace.register(
            self.fc2_order_output_region,
            self.combine_format.act_dtype,
            (order_rows * row_elements,),
            buffer_space="local",
            byte_alignment=128,
        )
        if self.copy_slots < self.topk:
            workspace.register(
                self.fc2_fold_staging_region,
                self.combine_format.act_dtype,
                (fold_staging_rows * row_elements,),
                buffer_space="local",
                byte_alignment=128,
            )
            workspace.register(
                self.fold_count_region,
                cutlass.Int32,
                (self.max_tokens_per_rank * self.world_size,),
                buffer_space="local",
                reset="tail_reset",
            )
        if self.token_back_schedule_mode == "atomic_counter":
            workspace.register(
                self.token_back_schedule_region, cutlass.Int32, (1,), buffer_space="local", reset="tail_reset"
            )

        if not self.reduce_topk_in_kernel:
            # One slot per pushing rank (not per topk): the receiver sums the slots named by valid_rank_mask.
            workspace.register(
                self.pre_reduced_activation_region,
                self.combine_format.act_dtype,
                (self.max_tokens_per_rank, self.world_size, self.hidden_size),
                buffer_space="shared",
                mem_order=(2, 1, 0),
                byte_alignment=128,
            )

    def register_smem_regions(self, workspace: SmemWorkspace) -> None:
        workspace.register_mbarrier(self.token_in_mbarrier_region, self.dispatch_warp_count * self.dispatch_stage_depth)
        if self.token_back_enabled:
            workspace.register_mbarrier(
                self.token_back_mbarrier_region,
                self.transfer_warp_count * self.token_back_worker_groups * self.token_back_fill_buffers,
            )
            if self.epilogue_tail_combine:
                workspace.register_mbarrier(
                    self.token_back_tail_mbarrier_region, self.epilogue_tail_worker_warps * self.epilogue_tail_fill_buffers
                )
        workspace.register_tensor(
            self.expert_sizes_smem_region, cutlass.Int32, (self.experts_per_rank,), byte_alignment=16
        )
        transfer_overlay = workspace.create_overlay("nvlink.token_comm_dedup.main_smem.transfer")
        self._register_token_in_staging(transfer_overlay.add_lifetime("token_in"))
        if not self.token_back_enabled:
            return

        if self.token_back_mode in self.standalone_combine_modes:
            token_back_lifetime = workspace.create_overlay(
                "nvlink.token_comm_dedup.main_smem.standalone_token_back"
            ).add_lifetime("token_back")
        else:
            token_back_lifetime = transfer_overlay.add_lifetime("token_back")

        # Per warp: two fill buffers of two chunk slots; reuse mode shares the token_in overlay.
        chunk_bytes = self.order_chunk_bytes
        chunk_elements = chunk_bytes * 8 // int(self.combine_format.act_dtype.width)
        token_back_lifetime.register_tensor(
            self.token_back_activation_smem_region,
            self.combine_format.act_dtype,
            (self.transfer_warp_count, self.token_back_stage_slots, chunk_elements),
            byte_alignment=16,
        )
        if self.hybrid_token_back:
            # Dispatch warps' buffers live in their own token_in overlay (free once token_in is done).
            transfer_overlay.add_lifetime("token_back").register_tensor(
                self.token_back_reuse_activation_smem_region,
                self.combine_format.act_dtype,
                (self.transfer_warp_count, self.token_back_stage_slots, chunk_elements),
                byte_alignment=16,
            )

    def _validate_cta_split(self) -> None:
        super()._validate_cta_split()
        if not self.token_back_on_compute_ctas or self.comm_cta_join_combine or self.epilogue_tail_combine:
            raise ValueError(
                "Combine dedup with dedicated communication CTAs reduces on the compute CTAs only: it needs "
                "token_back_on_compute_ctas, without comm_cta_join_combine or dedup_epilogue_tail_combine."
            )
        if self.token_back_schedule_mode != "atomic_counter":
            raise ValueError("Combine dedup with dedicated communication CTAs needs the atomic_counter token-back schedule.")
        if self.combine_warp_count > self.transfer_warp_count:
            raise ValueError(
                f"Combine dedup with dedicated communication CTAs takes at most {self.transfer_warp_count} combine "
                f"warps per CTA (one fill buffer set each); got {self.combine_warp_count}."
            )
        if self.combine_gated_warps > 0:
            raise ValueError("combine_gated_warps is not supported with combine dedup.")

    def register_split_token_back_smem(self, workspace: SmemWorkspace) -> None:
        """Declare the combine warps' fill buffers on a compute CTA of a split."""
        if not self.token_back_enabled:
            return
        workspace.register_mbarrier(
            self.token_back_mbarrier_region,
            self.transfer_warp_count * self.token_back_worker_groups * self.token_back_fill_buffers,
        )
        chunk_elements = self.order_chunk_bytes * 8 // int(self.combine_format.act_dtype.width)
        workspace.create_overlay("nvlink.token_comm_dedup.main_smem.standalone_token_back").add_lifetime(
            "token_back"
        ).register_tensor(
            self.token_back_activation_smem_region,
            self.combine_format.act_dtype,
            (self.transfer_warp_count, self.token_back_stage_slots, chunk_elements),
            byte_alignment=16,
        )

    @cute.jit
    def fc2_activation_tensor(self, device_workspace: DeviceWorkspace) -> Optional[cute.Tensor]:
        """Base of the order buffer as a (T*R*K, 1, hidden) tensor. Only the base pointer and the hidden extent
        (shape[2]) are meaningful: the epilogue addresses rows through the chunked layout
        [T, R, chunks_per_row, K, chunk] (``dedup_chunk_bytes`` / ``dedup_chunks_per_row`` in its impl_desc)."""
        rows = self.max_tokens_per_rank * self.world_size * self.copy_slots
        return cute.make_tensor(
            device_workspace.ptr(self.fc2_order_output_region),
            cute.make_layout((rows, 1, self.hidden_size), stride=(self.hidden_size, self.hidden_size, 1)),
        )

    @cute.jit
    def valid_rank_mask_tensor(self, device_workspace: DeviceWorkspace) -> cute.Tensor:
        return self._router.valid_rank_mask_tensor(device_workspace)

    @property
    def ranks_per_node(self) -> int:
        return self.world_size

    def fc1_activation_per_token_scales_tensor(self, device_workspace: DeviceWorkspace) -> Optional[cute.Tensor]:
        return None

    @cute.jit
    def token_back(self, smem_workspace: SmemWorkspace, smem_base: cute.Pointer) -> None:
        """Combine warps: walk the pool metadata in expert order, wait for the ``fc2_done`` prefix up to the current
        expert, and for every last copy (``order == cnt - 1``) reduce the block's copies in fp32 (order 0..cnt-1),
        round once to bf16 and push it to the source rank. Single-copy rows are pushed by the FC2 epilogue."""
        transfer_warp_idx = self._transfer_warp_idx
        lane_idx = self._lane_idx
        if cutlass.const_expr(not self.token_back_enabled):
            return
        # Transfer-warp group: 0 = dispatch warps (8-11), 1 = standalone combine warps (12-15).
        thread_idx, _, _ = cute.arch.thread_idx()
        transfer_group = cute.arch.make_warp_uniform(
            Int32(thread_idx // Int32(self.transfer_thread_count) == Int32(3))
        )

        workers_per_cta = self.transfer_warp_count * self.token_back_worker_groups
        worker_in_cta = transfer_warp_idx
        if cutlass.const_expr(self.hybrid_token_back):
            worker_in_cta = transfer_group * Int32(self.transfer_warp_count) + transfer_warp_idx
        global_worker_idx = self._linear_cta_idx * Int32(workers_per_cta) + worker_in_cta
        global_worker_count = Int32(self.promised_launchable_sm_count * workers_per_cta)
        token_back_mbarriers = smem_workspace.ptr(self.token_back_mbarrier_region, smem_base)
        worker_mbarriers = token_back_mbarriers + worker_in_cta * Int32(self.token_back_fill_buffers)
        token_back_stages = smem_workspace.tensor(self.token_back_activation_smem_region, smem_base)
        worker_stages = token_back_stages[transfer_warp_idx, None, None]  # (stage_slots, chunk_elements)
        if cutlass.const_expr(self.hybrid_token_back):
            # Dispatch warps (group 0) reduce in the rings overlaid on their finished token_in stage.
            reuse_stages = smem_workspace.tensor(self.token_back_reuse_activation_smem_region, smem_base)
            if transfer_group == Int32(0):
                worker_stages = reuse_stages[transfer_warp_idx, None, None]
        chunk_bytes = cute.size(worker_stages, mode=[1]) * int(self.combine_format.act_dtype.width) // 8
        if lane_idx == Int32(0):
            for buffer_idx in cutlass.range_constexpr(self.token_back_fill_buffers):
                cute.arch.mbarrier_init(worker_mbarriers + buffer_idx, 1)
        cute.arch.sync_warp()

        if cutlass.const_expr(self.cta_specialized):
            # A compute CTA of a split ran no token-in: read the sizes from the device and number the combine
            # warps over the CTAs that carry them.
            self._router.wait_for_sizes_ready(self._device_workspace)
            owned_sizes = self._router.local_expert_sizes(self._device_workspace, self._local_rank)
            self._router.wait_for_metadata_ready(self._device_workspace)
            global_worker_idx = self._combine_worker_idx
            global_worker_count = Int32(self.combine_cta_count * self.combine_warp_count)
        else:
            owned_sizes = smem_workspace.tensor(self.expert_sizes_smem_region, smem_base)
        if cutlass.const_expr(not self.cta_specialized and self.token_back_mode in ("standalone_warps", "hybrid_warps")):
            # The dispatch warps already met this barrier inside token_in (hybrid); only the standalone group waits.
            if cutlass.const_expr(self.token_back_mode == "standalone_warps") or transfer_group == Int32(1):
                sizes_ready_barrier = pipeline.NamedBarrier(
                    barrier_id=self.standalone_size_barrier_id, num_threads=2 * self.transfer_thread_count
                )
                sizes_ready_barrier.arrive_and_wait()

        self._token_back_loop(
            owned_sizes,
            global_worker_idx,
            global_worker_count,
            worker_mbarriers,
            worker_stages.iterator.toint(),
            chunk_bytes,
            self.token_back_copies_per_fill,
            self.token_back_fill_buffers,
        )

    @cute.jit
    def token_back_epilogue_tail(
        self, smem_workspace: SmemWorkspace, smem_base: cute.Pointer, epilogue_warp: Int32, ring: cute.Pointer
    ) -> None:
        """The epilogue warps, after their last tile, claim and reduce the remaining blocks in ``ring``."""
        if cutlass.const_expr(not self.epilogue_tail_combine):
            return
        lane_idx = self._lane_idx
        chunk_bytes = self.order_chunk_bytes
        warp_mbarriers = smem_workspace.ptr(self.token_back_tail_mbarrier_region, smem_base) + epilogue_warp * Int32(
            self.epilogue_tail_fill_buffers
        )
        stage_base = ring.toint() + epilogue_warp * Int32(self.epilogue_tail_warp_ring_bytes)
        if lane_idx == Int32(0):
            for buffer_idx in cutlass.range_constexpr(self.epilogue_tail_fill_buffers):
                cute.arch.mbarrier_init(warp_mbarriers + buffer_idx, 1)
        cute.arch.sync_warp()
        # A CTA without a work tile gets here right after sizes_ready, before the routers push the metadata the
        # claims read.
        self._router.wait_for_metadata_ready(self._device_workspace)
        sizes = self._router.sizes_tensor(self._device_workspace)
        owned_sizes = cute.make_tensor(
            sizes.iterator + self._local_rank * Int32(self.experts_per_rank), cute.make_layout((self.experts_per_rank,))
        )
        self._token_back_loop(
            owned_sizes,
            Int32(0),
            Int32(1),
            warp_mbarriers,
            stage_base,
            chunk_bytes,
            self.epilogue_tail_copies_per_fill,
            self.epilogue_tail_fill_buffers,
        )

    @cute.jit
    def _token_back_loop(
        self,
        owned_sizes: cute.Tensor,
        global_worker_idx: Int32,
        global_worker_count: Int32,
        worker_mbarriers: cute.Pointer,
        stage_base,
        chunk_bytes: int,
        copies_per_fill: int,
        fill_buffers: int,
    ) -> None:
        """Claim pool tokens in expert order and reduce + push every multi-copy block whose last copy they hold."""
        lane_idx = self._lane_idx
        pool_expert_bases = self._router.pool_expert_base_tensor(self._device_workspace)
        token_metadata_pointer = self._router.token_src_metadata_pointer(self._device_workspace)
        order_pointer = self._device_workspace.ptr(self.fc2_order_output_region)
        # Fills issued by this worker so far: fill s uses buffer s % 2 and phase (s // 2) & 1 of its mbarrier.
        fill_sequence = Int32(0)

        iket.range_push("token_back.work")
        next_dense_token = global_worker_idx - global_worker_count
        if cutlass.const_expr(self.token_back_schedule_mode == "atomic_counter"):
            next_dense_token = Int32(0)
        next_dense_token = self.next_token(next_dense_token)
        # Completed prefix of the fc2_done counters: local experts, or token tiles in pool order.
        completed_expert_prefix = Int32(0)
        expert_valid_begin = Int32(0)
        expert_ready_slot_begin = Int32(0)
        local_expert = Int32(0)
        while local_expert < Int32(self.experts_per_rank):
            expert_token_count = owned_sizes[local_expert]
            expert_valid_end = expert_valid_begin + expert_token_count
            while next_dense_token < expert_valid_end:
                token_in_expert = next_dense_token - expert_valid_begin
                pool_token_idx = pool_expert_bases[local_expert] + token_in_expert
                record_address = token_metadata_pointer.toint() + Int64(pool_token_idx) * Int64(TokenSrcMetadata.nbytes)
                if cutlass.const_expr(self.ll_route_exchange):
                    # The claim reads the record before the fc2_done wait, possibly before the token_in that pulls
                    # this token polled it: wait for the LL word here too (a zero slot would read as a single copy).
                    metadata = TokenSrcMetadata.unpack(poll_ll_record(record_address))
                else:
                    metadata = TokenSrcMetadata.load(record_address)
                is_last_copy = (metadata.is_last_copy != Int32(0)) & (metadata.dst_token_cnt > Int32(1))
                reads_fc2_rows = is_last_copy
                if cutlass.const_expr(self.copy_slots < self.topk):
                    layout = self.copy_layout
                    folds = layout.group_folds(metadata)
                    reads_fc2_rows = is_last_copy | folds
                    row_slot = expert_ready_slot_begin + token_in_expert // Int32(self.tokens_per_fc1_ready_slot)
                    if not folds:
                        if lane_idx == Int32(0):
                            red_add_relaxed_gpu_s32(
                                self._device_workspace.element_ptr(self.ring_retire_region, row_slot),
                                self._rows_to_retire(token_in_expert, expert_token_count),
                            )
                if reads_fc2_rows:
                    iket.range_push("token_back.wait_fc2_warp_prefix")
                    if cutlass.const_expr(self.token_back_ready_granularity == "token_tile"):
                        completed_expert_prefix = self._wait_fc2_tile_prefix(
                            completed_expert_prefix,
                            expert_ready_slot_begin + token_in_expert // Int32(self.tokens_per_fc1_ready_slot),
                        )
                    else:
                        completed_expert_prefix = self._wait_fc2_expert_prefix(
                            owned_sizes, completed_expert_prefix, local_expert
                        )
                    iket.range_pop()
                    if cutlass.const_expr(self.copy_slots < self.topk):
                        if folds:
                            retire_slot = Int32(0)
                            retire_rows = Int32(0)
                            if lane_idx == Int32(0):
                                retire_slot = row_slot
                                retire_rows = self._rows_to_retire(token_in_expert, expert_token_count)
                            fill_sequence = self._fold_copy(
                                layout.fold_staging_row(
                                    row_slot, token_in_expert % Int32(self.tokens_per_fc1_ready_slot)
                                ),
                                layout.group_index(metadata, Int32),
                                metadata.dst_order_id,
                                metadata.dst_token_cnt,
                                worker_mbarriers,
                                stage_base,
                                fill_sequence,
                                chunk_bytes,
                                fill_buffers,
                            )
                            if lane_idx == Int32(0):
                                red_add_relaxed_gpu_s32(
                                    self._device_workspace.element_ptr(self.ring_retire_region, retire_slot),
                                    retire_rows,
                                )
                        else:
                            block_index = layout.group_index(metadata)
                            block_address = order_pointer.toint() + block_index * Int64(layout.order_block_bytes)
                            fill_sequence = self._reduce_and_push(
                                block_address,
                                metadata.dst_token_cnt,
                                metadata.src_rank,
                                metadata.src_token,
                                worker_mbarriers,
                                stage_base,
                                fill_sequence,
                                chunk_bytes,
                                copies_per_fill,
                                fill_buffers,
                            )
                    else:
                        block_index = Int64(metadata.src_token) * Int64(self.world_size) + Int64(metadata.src_rank)
                        block_address = order_pointer.toint() + block_index * Int64(self.order_block_bytes)
                        fill_sequence = self._reduce_and_push(
                            block_address,
                            metadata.dst_token_cnt,
                            metadata.src_rank,
                            metadata.src_token,
                            worker_mbarriers,
                            stage_base,
                            fill_sequence,
                            chunk_bytes,
                            copies_per_fill,
                            fill_buffers,
                        )
                next_dense_token = self.next_token(next_dense_token)

            expert_valid_begin = expert_valid_end
            expert_ready_slot_begin = expert_ready_slot_begin + (
                expert_token_count + Int32(self.tokens_per_fc1_ready_slot - 1)
            ) // Int32(self.tokens_per_fc1_ready_slot)
            local_expert = local_expert + Int32(1)
        iket.range_pop()

    @cute.jit
    def _wait_fc2_expert_prefix(self, owned_sizes: cute.Tensor, completed_prefix: Int32, local_expert: Int32) -> Int32:
        """Wait until every local expert up to ``local_expert`` has published all its FC2 tiles; return the prefix."""
        lane_idx = self._lane_idx
        fc2_done = self._device_workspace.ptr(self.fc2_done_region)
        wait_sleep_ns = Int32(self.fc2_done_wait_sleep_ns)
        while completed_prefix <= local_expert:
            prefix_base = (completed_prefix // Int32(32)) * Int32(32)
            checked_expert = prefix_base + Int32(31) - lane_idx
            lane_ready = checked_expert >= Int32(self.experts_per_rank)
            if checked_expert < Int32(self.experts_per_rank):
                checked_count = owned_sizes[checked_expert]
                checked_target = (
                    (checked_count + Int32(self.tokens_per_fc1_ready_slot - 1)) // Int32(self.tokens_per_fc1_ready_slot)
                ) * Int32(self.fc2_done_signals_per_token_tile)
                lane_ready = cute.arch.load(fc2_done + checked_expert, Int32, sem="acquire", scope="gpu") >= checked_target
            ready_mask = cute.arch.vote_ballot_sync(lane_ready)
            completed_prefix = cutlass.min(
                prefix_base + Int32(cute.arch.clz(~ready_mask)), Int32(self.experts_per_rank)
            )
            if completed_prefix <= local_expert:
                nanosleep(wait_sleep_ns)
                wait_sleep_ns = cutlass.min(wait_sleep_ns * Int32(2), Int32(self.fc2_done_wait_sleep_max_ns))
        # The lanes' acquires are ordered, then the copies written with ordinary stores are fenced for the TMA reads.
        cute.arch.sync_warp()
        cute.arch.fence_proxy("async.global")
        return completed_prefix

    @cute.jit
    def _wait_fc2_tile_prefix(self, completed_prefix: Int32, ready_slot: Int32) -> Int32:
        """Wait until every token tile up to ``ready_slot``, in pool order, has published its FC2 tiles."""
        lane_idx = self._lane_idx
        fc2_done = self._device_workspace.ptr(self.fc2_done_region)
        slot_count = self.max_fc1_ready_slot_count
        wait_sleep_ns = Int32(self.fc2_done_wait_sleep_ns)
        while completed_prefix <= ready_slot:
            prefix_base = (completed_prefix // Int32(32)) * Int32(32)
            checked_slot = prefix_base + Int32(31) - lane_idx
            lane_ready = checked_slot >= Int32(slot_count)
            if checked_slot < Int32(slot_count):
                lane_ready = cute.arch.load(fc2_done + checked_slot, Int32, sem="acquire", scope="gpu") >= Int32(
                    self.fc2_done_signals_per_token_tile
                )
            ready_mask = cute.arch.vote_ballot_sync(lane_ready)
            completed_prefix = cutlass.min(prefix_base + Int32(cute.arch.clz(~ready_mask)), Int32(slot_count))
            if completed_prefix <= ready_slot:
                nanosleep(wait_sleep_ns)
                wait_sleep_ns = cutlass.min(wait_sleep_ns * Int32(2), Int32(self.fc2_done_wait_sleep_max_ns))
        # The lanes' acquires are ordered, then the copies written with ordinary stores are fenced for the TMA reads.
        cute.arch.sync_warp()
        cute.arch.fence_proxy("async.global")
        return completed_prefix

    @cute.jit
    def _issue_fill(
        self,
        sequence: Int32,
        fill_idx: Int32,
        fills_per_chunk: Int32,
        copy_count: Int32,
        worker_mbarriers: cute.Pointer,
        stage_base,
        block_address: Int64,
        chunk_bytes: int,
        copies_per_fill: int,
        fill_buffers: int,
        src_rank: Optional[Int32] = None,
        src_token: Optional[Int32] = None,
    ) -> None:
        """Elected lane: one 1-D TMA of fill ``fill_idx`` into buffer ``sequence % fill_buffers``."""
        chunk_idx = fill_idx // fills_per_chunk
        first_copy = (fill_idx - chunk_idx * fills_per_chunk) * Int32(copies_per_fill)
        copies = cutlass.min(Int32(copies_per_fill), copy_count - first_copy)
        buffer_idx = sequence % Int32(fill_buffers)
        mbarrier = worker_mbarriers + buffer_idx
        destination = cute.make_ptr(
            cutlass.Uint8,
            stage_base + buffer_idx * Int32(copies_per_fill * chunk_bytes),
            AddressSpace.smem,
            assumed_align=16,
        )
        if cutlass.const_expr(self.copy_slots < self.topk and self.copy_slots <= copies_per_fill):
            layout = self.copy_layout
            group_idx = Int64(src_token) * Int64(layout.world_size) + Int64(src_rank)
            source = self._device_workspace.byte_address(
                self.fc2_order_output_region,
                group_idx * Int64(layout.order_block_bytes)
                + Int64(chunk_idx) * Int64(layout.copy_slots * chunk_bytes),
            )
        else:
            source = block_address + (Int64(chunk_idx) * Int64(self.copy_slots) + Int64(first_copy)) * Int64(chunk_bytes)
        cute.arch.mbarrier_arrive_and_expect_tx(mbarrier, copies * Int32(chunk_bytes))
        tma_load_1d(destination, source, mbarrier, copies * Int32(chunk_bytes))

    @cute.jit
    def _remote_destination_row(self, src_rank: Int32, src_token: Int32, destination_slot: Int32):
        peer_offset = self._token_comm_args.peer_rank_ptr_mapper.map(Int64(0), src_rank, Int64(0))
        remote_activation = cute.make_tensor(
            cute.make_ptr(
                self._token_comm_args.pre_reduced_activation.dtype,
                self._token_comm_args.pre_reduced_activation.iterator.toint() + peer_offset,
                AddressSpace.gmem,
                assumed_align=(self._token_comm_args.pre_reduced_activation.iterator.max_alignment),
            ),
            self._token_comm_args.pre_reduced_activation.layout,
        )
        return remote_activation[Int64(src_token), destination_slot, None]

    @cute.jit
    def _reduce_and_push(
        self,
        block_address: Int64,
        copy_count: Int32,
        src_rank: Int32,
        src_token: Int32,
        worker_mbarriers: cute.Pointer,
        stage_base,
        fill_sequence: Int32,
        chunk_bytes: int,
        copies_per_fill: int,
        fill_buffers: int,
    ) -> Int32:
        """Reduce the copies of one order block chunk by chunk, push each chunk, return the fill sequence."""
        lane_idx = self._lane_idx
        output_token_bytes = self.output_token_bytes
        chunk_count = ceil_div(output_token_bytes, chunk_bytes)
        round_group = min(self.reduction_round_group, ceil_div(chunk_bytes // 16, 32))
        single_fill = self.copy_slots < self.topk and self.copy_slots <= copies_per_fill
        destination_slot = Int32(self._local_rank)
        if cutlass.const_expr(self.reduce_topk_in_kernel):
            destination_slot = Int32(0)
        if cutlass.const_expr(not single_fill):
            destination_row = self._remote_destination_row(src_rank, src_token, destination_slot)
        word_atom = _copy_atom(cutlass.Int32, 128)
        vector_layout = cute.make_layout((4,))
        one2 = f32x2_pack(cutlass.Float32(1.0), cutlass.Float32(1.0))  # {1.0, 1.0} weight for the FFMA2 adds
        if cutlass.const_expr(single_fill):
            fills_per_chunk = Int32(1)
            fill_count = Int32(chunk_count)
        else:
            fills_per_chunk = (copy_count + Int32(copies_per_fill - 1)) // Int32(copies_per_fill)
            fill_count = fills_per_chunk * Int32(chunk_count)

        prefetch = fill_buffers - 1
        iket.range_push("token_back.push_data")
        for ahead in cutlass.range_constexpr(prefetch):
            if Int32(ahead) < fill_count:
                with cute.arch.elect_one():
                    self._issue_fill(fill_sequence + Int32(ahead), Int32(ahead), fills_per_chunk, copy_count,
                                     worker_mbarriers, stage_base, block_address, chunk_bytes, copies_per_fill,
                                     fill_buffers, src_rank, src_token)
        words = cute.make_rmem_tensor((4,), cutlass.Int32)
        acc = cute.make_rmem_tensor((4, round_group), cutlass.Int64)
        for fill_idx in cutlass.range(fill_count, unroll=1):
            if cutlass.const_expr(single_fill):
                chunk_idx = fill_idx
                fill_in_chunk = Int32(0)
                first_copy = Int32(0)
            else:
                chunk_idx = fill_idx // fills_per_chunk
                fill_in_chunk = fill_idx - chunk_idx * fills_per_chunk
                first_copy = fill_in_chunk * Int32(copies_per_fill)
            sequence = fill_sequence + fill_idx
            buffer_base = stage_base + (sequence % Int32(fill_buffers)) * Int32(copies_per_fill * chunk_bytes)
            current_vectors = cutlass.min(Int32(chunk_bytes), Int32(output_token_bytes) - chunk_idx * Int32(chunk_bytes)) // Int32(16)
            if fill_idx + Int32(prefetch) < fill_count:
                cute.arch.cp_async_bulk_wait_group(0, read=True)
                with cute.arch.elect_one():
                    self._issue_fill(sequence + Int32(prefetch), fill_idx + Int32(prefetch), fills_per_chunk,
                                     copy_count, worker_mbarriers, stage_base, block_address, chunk_bytes,
                                     copies_per_fill, fill_buffers, src_rank, src_token)
            if cutlass.const_expr(single_fill):
                for group in cutlass.range_constexpr(round_group):
                    for word in cutlass.range_constexpr(4):
                        acc[word, group] = Int64(0)
            else:
                if fill_in_chunk == Int32(0):
                    for group in cutlass.range_constexpr(round_group):
                        for word in cutlass.range_constexpr(4):
                            acc[word, group] = Int64(0)
            cute.arch.mbarrier_wait(
                worker_mbarriers + sequence % Int32(fill_buffers),
                (sequence // Int32(fill_buffers)) & Int32(1),
            )
            iket.range_push("token_back.reduce")
            for copy_in_fill in cutlass.range_constexpr(copies_per_fill):
                if first_copy + Int32(copy_in_fill) < copy_count:
                    for group in cutlass.range_constexpr(round_group):
                        vector_idx = Int32(group * 32) + lane_idx
                        if vector_idx < current_vectors:
                            slot_vector = cute.make_tensor(
                                cute.make_ptr(cutlass.Int32, buffer_base + Int32(copy_in_fill * chunk_bytes) + vector_idx * Int32(16),
                                              AddressSpace.smem, assumed_align=16),
                                vector_layout,
                            )
                            cute.copy(word_atom, slot_vector, words)
                            for word in cutlass.range_constexpr(4):
                                if cutlass.const_expr(self.mixed_precision_fma):
                                    acc[word, group] = fma_rn_f32x2_bf16x2(words[word], one2, acc[word, group])
                                else:
                                    acc[word, group] = fma_rn_f32x2_bf16x2_unpacked(
                                        words[word], one2, acc[word, group]
                                    )
            iket.range_pop()
            if cutlass.const_expr(single_fill):
                for group in cutlass.range_constexpr(round_group):
                    vector_idx = Int32(group * 32) + lane_idx
                    if vector_idx < current_vectors:
                        slot0_vector = cute.make_tensor(
                            cute.make_ptr(cutlass.Int32, buffer_base + vector_idx * Int32(16), AddressSpace.smem, assumed_align=16),
                            vector_layout,
                        )
                        for word in cutlass.range_constexpr(4):
                            words[word] = cvt_rn_bf16x2_f32x2(acc[word, group])
                        cute.copy(word_atom, words, slot0_vector)
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.sync_warp()
                chunk_source = cute.make_ptr(cutlass.Uint8, buffer_base, AddressSpace.smem, assumed_align=16)
                with cute.arch.elect_one():
                    dest_row = self._remote_destination_row(src_rank, src_token, destination_slot)
                    destination_chunk = cute.make_ptr(
                        cutlass.Uint8,
                        dest_row.iterator.toint() + Int64(chunk_idx) * Int64(chunk_bytes),
                        AddressSpace.gmem,
                        assumed_align=16,
                    )
                    if cutlass.const_expr(self.reduce_topk_in_kernel):
                        cp_reduce_async_bulk_add_bf16_s2g(destination_chunk, chunk_source, current_vectors * Int32(16))
                    else:
                        cp_async_bulk_s2g(destination_chunk, chunk_source, current_vectors * Int32(16))
                cute.arch.cp_async_bulk_commit_group()
            else:
                if fill_in_chunk == fills_per_chunk - Int32(1):
                    for group in cutlass.range_constexpr(round_group):
                        vector_idx = Int32(group * 32) + lane_idx
                        if vector_idx < current_vectors:
                            slot0_vector = cute.make_tensor(
                                cute.make_ptr(cutlass.Int32, buffer_base + vector_idx * Int32(16), AddressSpace.smem, assumed_align=16),
                                vector_layout,
                            )
                            for word in cutlass.range_constexpr(4):
                                words[word] = cvt_rn_bf16x2_f32x2(acc[word, group])
                            cute.copy(word_atom, words, slot0_vector)
                    cute.arch.fence_proxy("async.shared", space="cta")
                    cute.arch.sync_warp()
                    chunk_source = cute.make_ptr(cutlass.Uint8, buffer_base, AddressSpace.smem, assumed_align=16)
                    destination_chunk = cute.make_ptr(
                        cutlass.Uint8,
                        destination_row.iterator.toint() + Int64(chunk_idx) * Int64(chunk_bytes),
                        AddressSpace.gmem,
                        assumed_align=16,
                    )
                    with cute.arch.elect_one():
                        if cutlass.const_expr(self.reduce_topk_in_kernel):
                            cp_reduce_async_bulk_add_bf16_s2g(destination_chunk, chunk_source, current_vectors * Int32(16))
                        else:
                            cp_async_bulk_s2g(destination_chunk, chunk_source, current_vectors * Int32(16))
                    cute.arch.cp_async_bulk_commit_group()
            cute.arch.sync_warp()
        # The pushes of this token must have landed before the worker moves on (matches the previous per-chunk wait).
        cute.arch.cp_async_bulk_wait_group(0)
        iket.range_pop()
        cute.arch.sync_warp()
        return fill_sequence + fill_count

    @cute.jit
    def _rows_to_retire(self, token_in_expert: Int32, expert_token_count: Int32) -> Int32:
        rows = Int32(1)
        if token_in_expert == expert_token_count - Int32(1):
            rows = rows + (
                Int32(self.tokens_per_fc1_ready_slot) - expert_token_count % Int32(self.tokens_per_fc1_ready_slot)
            ) % Int32(self.tokens_per_fc1_ready_slot)
        return rows

    @cute.jit
    def _wait_fold_order(self, group: Int32, copy_order: Int32) -> None:
        wait_sleep_ns = Int32(self.fc2_done_wait_sleep_ns)
        folded = Int32(0)
        while folded < copy_order:
            if self._lane_idx == Int32(0):
                folded = cute.arch.load(
                    self._device_workspace.element_ptr(self.fold_count_region, group), Int32, sem="acquire", scope="gpu"
                )
            folded = Int32(cute.arch.shuffle_sync(folded, Int32(0)))
            if folded < copy_order:
                nanosleep(wait_sleep_ns)
                wait_sleep_ns = cutlass.min(wait_sleep_ns * Int32(2), Int32(self.fc2_done_wait_sleep_max_ns))
        cute.arch.fence_proxy("async.global")

    @cute.jit
    def _fold_copy(
        self,
        staging_row: Int32,
        group_index: Int32,
        copy_order: Int32,
        copy_count: Int32,
        worker_mbarriers: cute.Pointer,
        stage_base,
        fill_sequence: Int32,
        chunk_bytes: int,
        fill_buffers: int,
    ) -> Int32:
        """Fold one copy from ``fc2_fold_staging`` into the group's fp32 running sum (first two order slots);
        the last copy rounds once to bf16 and pushes to the source rank."""
        lane_idx = self._lane_idx
        layout = self.copy_layout
        output_token_bytes = self.output_token_bytes
        chunk_count = ceil_div(output_token_bytes, chunk_bytes)
        round_group = min(self.reduction_round_group, ceil_div(chunk_bytes // 16, 32))
        sum_slots = layout.fold_sum_slots
        sum_vector_bytes = 16 * sum_slots
        row = Int32(0)
        group = Int32(0)
        if lane_idx == Int32(0):
            row = staging_row
            group = group_index
        if copy_order > Int32(0):
            iket.range_push("token_back.wait_fold_order")
            self._wait_fold_order(group, copy_order)
            iket.range_pop()

        iket.range_push("token_back.fold")
        sum_mask = Int64(0) - Int64(cutlass.min(copy_order, Int32(1)))
        one2 = f32x2_pack(cutlass.Float32(1.0), cutlass.Float32(1.0))
        for chunk_idx in cutlass.range(chunk_count, unroll=1):
            sequence = fill_sequence + chunk_idx
            mbarrier = worker_mbarriers + sequence % Int32(fill_buffers)
            current_vectors = cutlass.min(
                Int32(chunk_bytes), Int32(output_token_bytes) - chunk_idx * Int32(chunk_bytes)
            ) // Int32(16)
            cute.arch.cp_async_bulk_wait_group(0, read=True)
            if lane_idx == Int32(0):
                fill_bytes = Int32(chunk_bytes)
                if copy_order > Int32(0):
                    fill_bytes = Int32((1 + sum_slots) * chunk_bytes)
                cute.arch.mbarrier_arrive_and_expect_tx(mbarrier, fill_bytes)
                tma_load_1d(
                    cute.make_ptr(cutlass.Uint8, stage_base, AddressSpace.smem, assumed_align=16),
                    self._device_workspace.byte_address(
                        layout.fold_staging_region,
                        Int64(row) * Int64(layout.row_bytes) + Int64(chunk_idx) * Int64(chunk_bytes),
                    ),
                    mbarrier,
                    Int32(chunk_bytes),
                )
                if copy_order > Int32(0):
                    tma_load_1d(
                        cute.make_ptr(cutlass.Uint8, stage_base + Int32(chunk_bytes), AddressSpace.smem, assumed_align=16),
                        self._device_workspace.byte_address(
                            self.fc2_order_output_region,
                            layout.order_slot(Int64(group) * Int64(layout.chunks_per_row) + Int64(chunk_idx), 0)
                            * Int64(chunk_bytes),
                        ),
                        mbarrier,
                        Int32(sum_slots * chunk_bytes),
                    )
            cute.arch.mbarrier_wait(mbarrier, (sequence // Int32(fill_buffers)) & Int32(1))
            for vector_round in cutlass.range(round_group, unroll=1):
                vector_idx = vector_round * Int32(32) + lane_idx
                if vector_idx < current_vectors:
                    copy_words = cute.make_tensor(
                        cute.make_ptr(cutlass.Int32, stage_base + vector_idx * Int32(16), AddressSpace.smem, assumed_align=16),
                        cute.make_layout((4,)),
                    )
                    sum_words = cute.make_tensor(
                        cute.make_ptr(
                            cutlass.Int64,
                            stage_base + Int32(chunk_bytes) + vector_idx * Int32(sum_vector_bytes),
                            AddressSpace.smem,
                            assumed_align=16,
                        ),
                        cute.make_layout((4,)),
                    )
                    for word in cutlass.range(4, unroll=1):
                        sum_word = sum_words[word] & sum_mask
                        if cutlass.const_expr(self.mixed_precision_fma):
                            summed = fma_rn_f32x2_bf16x2(copy_words[word], one2, sum_word)
                        else:
                            summed = fma_rn_f32x2_bf16x2_unpacked(copy_words[word], one2, sum_word)
                        if copy_order == copy_count - Int32(1):
                            copy_words[word] = cvt_rn_bf16x2_f32x2(summed)
                        else:
                            sum_words[word] = summed
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.sync_warp()
            if lane_idx == Int32(0):
                store_source = stage_base + Int32(chunk_bytes)
                store_bytes = current_vectors * Int32(sum_vector_bytes)
                store_address = self._device_workspace.byte_address(
                    self.fc2_order_output_region,
                    layout.order_slot(Int64(group) * Int64(layout.chunks_per_row) + Int64(chunk_idx), 0)
                    * Int64(chunk_bytes),
                )
                if copy_order == copy_count - Int32(1):
                    src_token, src_rank = layout.group_source(group)
                    destination_row = self._remote_destination_row(src_rank, src_token, Int32(self._local_rank))
                    store_source = stage_base
                    store_bytes = current_vectors * Int32(16)
                    store_address = destination_row.iterator.toint() + Int64(chunk_idx) * Int64(chunk_bytes)
                cp_async_bulk_s2g(
                    cute.make_ptr(cutlass.Uint8, store_address, AddressSpace.gmem, assumed_align=16),
                    cute.make_ptr(cutlass.Uint8, store_source, AddressSpace.smem, assumed_align=16),
                    store_bytes,
                )
            cute.arch.cp_async_bulk_commit_group()
            cute.arch.sync_warp()
        cute.arch.cp_async_bulk_wait_group(0)
        iket.range_pop()
        cute.arch.sync_warp()
        if copy_order != copy_count - Int32(1):
            if lane_idx == Int32(0):
                red_add_release_gpu_s32(self._device_workspace.element_ptr(self.fold_count_region, group), Int32(1))
        return fill_sequence + Int32(chunk_count)

    @cute.jit
    def next_token(self, current_token: Int32) -> Int32:
        # Static stride over every token_back worker in the grid; must match ``global_worker_count`` in ``token_back``.
        workers_per_cta = self.transfer_warp_count * self.token_back_worker_groups
        global_worker_count = self.promised_launchable_sm_count * workers_per_cta
        schedule_counter = None
        if cutlass.const_expr(self.token_back_schedule_mode == "atomic_counter"):
            schedule_counter = self._device_workspace.ptr(self.token_back_schedule_region)
        if cutlass.const_expr(self.token_back_schedule_mode == "atomic_counter"):
            claimed_token = Int32(0)
            if self._lane_idx == Int32(0):
                claimed_token = cute.arch.atomic_add(schedule_counter, Int32(1), sem="relaxed", scope="gpu")
            return Int32(cute.arch.shuffle_sync(claimed_token, Int32(0)))
        return current_token + global_worker_count


__all__ = ["TokenCommDedup"]
