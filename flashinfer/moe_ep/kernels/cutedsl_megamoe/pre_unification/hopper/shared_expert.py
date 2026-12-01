# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""BF16/FP8 shared MLP plus BF16/FP8 routed MoE in one SM90 kernel.

The original communication warp runs dispatch through combine continuously.
Compute warps reuse the Hopper MLP device bodies. Matrix storage is
overlaid; each stage keeps distinct scheduler and mbarrier storage. The communication buffer has a separate lifetime spanning both MLPs.
"""
import copy
import inspect

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
from cutlass.cutlass_dsl import Int32

from ..moe_hopper_bf16.kernel_bf16_glu_fc12 import Sm90SwigluBf16Fc12Kernel
from ..moe_hopper_bf16.megamoe_kernel_bf16 import Sm90MegaMoEBf16Kernel

# The dgrad (backward) bodies are optional: a forward-only provider snapshot
# omits moe_hopper_{bf16,fp8}_bwd, and the shared-expert backward schedules
# then raise when selected.
try:
    from ..moe_hopper_bf16_bwd.epilogue_bf16_dglu import Bf16DgluEpilogue
    from ..moe_hopper_bf16_bwd.kernel_bf16_dglu_fc12 import Sm90DswigluBf16Dfc21Kernel
    from ..moe_hopper_bf16_bwd.megamoe_kernel_bf16_dglu import Sm90MegaMoEBf16DgluKernel
    from ..moe_hopper_fp8_bwd.epilogue_fp8_dglu import Fp8DgluEpilogue
    from ..moe_hopper_fp8_bwd.kernel_fp8_dglu_fc12 import Sm90DswigluFp8Dfc21Kernel
    from ..moe_hopper_fp8_bwd.megamoe_kernel_fp8_dglu import Sm90MegaMoEFp8DgluKernel
    _HAS_BACKWARD = True
except ImportError:
    _HAS_BACKWARD = False


def _current_shared_gpu_name():
    """Query only when constructing a workload-specific shared policy."""
    from cuda.bindings import driver as cuda
    status, device = cuda.cuCtxGetDevice()
    if int(status) != 0:
        return ""
    status, name = cuda.cuDeviceGetName(128, device)
    if int(status) != 0:
        return ""
    return name.split(b"\0", 1)[0].decode()


class _Capture:
    def __call__(self, *args, **kwargs):
        if kwargs:
            if tuple(kwargs) != ('colquant_args','dy_colquant_args','grad_y1_dequant_scale'):
                raise ValueError('Unexpected prepared device keyword arguments')
            args=args+tuple(kwargs.values())
        self.args = args
        return self

    def launch(self, **kwargs):
        self.config = kwargs


def _prepare(kernel, kwargs):
    capture = _Capture()
    kernel.kernel = capture
    kernel(**kwargs)
    del kernel.kernel
    return capture.args, capture.config


class _ComputeOnly:
    """The outer kernel owns communication storage, work and final cleanup."""

    def _smem_misc_budget_bytes(self):
        reserve=getattr(self,'control_reserve_bytes',0) if getattr(self,'comm_mode','compute')!='none' else 0
        misc=super()._smem_misc_budget_bytes()
        if reserve and getattr(self,'trim_control_misc',False):
            misc-=self._SmemMiscBudget-128
        return misc+reserve

    def token_comm_extra_smem_storage_class(self):
        return None

    @cute.jit
    def token_comm_hook_dispatch_warp_body(
        self, token_comm_args, token_comm_storage, *, warp_idx, lane_idx, tidx
    ):
        pass

    @cute.jit
    def token_comm_hook_kernel_tail(self, token_comm_args, *, warp_idx, lane_idx, tidx):
        pass


class _RoutedFwd(_ComputeOnly, Sm90MegaMoEBf16Kernel):

    defer_reductions = True


if _HAS_BACKWARD:
    class _RoutedBwd(_ComputeOnly, Sm90MegaMoEBf16DgluKernel):

        defer_reductions = True


from ..moe_hopper_fp8.kernel_fp8_glu_fc12 import Sm90SwigluFp8Fc12Kernel
from ..moe_hopper_fp8.megamoe_kernel_fp8 import Sm90MegaMoEFp8Kernel


class _RoutedFp8Fwd(_ComputeOnly,Sm90MegaMoEFp8Kernel):

    defer_reductions=True


if _HAS_BACKWARD:
    class _RoutedFp8Bwd(_ComputeOnly, Sm90MegaMoEFp8DgluKernel):

        defer_reductions = True


from ..moe_hopper_bf16.kernel_bf16_glu_fc12_swapab import Sm90SwapABSwigluBf16Fc12Kernel
from ..moe_hopper_bf16.megamoe_kernel_bf16 import Sm90MegaMoESwapABBf16Kernel
from ..moe_hopper_fp8.kernel_fp8_glu_fc12_swapab import Sm90SwapABSwigluFp8Fc12Kernel
from ..moe_hopper_fp8.megamoe_kernel_fp8 import Sm90MegaMoESwapABFp8Kernel


class _RoutedSwapBf16Fwd(_ComputeOnly,Sm90MegaMoESwapABBf16Kernel):
    defer_reductions=True


class _RoutedSwapFp8Fwd(_ComputeOnly,Sm90MegaMoESwapABFp8Kernel):
    defer_reductions=True


class _SharedRoles(_ComputeOnly):
    local_epilogue = True

    def bind_roles(self, owner, capacity):
        self.token_comm = copy.copy(owner.token_comm)
        self.comm_mode = "compute"
        self.overlay_capacity = capacity
        # These select the same warp layout and local FC2 TMA store as the
        # owner. Shared epilogues receive no routed communication arguments.
        self.enable_token_comm = True
        self.token_back_by_dispatch = True
        self.token_back_standalone = False
        self.fold_producer_warps = owner.fold_producer_warps
        for name in (
            "epi_reg_cnt", "dispatch_reg_cnt", "token_back_reg_cnt",
            "tma_a_reg_cnt", "tma_b_reg_cnt", "sched_reg_cnt", "epi_aux_reg_cnt", "task_reg_cnt",
        ):
            if hasattr(owner, name):
                setattr(self, name, getattr(owner, name))
        self._apply_mega_warp_layout()

    def _smem_misc_budget_bytes(self):
        reserved = self.token_comm.extra_smem_storage_class().__sizeof__() if self.comm_mode != "none" else 0
        return super()._smem_misc_budget_bytes() + reserved + 256

    def _setup_attributes(self):
        # An independently compiled shared MLP uses the normal all-thread
        # pipeline-init barrier. Composition excludes the communication warp.
        self.external_compute = self.comm_mode != "none"
        super()._setup_attributes()
        if getattr(self, "shared_forward", False) and not self.b_layout.is_k_major_b():
            raise ValueError("Shared W1 must be a transpose view of checkpoint [2I,H] storage")
        self.use_fc2_tma_store = True
        self.epilogue._token_back_by_dispatch = False

    def token_comm_hook_fc1_ready_counter_ptr(self, token_comm_args):
        return None

    @cute.jit
    def token_comm_hook_sched_warp_pre_init_wait(self, token_comm_args):
        pass

    @cute.jit
    def token_comm_hook_fc1_tma_b_predispatch_spin(self, token_comm_args, work_tile_info):
        pass


class _SharedFwd(_SharedRoles, Sm90SwigluBf16Fc12Kernel):
    shared_forward = True
    supported_tile_m = (64, 128)


class _SharedFp8Fwd(_SharedRoles, Sm90SwigluFp8Fc12Kernel):
    shared_forward = True


if _HAS_BACKWARD:
    class _NoDprobFp8Epilogue(Fp8DgluEpilogue):
        @cute.jit
        def _dprob_reduce_and_publish(
            self, dprob0, dprob1, g_dprob, c_row_base, channel_base,
            token_row0, token_row1, valid_tokens, tidx, work_tile_info, token_comm_args=None,
        ):
            pass


    class _SharedFp8Bwd(_SharedRoles, Sm90DswigluFp8Dfc21Kernel):
        def _make_epilogue(self, epi_common):
            return _NoDprobFp8Epilogue(
                **epi_common, dfc2_recompute=self.dfc2_recompute,
                deterministic_dprob=False, grad_y1_bf16_out=self.grad_y1_bf16_out,
                m_wg_split=self.m_wg_split, fused_gy1_colquant=self.fused_gy1_colquant,
            )



    class _NoDprobEpilogue(Bf16DgluEpilogue):
        @cute.jit
        def _dprob_reduce_and_publish(
            self, dprob0, dprob1, gmem_dprob, c_row_base, channel_base,
            token_row0, token_row1, valid_tokens, tidx, work_tile_info, token_comm_args=None,
        ):
            pass


    class _SharedBwd(_SharedRoles, Sm90DswigluBf16Dfc21Kernel):


        def _make_epilogue(self, epi_common):
            return _NoDprobEpilogue(
                **epi_common, dfc2_recompute=self.dfc2_recompute, deterministic_dprob=False
            )


class SharedExpertFusion:
    """Compose a BF16 or FP8 blockwise shared MLP with a routed owner.

    ``shared_precision`` defaults to ``bf16``. ``fp8_blockwise`` reuses the
    Hopper E4M3 kernels, FP32 block scales and in-kernel H/GY1 quantization;
    shared runtime arguments then follow the lean FP8 forward/backward ABI.
    Canonical FP8 W1 storage retains the paired gate/up scale blocks from
    hopper_gateup_layout; scales are not canonical contiguous N128 blocks.

    Supports swapAB/non-swapAB forward and non-swapAB backward. Requires
    CGA1, one folded dispatch warp, BF16 combine and no
    rank dedup. The grid must be fully resident, as for the routed owner.
    Shared weights are canonical: forward consumes transpose views of
    checkpoint [2I,H] / [H,I] storage. BF16 backward consumes those checkpoint
    tensors directly; FP8 backward needs the lean kernel's K-major transposed
    weight copies and transposed block-scale views, without requantization.
    Both backward paths write single-copy G64/U64 intermediate gradients.

    ``shared_first`` runs the complete shared MLP before routed compute;
    ``split`` runs shared FC1, routed FC12, then shared FC2. Both keep the
    communication warp running continuously across all compute stages.
    ``auto`` selects the schedule and BF16 shared tile from actual
    ``tokens_per_rank`` and the owner's workload dimensions. A dense shared
    queue can use M128 independently of the routed tile from half a resident
    wave in forward and one full wave in backward. Explicit schedules preserve inherited geometry. Missing
    actual-token metadata retains shared_first and inherited geometry;
    allocation capacity is never substituted for the workload.
    Rebuild the composition when its workload changes to reselect a schedule.
    Runtime argument tuples are created with ``bind_arguments``. The unused
    phase_counter argument is retained from the initial experimental ABI.
    """

    def __init__(
        self, owner, shared_intermediate, max_active_clusters, *,
        backward=False, schedule="auto", debug=False, shared_precision="bf16",
        tokens_per_rank=None,
    ):
        fp8=owner.ab_dtype is cutlass.Float8E4M3FN
        if shared_precision not in ("bf16", "fp8_blockwise"):
            raise ValueError("shared_precision must be bf16 or fp8_blockwise")
        self.shared_fp8 = shared_precision == "fp8_blockwise"
        if self.shared_fp8 and not fp8:
            raise ValueError("FP8 shared fusion requires an FP8 blockwise routed owner")
        self.shared_precision = shared_precision
        self.shared_fp8_backward = backward and self.shared_fp8
        self.fp8_backward=backward and fp8
        if self.fp8_backward and owner.fused_dprob_tail:
            raise ValueError('FP8 backward prototype requires separate dprob tail')
        self.reduction_order='four_chain' if fp8 or not backward else 'sequential'
        if (owner.ab_dtype not in (cutlass.BFloat16,cutlass.Float8E4M3FN) or owner.combine_format.is_quantized):
            raise ValueError('Shared fusion requires BF16/FP8 routed and BF16 combine')
        if fp8 and owner.fp8_scale_mode != 'blockwise':
            raise ValueError('Initial FP8 composition requires blockwise E4M3')
        swapped=getattr(owner,"is_swap_ab",False)
        if (backward and swapped) or owner.dedup_combine or owner.rank_dedup:
            raise ValueError("Shared fusion requires rank_dedup=off and non-swapAB backward")
        if not owner.token_back_by_dispatch or owner.token_back_standalone:
            raise ValueError("Shared fusion requires token_back_mode=reuse_dispatch_warps")
        if tuple(owner.cluster_shape_mn) != (1, 1) or not owner.fold_producer_warps or owner.token_comm.active_dispatch_warps != 1:
            raise ValueError("Shared fusion requires CGA1 and one folded communication warp")
        if schedule not in ("auto", "shared_first", "split"):
            raise ValueError("Shared schedule must be auto, shared_first or split")
        if shared_intermediate <= 0 or max_active_clusters <= 0:
            raise ValueError("Shared intermediate and resident grid size must be positive")
        self.requested_schedule = schedule
        self.tokens_per_rank = tokens_per_rank
        shared_tile = None
        if schedule == "auto":
            from .workload import HopperMoeWorkload
            from .shared_expert_heuristic import (
                select_shared_expert_schedule, select_shared_expert_tile,
            )
            workload = None
            if tokens_per_rank is not None:
                if tokens_per_rank > owner.max_tokens_per_rank:
                    raise ValueError("actual tokens exceed the routed owner's capacity")
                workload = HopperMoeWorkload(
                    tokens_per_rank, owner.num_topk, owner.world_size,
                    owner.num_total_experts, owner.hidden, owner.intermediate_downproj,
                )
            gpu_name = _current_shared_gpu_name() if workload is not None else ""
            shared_tile = select_shared_expert_tile(
                workload, shared_intermediate, shared_precision=shared_precision,
                routed_precision="fp8_blockwise" if fp8 else "bf16",
                backward=backward, resident_ctas=int(max_active_clusters),
                epilogue_warps=len(getattr(owner, "epilogue_warp_id", ())),
                gpu_name=gpu_name, swap_ab=swapped,
                canonical_weights=getattr(owner, "no_weight_interleave", False),
                pingpong=getattr(owner, "pingpong", False),
            )
            schedule = select_shared_expert_schedule(
                workload, shared_intermediate, backward=backward,
                routed_precision="fp8_blockwise" if fp8 else "bf16",
                shared_precision=shared_precision,
                gpu_name=gpu_name,
                swap_ab=swapped,
                canonical_weights=getattr(owner, "no_weight_interleave", False),
                shared_tile=shared_tile,
                resident_ctas=int(max_active_clusters),
            )
        expanded_forward = (not backward and not fp8
                            and shared_precision == "bf16"
                            and shared_tile == (128,256,64)
                            and len(owner.epilogue_warp_id) == 4)
        self.debug = debug
        self.schedule = schedule
        self.backward = backward
        self.owner = copy.copy(owner)
        self.owner.token_comm = copy.copy(owner.token_comm)
        self.routed = copy.copy(owner)
        if backward and not _HAS_BACKWARD:
            raise NotImplementedError("the shared-expert backward needs the moe_hopper_*_bwd kernels")
        self.routed.__class__ = (_RoutedFp8Bwd if backward else _RoutedFp8Fwd) if fp8 else _RoutedBwd if backward else _RoutedFwd
        if swapped:
            self.routed.__class__=_RoutedSwapFp8Fwd if fp8 else _RoutedSwapBf16Fwd
        self.routed.external_compute = True
        self.grid = int(max_active_clusters)
        self.cluster = (1, 1)
        self.ctas = self.grid
        self.threads = owner.threads_per_cta
        self.smem_bytes = 232448
        comm_bytes = owner.token_comm.extra_smem_storage_class().__sizeof__()
        self.control_slot_bytes=1536 if expanded_forward else 2048
        self.compute_stage_barrier=12 if expanded_forward else 13
        self.control_slots=3 if schedule=='split' else 2
        self.control_reserve=self.control_slot_bytes*self.control_slots
        self.compute_bytes = self.smem_bytes - ((comm_bytes + 127) // 128) * 128-self.control_reserve
        self.routed.control_reserve_bytes=self.control_reserve
        self.routed.control_slot_bytes=self.control_slot_bytes
        self.routed.trim_control_misc=expanded_forward
        self.routed._disable_register_hints=expanded_forward
        self.routed.overlay_capacity = self.compute_bytes
        base = Sm90DswigluBf16Dfc21Kernel if backward else Sm90SwigluBf16Fc12Kernel
        cls = _SharedBwd if backward else _SharedFwd
        if self.shared_fp8:
            cls = _SharedFp8Bwd if backward else _SharedFp8Fwd
        common = dict(
            mma_tiler_mnk=tuple(owner.mma_tiler_mnk), cluster_shape_mnk=(1, 1, 1),
            use_2cta_instrs=False, group_hint=1,
            token_padding_block=owner.token_padding_block, sf_padding_block=owner.sf_padding_block,
            load_balance_mode="static", pingpong=owner.pingpong,
            static_expert_shape=(1, shared_intermediate if backward else 2 * shared_intermediate, owner.hidden),
            gate_up_clamp=owner.gate_up_clamp, tail_split_pairs=False,
        )
        if swapped:
            # Shared BF16 uses its own token/channel geometry, retaining the
            # routed warp topology so communication stays independent.
            common.update(mma_tiler_mnk=(64,128,64),pingpong=len(owner.epilogue_warp_id)==8,
                          token_padding_block=64,sf_padding_block=64)
        if self.shared_fp8:
            common.update(fp8_scale_mode="blockwise", ab_dtype=cutlass.Float8E4M3FN)
            if not backward:
                # FC1 produces 128 H channels per scale block, requiring
                # 256 gate/up channels even if the routed tile is narrower.
                common.update(mma_tiler_mnk=(64, 256, 128), pingpong=False)
        if backward:
            common.update(dfc2_recompute=True, deterministic_dprob=False)
        else:
            common.update(generate_c=True, fc1_store_offload=False)
        if shared_tile is not None:
            common.update(mma_tiler_mnk=shared_tile, pingpong=False)
        self.first = cls(**common)
        self.last = cls(**common) if schedule == "split" else None
        self.first.phase_mode = "fc1" if self.last is not None else "both"
        if self.last is not None:
            self.last.phase_mode = "fc2"
        for obj in (self.first,) if self.last is None else (self.first, self.last):
            obj.bind_roles(self.owner, self.compute_bytes)
            obj.control_slot_bytes=self.control_slot_bytes
            obj.trim_control_misc=expanded_forward
            if expanded_forward:
                obj._disable_register_hints=True
                obj.epi_reg_cnt=232
                obj.fc2_store_pipeline_stages=1
            if self.shared_fp8 and backward:
                # Complete every lane's scale loads before the signalling
                # lane releases a stage to the concurrent scale producer.
                obj.guard_blockwise_scale_reads = True
            obj.control_reserve_bytes=self.control_reserve
            if backward:
                obj.no_weight_interleave = True
            else:
                obj.set_no_weight_interleave(True)
        routed_base=((Sm90DswigluFp8Dfc21Kernel if backward else Sm90SwigluFp8Fc12Kernel) if fp8 else base)
        if swapped:routed_base=Sm90SwapABSwigluFp8Fc12Kernel if fp8 else Sm90SwapABSwigluBf16Fc12Kernel
        self.comm_arg_index=list(inspect.signature(routed_base.kernel.__wrapped__).parameters).index('token_comm_args')-1
        self.expanded_roles=expanded_forward
        if expanded_forward:
            self.routed._expanded_fusion_producers=True
            self.threads=384
            self.owner.threads_per_cta=384
            self.owner.dispatch_warp_id=self.first.dispatch_warp_id
            self.owner.token_comm.dispatch_warp_start=self.first.dispatch_warp_id[0]
            self.owner.token_comm.token_back_warp_start=self.first.dispatch_warp_id[0]+self.owner.token_comm.num_dispatch_warps
            self.owner.token_comm.num_other_warps=8
            self.owner.token_comm.num_other_threads=256
            self.owner.token_comm.num_total_threads=384
            self.owner.token_comm.kernel_tail_threads=384
            assert self.owner.token_comm.extra_smem_storage_class().__sizeof__()==comm_bytes
        if self.first.threads_per_cta!=self.threads or self.first.dispatch_warp_id!=self.owner.dispatch_warp_id:
            raise ValueError('Shared and routed warp roles must match')

    def bind_arguments(self, routed_kwargs, shared_kwargs):
        self.routed_keys = tuple(routed_kwargs)
        self.shared_keys = tuple(k for k in shared_kwargs if k != "max_active_clusters")
        return tuple(routed_kwargs[k] for k in self.routed_keys), tuple(shared_kwargs[k] for k in self.shared_keys)

    @cute.jit
    def __call__(self, routed_values, shared_values, phase_counter, stream, shared_gate=None, shared_extra=None):
        routed_kwargs = dict(zip(self.routed_keys, routed_values))
        shared_kwargs = dict(zip(self.shared_keys, shared_values))
        shared_kwargs["max_active_clusters"] = self.grid
        routed_args, routed_launch = _prepare(self.routed, dict(routed_kwargs, max_active_clusters=self.grid))
        token_args = routed_args[self.comm_arg_index]
        first_kwargs = dict(shared_kwargs, token_comm_args=token_args)
        a1, _ = _prepare(self.first, first_kwargs)
        if cutlass.const_expr(self.last is not None):
            a3, _ = _prepare(self.last, first_kwargs)
        else:
            a3 = None
        self.kernel(a1, routed_args, a3, token_args, shared_kwargs["fc1_done_counter"]).launch(
            grid=(1, 1, self.grid), block=(self.threads, 1, 1), cluster=(1, 1, 1), min_blocks_per_mp=routed_launch.get("min_blocks_per_mp",0), stream=stream
        )
        from ..moe_nvfp4_swapab.topk_reduce import TopkReduce
        from ..common.host_utils import get_cutedsl_target_arch
        score = None if self.backward or self.owner.apply_topk_in_fc1 else routed_kwargs["topk_weights"]
        TopkReduce(
            self.owner.hidden, self.owner.num_topk, self.owner.combine_format,
            sm_arch=get_cutedsl_target_arch(),
            sum_order=(
                self.reduction_order
                if score is None and self.owner.num_topk <= 32 else "sequential"
            ),
        )(
            cute.recast_tensor(token_args.combine_output, cutlass.BFloat16), None,
            routed_kwargs["output_activation"], score, stream,
            shared_term=shared_kwargs["fc2_output"], shared_gate=shared_gate, shared_extra=shared_extra,
        )
        if cutlass.const_expr(self.backward):
            from ..moe_hopper_bf16_bwd.dprob_reduce import DprobPartialReduce
            partial = routed_kwargs["dprob_partial"]
            out = routed_kwargs["dprob"]
            cols = self.owner.dprob_partial_cols
            DprobPartialReduce()(
                cute.make_tensor(partial.iterator, cute.make_layout((out.shape[0] * out.shape[1], cols), stride=(cols, 1))),
                cute.make_tensor(out.iterator, cute.make_layout((out.shape[0] * out.shape[1],), stride=(1,))), stream,
            )

    @cute.kernel
    def kernel(self, a1, a2, a3, token_args, shared_done: cute.Tensor):
        tid, _, _ = cute.arch.thread_idx()
        _, _, cta = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        allocator = utils.SmemAllocator()
        comm_storage = allocator.allocate(self.owner.token_comm.extra_smem_storage_class(), byte_alignment=128)
        control1=allocator.allocate(self.control_slot_bytes,byte_alignment=128)
        control2=allocator.allocate(self.control_slot_bytes,byte_alignment=128)
        if cutlass.const_expr(a3 is not None):
            control3=allocator.allocate(self.control_slot_bytes,byte_alignment=128)
        else:
            control3=control1
        span = allocator.allocate(self.compute_bytes, byte_alignment=128)
        if warp == self.owner.token_comm.dispatch_warp_start:
            if cutlass.const_expr(not self.expanded_roles):
                cute.arch.setmaxregister_decrease(self.owner.dispatch_reg_cnt)
            self.owner.token_comm.dispatch_warp_body(
                token_args, comm_storage, warp_idx=warp, lane_idx=lane, tidx=tid
            )
        else:
            if cutlass.const_expr(self.shared_fp8_backward):
                self.first.device_main(*a1[:-2], dy_colquant_args=a1[-2], grad_y1_dequant_scale=a1[-1], shared_smem_base=span, control_smem_base=control1)
            else:
                self.first.device_main(*a1, shared_smem_base=span,control_smem_base=control1)
            pipeline.NamedBarrier(barrier_id=self.compute_stage_barrier, num_threads=self.threads - 32).arrive_and_wait()
            if cutlass.const_expr(self.expanded_roles):
                if warp < 4 or warp >= 8:
                    self.routed.device_main(*a2, shared_smem_base=span,control_smem_base=control2)
            else:
                if cutlass.const_expr(self.fp8_backward):
                    self.routed.device_main(*a2[:-2],dy_colquant_args=a2[-2],grad_y1_dequant_scale=a2[-1],shared_smem_base=span,control_smem_base=control2)
                else:
                    self.routed.device_main(*a2, shared_smem_base=span,control_smem_base=control2)
            if cutlass.const_expr(a3 is not None):
                pipeline.NamedBarrier(barrier_id=self.compute_stage_barrier, num_threads=self.threads - 32).arrive_and_wait()
                if cutlass.const_expr(self.shared_fp8_backward):
                    self.last.device_main(*a3[:-2], dy_colquant_args=a3[-2], grad_y1_dequant_scale=a3[-1], shared_smem_base=span, control_smem_base=control3)
                else:
                    self.last.device_main(*a3, shared_smem_base=span,control_smem_base=control3)
        # The original all-thread/NVLink tail drains both roles and all ranks
        # before counters or communication storage can be reused.
        self.owner.token_comm_hook_kernel_tail(token_args, warp_idx=warp, lane_idx=lane, tidx=tid)
        cute.arch.sync_threads()
        for i in cutlass.range(cta * Int32(self.threads) + tid, cute.size(shared_done), self.ctas * self.threads):
            shared_done[i] = Int32(0)
