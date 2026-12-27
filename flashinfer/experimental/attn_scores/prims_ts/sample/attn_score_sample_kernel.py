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

"""Pipeline sample kernels and their launch arguments."""

from __future__ import annotations

import dataclasses
import functools
from dataclasses import dataclass
from typing import Callable

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import torch
from cuda.bindings import driver as cuda_driver
from cutlass.cute.arch import WARP_SIZE, WARPS_PER_WARPGROUP
from cutlass.experimental.task_scheduling.resources import PipelineConfig

from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.upper_compile import (
    _sampler_options as sampler_kernel,
    compile_sampler,
    sampler_config,
)
from flashinfer.experimental.attn_scores.prims_ts import attn_score_prefill as prefill
from flashinfer.experimental.attn_scores.prims_ts.attn_score_config import (
    AttnScoreBindingEnvelope,
    TacticRejected,
    attn_score_arch,
    score_config_dict,
)
from flashinfer.experimental.attn_scores.prims_ts.attn_score_kernel import (
    PrimsTSFP8MQASelectiveLogitsKernel,
)
from flashinfer.experimental.attn_scores.prims_ts.attn_score_math import (
    ATTN_SCORE_TILING,
)
from flashinfer.experimental.attn_scores.prims_ts.attn_score_tactics import (
    AttnScoreTactic,
)
from flashinfer.experimental.attn_scores.prims_ts.sample import smem_misc_resources
from flashinfer.experimental.attn_scores.prims_ts.sample.attn_score_tasks import (
    create_prefill_sample_tasks,
    create_sample_tasks,
)
from flashinfer.experimental.attn_scores.prims_ts.sample.gmem_meta_resources import (
    GmemGatheredMetaResource,
)
from flashinfer.experimental.attn_scores.prims_ts.sample.gmem_out_resources import (
    _SAMPLE_HISTOGRAM_WORDS,
    GmemSampleOutResource,
    ThresholdOutLayout,
)
from flashinfer.experimental.attn_scores.prims_ts.sample.smem_k_resources import (
    SmemGatheredKResource,
    SmemPagedGatheredKResource,
    make_sample_gather4,
    sample_key_pipeline,
)
from flashinfer.experimental.attn_scores.prims_ts.sample.smem_proposal_resources import (
    SmemProposalResource,
)
from flashinfer.experimental.attn_scores.prims_ts.sample.smem_sf_k_resources import (
    SmemGatheredSfKResource,
    SmemPagedGatheredSfKResource,
    sample_scale_pipeline,
)

from .. import (
    attn_score_decode_binding as decode_binding,
    attn_score_prefill_binding as prefill_binding,
)
from .attn_score_sample_max_ctas_kernel import (
    _REFERENCE_PROPOSAL_SCORE_VECTOR,
    DEFAULT_PROPOSAL_CTAS,
    StandaloneSampleProposal,
    WideReferenceProposal,
    _compile_decode_proposal,
    _decode_proposal_arguments,
    _sample_extrema,
    _publish_inline_sample_bounds,
    _sample_rows_signature,
    _sample_stage_width,
    build_histogram_proposal,
    compile_max_ctas_sampler,
    resolve_max_ctas_sample_scorer,
    sample_stage_unroll,
    sample_work_item_length,
    validate_prims_decode_tactic,
)
from .attn_score_config import (
    _PROPOSAL_CACHED_SCORES_PER_THREAD,
    _sample_fields,
    DecodeSampleConfig,
    PrefillSampleConfig,
    sample_proposal_token,
)
from .attn_score_tactics import SamplerTactic


class PrefillSampleKernel(PrimsTSFP8MQASelectiveLogitsKernel):
    """Use sampled ingress and proposal resources with the scorer task schedule."""

    task_factory = staticmethod(create_prefill_sample_tasks)
    # The sampled math warps read one common shared-memory index per weight.
    # With symbolic extents, the uniformity marker emits a SHFL.IDX for each
    # weight in SASS, whereas the static sampler eliminates these shuffles.
    prove_weight_uniform = False

    def _assign_tasks(self):
        super()._assign_tasks()
        self.threads += self.cfg.sample_copy_warps * WARP_SIZE

    @property
    def ptxas_max_registers(self):
        return self.cfg.sample_register_cap

    def _init_resource_barriers(self, pool):
        self.sample_join_barrier = pool.reserve(self.cfg.num_epi_wg)
        self.sample_proposal_barriers = (
            pool.reserve(self.cfg.tile_q) if self.cfg.sample_parallel_proposal else 0
        )

    @property
    def wait_before_trigger(self):
        return True

    def _key_scales(self, auxiliary):
        return auxiliary[0]

    def _launch_policy(self, policy_values, auxiliary):
        atom, tensor = make_sample_gather4(
            auxiliary[-1], auxiliary[1], self.cfg.head_dim
        )
        return (policy_values, *auxiliary[:-1], (atom, tensor))

    def _thresholds(self, policy_values):
        return policy_values[0]

    def _kv_pipeline_config(self, producer, layout):
        return PipelineConfig.create_async_umma_pipeline_cfg(
            num_stages=self.cfg.num_kv_ring_stages // self.cfg.kv_banks,
            producer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, self.cfg.sample_copy_warps * WARP_SIZE
            ),
            consumer_group=producer,
            cta_layout_vmnk=layout,
            producer_op=pipeline.PipelineOp.AsyncThread,
        )

    def _acc_pipeline_config(self, producer, stream_threads, layout):
        # K2's unit-scale drain skips the scale copies and their arrivals.
        if not self.cfg.uses_separate_scale_pipeline and not self.cfg.unit_scale:
            # One scale load per stage (mma_m == tile_kv): each MMA-warp lane
            # adds one arrival once its copies land.
            producer = pipeline.CooperativeGroup(pipeline.Agent.Thread, 1 + WARP_SIZE)
        return super()._acc_pipeline_config(producer, stream_threads, layout)

    def _scale_pipeline_config(self, stream_threads, layout):
        return PipelineConfig.create_async_async_pipeline_cfg(
            num_stages=self.cfg.scale_stages_per_bank,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, WARP_SIZE),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, stream_threads
            ),
            cta_layout_vmnk=layout,
        )

    def _make_work_queue(self, policy_values, *args, **kwargs):
        return smem_misc_resources.WorkQueue(
            *args, sample_parameters=policy_values[3], **kwargs
        )

    def _make_kv_resource(self, policy_values, kv_pool, **kwargs):
        return SmemGatheredKResource(
            kv_pool=kv_pool,
            positions=policy_values[2],
            sample_parameters=policy_values[3],
            gather_atom=policy_values[4][0],
            gather_tensor=policy_values[4][1],
            **kwargs,
        )

    def _make_scale_resource(self, policy_values, **kwargs):
        return SmemGatheredSfKResource(
            scales=policy_values[1],
            positions=policy_values[2],
            sample_parameters=policy_values[3],
            **kwargs,
        )

    def _make_output_resource(self, auxiliary, **kwargs):
        parallel = self.cfg.sample_parallel_proposal
        proposal = SmemProposalResource(
            name="proposal",
            histogram_words=ThresholdOutLayout.histogram_words,
            scalar_words=ThresholdOutLayout.scalar_words if parallel else 0,
            score_cols=self.cfg.shared_sample_cols,
            slots=self.cfg.tile_q,
            join_barrier=self.sample_join_barrier,
            proposal_barrier=self.sample_proposal_barriers,
        )
        return GmemSampleOutResource(
            sample_parameters=auxiliary[3], proposal=proposal, **kwargs
        )

    def _register_output_smem(self, allocator, output):
        output.proposal.bind(allocator)


class PrimsTSPrefillSampler:
    """Gather exact sampled rows inside PrimsTS, then propose a threshold."""

    def __init__(self, cfg, num_sms):
        self.cfg, self.num_sms = cfg, num_sms
        # Persistent work slots are distinct from the physical SM resource bound.
        self.scorer = PrefillSampleKernel.from_config(
            cfg, num_sms * cfg.sample_occupancy_multiplier
        )

    def __repr__(self):
        return self.cfg.variant_name

    @staticmethod
    def tensor_signature(arguments):
        return tuple(_sample_rows_signature(operand) for operand in arguments)

    @property
    def ptxas_max_registers(self):
        return self.scorer.ptxas_max_registers

    @cute.jit
    def __call__(
        self,
        keys: cute.Tensor,
        scales: cute.Tensor,
        q: cute.Tensor,
        weights,
        scores: cute.Tensor,
        starts: cute.Tensor,
        ends: cute.Tensor,
        thresholds: cute.Tensor,
        counts: cute.Tensor,
        upper: cute.Tensor,
        output: cute.Tensor,
        queue: cute.Tensor,
        rows: cutlass.Int32,
        key_count: cutlass.Int32,
        positions: cute.Tensor,
        block_table: cute.Tensor,
        schedule: cute.Tensor,
        stream: cuda_driver.CUstream,
    ):
        cfg = self.cfg
        if cutlass.const_expr(scores.element_type != cutlass.Float32):
            raise TacticRejected("sample scoring requires FP32 sample outputs")
        groups = (rows + cfg.tile_q - 1) // cfg.tile_q
        w = weights
        if cutlass.const_expr(not cfg.uniform_query_weight):
            w = cute.make_tensor(
                weights.iterator,
                cute.make_layout((rows, cfg.num_heads), stride=(cfg.num_heads, 1)),
            )
        threshold_bits = cute.recast_tensor(thresholds, cutlass.Int32)
        parameters = (
            starts,
            ends,
            thresholds,
            upper,
            queue,
            positions,
            None if cutlass.const_expr(cfg.uniform_query_weight) else weights,
            rows,
            key_count,
        )
        self.scorer(
            keys,
            q,
            w,
            scores,
            block_table,
            counts,
            ends,
            schedule,
            starts,
            threshold_bits,
            (scales, positions, parameters, keys),
            key_count,
            groups,
            cfg.sample_capacity,
            cfg.sample_capacity,
            None,
            stream,
        )


def _prefill_sample_config(arguments, attrs, *, uniform_query_weight=False):
    """Resolve the sample plane independently of launch scheduling tactics."""
    heads = attrs["num_heads"]
    tile_q = attrs["umma_n"] // heads
    capacity = arguments[4].shape[1] - 32
    return PrefillSampleConfig(
        uniform_query_weight=uniform_query_weight,
        num_heads=heads,
        head_dim=128,
        tile_q=tile_q,
        page_size=0,
        split_kv=1,
        causal_bounds=False,
        count_segment_span=32,
        math_mode="relu_fast" if attrs["use_relu_trick"] else "relu_strict",
        pdl=attrs["pdl"],
        sample_capacity=capacity,
        sample_output_dtype=(
            "float32"
            if attrs["output_dtype"] == cutlass.Float32
            else str(attrs["output_dtype"])
        ),
        sample_top_k=attrs["top_k"],
        sample_sigma=attrs["sample_sigma"],
        sample_rank_sigma=attrs.get("sample_rank_sigma", 0.0),
        sample_fixed=attrs["fixed_samples"],
        sample_count_override=attrs.get("sample_count_override", 0),
        sample_dsv4=attrs.get("dsv4", False),
        sample_common_domain=attrs.get("pro_common_domain", False),
        **prefill_binding.sampler_config_options(attrs),
    )


@dataclass(frozen=True)
class PreparedPrefillSampler:
    """One resolved provider and its persistent arguments, config and compiler."""

    # NOTE: must sort field names alphabetically; each must write comment under 2 lines x 100 chars.

    # Persistent launch arguments shared by every compiled provider.
    arguments: tuple
    # Compiles and returns the sampler launch for these arguments.
    build: Callable
    # Resolved sampler config fields, recorded in receipts.
    config: dict
    # PrimsTS SamplerTactic, or None for the CuTe DSL provider.
    tactic: SamplerTactic | None
    # Kernel variant name of the PrimsTS sampler; None for the CuTe DSL provider.
    variant_name: str | None = None
    # Rebuilds the prepared sampler for another tactic on the same arguments.
    with_tactic: Callable | None = None


def prepare_prefill_sampler(
    arguments,
    *args,
    sampler_backend="auto",
    sample_limit=None,
    uniform_query_weight=False,
    uniform_weight=None,
    fp16_rescale=None,
    **kwargs,
):
    """Select a provider through the shared tactic interface and prepare its ABI.

    An explicit tactic can override the default. Joint offers reuse these buffers.
    The rebuild callable shares launch storage and accepts a PDL-only override
    for isolated sampler measurements.
    """
    if sampler_backend not in ("auto", "cutedsl", "primsts"):
        raise TacticRejected("sampler_backend must be auto, cutedsl or primsts")
    if fp16_rescale is not None:
        if sampler_backend == "cutedsl":
            raise TacticRejected("FP16 accumulation requires the PrimsTS sampler")
        sampler_backend = "primsts"
    requested = kwargs.pop("sampler_tactic", ())
    exhaustive = kwargs.get("exhaustive", False)
    tactic = prefill_binding.bind_prefill_sampler_tactic(
        sampler_backend, requested, has_sample_config=not exhaustive
    )
    if tactic is None:
        if sample_limit is not None:
            raise TacticRejected("max_samples requires the PrimsTS sampler")
        if uniform_query_weight:
            raise TacticRejected("uniform_query_weight requires the PrimsTS sampler")
        config = sampler_config(*args, **kwargs)
        return PreparedPrefillSampler(
            tactic=tactic,
            arguments=arguments,
            config=config,
            build=functools.partial(compile_sampler, *args, **kwargs),
        )
    if exhaustive:
        raise TacticRejected(
            "PrimsTS sample scoring requires non-exhaustive FP8 prefill"
        )
    _, attrs, _ = sampler_kernel(*args, **kwargs)
    cfg = _prefill_sample_config(
        arguments, attrs, uniform_query_weight=uniform_query_weight
    )
    if sample_limit is not None:
        cfg = dataclasses.replace(
            cfg, sample_limit=min(sample_limit, cfg.sample_capacity)
        )
    device = arguments[0].device
    arch = attn_score_arch(torch.cuda.get_device_capability(device))
    num_sms = torch.cuda.get_device_properties(device).multi_processor_count
    groups = (arguments[-2] + cfg.tile_q - 1) // cfg.tile_q

    def resolve(choice):
        options = prefill_binding.sampler_launch_options(
            cfg, arch, num_sms, groups, choice.prefill_options(num_sms)
        )
        resolved = dataclasses.replace(cfg, **options)
        if fp16_rescale is not None:
            # Match K2's drain before proposing thresholds.
            resolved = resolved.fp16_twin(unit_scale=not fp16_rescale)
        return resolved

    default = resolve(tactic)
    if uniform_query_weight:
        arguments = (*arguments[:3], uniform_weight, *arguments[4:])
    # Launch tactics share the same score plane, rollout bounds and sample positions.
    arguments = (
        *arguments,
        torch.empty((groups, cfg.sample_capacity), dtype=torch.int32, device=device),
        torch.empty((1, 1), dtype=torch.int32, device=device),
        torch.empty((1, 2), dtype=torch.int32, device=device),
    )

    def bind(choice, config=None):
        config = resolve(choice) if config is None else config

        def build(*, pdl=None):
            resolved = config if pdl is None else dataclasses.replace(config, pdl=pdl)
            kernel = PrimsTSPrefillSampler(resolved, num_sms)
            return prefill._compile_prefill_candidate(kernel, arguments, arch)

        return PreparedPrefillSampler(
            tactic=choice,
            arguments=arguments,
            config=score_config_dict(config),
            build=build,
            variant_name=config.variant_name,
            with_tactic=bind,
        )

    return bind(tactic, default)


class PrimsTSSampleScorer(PrimsTSFP8MQASelectiveLogitsKernel):
    """The paged K2 scorer with dense sample-plane publication."""

    wait_before_trigger = True
    setup_before_dependency_wait = True
    metadata_resource_type = GmemGatheredMetaResource
    task_factory = staticmethod(create_sample_tasks)
    single_row_schedule = False
    sample_rows_capacity = None
    # A one-tile sampled work item has no next MMA to overlap its drain.
    # Multi-tile serialization requires an explicit sampler tactic.
    single_tile_accumulator = True

    @property
    def compile_spec(self):
        fields = _sample_fields(self.cfg)
        fields["sample_rows_capacity"] = self.sample_rows_capacity
        if self.single_row_schedule:
            fields["single_row_grid"] = self.num_sms
        if self.launch_smem_bytes is not None:
            fields["launch_smem_bytes"] = self.launch_smem_bytes
        return tuple(sorted(fields.items()))

    def _launch_ctas(self, auxiliary):
        return self.num_sms if self.single_row_schedule else auxiliary[6][0]

    def _schedule_ctas(self, schedule_meta):
        return self.num_sms if self.single_row_schedule else cute.arch.grid_dim()[0]

    @property
    def ptxas_max_registers(self):
        cap = super().ptxas_max_registers
        if cap is not None:
            # The initial CTA pool must fit before roles redistribute registers.
            return min(cap, (65536 // self.threads) // 8 * 8)
        return None

    def __init__(
        self,
        *,
        sample_top_k=512,
        sample_limit=None,
        sample_rank_sigma=None,
        sample_next_n=1,
        sample_copy_warps=WARPS_PER_WARPGROUP,
        sample_gather_completion="wait_group",
        sample_proposal="reference",
        sample_proposal_ctas=DEFAULT_PROPOSAL_CTAS,
        sample_proposal_cluster_size=None,
        sample_extrema=False,
        sample_unit_tokens=None,
        allow_serial_accumulator=False,
        **kwargs,
    ):
        self.allow_serial_accumulator = allow_serial_accumulator
        self.sample_policy = dict(
            sample_copy_warps=sample_copy_warps,
            sample_top_k=sample_top_k,
            sample_limit=sample_limit,
            sample_rank_sigma=sample_rank_sigma,
            sample_next_n=sample_next_n,
            sample_capacity=kwargs["capacity"],
            sample_gather_completion=sample_gather_completion,
            sample_separate_proposal=sample_proposal != "reference",
            sample_unit_tokens=sample_unit_tokens,
            sample_proposal_name=sample_proposal_token(
                "serial" if sample_proposal == "reference" else sample_proposal,
                sample_proposal_ctas,
                sample_proposal_cluster_size,
            ),
            sample_metadata="inline",
            sample_extrema=sample_extrema,
        )
        super().__init__(**kwargs)

    @cute.jit
    def prepare_dependents(self, parameters):
        _, ends, _, _, cursors, _ = parameters[1][:6]
        if cutlass.const_expr(cursors is not None):
            if cute.arch.thread_idx()[0] == 0:
                for row in cutlass.range(
                    cute.arch.block_idx()[0], ends.shape[0], cute.arch.grid_dim()[0]
                ):
                    cursors[row, 1] = cutlass.Int32(0)

    @cute.jit
    def prepare_inline_sample_inputs(self, policy_values):
        starts, ends = policy_values[1][:2]
        _publish_inline_sample_bounds(starts, ends, self.cfg.sample_next_n)

    def _key_scales(self, auxiliary):
        return None

    def _launch_policy(self, values, auxiliary):
        sample_policy = auxiliary[6]
        # The base's constant grid avoided division on the device. Build
        # the divisor once at launch to keep that SASS with a runtime grid.
        divisor = (
            None
            if self.single_row_schedule
            else cute.fast_divmod_create_divisor_v2(sample_policy[0])
        )
        auxiliary = (*auxiliary[:6], (*sample_policy, divisor), *auxiliary[7:])
        if self.cfg.sample_gather_completion == "tma":
            starts = auxiliary[0]
            if isinstance(starts, tuple):
                starts = starts[0]
            return (
                values,
                auxiliary[:-1],
                make_sample_gather4(auxiliary[-1], starts, self.cfg.head_dim),
            )
        return values, auxiliary

    def _thresholds(self, values):
        return values[0]

    def _make_work_queue(self, parameters, *args, **kwargs):
        return smem_misc_resources.RuntimeWorkQueue(
            *args,
            sample_parameters=parameters[1],
            single_row_schedule=self.single_row_schedule,
            sample_rows_capacity=self.sample_rows_capacity,
            **kwargs,
        )

    def _make_output_resource(self, parameters, **kwargs):
        sample_parameters = parameters[1]
        if self.cfg.sample_separate_proposal:
            # A separate proposal kernel reads the plane after this scorer.
            extrema = sample_parameters[7] if len(sample_parameters) > 7 else None
            return GmemSampleOutResource(
                sample_parameters=sample_parameters[:6], extrema=extrema, **kwargs
            )
        # Each live row completes once. Size the pending list for the instance's
        # row capacity so the sampled CTAs keep the prepared SMEM footprint.
        pending_rows = self.sample_rows_capacity or (
            AttnScoreBindingEnvelope.decode_batch * self.cfg.sample_next_n
        )
        proposal = SmemProposalResource(
            name="proposal",
            histogram_words=_SAMPLE_HISTOGRAM_WORDS,
            scalar_words=3,
            pending_rows=pending_rows,
            join_barrier=self.sample_join_barrier,
            proposal_barrier=self.sample_proposal_barrier,
        )
        return GmemSampleOutResource(
            sample_parameters=sample_parameters[:6], proposal=proposal, **kwargs
        )

    def _register_output_smem(self, allocator, output):
        if output.proposal is not None:
            allocator.add_resource(output.proposal)

    def _init_resource_barriers(self, pool):
        self.sample_join_barrier = pool.reserve(1)
        self.sample_proposal_barrier = pool.reserve(1)

    def _kv_pipeline_config(self, consumer, layout):
        return sample_key_pipeline(self.cfg, layout, None, consumer)

    def _scale_pipeline_config(self, stream_threads, layout):
        return sample_scale_pipeline(
            self.cfg,
            layout,
            None,
            pipeline.CooperativeGroup(
                pipeline.Agent.Thread, stream_threads // WARP_SIZE
            ),
        )

    def _make_kv_resource(self, parameters, kv_pool, **kwargs):
        gather = parameters[2] if self.cfg.sample_gather_completion == "tma" else None
        return SmemPagedGatheredKResource(
            kv_pool=kv_pool,
            tile_meta=parameters[1][:2],
            gather=gather,
            **kwargs,
        )

    def _make_scale_resource(self, parameters, **kwargs):
        return SmemPagedGatheredSfKResource(tile_meta=parameters[1][:2], **kwargs)

    @cute.jit
    def finalize_output(self, output, allocator):
        if cutlass.const_expr(output.proposal is not None):
            # The allocator returns the SMEM base it already emitted. Read it
            # outside the runtime branch, which cannot carry the allocator.
            smem_base = allocator.allocate()
            if cute.arch.thread_idx()[0] < WARPS_PER_WARPGROUP * WARP_SIZE:
                output.proposal.propose_pending(smem_base, output)

    def _assign_tasks(self):
        if not isinstance(self.cfg, DecodeSampleConfig):
            self.cfg = DecodeSampleConfig(
                **dataclasses.asdict(self.cfg), **self.sample_policy
            )
        super()._assign_tasks()
        self.threads += self.cfg.sample_copy_warps * WARP_SIZE

    def _input_resource_kwargs(self, metadata, capacity):
        return dict(block_table=metadata.block_table)


@dataclass
class DecodeSampleLaunch:
    """Keep the paged sampler's buffer contract while owning score scratch."""

    function: object
    cfg: DecodeSampleConfig
    counts: torch.Tensor
    schedule: torch.Tensor | None
    metadata: torch.Tensor
    completed: torch.Tensor
    extrema: torch.Tensor | None = None
    inline_ctas: int | None = None
    local_metadata: tuple[torch.Tensor, ...] | None = None
    kv_per_work_item: int | None = None

    @property
    def work_item(self):
        return self.kv_per_work_item or self.cfg.samples_per_work_item

    @property
    def variant_name(self):
        return self.cfg.variant_name

    @property
    def grid_ctas(self):
        return self.inline_ctas if self.schedule is None else self.schedule.shape[0] - 1

    def score_arguments(self, arguments):
        (
            pages,
            query,
            weights,
            table,
            starts,
            ends,
            values,
            upper,
            thresholds,
            cursors,
        ) = arguments
        sample_starts = (
            starts if self.local_metadata is None else (starts, *self.local_metadata)
        )
        auxiliary = (
            sample_starts,
            ends,
            thresholds,
            upper,
            cursors,
            self.completed,
            (self.grid_ctas,),
        )
        if self.extrema is not None:
            auxiliary = (*auxiliary, self.extrema)
        if getattr(self.cfg, "sample_gather_completion", None) == "tma":
            auxiliary = (*auxiliary, pages)
        return (
            pages,
            query,
            weights,
            values,
            table,
            self.counts,
            ends,
            self.schedule,
            self.metadata,
            upper.view(torch.int32),
            auxiliary,
            pages.shape[0],
            starts.shape[0],
            values.shape[1],
            values.shape[1] // 4,
            self.work_item,
        )

    def __call__(self, *arguments):
        return self.function(*self.score_arguments(arguments))


@dataclass
class DecodeSamplePipeline:
    """Own both sampler-local launches and their graph-captured scratch."""

    score: DecodeSampleLaunch
    proposal: object = None
    partials: torch.Tensor | None = None
    cluster_proposal: bool = False

    def proposal_arguments(self, arguments):
        return _decode_proposal_arguments(
            arguments,
            self.partials,
            self.score.extrema,
            cluster_proposal=self.cluster_proposal,
        )

    def stages(self, arguments):
        score = (("K1", self.score, arguments),)
        if self.proposal is not None:
            score += (
                ("K1_PROPOSAL", self.proposal, self.proposal_arguments(arguments)),
            )
        return score

    def __call__(self, *arguments):
        for _, function, args in self.stages(arguments):
            function(*args)


def prims_decode_sample_scorer(
    *,
    rows,
    capacity,
    heads,
    page_size,
    next_n,
    top_k,
    math_mode,
    sms,
    arch,
    tactic,
    pdl,
    balanced=True,
    num_pages=None,
    inline_metadata=False,
    uniform_query_weight=False,
    sample_limit=None,
    sample_rank_sigma=None,
    fp16_rescale=None,
):
    """Resolve and validate the paged sample geometry without allocating buffers.

    ``inline_metadata`` binds a max_ctas sampler that computes its own bounds.
    """
    if tactic.tma_gather:
        tactic.validate_decode_gather4(
            arch=arch.name,
            head_dim=128,
            page_size=page_size,
            smem_capacity=arch.smem_capacity,
            num_pages=num_pages,
            rows=rows,
            next_n=next_n,
        )
    if tactic.implementation == "max_ctas":
        return resolve_max_ctas_sample_scorer(
            rows=rows,
            capacity=capacity,
            heads=heads,
            page_size=page_size,
            next_n=next_n,
            top_k=top_k,
            math_mode=math_mode,
            sms=sms,
            smem_capacity=arch.smem_capacity,
            tactic=tactic,
            balanced=balanced,
            arch=arch,
            pdl=pdl,
            inline_metadata=inline_metadata,
            sample_limit=sample_limit,
            sample_rank_sigma=sample_rank_sigma,
            uniform_query_weight=uniform_query_weight,
            fp16_rescale=fp16_rescale,
        )
    validate_prims_decode_tactic(tactic)
    if tactic.proposal_warps is not None:
        threads = tactic.proposal_warps * WARP_SIZE
        if (
            capacity % (threads * _REFERENCE_PROPOSAL_SCORE_VECTOR)
            or capacity > threads * _PROPOSAL_CACHED_SCORES_PER_THREAD
        ):
            raise TacticRejected(
                "standalone proposal width must fit the cached draw plane"
            )
    tile_kv = tactic.tile_kv or 128
    stage_draws = _sample_stage_width(tactic, capacity, sms, tile_kv)
    stage_unroll = sample_stage_unroll(tactic)
    sample_work_item_length(tactic, stage_draws=stage_draws, stage_unroll=stage_unroll)
    grid = decode_binding.pipeline_sampler_grid(
        tactic,
        capacity,
        rows=rows,
        sms=sms,
        work_item_tokens=stage_draws * stage_unroll,
    )
    scorer = PrimsTSSampleScorer(
        allow_serial_accumulator=tactic.allow_serial_accumulator,
        sample_copy_warps=tactic.gather_warps or WARPS_PER_WARPGROUP,
        sample_gather_completion=(
            "tma" if tactic.tma_gather else tactic.gather_completion or "wait_group"
        ),
        sample_proposal=tactic.proposal,
        sample_proposal_ctas=tactic.proposal_ctas or DEFAULT_PROPOSAL_CTAS,
        sample_proposal_cluster_size=tactic.proposal_cluster_size,
        sample_extrema=tactic.score_tile_extrema,
        sample_unit_tokens=stage_draws if stage_draws < tile_kv else None,
        sample_top_k=top_k,
        sample_limit=sample_limit,
        sample_rank_sigma=sample_rank_sigma,
        sample_next_n=next_n,
        num_heads=heads,
        head_dim=128,
        phys_block_kv=page_size,
        num_sms=grid,
        capacity=capacity,
        split_kv=1,
        num_count_segments=4,
        count_segment_span=32,
        tiling=dataclasses.replace(
            ATTN_SCORE_TILING,
            tile_q=1,
            num_q_stages=tactic.num_q_stages or 1,
            num_kv_stages=tactic.num_kv_stages or 4,
            num_umma_stages=tactic.num_umma_stages or 2,
        ),
        math_mode=math_mode,
        uniform_query_weight=uniform_query_weight,
        schedule_has_sentinel=True,
        store_warpgroup=False,
        query_group_multiquery=True,
        tactic=AttnScoreTactic(
            tile_kv=tile_kv,
            stage_unroll=stage_unroll,
            epi_wg_kv=1,
            epi_wg_q=1,
            k_scale_load_role="load",
            relu_alu_count=tactic.relu_alu_count,
            relu_alu_period=tactic.relu_alu_period,
        ),
        pdl=pdl,
        arch=arch,
    )
    if fp16_rescale is not None:
        # Match K2's drain before proposing thresholds.
        scorer.cfg = scorer.cfg.fp16_twin(unit_scale=not fp16_rescale)
        scorer._assign_tasks()
        scorer._init_named_barriers()
    return scorer, grid


def build_prims_decode_sampler(
    *,
    sample_args,
    heads,
    page_size,
    next_n,
    top_k,
    math_mode,
    sms,
    arch,
    compile_stage,
    tactic,
    pdl=True,
    local_metadata=None,
    balanced=True,
    candidate=None,
    sample_rows_capacity=None,
    resolved=None,
):
    """Own exact sampled keys, metadata and the score/proposal launch arguments.

    ``resolved`` is the ``(scorer, grid, tactic)`` that resolve_bound_decode
    bound for this launch; without it the sampler is resolved here.
    """
    pages, _, _, _, _, ends, values, _, _, cursors = sample_args
    if not pdl:
        cursors = None
    rows, capacity = values.shape
    if resolved is not None:
        scorer, grid, tactic = resolved
        cfg = scorer.cfg
        if cfg.pdl != pdl:
            raise RuntimeError("the sampler was resolved for a different launch")
    else:
        if candidate is not None:
            tactic = decode_binding._co_resident_reference_proposal(
                tactic, capacity, candidate, rows=rows, next_n=next_n, num_sms=sms
            )
        tactic.validate_decode_proposal_cluster(
            arch=arch.name, sample_capacity=capacity
        )
        scorer, grid = prims_decode_sample_scorer(
            rows=rows,
            capacity=capacity,
            heads=heads,
            page_size=page_size,
            next_n=next_n,
            top_k=top_k,
            math_mode=math_mode,
            sms=sms,
            arch=arch,
            tactic=tactic,
            pdl=pdl,
            balanced=balanced,
            num_pages=pages.shape[0],
            inline_metadata=local_metadata is not None,
            uniform_query_weight=candidate is not None
            and candidate.cfg.uniform_query_weight,
            fp16_rescale=(
                candidate.cfg.rescale_q
                if candidate is not None and candidate.cfg.math_mode == "native_fp16"
                else None
            ),
        )
    if tactic.implementation == "max_ctas":
        return compile_max_ctas_sampler(
            scorer,
            grid,
            sample_args,
            compile_stage,
            local_metadata=local_metadata,
        )
    envelope_rows = (
        AttnScoreBindingEnvelope.decode_batch
        * AttnScoreBindingEnvelope.decode_query_rows
    )
    assert max(rows, envelope_rows) * capacity <= 0x7FFFFFFF, (
        "inline sampler work prefix must fit in Int32"
    )
    # Nsight counts five extra shuffles per scheduler warp when the base's
    # one-row prefix is compiled as a full-warp scan.
    scorer.single_row_schedule = rows == 1
    scorer.sample_rows_capacity = (
        1 if scorer.single_row_schedule else sample_rows_capacity or rows
    )
    device = values.device
    sample_meta = torch.empty((rows, 6), dtype=torch.int32, device=device)
    work_item = sample_work_item_length(
        tactic,
        stage_draws=scorer.cfg.samples_per_stage,
        stage_unroll=scorer.cfg.stage_unroll,
    )
    # The last proposer retires each live counter. Empty rows have no contributors.
    completed = torch.zeros_like(ends)
    counts = torch.empty((rows, 5), dtype=torch.int32, device=device)
    extrema = _sample_extrema(values) if tactic.score_tile_extrema else None
    launch = DecodeSampleLaunch(
        None,
        scorer.cfg,
        counts,
        None,
        sample_meta,
        completed,
        extrema,
        grid,
        local_metadata,
        work_item,
    )
    args = (*sample_args[:-1], cursors)
    score_args = launch.score_arguments(args)
    signature = _sample_rows_signature(score_args)
    if scorer.single_row_schedule:
        # The existing singleton tactic always uses one row. Preserve the
        # parent's address and grid simplifications while the KV pool varies.
        auxiliary = score_args[10]
        if scorer.cfg.sample_gather_completion == "tma":
            local = (
                *_sample_rows_signature(auxiliary[:-1], fixed_rows=True),
                signature[10][-1],
            )
        else:
            local = _sample_rows_signature(auxiliary, fixed_rows=True)
        signature = (
            signature[0],
            *_sample_rows_signature(score_args[1:10], fixed_rows=True),
            local,
            *signature[11:],
        )
    launch.function = compile_stage(
        scorer, score_args, registers=True, persistent=True, signature=signature
    )
    result = DecodeSamplePipeline(
        launch, cluster_proposal=tactic.proposal_cluster_size is not None
    )
    if tactic.proposal != "reference":
        if tactic.proposal == "standalone":
            proposal = (
                StandaloneSampleProposal(top_k=top_k)
                if tactic.proposal_warps is None
                else WideReferenceProposal(
                    top_k=top_k,
                    threads=tactic.proposal_warps * WARP_SIZE,
                    plane_width=capacity,
                )
            )
        else:
            proposal, result.partials = build_histogram_proposal(
                top_k=top_k,
                parts=tactic.proposal_ctas or DEFAULT_PROPOSAL_CTAS,
                rows=rows,
                device=device,
                pdl=pdl,
                cluster_size=tactic.proposal_cluster_size,
                extrema_tile_size=WARP_SIZE if extrema is not None else 0,
            )
            if extrema is not None:
                proposal = proposal.with_extrema
        result.proposal = _compile_decode_proposal(
            proposal,
            result.proposal_arguments(args),
            compile_stage,
            scorer.cfg,
        )
    return result
