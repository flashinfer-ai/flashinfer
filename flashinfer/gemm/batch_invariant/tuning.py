# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Public entries of the batch-invariant GEMM classes under ``batch_invariant=True``.

The bf16, fp8 per-tensor, MXFP8, NVFP4 / MXFP4 and mixed classes run cuDNN batch-invariant plans. The block-scale fp8
class keeps FlashInfer's CuTe-DSL kernel behind the autotuner: its tactics are the dispatcher's top configurations
for the shape, every one of which computes the same bits, so a tuned and an untuned process agree bit for bit.
Tactic ``-1`` is the dispatcher's default configuration.
"""

from __future__ import annotations

import functools
from typing import Any, List, Optional

import torch

from ...autotuner import (
    AutoTuner,
    DynamicTensorSpec,
    ConstraintSpec,
    OptimizationProfile,
    TunableRunner,
    TuningConfig,
)
from ...fused_moe.utils import (
    get_hybrid_num_tokens_buckets,
    map_to_hybrid_bucket_uncapped,
)
from ...batch_invariant.support import unsupported
from .api import (
    CLASS,
    CLASS_FP8,
    CLASS_MXFP8,
    CLASS_FP4,
    CLASS_FP8BS,
    GEMM_FP8BS_API_OUT_DTYPES,
    _FP8BS_OUT_FMT,
    _launch_fp8bs,
    MM_MXFP8_API_OUT_DTYPES,
    MM_FP4_API_OUT_DTYPES,
    bmm_fp8_batch_invariant,
    gemm_fp8_nt_groupwise_batch_invariant,
    mm_bf16_batch_invariant,
    mm_fp4_batch_invariant,
    mm_mxfp8_batch_invariant,
    native_k_staging,
    part_of,
    prepare_fp8_blockscale_operands,
)
from .generator import Knobs
from .schedule import default_config, rank_topk
from .spec import FP8_BLOCKSCALE_FMTS


#: The autotuner op name of the block-scale fp8 class; ``skip_ops={"fp8_blockscale_gemm_batch_invariant"}`` skips it.
CUSTOM_OP_FP8BS = "fp8_blockscale_gemm_batch_invariant"
#: The position of the output in the runner's input list.
OUT_INDEX_FP8BS = 4
#: How many of the dispatcher's configurations the autotuner profiles per shape bucket.
TOP_K = 10


def knobs_to_tactic(k: Knobs) -> tuple:
    """A configuration as an autotuner tactic: a flat tuple of scalars (JSON round-trips through the tuner's cache
    files turn lists into tuples and keep ints, bools and strings); the block-scaled knobs (the in-cluster split factor,
    the swapped decode record, the record's k-block) last."""
    return (
        k.tile_m,
        k.tile_n,
        k.cluster_m,
        k.cluster_n,
        k.use_2cta_instrs,
        k.use_tma_store,
        k.raster_along,
        k.swizzle_size,
        k.grid_clusters,
        k.cta_chunks,
        k.cluster_k,
        k.swap_ab,
        k.k_block,
    )


def knobs_from_tactic(t: Any) -> Knobs:
    """A tactic back to its configuration; a tactic without the block-scaled knobs (a cache file written before they
    existed) is a dense record, one without the k-block a record at the format's default stage."""
    tm, tn, cm, cn, two, tma, raster, sw, grid, cc, *bs = t
    ck, swap, kb = (list(bs) + [1, False, 0][len(bs) :])[:3]
    return Knobs(
        (int(tm), int(tn)),
        (int(cm), int(cn)),
        bool(two),
        bool(tma),
        str(raster),
        int(sw),
        int(grid),
        bool(cc),
        int(ck),
        bool(swap),
        int(kb),
    )


#: The block-scale fp8 class: inputs [a (M, K), b (N, K), a_scale (K / 128, M), b_scale (K / 128, ceil(N / 128)), out]; a's
#: row count is the tuned dimension, the output and the MN-layout A scales follow it (their last mode).
TUNING_CONFIG_FP8BS = TuningConfig(
    use_cuda_graph=True,
    use_cold_l2_graph_replay=True,
    use_cold_l2_cache=True,
    cold_chain_launches=8,
    profile_arena_input_indices=(1,),
    dynamic_tensor_specs=(
        DynamicTensorSpec(
            (0,),
            (-2,),
            get_hybrid_num_tokens_buckets,
            map_to_hybrid_bucket_uncapped,
        ),
    ),
    constraint_specs=(
        ConstraintSpec(OUT_INDEX_FP8BS, -2, lambda shapes: shapes[0][-2]),
        ConstraintSpec(2, -1, lambda shapes: shapes[0][-2]),
    ),
)
#: The same tuning for the K-layout runner (the K-native staging at a few rows): the A scales are (M, K / 128) there, so the
#: row count is their first mode.
TUNING_CONFIG_FP8BS_K = TuningConfig(
    use_cuda_graph=True,
    use_cold_l2_graph_replay=True,
    use_cold_l2_cache=True,
    cold_chain_launches=8,
    profile_arena_input_indices=(1,),
    dynamic_tensor_specs=(
        DynamicTensorSpec(
            (0,),
            (-2,),
            get_hybrid_num_tokens_buckets,
            map_to_hybrid_bucket_uncapped,
        ),
    ),
    constraint_specs=(
        ConstraintSpec(OUT_INDEX_FP8BS, -2, lambda shapes: shapes[0][-2]),
        ConstraintSpec(2, -2, lambda shapes: shapes[0][-2]),
    ),
)


class BatchInvariantGemmRunner(TunableRunner):
    """The block-scale fp8 class as one autotuner runner: fixed scale layout and part (SM count and architecture family);
    the tactics are the top configurations of the dispatcher's heuristic for the profiled shape. Any tactic computes the
    class, so a cached tactic from another bucket or another process is as correct as the default; one the kernel cannot
    implement for the real shape falls back to the default configuration. Inputs ``[a (M, K), b (N, K), a_scale,
    b_scale, out]`` with the scales in the runner's layout: MN (K / 128, M) and (K / 128, ceil(N / 128)), or K
    (M, K / 128) and (ceil(N / 128), K / 128) with the K-native staging."""

    def __init__(self, sm_count: int, family: str, scale_mode: str = "MN") -> None:
        self.sm_count = sm_count
        self.family = family
        # "MN" (the K layout's copy), or "K" with the K-native staging (a few rows: `api.native_k_staging`); a placement,
        # part of the tuner's cache key
        self.scale_mode = scale_mode

    @staticmethod
    def _shape(inputs: List[torch.Tensor]) -> tuple:
        a, b = inputs[0], inputs[1]
        return a.shape[0], b.shape[0], a.shape[1]

    def get_cache_key_extras(self, inputs: List[torch.Tensor]) -> tuple:
        # The class name and these fields are main's persisted tactic key: keep them.
        return (
            "gemm_fp8_nt_groupwise",
            FP8_BLOCKSCALE_FMTS[0],
            "k",
            1,
            self.sm_count,
            self.family,
            self.scale_mode,
        )

    def get_valid_tactics(
        self, inputs: List[torch.Tensor], profile: OptimizationProfile
    ) -> List[Any]:
        M, N, K = self._shape(inputs)
        return [
            knobs_to_tactic(c)
            for c in rank_topk(
                M,
                N,
                K,
                1,
                "k",
                self.sm_count,
                TOP_K,
                self.family,
                FP8_BLOCKSCALE_FMTS[0],
            )
        ]

    def config_for(self, inputs: List[torch.Tensor], tactic: Any) -> Knobs:
        from .blocks.operands import can_implement

        M, N, K = self._shape(inputs)
        if tactic != -1:
            cfg = knobs_from_tactic(tactic)
            if can_implement(cfg, M, N, K, "k", 1, FP8_BLOCKSCALE_FMTS[0]):
                return cfg
        return default_config(
            M, N, K, 1, "k", self.sm_count, self.family, FP8_BLOCKSCALE_FMTS[0]
        )

    def precompile_tactics(
        self,
        inputs: List[torch.Tensor],
        tactics: List[Any],
        profile: OptimizationProfile,
        **kwargs,
    ) -> bool:
        """Compile and run every candidate (and the default) once, eagerly: the autotuner profiles under CUDA-graph
        capture, where a first call's JIT compile and module load are not allowed."""
        for tactic in [-1, *tactics]:
            self.forward(inputs, tactic=tactic)
        torch.cuda.synchronize()
        return True

    def forward(
        self,
        inputs: List[torch.Tensor],
        tactic: Any = -1,
        do_preparation: bool = False,
        **kwargs,
    ) -> torch.Tensor:
        a, b, sfa, sfb, out = inputs
        return gemm_fp8_nt_groupwise_batch_invariant(
            a,
            b,
            sfa,
            sfb,
            self.scale_mode,
            out,
            out_dtype=out.dtype,
            config=self.config_for(inputs, tactic),
            native_k=self.scale_mode == "K",
        )


@functools.cache
def _runner(sm_count: int, family: str, scale_mode: str) -> BatchInvariantGemmRunner:
    return BatchInvariantGemmRunner(sm_count, family, scale_mode)


def _pick_fp8bs(
    sm_count: int,
    family: str,
    tuning_config: TuningConfig,
    inputs: List[Any],
    scale_mode: str,
) -> Knobs:
    """The configuration a public call runs. Where the autotuner may hold something for the op (tuning mode, a tuned
    process, a loaded cache: ``AutoTuner._has_tune_data``) it is the autotuner's choice (a tuned tactic, or its fallback
    -1, which is the dispatcher's pick); elsewhere the dispatcher's pick directly."""
    tuner = AutoTuner.get()
    if tuner._has_tune_data(CUSTOM_OP_FP8BS):
        runner = _runner(sm_count, family, scale_mode)
        chosen, tactic = tuner.choose_one(
            CUSTOM_OP_FP8BS, [runner], tuning_config, inputs
        )
        assert chosen is runner
        return runner.config_for(inputs, tactic)
    M, N, K = BatchInvariantGemmRunner._shape(inputs)
    return default_config(M, N, K, 1, "k", sm_count, family, FP8_BLOCKSCALE_FMTS[0])


def _require_auto(cls, backend):
    if backend != "auto":
        raise unsupported(
            cls,
            f"backend={backend!r} together with batch_invariant=True",
            'backend="auto": the batch-invariant class selects its own kernel',
        )


def mm_bf16_batch_invariant_auto(
    a: torch.Tensor,
    b: torch.Tensor,
    bias: Optional[torch.Tensor],
    pdl: Optional[bool],
    out: Optional[torch.Tensor],
    out_dtype: torch.dtype,
    backend: str,
) -> torch.Tensor:
    _require_auto(CLASS, backend)
    if out_dtype != torch.bfloat16:
        raise unsupported(CLASS, f"out_dtype={out_dtype}", "bf16 output")
    return mm_bf16_batch_invariant(a, b, out, bias=bias)


def bmm_fp8_batch_invariant_auto(
    A: torch.Tensor,
    B: torch.Tensor,
    A_scale: torch.Tensor,
    B_scale: torch.Tensor,
    dtype: torch.dtype,
    out: Optional[torch.Tensor],
    backend: str,
) -> torch.Tensor:
    _require_auto(CLASS_FP8, backend)
    return bmm_fp8_batch_invariant(A, B, A_scale, B_scale, dtype, out)


def mm_mxfp8_batch_invariant_auto(
    a: torch.Tensor,
    b: torch.Tensor,
    a_descale: torch.Tensor,
    b_descale: torch.Tensor,
    out: Optional[torch.Tensor],
    out_dtype: torch.dtype,
    use_8x4_sf_layout: bool,
    backend: str,
) -> torch.Tensor:
    _require_auto(CLASS_MXFP8, backend)
    if use_8x4_sf_layout:
        raise unsupported(
            CLASS_MXFP8,
            "the 8x4 scale-factor layout (use_8x4_sf_layout=True)",
            "the 128x4 swizzled layout (mxfp8_quantize(..., is_sf_swizzled_layout=True))",
        )
    if out_dtype not in MM_MXFP8_API_OUT_DTYPES:
        raise unsupported(CLASS_MXFP8, f"out_dtype={out_dtype}", "bf16 or fp16 output")
    return mm_mxfp8_batch_invariant(
        a, b, a_descale, b_descale, out, out_dtype=out_dtype
    )


def mm_fp4_batch_invariant_auto(
    a: torch.Tensor,
    b: torch.Tensor,
    a_descale: torch.Tensor,
    b_descale: torch.Tensor,
    alpha: Optional[torch.Tensor],
    out_dtype: torch.dtype,
    out: Optional[torch.Tensor],
    block_size: int,
    use_8x4_sf_layout: bool,
    backend: str,
    use_nvfp4: bool,
) -> torch.Tensor:
    _require_auto(CLASS_FP4, backend)
    if use_8x4_sf_layout:
        raise unsupported(
            CLASS_FP4,
            "the 8x4 scale-factor layout (use_8x4_sf_layout=True)",
            "the 128x4 swizzled layout (nvfp4_quantize(..., sfLayout=SfLayout.layout_128x4, do_shuffle=False) / mxfp4_quantize)",
        )
    if out_dtype not in MM_FP4_API_OUT_DTYPES:
        raise unsupported(CLASS_FP4, f"out_dtype={out_dtype}", "bf16 or fp16 output")
    return mm_fp4_batch_invariant(
        a,
        b,
        a_descale,
        b_descale,
        alpha,
        out_dtype,
        out,
        block_size=block_size,
        use_nvfp4=use_nvfp4,
    )


def gemm_fp8_nt_groupwise_batch_invariant_auto(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    scale_major_mode: Optional[str],
    mma_sm: int,
    scale_granularity_mnk: tuple,
    out: Optional[torch.Tensor],
    out_dtype: Optional[torch.dtype],
    backend: str,
) -> torch.Tensor:
    """``flashinfer.gemm_fp8_nt_groupwise(a, b, a_scale, b_scale, scale_major_mode, ..., batch_invariant=True)``: the
    block-scale class behind the FlashInfer API's autotuner. The scale tensors reach the runner in the MN layout (a
    K-major tensor is copied once: a layout copy, no arithmetic), except at a few rows in the K layout, where the runner
    takes them as they are for the K-native staging (:func:`native_k_staging`; a placement, the tuner's candidates run
    the production staging); the tuned row count follows ``a``. ``mma_sm`` is a placement of the backends and is ignored;
    the scale granularity must be the class's (1, 128, 128)."""
    _require_auto(CLASS_FP8BS, backend)
    if tuple(scale_granularity_mnk) != (1, 128, 128):
        raise unsupported(
            CLASS_FP8BS,
            f"scale_granularity_mnk={tuple(scale_granularity_mnk)}",
            "scale_granularity_mnk = (1, 128, 128) (the class's block sizes)",
        )
    if out is not None:
        out_dtype = out.dtype
    out_dtype = out_dtype or torch.bfloat16
    if out_dtype not in GEMM_FP8BS_API_OUT_DTYPES:
        raise unsupported(CLASS_FP8BS, f"out_dtype={out_dtype}", "bf16 or fp16 output")
    a, b, sfa, sfb, out, M, N, K = prepare_fp8_blockscale_operands(
        a, b, a_scale, b_scale, scale_major_mode, out, out_dtype
    )
    if M == 0:
        return out
    native_k = (
        scale_major_mode == "K"
        and native_k_staging(M)
        and sfa.data_ptr() % 16 == 0
        and sfb.data_ptr() % 16 == 0
    )
    if native_k:
        inputs = [
            a,
            b,
            sfa,
            sfb,
            out,
        ]  # the K layout as it is: (M, K / 128) and (ceil(N / 128), K / 128)
        mode = "K"
    else:
        if scale_major_mode == "K":
            sfa = sfa.t().contiguous().t()  # the layout copy, no arithmetic
        sfa_mn = sfa.t()  # (K / 128, M), contiguous: the MN layout
        sfb_mn = sfb.t().contiguous()  # (K / 128, ceil(N / 128))
        inputs = [a, b, sfa_mn, sfb_mn, out]
        mode = "MN"
        sfb = (
            sfb_mn.t()
        )  # the (ceil(N / 128), K / 128) view of the copy: what the staging reads
    sm, fam = part_of(a.device)
    # The tuner times the current device's stream, and the launch runs on A's device whatever the current one.
    with torch.cuda.device(a.device):
        cfg = _pick_fp8bs(
            sm,
            fam,
            TUNING_CONFIG_FP8BS_K if native_k else TUNING_CONFIG_FP8BS,
            inputs,
            mode,
        )
    return _launch_fp8bs(
        a,
        b,
        sfa,
        sfb,
        out,
        M,
        N,
        K,
        cfg,
        native_k,
        _FP8BS_OUT_FMT[out_dtype],
    )
