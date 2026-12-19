# Copyright (c) 2025 by FlashInfer team.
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
"""fp8 fc1_gate_up + SiLU + fp8 quant on CuteDSL: what one compiled kernel is specialized on."""

import functools
import math

import cutlass
import cutlass.cute as cute
import torch
from cutlass.base_dsl.common import DSLUserCodeError

from ....tllm_enums import ActivationType
from ....utils import ceil_div
from ._moe_utils.heuristic import select_fc1_act_tile
from ._moe_utils.moe_copy import can_use_tma_gather4
from ._moe_utils.moe_epilogue import EPI_CONFIGS, EpiMethod
from ._moe_utils.moe_kernel_builder import Sm12xGemmConfig, dsl_targets_sm12x
from ._moe_utils.sm12x_blockscaled_layout import (
    SF_M_ALIGN,
    compute_padded_offset,
)
from .kernel_moe_fp8_fc1_act_q1 import (
    GRAN_K,
    QUANT_EPIS,
    CuteDslSm120MoeFp8Fc1ActQ1,
    is_swapab,
    make_args,
    make_cfg,
)

BK = GRAN_K
EPIS = QUANT_EPIS
DEFAULT_EPI = EpiMethod.WG_S2R_QUANT


def resolve_stage(tile, epi=DEFAULT_EPI):
    return Sm12xGemmConfig.max_ab_stage(
        functools.partial(make_cfg, epi=epi, activation=ActivationType.Swiglu),
        tuple(tile),
    )


def out_sf_shape(m: int, n: int, num_experts: int):
    return (ceil_div(n, GRAN_K), compute_padded_offset(m, num_experts, SF_M_ALIGN))


class CuteDslSm120GroupedFp8Fc1ActQ1Op:
    OUT_DTYPES = (torch.float8_e4m3fn,)
    TILES = ((64, 128), (32, 128), (8, 128))
    ACTIVATIONS = (ActivationType.Swiglu,)

    def __init__(
        self,
        *,
        n: int,
        k: int,
        tile,
        out_dtype: torch.dtype,
        activation: ActivationType,
        epi: EpiMethod = DEFAULT_EPI,
        enable_pdl=False,
        swiglu_limit=None,
        gather=False,
    ):
        if not self.can_implement(
            n=n, k=k, tile=tile, out_dtype=out_dtype, activation=activation, epi=epi
        ):
            raise TypeError(
                f"{type(self).__name__}: unsupported n={n} k={k} tile={tuple(tile)} "
                f"epi={epi} activation={activation} out_dtype={out_dtype}"
            )
        self.n, self.k, self.tile, self.out_dtype = n, k, tuple(tile), out_dtype
        self.activation, self.epi, self.enable_pdl = activation, epi, enable_pdl
        self.swiglu_limit = swiglu_limit
        self.gather = gather
        self.ab_stage = resolve_stage(self.tile, epi)
        self.tactic = (self.tile[0], self.tile[1], epi)
        self.cfg = make_cfg(
            self.tile,
            self.ab_stage,
            epi=epi,
            activation=activation,
            enable_pdl=enable_pdl,
            swiglu_limit=swiglu_limit,
            gather=gather,
        )

    @staticmethod
    def is_valid_dtypes(out_dtype) -> bool:
        return out_dtype in CuteDslSm120GroupedFp8Fc1ActQ1Op.OUT_DTYPES

    @staticmethod
    def is_valid_tile(tile) -> bool:
        bm, bn, bk = tile
        return (bm, bn) in CuteDslSm120GroupedFp8Fc1ActQ1Op.TILES and bk == BK

    @staticmethod
    def is_valid_alignment(n: int, k: int, tile) -> bool:
        return n > 0 and k > 0 and n % tile[1] == 0 and k % tile[2] == 0

    @classmethod
    def is_constructible(
        cls, tile, epi=DEFAULT_EPI, activation=ActivationType.Swiglu
    ) -> bool:
        if not dsl_targets_sm12x():
            return False
        if epi not in epi_tactics(tile) or not EPI_CONFIGS[epi].supports_tile(tile):
            return False
        try:
            stage = resolve_stage(tuple(tile), epi)
            CuteDslSm120MoeFp8Fc1ActQ1(
                make_cfg(tuple(tile), stage, epi=epi, activation=activation), 1
            )
        except (AssertionError, ValueError, DSLUserCodeError):
            return False
        return True

    @classmethod
    def can_implement(
        cls,
        *,
        n: int,
        k: int,
        tile,
        out_dtype,
        activation=ActivationType.Swiglu,
        epi: EpiMethod = DEFAULT_EPI,
    ) -> bool:
        return (
            cls.is_valid_dtypes(out_dtype)
            and cls.is_valid_tile(tile)
            and activation in cls.ACTIVATIONS
            and epi in epi_tactics(tile)
            and cls.is_valid_alignment(n, k, tile)
            and EPI_CONFIGS[epi].can_implement(tile, n, cutlass.Float8E4M3FN.width)
            and cls.is_constructible(tile, epi, activation)
        )

    def build(
        self, grid_x: int, *, use_tma_gather4=False
    ) -> CuteDslSm120MoeFp8Fc1ActQ1:
        return CuteDslSm120MoeFp8Fc1ActQ1(
            self.cfg, grid_x, use_tma_gather4=use_tma_gather4
        )


def epi_tactics(tile):
    return (EpiMethod.WG_QUANT_SWAP,) if is_swapab(tile) else EPIS


# Built on first use: the entries instantiate kernels, which ask CuTe DSL for the
# target arch through cuInit and would break fork() after import (#4889).
@functools.cache
def _tactics():
    return tuple(
        (bm, bn, e)
        for bm, bn in CuteDslSm120GroupedFp8Fc1ActQ1Op.TILES
        for e in epi_tactics((bm, bn, BK))
        if CuteDslSm120GroupedFp8Fc1ActQ1Op.is_constructible((bm, bn, BK), e)
    )


def __getattr__(name):
    if name == "TACTICS":
        return _tactics()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def split_tactic(tactic):
    bm, bn, epi = tactic
    return (bm, bn, BK), epi


@functools.lru_cache(maxsize=None)
def _op(
    n: int,
    k: int,
    tile,
    out_dtype,
    activation,
    epi,
    enable_pdl=False,
    swiglu_limit=None,
    gather=False,
) -> CuteDslSm120GroupedFp8Fc1ActQ1Op:
    return CuteDslSm120GroupedFp8Fc1ActQ1Op(
        n=n,
        k=k,
        tile=tile,
        out_dtype=out_dtype,
        activation=activation,
        epi=epi,
        enable_pdl=enable_pdl,
        swiglu_limit=swiglu_limit,
        gather=gather,
    )


_COMPILED: dict = {}


def compiled_kernel(
    sample_args, *, op, grid_x: int, sm_version: str, use_tma_gather4=False
):
    gather = len(sample_args) == 9
    if gather != op.gather:
        raise ValueError("gather configuration does not match the kernel arguments")
    key = (
        op.tactic,
        op.activation,
        op.out_dtype,
        op.enable_pdl,
        op.swiglu_limit,
        grid_x,
        sm_version,
        use_tma_gather4,
        gather,
    )
    hit = _COMPILED.get(key)
    if hit is None:
        hit = cute.compile(
            op.build(grid_x, use_tma_gather4=use_tma_gather4), *sample_args
        )
        _COMPILED[key] = hit
    return hit


def select_tile(*, total_rows: int, n: int, k: int, num_experts: int, num_sms: int):
    return select_fc1_act_tile(
        total_rows=total_rows,
        n=n,
        num_experts=num_experts,
        num_sms=num_sms,
        tiles=CuteDslSm120GroupedFp8Fc1ActQ1Op.TILES,
        gran_k=BK,
    )


def _check_a_scale_granularity(a_scale, k: int) -> None:
    want = ceil_div(k, GRAN_K)
    got = int(a_scale.shape[0])
    if got != want:
        raise ValueError(f"a_scale K extent {got} != {want} implied by k={k}")


def _check_b_scale_granularity(b_scale, k: int) -> None:
    want = ceil_div(k, GRAN_K)
    got = int(b_scale.shape[1])
    if got != want:
        raise ValueError(f"b_scale K extent {got} != {want} implied by k={k}")


def _normalize_swiglu_limit(activation: ActivationType, swiglu_limit):
    if swiglu_limit is None:
        return None
    if activation is not ActivationType.Swiglu:
        raise ValueError("swiglu_limit is valid only for SwiGLU")
    swiglu_limit = float(swiglu_limit)
    if not math.isfinite(swiglu_limit) or swiglu_limit <= 0:
        raise ValueError("swiglu_limit must be finite and positive")
    return swiglu_limit


def cute_dsl_sm12x_fc1_act_q1_fp8(
    a_q,
    a_scale,
    b_q,
    b_scale,
    m_indptr,
    out_dtype: torch.dtype = torch.float8_e4m3fn,
    tile=None,
    epi: EpiMethod = DEFAULT_EPI,
    enable_pdl: bool = False,
    *,
    activation: ActivationType = ActivationType.Swiglu,
    swiglu_limit: float | None = None,
    out_q: torch.Tensor | None = None,
    out_sf: torch.Tensor | None = None,
    token_map: torch.Tensor | None = None,
):
    swiglu_limit = _normalize_swiglu_limit(activation, swiglu_limit)
    m, n, k = int(a_q.shape[0]), int(b_q.shape[1]) // 2, int(b_q.shape[2])
    if token_map is not None:
        if (
            token_map.dtype is not torch.int32
            or token_map.ndim != 1
            or token_map.device != a_q.device
            or not token_map.is_contiguous()
        ):
            raise ValueError(
                "token_map must be contiguous rank-1 int32 on the input device"
            )
        if (
            a_q.dtype is not torch.float8_e4m3fn
            or a_q.ndim != 2
            or not a_q.is_contiguous()
            or a_q.shape[1] != k
            or a_scale.dtype is not torch.float32
            or a_scale.ndim != 2
            or a_scale.shape[1] != a_q.shape[0]
            or not a_scale.is_contiguous()
            or a_scale.device != a_q.device
        ):
            raise ValueError(
                "gather inputs must be token-major FP8 A and contiguous FP32 SF"
            )
        if a_q.data_ptr() % 16:
            raise ValueError("gather activation must be 16-byte aligned")
        m = token_map.numel()
    assert not enable_pdl or (out_q is not None and out_sf is not None), (
        "PDL requires caller-owned out_q and out_sf"
    )
    _check_a_scale_granularity(a_scale, k)
    _check_b_scale_granularity(b_scale, k)
    props = torch.cuda.get_device_properties(a_q.device)
    grid_x, sm_version = props.multi_processor_count, f"sm_{props.major}{props.minor}"
    num_experts = int(b_q.shape[0])
    if tile is None:
        tile = select_tile(
            total_rows=m, n=n, k=k, num_experts=num_experts, num_sms=grid_x
        )
    op = _op(
        n,
        k,
        tuple(tile),
        out_dtype,
        activation,
        epi,
        enable_pdl,
        swiglu_limit,
        token_map is not None,
    )
    q = (
        torch.empty(m, n, dtype=out_dtype, device=a_q.device)
        if out_q is None
        else out_q
    )
    sf = (
        torch.zeros(
            out_sf_shape(m, n, num_experts), dtype=torch.float32, device=a_q.device
        )
        if out_sf is None
        else out_sf
    )
    if (
        q.shape != (m, n)
        or q.dtype is not out_dtype
        or q.device != a_q.device
        or not q.is_contiguous()
    ):
        raise ValueError("out_q does not match the Q1 output contract")
    if (
        sf.shape != out_sf_shape(m, n, num_experts)
        or sf.dtype is not torch.float32
        or sf.device != a_q.device
        or not sf.is_contiguous()
    ):
        raise ValueError("out_sf does not match the Q1 scale output contract")
    args = make_args(
        a_q,
        a_scale,
        b_q,
        b_scale,
        q,
        sf,
        m_indptr.to(torch.int32),
        op.cfg.epi,
        op.cfg.TILE,
        token_map=token_map,
    )
    use_tma_gather4 = epi is DEFAULT_EPI and can_use_tma_gather4(
        tile, token_map, sm_version
    )
    compiled_kernel(
        args,
        op=op,
        grid_x=grid_x,
        sm_version=sm_version,
        use_tma_gather4=use_tma_gather4,
    )(*args)
    return q, sf
