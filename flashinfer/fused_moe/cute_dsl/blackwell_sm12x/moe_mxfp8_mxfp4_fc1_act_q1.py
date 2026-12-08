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
"""mx fc1_gate_up + SiLU + mxfp8 quant on CuteDSL: what one compiled kernel is specialized on."""

import functools
import math
import os

import cutlass
import cutlass.cute as cute
import torch
from cutlass.base_dsl.common import DSLUserCodeError
from cutlass.cute.runtime import from_dlpack

from ....autotuner import AutoTuner, TunableRunner, TuningConfig, autotune
from ....tllm_enums import (
    DEFAULT_SITU_BETA as SITU_BETA,
)
from ....tllm_enums import (
    DEFAULT_SITU_LINEAR_BETA as SITU_LINEAR_BETA,
)
from ....tllm_enums import (
    ActivationType,
)
from ....utils import ceil_div
from ._moe_utils.heuristic import select_fc1_act_tile
from ._moe_utils.moe_activation import make_gated_activation
from ._moe_utils.moe_copy import can_use_tma_gather4
from ._moe_utils.moe_epilogue import EPI_CONFIGS, EpiMethod
from ._moe_utils.moe_kernel_builder import Sm12xGemmConfig, dsl_targets_sm12x
from ._moe_utils.sm12x_blockscaled_layout import (
    SF_M_ALIGN,
    UE8M0_PACK_NUM,
    Sm120SfConfigMxfp8Mxfp4,
    compute_padded_offset,
)
from .kernel_moe_mxfp8_mxfp4_fc1_act_q1 import (
    GRANK_A,
    GRANK_B,
    QUANT_EPIS,
    CuteDslSm120MoeMxfp8Mxfp4Fc1ActQ1,
    CuteDslSm120MoeMxfp8Mxfp4Fc1ActQ1SplitK,
    _stream,
    is_swapab,
    make_args,
    make_cfg,
)

BK = GRANK_B * Sm120SfConfigMxfp8Mxfp4.PACK_NSF
EPIS = QUANT_EPIS
DEFAULT_EPI = EpiMethod.WG_S2R_QUANT


def resolve_stage(tile, epi=DEFAULT_EPI):
    return Sm12xGemmConfig.max_ab_stage(
        functools.partial(make_cfg, epi=epi, activation=ActivationType.Swiglu),
        tuple(tile),
    )


def out_sf_shape(m: int, n: int, num_experts: int):
    na = ceil_div(n, GRANK_A * UE8M0_PACK_NUM)
    return (na, compute_padded_offset(m, num_experts, SF_M_ALIGN))


class CuteDslSm120GroupedMxfp8Mxfp4Fc1ActQ1Op:
    OUT_DTYPES = (torch.float8_e4m3fn,)
    TILES = ((64, 128), (32, 128), (8, 128))
    ACTIVATIONS = (ActivationType.Swiglu, ActivationType.Situ)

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
        situ_beta=SITU_BETA,
        situ_linear_beta=SITU_LINEAR_BETA,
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
        self.situ_beta, self.situ_linear_beta = situ_beta, situ_linear_beta
        self.ab_stage = resolve_stage(self.tile, epi)
        self.tactic = (self.tile[0], self.tile[1], epi)
        self.cfg = make_cfg(
            self.tile,
            self.ab_stage,
            epi=epi,
            activation=activation,
            enable_pdl=enable_pdl,
            swiglu_limit=swiglu_limit,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
        )

    @staticmethod
    def is_valid_dtypes(out_dtype) -> bool:
        return out_dtype in CuteDslSm120GroupedMxfp8Mxfp4Fc1ActQ1Op.OUT_DTYPES

    @staticmethod
    def is_valid_tile(tile) -> bool:
        bm, bn, bk = tile
        return (bm, bn) in CuteDslSm120GroupedMxfp8Mxfp4Fc1ActQ1Op.TILES and bk == BK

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
            CuteDslSm120MoeMxfp8Mxfp4Fc1ActQ1(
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
    ) -> CuteDslSm120MoeMxfp8Mxfp4Fc1ActQ1:
        return CuteDslSm120MoeMxfp8Mxfp4Fc1ActQ1(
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
        for bm, bn in CuteDslSm120GroupedMxfp8Mxfp4Fc1ActQ1Op.TILES
        for e in epi_tactics((bm, bn, BK))
        if CuteDslSm120GroupedMxfp8Mxfp4Fc1ActQ1Op.is_constructible((bm, bn, BK), e)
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
    situ_beta=SITU_BETA,
    situ_linear_beta=SITU_LINEAR_BETA,
) -> CuteDslSm120GroupedMxfp8Mxfp4Fc1ActQ1Op:
    return CuteDslSm120GroupedMxfp8Mxfp4Fc1ActQ1Op(
        n=n,
        k=k,
        tile=tile,
        out_dtype=out_dtype,
        activation=activation,
        epi=epi,
        enable_pdl=enable_pdl,
        swiglu_limit=swiglu_limit,
        situ_beta=situ_beta,
        situ_linear_beta=situ_linear_beta,
    )


_COMPILED: dict = {}


_COMPILED_SPLIT_K = {}


def _allocate_outputs(a_q, rows, n, num_experts, out_dtype, out_q, out_sf):
    q = (
        torch.empty(rows, n, dtype=out_dtype, device=a_q.device)
        if out_q is None
        else out_q
    )
    sf = (
        torch.zeros(
            out_sf_shape(rows, n, num_experts), dtype=torch.int32, device=a_q.device
        )
        if out_sf is None
        else out_sf
    )
    if (
        q.shape != (rows, n)
        or q.dtype is not out_dtype
        or q.device != a_q.device
        or not q.is_contiguous()
    ):
        raise ValueError("out_q does not match the Q1 output contract")
    if (
        sf.shape != out_sf_shape(rows, n, num_experts)
        or sf.dtype is not torch.int32
        or sf.device != a_q.device
        or not sf.is_contiguous()
    ):
        raise ValueError("out_sf does not match the Q1 scale output contract")
    return q, sf


def _check_split_k_inputs(a_q, a_scale, b_q, b_scale, m_indptr, token_map, out_dtype):
    if token_map is None:
        raise ValueError("SplitK2 requires token_map gather inputs")
    tensors = a_q, a_scale, b_q, b_scale, m_indptr, token_map
    if any(
        not value.is_cuda or value.device != a_q.device or not value.is_contiguous()
        for value in tensors
    ):
        raise ValueError("SplitK2 inputs must be contiguous on the same CUDA device")
    if a_q.ndim != 2 or b_q.ndim != 3:
        raise ValueError("SplitK2 expects rank-2 tokens and rank-3 weights")
    num_experts, channels, packed_k = b_q.shape
    n, k, rows = channels // 2, packed_k * 2, token_map.numel()
    if (
        channels % 256
        or n <= 0
        or k <= 0
        or k % 128
        or num_experts <= 0
        or a_q.shape[1] != k
        or (rows > 0 and a_q.shape[0] == 0)
    ):
        raise ValueError(
            "SplitK2 requires positive N/K aligned to 128 and compatible tokens"
        )
    if (
        a_q.dtype is not torch.float8_e4m3fn
        or b_q.dtype is not torch.uint8
        or out_dtype is not torch.float8_e4m3fn
    ):
        raise ValueError("SplitK2 requires E4M3 tokens/output and packed uint8 weights")
    if (
        a_scale.dtype is not torch.int32
        or a_scale.shape != (ceil_div(k, 512), a_q.shape[0])
        or b_scale.dtype not in (torch.uint8, torch.int32)
        or b_scale.ndim != 3
    ):
        raise ValueError("SplitK2 scale layout does not match the operand contract")
    if (
        m_indptr.dtype is not torch.int32
        or m_indptr.shape != (num_experts + 1,)
        or token_map.dtype is not torch.int32
        or token_map.ndim != 1
    ):
        raise ValueError("SplitK2 requires int32 expert offsets and a rank-1 token_map")
    sf_columns = channels * (4 if b_scale.dtype is torch.uint8 else 1)
    if b_scale.shape != (num_experts, ceil_div(k, 128), sf_columns):
        raise ValueError(
            "SplitK2 weight scale layout does not match the operand contract"
        )
    if any(
        value.data_ptr() % (4 if index in (4, 5) else 16)
        for index, value in enumerate(tensors)
    ):
        raise ValueError(
            "SplitK2 operand base alignment does not match the copy contract"
        )
    return num_experts, n, k, rows


def _run_split_k(
    a_q,
    a_scale,
    b_q,
    b_scale,
    m_indptr,
    *,
    token_map,
    activation,
    swiglu_limit,
    situ_beta,
    situ_linear_beta,
    out_dtype,
    out_q,
    out_sf,
):
    num_experts, n, k, rows = _check_split_k_inputs(
        a_q, a_scale, b_q, b_scale, m_indptr, token_map, out_dtype
    )
    weight_sf = b_scale.view(torch.int32)
    swiglu_limit = _normalize_swiglu_limit(activation, swiglu_limit)
    activation_op = make_gated_activation(
        activation,
        swiglu_limit=swiglu_limit,
        situ_beta=situ_beta,
        situ_linear_beta=situ_linear_beta,
    )
    q, sf = _allocate_outputs(a_q, rows, n, num_experts, out_dtype, out_q, out_sf)
    if rows == 0:
        return q, sf
    props = torch.cuda.get_device_properties(a_q.device)
    if props.major != 12:
        raise NotImplementedError("SplitK2 requires an SM12x device")
    partial = torch.empty((2, 2, rows, n), dtype=torch.float32, device=a_q.device)
    tensors = (
        a_q,
        b_q,
        a_scale,
        weight_sf,
        q,
        sf.view(torch.uint8),
        m_indptr,
        token_map,
        partial,
    )
    if any(
        value.data_ptr() % (4 if index in (6, 7) else 16)
        for index, value in enumerate(tensors)
    ):
        raise ValueError(
            "SplitK2 operand/output base alignment does not match the copy contract"
        )
    params = (
        (swiglu_limit,)
        if activation is ActivationType.Swiglu
        else (situ_beta, situ_linear_beta)
    )
    key = activation, params, props.major, props.minor
    with torch.cuda.device(a_q.device):
        args = tuple(
            from_dlpack(
                value, assumed_align=4 if index in (6, 7) else 16
            ).mark_layout_dynamic(
                leading_dim=value.ndim - 1 if value.numel() == 1 else None
            )
            for index, value in enumerate(tensors)
        ) + (_stream(),)
        compiled = _COMPILED_SPLIT_K.get(key)
        if compiled is None:
            compiled = cute.compile(
                CuteDslSm120MoeMxfp8Mxfp4Fc1ActQ1SplitK(activation_op), *args
            )
            _COMPILED_SPLIT_K[key] = compiled
        compiled(*args)
    return q, sf


def compiled_kernel(
    sample_args, *, op, grid_x: int, sm_version: str, use_tma_gather4=False
):
    # Scale recasts are specialized to the input tensor element types.
    scale_dtypes = tuple(arg.element_type for arg in sample_args[2:4])
    key = (
        op.tactic,
        op.activation,
        op.out_dtype,
        op.enable_pdl,
        op.swiglu_limit,
        op.situ_beta,
        op.situ_linear_beta,
        grid_x,
        sm_version,
        scale_dtypes,
        use_tma_gather4,
        len(sample_args) == 9,
    )
    hit = _COMPILED.get(key)
    if hit is None:
        hit = cute.compile(
            op.build(grid_x, use_tma_gather4=use_tma_gather4), *sample_args
        )
        _COMPILED[key] = hit
    return hit


def select_tile(*, total_rows: int, n: int, k: int, num_experts: int, num_sms: int):
    m_per_expert = total_rows // num_experts if num_experts > 0 else 0
    if m_per_expert <= 32:
        return (8, 128, BK)
    return select_fc1_act_tile(
        total_rows=total_rows,
        n=n,
        num_experts=num_experts,
        num_sms=num_sms,
        tiles=CuteDslSm120GroupedMxfp8Mxfp4Fc1ActQ1Op.TILES,
        gran_k=BK,
    )


def select_split_k(*, tile, total_rows: int, n: int, k: int, num_sms: int) -> int:
    if (
        tile[0] != 8
        or total_rows <= 0
        or n <= 0
        or n % 128
        or k < 4 * BK
        or k % BK
        or num_sms <= 0
    ):
        return 1
    task_upper = total_rows * ceil_div(n, 128)
    partial_tasks = 2 * total_rows * ceil_div(n, 32)
    return 2 if task_upper < num_sms <= partial_tasks else 1


def _check_a_scale_granularity(a_scale, k: int) -> None:
    want = ceil_div(k, GRANK_A * Sm120SfConfigMxfp8Mxfp4.PACK_NSF)
    got = int(a_scale.shape[0])
    if got != want:
        raise ValueError(f"a_scale K extent {got} != {want} implied by k={k}")


def _check_b_scale_granularity(b_scale, k: int) -> None:
    want = ceil_div(k, GRANK_B * Sm120SfConfigMxfp8Mxfp4.PACK_NSF)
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


def cute_dsl_sm12x_fc1_act_q1_mxfp8_mxfp4(
    a_q,
    a_scale,
    b_q,
    b_scale,
    m_indptr,
    out_dtype: torch.dtype = torch.float8_e4m3fn,
    tile=None,
    epi: EpiMethod = DEFAULT_EPI,
    tune=None,
    enable_pdl: bool = False,
    *,
    activation: ActivationType = ActivationType.Swiglu,
    swiglu_limit: float | None = None,
    situ_beta: float = SITU_BETA,
    situ_linear_beta: float = SITU_LINEAR_BETA,
    out_q: torch.Tensor | None = None,
    out_sf: torch.Tensor | None = None,
    token_map: torch.Tensor | None = None,
    split_k: int | None = None,
):
    """Compute gated FC1, activation and MXFP8 Q1.

    ``token_map`` optionally maps grouped routed rows to token-major ``a_q``
    and packed int32 ``a_scale``. Its consumed entries must index valid input
    tokens. The output capacity is ``token_map.numel()``; ``m_indptr`` bounds
    valid routed rows. Q1 and SF1 retain the grouped routed output layout.

    ``split_k=None`` selects SplitK2 for supported low-parallelism gather calls.
    ``1`` retains the original kernel and ``2`` forces SplitK2. Explicit tiles
    and selected tuning tactics take precedence over automatic selection.
    """
    if split_k is not None and (type(split_k) is not int or split_k not in (1, 2)):
        raise ValueError("split_k must be None, 1 or 2")
    if split_k == 2:
        if (
            token_map is None
            or tile is not None
            or enable_pdl
            or tune not in (None, False)
            or epi not in (DEFAULT_EPI, EpiMethod.WG_QUANT_SWAP)
        ):
            raise ValueError(
                "SplitK2 requires gather, no explicit tile/PDL/tuning, and a compatible epilogue"
            )
        return _run_split_k(
            a_q,
            a_scale,
            b_q,
            b_scale,
            m_indptr,
            token_map=token_map,
            activation=activation,
            swiglu_limit=swiglu_limit,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
            out_dtype=out_dtype,
            out_q=out_q,
            out_sf=out_sf,
        )
    swiglu_limit = _normalize_swiglu_limit(activation, swiglu_limit)
    m, n, k = int(a_q.shape[0]), int(b_q.shape[1]) // 2, int(b_q.shape[2]) * 2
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
            or a_scale.dtype is not torch.int32
            or a_scale.ndim != 2
            or a_scale.shape[1] != a_q.shape[0]
            or not a_scale.is_contiguous()
            or a_scale.device != a_q.device
        ):
            raise ValueError(
                "gather inputs must be contiguous token-major A and packed int32 SF"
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
    if tile is None and tune is not False:
        chosen = None
        inputs = [a_q, a_scale, b_q, b_scale, m_indptr]
        if token_map is not None:
            inputs.append(token_map)
        if MOE_AUTOTUNE_ENABLED():
            with autotune():
                _, tactic = AutoTuner.get().choose_one(
                    "cute_dsl_sm12x_fc1_act_q1_mxfp8_mxfp4",
                    [
                        _Fc1ActQ1Runner(
                            out_dtype,
                            activation,
                            enable_pdl,
                            swiglu_limit,
                            situ_beta,
                            situ_linear_beta,
                            split_k=split_k,
                        )
                    ],
                    TuningConfig(),
                    inputs,
                )
            if tactic != -1:
                chosen = tactic
        if chosen is not None:
            tile, epi = split_tactic(chosen)
    if tile is None:
        tile = select_tile(
            total_rows=m, n=n, k=k, num_experts=num_experts, num_sms=grid_x
        )
        if (
            split_k is None
            and token_map is not None
            and not enable_pdl
            and props.major == 12
            and epi in (DEFAULT_EPI, EpiMethod.WG_QUANT_SWAP)
            and select_split_k(tile=tile, total_rows=m, n=n, k=k, num_sms=grid_x) == 2
        ):
            try:
                _check_split_k_inputs(
                    a_q, a_scale, b_q, b_scale, m_indptr, token_map, out_dtype
                )
            except ValueError:
                pass
            else:
                return _run_split_k(
                    a_q,
                    a_scale,
                    b_q,
                    b_scale,
                    m_indptr,
                    token_map=token_map,
                    activation=activation,
                    swiglu_limit=swiglu_limit,
                    situ_beta=situ_beta,
                    situ_linear_beta=situ_linear_beta,
                    out_dtype=out_dtype,
                    out_q=out_q,
                    out_sf=out_sf,
                )
        if epi not in epi_tactics(tile):
            epi = epi_tactics(tile)[0]
    op = _op(
        n,
        k,
        tuple(tile),
        out_dtype,
        activation,
        epi,
        enable_pdl,
        swiglu_limit,
        situ_beta,
        situ_linear_beta,
    )
    q, sf = _allocate_outputs(a_q, m, n, num_experts, out_dtype, out_q, out_sf)
    args = make_args(
        a_q,
        a_scale,
        b_q,
        b_scale,
        q,
        sf.view(torch.uint8),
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


class _Fc1ActQ1Runner(TunableRunner):
    def __init__(
        self,
        out_dtype,
        activation,
        enable_pdl=False,
        swiglu_limit=None,
        situ_beta=SITU_BETA,
        situ_linear_beta=SITU_LINEAR_BETA,
        *,
        split_k=None,
    ):
        self.out_dtype = out_dtype
        self.split_k = split_k
        self._out = None
        self.activation, self.enable_pdl = activation, enable_pdl
        self.swiglu_limit = swiglu_limit
        self.situ_beta, self.situ_linear_beta = situ_beta, situ_linear_beta

    def __hash__(self) -> int:
        return hash(type(self))

    def get_valid_tactics(self, inputs, profile):
        return self.valid_tactics(inputs)

    def forward(self, inputs, tactic=-1, do_preparation=False, **kwargs):
        if self._out is None:
            self._out = self.alloc_out(inputs)
        if do_preparation:
            return self._out
        self.launch(inputs, self._out, None if tactic == -1 else tactic)
        return self._out

    def valid_tactics(self, inputs):
        a_q, a_scale, b_q, b_scale, m_indptr, token_map = _unpack_inputs(inputs)
        n, k = int(b_q.shape[1]) // 2, int(b_q.shape[2]) * 2
        return [
            t
            for t in _tactics()
            if CuteDslSm120GroupedMxfp8Mxfp4Fc1ActQ1Op.can_implement(
                n=n,
                k=k,
                tile=split_tactic(t)[0],
                out_dtype=self.out_dtype,
                activation=self.activation,
                epi=split_tactic(t)[1],
            )
        ]

    def alloc_out(self, inputs):
        a_q, a_scale, b_q, b_scale, m_indptr, token_map = _unpack_inputs(inputs)
        n, num_experts = int(b_q.shape[1]) // 2, int(b_q.shape[0])
        m = int(a_q.shape[0]) if token_map is None else token_map.numel()
        q = torch.empty(m, n, dtype=self.out_dtype, device=a_q.device)
        sf = torch.zeros(
            out_sf_shape(m, n, num_experts),
            dtype=torch.int32,
            device=a_q.device,
        )
        return q, sf

    def launch(self, inputs, out, tactic):
        a_q, a_scale, b_q, b_scale, m_indptr, token_map = _unpack_inputs(inputs)
        q, sf = out
        if tactic is None:
            cute_dsl_sm12x_fc1_act_q1_mxfp8_mxfp4(
                a_q,
                a_scale,
                b_q,
                b_scale,
                m_indptr,
                self.out_dtype,
                tune=False,
                enable_pdl=self.enable_pdl,
                activation=self.activation,
                swiglu_limit=self.swiglu_limit,
                situ_beta=self.situ_beta,
                situ_linear_beta=self.situ_linear_beta,
                out_q=q,
                out_sf=sf,
                token_map=token_map,
                split_k=self.split_k,
            )
            return
        n, k = int(b_q.shape[1]) // 2, int(b_q.shape[2]) * 2
        props = torch.cuda.get_device_properties(a_q.device)
        grid_x = props.multi_processor_count
        tile, epi = split_tactic(tactic)
        op = _op(
            n,
            k,
            tuple(tile),
            self.out_dtype,
            self.activation,
            epi,
            self.enable_pdl,
            self.swiglu_limit,
            self.situ_beta,
            self.situ_linear_beta,
        )
        args = make_args(
            a_q,
            a_scale,
            b_q,
            b_scale,
            q,
            sf.view(torch.uint8),
            m_indptr.to(torch.int32),
            op.cfg.epi,
            op.cfg.TILE,
            token_map=token_map,
        )
        sm_version = "sm_{}{}".format(props.major, props.minor)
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

    def get_cache_key_extras(self, inputs):
        a_q, a_scale, b_q, b_scale, m_indptr, token_map = _unpack_inputs(inputs)
        m = int(a_q.shape[0]) if token_map is None else token_map.numel()
        return (
            int(a_q.shape[0]),
            int(b_q.shape[0]),
            int(b_q.shape[1]),
            int(b_q.shape[2]) * 2,
            str(self.out_dtype),
            self.activation,
            self.enable_pdl,
            self.swiglu_limit,
            self.situ_beta,
            self.situ_linear_beta,
            torch.cuda.get_device_capability(),
            token_map is not None,
            m,
            self.split_k,
        )


def _unpack_inputs(inputs):
    return (*inputs, None) if len(inputs) == 5 else tuple(inputs)


def MOE_AUTOTUNE_ENABLED() -> bool:
    return os.environ.get("MOE_AUTOTUNE", "0") not in ("0", "", "false", "False")
