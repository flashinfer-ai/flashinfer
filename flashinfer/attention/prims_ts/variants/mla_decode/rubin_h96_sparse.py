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

"""SM107 dispatch of sparse MLA plans with 96 heads, D576 E4M3 Q and native E4M3 KV.

An eligible ``BatchSparseMLADecodePagedTSWrapper`` plan compiles this kernel next
to its generic schedule and uses it for launches with at least ``row_threshold``
query rows (four per SM). One persistent CTA serves a whole row, so smaller
launches, which would leave SMs idle without a KV split, keep the generic
split-KV schedules. On Rubin R100 (208 SMs, top-k 2048) the generic schedule
wins below one wave and, with rows reading disjoint HBM-resident pools, up to
about four waves; rows that share an L2-resident pool favor this kernel from one
wave (1.3x at 208 rows).

The plan opts in through ``MLAAttentionTuning(softmax_rescale_threshold_log2=T)``
with ``0 < T <= 8``: the kernel keeps lazy anchors with T binades of headroom and
E4M3 P at ``448 * 2**-T``, the same numerics an explicit T requests from the
generic schedules. ``tuning=None`` (exact rescaling) keeps the generic schedules.

The kernel (``kernel/rubin_h96.py``) reads per-row lengths and storage-row
indices directly and needs one workspace word: the row counter, zeroed before
each launch.
"""

from dataclasses import dataclass
import functools
import struct
from typing import Optional

import torch

from ...compile_cache import build_and_load_attention_kernel, is_attention_kernel_cached

# Mirrors kernel/rubin_h96.py (HEADS, D_QK, D_V); kept here so planning does not
# import the CuTe DSL kernel module.
RUBIN_H96_HEADS = 96
RUBIN_H96_QUERY_DIM = 576
RUBIN_H96_V_DIM = 512
# Validated index capacities: the gather warps hold a whole row's indices in
# registers and unroll the tile loop.
RUBIN_H96_MAX_TOPK = 2048
RUBIN_H96_MAX_HEADROOM = 8.0

# Test and benchmark hook: when set, replaces ``4 * SM count`` as the row
# threshold for both plan eligibility and run dispatch. Production code must
# leave it unset.
ROW_THRESHOLD_OVERRIDE: Optional[int] = None


def row_threshold(sm_count: int) -> int:
    """Smallest launch, in query rows, that uses the H96 kernel."""
    if ROW_THRESHOLD_OVERRIDE is not None:
        return ROW_THRESHOLD_OVERRIDE
    return 4 * sm_count


@dataclass(frozen=True)
class RubinH96SparseCompileSpec:
    """Compile identity: the index capacity and the softmax headroom (binades)."""

    device_index: int
    max_topk: int
    headroom: float


def compile_spec_kernel(spec: RubinH96SparseCompileSpec):
    from .kernel.rubin_h96 import compile_rubin_h96_sparse

    return compile_rubin_h96_sparse(spec.max_topk, spec.headroom)


def compile_options() -> str:
    from .kernel.rubin_h96 import COMPILE_OPTIONS

    return COMPILE_OPTIONS


@functools.cache
def get_compiled_rubin_h96_sparse(spec: RubinH96SparseCompileSpec):
    with torch.cuda.device(spec.device_index):
        return build_and_load_attention_kernel(
            "mla_decode",
            "rubin_h96_sparse",
            spec,
            compile_options(),
            functools.partial(compile_spec_kernel, spec),
        )


def output_scale_fits(output_scale: float, max_topk: int) -> bool:
    """The kernel folds the output scale into ``scale / sum``; that quotient stays normal
    unless the scale is below ``2**-126 * 512 * max_topk`` (about ``2**-106`` at top-k
    2048), where launches keep the generic schedule."""
    return abs(output_scale) >= 2.0**-126 * 512.0 * max(1, max_topk)


def rubin_h96_sparse_shape_eligible(
    device: torch.device,
    *,
    num_qo_heads: int,
    qk_rope_head_dim: int,
    kv_lora_rank: int,
    q_dtype: torch.dtype,
    kv_cache_format: str,
    max_topk: int,
    max_extra_topk: int,
    max_rows: int,
    sm_count: int,
    use_attention_sinks: bool,
    return_lse: bool,
    output_quant_block_size,
    rescale_threshold: Optional[float],
) -> bool:
    """Whether a plan's geometry and options fit the SM107 H96 kernel.

    ``rescale_threshold`` is the plan's ``softmax_rescale_threshold_log2`` (None
    without ``tuning``). ``T = 0`` requests exact rescaling, which this kernel would
    serve with an O^T correction per new row maximum, so it keeps the generic
    schedules. Workspace sizing reserves the row counter from this predicate alone.
    """
    if device.type != "cuda" or torch.cuda.get_device_capability(device) != (10, 7):
        return False
    if not (
        num_qo_heads == RUBIN_H96_HEADS
        and qk_rope_head_dim == RUBIN_H96_QUERY_DIM - RUBIN_H96_V_DIM
        and kv_lora_rank == RUBIN_H96_V_DIM
        and q_dtype == torch.float8_e4m3fn
        and kv_cache_format == "native"
        and 0 < max_topk <= RUBIN_H96_MAX_TOPK
        and max_extra_topk == 0
        and max_rows >= row_threshold(sm_count)
        and not use_attention_sinks
        and not return_lse
        and output_quant_block_size is None
        and rescale_threshold is not None
        and 0.0 < rescale_threshold <= RUBIN_H96_MAX_HEADROOM
    ):
        return False
    return rubin_h96_compile_target_ok()


def rubin_h96_compile_target_ok() -> bool:
    """A CuTe DSL with the Rubin API whose compile target is ``sm_107a``: the kernel is
    built for ``sm_107a`` (arch-specific tcgen05 forms), so family targets such as
    ``sm_100f`` or ``sm_107f`` keep the generic schedules, as they do for the generic
    SM107-only schedules."""
    from cutlass.base_dsl.arch import Arch
    from cutlass.cutlass_dsl import BaseDSL

    from .kernel.device.nvfp4_kv import is_sm107_target

    return is_sm107_target() and BaseDSL._get_dsl().get_arch_enum() == Arch.sm_107a


def rubin_h96_sparse_scales_eligible(
    softmax_scale, output_scale, kv_cache_scale
) -> bool:
    """The kernel takes host-float scales as launch arguments."""
    return (
        not any(
            isinstance(scale, torch.Tensor)
            for scale in (softmax_scale, output_scale, kv_cache_scale)
        )
        and kv_cache_scale == 1.0
    )


class RubinH96SparseRunner:
    """The compiled kernel of one plan and its launch policy."""

    def __init__(
        self, device: torch.device, max_topk: int, headroom: float, compile: bool
    ):
        self.device = device
        self.max_topk = max_topk
        # FP32-canonical, as the kernel compares in FP32: equal thresholds share a build.
        self.headroom = struct.unpack("=f", struct.pack("=f", float(headroom)))[0]
        self.grid = torch.cuda.get_device_properties(device).multi_processor_count
        self.min_rows = row_threshold(self.grid)
        if compile:
            self.kernel()

    def spec(self) -> RubinH96SparseCompileSpec:
        index = self.device.index
        if index is None:
            index = torch.cuda.current_device()
        return RubinH96SparseCompileSpec(index, self.max_topk, self.headroom)

    def kernel(self):
        return get_compiled_rubin_h96_sparse(self.spec())

    def is_cached(self) -> bool:
        spec = self.spec()
        with torch.cuda.device(spec.device_index):
            return is_attention_kernel_cached(
                "mla_decode",
                "rubin_h96_sparse",
                spec,
                compile_options(),
                functools.partial(compile_spec_kernel, spec),
            )

    def accepts(self, query: torch.Tensor, rows: int, lse, output_scale) -> bool:
        """Launch-time dispatch: enough rows, no caller LSE, compact 16-byte aligned Q
        (read by TMA) and a normal-range output scale. Other launches take the generic
        schedule."""
        return (
            rows >= self.min_rows
            and lse is None
            and query.is_contiguous()
            and query.data_ptr() % 16 == 0
            and output_scale_fits(output_scale, self.max_topk)
        )

    def __call__(
        self,
        query,
        pool,
        indices,
        lengths,
        out,
        softmax_scale,
        output_scale,
        counter,
        rows,
    ):
        """Launch on ``rows`` query rows; ``counter`` is the plan's workspace word."""
        with torch.cuda.device(self.device):
            counter.zero_()
            self.kernel()(
                query.view(rows, RUBIN_H96_HEADS, RUBIN_H96_QUERY_DIM),
                pool,
                indices[:rows],
                lengths[:rows],
                out.view(rows, RUBIN_H96_HEADS, RUBIN_H96_V_DIM),
                counter,
                softmax_scale,
                output_scale,
                self.grid,
            )
        return out
